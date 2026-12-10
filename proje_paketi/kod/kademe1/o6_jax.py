"""
Ö6 – Kademe 1, JAX motoru (sürüm 5, 18 Kasım 2026).

NumPy sürüm 4 (o6_kademe1.py) ile aynı kurallar; farklar:
  * Üç boyutlu ince dilim (128 x 128 x 32) için GPU'da çalışacak biçimde yazıldı; işlemcide de çalışır.
  * Sabit kapasiteli diziler: en fazla nmax birim; ölüler 'alive' maskesiyle işaretlenir, yavrular boş yerlere yazılır.
  * Birden çok tohum aynı anda toplu (vmap) çalıştırılır.
  * Gece dikey karışımı (yalnızca üç boyutta): gece (güneş evresi < 0) tuz, kimyasal madde ve atık
    dikey eksende ek olarak karışır; gündüz su katmanlıdır (mix_day = 0).
  * Üç boyutta yatay sıcaklık farkı kapalıdır (temp_gradient = 0): sığınağı derinlik sağlar.
Rastgele sayı üreteci NumPy sürümünden farklıdır; iki motor birebir aynı sayıları değil, aynı dağılımları üretir.
"""
import numpy as np
import jax, jax.numpy as jnp
from o6_kademe1 import DEFAULT as NP_DEFAULT, layout, I_IN, N_OUT, MODES, make_dirs

DEFAULT3 = dict(NP_DEFAULT)
DEFAULT3.update(shape=(128, 128, 32), temp_gradient=0.0, n0=600, nmax=3000,
                mix_night=0.4, mix_day=0.0)


def sigmoid(z):
    return 1.0 / (1.0 + jnp.exp(-jnp.clip(z, -30, 30)))


def statics(p):
    """Ortamın değişmeyen alanları (kaya, ışık sönümü, sıcaklık tamponu) - NumPy ile hesaplanır."""
    shape = tuple(p['shape']); D = len(shape)
    grids = np.meshgrid(*[np.arange(s) for s in shape], indexing='ij')
    rock = (grids[0] ** 2 + grids[1] ** 2) <= p['rock_R'] ** 2
    if p['rock_edge_len'] > 0:
        rock |= (grids[0] < p['rock_edge_width']) & (grids[1] < p['rock_edge_len'])
    if D == 3: rock &= (grids[2] == shape[2] - 1)
    depth_factor = np.exp(-p['depth_atten'] * grids[2]) if D == 3 else np.ones(shape)
    temp_buf = np.exp(-p['depth_temp_buffer'] * grids[2]) if D == 3 else np.ones(shape)
    temp_offset = p['temp_gradient'] * (2 * grids[1] / max(shape[1] - 1, 1) - 1)
    f32 = lambda a: jnp.asarray(a, jnp.float32)
    return dict(rock=f32(rock), depth=f32(depth_factor), tbuf=f32(temp_buf), toff=f32(temp_offset))


def make_engine(p, ablate=False, freeze=False, no_repro=False):
    shape = tuple(p['shape']); D = len(shape); H = p['H']; M = p['nmax']
    lay, GL = layout(H); ncell = int(np.prod(shape))
    dirs = jnp.asarray(make_dirs(D), jnp.int32); shp = jnp.asarray(shape, jnp.int32)
    cond = p['condition']; kB = 1.0 if cond == 'I' else 0.0
    ST = statics(p)

    def gsl(G, k):
        a, b = lay[k]; return G[:, a:b]

    def lap(A):
        Ap = jnp.pad(A, 1, mode='edge'); L = -2.0 * D * A
        for ax in range(D):
            lo = [slice(1, -1)] * D; hi = [slice(1, -1)] * D
            lo[ax] = slice(0, -2); hi[ax] = slice(2, None)
            L = L + Ap[tuple(lo)] + Ap[tuple(hi)]
        return L

    def vlap(A):
        Ap = jnp.pad(A, [(0, 0)] * (D - 1) + [(1, 1)], mode='edge')
        return Ap[..., :-2] + Ap[..., 2:] - 2.0 * A

    def flat(pos):
        idx = pos[:, 0]
        for ax in range(1, D): idx = idx * shape[ax] + pos[:, ax]
        return idx

    def gat(F, fi): return F.reshape(-1)[fi]

    def scat(fi, vals, mask):
        return jnp.zeros(ncell, jnp.float32).at[fi].add(jnp.where(mask, vals, 0.0)).reshape(shape)

    def alloc(G):
        z = jnp.stack([gsl(G, k)[:, 0] for k in MODES], 1)
        ez = jnp.exp(jnp.clip(z, -20, 20)); return ez / (1.0 + ez.sum(1, keepdims=True))

    def chem_update(C):
        C = C + p['chem_flux'] * ST['rock'] * jnp.maximum(0.0, 1 - C / p['C_max'])
        C = C + p['c_diff'] * lap(C)
        return C * (1 - p['c_decay'])

    def step(s, _):
        ks = jax.random.split(s['key'], 14); key = ks[0]
        t = s['t']; alive = s['alive']; E = s['E']; G = s['G']
        ph = 2 * jnp.pi * t / p['t_day']
        sd_innov = p['weather_sd'] * np.sqrt(1 - p['weather_rho'] ** 2)
        weather = p['weather_rho'] * s['weather'] + jax.random.normal(ks[1]) * sd_innov
        cloud = 1 - p['cloud_effect'] * jnp.clip(-weather / 2, 0.0, 1.0)
        light = jnp.maximum(0.0, jnp.sin(ph)) * cloud
        temp = p['temp_amp'] * jnp.sin(ph - 2 * jnp.pi * p['temp_lag']) + weather
        pos = s['pos']; fi = flat(pos)
        org = gat(s['F'], fi); chem = gat(s['C'], fi); waste = gat(s['W'], fi)
        light_here = light * gat(ST['depth'], fi)
        temp_here = temp * gat(ST['tbuf'], fi) + gat(ST['toff'], fi)
        noise = jax.random.normal(ks[2], (M, 5)) * p['sensor_sd']
        x = jnp.stack([org + noise[:, 0], chem + noise[:, 1], temp_here + 2 * noise[:, 2],
                       light_here + noise[:, 3], E / p['e_rep'], waste + noise[:, 4],
                       jnp.tanh(p['dE_scale'] * s['dE_prev']), jnp.ones(M)], 1)
        h = s['h']
        if ablate: h = jnp.zeros_like(h)
        tau = sigmoid(gsl(G, 'tau'))
        pre = (jnp.einsum('nhi,ni->nh', s['Wl'], x)
               + jnp.einsum('nhk,nk->nh', gsl(G, 'W_h').reshape(M, H, H), h) + gsl(G, 'b_h'))
        h = (1 - tau) * h + tau * jnp.tanh(pre)
        if ablate: h = jnp.zeros_like(h)
        z = jnp.concatenate([x, h], 1)
        out = jnp.einsum('noj,nj->no', gsl(G, 'W_out').reshape(M, N_OUT, I_IN + H), z) + gsl(G, 'b_out')
        want = sigmoid(out[:, 1]); r = jax.random.uniform(ks[3], (M,))
        asleep = s['asleep']
        go = ~asleep & (r < p['switch_rate'] * want); wake = asleep & (r < p['switch_rate'] * (1 - want))
        asleep = (asleep | go) & ~wake
        awake = alive & ~asleep
        al = alloc(G); ph_a, ch_a, he_a, pr_a = al.T
        cc = al ** p['alloc_exp']; ph_c, ch_c, he_c, pr_c = cc.T
        # kaynaklar
        cnt = scat(fi, 1.0, awake); share_n = jnp.maximum(gat(cnt, fi), 1.0)
        gain_ph = jnp.where(awake, p['light_rate'] * ph_c * light_here / share_n, 0.0)
        w_ch = jnp.where(awake, ch_c, 0.0); w_he = jnp.where(awake, he_c, 0.0)
        sum_ch = scat(fi, w_ch, alive); sum_he = scat(fi, w_he, alive)
        take_ch = p['chem_rate'] * s['C'] * jnp.minimum(sum_ch, 1.0)
        take_he = p['eat_rate'] * s['F'] * jnp.minimum(sum_he, 1.0)
        gain_ch = gat(take_ch, fi) * w_ch / jnp.maximum(gat(sum_ch, fi), 1e-9)
        gain_he = gat(take_he, fi) * w_he / jnp.maximum(gat(sum_he, fi), 1e-9)
        demand = scat(fi, p['q_salt'] * (gain_ph + gain_ch), alive)
        f_cell = jnp.where(demand > 0, jnp.minimum(1.0, s['N'] / jnp.maximum(demand, 1e-12)), 1.0)
        fc = gat(f_cell, fi); gain_ph = gain_ph * fc; gain_ch = gain_ch * fc
        N = s['N'] - demand * f_cell; C = s['C'] - take_ch * f_cell; F = s['F'] - take_he
        gain = gain_ph + gain_ch + gain_he
        # avlanma
        att = awake & (jax.random.uniform(ks[4], (M,)) < pr_a)
        kc = jnp.where(alive, fi, ncell)
        order = jnp.argsort(kc, stable=True); sk = kc[order]
        start = jnp.searchsorted(sk, kc, side='left'); end = jnp.searchsorted(sk, kc, side='right')
        count = end - start; ar = jnp.arange(M)
        can = att & (count >= 2)
        rr = jnp.floor(jax.random.uniform(ks[5], (M,)) * jnp.maximum(count - 1, 1)).astype(jnp.int32)
        prey = order[jnp.clip(start + rr, 0, M - 1)]
        prey = jnp.where(prey == ar, order[jnp.clip(end - 1, 0, M - 1)], prey)
        ok = can & ~att[prey] & (jax.random.uniform(ks[6], (M,)) < pr_c * (1 - pr_c[prey]))
        winner = jnp.full(M, M).at[jnp.where(ok, prey, M)].min(ar, mode='drop')
        ok = ok & (winner[prey] == ar)
        val = jnp.maximum(E[prey], 0.0) + p['body']
        gain = gain + jnp.where(ok, p['pred_gain'] * val, 0.0)
        dead_pred = jnp.zeros(M, bool).at[jnp.where(ok, prey, M)].set(True, mode='drop')
        F = F + scat(fi, (1 - p['pred_gain']) * val, ok)
        kills = s['kills'] + ok.sum()
        # B modülü
        pe = (gain - s['pred_prev']) ** 2
        pe_f = s['pe_f'] + p['ema_fast'] * (pe - s['pe_f']); pe_s = s['pe_s'] + p['ema_slow'] * (pe - s['pe_s'])
        LP = jnp.maximum(0.0, pe_s - pe_f)
        wp = jnp.clip(s['wp'] + p['pred_lr'] * (gain - s['pred_prev'])[:, None] * s['z_prev'], -5, 5)
        pred_prev = jnp.einsum('nj,nj->n', wp, z)
        Wl = s['Wl']
        if not freeze:
            m = jnp.tanh(out[:, 2]) + kB * p['lp_gain'] * LP
            Wl = jnp.clip(Wl + (gsl(G, 'eta')[:, 0] * m)[:, None, None] * jnp.einsum('nh,ni->nhi', h, x), -5, 5)
        # hareket
        p_tumble = sigmoid(out[:, 0] - kB * p['explore_gain'] * LP)
        tumble = awake & (jax.random.uniform(ks[7], (M,)) < p_tumble)
        head = jnp.where(tumble, jax.random.randint(ks[8], (M,), 0, 2 * D), s['head'])
        mv = awake & ~tumble
        pos = jnp.where(mv[:, None], jnp.clip(pos + dirs[head], 0, shp - 1), pos)
        # maliyet (A)
        stress = p['temp_cost'] * temp_here ** 2 + p['waste_harm'] * waste
        traits = p['trait_cost'] * (ph_a + ch_a + he_a) + p['pred_cost'] * pr_a + p['attack_cost'] * att
        move_c = p['cost_move'] * (1 + p['photo_move_penalty'] * ph_a) * mv
        cost = jnp.where(awake, p['cost_base'] + stress + traits + move_c,
                         (p['cost_base'] + stress + traits) * p['sleep_factor']) + p['cost_B']
        cost = jnp.where(alive, jnp.minimum(cost, jnp.maximum(E + gain, 0.0)), 0.0)
        gain = jnp.where(alive, gain, 0.0)
        dE = gain - cost; E = E + dE
        W = s['W'] + scat(fi, p['waste_prod'] * cost, alive)
        N = N + scat(fi, p['q_salt'] * cost, alive)
        age = s['age'] + 1
        dead = alive & ((E <= 1e-9) | (age > p['max_age'])
                        | (jax.random.uniform(ks[9], (M,)) < p['extrinsic_mort']) | dead_pred)
        F = F + scat(fi, jnp.where(dead_pred, 0.0, jnp.maximum(E, 0.0) + p['body']), dead)
        alive_start_gain = gain.sum(); n_start = alive.sum()
        alive = alive & ~dead
        new = dict(s)
        new.update(t=t + 1, key=key, weather=weather, alive=alive, E=E, G=G, h=h, Wl=Wl, wp=wp,
                   pred_prev=pred_prev, pe_f=pe_f, pe_s=pe_s, asleep=asleep, z_prev=z, dE_prev=dE,
                   head=head, pos=pos, age=age, kills=kills)
        # üreme (D)
        if not no_repro:
            rep = alive & (E > p['e_rep'])
            rep_list = jnp.nonzero(rep, size=M, fill_value=M)[0]
            free_list = jnp.nonzero(~alive, size=M, fill_value=M)[0]
            n_rep = rep.sum(); n_free = (~alive).sum(); n_now = alive.sum()
            k = jnp.arange(M); valid = (k < n_rep) & (k < n_free)
            par = jnp.where(valid, rep_list, M); slot = jnp.where(valid, free_list, M)
            parc = jnp.clip(par, 0, M - 1)
            parE = (E[parc] - p['body']) / 2
            E = E.at[par].set(parE, mode='drop')
            if cond == 'S':
                alive_list = jnp.nonzero(alive, size=M, fill_value=0)[0]
                ridx = jnp.floor(jax.random.uniform(ks[10], (M,)) * jnp.maximum(n_now, 1)).astype(jnp.int32)
                src = alive_list[jnp.clip(ridx, 0, M - 1)]
            else:
                src = parc
            Gc = G[src] + jax.random.normal(ks[11], (M, GL)) * p['mut_sd']
            a, b = lay['W_in']
            setd = lambda arr, v: arr.at[slot].set(v, mode='drop')
            new.update(
                E=setd(E, parE), G=setd(G, Gc), Wl=setd(new['Wl'], Gc[:, a:b].reshape(M, H, I_IN)),
                pos=setd(new['pos'], new['pos'][parc]), age=setd(age, 0),
                head=setd(new['head'], jax.random.randint(ks[12], (M,), 0, 2 * D)),
                h=setd(new['h'], 0.0), wp=setd(new['wp'], 0.0), pred_prev=setd(new['pred_prev'], 0.0),
                pe_f=setd(new['pe_f'], 0.0), pe_s=setd(new['pe_s'], 0.0), asleep=setd(new['asleep'], False),
                z_prev=setd(new['z_prev'], 0.0), dE_prev=setd(new['dE_prev'], 0.0),
                alive=setd(alive, True),
                births=s['births'] + valid.sum(),
                rep_age_sum=s['rep_age_sum'] + jnp.where(valid, age[parc], 0).sum(),
                rep_n=s['rep_n'] + valid.sum())
            if cond == 'S':
                alv = new['alive']; nA = alv.sum()
                do = (t % p['shuffle_every']) == 0
                rk = jnp.where(alv, jax.random.uniform(ks[13], (M,)), 2.0)
                perm_alive = jnp.argsort(rk)
                alive_sorted = jnp.argsort(~alv, stable=True)
                dst = jnp.where((jnp.arange(M) < nA) & do, alive_sorted, M)
                new.update(G=new['G'].at[dst].set(new['G'][perm_alive], mode='drop'),
                           Wl=new['Wl'].at[dst].set(new['Wl'][perm_alive], mode='drop'))
        # alanlar
        W = W * (1 - p['waste_decay']); W = W + p['waste_diff'] * lap(W)
        C = chem_update(C)
        dec = p['f_decay'] * F; F = F - dec; N = N + p['q_salt'] * dec
        N = N + p['n_diff'] * lap(N)
        if D == 3:
            kmix = jnp.where(jnp.sin(ph) < 0, p['mix_night'], p['mix_day'])
            N = N + kmix * vlap(N); C = C + kmix * vlap(C); W = W + kmix * vlap(W)
        over = jnp.maximum(N - p['N_max'], 0.0); N = N - over; S = s['S'] + over
        dis = jnp.minimum(S, p['sed_dissolve'] * jnp.maximum(p['N_max'] - N, 0.0)); S = S - dis; N = N + dis
        new.update(W=W, C=C, F=F, N=N, S=S)
        aw = new['alive']
        outv = jnp.stack([aw.sum().astype(jnp.float32),
                          jnp.where(aw, new['asleep'], False).sum() / jnp.maximum(aw.sum(), 1),
                          temp, light, alive_start_gain, n_start.astype(jnp.float32)])
        return new, outv

    def chunk(s, n):
        return jax.lax.scan(step, s, None, length=n)

    return dict(step=step, chunk=chunk, chem_update=chem_update, statics=ST, alloc=alloc)


import json as _json
_ENG, _JIT, _CHEM = {}, {}, {}


def _key(p, *extra):
    return _json.dumps(p, sort_keys=True, default=str) + repr(extra)


def cached_engine(p, ablate=False, freeze=False, no_repro=False):
    """Aynı parametrelerle motoru ve derlenmiş fonksiyonları yeniden kurmamak için önbellek."""
    k = _key(p, ablate, freeze, no_repro)
    if k not in _ENG: _ENG[k] = make_engine(p, ablate, freeze, no_repro)
    return _ENG[k]


def cached_chunk(p, n, ablate=False, freeze=False, no_repro=False):
    k = _key(p, n, ablate, freeze, no_repro)
    if k not in _JIT:
        eng = cached_engine(p, ablate, freeze, no_repro)
        _JIT[k] = jax.jit(lambda s: eng['chunk'](s, n))
    return _JIT[k]


def warm_chem(p):
    """Kimyasal alanın başlangıç dengesi; rastgelelik içermez, aynı parametreler için bir kez hesaplanır."""
    keys = ['shape', 'rock_R', 'rock_edge_len', 'rock_edge_width', 'chem_flux', 'C_max', 'c_diff', 'c_decay']
    k = _key({kk: p[kk] for kk in keys})
    if k not in _CHEM:
        eng = cached_engine(dict(p, condition='0'))
        C = jnp.zeros(tuple(p['shape']), jnp.float32)
        _CHEM[k] = np.asarray(jax.jit(lambda C: jax.lax.fori_loop(0, 500, lambda i, c: eng['chem_update'](c), C))(C))
    return _CHEM[k]


def init_state(p, seed, G_init=None, pos_init=None):
    """Bir dünyanın başlangıç durumu (NumPy ile kurulur, JAX dizilerine çevrilir)."""
    shape = tuple(p['shape']); D = len(shape); H = p['H']; M = p['nmax']
    lay, GL = layout(H); rng = np.random.default_rng(seed)
    C = warm_chem(p)
    if G_init is None:
        n = p['n0']; G = rng.normal(0, p['init_sd'], (n, GL))
        for k in ['eta', 'neutral']:
            a, b = lay[k]; G[:, a:b] = 0.0
        for k, v in p['init_traits'].items():
            a, b = lay[k]; G[:, a:b] = v
    else:
        G = np.array(G_init, float); n = len(G)
    if pos_init is None:
        hot = np.argwhere(C > 0.3)
        pos = hot[rng.integers(0, len(hot), n)]
    else:
        pos = np.asarray(pos_init, np.int32)
    def full(shape_, v=0.0, dt=np.float32):
        return np.full(shape_, v, dt)
    Gf = full((M, GL)); Gf[:n] = G
    posf = np.zeros((M, D), np.int32); posf[:n] = pos
    a, b = lay['W_in']
    Wl = Gf[:, a:b].reshape(M, H, I_IN).copy()
    alive = np.zeros(M, bool); alive[:n] = True
    E = full(M); E[:n] = p['e0']
    s = dict(t=np.int32(0), key=jax.random.PRNGKey(seed), weather=np.float32(0.0), alive=alive, E=E, G=Gf,
             h=full((M, H)), Wl=Wl, wp=full((M, I_IN + H)), pred_prev=full(M), pe_f=full(M), pe_s=full(M),
             asleep=np.zeros(M, bool), z_prev=full((M, I_IN + H)), dE_prev=full(M),
             head=rng.integers(0, 2 * D, M).astype(np.int32), pos=posf, age=np.zeros(M, np.int32),
             kills=np.int32(0), births=np.int32(0), rep_age_sum=np.int32(0), rep_n=np.int32(0),
             C=C.astype(np.float32), N=full(shape, p['N0']), S=full(shape), F=full(shape), W=full(shape))
    return jax.tree_util.tree_map(jnp.asarray, s)


def stack_states(states):
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *states)


def unstack(states, i):
    return jax.tree_util.tree_map(lambda x: x[i], states)


def summary(p, s, eng):
    """Bir dünyanın (toplu değil) özet kaydı; NumPy sürümüyle aynı alanlar."""
    s = jax.tree_util.tree_map(np.asarray, s)
    lay, _ = layout(p['H']); al = s['alive']; n = int(al.sum())
    if n == 0:
        return dict(N=0)
    G = s['G'][al]
    def col(k): a, b = lay[k]; return G[:, a]
    z = np.stack([col(k) for k in MODES], 1); ez = np.exp(np.clip(z, -20, 20)); a = (ez / (1 + ez.sum(1, keepdims=True))).mean(0)
    salt = float(s['N'].sum() + s['S'].sum() + p['q_salt'] * (s['F'].sum() + s['E'][al].sum() + p['body'] * n))
    return dict(N=n, E=float(s['E'][al].mean()), asleep=float(s['asleep'][al].mean()),
                photo=float(a[0]), chem=float(a[1]), het=float(a[2]), pred=float(a[3]),
                eta=float(np.abs(col('eta')).mean()), neutral=float(np.abs(col('neutral')).mean()),
                eta_mean=float(col('eta').mean()), neutral_mean=float(col('neutral').mean()),
                gen=float(s['rep_age_sum'] / max(int(s['rep_n']), 1)),
                salt=salt, kills=int(s['kills']), births=int(s['births']))


def standard_pond_test(p, G, pos=None, steps=3000, seed=777, ablate=False, freeze=False):
    """Standart gölet testi: üreme kapalı, sabit tohumlu ve bütün koşullar için aynı gölet.
    Her genom, örneklendiği bireyin evrim sonundaki konumuna yerleştirilir (kendi nişinde test edilir).
    Testler yeni doğmuş durumdan başlar: iç durum sıfır, ağırlıklar genomdaki değerler."""
    q = dict(p); q['condition'] = 'I' if p['condition'] == 'I' else '0'
    s = init_state(q, seed, G_init=G, pos_init=pos)
    n0 = len(G)
    f = cached_chunk(q, steps, ablate=ablate, freeze=freeze, no_repro=True)
    s, out = f(s); out = np.asarray(out)
    gsum = out[:, 4].sum(); nsum = out[:, 5].sum()
    return dict(gain=float(gsum / max(nsum, 1)), survival=float(out[-1, 0] / n0))
