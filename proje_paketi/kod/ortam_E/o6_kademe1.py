"""
Ö6 – Kademe 1 (basit tek hücreli) simülasyonu, sürüm 4 (red team düzeltmeleri, 18 Kasım 2026).
Boyuttan bağımsız motor: shape=(64,64) iki boyut, shape=(128,128,32) ince üç boyutlu dilim
(üç boyutta son eksen derinliktir: ışık yukarıdan gelir ve derinlikle azalır, kaya dipte).

Kurallar ve karşılıkları (zeka_modeli.md):
  Ortam : sonlu enerji girişi: ışık (gün döngüsü, hava, bulut), kayadan gelen kimyasal madde
          (yerel, sürekli); tükenebilir besin tuzu (kapalı döngü, difüzyon, çözünürlük sınırı)
  A     : her birim her adımda bakım maliyeti öder; enerjisi biterse ölür, gövdesi organik madde olur
  D     : genom birimin içinde taşınır, bölünmede küçük değişikliklerle kopyalanır
          koşul 'S': yavrular havuzdan rastgele genom alır, yaşayanların genomları her
          shuffle_every adımda karıştırılır (bilgi, ürettiği sonuçlarla aynı sınırda değil)
  B     : iç tahmin modeli bir sonraki enerji kazancını tahmin eder;
          öğrenme ilerlemesi (Öİ) = yavaş ortalama hata - hızlı ortalama hata
          koşul '0': B hesaplanır ve enerji harcar ama hiçbir yere bağlı değildir
          koşul 'I': Öİ hem plastisiteyi modüle eder hem de keşfi yönlendirir
                     (Öİ yüksekken yön değiştirme azalır: öğrenilen yerde kalma)

Sürüm 4 değişiklikleri (red team):
  1. İşaretli değer sinyali: ağın üçüncü çıkışı (tanh) plastisiteyi modüle eder; ağ kendi enerji
     değişimini girdi olarak görür. Değerin ne olduğunu ağ evrimleştirir.
  2. B eylem seçimine de bağlandı (keşif).
  3. Algı gürültüsü.
  4. Uyku bir durum: geçiş olasılığı switch_rate ile sınırlı, süreklilik var.
  5. Durum kaydı ve kaldığı yerden devam (o6_calistir.py).
  6. Standart gölet testi: bellek sıfırlama ve plastisite dondurma, ortak rastgele sayılarla.
Nötr gen: davranışa etkisi yok; seçilimi sürüklenmeden ayırmak için.
"""
import numpy as np, time, copy

DEFAULT = dict(
    shape=(64, 64),
    steps=1_000_000,
    n0=400, nmax=3000,
    # enerji yolları
    light_rate=0.75,
    rock_R=6, rock_edge_len=64, rock_edge_width=2,
    chem_flux=1.0, C_max=1.0, c_diff=0.15, c_decay=0.002, chem_rate=0.5,
    q_salt=0.1, N0=0.15, N_max=1.0, n_diff=0.1, sed_dissolve=0.05,
    f_decay=0.01, eat_rate=0.5,
    trait_cost=0.01, photo_move_penalty=1.0,
    pred_cost=0.01, pred_gain=0.3, attack_cost=0.02, alloc_exp=1.2,
    body=1.0,
    # enerji (A)
    e0=4.0, e_rep=10.0, cost_base=0.03, cost_move=0.02, cost_B=0.005, sleep_factor=0.2,
    temp_cost=0.03, max_age=4000,
    # güneş evresi, hava, sıcaklık
    t_day=300, temp_amp=1.0, temp_lag=0.125, weather_rho=0.995, weather_sd=0.6,
    cloud_effect=0.5, depth_atten=0.1, temp_gradient=1.0, depth_temp_buffer=0.05,
    # atık
    waste_prod=0.1, waste_decay=0.01, waste_diff=0.1, waste_harm=0.1,
    extrinsic_mort=0.0,
    # algı ve uyku
    sensor_sd=0.1, switch_rate=0.1, dE_scale=10.0,
    # genom
    H=4, mut_sd=0.05, init_sd=0.5,
    init_traits=dict(photo=-1.0, chem=2.0, het=-1.0, pred=-3.0),
    # B
    pred_lr=0.05, ema_fast=0.2, ema_slow=0.02, lp_gain=10.0, explore_gain=10.0,
    condition='0', shuffle_every=10,
    seed=0, log_every=1000, series_every=10,
)

I_IN = 8   # girdiler: organik, kimyasal, sıcaklık, ışık, enerji düzeyi, atık, son enerji değişimi, sabit
N_OUT = 3  # çıkışlar: yön değiştirme, uyku isteği, değer (plastisite modülasyonu)
MODES = ['photo', 'chem', 'het', 'pred']


def layout(H):
    sizes = [('W_in', H * I_IN), ('W_h', H * H), ('tau', H), ('b_h', H),
             ('W_out', N_OUT * (I_IN + H)), ('b_out', N_OUT), ('eta', 1),
             ('photo', 1), ('chem', 1), ('het', 1), ('pred', 1), ('neutral', 1)]
    off, d = 0, {}
    for k, n in sizes:
        d[k] = (off, off + n); off += n
    return d, off


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def make_dirs(D):
    out = []
    for ax in range(D):
        for s in (1, -1):
            v = np.zeros(D, int); v[ax] = s; out.append(v)
    return np.array(out)


class World:
    _ARR = ['pos', 'head', 'E', 'age', 'G', 'Wl', 'h', 'wp', 'pred_prev', 'pe_f', 'pe_s',
            'asleep', 'z_prev', 'dE_prev']

    def __init__(self, p, G_init=None):
        self.p = p
        self.rng = np.random.default_rng(p['seed'])
        self.shape = tuple(p['shape']); self.D = len(self.shape)
        self.lay, self.G_LEN = layout(p['H'])
        self.dirs = make_dirs(self.D)
        self.flags = dict(ablate=False, freeze=False, no_repro=False)
        grids = np.meshgrid(*[np.arange(s) for s in self.shape], indexing='ij')
        rock = (grids[0] ** 2 + grids[1] ** 2) <= p['rock_R'] ** 2
        if p['rock_edge_len'] > 0:
            rock |= (grids[0] < p['rock_edge_width']) & (grids[1] < p['rock_edge_len'])
        if self.D == 3: rock &= (grids[2] == self.shape[2] - 1)
        self.rock = rock.astype(float)
        self.C = np.zeros(self.shape)
        for _ in range(500):
            self._fields_chem()
        self.N = np.full(self.shape, p['N0']); self.S = np.zeros(self.shape)
        self.F = np.zeros(self.shape); self.W = np.zeros(self.shape)
        self.depth_factor = (np.exp(-p['depth_atten'] * grids[2]) if self.D == 3 else np.ones(self.shape))
        self.temp_buf = (np.exp(-p['depth_temp_buffer'] * grids[2]) if self.D == 3 else np.ones(self.shape))
        self.temp_offset = p['temp_gradient'] * (2 * grids[1] / max(self.shape[1] - 1, 1) - 1)
        self.weather = 0.0; self.t = 0
        if G_init is None:
            n = p['n0']
            G = self.rng.normal(0, p['init_sd'], (n, self.G_LEN))
            for k in ['eta', 'neutral']:
                a, b = self.lay[k]; G[:, a:b] = 0.0
            for k, v in p['init_traits'].items():
                a, b = self.lay[k]; G[:, a:b] = v
        else:
            G = np.array(G_init, dtype=float); n = len(G)
        hot = np.argwhere(self.C > 0.3)
        pos = hot[self.rng.integers(0, len(hot), n)].copy()
        for k in self._ARR: setattr(self, k, None)
        self.pos = np.zeros((0, self.D), int)
        self._init_empty()
        self._add(pos, np.full(n, p['e0']), G)
        self.log = []; self.rep_ages = []; self.series = []
        self.births = 0; self.kills = 0

    def _init_empty(self):
        H = self.p['H']
        self.head = np.zeros(0, int); self.E = np.zeros(0); self.age = np.zeros(0, int)
        self.G = np.zeros((0, self.G_LEN)); self.Wl = np.zeros((0, H, I_IN)); self.h = np.zeros((0, H))
        self.wp = np.zeros((0, I_IN + H)); self.pred_prev = np.zeros(0); self.pe_f = np.zeros(0)
        self.pe_s = np.zeros(0); self.asleep = np.zeros(0, bool); self.z_prev = np.zeros((0, I_IN + H))
        self.dE_prev = np.zeros(0)

    def g(self, key, idx=slice(None)):
        a, b = self.lay[key]; return self.G[idx, a:b]

    def alloc(self):
        z = np.stack([self.g(k)[:, 0] for k in MODES], 1)
        ez = np.exp(np.clip(z, -20, 20))
        return ez / (1.0 + ez.sum(1, keepdims=True))

    def env(self):
        p = self.p; ph = 2 * np.pi * self.t / p['t_day']
        sd_innov = p['weather_sd'] * np.sqrt(1 - p['weather_rho'] ** 2)
        self.weather = p['weather_rho'] * self.weather + self.rng.normal(0, sd_innov)
        cloud = 1 - p['cloud_effect'] * min(1.0, max(0.0, -self.weather) / 2)
        light = max(0.0, np.sin(ph)) * cloud
        temp = p['temp_amp'] * np.sin(ph - 2 * np.pi * p['temp_lag']) + self.weather
        return light, temp

    def step(self):
        p = self.p; rng = self.rng; n = len(self.E); H = p['H']; fl = self.flags
        light, temp = self.env()
        idx = tuple(self.pos.T)
        org_here = self.F[idx]; chem_here = self.C[idx]; waste_here = self.W[idx]
        light_here = light * self.depth_factor[idx]
        temp_here = temp * self.temp_buf[idx] + self.temp_offset[idx]
        sd = p['sensor_sd']
        noise = rng.normal(0, sd, (n, 5))
        x = np.stack([org_here + noise[:, 0], chem_here + noise[:, 1], temp_here + 2 * noise[:, 2],
                      light_here + noise[:, 3], self.E / p['e_rep'], waste_here + noise[:, 4],
                      np.tanh(p['dE_scale'] * self.dE_prev), np.ones(n)], 1)
        # B modülü: önceki adımın kazanç tahmini ile gerçekleşen (dE_prev değil, kazanç; aşağıda)
        # kontrolcü
        if fl['ablate']: self.h[:] = 0.0
        tau = sigmoid(self.g('tau'))
        pre = (np.einsum('nhi,ni->nh', self.Wl, x)
               + np.einsum('nhk,nk->nh', self.g('W_h').reshape(n, H, H), self.h) + self.g('b_h'))
        self.h = (1 - tau) * self.h + tau * np.tanh(pre)
        if fl['ablate']: self.h[:] = 0.0
        z = np.concatenate([x, self.h], 1)
        out = np.einsum('noj,nj->no', self.g('W_out').reshape(n, N_OUT, I_IN + H), z) + self.g('b_out')
        # uyku durumu: istek sigmoid(out1); geçiş hızı switch_rate ile sınırlı
        want = sigmoid(out[:, 1]); r = rng.random(n)
        go_sleep = ~self.asleep & (r < p['switch_rate'] * want)
        wake = self.asleep & (r < p['switch_rate'] * (1 - want))
        self.asleep = (self.asleep | go_sleep) & ~wake
        awake = ~self.asleep
        alloc = self.alloc(); ph_a, ch_a, he_a, pr_a = alloc.T
        ph_c, ch_c, he_c, pr_c = (alloc ** p['alloc_exp']).T
        # kaynaklar
        cnt = np.zeros(self.shape)
        if awake.any(): np.add.at(cnt, tuple(self.pos[awake].T), 1)
        share_n = np.maximum(cnt[idx], 1)
        gain_ph = np.where(awake, p['light_rate'] * ph_c * light_here / share_n, 0.0)
        w_ch = np.where(awake, ch_c, 0.0); w_he = np.where(awake, he_c, 0.0)
        sum_ch = np.zeros(self.shape); np.add.at(sum_ch, idx, w_ch)
        sum_he = np.zeros(self.shape); np.add.at(sum_he, idx, w_he)
        take_ch = p['chem_rate'] * self.C * np.minimum(sum_ch, 1.0)
        take_he = p['eat_rate'] * self.F * np.minimum(sum_he, 1.0)
        gain_ch = take_ch[idx] * w_ch / np.maximum(sum_ch[idx], 1e-9)
        gain_he = take_he[idx] * w_he / np.maximum(sum_he[idx], 1e-9)
        demand = np.zeros(self.shape); np.add.at(demand, idx, p['q_salt'] * (gain_ph + gain_ch))
        f_cell = np.where(demand > 0, np.minimum(1.0, self.N / np.maximum(demand, 1e-12)), 1.0)
        gain_ph = gain_ph * f_cell[idx]; gain_ch = gain_ch * f_cell[idx]
        self.N -= demand * f_cell; self.C -= take_ch * f_cell; self.F -= take_he
        gain = gain_ph + gain_ch + gain_he
        # avlanma
        att = awake & (rng.random(n) < pr_a)
        gain_pr = np.zeros(n); dead_pred = np.zeros(n, bool)
        if att.any():
            cell = np.ravel_multi_index(tuple(self.pos.T), self.shape)
            order = np.argsort(cell, kind='stable'); cs = cell[order]
            uniq, start, count = np.unique(cs, return_index=True, return_counts=True)
            gi = np.searchsorted(uniq, cell)
            a_idx = np.where(att & (count[gi] >= 2))[0]
            if len(a_idx):
                rr = rng.integers(0, count[gi[a_idx]] - 1)
                prey = order[start[gi[a_idx]] + rr]
                prey = np.where(prey == a_idx, order[start[gi[a_idx]] + count[gi[a_idx]] - 1], prey)
                ok = ~att[prey]
                ok &= rng.random(len(prey)) < pr_c[a_idx] * (1 - pr_c[prey])
                a_idx, prey = a_idx[ok], prey[ok]
                _, first = np.unique(prey, return_index=True)
                a_idx, prey = a_idx[first], prey[first]
                val = np.maximum(self.E[prey], 0) + p['body']
                gain_pr[a_idx] = p['pred_gain'] * val
                np.add.at(self.F, tuple(self.pos[prey].T), (1 - p['pred_gain']) * val)
                dead_pred[prey] = True
                self.kills += len(prey)
        gain = gain + gain_pr
        self.last_gain = gain
        # B modülü: önceki adımda tahmin edilen kazanç ile gerçekleşen
        pe = (gain - self.pred_prev) ** 2
        self.pe_f += p['ema_fast'] * (pe - self.pe_f); self.pe_s += p['ema_slow'] * (pe - self.pe_s)
        LP = np.maximum(0.0, self.pe_s - self.pe_f)
        self.wp += p['pred_lr'] * (gain - self.pred_prev)[:, None] * self.z_prev
        np.clip(self.wp, -5, 5, out=self.wp)
        self.pred_prev = np.einsum('nj,nj->n', self.wp, z); self.z_prev = z
        kB = 1.0 if p['condition'] == 'I' else 0.0
        # plastisite: işaretli değer sinyali (ağın çıkışı) + koşul İ'de öğrenme ilerlemesi
        if not fl['freeze']:
            m = np.tanh(out[:, 2]) + kB * p['lp_gain'] * LP
            self.Wl += (self.g('eta')[:, 0] * m)[:, None, None] * np.einsum('nh,ni->nhi', self.h, x)
            np.clip(self.Wl, -5, 5, out=self.Wl)
        # hareket: koşul İ'de öğrenme ilerlemesi yüksekken yön değiştirme azalır (keşif)
        p_tumble = sigmoid(out[:, 0] - kB * p['explore_gain'] * LP)
        tumble = awake & (rng.random(n) < p_tumble)
        self.head[tumble] = rng.integers(0, 2 * self.D, tumble.sum())
        mv = awake & ~tumble
        newp = self.pos[mv] + self.dirs[self.head[mv]]
        for ax in range(self.D):
            newp[:, ax] = np.clip(newp[:, ax], 0, self.shape[ax] - 1)
        self.pos[mv] = newp
        # maliyet (A)
        stress = p['temp_cost'] * temp_here ** 2 + p['waste_harm'] * waste_here
        traits = p['trait_cost'] * (ph_a + ch_a + he_a) + p['pred_cost'] * pr_a + p['attack_cost'] * att
        move_c = p['cost_move'] * (1 + p['photo_move_penalty'] * ph_a) * mv
        cost = np.where(awake, p['cost_base'] + stress + traits + move_c,
                        (p['cost_base'] + stress + traits) * p['sleep_factor']) + p['cost_B']
        cost = np.minimum(cost, np.maximum(self.E + gain, 0.0))
        self.dE_prev = gain - cost
        self.E += gain - cost
        np.add.at(self.W, idx, p['waste_prod'] * cost)
        np.add.at(self.N, idx, p['q_salt'] * cost)
        self.age += 1
        dead = (self.E <= 1e-9) | (self.age > p['max_age']) | (rng.random(n) < p['extrinsic_mort']) | dead_pred
        if dead.any():
            back = np.where(dead_pred, 0.0, np.maximum(self.E, 0) + p['body'])
            np.add.at(self.F, idx, np.where(dead, back, 0.0))
            self.n_dead_step = int(dead.sum())
            self._keep(~dead)
        # üreme (D)
        n = len(self.E)
        rep = np.where(self.E > p['e_rep'])[0] if not fl['no_repro'] else np.zeros(0, int)
        room = p['nmax'] - n
        if room > 0 and len(rep):
            rep = rep[:room]
            self.rep_ages += list(self.age[rep]); self.births += len(rep)
            self.E[rep] = (self.E[rep] - p['body']) / 2
            src = rng.integers(0, n, len(rep)) if p['condition'] == 'S' else rep
            Gc = self.G[src] + rng.normal(0, p['mut_sd'], (len(rep), self.G_LEN))
            self._add(self.pos[rep].copy(), self.E[rep].copy(), Gc)
        if p['condition'] == 'S' and self.t % p['shuffle_every'] == 0 and len(self.E) > 1:
            perm = rng.permutation(len(self.E))
            self.G = self.G[perm]; self.Wl = self.Wl[perm]
        # alanlar
        self.W *= (1 - p['waste_decay'])
        self.W += p['waste_diff'] * self._lap(self.W)
        self._fields_chem()
        dec = p['f_decay'] * self.F; self.F -= dec; self.N += p['q_salt'] * dec
        self.N += p['n_diff'] * self._lap(self.N)
        over = np.maximum(self.N - p['N_max'], 0); self.N -= over; self.S += over
        dis = np.minimum(self.S, p['sed_dissolve'] * np.maximum(p['N_max'] - self.N, 0))
        self.S -= dis; self.N += dis
        self.t += 1
        return light, temp

    def _fields_chem(self):
        p = self.p
        self.C += p['chem_flux'] * self.rock * np.maximum(0, 1 - self.C / p['C_max'])
        self.C += p['c_diff'] * self._lap(self.C)
        self.C *= (1 - p['c_decay'])

    def _lap(self, A):
        L = np.zeros_like(A)
        for ax in range(self.D):
            Ap = np.concatenate([np.take(A, [0], axis=ax), A, np.take(A, [-1], axis=ax)], axis=ax)
            sl = lambda a, b: tuple(slice(a, b) if i == ax else slice(None) for i in range(self.D))
            L += Ap[sl(0, -2)] + Ap[sl(2, None)] - 2 * A
        return L

    def salt_total(self):
        return float(self.N.sum() + self.S.sum() + self.p['q_salt'] * (self.F.sum() + self.E.sum() + self.p['body'] * len(self.E)))

    def _keep(self, k):
        for a in self._ARR: setattr(self, a, getattr(self, a)[k])

    def _add(self, pos, E, G):
        m = len(E); H = self.p['H']; a, b = self.lay['W_in']
        new = dict(pos=pos, head=self.rng.integers(0, 2 * self.D, m), E=E, age=np.zeros(m, int), G=G,
                   Wl=G[:, a:b].reshape(m, H, I_IN).copy(), h=np.zeros((m, H)), wp=np.zeros((m, I_IN + H)),
                   pred_prev=np.zeros(m), pe_f=np.zeros(m), pe_s=np.zeros(m), asleep=np.zeros(m, bool),
                   z_prev=np.zeros((m, I_IN + H)), dE_prev=np.zeros(m))
        for k in self._ARR: setattr(self, k, np.concatenate([getattr(self, k), new[k]]))


def summary(w):
    a = w.alloc().mean(0) if len(w.E) else np.full(4, np.nan)
    def absm(k): return float(np.abs(w.g(k)[:, 0]).mean()) if len(w.E) else np.nan
    return dict(N=len(w.E), E=float(w.E.mean()) if len(w.E) else np.nan,
                asleep=float(w.asleep.mean()) if len(w.E) else np.nan,
                photo=float(a[0]), chem=float(a[1]), het=float(a[2]), pred=float(a[3]),
                eta=absm('eta'), neutral=absm('neutral'),
                eta_mean=float(w.g('eta')[:, 0].mean()) if len(w.E) else np.nan,
                neutral_mean=float(w.g('neutral')[:, 0].mean()) if len(w.E) else np.nan,
                gen=float(np.mean(w.rep_ages[-1000:])) if w.rep_ages else np.nan,
                salt=w.salt_total(), kills=w.kills, births=w.births)


def advance(w, until, verbose=False, tag=''):
    """Dünyayı 'until' adımına kadar ilerletir (kaldığı yerden devam için)."""
    p = w.p; t0 = time.time()
    while w.t < until:
        s = w.t
        light, temp = w.step()
        n = len(w.E)
        if s % p['series_every'] == 0:
            w.series.append((s, temp, light, float(w.asleep.mean()) if n else np.nan, n))
        if n == 0:
            if verbose: print(f"  [{tag}] nüfus tükendi, adım {s}", flush=True)
            return False
        if s % p['log_every'] == 0:
            w.log.append(dict(step=s, **summary(w)))
            if verbose and s % (p['log_every'] * 100) == 0:
                print(f"  [{tag}] adım {s} N={n} ({time.time()-t0:.0f}s)", flush=True)
    return True


def run(p, verbose=True):
    w = World(p); advance(w, p['steps'], verbose, f"{p['condition']} s{p['seed']}")
    return w


# ---------------- Standart gölet testi (önceden kilitli ölçümler için) ----------------

def standard_pond_test(p, G, steps=3000, seed=777, ablate=False, freeze=False):
    """Örneklenen genomlar aynı, sabit tohumlu bir gölete yerleştirilir (üreme kapalı).
    Bütün koşullar ve tohumlar aynı ortamı ve aynı rastgele sayı dizisini görür.
    Çıktı: birim-adım başına ortalama enerji kazancı ve hayatta kalma oranı."""
    q = dict(p); q['seed'] = seed
    q['condition'] = 'I' if p['condition'] == 'I' else '0'   # S'de testte genom karıştırma yok
    w = World(q, G_init=G)
    w.flags.update(ablate=ablate, freeze=freeze, no_repro=True)
    n0 = len(w.E); gsum = 0.0; alive_steps = 0
    for _ in range(steps):
        w.step()
        if len(w.E) == 0: break
        gsum += float(w.last_gain[:len(w.last_gain)].sum()); alive_steps += len(w.last_gain)
    return dict(gain=gsum / max(alive_steps, 1), survival=len(w.E) / n0)
