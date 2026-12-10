"""Red team 6 tanı ölçümü (§24.22): Poisson alım gürültüsü ve sıcaklık bedeli sızıntısı. İzleyici simülasyonu; motor değişmez."""
import numpy as np, jax, jax.numpy as jnp, o6_jax_e as E, o6_bilgi as B
from o6_kademe1 import make_dirs

def make_tracer2(p, n, kappa=None, temp_cost_on=True, k=B.K_ILERI, p_tumble=B.P_YUVARLAN):
    base = B.make_tracer(p, n, k, p_tumble)
    shape = tuple(p['shape']); dirs = jnp.asarray(make_dirs(3), jnp.int32); shp = jnp.asarray(shape, jnp.int32)
    ch_c, tcost = base['ch_c'], base['tcost']; field_step = base['field_step']
    flat = lambda pos: (pos[:, 0] * shape[1] + pos[:, 1]) * shape[2] + pos[:, 2]
    def step(c, _):
        tk = jax.random.split(c['tkey'], 6); pos, head = c['pos'], c['head']; fi = flat(pos)
        Cf = c['C'].reshape(-1); Vf = c['V'].reshape(-1)
        chem = Cf[fi]; temp = p['t_vent'] * Vf[fi] / c['vref']
        nz = jax.random.normal(tk[1], (n, 2)) * p['sensor_sd']
        dEin = jnp.tanh(p['dE_scale'] * c['dE'])
        slot = c['t'] % k; c_fut = Cf[c['qring'][slot]]
        q = flat(jnp.clip(pos + k * dirs[head], 0, shp - 1)); qring = c['qring'].at[slot].set(q)
        f32 = lambda a: a.astype(jnp.float32)
        rec = jnp.stack([chem + nz[:, 0], temp + 2 * nz[:, 1], dEin, chem, c_fut, jnp.zeros(n), f32(pos[:, 2]),
                         f32(pos[:, 0]), f32(pos[:, 1]), f32(head)], 1)
        tumble = jax.random.uniform(tk[2], (n,)) < p_tumble
        head = jnp.where(tumble, jax.random.randint(tk[3], (n,), 0, 6), head); mv = ~tumble
        pos = jnp.where(mv[:, None], jnp.clip(pos + dirs[head], 0, shp - 1), pos)
        take = p['chem_rate'] * chem * ch_c
        if kappa is not None:
            take = jnp.minimum(jax.random.poisson(tk[4], kappa * take).astype(jnp.float32) / kappa, chem)
        cost = p['cost_base'] + (p['temp_cost'] * temp ** 2 if temp_cost_on else 0.0) + tcost + p['cost_move'] * mv + p['cost_B']
        new = field_step(c); new.update(tkey=tk[0], pos=pos, head=head, dE=take - cost, qring=qring, t=c['t'] + 1)
        return new, rec
    return jax.jit(lambda c: jax.lax.scan(step, c, None, length=B.L_ADIM))

def dEinsiz(rec, ts, T, gecmis=True):
    if not gecmis: return rec[ts][:, :, 0:2]
    return np.concatenate([rec[ts - l][:, :, 0:2] for l in range(T)], axis=2)

p = E.params_1b('E0', c_decay=0.002, src_R=6.0)
ch_c = B.ch_c_of(p)[0]; take_ref = p['chem_rate'] * 1.0 * ch_c
K = 1.0 / (p['sensor_sd'] ** 2 * take_ref)
print(f'take_ref {take_ref:.4f}, kappa {K:.1f}')
konf = [('A şimdiki', None, True), ('B Poisson k', K, True), ('C B + sıcaklık bedelsiz', K, False),
        ('D k/4', K / 4, True), ('E 4k', 4 * K, True)]
orig = B.oznitelik
for ad, kap, tc in konf:
    f = make_tracer2(p, B.N_IZ, kap, tc); r1, r2 = [], []
    for sd in (101, 102, 103):
        c = B.init_tracer(p, sd, B.N_IZ); _, rec = f(c); rec = np.asarray(rec)
        B.oznitelik = orig; a = B.bilgi_degeri(rec, shape=p['shape'])
        B.oznitelik = dEinsiz; b = B.bilgi_degeri(rec, shape=p['shape']); B.oznitelik = orig
        r1.append(a['dI'][32]); r2.append(b['dI'][32])
    print(f'{ad:28s} ΔI(32) dEin\'li {np.mean(r1):.4f} ({np.min(r1):.4f}–{np.max(r1):.4f})   dEin\'siz {np.mean(r2):.4f}', flush=True)
