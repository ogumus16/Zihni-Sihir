"""o6_jax_e.py sürüm 7 sınamaları (§24.29, R10-1): perc_scale verildiğinde organik madde, ışık, atık ve ışık yönü
gürültüleri de 1/√λ ile ölçeklenir. Kullanım: python test_o6_e7.py (o6_jax_e_v6.py aynı klasörde olmalı)."""
import numpy as np, jax
import o6_jax_e as oe
import o6_jax_e_v6 as v6

R = []
def check(ad, kosul, bilgi=''):
    R.append(bool(kosul)); print(f"[{'GEÇTİ' if kosul else 'KALDI'}] {ad} {bilgi}", flush=True)

def kucuk(**kw):
    return oe.params_1b('E1', speed=0.2, **dict(dict(shape=(32, 32, 8), nmax=400, n0=120, src_R=4.0), **kw))

# 1) λ = None ve λ = 1 iken sürüm 6 ile birebir (üreme açık, Poisson alım açık, 300 adım)
# sürüm 9'da λ = 1'de de algı değişti (Poisson kimyasal ve enerji algısı, enerji düzeyi gürültüsü; §24.31);
# sürüm 6 eşdeğerliği yalnızca λ kapalıyken sınanır
for ad, kw in (('kapalı', {}),):
    p = kucuk(**kw)
    a, oa = jax.jit(lambda s: v6.make_engine(p)['chunk'](s, 300))(v6.init_state(p, 11))
    b, ob = jax.jit(lambda s: oe.make_engine(p)['chunk'](s, 300))(oe.init_state(p, 11))
    fark = max(float(np.abs(np.asarray(a[k], float) - np.asarray(b[k], float)).max()) for k in a if k != 'key')
    check(f'Sürüm 6 ile birebir ({ad})', fark == 0.0 and np.array_equal(np.asarray(oa), np.asarray(ob)), f'en büyük fark {fark}')

# 1b) Poisson alım (R10-8): aynı hücrede iki canlı tek bir sayımı paylaşır; ortalama ve varyans korunur
p0 = kucuk(); pk = kucuk(uptake_kappa=oe.kappa_ref(p0))
lay0, GL0 = oe.layout(4); G2 = np.zeros((2, GL0))
for k, v in dict(photo=-1.0, chem=2.0, het=-1.0, pred=-30.0).items():
    a_, b_ = lay0[k]; G2[:, a_:b_] = v
pos2 = np.array([[16, 16, 7], [16, 16, 7]])
e0 = oe.make_engine(dict(p0, src_speed=0.0), no_repro=True, sleep_off=True)
ek = oe.make_engine(dict(pk, src_speed=0.0), no_repro=True, sleep_off=True)
ss = oe.stack_states([oe.init_state(dict(p0, src_speed=0.0), sd, G_init=G2, pos_init=pos2, src_init=(16.0, 16.0)) for sd in range(2000)])
det = np.asarray(jax.jit(jax.vmap(lambda s: e0['step'](s, None)[0]['gp'][:2]))(ss))
noi = np.asarray(jax.jit(jax.vmap(lambda s: ek['step'](s, None)[0]['gp'][:2]))(ss))
tot_d = det.sum(1); tot_n = noi.sum(1)
check('Poisson (hücre başına tek sayım): iki canlı aynı payı alır', np.allclose(noi[:, 0], noi[:, 1]))
check('Poisson: hücre toplamında ortalama korunur', abs(tot_n.mean() / tot_d.mean() - 1) < 0.02, f'oran {tot_n.mean() / tot_d.mean():.4f}')
check('Poisson: hücre toplamında varyans ≈ alım/κ', abs(tot_n.var() / (tot_d.mean() / pk['uptake_kappa']) - 1) < 0.12,
      f'oran {tot_n.var() / (tot_d.mean() / pk["uptake_kappa"]):.3f}')
s1 = oe.init_state(pk, 3); e1 = oe.make_engine(pk); s0s = oe.summary(pk, s1, e1)
s2_, _ = jax.jit(lambda s: e1['chunk'](s, 300))(s1); s2s = oe.summary(pk, s2_, e1)
check('Poisson (sürüm 7): tuz korunumu ve C ≥ 0', abs(s2s['salt'] - s0s['salt']) / s0s['salt'] < 1e-3 and float(np.asarray(s2_['C']).min()) >= 0,
      f"kayma {abs(s2s['salt'] - s0s['salt']) / s0s['salt']:.1e}")

# 2) Öbür dış duyuların gürültüsü sensor_sd/√λ (uyanık) ve uykuda sleep_noise_mult kat
lay, GL = oe.layout(4); n = 400
G = np.zeros((n, GL))
for k, v in dict(photo=-1.0, chem=2.0, het=-1.0, pred=-30.0).items():
    a_, b_ = lay[k]; G[:, a_:b_] = v
for lam in (0.25, 4.0):
    pl = kucuk(perc_scale=lam, uptake_kappa=259.0); el = oe.make_engine(pl)
    s = dict(oe.init_state(dict(pl, src_speed=0.0), 5, G_init=G, pos_init=np.array([[10, 10, 3]] * n), src_init=(16.0, 16.0)))
    x = np.asarray(el['perceive'](s, 0.0, 0.0, jax.random.PRNGKey(7))['x'])[:n]
    bek = pl['sensor_sd'] / np.sqrt(lam)
    oran = [x[:, j].std() / bek for j in (0, 3, 5, 7)]
    check(f'λ={lam:g}: organik, ışık, atık, ışık yönü gürültüsü sd/√λ', all(abs(o - 1) < 0.12 for o in oran), f'oranlar {np.round(oran, 3)}')
    s2 = dict(s); s2['asleep'] = s2['asleep'].at[:n].set(True)
    xs = np.asarray(el['perceive'](s2, 0.0, 0.0, jax.random.PRNGKey(7))['x'])[:n]
    o2 = xs[:, 5].std() / x[:, 5].std()
    check(f'λ={lam:g}: uykuda atık gürültüsü sleep_noise_mult kat', abs(o2 - pl['sleep_noise_mult']) < 0.5, f'oran {o2:.2f}')

# 3) Kimyasal, sıcaklık ve enerji kanalları sürüm 6 ile aynı (aynı anahtar)
pl = kucuk(perc_scale=0.25, uptake_kappa=259.0)
s = dict(oe.init_state(dict(pl, src_speed=0.0), 5, G_init=G, pos_init=np.array([[10, 10, 3]] * n), src_init=(16.0, 16.0)))
s['gp'] = s['gp'].at[:n].set(0.3)
x7 = np.asarray(oe.make_engine(pl)['perceive'](s, 0.0, 0.0, jax.random.PRNGKey(9))['x'])
x6 = np.asarray(v6.make_engine(pl)['perceive'](s, 0.0, 0.0, jax.random.PRNGKey(9))['x'])
check('Sıcaklık ve sabit girdi sürüm 6 ile aynı (kimyasal, enerji ve dEin sürüm 9\'da değişti)', np.array_equal(x7[:, [2, 8]], x6[:, [2, 8]]))
check('Atık gürültüsü sürüm 6\'nın 1/√λ katı', np.allclose(x7[:, 5] - x7[:, 5].mean(), (x6[:, 5] - x6[:, 5].mean()) * 2, atol=1e-5))

print(f"\n{sum(R)}/{len(R)} sınama geçti")
