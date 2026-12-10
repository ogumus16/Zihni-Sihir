"""o6_jax_e.py sürüm 6 sınamaları (§24.24): Poisson alım, algısal sayım ölçeği, 'zamanE' sıfırlaması,
sürüm 5 ile birebir eşdeğerlik. Kullanım: python test_o6_e6.py (o6_jax_e_v5.py aynı klasörde olmalı)."""
import numpy as np, jax, jax.numpy as jnp
import o6_jax_e as oe
import o6_jax_e_v5 as v5

R = []


def check(ad, kosul, bilgi=''):
    R.append(bool(kosul)); print(f"[{'GEÇTİ' if kosul else 'KALDI'}] {ad} {bilgi}", flush=True)


def kucuk(**kw):
    # sürüm 8–9'dan beri params_1b bölünme benzetimini, net ölçüyü ve karışık başlangıcı açıyor (§24.30–31); sürüm 5 eşdeğerliği için kapalı
    return oe.params_1b('E1', speed=0.2, **dict(dict(shape=(32, 32, 8), nmax=400, n0=120, src_R=4.0, bolunme_benzetimi=False,
                                                              test_olcusu='kazanc', test_baslangic=None), **kw))


def tek(p, n, pos):
    lay, GL = oe.layout(p['H']); G = np.zeros((n, GL))
    for k, v in dict(photo=-1.0, chem=2.0, het=-1.0, pred=-30.0).items():
        a, b = lay[k]; G[:, a:b] = v
    return G, np.asarray(pos)


# 1) İki parametre None iken sürüm 5 ile birebir aynı (üreme açık, hareketli kaynak, 300 adım)
p = kucuk()
s5 = v5.init_state(p, 11); s6 = oe.init_state(p, 11)
f5 = jax.jit(lambda s: v5.make_engine(p)['chunk'](s, 300)); f6 = jax.jit(lambda s: oe.make_engine(p)['chunk'](s, 300))
a, o5 = f5(s5); b, o6 = f6(s6)
fark = max(float(np.abs(np.asarray(a[k], float) - np.asarray(b[k], float)).max()) for k in a if k != 'key')
check('Parametreler kapalıyken sürüm 5 ile birebir aynı (bütün durum alanları)', fark == 0.0 and np.array_equal(np.asarray(o5), np.asarray(o6)), f'en büyük fark {fark}')
for kip in ('zaman', 'h', 'atik'):
    g5 = v5.standard_pond_test(p, np.asarray(a['G'])[np.asarray(a['alive'])][:40], steps=150, ablate=kip)['gain']
    g6 = oe.standard_pond_test(p, np.asarray(b['G'])[np.asarray(b['alive'])][:40], steps=150, ablate=kip)['gain']
    check(f"Standart test ({kip}) sürüm 5 ile aynı", g5 == g6, f'{g5:.6f} / {g6:.6f}')

# 2) Poisson alım: ortalama korunur, varyans take/κ
p0 = kucuk(); pk = kucuk(uptake_kappa=oe.kappa_ref(p0))
G, pos = tek(p0, 1, [[16, 16, 7]])
e0 = oe.make_engine(dict(p0, src_speed=0.0), no_repro=True, sleep_off=True)
ek = oe.make_engine(dict(pk, src_speed=0.0), no_repro=True, sleep_off=True)
ss = oe.stack_states([oe.init_state(dict(p0, src_speed=0.0), sd, G_init=G, pos_init=pos, src_init=(16.0, 16.0)) for sd in range(2000)])
det = np.asarray(jax.jit(jax.vmap(lambda s: e0['step'](s, None)[0]['gp'][0]))(ss))
noi = np.asarray(jax.jit(jax.vmap(lambda s: ek['step'](s, None)[0]['gp'][0]))(ss))
beklenen_var = det.mean() / pk['uptake_kappa']
check('Poisson alım: ortalama korunuyor', abs(noi.mean() / det.mean() - 1) < 0.02, f'oran {noi.mean() / det.mean():.4f}')
check('Poisson alım: varyans ≈ alım/κ', abs(noi.var() / beklenen_var - 1) < 0.12, f'oran {noi.var() / beklenen_var:.3f} (alım {det.mean():.3f})')
check('Kapalıyken alım belirlenimli', det.std() < 1e-6, f'sd {det.std():.2e}')

# 3) Korunum ve sınırlar (Poisson alım açık, üreme açık)
s = oe.init_state(pk, 3); e = oe.make_engine(pk)
s0 = oe.summary(pk, s, e); s1, _ = jax.jit(lambda s: e['chunk'](s, 300))(s); s1s = oe.summary(pk, s1, e)
drift = abs(s1s['salt'] - s0['salt']) / s0['salt']
check('Poisson alımda tuz korunumu', drift < 1e-3, f'kayma {drift:.1e}, N {s0["N"]}->{s1s["N"]}')
check('Kimyasal eksiye düşmüyor', float(np.asarray(s1['C']).min()) >= 0.0)

# 4) Algı: dış kimyasal gürültüsü √(C/κ_c); sıcaklık 2·sd/√λ; uyku çarpanı
for lam in (1.0, 4.0):
    pl = kucuk(perc_scale=lam); el = oe.make_engine(pl)
    n = 200; G, _ = tek(pl, 2 * n, [[0, 0, 0]])
    pos = np.array([[16, 16, 7]] * n + [[2, 2, 7]] * n)
    s = dict(oe.init_state(dict(pl, src_speed=0.0), 5, G_init=G, pos_init=pos, src_init=(16.0, 16.0)))
    x = np.asarray(el['perceive'](s, 0.0, 0.0, jax.random.PRNGKey(7))['x'])[:2 * n]
    C = np.asarray(s['C']); c1, c2 = C[16, 16, 7], C[2, 2, 7]
    kc = lam / pl['sensor_sd'] ** 2
    r1 = x[:n, 1].std() / np.sqrt(c1 / kc); r2 = x[n:, 1].std() / np.sqrt(c2 / kc)
    check(f'λ={lam:g}: kimyasal gürültüsü √(C/κ_c) (kaynakta ve uzakta)', abs(r1 - 1) < 0.15 and abs(r2 - 1) < 0.15,
          f'oranlar {r1:.3f}, {r2:.3f} (C {c1:.3f}, {c2:.4f})')
    t = x[:n, 2]; tr = t.std() / (2 * pl['sensor_sd'] / np.sqrt(lam))
    check(f'λ={lam:g}: sıcaklık gürültüsü 2·sd/√λ', abs(tr - 1) < 0.15, f'oran {tr:.3f}')
    s2 = dict(s); s2['asleep'] = s2['asleep'].at[:2 * n].set(True)
    xs = np.asarray(el['perceive'](s2, 0.0, 0.0, jax.random.PRNGKey(7))['x'])[:n, 1]
    check(f'λ={lam:g}: uykuda kimyasal gürültüsü sleep_noise_mult kat', abs(xs.std() / x[:n, 1].std() - pl['sleep_noise_mult']) < 0.5,
          f'oran {xs.std() / x[:n, 1].std():.2f}')

# 5) Algı: enerji değişimi gürültüsü √(gp/κ_E)
pl = kucuk(perc_scale=1.0); el = oe.make_engine(pl); n = 300
G, _ = tek(pl, n, [[0, 0, 0]])
s = dict(oe.init_state(pl, 6, G_init=G, pos_init=np.array([[10, 10, 3]] * n)))
s['gp'] = s['gp'].at[:n].set(0.3); s['dE_prev'] = s['dE_prev'].at[:n].set(0.0)
d = np.arctanh(np.clip(np.asarray(el['perceive'](s, 0.0, 0.0, jax.random.PRNGKey(3))['x'])[:n, 6], -0.999999, 0.999999)) / pl['dE_scale']
kE = 1.0 / (pl['sensor_sd'] ** 2 * oe.take_ref(pl))
# sürüm 10 (§24.32 R14-1): kazanç ve bedel ayrı sayılır; dE_prev = 0, gp = 0,3 → bedel 0,3 → sd √((gp + bedel)/κ_E)
check('Enerji değişimi algısı: gürültü √((gp + bedel)/κ_E)', abs(d.std() / np.sqrt(0.6 / kE) - 1) < 0.15, f'oran {d.std() / np.sqrt(0.6 / kE):.3f}')
s['gp'] = s['gp'].at[:n].set(0.0)
d0 = np.asarray(el['perceive'](s, 0.0, 0.0, jax.random.PRNGKey(3))['x'])[:n, 6]
check('Alım yoksa enerji algısı gürültüsüz (sayım sıfır)', np.abs(d0).max() == 0.0)

# 6) 'zamanE': h, dEin ve enerji düzeyi girdisi sıfır; 'zaman' enerji düzeyini korur
for kip, E_sifir in (('zamanE', True), ('zaman', False)):
    pe = kucuk(); ee = oe.make_engine(pe, ablate=kip, no_repro=True)
    s = dict(oe.init_state(pe, 8)); s['dE_prev'] = s['dE_prev'] + 0.5
    x = np.asarray(ee['perceive'](s, 0.0, 0.0, jax.random.PRNGKey(0))['x'])[:5]
    st, _ = ee['step'](s, None)
    ok = (np.abs(x[:, 6]).max() == 0) and (np.abs(np.asarray(st['h'])).max() == 0) and ((np.abs(x[:, 4]).max() == 0) == E_sifir)
    check(f"Sıfırlama '{kip}' doğru girdileri kapatıyor", ok)
mo = oe.bellek_olculeri(kucuk(), tek(kucuk(), 30, [[0, 0, 0]])[0], steps=80, seeds=(777,), kipler=['M_zaman', 'M_zamanE'])
check('Bellek ölçülerinde M_zamanE kipi', set(mo) == {'gain', 'M_zaman', 'M_zamanE'}, {k: round(v, 4) for k, v in mo.items()})

# 7) Poisson alım kaynak hareketini ve diğer rastgele akışları değiştirmiyor
pk = kucuk(uptake_kappa=259.0)
a, _ = jax.jit(lambda s: oe.make_engine(pk)['chunk'](s, 200))(oe.init_state(pk, 21))
b, _ = jax.jit(lambda s: oe.make_engine(kucuk())['chunk'](s, 200))(oe.init_state(kucuk(), 21))
check('Poisson alım kaynağın yolunu değiştirmiyor', np.array_equal(np.asarray(a['src']), np.asarray(b['src'])))

# 8) İki parametre birlikte: toplu çalışma ve sayılar sonlu
pb = kucuk(uptake_kappa=259.0, perc_scale=0.25); eb = oe.make_engine(pb)
ss = oe.stack_states([oe.init_state(pb, 30), oe.init_state(pb, 31)])
ss, o = jax.jit(jax.vmap(lambda s: eb['chunk'](s, 150)))(ss)
check('İki parametre açık: toplu çalışma, sonlu sayılar', np.isfinite(np.asarray(o)).all() and np.isfinite(np.asarray(ss['E'])).all(),
      f"N {np.asarray(o)[:, -1, 0]}")

print(f"\n{sum(R)}/{len(R)} sınama geçti")
