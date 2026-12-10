"""o6_jax_e.py sürüm 9 sınamaları (§24.31, red team 12). Kullanım: python test_o6_e9.py (o6_jax_e_v8.py aynı klasörde)."""
import numpy as np, jax, jax.numpy as jnp
import o6_jax_e as oe
import o6_jax_e_v8 as v8

R = []
def check(ad, kosul, bilgi=''):
    R.append(bool(kosul)); print(f"[{'GEÇTİ' if kosul else 'KALDI'}] {ad} {bilgi}", flush=True)

def kucuk(**kw):
    return oe.params_1b('E0', **dict(dict(shape=(32, 32, 8), nmax=400, n0=120, src_R=4.0), **kw))

def genom(n):
    lay, GL = oe.layout(4); G = np.zeros((n, GL))
    for k, v in dict(photo=-1.0, chem=2.0, het=-1.0, pred=-30.0).items():
        a_, b_ = lay[k]; G[:, a_:b_] = v
    return G

# 1) say(): ortalama ve varyans Poisson; küçük ortalamada tam sayı
for m in (0.05, 0.7, 4.0, 25.0, 60.0, 300.0):
    x = np.asarray(oe.say(jax.random.PRNGKey(1), jnp.full((200000,), m)))
    ok = abs(x.mean() / m - 1) < 0.02 and abs(x.var() / m - 1) < 0.04
    if m <= oe.SAY_ESIK: ok = ok and np.allclose(x, np.round(x))
    check(f'say(m={m:g}): ortalama ve varyans m', ok, f'ort {x.mean():.4f}, var {x.var():.4f}')
x = np.asarray(oe.say(jax.random.PRNGKey(2), jnp.zeros(1000)))
check('say(0) = 0', np.all(x == 0))

# 2) Kapalıyken (κ_u ve λ yok, bayraklar kapalı) sürüm 8 ile birebir
p0 = kucuk(bolunme_benzetimi=False, test_olcusu='kazanc', test_baslangic=None)
for nr in (False, True):
    a, oa = jax.jit(lambda s: v8.make_engine(p0, no_repro=nr)['chunk'](s, 300))(v8.init_state(p0, 11))
    b, ob = jax.jit(lambda s: oe.make_engine(p0, no_repro=nr)['chunk'](s, 300))(oe.init_state(p0, 11))
    f = max(float(np.abs(np.asarray(a[k], float) - np.asarray(b[k], float)).max()) for k in a if k != 'key')
    check(f'Kapalıyken sürüm 8 ile birebir (üreme {"kapalı" if nr else "açık"})', f == 0.0 and np.array_equal(np.asarray(oa), np.asarray(ob)))

# 3) Algı (λ = 1/64): kimyasal algısı sayım/κ_c (ızgara üstünde), ortalaması C; uzakta C≈0'da çoğunlukla 0
lam = 1 / 64; pl = kucuk(perc_scale=lam, uptake_kappa=259.0, nmax=640); el = oe.make_engine(pl); n = 300
G = genom(2 * n); pos = np.array([[16, 16, 7]] * n + [[1, 1, 0]] * n)
s = dict(oe.init_state(dict(pl, src_speed=0.0), 5, G_init=G, pos_init=pos, src_init=(16.0, 16.0)))
s['gp'] = s['gp'].at[:2 * n].set(0.3)
kc = lam / pl['sensor_sd'] ** 2
xs = np.stack([np.asarray(el['perceive'](s, 0.0, 0.0, jax.random.PRNGKey(k))['x'])[:2 * n] for k in range(20)])
C = np.asarray(s['C']); c1 = C[16, 16, 7]; c2 = C[1, 1, 0]
ch = xs[:, :n, 1].ravel()
check('Kimyasal algısı sayım/κ_c değerleri alıyor', np.allclose(ch * kc, np.round(ch * kc), atol=1e-3))
check('Kimyasal algısının ortalaması C (kaynakta)', abs(ch.mean() / c1 - 1) < 0.05, f'{ch.mean():.4f} / {c1:.4f}')
check('Kimyasal algısının varyansı C/κ_c (kaynakta)', abs(ch.var() / (c1 / kc) - 1) < 0.08, f'oran {ch.var() / (c1 / kc):.3f}')
uz = xs[:, n:, 1].ravel()
check('Uzakta (C küçük) algı çoğunlukla 0 ve negatif değer yok', uz.min() >= 0 and (uz == 0).mean() > 1 - 3 * c2 * kc - 0.01, f'sıfır oranı {(uz == 0).mean():.3f}, C {c2:.2e}')
# enerji değişimi algısı: gp sayımı, ortalaması dE_prev
d = np.arctanh(np.clip(xs[:, :n, 6].ravel(), -0.999999, 0.999999)) / pl['dE_scale']
kE = lam / (pl['sensor_sd'] ** 2 * oe.take_ref(pl))
# sürüm 10 (R14-1): gp = 0,3, dE_prev = 0 → bedel 0,3; kazanç ve bedel ayrı sayılır. tanh(10·dEp) doyduğu için
# karşılaştırma tanh çıktısı üzerinden: numpy ile aynı modelden üretilen dağılımla
xe = xs[:, :n, 6].ravel(); rng = np.random.default_rng(0)
sim = np.tanh(pl['dE_scale'] * (rng.poisson(kE * 0.3, 400000) - rng.poisson(kE * 0.3, 400000)) / kE)
check('Enerji değişimi algısı: (sayım(gp) − sayım(bedel))/κ_E dağılımı', abs(xe.mean() - sim.mean()) < 0.03 and abs(xe.std() / sim.std() - 1) < 0.05,
      f'ort {xe.mean():.4f}/{sim.mean():.4f}, sd {xe.std():.4f}/{sim.std():.4f}')
# enerji düzeyi algısı: sd = sensor_sd/√λ
Ein = xs[:, :n, 4].ravel(); bek = pl['sensor_sd'] / np.sqrt(lam)
check('Enerji düzeyi algısı gürültüsü sensor_sd/√λ', abs(Ein.std() / bek - 1) < 0.05 and abs(Ein.mean() - pl['e0'] / pl['e_rep']) < 0.05 * bek,
      f'sd oranı {Ein.std() / bek:.3f}')
s2 = dict(s); s2['asleep'] = s2['asleep'].at[:2 * n].set(True)
xz = np.stack([np.asarray(el['perceive'](s2, 0.0, 0.0, jax.random.PRNGKey(k))['x'])[:n] for k in range(20)])
check('Uykuda kimyasal varyansı sleep_noise_mult² kat', abs(xz[:, :, 1].var() / ch.var() - pl['sleep_noise_mult'] ** 2) < 3,
      f'oran {xz[:, :, 1].var() / ch.var():.1f}')

check("'zamanE' enerji düzeyini λ'lı algıda da sıfırlıyor", np.abs(np.asarray(oe.make_engine(dict(pl), ablate='zamanE')['perceive'](s, 0.0, 0.0, jax.random.PRNGKey(0))['x'])[:n, 4]).max() == 0)

# 4) Bölünme benzetimi: tuz korunumu ve 'shed'
pk = kucuk(uptake_kappa=259.0, perc_scale=0.25)
e = oe.make_engine(pk, no_repro=True)
s0 = oe.init_state(pk, 777, G_init=genom(60), src_init=oe.test_src(pk))
f = jax.jit(lambda s: e['chunk'](s, 1500)); s1, _ = f(s0)
def tuz(s):
    s = jax.tree_util.tree_map(np.asarray, s); al = s['alive']
    return float(s['N'].sum() + s['S'].sum() + pk['q_salt'] * (s['F'].sum() + s['E'][al].sum() + pk['body'] * al.sum()))
t0, t1 = tuz(s0), tuz(s1)
check('Bölünme benzetiminde tuz korunuyor', abs(t1 - t0) / t0 < 1e-4, f'kayma {(t1 - t0) / t0:.1e}, bölünme {int(s1["births"])}')
check("'shed' bölünmelerde ayrılan enerjiyi topluyor", float(s1['shed']) > 0 and int(s1['births']) > 0)

# 5) Net üretim ölçüsü ve test başlangıcı
pos = oe.test_pos(pk, 777, 100)
src = np.array(oe.test_src(pk)); dd = np.hypot(pos[:, 0] - src[0], pos[:, 1] - src[1])
Cw = oe.warm_chem(pk, np.asarray(src, np.float32))
check('Karışık başlangıç: ilk yarı sıcak bölgede', np.all(Cw[tuple(pos[:50].T)] > 0.3))
check('Karışık başlangıç: ikinci yarı 10–30 hücre uzakta (kenarda kırpılabilir)', np.all(dd[50:] >= 9.4) and np.all(dd[50:] <= 30.8), f'{dd[50:].min():.1f}–{dd[50:].max():.1f}')
r = oe.standard_pond_test(pk, genom(100), steps=400)
s = oe.init_state(pk, 777, G_init=genom(100), pos_init=pos, src_init=oe.test_src(pk))
s2, o = jax.jit(lambda s: oe.make_engine(pk, no_repro=True)['chunk'](s, 400))(s)
el_ = np.asarray(s2['alive']); bek = (float(s2['shed']) + np.asarray(s2['E'])[el_].sum() - 100 * pk['e0']) / (100 * 400)
check('Net üretim tanımı: (ayrılan + Σ son enerji − başlangıç) / (n0·adım)', np.isclose(r['net'], bek, rtol=1e-5) and r['G'] == r['net'], f"{r['net']:.5f} / {bek:.5f}")
check('Brüt kazanç da raporlanıyor ve nettan büyük', r['gain'] > r['net'], f"brüt {r['gain']:.4f}, net {r['net']:.4f}")
check('params_1b: net ölçü ve karışık başlangıç', pk['test_olcusu'] == 'net' and pk['test_baslangic'] == 'karisik')

# 6) R14-1: en gürültülü uçta bedel (sıcaklık stresi) enerji değişimi algısına gürültüsüz sızmıyor
lam2 = 1 / 1024; p2 = kucuk(perc_scale=lam2, uptake_kappa=259.0, nmax=640); e2 = oe.make_engine(p2); n2 = 300
s3 = dict(oe.init_state(dict(p2, src_speed=0.0), 5, G_init=genom(2 * n2), pos_init=np.array([[16, 16, 7]] * n2 + [[1, 1, 0]] * n2), src_init=(16.0, 16.0)))
s3['gp'] = s3['gp'].at[:2 * n2].set(0.3)
s3['dE_prev'] = s3['dE_prev'].at[:n2].set(0.3 - 0.06).at[n2:2 * n2].set(0.3 - 0.03)   # iki farklı bedel
kE2 = lam2 / (p2['sensor_sd'] ** 2 * oe.take_ref(p2))
dd = np.stack([np.arctanh(np.clip(np.asarray(e2['perceive'](s3, 0.0, 0.0, jax.random.PRNGKey(k))['x'])[:2 * n2, 6], -0.999999, 0.999999)) / p2['dE_scale'] for k in range(30)])
a1, a2 = dd[:, :n2].ravel(), dd[:, n2:].ravel()
check('R14-1: sayım 0 iken algı tam 0 (bedel sızmıyor; −bedel değeri yok)', np.mean(np.isclose(a1, -0.06, atol=1e-4)) == 0 and np.mean(np.isclose(a2, -0.03, atol=1e-4)) == 0,
      f'sıfır oranı {np.mean(a1 == 0):.3f}')
xv = np.stack([np.asarray(e2['perceive'](s3, 0.0, 0.0, jax.random.PRNGKey(k))['x'])[:2 * n2, 6] for k in range(30)]).ravel()
izin = np.tanh(p2['dE_scale'] * np.arange(-8, 9) / kE2).astype(np.float32)
check('R14-1: algılanan değerler yalnızca tanh(10·tamsayı/κ_E) (bedel kesirli kısma sızmıyor)',
      np.all(np.min(np.abs(xv[:, None] - izin[None, :]), 1) < 1e-5), f'farklı değer sayısı {len(np.unique(xv))}')

print(f"\n{sum(R)}/{len(R)} sınama geçti")
