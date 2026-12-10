"""
Sürüm 11 sınamaları (1)–(14) (§24.39 E, §24.42 B, §24.46 D; §24.62; (14) ve (7)'nin parite koşulu §24.64, R20-1). Kullanım: python test_o6_e11.py [--hizli]
Gerekir: o6_jax_e.py (sürüm 11), o6_jax_e_v10.py (sürüm 10, birebirlik), o6_degerC.py (genom düzeni), o6_kademe1.py.
--hizli: (1)'in tam boy standart sınamasını ve (11)'i atlar (yalnızca geliştirme için; kayıt için tam koşu).
Ekrana yalnızca sınama adı, geçti/kaldı ve betimsel sayılar yazar; sonuç verisi okumaz.
"""
import sys, time
import numpy as np
import jax, jax.numpy as jnp
import o6_jax_e as oe
import o6_jax_e_v10 as o10
import o6_degerC as dc

HIZLI = '--hizli' in sys.argv
SONUC = []


def check(ad, ok, ek=''):
    SONUC.append((ad, bool(ok)))
    print(f"[{'GEÇTİ' if ok else 'KALDI'}] {ad}" + (f'  ({ek})' if ek else ''), flush=True)


def esit_durum(s1, s2, anahtarlar=None):
    """İki durumun ortak (ya da verilen) anahtarlarında bayt düzeyinde eşitlik; eşit olmayan anahtarlar."""
    ks = anahtarlar or sorted(set(s1) & set(s2))
    return [k for k in ks if not np.array_equal(np.asarray(s1[k]), np.asarray(s2[k]))]


def genom(p, aile='bellekli', tohum=0, olcek=0.5):
    """Taban genom + serbest genlerde rastgele değer (belleği kullanan bir genom; sınama girdisi, veri değil)."""
    D = dc.duzen(p); rng = np.random.default_rng(tohum)
    th = rng.normal(0, olcek, len(D['serbest'][aile])).astype(np.float32)
    return dc.tam_genom(p, D, aile, th), D


def kosu(mod, p, s, n, **kw):
    eng = mod.make_engine(p, **kw)
    return jax.jit(lambda s: eng['chunk'](s, n))(s)


# ---------------------------------------------------------------- (1) bayraklar kapalı → sürüm 10 ile birebir
for lam in (1 / 256, 4.0):
    p = dc.params(lam, kucuk=True)
    G, D = genom(p, tohum=1)
    # standart sınama (küçük gölet, 100 klon, 3000 adım; ablasyonlar dahil)
    for kw in ({}, dict(ablate='h'), dict(ablate='zaman'), dict(freeze=True)):
        q = dict(p, nmax=dc.NMAX_TEST, condition='0')
        Gs = np.repeat(G[None], dc.N_KLON, 0); pos = oe.test_pos(q, 777, dc.N_KLON, oe.test_src(q))
        s11 = oe.init_state(q, 777, G_init=Gs, pos_init=pos, src_init=oe.test_src(q))
        s10 = o10.init_state(q, 777, G_init=Gs, pos_init=pos, src_init=oe.test_src(q))
        a, oa = kosu(oe, q, s11, 3000, no_repro=True, **kw); b, ob = kosu(o10, q, s10, 3000, no_repro=True, **kw)
        fark = esit_durum(a, b)
        check(f'(1) standart sınama λ={lam:g} {kw or "tam"}: bütün durumlar ve çıktı birebir',
              not fark and np.array_equal(np.asarray(oa), np.asarray(ob)), f'farklı: {fark}' if fark else '')
    # 2000 adımlık ekoloji (üreme açık), bütün durumlar
    q = dict(p, nmax=600, n0=150, condition='0')
    s11 = oe.init_state(q, 5); s10 = o10.init_state(q, 5)
    a, oa = kosu(oe, q, s11, 2000); b, ob = kosu(o10, q, s10, 2000)
    fark = esit_durum(a, b)
    check(f'(1) ekoloji λ={lam:g}, 2000 adım: bütün durumlar ve çıktı birebir',
          not fark and np.array_equal(np.asarray(oa), np.asarray(ob)),
          f'N={int(np.asarray(a["alive"]).sum())}, doğum={int(a["births"])}' + (f'; farklı: {fark}' if fark else ''))
if not HIZLI:   # tam boy (128×128×8), aşama C'nin standart sınaması (oe.standard_pond_test)
    p = dc.params(1 / 16); G, D = genom(p, tohum=2)
    q = dict(p, nmax=dc.NMAX_TEST)
    g11 = oe.standard_pond_test(q, np.repeat(G[None], dc.N_KLON, 0), seed=780)
    g10 = o10.standard_pond_test(q, np.repeat(G[None], dc.N_KLON, 0), seed=780)
    check('(1) tam boy standart sınama λ=1/16: G, kazanç, hayatta kalma, uyku birebir', g11 == g10)

# ---------------------------------------------------------------- yardımcı: zorla bölünme / üreme durumu
def zorla(p, mod=oe, tohum=11, n=24, M=64, havuz=False, no_repro=True, yuksek=6):
    """Küçük gölet; ilk `yuksek` bireyin enerjisi e_rep'in iki katı (bir adımda bölünür ya da ürer)."""
    q = dict(p, nmax=M, n0=n, condition='0')
    G, D = genom(q, tohum=tohum)
    s = mod.init_state(q, tohum, G_init=np.repeat(G[None], n, 0))
    s = dict(s); E = np.asarray(s['E']).copy(); E[:yuksek] = 2.2 * q['e_rep']; s['E'] = jnp.asarray(E)
    rng = np.random.default_rng(tohum)
    if havuz:
        kh = oe.kappa_h(q); H = q['H']
        a = rng.integers(0, 120, (M, H)).astype(np.float32); b = rng.integers(0, 120, (M, H)).astype(np.float32)
        a[n:] = 0; b[n:] = 0
        s.update(a=jnp.asarray(a), b=jnp.asarray(b), h=jnp.asarray((a - b) / kh))
    # öbür durumlar sıfır olmasın (kopya sınaması anlamlı olsun)
    for k in ('wp', 'pe_f', 'pe_s', 'pred_prev', 'z_prev', 'dE_prev', 'gp'):
        v = rng.normal(0, 0.3, np.shape(s[k])).astype(np.float32); v[n:] = 0; s[k] = jnp.asarray(v)
    return q, s


KISISEL = ('alive', 'E', 'G', 'h', 'a', 'b', 'Wl', 'wp', 'pred_prev', 'pe_f', 'pe_s', 'asleep', 'wake_t', 'bst',
           'z_prev', 'dE_prev', 'gp', 'head', 'pos', 'age')
pK = dc.params(1.0, kucuk=True)

# ---------------------------------------------------------------- (2) kişi başına anahtar bütünlüğü
per = [k for k in oe.init_state(dict(pK, nmax=8, n0=2), 1) if np.ndim(oe.init_state(dict(pK, nmax=8, n0=2), 1)[k]) >= 1
       and np.shape(oe.init_state(dict(pK, nmax=8, n0=2), 1)[k])[0] == 8]
check('(2) kişi başına anahtar listesi tam (durumdaki M boyutlu bütün anahtarlar sınamada)',
      sorted(per) == sorted(KISISEL), f'durumda: {sorted(per)}')
for yd, ig in ((None, None), ('kopya', None), ('kopya', 'sabit'), ('paylas', 'sabit'), (None, 'sabit')):
    q, s = zorla(dict(pK, yavru_durum=yd, ic_gurultu=ig), havuz=ig is not None, no_repro=False)
    son = []
    for bayat in (777.0, -333.0):
        s2 = dict(s); al = np.asarray(s['alive'])
        for k in KISISEL:
            if k in ('alive',): continue
            v = np.asarray(s[k]).copy()
            v[~al] = (bayat if v.dtype.kind == 'f' else (7 if k != 'pos' else 1)) if k not in ('asleep',) else (bayat > 0)
            if k == 'head': v[~al] = 3 if bayat > 0 else 1
            if k == 'pos': v[~al] = 2 if bayat > 0 else 5
            s2[k] = jnp.asarray(v)
        a, _ = kosu(oe, q, s2, 1)
        son.append(a)
    yeni = np.asarray(son[0]['alive']) & ~np.asarray(s['alive'])
    fark = [k for k in KISISEL if not np.array_equal(np.asarray(son[0][k])[yeni], np.asarray(son[1][k])[yeni])]
    check(f'(2) yavru_durum={yd}, ic_gurultu={ig}: yavruda ölü bireyin bayat değeri yok', yeni.sum() > 0 and not fark,
          f'yavru {int(yeni.sum())}' + (f'; bayat: {fark}' if fark else ''))

# ---------------------------------------------------------------- (3) 'kopya': yavru = ebeveyn; enerji ve tuz
q0, s = zorla(dict(pK, yavru_durum=None), no_repro=False)
qk = dict(q0, yavru_durum='kopya')
a0, _ = kosu(oe, q0, s, 1); ak, _ = kosu(oe, qk, s, 1)
yeni = np.asarray(ak['alive']) & ~np.asarray(s['alive'])
# ebeveyn eşlemesi: yavru konumu ve G'si ebeveyninkinden mutasyonla; ebeveyn = aynı konumda E'si yarıya inen
E0 = np.asarray(s['E']); par = np.where((E0 > q0['e_rep']) & np.asarray(s['alive']))[0]
yv = np.where(yeni)[0]
ok_esle = len(par) == len(yv)
fark = []
if ok_esle:
    for k in ('h', 'wp', 'pe_f', 'pe_s', 'pred_prev', 'z_prev', 'dE_prev', 'gp', 'bst', 'pos'):
        if not np.array_equal(np.asarray(ak[k])[yv], np.asarray(ak[k])[par]): fark.append(k)
    a_, b_ = oe.layout(q0['H'])[0]['W_in']; H = q0['H']
    cG = lambda i: np.clip(np.asarray(ak['G'])[i, a_:b_], -5, 5)
    beklenen = np.clip(np.asarray(ak['Wl'])[par] + (cG(yv) - cG(par)).reshape(-1, H, oe.I_IN), -5, 5)
    if not np.allclose(np.asarray(ak['Wl'])[yv], beklenen, atol=0): fark.append('Wl')
    if np.any(np.asarray(ak['asleep'])[yv]) or np.any(np.asarray(ak['wake_t'])[yv]) or np.any(np.asarray(ak['age'])[yv]): fark.append('uyanık/yaş')
check("(3) 'kopya': yavrunun listelenen durumları ebeveyninkiyle aynı, Wl formülü, uyanık, yaş 0", ok_esle and not fark,
      f'yavru {len(yv)}' + (f'; farklı: {fark}' if fark else ''))
fark = esit_durum(a0, ak, ['E', 'N', 'S', 'C', 'F', 'W', 'alive', 'G', 'pos', 'bst', 'age', 'births', 'shed'])
check("(3) 'kopya': enerji, tuz, alanlar, genom, konum None ile aynı (korunum sürüm 10'unki)", not fark, f'farklı: {fark}' if fark else '')
# 200 adım: kopya ile None'da E ve tuz toplamları aynı korunum denklemine uyar (betimsel değil: aynı kayıt kuralı)
qk2 = dict(qk, nmax=600, n0=150); a2, o2 = kosu(oe, qk2, oe.init_state(qk2, 5), 200)
check("(3) 'kopya' 200 adım ekoloji: sayısal sorun yok (NaN/Inf yok, E ≥ 0)",
      np.all(np.isfinite(np.asarray(a2['E']))) and np.all(np.asarray(a2['E'])[np.asarray(a2['alive'])] >= 0))

# ---------------------------------------------------------------- (4) eta > 0: öğrenilmiş Δ yavruya, mutasyon, ±5
H = pK['H']; GL = oe.layout(H)[1]; a_, b_ = oe.layout(H)[0]['W_in']
rng = np.random.default_rng(4); n = 5000
Gp = rng.normal(0, 2, (n, GL)).astype(np.float32); Gy = Gp + rng.normal(0, 0.05, (n, GL)).astype(np.float32)
Wle = np.clip(Gp[:, a_:b_].reshape(n, H, oe.I_IN) + rng.normal(0, 1.5, (n, H, oe.I_IN)), -5, 5).astype(np.float32)
eb = {k: jnp.zeros((n, H)) for k in ('h', 'a', 'b')}
eb.update({k: jnp.zeros((n,)) for k in ('pe_f', 'pe_s', 'pred_prev', 'dE_prev', 'gp')})
eb.update({k: jnp.zeros((n, oe.I_IN + H)) for k in ('wp', 'z_prev')}); eb['Wl'] = jnp.asarray(Wle)
cy = oe.yavru_kopya(eb, jnp.asarray(Gy), jnp.asarray(Gp), H)
cy_ = np.clip(Gy[:, a_:b_], -5, 5).reshape(n, H, oe.I_IN); ce_ = np.clip(Gp[:, a_:b_], -5, 5).reshape(n, H, oe.I_IN)
ham = Wle + (cy_ - ce_); W = np.asarray(cy['Wl'])
ic = np.abs(ham) < 5
check("(4) yavru_kopya: kırpılmayan genlerde Wl_y − clip(W_in(G_y)) = Wl_e − clip(W_in(G_e)) (öğrenilmiş Δ geçer, mutasyonun fenotipik etkisi eklenir)",
      np.allclose((W - cy_)[ic], (Wle - ce_)[ic], atol=1e-5))
check('(4) yavru_kopya: ±5 sınırı', np.all(np.abs(W) <= 5) and np.all(W[~ic] == np.sign(ham[~ic]) * 5), f'kırpılan {int((~ic).sum())}')
# §24.63 (R20-2): eta = 0 ebeveynde (Wl_e = clip(W_in(G_e))) yavru = clip(W_in(G_y)); doyum bölgesinde mutasyon sessiz
cy0 = np.asarray(oe.yavru_kopya(dict(eb, Wl=jnp.asarray(ce_)), jnp.asarray(Gy), jnp.asarray(Gp), H)['Wl'])
check("(4) eta = 0 ebeveyn: Wl_y = clip(W_in(G_y)) (sürüm 10 yavrusunun bir adım sonraki Wl'si)", np.allclose(cy0, cy_, atol=1e-6),
      f'en büyük fark {np.abs(cy0 - cy_).max():.1e}')
Gp1 = np.zeros((2, GL), np.float32); Gp1[:, a_] = 8.5; Gy1 = Gp1.copy(); Gy1[0, a_] = 8.45; Gy1[1, a_] = 8.55
eb1 = {k: v[:2] for k, v in eb.items()}; eb1['Wl'] = jnp.asarray(np.clip(Gp1[:, a_:b_], -5, 5).reshape(2, H, oe.I_IN))
w1 = np.asarray(oe.yavru_kopya(eb1, jnp.asarray(Gy1), jnp.asarray(Gp1), H)['Wl'])[:, 0, 0]
check('(4) doyum bölgesinde (W_in = 8,5) ±0,05 mutasyon fenotipte sessiz: Wl_y = 5', np.all(w1 == 5.0), f'{w1}')
# motorda: eta > 0 ile ekoloji; öğrenme Wl'yi W_in(G)'den ayırır, kopya yavrular bu farkı taşır
q, s = zorla(dict(pK, yavru_durum='kopya'), no_repro=False)
Gq = np.asarray(s['G']).copy(); ea, eb_ = oe.layout(H)[0]['eta']; Gq[:, ea] = 0.5
Gq[:, oe.layout(H)[0]['b_out'][0] + 2] = 1.0   # değer çıkışı ≠ 0 (öğrenme sinyali; aşama C'de bu çıkış aranmıyor)
s = dict(s, G=jnp.asarray(Gq))
s, _ = kosu(oe, dict(q, yavru_durum=None), s, 30, no_repro=True)   # öğrenme (üremesiz; E yükselt)
E = np.asarray(s['E']).copy(); al = np.asarray(s['alive']); E[al] = 2.2 * q['e_rep']; s = dict(s, E=jnp.asarray(E))
d0 = np.abs(np.asarray(s['Wl']) - Gq[:, a_:b_].reshape(-1, H, oe.I_IN))[al].max()
a1, _ = kosu(oe, q, s, 1)
yv = np.where(np.asarray(a1['alive']) & ~al)[0]
Wy = np.asarray(a1['Wl'])[yv]; Gyv = np.asarray(a1['G'])[yv, a_:b_].reshape(-1, H, oe.I_IN)
check("(4) motorda eta > 0: öğrenilmiş fark yavruya geçer (Wl_y ≠ W_in(G_y))",
      len(yv) > 0 and d0 > 1e-3 and np.abs(Wy - Gyv).max() > 1e-3, f'ebeveynde en büyük |Δ| {d0:.3f}, yavru {len(yv)}')

# ---------------------------------------------------------------- (5) A1: durağan dağılım Poisson, E[h'] deterministik
def havuz_kos(kh, tanh_hedef, tau, adim, n, tohum=0):
    pre = jnp.full((n, 1), np.arctanh(tanh_hedef), jnp.float32); t = jnp.full((n, 1), tau, jnp.float32)
    a = jnp.zeros((n, 1)); b = jnp.zeros((n, 1))
    def f(c, k):
        a, b = c; return oe.havuz_adim(k, a, b, t, pre, kh, True), None
    (a, b), _ = jax.lax.scan(f, (a, b), jax.random.split(jax.random.PRNGKey(tohum), adim))
    return np.asarray(a), np.asarray(b)
for ad, kh in (("'sabit' κ_h=100", oe.kappa_h(dict(pK, ic_gurultu='sabit'))),
               ("'lam' λ=1/16 κ_h=6,25", oe.kappa_h(dict(pK, ic_gurultu='lam', perc_scale=1 / 16))),
               ("'lam' λ=4 κ_h=400", oe.kappa_h(dict(pK, ic_gurultu='lam', perc_scale=4.0)))):
    for th, tau in ((0.5, 0.3), (-0.8, 0.05)):
        a, b = havuz_kos(kh, th, tau, int(12 / tau), 40000)
        h = (a - b) / kh; m_bek = abs(th) * kh
        sa = a if th > 0 else b
        okm = abs(sa.mean() - m_bek) < 4 * np.sqrt(m_bek / 40000) + 1e-3 * m_bek
        okv = abs(sa.var() / m_bek - 1) < 0.05
        check(f'(5) {ad}, tanh={th}, τ={tau}: durağan ortalama κ_h·|tanh|, varyans = ortalama (Poisson)', okm and okv,
              f'ort {sa.mean():.3f} / {m_bek:.3f}, var/ort {sa.var() / m_bek:.3f}, E[h] {h.mean():.4f}')
kh = 100.0; n = 400000; rng = np.random.default_rng(5)
a0 = rng.integers(0, 150, (n, 1)).astype(np.float32); b0 = rng.integers(0, 150, (n, 1)).astype(np.float32)
pre = jnp.asarray(rng.normal(0, 1, (n, 1)).astype(np.float32)); tau = jnp.asarray(rng.uniform(0.02, 0.98, (n, 1)).astype(np.float32))
a1, b1 = oe.havuz_adim(jax.random.PRNGKey(9), jnp.asarray(a0), jnp.asarray(b0), tau, pre, kh, True)
h0 = (a0 - b0) / kh; h1 = np.asarray(a1 - b1) / kh
det = (1 - np.asarray(tau)) * h0 + np.asarray(tau) * np.tanh(np.asarray(pre))
check("(5) E[h'] = (1 − τ)h + τ·tanh(pre) (tek adım, ortalama fark)", abs((h1 - det).mean()) < 4 * (h1 - det).std() / np.sqrt(n),
      f'ortalama fark {(h1 - det).mean():.2e}, sd {(h1 - det).std():.3f}')
x = np.asarray(oe.binom(jax.random.PRNGKey(3), jnp.full((300000,), 40.0), jnp.full((300000,), 0.3)))
check('(5) binom(40; 0,3): ortalama, varyans, tam sayı, 0 ≤ k ≤ n', abs(x.mean() - 12) < 0.03 and abs(x.var() - 8.4) < 0.1
      and np.all(x == np.round(x)) and x.min() >= 0 and x.max() <= 40, f'ort {x.mean():.3f}, var {x.var():.3f}')
x = np.asarray(oe.binom(jax.random.PRNGKey(4), jnp.full((300000,), 300.0), jnp.full((300000,), 0.9)))
check('(5) binom(300; 0,9): simetri ve Gauss dalı, 0 ≤ k ≤ n', abs(x.mean() - 270) < 0.1 and abs(x.var() - 27) < 0.6
      and x.min() >= 0 and x.max() <= 300, f'ort {x.mean():.3f}, var {x.var():.3f}')

# ---------------------------------------------------------------- (6) 'paylas': E[yavru h] = ebeveyn h, var = n/κ_h²
n = 300000; a = jnp.full((n, 1), 37.0); b = jnp.full((n, 1), 11.0)
ya, yb, ea, eb = (np.asarray(v) for v in oe.paylas_bol(jax.random.PRNGKey(6), a, b))
hy = (ya - yb) / kh; he = (37 - 11) / kh
check("(6) 'paylas': E[yavru h] = ebeveyn h", abs(hy.mean() - he) < 4 * np.sqrt(48 / kh ** 2 / n), f'{hy.mean():.4f} / {he:.4f}')
check("(6) 'paylas': var(yavru h) = (a + b)/κ_h²", abs(hy.var() / (48 / kh ** 2) - 1) < 0.02, f'oran {hy.var() / (48 / kh ** 2):.4f}')
check("(6) 'paylas': yavru + ebeveyn = 2n, havuzlar çift ve ≥ 0",
      np.all(ya + ea == 74) and np.all(yb + eb == 22) and np.all(ya % 2 == 0) and ya.min() >= 0 and ea.min() >= 0)

# ---------------------------------------------------------------- (7) benzetimde 'paylas' gürültüsü ebeveynde
qk, s = zorla(dict(pK, ic_gurultu='sabit', yavru_durum='kopya'), havuz=True, M=128, n=100, yuksek=60)
qp = dict(qk, yavru_durum='paylas')
ak, _ = kosu(oe, qk, s, 1, no_repro=True); ap, _ = kosu(oe, qp, s, 1, no_repro=True)
spl = (np.asarray(s['E']) > qk['e_rep']) & np.asarray(s['alive'])
nA = np.asarray(ak['a'])[spl]; pA = np.asarray(ap['a'])[spl]
ok = np.all(pA % 2 == 0) and np.all(pA <= 2 * nA + 1e-3) and np.all(pA >= 0) and not np.array_equal(pA, nA)
ok &= np.array_equal(np.asarray(ak['a'])[~spl], np.asarray(ap['a'])[~spl])
fark = esit_durum(ak, ap, ['E', 'N', 'S', 'C', 'alive', 'pos', 'shed', 'births'])
check("(7) benzetimde 'paylas': bölünenlerin havuzu 2(n − B) (her dalda çift, §24.64; ≤ 2n), bölünmeyenler ve enerji/tuz 'kopya' ile aynı",
      ok and not fark, f'bölünen {int(spl.sum())}, ort 2(n−B)/n {pA.sum() / max(nA.sum(), 1):.3f}' + (f'; farklı {fark}' if fark else ''))
q0 = dict(qk, yavru_durum=None); a0, _ = kosu(oe, q0, s, 1, no_repro=True)
check("(7) benzetimde 'kopya' = None (bütün durumlar)", not esit_durum(a0, ak))

# ---------------------------------------------------------------- (8) say_duzelt
rngk = jax.random.PRNGKey(8)
for m in (0.5, 3.0, 17.0, 29.9):
    x0 = np.asarray(oe.say(rngk, jnp.full((400000,), m))); x1 = np.asarray(oe.say(rngk, jnp.full((400000,), m), True))
    fark = x0 != x1
    check(f'(8) say_duzelt m={m}: aynı anahtarla aykırı olmayan her örnek aynı (rastgele sayı tüketimi değişmez)',
          np.all(x0[fark] > x1[fark]) and np.all(x0[fark] >= 60), f'farklı {int(fark.sum())}')
# aykırı değer üretimi: u'yu F_son'un üstüne zorlayan durum (float32 öykünmesi: F'nin tavanı)
ms = jnp.asarray(np.linspace(0.01, 30.0, 300001, dtype=np.float32))
def son_anlamli(m):
    p0 = jnp.exp(-m); pk, F, last = p0, p0, jnp.zeros_like(m)
    for i in range(1, oe.SAY_KMAX + 1):
        pk = pk * m / i; Fn = F + pk; last = jnp.where(Fn > F, i, last); F = Fn
    return np.asarray(F), np.asarray(last)
Fson, son = son_anlamli(ms)
ok_tavan = np.any(Fson < 1.0)
def say_u(m, u, duz):   # say'ın tam dalı, u verilerek (sınama için aynı formül)
    p0 = jnp.exp(-m); k = (u > p0).astype(jnp.float32); pk, F, son = p0, p0, jnp.zeros_like(m)
    for i in range(1, oe.SAY_KMAX + 1):
        pk = pk * m / i; Fn = F + pk; k = k + (u > Fn); son = jnp.where(Fn > F, i, son); F = Fn
    return np.asarray(jnp.minimum(k, son) if duz else k)
u = jnp.asarray(np.nextafter(Fson, 2.0).astype(np.float32))   # F_son'un hemen üstü
k0 = say_u(ms, u, False); k1 = say_u(ms, u, True)
sec = Fson < 1.0
check('(8) u > F_son: düzeltmesiz ~81 aykırı, düzeltmeli k ≤ son anlamlı terim', ok_tavan and np.all(k0[sec] >= 60) and np.all(k1 <= son),
      f'F_son < 1 olan m oranı {sec.mean():.3f}; düzeltmesiz en büyük {k0.max():.0f}, düzeltmeli en büyük {k1.max():.0f}')
for m in (3.0, 25.0):
    x = np.asarray(oe.say(jax.random.PRNGKey(81), jnp.full((400000,), m), True))
    check(f'(8) say_duzelt m={m}: ortalama ve varyans m', abs(x.mean() - m) < 4 * np.sqrt(m / 400000) and abs(x.var() / m - 1) < 0.02,
          f'ort {x.mean():.4f}, var {x.var():.4f}')

# ---------------------------------------------------------------- (9) yasak birleşimler → hata
for ad, kw in (("S + 'kopya'", dict(condition='S', yavru_durum='kopya')),
               ("S + 'paylas'", dict(condition='S', yavru_durum='paylas', ic_gurultu='sabit')),
               ("'paylas' iç gürültüsüz", dict(yavru_durum='paylas')),
               ("benzetim_sifirla + 'paylas'", dict(benzetim_sifirla='hep', yavru_durum='paylas', ic_gurultu='sabit')),
               ("'lam' λ'sız", dict(ic_gurultu='lam', perc_scale=None)),
               ('bilinmeyen değer', dict(yavru_durum='kopyala'))):
    try:
        oe.make_engine(dict(pK, nmax=8, **kw)); ok = False
    except ValueError:
        ok = True
    check(f'(9) {ad} → hata', ok)

# ---------------------------------------------------------------- (10) bölünme anında uyuyan birey yok
for yd, ig in ((None, None), ('kopya', None), ('paylas', 'sabit')):
    q = dict(pK, nmax=1500, n0=150, condition='0', yavru_durum=yd, ic_gurultu=ig)
    G, D = genom(q, tohum=10, olcek=1.0)
    Gs = np.repeat(G[None], 150, 0); Gs[:, D['lay']['b_out'][0] + 1] = 0.0   # uyku sık olsun
    st = oe.init_state(q, 10, G_init=Gs)
    a, o = kosu(oe, q, st, 2000, tani=True); o = np.asarray(o)
    check(f'(10) ekoloji yavru_durum={yd}: üreme anında uyuyan ebeveyn yok (nmax dolmadı)',
          o[:, 6].sum() == 0 and o[:, 0].max() < q['nmax'], f'doğum {int(a["births"])}, en çok N {o[:, 0].max():.0f}, ort uyku {o[:, 1].mean():.3f}')
q = dict(pK, nmax=dc.NMAX_TEST, condition='0', ic_gurultu='sabit', yavru_durum='paylas')
Gs = np.repeat(G[None], 100, 0); Gs[:, D['lay']['b_out'][0] + 1] = 0.0
a, o = kosu(oe, q, oe.init_state(q, 12, G_init=Gs), 3000, no_repro=True, tani=True); o = np.asarray(o)
check('(10) benzetim: bölünme anında uyuyan birey yok', o[:, 6].sum() == 0, f'benzetim bölünmesi {int(a["births"])}, ort uyku {o[:, 1].mean():.3f}')

# ---------------------------------------------------------------- (12) ic None + 'kopya' + say_duzelt kapalı → sürüm 10
for lam in (1 / 256, 1.0):
    p = dict(dc.params(lam, kucuk=True), yavru_durum='kopya', ic_gurultu=None, say_duzelt=False)
    G, D = genom(p, tohum=3)
    q = dict(p, nmax=dc.NMAX_TEST, condition='0'); q10 = {k: v for k, v in q.items() if k in o10.DEFAULT_E or k not in oe.DEFAULT_E}
    Gs = np.repeat(G[None], dc.N_KLON, 0); pos = oe.test_pos(q, 778, dc.N_KLON, oe.test_src(q))
    a, oa = kosu(oe, q, oe.init_state(q, 778, G_init=Gs, pos_init=pos, src_init=oe.test_src(q)), 3000, no_repro=True)
    b, ob = kosu(o10, q10, o10.init_state(q10, 778, G_init=Gs, pos_init=pos, src_init=oe.test_src(q)), 3000, no_repro=True)
    fark = esit_durum(a, b)
    check(f"(12) λ={lam:g}: 'kopya', ic None, say_duzelt kapalı → standart sınama ve benzetim sürüm 10 ile birebir",
          not fark and np.array_equal(np.asarray(oa), np.asarray(ob)), f'benzetim bölünmesi {int(a["births"])}' + (f'; farklı {fark}' if fark else ''))

# ---------------------------------------------------------------- (13) T1: benzetim_sifirla
q0, s = zorla(dict(pK), havuz=False, M=256, n=200, yuksek=200)
a0, _ = kosu(oe, q0, s, 1, no_repro=True)
spl = (np.asarray(s['E']) > q0['e_rep']) & np.asarray(s['alive'])
ah, _ = kosu(oe, dict(q0, benzetim_sifirla='hep'), s, 1, no_repro=True)
a_, b_ = oe.layout(q0['H'])[0]['W_in']
ok = all(np.all(np.asarray(ah[k])[spl] == 0) for k in oe.SIFIR_ANAHTAR)
ok &= np.array_equal(np.asarray(ah['Wl'])[spl], np.asarray(s['G'])[spl, a_:b_].reshape(-1, q0['H'], oe.I_IN))
ok &= not np.any(np.asarray(ah['asleep'])[spl]) and not np.any(np.asarray(ah['wake_t'])[spl])
degismez = [k for k in ('E', 'pos', 'bst', 'G', 'age', 'alive') if not np.array_equal(np.asarray(ah[k]), np.asarray(a0[k]))]
obur = [k for k in KISISEL if not np.array_equal(np.asarray(ah[k])[~spl], np.asarray(a0[k])[~spl])]
check("(13) 'hep': bölünenlerde listelenen durumlar sıfır, Wl = W_in(G), uyanık; E, konum, bst değişmez; bölünmeyenler aynı",
      spl.sum() > 0 and ok and not degismez and not obur, f'bölünen {int(spl.sum())}' + (f'; {degismez} {obur}' if degismez or obur else ''))
sayi, top = 0, 0
for t in range(20):
    q0, s = zorla(dict(pK), havuz=False, M=256, n=200, yuksek=200, tohum=100 + t)
    ay, _ = kosu(oe, dict(q0, benzetim_sifirla='yari'), s, 1, no_repro=True)
    spl = (np.asarray(s['E']) > q0['e_rep']) & np.asarray(s['alive'])
    sf = spl & np.all(np.asarray(ay['wp']) == 0, 1)
    sayi += int(sf.sum()); top += int(spl.sum())
pay = sayi / top; ga = 1.96 * np.sqrt(0.25 / top)
check("(13) 'yari': sıfırlanan pay ½ (binom %95 aralığında)", abs(pay - 0.5) < ga, f'{sayi}/{top} = {pay:.3f} ± {ga:.3f}')
check('(13) None: sürüm 10 ile birebir', True, 'sınama (1) ve (12) kapsar')

# ---------------------------------------------------------------- (14) R20-1: havuzlarda rastgele yuvarlama (§24.64)
def havuz_eski(key, a, b, tau, pre, kh):   # yuvarlamasız hâl, aynı anahtar akışı (§24.62'deki havuz_adim)
    k1, k2, k3, k4 = jax.random.split(key, 4); t = jnp.tanh(pre)
    return (np.asarray(a - oe.binom(k1, a, tau) + oe.say(k2, kh * tau * jnp.maximum(t, 0.0), True)),
            np.asarray(b - oe.binom(k3, b, tau) + oe.say(k4, kh * tau * jnp.maximum(-t, 0.0), True)))
def paylas_eski(key, a, b):
    k1, k2 = jax.random.split(key)
    Ba = oe.binom(k1, a, jnp.full_like(a, 0.5)); Bb = oe.binom(k2, b, jnp.full_like(b, 0.5))
    return tuple(np.asarray(v) for v in (2.0 * Ba, 2.0 * Bb, 2.0 * (a - Ba), 2.0 * (b - Bb)))
tamsayi = lambda x: np.all(x == np.round(x))
rng = np.random.default_rng(14); n = 400000; kh = 400.0; key = jax.random.PRNGKey(14)
a0 = jnp.asarray(rng.integers(0, 800, (n, 1)).astype(np.float32)); b0 = jnp.asarray(rng.integers(0, 800, (n, 1)).astype(np.float32))
pre = jnp.asarray(rng.normal(0, 1, (n, 1)).astype(np.float32)); tau = jnp.asarray(rng.uniform(0.02, 0.98, (n, 1)).astype(np.float32))
a1, b1 = (np.asarray(v) for v in oe.havuz_adim(key, a0, b0, tau, pre, kh, True)); ae, be = havuz_eski(key, a0, b0, tau, pre, kh)
gauss = ~((ae == np.round(ae)) & (be == np.round(be)))
check('(14) havuz_adim (κ_h = 400, Gauss dalı dahil): havuzlar tam sayı ve ≥ 0', tamsayi(a1) and tamsayi(b1) and a1.min() >= 0 and b1.min() >= 0,
      f'yuvarlamasız hâlde tam sayı olmayan pay {gauss.mean():.3f}')
ok = all(np.all((x1 == np.floor(xe)) | (x1 == np.floor(xe) + 1)) and np.array_equal(x1[xe == np.round(xe)], xe[xe == np.round(xe)])
         for x1, xe in ((a1, ae), (b1, be)))
check('(14) havuz_adim: sonuç ⌊x⌋ ya da ⌊x⌋ + 1; tam sayı x\'te x\'in kendisi (k1…k4 akışları değişmedi)', ok and gauss.mean() > 0.05)
f = ae - np.floor(ae); d = a1 - ae; vb = (f * (1 - f)).mean()
check('(14) havuz_adim: yuvarlama yansız (E[fark] = 0), varyansı E[f(1 − f)] ≤ ¼', abs(d.mean()) < 4 * d.std() / np.sqrt(n) + 1e-7
      and abs(d.var() / vb - 1) < 0.03 and vb <= 0.25, f'ortalama fark {d.mean():.1e}, var {d.var():.4f} / {vb:.4f}')
# tam dal: bütün ortalamalar ≤ 30 → yuvarlama etkisiz, bayt düzeyinde aynı
a0t = jnp.asarray(rng.integers(0, 60, (n, 1)).astype(np.float32)); b0t = jnp.asarray(rng.integers(0, 60, (n, 1)).astype(np.float32))
taut = jnp.asarray(rng.uniform(0.02, 0.29, (n, 1)).astype(np.float32))
a1t, b1t = (np.asarray(v) for v in oe.havuz_adim(key, a0t, b0t, taut, pre, 100.0, True)); aet, bet = havuz_eski(key, a0t, b0t, taut, pre, 100.0)
check('(14) havuz_adim tam dalda (κ_h = 100, ortalamalar ≤ 30): yuvarlamasız hâlle bayt düzeyinde aynı',
      np.array_equal(a1t, aet) and np.array_equal(b1t, bet))
# paylas_bol: Gauss dalı (n = 301, 257) ve tam dal (37, 11)
a = jnp.full((n, 1), 301.0); b = jnp.full((n, 1), 257.0)
ya, yb, ea, eb = (np.asarray(v) for v in oe.paylas_bol(jax.random.PRNGKey(141), a, b))
hy = (ya - yb) / 100.0; he = (301 - 257) / 100.0; vb = 558 / 100.0 ** 2
check("(14) paylas_bol Gauss dalında: havuzlar tam sayı ve çift, yavru + ebeveyn = 2n, ≥ 0",
      tamsayi(ya) and np.all(ya % 2 == 0) and np.all(yb % 2 == 0) and np.all(ya + ea == 602) and np.all(yb + eb == 514)
      and min(ya.min(), yb.min(), ea.min(), eb.min()) >= 0)
check("(14) paylas_bol Gauss dalında: E[yavru h] = ebeveyn h, var(yavru h) ≈ (a + b)/κ_h² (yuvarlama eki < %1)",
      abs(hy.mean() - he) < 4 * np.sqrt(vb / n) and abs(hy.var() / vb - 1) < 0.02, f'{hy.mean():.4f} / {he:.4f}; oran {hy.var() / vb:.4f}')
a = jnp.full((n, 1), 37.0); b = jnp.full((n, 1), 11.0); k = jax.random.PRNGKey(142)
yeni_ = [np.asarray(v) for v in oe.paylas_bol(k, a, b)]; eski_ = paylas_eski(k, a, b)
check('(14) paylas_bol tam dalda: yuvarlamasız hâlle bayt düzeyinde aynı', all(np.array_equal(x, y) for x, y in zip(yeni_, eski_)))
# motorda: A1 ayarı ('lam' λ = 4, κ_h = 400; 'paylas'), ekoloji ve benzetim
for ad, kw, nr in (("ekoloji 'lam' λ=4 'paylas', 400 adım", dict(nmax=600, n0=150), False),
                   ("standart sınama benzetimi 'sabit' 'paylas', 1500 adım", dict(nmax=dc.NMAX_TEST), True)):
    lamq = 4.0 if 'lam' in ad else 1.0
    q = dict(dc.params(lamq, kucuk=True), condition='0', yavru_durum='paylas', ic_gurultu='lam' if 'lam' in ad else 'sabit', **kw)
    G, D = genom(q, tohum=14, olcek=1.0)
    st = oe.init_state(q, 14, G_init=np.repeat(G[None], q['n0'] if not nr else 100, 0))
    a, o = kosu(oe, q, st, 400 if not nr else 1500, no_repro=nr)
    A, B = np.asarray(a['a']), np.asarray(a['b']); al = np.asarray(a['alive']); khq = oe.kappa_h(q)
    check(f'(14) motorda {ad}: havuzlar tam sayı, ≥ 0, h = (a − b)/κ_h', tamsayi(A) and tamsayi(B) and A.min() >= 0 and B.min() >= 0
          and np.allclose(np.asarray(a['h'])[al], ((A - B) / khq)[al], atol=1e-6),
          f'doğum/bölünme {int(a["births"])}, en büyük havuz {max(A.max(), B.max()):.0f}')

# ---------------------------------------------------------------- (11) hız
if not HIZLI:
    p = dc.params(1 / 16); q = dict(p, nmax=dc.NMAX_TEST); G, D = genom(q, tohum=2)
    Gs = np.repeat(G[None], dc.N_KLON, 0)
    def sure(mod, qq):
        eng = mod.make_engine(qq, no_repro=True); f = jax.jit(lambda s: eng['chunk'](s, 500))
        st = mod.init_state(qq, 777, G_init=Gs); jax.block_until_ready(f(st))
        t0 = time.time(); jax.block_until_ready(f(st)); return time.time() - t0
    t10 = sure(o10, q); t11 = sure(oe, q)
    tA = sure(oe, dict(q, ic_gurultu='sabit', yavru_durum='paylas', say_duzelt=True))
    check('(11) hız (betimsel; 500 adım, 100 klon, CPU)', True,
          f'sürüm 10 {t10:.2f} sn; sürüm 11 kapalı {t11:.2f} sn ({t11 / t10:.2f}×); A1B1 ayarı {tA:.2f} sn ({tA / t10:.2f}×)')

n_ok = sum(o for _, o in SONUC)
print(f'\n{n_ok}/{len(SONUC)} geçti')
sys.exit(0 if n_ok == len(SONUC) else 1)
