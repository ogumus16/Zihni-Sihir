"""o6_istila.py sürüm 5 sınamaları (sürüm 4'ün 88'i yeni adlarla; 11: §24.122 kopya oranı, klasör, tek ↔ toplu yol; kapının kendisi test_kapi_kisa.py'de).
FMA'sız koşar (sınama 8 ve 11f bayt/sayım eşitliği ister). Sürüm 4 sınamaları (sürüm 3 sınamaları + §24.84 C: 3i, 4b, 4c, 4l, 6f, 6g, 10a–10e; (§24.46 C8: 1–5; §24.49 B6: 6–7; §24.56 E, §24.71 K2, §24.79: 2k–2m, 3k–3n, 4h–4k,
5k, 6e, 7c–7f, 8, 9). Küçük gölette ve CPU'da; sonuçlar veri değildir.
Çalıştırma: python test_o6_istila.py   (o6_istila_v2.py ve o6_jax_e_v10.py aynı klasörde olmalı; sınama 8)"""
import contextlib, glob, io, json, math, os, shutil, sys, tempfile
os.environ.setdefault('XLA_FLAGS', '--xla_cpu_max_isa=SSE4_2')
import numpy as np
import jax, jax.numpy as jnp
import o6_jax_e as oe
import o6_degerC as dc
import o6_istila as I

SONUC = []


def chk(ad, kosul, bilgi=''):
    SONUC.append(bool(kosul)); print(f'[{"GEÇTİ" if kosul else "KALDI"}] {ad} {bilgi}', flush=True)


def reddedilir(argv, metin=None):
    try:
        I.main(argv)
    except SystemExit as e:
        return e.code not in (0, None) and (metin is None or metin in str(e.code))
    return False


a = dict(I.AYAR); a.update(I.KUCUK)
lam = 4.0
q = I.params(lam, kucuk=True, nakil='kopya'); qs = I.params(lam, kucuk=True, nakil='sifir')
D = dc.duzen(q); lay, _ = oe.layout(q['H']); nt = lay['neutral'][0]; a_, b_ = lay['W_in']
chk('0a kopya ayarı: yavru_durum kopya, öbür bayraklar kapalı; sifir ayarı: hepsi kapalı',
    q['yavru_durum'] == 'kopya' and q['ic_gurultu'] is None and q['say_duzelt'] is False and q['benzetim_sifirla'] is None
    and all(qs[k] in (None, False) for k in I.BAYRAK_ADLARI))
# sentetik genomlar: belleksiz kinezis ve bellekli EMA (A0B0 genomlarının yerine; yalnızca sınama)
G_bz = dc.kinezis(q, D, -4, -1, 1).astype(np.float32); G_bl = dc.ema(q, D, 0.5, 0.01, 20, -1, 1).astype(np.float32)
gen = {'belleksiz': G_bz, 'bellekli': G_bl}
s, kay = I.denge(q, G_bz, a['ilk_tohum'], a)
chk('0b denge (sürüm 11, kopya) çalışıyor ve yerleşik yaşıyor', kay['N_son'] >= a['m'], f"N_son {kay['N_son']}")
sb, kayb = I.denge(q, G_bl, a['ilk_tohum'], a)          # bellekli yerleşik (h ≠ 0)

# ---- 1. istilacı = yerleşik, nakil 'yok' ve anahtar değişimi kapalı: toplam N çatalsızla birebir
F = I.fonksiyonlar(q, a['goz']); s1 = s; tek = []
for _ in range(a['istila_adim'] // a['goz']):
    s1, n = F['tek'](s1); tek.append(int(n))
r = I.istila(q, s, G_bz, a['ilk_tohum'], a['R'], a, nakil='yok', anahtar=False)
top = r['n'].sum(-1).astype(int)          # (gözlem, R)
chk('1a çatallı toplam N = çatalsız (her kopya, her gözlem)', all((top[:, k] == np.array(tek)).all() for k in range(a['R'])),
    f'çatalsız son {tek[-1]}, çatallı son {top[-1].tolist()}')
r_on = I.istila(q, s, G_bz, a['ilk_tohum'], a['R'], a, nakil='kopya', anahtar=True)
chk('1b kopya nakli ve anahtar açıkken yörünge ayrışıyor (sınama duyarlı)', not (r_on['n'].sum(-1).astype(int)[:, 0] == np.array(tek)).all())

# ---- 2. çatal: etiketler, seçim, nakil kuralları
for kip, st0 in (('kopya', sb), ('sifir', sb)):
    al0 = np.asarray(st0['alive']); G0 = np.asarray(st0['G'])
    for kol, Gi in (('kontrol', G_bl), ('sinanan', G_bz)):
        c, idx = I.catal(q, st0, Gi, a['ilk_tohum'], 1, a['m'], nakil=kip)
        G1 = np.asarray(c['G']); lab = G1[:, nt]; al = np.asarray(c['alive'])
        degisen = np.flatnonzero((G1 != G0).any(1))
        chk(f'2a [{kip} {kol}] +1 etiketli canlı = m, −1 etiketli = önceki − m',
            int((al & (lab > 0)).sum()) == a['m'] and int((al & (lab < 0)).sum()) == int(al0.sum()) - a['m'])
        chk(f'2c [{kip} {kol}] seçilenler canlı yerleşikti, tekrar yok', len(set(idx)) == a['m'] and al0[idx].all() and (G0[idx, nt] < 0).all())
        gi = Gi.copy(); gi[nt] = 1.0
        chk(f'2d [{kip} {kol}] seçilenlerin genomu istilacınınki; başka genom değişmedi',
            np.allclose(G1[idx], gi) and set(degisen) <= set(idx.tolist()))
        Wl = np.asarray(c['Wl']); Wl0 = np.asarray(st0['Wl'])
        if kip == 'sifir':
            ok = np.allclose(Wl[idx], gi[a_:b_].reshape(q['H'], oe.I_IN))
            ok &= all(np.all(np.asarray(c[k])[idx] == 0) for k in oe.SIFIR_ANAHTAR)
            chk(f'2f [sifir {kol}] yenidoğan durumu (Wl = W_in, SIFIR_ANAHTAR = 0)', ok)
        else:
            beklenen = np.clip(Wl0[idx] + (np.clip(gi[a_:b_], -5, 5) - np.clip(G0[idx][:, a_:b_], -5, 5)).reshape(-1, q['H'], oe.I_IN), -5, 5)
            ok = np.allclose(Wl[idx], beklenen, atol=0, rtol=0)
            ok &= all(np.array_equal(np.asarray(c[k])[idx], np.asarray(st0[k])[idx]) for k in oe.KOPYA_ANAHTAR)
            yk = oe.yavru_kopya({k: jnp.asarray(np.asarray(st0[k])[idx]) for k in oe.KOPYA_ANAHTAR + ('Wl',)},
                                jnp.asarray(G1[idx]), jnp.asarray(G0[idx]), q['H'])
            ok &= np.array_equal(np.asarray(yk['Wl']), Wl[idx])
            chk(f'2f [kopya {kol}] Wl formülü (§24.63) ve oe.yavru_kopya ile aynı; KOPYA_ANAHTAR yerleşikten', ok)
        ok = (~np.asarray(c['asleep'])[idx]).all() and (np.asarray(c['wake_t'])[idx] == 0).all() and (np.asarray(c['age'])[idx] == 0).all()
        chk(f'2g [{kip} {kol}] uyanık, wake_t 0, yaş 0', ok)
        korunan = all(np.array_equal(np.asarray(c[k])[idx], np.asarray(st0[k])[idx]) for k in ('E', 'pos', 'head', 'bst'))
        obur = np.setdiff1d(np.arange(len(al0)), idx)
        korunan &= all(np.array_equal(np.asarray(c[k])[obur], np.asarray(st0[k])[obur]) for k in ('Wl', 'h', 'E', 'age', 'G', 'z_prev'))
        chk(f'2h [{kip} {kol}] E, konum, yön, bst korunur; öbür bireyler değişmez; anahtar fold_in(1001)', korunan
            and np.array_equal(np.asarray(c['key']), np.asarray(jax.random.fold_in(st0['key'], 1001))))
_, i1 = I.catal(q, s, G_bz, a['ilk_tohum'], 1, a['m']); _, i2 = I.catal(q, s, G_bl, a['ilk_tohum'], 1, a['m'])
_, i3 = I.catal(q, s, G_bz, a['ilk_tohum'], 2, a['m'])
chk('2i iki kolda aynı bireyler seçilir, kopyalar arasında farklı', np.array_equal(i1, i2) and not np.array_equal(i1, i3))
# 2k §24.56 E: kopya kipinde kontrol kolu, yaş ve uyanıklık (ve nötr etiket, anahtar) dışında çatalsız durumla birebir
c, idx = I.catal(q, sb, G_bl, a['ilk_tohum'], 1, a['m'], nakil='kopya', anahtar=False)
haric = {'age', 'asleep', 'wake_t', 'G'}
fark = [k for k in sb if k not in haric and not np.array_equal(np.asarray(c[k]), np.asarray(sb[k]))]
Gfark = np.flatnonzero((np.asarray(c['G']) != np.asarray(sb['G'])).any(0))
chk('2k kopya kontrol kolu: yaş, uyanıklık ve nötr etiket dışında çatalsız durumla birebir (§24.56 E)',
    not fark and list(Gfark) == [nt], f'farklı alanlar {fark}, farklı gen sütunları {Gfark.tolist()}')
# 2l sınırlılık: |W_in| > 5 olan yerleşikte kopya kontrolü Wl'yi ±5'e kırpar (çatalsız Wl kırpılmamış W_in; §24.79 R)
Gb = G_bl.copy(); Gb[a_] = 7.0
sx = dict(sb); Gm = np.asarray(sb['G']).copy(); Gm[np.asarray(sb['alive']), a_] = 7.0
Wm = np.asarray(sb['Wl']).copy(); Wm[np.asarray(sb['alive']), 0, 0] = 7.0
sx['G'] = jnp.asarray(Gm); sx['Wl'] = jnp.asarray(Wm)
c, idx = I.catal(q, sx, Gb, a['ilk_tohum'], 1, a['m'], nakil='kopya', anahtar=False)
chk('2l |W_in| = 7 olan yerleşikte kopya kontrolü Wl[0,0]\'ı 5\'e kırpar (bilinen asimetri; A0B0\'da |W_in| ≤ 2,6)',
    np.all(np.asarray(c['Wl'])[idx, 0, 0] == 5.0) and np.all(np.asarray(sx['Wl'])[idx, 0, 0] == 7.0))
# 2m geçersiz nakil kipi
try:
    I.catal(q, s, G_bz, a['ilk_tohum'], 1, a['m'], nakil='yanlis'); ok = False
except ValueError:
    ok = True
chk('2m geçersiz nakil kipi reddedilir', ok)

# ---- 3. kestirici ve aralıklar (sentetik)
chk('3a r̂: Σ = R·m -> 0', abs(I.r_hat(80, 8, 10, 1000)) < 1e-12)
chk('3b r̂: iki katı, W = 1000 -> ln 2', abs(I.r_hat(160, 8, 10, 1000) - math.log(2)) < 1e-12)
chk('3c r̂: W = 2000 -> ölçek 1000/W', abs(I.r_hat(160, 8, 10, 2000) - math.log(2) / 2) < 1e-12)
chk('3d r̂: tükenme (Σ = 0) -> 0,5 düzeltmesi', abs(I.r_hat(0, 8, 10, 1000) - math.log(0.5 / 80)) < 1e-12)
chk('3e r̂: Σ = 1 düzeltilmez', abs(I.r_hat(1, 8, 10, 1000) - math.log(1 / 80)) < 1e-12)
sent = dict(adim=[500, 1000], n=np.array([[[9, 0], [11, 0]], [[0, 0], [30, 0]]], float))   # (gözlem, R=2, etiket)
chk('3f r_istila havuzlar (kopya başına log oran değil)', abs(I.r_istila(sent, 2, 10, 1000) - math.log(30 / 20)) < 1e-12)
ga = I.bootstrap_ga([0.1, 0.2, 0.3, 0.4], 10000, 0)
chk('3g bootstrap aralığı ortalamayı içerir, verinin içinde', ga[0] < 0.25 < ga[1] and 0.1 <= ga[0] and ga[1] <= 0.4, str(ga))
chk('3h bootstrap aynı tohumla birebir', ga == I.bootstrap_ga([0.1, 0.2, 0.3, 0.4], 10000, 0))
H20 = 20 / 1.32 * 3600                                    # 20 birimin saniyesi (~15,15 saat)
chk('3i λ kümesi kuralı (§24.81 A4, birim): 7 λ → 4 λ → {1/256, 4}; sınır 20 birim, kenar dahil',
    I.lambda_kumesi(1, 1, 1) == (list(I.LAMBDALAR), False) and I.lambda_kumesi(H20, 1, 1) == (list(I.LAMBDALAR), False)
    and I.lambda_kumesi(H20 * 1.01, 1, 1) == (list(I.GERI_CEKILME), False)
    and I.lambda_kumesi(H20 * 2, H20 * 1.01, H20) == (list(I.KILITLI_LAMBDALAR), False)      # §24.107: 2 λ sınırın içinde
    and I.lambda_kumesi(H20 * 2, H20 * 1.5, H20 * 1.01) == (list(I.KILITLI_LAMBDALAR), True)
    and I.BIRIM_SINIRI == 20 and I.EN_COK_PARCA == 6 and I.BIRIM_SAAT == 1.32)


def sahte_seri(n0):
    return dict(adim=[100, 200, 300], n=[[[n0, 5]], [[n0, 5]], [[n0, 5]]])


d1 = dict(disarida=None, kontrol=dict(seri=sahte_seri(3), r_hat={'100': 0.0, '200': 0.0, '300': 0.0}),
          sinanan=dict(seri=sahte_seri(0), r_hat={'100': 0.5, '200': 0.1, '300': 0.0}))
d2 = dict(disarida=None, kontrol=dict(seri=sahte_seri(2), r_hat={'100': 0.1, '200': 0.0, '300': 0.0}),
          sinanan=dict(seri=sahte_seri(4), r_hat={'100': 0.4, '200': 0.1, '300': 0.0}))
d3 = dict(disarida='tukendi')
oz = I.ozet([d1, d2, d3], a, ('kontrol', 'sinanan'))
chk('3j özet: Δ eşleştirilmiş, dışarıda kalan sayılmaz, aralık genişliği', abs(oz['W100']['Delta_ort'] - 0.4) < 1e-12
    and oz['disarida'] == 1 and oz['W100']['ayirt_edildi'] and not oz['W300']['ayirt_edildi']
    and abs(oz['W100']['GA90_genislik'] - (oz['W100']['Delta_GA90'][1] - oz['W100']['Delta_GA90'][0])) < 1e-12)
x = [0.5, 0.3]; h = 6.313751514675 * np.std(x, ddof=1) / math.sqrt(2)
chk('3k t aralığı = ortalama ± t(0,95; n − 1)·s/√n; özette yan yana',
    np.allclose(I.t_ga(x), [0.4 - h, 0.4 + h]) and np.allclose(oz['W100']['Delta_GA90_t'], [0.4 - h, 0.4 + h])
    and 'ayirt_edildi_t' in oz['W100'] and math.isnan(I.t_ga([1.0])[0]))
from scipy.stats import t as _t
chk('3l T95 tablosu scipy.stats.t.ppf(0,95; 1..47) ile aynı (1e-10)',
    len(I.T95) == 47 and all(abs(I.T95[d - 1] - _t.ppf(0.95, d)) < 1e-10 for d in range(1, 48)))
chk('3m tükenen: W\'de havuzlanmış istilacı 0 olan dengeler (dışarıdakiler sayılmaz)',
    oz['W100']['tukenen_sinanan'] == 1 and oz['W100']['tukenen_kontrol'] == 0)
# 3n K2 (§24.71): E = 48, Δ = 0 sahte veride iki yöntemin %90 kapsamı (B = 2000 yeniden örnekleme, 4000 yineleme)
rng = np.random.default_rng(12345); kb = kt = 0; NY = 4000
for _ in range(NY):
    xx = rng.normal(0.0, 1.0, 48)
    g1 = I.bootstrap_ga(xx, 2000, int(rng.integers(1 << 30))); g2 = I.t_ga(xx)
    kb += g1[0] <= 0 <= g1[1]; kt += g2[0] <= 0 <= g2[1]
se = math.sqrt(0.9 * 0.1 / NY)
chk('3n K2 kapsamı, normal, E = 48: bootstrap ~0,885 (D-013), t ~0,90 (±3 SH)',
    abs(kb / NY - 0.885) < 3 * se + 0.005 and abs(kt / NY - 0.90) < 3 * se, f'bootstrap {kb / NY:.4f}, t {kt / NY:.4f} (SH {se:.4f})')
kb2 = kt2 = 0
for _ in range(NY):
    xx = rng.lognormal(0.0, 1.0, 48) - math.exp(0.5)            # sağa çarpık, ortalama 0
    g1 = I.bootstrap_ga(xx, 2000, int(rng.integers(1 << 30))); g2 = I.t_ga(xx)
    kb2 += g1[0] <= 0 <= g1[1]; kt2 += g2[0] <= 0 <= g2[1]
print(f'      betimsel: çarpık (lognormal σ = 1), E = 48: bootstrap {kb2 / NY:.4f}, t {kt2 / NY:.4f}', flush=True)
KAPSAM = dict(normal=dict(bootstrap=kb / NY, t=kt / NY), carpik=dict(bootstrap=kb2 / NY, t=kt2 / NY), yineleme=NY, B=2000)

# ---- 4 ve 5. uçtan uca (--kucuk) ve künye
tmp = tempfile.mkdtemp(); gir = os.path.join(tmp, 'A0B0'); cik = os.path.join(tmp, 'T2k'); gun = os.path.join(tmp, 'gunluk')
os.makedirs(gir)
for L in (1 / 256, 4.0):
    with open(os.path.join(gir, f'df_lam{L:g}.json'), 'w') as f:
        json.dump(dict(G_belleksiz_genom=G_bz.tolist(), G_ozgun_bellekli_genom=G_bl.tolist()), f)
I._F.clear()
chk('5a pilot aşaması yok', reddedilir(['--asama', 'pilot', '--nakil', 'kopya', '--girdi', gir, '--cikti', cik, '--kucuk']))
kos0 = ['--asama', 'kos', '--nakil', 'kopya', '--girdi', gir, '--cikti', cik, '--kucuk', '--lambdalar', '4', '--gunluk', gun]
I.main(kos0)
ana = sorted(f for f in os.listdir(cik) if f.startswith('istila_s5_lam'))
chk('5d ana koşu: istila_<λ>_<yerlesik>.json, iki yerleşik, ara dosya kalmadı, günlük sonuç klasöründe değil',
    ana == ['istila_s5_lam4_bellekli.json', 'istila_s5_lam4_belleksiz.json'] and not any(f.endswith('.log') for f in os.listdir(cik)))
with open(os.path.join(cik, 'istila_s5_lam4_belleksiz.json')) as f:
    d = json.load(f)
e0 = d['dengeler'][0]
c5 = ('N_seri', 'N_ort', 'dogum', 'devir_suresi', 'demografik_kusak', 'kimyasal_giris', 'C_toplam', 'C_disk')
chk('5e C5 kayıtları ve iki kol', all(k in e0 for k in c5) and 'kontrol' in e0 and 'sinanan' in e0)
sr = e0['kontrol']['seri']
chk('5f gözlem serileri (n, E, uzaklık, C) ve boyutlar', all(k in sr for k in ('n', 'E', 'uzaklik', 'C_toplam', 'C_disk'))
    and np.asarray(sr['n']).shape == (a['istila_adim'] // a['goz'], a['R'], 2))
chk('5h özet W: bootstrap ve t aralıkları, genişlikler, tükenen sayıları',
    all(k in d['ozet'][f"W{a['W']}"] for k in ('Delta_GA90', 'GA90_genislik', 'Delta_GA90_t', 'GA90_t_genislik',
                                                'tukenen_kontrol', 'tukenen_sinanan')))
mt = os.path.getmtime(os.path.join(cik, 'istila_s5_lam4_belleksiz.json'))
gl1 = sorted(glob.glob(os.path.join(gun, 'kos_*.log'))); s1 = open(gl1[0], encoding='utf-8').read()
I.main(kos0)
chk('5i biten hücre yeniden koşulmaz', os.path.getmtime(os.path.join(cik, 'istila_s5_lam4_belleksiz.json')) == mt)
gl2 = sorted(glob.glob(os.path.join(gun, 'kos_*.log'))); tum = ''.join(open(x, encoding='utf-8').read() for x in gl2)
chk('5k günlük: başlama zamanlı ad (kos_<UTC>Z.log), ikinci çağrı öncekini silmez',
    len(gl1) == 1 and os.path.basename(gl1[0]).endswith('Z.log') and ':' not in os.path.basename(gl1[0])
    and s1 in tum and tum.count('kart ') == 2 and 'yazıldı: istila_s5_lam4_belleksiz.json' in s1)
# 4. künye
ks = d['kosul']
chk('4a kosul alanı eksiksiz', all(k in ks for k in I.KOSUL_ANAHTARLARI), str([k for k in I.KOSUL_ANAHTARLARI if k not in ks]))
chk('4b halka A0B0, tanı T2_kopya, nakil kopya, sürüm 5, motor 12, yol toplu', ks['halka'] == 'A0B0' and ks['tani'] == 'T2_kopya'
    and ks['nakil'] == 'kopya' and ks['surum'] == 5 and ks['motor_surumu'] == 12 and ks['yol'] == 'toplu')
chk('4c kod özetleri altı dosya (kunye_ortak ve kapi_kisa dahil), girdi özeti', set(ks['kod']) == {'o6_istila.py', 'o6_jax_e.py', 'o6_degerC.py',
                                                                                    'o6_kademe1.py', 'kunye_ortak.py', 'kapi_kisa.py'}
    and list(ks['girdi']) == ['df_lam4.json'])
chk('4d tohumlar 801’den, R, m, W, E', ks['tohumlar'] == [801, 802] and ks['R'] == a['R'] and ks['m'] == a['m']
    and ks['W'] == a['W'] and ks['E'] == 2 and len(d['dengeler']) == 2 and ks['surdurme'] == [])
chk('4e motor özeti KOD_LISTESI ile aynı (sürüm 12)', all(ks['kod'][f] == h for f, h in I.BEKLENEN_OZET.items()))
src = open(I.__file__, encoding='utf-8').read()
pr = [l for l in src.splitlines() if ('print(' in l or 'satir(' in l) and not l.lstrip().startswith('def ')]
yasak = ('r_hat', 'Delta', 's_birlesik', 'ozet(', 'GA90', 'tukenen')
chk('4f ilerleme satırları sonuç sayısı taşımıyor', not any(y in l for l in pr for y in yasak))
chk('4g ana ayar: E = 48, R = 8, dengeler 801–848', I.AYAR['E'] == 48 and I.AYAR['R'] == 8 and I.AYAR['ilk_tohum'] == 801)
chk('4h bayraklar künyede: yavru_durum kopya, öbürleri kapalı', ks['bayraklar'] == dict(ic_gurultu=None, yavru_durum='kopya',
                                                                                    say_duzelt=False, benzetim_sifirla=None))
chk('4i ortam künyesi: kart (device_kind), platform, jax, jaxlib, XLA_FLAGS, matmul, python',
    ks['aygit'] == jax.devices()[0].device_kind and ks['platform'] == 'cpu' and ks['jax_surumu'] == jax.__version__
    and ks['jaxlib_surumu'] and 'xla_flags' in ks and 'matmul_hassasiyeti' in ks and ks['python_surumu'])
import kunye_ortak as ko
chk('4l ortak künye: ortam alt sözlüğü ORTAK_ADLAR; sürüm 3 adlarıyla aynı değerler; sürdürme alanlarında NumPy, matmul, CUDA',
    set(ks['ortam']) == set(ko.ORTAK_ADLAR) and ko.normal(ks, 'istila') == {k: v for k, v in ks['ortam'].items()
                                                                           if k in ko.AILELER['istila']}
    and {'numpy_surumu', 'matmul_hassasiyeti', 'cuda_eklentisi'} <= set(I.ORTAM_ALANLARI))
chk('4j argv ve ham λ dizgesi künyede; λ kanonik', ks['argv'][1:] == kos0 and ks['lam_dizge'] == '4' and ks['lam'] == 4.0)
chk('4k λ₁ dizgesi kanonik değere eşlenir (0.000976562 -> 1/1024)', I.eslem(0.000976562) == 1 / 1024 and I.eslem(1 / 1024) == 1 / 1024)

# ---- 6. kayıt noktası: kesilip sürdürülen koşu kesintisiz koşuyla birebir
cik2 = os.path.join(tmp, 'T2_parca'); kos = ['--asama', 'kos', '--nakil', 'kopya', '--girdi', gir, '--cikti', cik2, '--kucuk',
                                              '--lambdalar', '4', '--yerlesikler', 'belleksiz', '--E', '3']
I.main(kos + ['--en_cok_denge', '1'])
p1 = os.path.join(cik2, 'istila_s5_lam4_belleksiz.parca.json')
with open(p1) as f:
    pp = json.load(f)
chk('6a bütçe dolunca ara dosya kalır, son dosya yazılmaz', len(pp['dengeler']) == 1
    and not os.path.exists(os.path.join(cik2, 'istila_s5_lam4_belleksiz.json')))
I.main(kos + ['--en_cok_denge', '1'])
I.main(kos)
with open(os.path.join(cik2, 'istila_s5_lam4_belleksiz.json')) as f:
    dp = json.load(f)
cik3 = os.path.join(tmp, 'T2_tam'); I.main(kos[:7] + [cik3] + kos[8:])
with open(os.path.join(cik3, 'istila_s5_lam4_belleksiz.json')) as f:
    dt = json.load(f)


def soy(x):
    x = json.loads(json.dumps(x)); [x['kosul'].pop(k) for k in ('baslama_utc', 'surdurme', 'argv')]; return x


chk('6b sürdürülen = kesintisiz (baslama_utc, surdurme, argv hariç)', soy(dp) == soy(dt))
sd = dp['kosul']['surdurme']
chk('6c sürdürmeler künyede (ilk_denge 1, 2; ortam alanları ve argv), ara dosya silindi',
    [x['ilk_denge'] for x in sd] == [1, 2] and all(all(k in x for k in I.ORTAM_ALANLARI + ('argv', 'utc')) for x in sd)
    and not os.path.exists(p1) and dt['kosul']['surdurme'] == [])
kos_l = kos[:10] + [str(1 / 256)] + kos[11:]
I.main(kos_l[:-1] + ['2', '--en_cok_denge', '1'])   # E = 2 ile yarım kalan hücre
chk('6d farklı E ile sürdürme reddedilir', reddedilir(kos_l[:-1] + ['3'], 'uyuşmuyor'))
chk('6d2 farklı nakil kipiyle sürdürme reddedilir', reddedilir(kos_l[:3] + ['sifir'] + kos_l[4:-1] + ['2'], 'uyuşmuyor'))
# 6e sürdürmede ortam farkı (ana koşu): kayıt noktasının kartı farklıysa durur (hesaplamadan önce)
cik4 = os.path.join(tmp, 'T2_ortam'); os.makedirs(cik4)
ks_y = I._json(I.kosul('kos', 4.0, '4', 'belleksiz', [801], 8, 10, 1000, 1, {}, I.AYAR, False, 'kopya',
                       I.params(4.0, False, 'kopya'), I.ortam(), ['x']))
ks_e = dict(ks_y, aygit='NVIDIA L4')
I.yaz(cik4, 'h.parca', dict(kosul=ks_e, kollar=['kontrol', 'sinanan'], dengeler=[]))
try:
    I.hucre(4.0, 'belleksiz', gen, ks_y, dict(I.AYAR, E=1), ('kontrol', 'sinanan'), False, cik4, 'h'); ok = False
except SystemExit as e:
    ok = 'ortamı ilk başlatmadan farklı' in str(e.code)
chk('6e ana koşuda sürdürme ortamı (kart) farklıysa durur (tür (1))', ok)
for ad_, alan, deger in (('6f', 'numpy_surumu', '0.0.0'), ('6g', 'matmul_hassasiyeti', 'highest')):
    I.yaz(cik4, 'h.parca', dict(kosul=dict(ks_y, **{alan: deger}), kollar=['kontrol', 'sinanan'], dengeler=[]))
    try:
        I.hucre(4.0, 'belleksiz', gen, ks_y, dict(I.AYAR, E=1), ('kontrol', 'sinanan'), False, cik4, 'h'); ok = False
    except SystemExit as e:
        ok = 'ortamı ilk başlatmadan farklı' in str(e.code) and alan in str(e.code)
    chk(f'{ad_} sürdürmede {alan} farkı durdurur (D-015 m. 2 (b))', ok)

# ---- 10. parça kaydı ve bütçe sınırı (§24.81 A3–A5)
pl = json.load(open(os.path.join(cik2, I.PARCA_DOSYASI)))
chk('10a parcalar.json: hesap yapan dört çağrı dört parça (6b üç, 6d bir; reddedilenler açmaz); süre > 0, ortam, argv',
    len(pl) == 4 and [x['no'] for x in pl] == [1, 2, 3, 4]
    and all(x['sure_s'] > 0 and all(k in x for k in I.ORTAM_ALANLARI + ('argv', 'baslama_utc', 'son_utc')) for x in pl), str(len(pl)))
n3 = len(json.load(open(os.path.join(cik3, I.PARCA_DOSYASI))))
I.main(kos[:7] + [cik3] + kos[8:])
chk('10b işi olmayan çağrı parça açmaz', len(json.load(open(os.path.join(cik3, I.PARCA_DOSYASI)))) == n3 == 1)
cik7 = os.path.join(tmp, 'T2_butce'); os.makedirs(cik7)
taslak = dict(baslama_utc='x', son_utc='x', argv=[], **{k: None for k in I.ORTAM_ALANLARI})
I.Parcalar(cik7, [], {})._yaz([dict(taslak, no=i + 1, sure_s=1.0) for i in range(6)])
chk('10c altı parça varken yeni parça başlamaz (DUR, hesaplamadan önce)', reddedilir(kos[:7] + [cik7] + kos[8:], 'bütçe sınırı')
    and not any(f.startswith('istila_') for f in os.listdir(cik7)))
I.Parcalar(cik7, [], {})._yaz([dict(taslak, no=1, sure_s=20 / 1.32 * 3600)])
chk('10d 20 birim kullanılmışken yeni parça başlamaz', reddedilir(kos[:7] + [cik7] + kos[8:], 'birim'))
I.Parcalar(cik7, [], {})._yaz([dict(taslak, no=1, sure_s=19 / 1.32 * 3600)])
I.main(kos[:7] + [cik7] + kos[8:] + ['--en_cok_denge', '1'])
chk('10e sınırın altında (19 birim, 1 parça) çalışır ve ikinci parçayı yazar', len(json.load(open(os.path.join(cik7, I.PARCA_DOSYASI)))) == 2)
I.Parcalar(cik7, [], {})._yaz([dict(taslak, no=1)])
chk('10f süre alanı eksik parca kaydı -> DUR (A2)', reddedilir(kos[:7] + [cik7] + kos[8:], 'süre alanı eksik'))

# ---- 7. kilitler ve ortam denetimi
chk('7a --E ≠ 48 reddedilir', reddedilir(['--asama', 'kos', '--nakil', 'kopya', '--girdi', gir, '--cikti', cik, '--E', '24']))
chk('7b --R ≠ 8 reddedilir', reddedilir(['--asama', 'kos', '--nakil', 'kopya', '--girdi', gir, '--cikti', cik, '--R', '4']))
chk('7c --nakil verilmezse reddedilir', reddedilir(['--asama', 'kos', '--girdi', gir, '--cikti', cik, '--kucuk']))
chk('7d kanonik olmayan λ reddedilir', reddedilir(['--asama', 'kos', '--nakil', 'kopya', '--girdi', gir, '--cikti', cik,
                                                  '--kucuk', '--lambdalar', '0.0009']))
chk('7e ana koşu CPU\'da (kart T4 değil, deterministik bayrak yok) durur',
    reddedilir(['--asama', 'kos', '--nakil', 'kopya', '--girdi', gir, '--cikti', os.path.join(tmp, 'x'), '--lambdalar', '4',
                '--izin_farkli_ozet'], 'ortam denetimi'))
iyi = dict(platform='gpu', aygit='Tesla T4', xla_flags='--xla_gpu_deterministic_ops=true')
chk('7f ortam_denetimi: T4 + deterministik geçer; L4, bayraksız, bayrak alt dizgesi, cpu kalır; --kucuk denetlenmez',
    I.ortam_denetimi(iyi, False) == [] and I.ortam_denetimi(dict(iyi, aygit='NVIDIA L4'), False)
    and I.ortam_denetimi(dict(iyi, xla_flags=''), False)
    and I.ortam_denetimi(dict(iyi, xla_flags='--xla_gpu_deterministic_ops=true_x'), False)
    and I.ortam_denetimi(dict(iyi, platform='cpu'), False) and I.ortam_denetimi(dict(iyi, platform='cpu'), True) == [])
h = I.main(['--hiz', '--kucuk', '--nakil', 'kopya', '--girdi', gir])
chk('5j --hiz kestirimi ve λ önerisi', h['denge_s'] > 0 and h['kol_s'] > 0 and h['T7_s'] > h['T4_s'] > h['T2_s'] > 0
    and h['kume'] in (list(I.LAMBDALAR), list(I.GERI_CEKILME), list(I.KILITLI_LAMBDALAR)))

# ---- 9. belleksiz yerleşikte (h = 0) sınanan kolda kopya ile sıfır yalnızca tek adımlık geçmiş ve B modülünde ayrılır (§24.56 A3)
ck, ik = I.catal(q, s, G_bl, a['ilk_tohum'], 1, a['m'], nakil='kopya')
cz, iz = I.catal(q, s, G_bl, a['ilk_tohum'], 1, a['m'], nakil='sifir')
ayni_k = [k for k in s if np.array_equal(np.asarray(ck[k]), np.asarray(cz[k]))]
farkli_k = sorted(set(s) - set(ayni_k))
chk('9 belleksiz yerleşik: h, a, b, Wl aynı; farklar yalnızca tek adımlık geçmiş ve B modülü',
    np.all(np.asarray(s['h']) == 0) and {'h', 'a', 'b', 'Wl'} <= set(ayni_k)
    and set(farkli_k) <= {'z_prev', 'dE_prev', 'gp', 'pred_prev', 'wp', 'pe_f', 'pe_s'}, f'farklı: {farkli_k}')

# ---- 8. sürüm 3 'sifir' (motor 11, bayraklar kapalı) = sürüm 2 (motor 10), küçük gölette, uçtan uca
import importlib
import o6_jax_e_v10 as o10
I2 = importlib.import_module('o6_istila_v2')
cik5 = os.path.join(tmp, 'v3s'); cik6 = os.path.join(tmp, 'v2')
I._F.clear()
I.main(['--asama', 'kos', '--nakil', 'sifir', '--girdi', gir, '--cikti', cik5, '--kucuk', '--lambdalar', '4', '--E', '2'])
dc_oe = dc.oe; dc.oe = o10; I2.oe = o10; I2._F.clear()
try:
    I2.main(['--asama', 'kos', '--girdi', gir, '--cikti', cik6, '--kucuk', '--lambdalar', '4', '--E', '2'])
finally:
    dc.oe = dc_oe
ok = True
for y in I.YERLESIKLER:
    with open(os.path.join(cik5, f'istila_s5_lam4_{y}.json')) as f:
        v3 = json.load(f)
    with open(os.path.join(cik6, f'istila_lam4_{y}.json')) as f:
        v2 = json.load(f)
    ok &= v3['dengeler'] == v2['dengeler']
    ok &= all(v3['ozet'][w][k] == v2['ozet'][w][k] for w in v2['ozet'] if w.startswith('W') for k in v2['ozet'][w])
    ok &= v3['kosul']['tani'] == 'T2' and v3['kosul']['nakil'] == 'sifir'
chk("8 sürüm 5 'sifir' (motor 12) = sürüm 2 (motor 10): dengeler ve sürüm 2 özet alanları bayt düzeyinde aynı", ok)

# ---- 11. sürüm 5: kopya oranı satırı, klasör denetimi, tek ↔ toplu yol (§24.122 C, E)
import kapi_kisa as KK


def sahte(oranlar, sinanan=1.0):
    """Denge başına: kontrol kolunda kopya 1–7 / kopya 0 = verilen oran (None: dışarıda)."""
    r = []
    for o in oranlar:
        if o is None:
            r.append(dict(disarida='x')); continue
        n = np.zeros((30, 8, 2)); n[:, 0] = [10, 390]; n[:, 1:, 0] = 10; n[:, 1:, 1] = 400 * o - 10
        m = n.copy(); m[:, 1:] *= sinanan
        r.append(dict(disarida=None, kontrol=dict(seri=dict(n=n.tolist())), sinanan=dict(seri=dict(n=m.tolist()))))
    return r


O = lambda x, **k: I.kopya_orani(sahte(x, **k), 48)
u = {'1,0': O([1.0] * 48), '1,0099': O([1.0099] * 48), '1,0101': O([1.0101] * 48), '0,9899': O([0.9899] * 48), '0,9901': O([0.9901] * 48)}
chk('11a oran sınırı 1 ± 0,01: 1; 1,0099; 0,9901 geçer, 1,0101 ve 0,9899 DUR; oran doğru', [u[k]['karar'] for k in u] ==
    ['gecti', 'gecti', 'DUR', 'DUR', 'gecti'] and abs(u['1,0099']['oran'] - 1.0099) < 1e-12, str({k: v['karar'] for k, v in u.items()}))
chk('11b log ortalaması: 1,05 ve 1/1,05 birbirini götürür (geçer); kopya 1–7 ya da kopya 0 boşsa DUR', O([1.05, 1 / 1.05] * 24)['karar'] == 'gecti'
    and I.kopya_orani([dict(disarida=None, kontrol=dict(seri=dict(n=(np.ones((30, 8, 2)) * np.array([1] + [0] * 7)[None, :, None]).tolist())))] * 48, 48)['karar'] == 'DUR'
    and I.kopya_orani([dict(disarida=None, kontrol=dict(seri=dict(n=(np.ones((30, 8, 2)) * np.array([0] + [1] * 7)[None, :, None]).tolist())))] * 48, 48)['karar'] == 'DUR')
chk('11c 24 kullanılabilir denge yeter, 23 yetmez (denetlenemedi; oran sınır dışındayken de)', O([1.0] * 24 + [None] * 24)['karar'] == 'gecti'
    and O([1.0] * 23 + [None] * 25)['karar'] == 'denetlenemedi' and O([2.0] * 23 + [None] * 25)['karar'] == 'denetlenemedi' and O([None] * 48)['karar'] == 'denetlenemedi')
chk('11d sınanan kol satırı etkilemez', O([1.0] * 48, sinanan=0.5) == O([1.0] * 48))
durum = {}
for ad_, dosya in (('sürüm 4 sonucu', 'istila_lam4_belleksiz.json'), ('sürüm 4 parça kaydı', 'parcalar.json'), ('GECERSIZ', 'GECERSIZ_istila_s5_lam4_belleksiz.json')):
    k_ = os.path.join(tmp, 'kl_' + str(len(durum))); os.makedirs(k_); open(os.path.join(k_, dosya), 'w').write('bozuk, açılırsa hata')
    durum[ad_] = reddedilir(kos0[:7] + [k_] + kos0[8:], 'geçersiz' if 'GEC' in ad_ else 'bu sürümün olmayan') and os.listdir(k_) == [dosya]
k_ = os.path.join(tmp, 'kl_iyi'); os.makedirs(k_)
for x_ in ('j4_kapi.json', 'kapi_kisa_ufuk.json', 'parcalar_s5.json', 'istila_s5_lam0.00390625_bellekli.parca.json', 'istila_s5_lam4_belleksiz.json.tmp'): open(os.path.join(k_, x_), 'w').close()
chk('11e klasörde sürüm 4 dosyası ya da GECERSIZ_ dosya: açılmadan DUR; bu sürümün adları geçer', all(durum.values()) and I.klasor_denetimi(k_) is None, str(durum))
yk = {}
for y_ in I.YOLLAR:
    c_ = os.path.join(tmp, 'yol_' + y_); I.main(kos0[:7] + [c_, '--kucuk', '--lambdalar', '4', '--yerlesikler', 'belleksiz', '--R', '4', '--yol', y_])
    yk[y_] = json.load(open(os.path.join(c_, 'istila_s5_lam4_belleksiz.json')))
chk('11f tek tek yol toplu yolun sayımlarını verir (iki denge, iki kol, dört kopya; FMA\'sız) ve künyede yol yazılı', yk['tek']['kosul']['yol'] == 'tek'
    and all(a_[kol]['seri']['n'] == b_[kol]['seri']['n'] for a_, b_ in zip(yk['tek']['dengeler'], yk['toplu']['dengeler']) for kol in ('kontrol', 'sinanan'))
    and yk['toplu']['kopya_orani']['karar'] == 'betimsel')
chk('11j ana koşuda λ kümesi sabit: başka λ (ya da varsayılan yedi) reddedilir', all(reddedilir(['--asama', 'kos', '--nakil', 'kopya', '--girdi', gir, '--cikti', cik] + x_) for x_ in ([], ['--lambdalar', '1'], ['--lambdalar', '4,1'])))
chk('11g --kapili ve --yol tek ana koşuda reddedilir', reddedilir(['--asama', 'kos', '--nakil', 'kopya', '--girdi', gir, '--cikti', cik, '--yol', 'tek'])
    and reddedilir(['--asama', 'kos', '--nakil', 'kopya', '--girdi', gir, '--cikti', cik, '--kapili']))
# 11h uçtan uca: XLA kusurunun taklidiyle (sürüm 11 motoru, bellekte) ilk hücrede DUR; ikinci hücre koşulmaz, dosyalar ayrılır, ekranda yasak alan yok
B = KK.dunya(os.path.dirname(os.path.abspath(I.__file__)), KK.V11[0], taklit=True); kayit = dict(oran={}); B.kapi = lambda *x, **k: kayit
c_ = os.path.join(tmp, 'kusur'); t_ = io.StringIO()
with contextlib.redirect_stdout(t_):
    try:
        B.main(kos0[:7] + [c_, '--kucuk', '--lambdalar', '4', '--R', '8', '--kapili']); hata = ''
    except SystemExit as e:
        hata = str(e.code)
o_ = t_.getvalue(); d_ = sorted(os.listdir(c_))
chk('11h kusur taklidinde kopya oranı DUR: kalan hücre koşulmaz, sonuç GECERSIZ_ adıyla ayrılır, kapı kaydında oran', 'DUR (kopya oranı' in hata
    and d_ == ['GECERSIZ_istila_s5_lam4_belleksiz.json', 'kapi_kisa_ufuk.json', 'parcalar_s5.json'] and list(kayit['oran']) == ['istila_s5_lam4_belleksiz'], hata[:60] + str(kayit))
chk('11i ekranda yalnızca oran ve karar: istilacı, kol, Δ yok', 'kopya oranı DUR: 0.' in o_ and not any(y in o_ for y in ('sinanan', 'kontrol', 'Delta', 'r_hat', 'tukenen')), o_[-200:])

shutil.rmtree(tmp)
print(f'K2 kapsamı (betimsel kayıt): {KAPSAM}', flush=True)
print(f'\n{sum(SONUC)}/{len(SONUC)} geçti', flush=True)
raise SystemExit(0 if all(SONUC) else 1)
