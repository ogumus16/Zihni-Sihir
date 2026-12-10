"""o6_istila.py sürüm 2 sınamaları (§24.46 C8: 1–5; §24.49 B6: 6–7). Küçük gölette; sonuçlar veri değildir.
Çalıştırma: python test_o6_istila.py"""
import json, math, os, shutil, tempfile
import numpy as np
import jax, jax.numpy as jnp
import o6_jax_e as oe
import o6_degerC as dc
import o6_istila as I

SONUC = []


def chk(ad, kosul, bilgi=''):
    SONUC.append(bool(kosul)); print(f'[{"GEÇTİ" if kosul else "KALDI"}] {ad} {bilgi}', flush=True)


def reddedilir(argv):
    try:
        I.main(argv)
    except SystemExit as e:
        return e.code not in (0, None)
    return False


a = dict(I.AYAR); a.update(I.KUCUK)
lam = 4.0; q = I.params(lam, kucuk=True); D = dc.duzen(q); lay, _ = oe.layout(q['H']); nt = lay['neutral'][0]
# sentetik genomlar: belleksiz kinezis ve bellekli EMA (A0B0 genomlarının yerine; yalnızca sınama)
G_bz = dc.kinezis(q, D, -4, -1, 1).astype(np.float32); G_bl = dc.ema(q, D, 0.5, 0.01, 20, -1, 1).astype(np.float32)
gen = {'belleksiz': G_bz, 'bellekli': G_bl}
s, kay = I.denge(q, G_bz, a['ilk_tohum'], a)
chk('0 denge çalışıyor ve yerleşik yaşıyor', kay['N_son'] >= a['m'], f"N_son {kay['N_son']}")

# ---- 1. istilacı = yerleşik, durum sıfırlaması ve anahtar değişimi kapalı: toplam N çatalsızla birebir
F = I.fonksiyonlar(q, a['goz']); s1 = s; tek = []
for _ in range(a['istila_adim'] // a['goz']):
    s1, n = F['tek'](s1); tek.append(int(n))
r = I.istila(q, s, G_bz, a['ilk_tohum'], a['R'], a, sifirla=False, anahtar=False)
top = r['n'].sum(-1).astype(int)          # (gözlem, R)
chk('1a çatallı toplam N = çatalsız (her kopya, her gözlem)', all((top[:, k] == np.array(tek)).all() for k in range(a['R'])),
    f'çatalsız son {tek[-1]}, çatallı son {top[-1].tolist()}')
r_on = I.istila(q, s, G_bz, a['ilk_tohum'], a['R'], a, sifirla=True, anahtar=True)
chk('1b sıfırlama ve anahtar açıkken yörünge ayrışıyor (sınama duyarlı)', not (r_on['n'].sum(-1).astype(int)[:, 0] == np.array(tek)).all())

# ---- 2. tam m birey değişir, etiketler ve yenidoğan durumu doğru; iki kolda aynı seçim
al0 = np.asarray(s['alive']); G0 = np.asarray(s['G'])
for kol, Gi in (('kontrol', G_bz), ('sinanan', G_bl)):
    c, idx = I.catal(q, s, Gi, a['ilk_tohum'], 1, a['m'])
    G1 = np.asarray(c['G']); lab = G1[:, nt]; al = np.asarray(c['alive'])
    degisen = np.flatnonzero((G1 != G0).any(1))
    chk(f'2a [{kol}] +1 etiketli canlı sayısı = m', int((al & (lab > 0)).sum()) == a['m'])
    chk(f'2b [{kol}] −1 etiketli canlı sayısı = önceki − m', int((al & (lab < 0)).sum()) == int(al0.sum()) - a['m'])
    chk(f'2c [{kol}] seçilenler canlı yerleşikti, tekrar yok', len(set(idx)) == a['m'] and al0[idx].all() and (G0[idx, nt] < 0).all())
    gi = Gi.copy(); gi[nt] = 1.0
    chk(f'2d [{kol}] seçilenlerin genomu istilacınınki', np.allclose(G1[idx], gi))
    chk(f'2e [{kol}] genomu değişen başka birey yok', set(degisen) <= set(idx.tolist()))
    a_, b_ = lay['W_in']; Wl = np.asarray(c['Wl'])
    ok = np.allclose(Wl[idx], gi[a_:b_].reshape(q['H'], oe.I_IN))
    ok &= all(np.all(np.asarray(c[k])[idx] == 0) for k in I.DURUM_SIFIR)
    ok &= (~np.asarray(c['asleep'])[idx]).all() and (np.asarray(c['wake_t'])[idx] == 0).all() and (np.asarray(c['age'])[idx] == 0).all()
    chk(f'2f [{kol}] yenidoğan durumu (Wl = W_in, sıfırlar, uyanık, yaş 0)', ok)
    korunan = all(np.array_equal(np.asarray(c[k])[idx], np.asarray(s[k])[idx]) for k in ('E', 'pos', 'head', 'bst'))
    obur = np.setdiff1d(np.arange(len(al0)), idx)
    korunan &= all(np.array_equal(np.asarray(c[k])[obur], np.asarray(s[k])[obur]) for k in ('Wl', 'h', 'E', 'age', 'G'))
    chk(f'2g [{kol}] E, konum, yön, bst korunur; öbür bireyler değişmez', korunan)
    chk(f'2h [{kol}] anahtar fold_in(1000 + k)', np.array_equal(np.asarray(c['key']), np.asarray(jax.random.fold_in(s['key'], 1001))))
_, i1 = I.catal(q, s, G_bz, a['ilk_tohum'], 1, a['m']); _, i2 = I.catal(q, s, G_bl, a['ilk_tohum'], 1, a['m'])
_, i3 = I.catal(q, s, G_bz, a['ilk_tohum'], 2, a['m'])
chk('2i iki kolda aynı bireyler seçilir, kopyalar arasında farklı', np.array_equal(i1, i2) and not np.array_equal(i1, i3))

# ---- 3. kestirici (sentetik sayımlar)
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
chk('3i λ kümesi kuralı (D1–D2): 7 λ → 4 λ → {1/256, 4} + parça',
    I.lambda_kumesi(1, 1) == (list(I.LAMBDALAR), False) and I.lambda_kumesi(13 * 3600, 1) == (list(I.GERI_CEKILME), False)
    and I.lambda_kumesi(13 * 3600, 13 * 3600) == (list(I.KILITLI_LAMBDALAR), True))
d1 = dict(disarida=None, kontrol=dict(r_hat={'100': 0.0, '200': 0.0, '300': 0.0}), sinanan=dict(r_hat={'100': 0.5, '200': 0.1, '300': 0.0}))
d2 = dict(disarida=None, kontrol=dict(r_hat={'100': 0.1, '200': 0.0, '300': 0.0}), sinanan=dict(r_hat={'100': 0.4, '200': 0.1, '300': 0.0}))
d3 = dict(disarida='tukendi')
oz = I.ozet([d1, d2, d3], a, ('kontrol', 'sinanan'))
chk('3j özet: Δ eşleştirilmiş, dışarıda kalan sayılmaz, aralık genişliği', abs(oz['W100']['Delta_ort'] - 0.4) < 1e-12
    and oz['disarida'] == 1 and oz['W100']['ayirt_edildi'] and not oz['W300']['ayirt_edildi']
    and abs(oz['W100']['GA90_genislik'] - (oz['W100']['Delta_GA90'][1] - oz['W100']['Delta_GA90'][0])) < 1e-12)

# ---- 4 ve 5. uçtan uca (--kucuk) ve künye
tmp = tempfile.mkdtemp(); gir = os.path.join(tmp, 'A0B0'); cik = os.path.join(tmp, 'T2'); os.makedirs(gir)
for L in (1 / 256, 4.0):
    with open(os.path.join(gir, f'df_lam{L:g}.json'), 'w') as f:
        json.dump(dict(G_belleksiz_genom=G_bz.tolist(), G_ozgun_bellekli_genom=G_bl.tolist()), f)
I._F.clear()
chk('5a pilot aşaması yok', reddedilir(['--asama', 'pilot', '--girdi', gir, '--cikti', cik, '--kucuk']))
I.main(['--asama', 'kos', '--girdi', gir, '--cikti', cik, '--kucuk', '--lambdalar', '4'])
ana = sorted(f for f in os.listdir(cik) if f.startswith('istila_lam'))
chk('5d ana koşu: istila_<λ>_<yerlesik>.json, iki yerleşik, ara dosya kalmadı',
    ana == ['istila_lam4_bellekli.json', 'istila_lam4_belleksiz.json'])
with open(os.path.join(cik, 'istila_lam4_belleksiz.json')) as f:
    d = json.load(f)
e0 = d['dengeler'][0]
c5 = ('N_seri', 'N_ort', 'dogum', 'devir_suresi', 'demografik_kusak', 'kimyasal_giris', 'C_toplam', 'C_disk')
chk('5e C5 kayıtları ve iki kol', all(k in e0 for k in c5) and 'kontrol' in e0 and 'sinanan' in e0)
sr = e0['kontrol']['seri']
chk('5f gözlem serileri (n, E, uzaklık, C) ve boyutlar', all(k in sr for k in ('n', 'E', 'uzaklik', 'C_toplam', 'C_disk'))
    and np.asarray(sr['n']).shape == (a['istila_adim'] // a['goz'], a['R'], 2))
chk('5h özet W, Δ ve aralık genişliği alanları', all(k in d['ozet'][f"W{a['W']}"] for k in ('Delta_GA90', 'GA90_genislik')))
mt = os.path.getmtime(os.path.join(cik, 'istila_lam4_belleksiz.json'))
I.main(['--asama', 'kos', '--girdi', gir, '--cikti', cik, '--kucuk', '--lambdalar', '4'])
chk('5i biten hücre yeniden koşulmaz', os.path.getmtime(os.path.join(cik, 'istila_lam4_belleksiz.json')) == mt)
# 4. künye
ks = d['kosul']
chk('4a kosul alanı eksiksiz', all(k in ks for k in I.KOSUL_ANAHTARLARI), str([k for k in I.KOSUL_ANAHTARLARI if k not in ks]))
chk('4b halka A0B0, tanı T2, sürüm 2, motor 10', ks['halka'] == 'A0B0' and ks['tani'] == 'T2' and ks['surum'] == 2
    and ks['motor_surumu'] == 10)
chk('4c kod özetleri dört dosya, girdi özeti', set(ks['kod']) == {'o6_istila.py', 'o6_jax_e.py', 'o6_degerC.py', 'o6_kademe1.py'}
    and list(ks['girdi']) == ['df_lam4.json'])
chk('4d tohumlar 801’den, R, m, W, E', ks['tohumlar'] == [801, 802] and ks['R'] == a['R'] and ks['m'] == a['m']
    and ks['W'] == a['W'] and ks['E'] == 2 and len(d['dengeler']) == 2 and ks['surdurme'] == [])
chk('4e motor özeti KOD_LISTESI ile aynı', all(ks['kod'][f] == h for f, h in I.BEKLENEN_OZET.items()))
src = open(I.__file__, encoding='utf-8').read()
pr = [l for l in src.splitlines() if 'print(' in l]
yasak = ('r_hat', 'Delta', 's_birlesik', 'ozet(')
chk('4f ilerleme satırları sonuç sayısı taşımıyor', not any(y in l for l in pr for y in yasak))
chk('4g ana ayar: E = 48, R = 8, dengeler 801–848', I.AYAR['E'] == 48 and I.AYAR['R'] == 8 and I.AYAR['ilk_tohum'] == 801)

# ---- 6. kayıt noktası: kesilip sürdürülen koşu kesintisiz koşuyla birebir
cik2 = os.path.join(tmp, 'T2_parca'); kos = ['--asama', 'kos', '--girdi', gir, '--cikti', cik2, '--kucuk', '--lambdalar', '4',
                                              '--yerlesikler', 'belleksiz', '--E', '3']
I.main(kos + ['--en_cok_denge', '1'])
p1 = os.path.join(cik2, 'istila_lam4_belleksiz.parca.json')
with open(p1) as f:
    pp = json.load(f)
chk('6a bütçe dolunca ara dosya kalır, son dosya yazılmaz', len(pp['dengeler']) == 1
    and not os.path.exists(os.path.join(cik2, 'istila_lam4_belleksiz.json')))
I.main(kos + ['--en_cok_denge', '1'])
I.main(kos)
with open(os.path.join(cik2, 'istila_lam4_belleksiz.json')) as f:
    dp = json.load(f)
cik3 = os.path.join(tmp, 'T2_tam'); I.main(['--asama', 'kos', '--girdi', gir, '--cikti', cik3, '--kucuk', '--lambdalar', '4',
                                           '--yerlesikler', 'belleksiz', '--E', '3'])
with open(os.path.join(cik3, 'istila_lam4_belleksiz.json')) as f:
    dt = json.load(f)


def soy(x):
    x = json.loads(json.dumps(x)); x['kosul'].pop('baslama_utc'); x['kosul'].pop('surdurme'); return x
chk('6b sürdürülen = kesintisiz (baslama_utc, surdurme hariç)', soy(dp) == soy(dt))
chk('6c sürdürmeler künyede (ilk_denge 1, 2), ara dosya silindi', [x['ilk_denge'] for x in dp['kosul']['surdurme']] == [1, 2]
    and not os.path.exists(p1) and dt['kosul']['surdurme'] == [])
I.main(kos[:-1] + ['2', '--en_cok_denge', '1', '--lambdalar', str(1 / 256)])   # E = 2 ile yarım kalan hücre
chk('6d farklı E ile sürdürme reddedilir',
    reddedilir(kos[:-1] + ['3', '--lambdalar', str(1 / 256)]))

# ---- 7. E ve R kilidi (ana koşu)
chk('7a --E ≠ 48 reddedilir', reddedilir(['--asama', 'kos', '--girdi', gir, '--cikti', cik, '--E', '24']))
chk('7b --R ≠ 8 reddedilir', reddedilir(['--asama', 'kos', '--girdi', gir, '--cikti', cik, '--R', '4']))
h = I.main(['--hiz', '--kucuk', '--girdi', gir])
chk('5j --hiz kestirimi ve λ önerisi', h['denge_s'] > 0 and h['kol_s'] > 0 and h['T7_s'] > h['T4_s'] > h['T2_s'] > 0
    and h['kume'] in (list(I.LAMBDALAR), list(I.GERI_CEKILME), list(I.KILITLI_LAMBDALAR)))
shutil.rmtree(tmp)
print(f'\n{sum(SONUC)}/{len(SONUC)} geçti', flush=True)
raise SystemExit(0 if all(SONUC) else 1)
