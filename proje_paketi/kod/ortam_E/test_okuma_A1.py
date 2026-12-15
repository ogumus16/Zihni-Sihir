"""okuma_A1.py sınamaları (küçük gölet, CPU; sonuçlar veri değildir). python3 test_okuma_A1.py
Ölçüm dosyaları gerçek üreticiden: olcum_A0B0_T4.py --asama olc --kucuk (alt süreç; A1). Her denetim hem durdurduğu hem
geçtiği durumla sınanır (§24.80 A1). Okuma sayıları olcum_A0B0_T4.lam_oku ile doğrudan karşılaştırılır."""
import contextlib, copy, io, json, os, shutil, subprocess, sys, tempfile
import numpy as np
import o6_degerC as dc
import olcum_A0B0_T4 as OL
import okuma_A1 as R

SONUC = []


def chk(ad, kosul, bilgi=''):
    SONUC.append(bool(kosul)); print(f'[{"GEÇTİ" if kosul else "KALDI"}] {ad} {bilgi}', flush=True)


def kos(argv):
    tampon = io.StringIO()
    with contextlib.redirect_stdout(tampon):
        kod = R.main(argv)
    return kod, tampon.getvalue()


def jw(yol, d):
    with open(yol, 'w') as f:
        json.dump(d, f, ensure_ascii=False)


def oku_klasor(k):
    return {f: json.load(open(os.path.join(k, f))) for f in os.listdir(k) if f.startswith('olcum_lam')}


def yaz_klasor(k, dosyalar):
    if os.path.isdir(k):
        shutil.rmtree(k)
    os.makedirs(k)
    for f, d in dosyalar.items():
        jw(os.path.join(k, f), d)


tmp = tempfile.mkdtemp()
try:
    q = dc.params(4.0, True); D = dc.duzen(q)
    G_bz = dc.kinezis(q, D, -4, -1, 1).astype(np.float32); G_bl = dc.ema(q, D, 0.5, 0.01, 20, -1, 1).astype(np.float32)
    gir = os.path.join(tmp, 'es'); os.makedirs(gir)
    for lam in (4.0, 1 / 256):
        jw(os.path.join(gir, f'df_lam{lam:g}.json'),
           dict(G_bellekli_genom=G_bl.tolist(), G_belleksiz_genom=G_bz.tolist(), G_ozgun_bellekli_genom=G_bl.tolist()))
    taban = os.path.join(tmp, 'taban'); yeni = os.path.join(tmp, 'yeni')
    r = subprocess.run([sys.executable, 'olcum_A0B0_T4.py', '--asama', 'olc', '--girdi', gir, '--cikti', taban, '--kucuk'],
                       capture_output=True, text=True)
    chk('0 üretici (olcum_A0B0_T4.py --kucuk) iki λ dosyası yazar', r.returncode == 0 and len(os.listdir(taban)) == 2,
        r.stderr[-300:])
    T0 = oku_klasor(taban)
    jax_t = next(iter(T0.values()))['kunye']['jax']

    def yeni_yaz(degistir=None, jax='X_yeni'):
        Y = copy.deepcopy(T0)
        for d in Y.values():
            d['kunye']['jax'] = jax
            if degistir:
                degistir(d)
        yaz_klasor(yeni, Y)

    # 1. aynı sayılar, farklı jax: fark_yok, bayt birebir
    yeni_yaz()
    k, o = kos(['--taban', taban, '--yeni', yeni, '--girdi', gir, '--kucuk', '--jax', 'X_yeni'])
    s = json.load(open(os.path.join(yeni, 'okuma_A1.json'))) if k == 0 else {}
    chk("1a aynı sayılar, farklı jax → 0, karar 'fark_yok', bayt birebir", k == 0 and s.get('karar') == 'fark_yok'
        and s['bayt_betimsel']['hepsi_birebir'] and 'bayt birebirliği' in s['bayt_notu'], o[-300:])
    chk("1b adlar 'taban'/'yeni' (L4/T4 yok), ileti 'taban yeni ölçüm'", all('taban' in v['dF'] and 'L4' not in v['dF']
        for v in s['tablo'].values()) and 'Taban yeni ölçüm' in s['ileti'])
    # 2. sayılar olcum_A0B0_T4.lam_oku ile aynı (üreticinin kuralı aynen; §24.78 A2)
    Y0 = oku_klasor(yeni)
    rng = np.random.default_rng(1)
    def oynat(d):   # küçük, eşdeğer bant içinde kalan fark
        for kk in ('G_bellekli', 'G_ozgun'):
            d[kk] = (np.asarray(d[kk]) * (1 + 0.002 * rng.normal(size=12))).tolist()
    yeni_yaz(oynat)
    k, o = kos(['--taban', taban, '--yeni', yeni, '--girdi', gir, '--kucuk'])
    s = json.load(open(os.path.join(yeni, 'okuma_A1.json')))
    Y1 = oku_klasor(yeni)
    ayni = True
    for f in T0:
        v = OL.lam_oku(T0[f], Y1[f]); w = s['tablo'][R.et(float(T0[f]['lam']))]
        for ad in ('dF', 'dF_ozgun'):
            ayni &= (v[ad]['L4'] == w[ad]['taban'] and v[ad]['T4'] == w[ad]['yeni'] and v[ad]['D'] == w[ad]['D']
                     and v[ad]['GA90'] == w[ad]['GA90'] and v[ad]['sinif'] == w[ad]['sinif'])
    chk('2a sayılar ve sınıflar olcum_A0B0_T4.lam_oku ile birebir', k == 0 and ayni)
    chk("2b küçük fark: bayt birebir değil (betimsel), karar ε içinde", not s['bayt_betimsel']['hepsi_birebir']
        and s['karar'] in ('fark_yok', 'esdegerlik_gosterilemedi'))
    def buyuk(d):
        d['G_bellekli'] = (np.asarray(d['G_bellekli']) * 0.3).tolist(); d['G_ozgun'] = (np.asarray(d['G_ozgun']) * 0.3).tolist()
    yeni_yaz(buyuk)
    k, o = kos(['--taban', taban, '--yeni', yeni, '--girdi', gir, '--kucuk'])
    s = json.load(open(os.path.join(yeni, 'okuma_A1.json')))
    pozitif = all(np.mean(T0[f]['G_bellekli']) > 0 for f in T0)
    chk("2c büyük fark → 'fark_var' ve §24.65 B iletisi", k == 0 and (not pozitif or s['karar'] == 'fark_var')
        and (s['karar'] != 'fark_var' or '§24.65 B' in s['ileti']), f"karar {s['karar']}, G_bellekli>0 {pozitif}")
    chk('2d karar kümesi ve ileti eşlemesi tam', set(R.SONUC_ILETISI) == {'fark_yok', 'esdegerlik_gosterilemedi', 'fark_var'})

    # 3. aynı jax: anlamsız (§24.78 A2), çıkış 0
    yeni_yaz(jax=jax_t)
    k, o = kos(['--taban', taban, '--yeni', yeni, '--girdi', gir, '--kucuk'])
    s = json.load(open(os.path.join(yeni, 'okuma_A1.json')))
    chk("3a aynı jax → 'anlamsiz_ayni_jax', 0, tablo yok", k == 0 and s['karar'] == 'anlamsiz_ayni_jax' and 'tablo' not in s)

    # 4. bütünlük (DUR) ve geçen karşılıkları
    yeni_yaz()
    k, o = kos(['--taban', taban, '--yeni', yeni, '--girdi', gir, '--kucuk', '--jax', 'baska'])
    chk("4a yeni ölçümün jax'ı X değil → DUR (KAR-07 koşulu 1)", k == 2 and 'J0' in o)
    durumlar = [
        ('4b girdi özeti farklı', lambda d: d.update(girdi_ozet='0' * 16), 'girdi özeti'),
        ('4c 11 tohum', lambda d: d.update(G_belleksiz=d['G_belleksiz'][:11]), '12 olmalı'),
        ('4d kod özetleri iki tarafta farklı', lambda d: d['kunye']['kod'].update({'o6_degerC.py': '0' * 16}), 'kod özetleri'),
        ('4e zorunlu alan eksik', lambda d: d.pop('G_ozgun'), 'zorunlu alan'),
        ('4f künye alanı eksik', lambda d: d['kunye'].pop('xla_flags'), 'künye alanı'),
        ('4g --kucuk olmayan ölçüm --kucuk ile', lambda d: d['kunye'].update(kucuk=False), 'kucuk'),
    ]
    for ad, deg, ipucu in durumlar:
        yeni_yaz(deg)
        k, o = kos(['--taban', taban, '--yeni', yeni, '--girdi', gir, '--kucuk'])
        chk(f'{ad} → DUR', k == 2 and ipucu in o, o.strip()[-200:])
    Y = copy.deepcopy(T0); f0 = sorted(Y)[0]
    for d in Y.values():
        d['kunye']['jax'] = 'X_yeni'
    Y[f0]['kunye']['xla_flags'] = 'baska'
    yaz_klasor(yeni, Y)
    k, o = kos(['--taban', taban, '--yeni', yeni, '--girdi', gir, '--kucuk'])
    chk("4h bir klasörde λ'lar farklı künyeyle → DUR", k == 2 and 'farklı künyelerle' in o)
    Y = copy.deepcopy(T0); Y.pop(sorted(Y)[0])
    for d in Y.values():
        d['kunye']['jax'] = 'X_yeni'
    yaz_klasor(yeni, Y)
    k, o = kos(['--taban', taban, '--yeni', yeni, '--girdi', gir, '--kucuk'])
    chk('4i λ kümeleri farklı → DUR', k == 2 and 'λ kümeleri' in o)
    k, o = kos(['--taban', taban, '--yeni', os.path.join(tmp, 'yok'), '--girdi', gir, '--kucuk'])
    chk('4j yeni klasör yok → DUR', k == 2 and 'klasörü yok' in o)
    yeni_yaz()
    k, o = kos(['--taban', taban, '--yeni', yeni, '--girdi', gir])
    chk('4k --kucuk ölçüm --kucuk olmadan → DUR (yedi λ ya da kucuk)', k == 2)

    # 5. üretim yolu: yedi λ, T4, deterministik, beklenen kod → geçer; L4 ya da bayraksız → DUR
    gir7 = os.path.join(tmp, 'es7'); os.makedirs(gir7)
    T7, Y7 = {}, {}
    ornek = T0[sorted(T0)[0]]
    for lam in R.LAMBDALAR:
        yol = os.path.join(gir7, f'df_lam{lam:g}.json')
        jw(yol, dict(G_bellekli_genom=G_bl.tolist(), lam=lam))
        d = copy.deepcopy(ornek)
        d.update(lam=lam, girdi=os.path.basename(yol), girdi_ozet=R.ozet(yol))
        d['kunye'].update(kucuk=False, device_kind='Tesla T4', xla_flags='--xla_gpu_deterministic_ops=true',
                          kod=dict(R.KOD_OLCUM), jax='0.11.1')
        T7[f'olcum_lam{lam:g}.json'] = d
        e = copy.deepcopy(d); e['kunye']['jax'] = 'X_yeni'; Y7[f'olcum_lam{lam:g}.json'] = e
    t7 = os.path.join(tmp, 't7'); y7 = os.path.join(tmp, 'y7')
    yaz_klasor(t7, T7); yaz_klasor(y7, Y7)
    k, o = kos(['--taban', t7, '--yeni', y7, '--girdi', gir7, '--jax', 'X_yeni'])
    chk('5a üretim künyesi, yedi λ → 0', k == 0, o[-300:])
    for ad, deg, ipucu in [('5b kart L4', dict(device_kind='NVIDIA L4'), 'kart'),
                           ('5c XLA bayraksız', dict(xla_flags=''), 'XLA_FLAGS'),
                           ('5d ölçüm kodu beklenen değil', dict(kod=dict(R.KOD_OLCUM, **{'olcum_A0B0_T4.py': '0' * 16})), 'ölçüm kodu')]:
        Yb = copy.deepcopy(Y7); Tb = copy.deepcopy(T7)
        for X in ((Yb, Tb) if 'kod' in deg else (Yb,)):
            for d in X.values():
                d['kunye'].update(copy.deepcopy(deg))
        yaz_klasor(t7, Tb); yaz_klasor(y7, Yb)
        k, o = kos(['--taban', t7, '--yeni', y7, '--girdi', gir7])
        chk(f'{ad} → DUR', k == 2 and ipucu in o, o.strip()[-200:])
    Yb = copy.deepcopy(Y7); Yb.pop(sorted(Yb)[0]); Tb = copy.deepcopy(T7); Tb.pop(sorted(Tb)[0])
    yaz_klasor(t7, Tb); yaz_klasor(y7, Yb)
    k, o = kos(['--taban', t7, '--yeni', y7, '--girdi', gir7])
    chk('5e altı λ (üretimde) → DUR', k == 2 and 'yedi λ' in o)
    # 6. kod özeti denetimi
    kd = os.path.join(tmp, 'kod'); os.makedirs(kd)
    for f in ('okuma_A1.py', 'olcum_A0B0_T4.py', 'karsilastir_kart.py'):
        shutil.copy(f, kd)
    with open(os.path.join(kd, 'karsilastir_kart.py'), 'a') as f:
        f.write('\n# değişti\n')
    r = subprocess.run([sys.executable, os.path.join(kd, 'okuma_A1.py'), '--taban', taban, '--yeni', yeni, '--girdi', gir,
                        '--kucuk'], capture_output=True, text=True)
    chk('6a karsilastir_kart.py özeti farklıysa DUR', r.returncode == 2 and 'karsilastir_kart.py özeti' in r.stdout, r.stdout[-200:])
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f'\n{sum(SONUC)}/{len(SONUC)} geçti')
sys.exit(0 if all(SONUC) else 1)
