"""tani_T1.py sınamaları (küçük gölet, CPU; sonuçlar veri değildir). python3 test_tani_T1.py
o6_jax_e_v10.py aynı klasörde olmalı (sınama 2: 'yok' kipi sürüm 10 ile birebir)."""
import contextlib, glob, io, json, os, re, shutil, sys, tempfile
import numpy as np
import o6_jax_e as oe
import o6_degerC as dc
import tani_T1 as T

SONUC = []


def chk(ad, kosul, bilgi=''):
    SONUC.append(bool(kosul)); print(f'[{"GEÇTİ" if kosul else "KALDI"}] {ad} {bilgi}', flush=True)


def kos(argv):
    tampon = io.StringIO()
    try:
        with contextlib.redirect_stdout(tampon):
            kod = T.main(argv)
    except SystemExit as e:
        kod = e.code
    return kod, tampon.getvalue()


KISA0, TAM0, NK0 = dc.KISA, dc.TAM, dc.N_KLON
tmp = tempfile.mkdtemp()
try:
    LAMS = (1 / 256, 4.0)
    q = dc.params(4.0, True); D = dc.duzen(q)
    G_bz = dc.kinezis(q, D, -4, -1, 1).astype(np.float32); G_bl = dc.ema(q, D, 0.5, 0.01, 20, -1, 1).astype(np.float32)
    gir = os.path.join(tmp, 'es'); cik = os.path.join(tmp, 't1'); gun = os.path.join(tmp, 'gunluk'); os.makedirs(gir)
    for L in LAMS:
        with open(os.path.join(gir, f'df_lam{L:g}.json'), 'w') as f:
            json.dump(dict(G_bellekli_genom=G_bl.tolist(), G_belleksiz_genom=G_bz.tolist(), G_ozgun_bellekli_genom=G_bl.tolist(),
                           dF=0.123456789), f)
    chk('0 λ kümesi o6_degerC ile aynı; kanonik eşleme', T.LAMBDALAR == dc.LAMBDALAR and T.eslem(0.000976562) == 1 / 1024)

    # 1. uçtan uca --kucuk
    k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', cik, '--kucuk', '--gunluk', gun])
    chk('1a olc biter, iki λ dosyası', k is None and sorted(os.listdir(cik)) == ['t1_lam0.00390625.json', 't1_lam4.json'], o[-300:])
    with open(os.path.join(cik, 't1_lam4.json')) as f:
        d = json.load(f)
    chk('1b üç kip × üç genom × tohum sayısı', all(len(d[kip][g]) == len(dc.BAG_TOHUM) for kip in T.KIPLER for g in T.OLCU.values()))
    ku = d['kunye']
    chk('1c künye: kod (dört), kart, jax/jaxlib, XLA_FLAGS, matmul, python, argv, TOPLU/TAM/N_KLON, kipler',
        set(ku['kod']) == set(T.BEKLENEN) | {'tani_T1.py'} and all(ku['kod'][f] == h for f, h in T.BEKLENEN.items())
        and all(x in ku for x in ('device_kind', 'jax', 'jaxlib', 'xla_flags', 'matmul_hassasiyeti', 'python', 'argv', 'TOPLU',
                                   'TAM', 'N_KLON', 'tohumlar', 'kipler', 'baslama_utc'))
        and ku['tani'] == 'T1' and ku['motor_surumu'] == 11 and d['denetim'] == 'gecti' and 'bitis_utc' in d)
    satirlar = [s for s in o.splitlines() if s.strip()]
    kalip = [r'^jax \S+, jaxlib \S+, kart .*', r'^\[lam\S+\] denetim geçti .*', r'^\[lam\S+\] bitti \(\d+\.\d dk\)$', r'^bitti$']
    chk('1d ekran yalnızca künye, denetim ve ilerleme satırları (sonuç sayısı yok)',
        all(any(re.match(p, s) for p in kalip) for s in satirlar), str(satirlar[:6]))
    gl = glob.glob(os.path.join(gun, 't1_olc_*Z.log'))
    chk('1e günlük başlama zamanlı ad, sonuç klasörünün dışında', len(gl) == 1 and 'bitti' in open(gl[0], encoding='utf-8').read()
        and not any(x.endswith('.log') for x in os.listdir(cik)))
    mt = os.path.getmtime(os.path.join(cik, 't1_lam4.json'))
    k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', cik, '--kucuk'])
    chk('1f var olan λ atlanır', os.path.getmtime(os.path.join(cik, 't1_lam4.json')) == mt and 'atlandı' in o)

    # 2. 'yok' kipi = sürüm 10 (o6_jax_e_v10) ile birebir; 'hep' ve 'yari' farklı
    import o6_jax_e_v10 as o10
    dc.KISA, dc.TAM, dc.N_KLON = 60, 120, 30
    eski = dc.oe; dc.oe = o10
    try:
        ref = {g: dc.tam_kazanc(dc.params(4.0, True), np.asarray(G, np.float32), dc.BAG_TOHUM).tolist()
               for g, G in (('G_bellekli', G_bl), ('G_belleksiz', G_bz))}
    finally:
        dc.oe = eski
    chk("2a 'yok' kipi (sürüm 11, bayraklar kapalı) sürüm 10 ile bayt düzeyinde aynı",
        all(d['yok'][g] == ref[g] for g in ref))
    chk("2b 'hep' ve 'yari' bellekli genomda 'yok'tan farklı", d['hep']['G_bellekli'] != d['yok']['G_bellekli']
        and d['yari']['G_bellekli'] != d['yok']['G_bellekli'] and d['hep']['G_bellekli'] != d['yari']['G_bellekli'])
    print(f"      betimsel: belleksiz genom 'hep'te 'yok'tan farklı mı: {d['hep']['G_belleksiz'] != d['yok']['G_belleksiz']}", flush=True)

    # 3. denetim (§24.69 B1): statik ve dinamik yarı
    p_iyi = T.ayar(dc, 4.0, True, 'hep')
    chk('3a ayar denetimi: iyi ayar geçer; bolunme_benzetimi kapalı ve yavru_durum dolu kalır',
        T.ayar_denetimi(p_iyi) == [] and T.ayar_denetimi(dict(p_iyi, bolunme_benzetimi=False))
        and T.ayar_denetimi(dict(p_iyi, yavru_durum='kopya')))
    chk('3b etkinlik denetimi iyi ayarda geçer', T.etkinlik_denetimi(dc, oe, 4.0, True, G_bl, dc.BAG_TOHUM[0]) == [])
    eski_params = dc.params
    dc.params = lambda lam, kucuk=False: dict(eski_params(lam, kucuk), bolunme_benzetimi=False)
    try:
        h = T.etkinlik_denetimi(dc, oe, 4.0, True, G_bl, dc.BAG_TOHUM[0])
    finally:
        dc.params = eski_params
    chk('3c bölünme benzetimi kapalıyken etkinlik denetimi kalır (shed = 0, bayrak etkisiz)',
        any('shed = 0' in x for x in h) and any('etkisiz' in x for x in h), str(h))
    eski_fn = dc._fn; eski_FN = dict(dc._FN)
    import jax

    def fn_ureme(q, adim):                       # no_repro=False ile derlenmiş işlev (hata benzetimi)
        eng = oe.cached_engine(q, no_repro=False)
        def tek(s):
            s2, o = eng['chunk'](s, adim)
            return o, s2['E'], s2['alive'], s2['shed']
        return jax.jit(jax.vmap(tek))
    dc._fn = fn_ureme
    try:
        h = T.etkinlik_denetimi(dc, oe, 4.0, True, G_bl, dc.BAG_TOHUM[0])
    finally:
        dc._fn = eski_fn
    chk('3d üreme açık (no_repro değil) işlevde etkinlik denetimi kalır', len(h) > 0 and any('shed = 0' in x or 'N_KLON' in x for x in h), str(h))
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0

    # 4. ortam: --kucuk olmadan CPU'da durur
    k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', os.path.join(tmp, 'x')])
    chk('4a ana ölçüm CPU\'da (kart T4 değil, deterministik bayrak yok) durur', isinstance(k, str) and 'ortam denetimi' in k)
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    iyi = dict(aygit='gpu', device_kind='Tesla T4', xla_flags='--xla_gpu_deterministic_ops=true')
    chk('4b ortam_denetimi: T4 + deterministik geçer; L4 ve bayraksız kalır',
        T.ortam_denetimi(iyi, False) == [] and T.ortam_denetimi(dict(iyi, device_kind='NVIDIA L4'), False)
        and T.ortam_denetimi(dict(iyi, xla_flags=''), False))

    # 5. referans karşılaştırması (§24.79 B3)
    rk = os.path.join(tmp, 'ref'); os.makedirs(rk)
    for L in LAMS:
        with open(os.path.join(cik, f't1_lam{L:g}.json')) as f:
            t1 = json.load(f)
        r = {g: t1['yok'][g] for g in T.OLCU.values()}
        r.update(kunye={kk: t1['kunye'][kk] for kk in T.KUNYE_KARSILASTIR}, girdi_ozet=t1['girdi_ozet'])
        with open(os.path.join(rk, f'olcum_lam{L:g}.json'), 'w') as f:
            json.dump(r, f)
    k, o = kos(['--asama', 'referans', '--cikti', cik, '--referans', rk])
    chk('5a birebir referans: çıkış 0, iki λ birebir', k == 0 and o.count('birebir: True') == 2)
    yol = os.path.join(rk, 'olcum_lam4.json'); r = json.load(open(yol)); r['G_bellekli'][0] += 1e-7
    json.dump(r, open(yol, 'w'))
    k, o = kos(['--asama', 'referans', '--cikti', cik, '--referans', rk])
    chk('5b künye aynı, değer farklı -> DUR (2)', k == 2 and 'DUR' in o)
    r['kunye']['jax'] = '0.11.1'; json.dump(r, open(yol, 'w'))
    k, o = kos(['--asama', 'referans', '--cikti', cik, '--referans', rk])
    chk('5c künye farklı (jax), değer farklı -> durmaz, betimsel', k == 0 and 'künye (jax, kart, XLA_FLAGS) aynı: False' in o)
    rr = json.load(open(os.path.join(cik, 't1_referans.json')))
    chk('5d t1_referans.json: birebir, en büyük fark, künyeler', all(x in rr['lam4'] for x in ('birebir', 'en_buyuk_mutlak_fark',
                                                                                              'kunye_t1', 'kunye_referans')))
finally:
    shutil.rmtree(tmp)
print(f'\n{sum(SONUC)}/{len(SONUC)} geçti', flush=True)
raise SystemExit(0 if all(SONUC) else 1)
