"""tani_T3.py sınamaları (küçük gölet, CPU; sonuçlar veri değildir). python3 test_tani_T3.py
o6_jax_e_v10.py ve seri_A0B0.py aynı klasörde olmalı. A1: her denetimin durdurduğu ve geçtiği durum sınanır; 'yok' kolu
gerçek üreticiyle (o6_degerC.asama_rekabet, sürüm 10 motoru = A0B0 rekabetinin kodu) karşılaştırılır."""
import contextlib, glob, io, json, os, re, shutil, subprocess, sys, tempfile
import numpy as np
import o6_jax_e as oe
import o6_degerC as dc
import tani_T3 as T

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


tmp = tempfile.mkdtemp()
try:
    q = dc.params(4.0, True); D = dc.duzen(q)
    G_bz = dc.kinezis(q, D, -4, -1, 1).astype(np.float32); G_bl = dc.ema(q, D, 0.5, 0.01, 20, -1, 1).astype(np.float32)
    gir = os.path.join(tmp, 'es'); cik = os.path.join(tmp, 't3'); gun = os.path.join(tmp, 'gunluk'); os.makedirs(gir)
    with open(os.path.join(gir, 'df_lam4.json'), 'w') as f:
        json.dump(dict(G_bellekli_genom=G_bl.tolist(), G_belleksiz_genom=G_bz.tolist(), G_ozgun_bellekli_genom=G_bl.tolist()), f)
    gen = {'G_ozgun_bellekli_genom': G_bl, 'G_belleksiz_genom': G_bz}

    # 1. uçtan uca
    k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', cik, '--kucuk', '--gunluk', gun])
    chk('1a olc biter (0), bir λ dosyası', k == 0 and os.listdir(cik) == ['t3_lam4.json'], o[-300:])
    d = json.load(open(os.path.join(cik, 't3_lam4.json')))
    chk('1b iki kol × iki yarış × üç tohum, seri (adım, nA, nB)', sorted(d['kollar']) == ['kopya', 'yok']
        and all(sorted(d['kollar'][kol]) == sorted(T.YARISLAR) for kol in T.KOLLAR)
        and all(len(d['kollar'][kol][y]['tohumlar']) == 3 and len(d['kollar'][kol][y]['tohumlar'][0]['seri'][0]) == 3
                for kol in T.KOLLAR for y in T.YARISLAR))
    ku = d['kunye']
    import kunye_ortak as ko
    chk('1c künye: kod (beş + betik), ortam (ortak adlar), kollar, adım, tohumlar; zorunlu alanlar',
        set(ku['kod']) == set(T.BEKLENEN) | {'tani_T3.py'} and set(ku['ortam']) == set(ko.ORTAK_ADLAR)
        and ku['kollar'] == {'kopya': 'kopya', 'yok': None} and ku['adim'] == T.ADIM_K and ku['tohumlar'] == [777, 778, 779]
        and all(x in d for x in T.ZORUNLU) and d['denetim'] == 'gecti')
    satirlar = [s for s in o.splitlines() if s.strip()]
    kalip = [r'^jax \S+, jaxlib \S+, kart .*', r'^\[lam\S+\] denetim geçti .*', r'^\[lam\S+\] kol \S+ bitti \(\d+\.\d dk\)$',
             r'^\[lam\S+\] bitti \(\d+\.\d dk\)$', r'^bitti$']
    chk('1d ekran yalnızca künye, denetim ve ilerleme (sonuç sayısı yok)', all(any(re.match(p, s) for p in kalip) for s in satirlar),
        str(satirlar))
    chk('1e günlük başlama zamanlı, sonuç klasörünün dışında', len(glob.glob(os.path.join(gun, 't3_olc_*Z.log'))) == 1)
    mt = os.path.getmtime(os.path.join(cik, 't3_lam4.json'))
    k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', cik, '--kucuk'])
    chk('1f var olan λ atlanır', k == 0 and 'atlandı' in o and os.path.getmtime(os.path.join(cik, 't3_lam4.json')) == mt)

    # 2. 'yok' kolu = sürüm 10 ile A0B0 rekabetinin kodu (o6_degerC.asama_rekabet, motor sürüm 10), bayt düzeyinde
    import o6_jax_e_v10 as o10
    eski = dc.oe; dc.oe = o10
    try:
        p10 = dc.params(4.0, True)
        r10 = dict(bellekli_belleksiz=dc.asama_rekabet(p10, G_bl, G_bz, T.ADIM_K, T.GOZLEM_K),
                   denetim_kendisiyle=dc.asama_rekabet(p10, G_bl, G_bl, T.ADIM_K, T.GOZLEM_K))
    finally:
        dc.oe = eski
    r10 = json.loads(json.dumps(r10, default=float))
    chk("2a 'yok' kolu sürüm 10 rekabetiyle (A0B0'ın kodu) bayt düzeyinde aynı", d['kollar']['yok'] == r10)
    ay = d['kollar']['kopya']['bellekli_belleksiz']['tohumlar'] != d['kollar']['yok']['bellekli_belleksiz']['tohumlar']
    print(f"      betimsel: 'kopya' serisi 'yok'tan farklı mı (küçük gölet): {ay}", flush=True)

    # 3. denetim (A1: geçer ve durdurur)
    chk('3a ayar denetimi: iyi ayar geçer; yanlış bayraklar kalır',
        T.ayar_denetimi(T.ayar(dc, 4.0, True, 'kopya'), 'kopya') == [] and T.ayar_denetimi(T.ayar(dc, 4.0, True, 'yok'), 'yok') == []
        and T.ayar_denetimi(dict(T.ayar(dc, 4.0, True, 'kopya'), yavru_durum=None), 'kopya')
        and T.ayar_denetimi(dict(T.ayar(dc, 4.0, True, 'yok'), say_duzelt=True), 'yok')
        and T.ayar_denetimi(dict(T.ayar(dc, 4.0, True, 'yok'), benzetim_sifirla='hep'), 'yok'))
    chk('3b etkinlik denetimi iyi ayarda geçer (300 adım)', T.etkinlik_denetimi(dc, oe, 4.0, True, gen, 777, 300) == [])
    eski_ayar = T.ayar
    T.ayar = lambda dc_, lam, kucuk, kol: dict(eski_ayar(dc_, lam, kucuk, kol), yavru_durum=None)
    try:
        h = T.etkinlik_denetimi(dc, oe, 4.0, True, gen, 777, 300)
    finally:
        T.ayar = eski_ayar
    chk("3c 'kopya' bayrağı etkisizse durur", any('etkisiz' in x for x in h), str(h))
    eski_ce = oe.cached_engine
    oe.cached_engine = lambda p, **kw: eski_ce(p, **dict(kw, no_repro=True))
    try:
        h = T.etkinlik_denetimi(dc, oe, 4.0, True, gen, 777, 300)
    finally:
        oe.cached_engine = eski_ce
    chk('3d üreme kapalıysa (doğum yok) durur', any('doğum yok' in x for x in h), str(h))
    eski_tp = oe.test_pos; sayac = {'n': 0}

    def tp_kayan(q_, t, n, *x):
        sayac['n'] += 1
        return eski_tp(q_, t + sayac['n'], n, *x)
    oe.test_pos = tp_kayan
    try:
        h = T.etkinlik_denetimi(dc, oe, 4.0, True, gen, 777, 300)
    finally:
        oe.test_pos = eski_tp
    chk('3e kolların başlangıcı farklıysa durur (ortak rastgele sayılar)', any('başlangıç' in x for x in h), str(h))

    # 4. ortam ve girdi (A2)
    k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', os.path.join(tmp, 'x')])
    chk("4a ana ölçüm CPU'da durur (2)", k == 2 and 'ortam denetimi' in o)
    iyi = dict(platform='gpu', kart='Tesla T4', xla_flags='--xla_gpu_deterministic_ops=true')
    chk('4b ortam_denetimi: T4 + deterministik geçer; L4, bayraksız, eksik kalır', T.ortam_denetimi(iyi, False) == []
        and T.ortam_denetimi(dict(iyi, kart='NVIDIA L4'), False) and T.ortam_denetimi(dict(iyi, xla_flags=''), False)
        and T.ortam_denetimi({}, False))
    bos = os.path.join(tmp, 'bos'); os.makedirs(bos)
    k, o = kos(['--asama', 'olc', '--girdi', bos, '--cikti', os.path.join(tmp, 'x'), '--kucuk'])
    chk('4c boş girdi -> DUR', k == 2 and 'df_lam*.json yok' in o)
    k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', os.path.join(tmp, 'x'), '--kucuk', '--lambdalar', '1'])
    chk('4d girdide olmayan λ -> DUR', k == 2 and 'df_lam dosyası yok' in o)
    g2 = os.path.join(tmp, 'es2'); os.makedirs(g2)
    json.dump(dict(G_belleksiz_genom=G_bz.tolist()), open(os.path.join(g2, 'df_lam4.json'), 'w'))
    k, o = kos(['--asama', 'olc', '--girdi', g2, '--cikti', os.path.join(tmp, 'x2'), '--kucuk'])
    chk('4e genom alanı eksik -> DUR', k == 2 and 'zorunlu alan eksik' in o)
    g3 = os.path.join(tmp, 'es3'); shutil.copytree(gir, g3)
    k, o = kos(['--asama', 'olc', '--girdi', g3, '--cikti', os.path.join(tmp, 'x3')])
    chk('4f --kucuk olmadan yedi λ istenir (CPU denetiminden sonra; burada ortam önce durdurur)', k == 2)

    # 5. ayır ve seri_A0B0.py (değiştirilmeden)
    k, o = kos(['--asama', 'ayir', '--cikti', cik])
    chk('5a ayir: iki kol klasörü, A0B0 biçimi', k == 0 and sorted(os.listdir(os.path.join(cik, 'ayrik'))) == ['kopya', 'yok']
        and os.listdir(os.path.join(cik, 'ayrik', 'yok')) == ['rekabet_lam4.json'])
    r = subprocess.run([sys.executable, 'seri_A0B0.py', os.path.join(cik, 'ayrik', 'kopya')], capture_output=True, text=True)
    chk('5b seri_A0B0.py ayrık klasörü okur (başlık + 6 satır: 2 yarış × 3 tohum)', r.returncode == 0
        and len(r.stdout.strip().splitlines()) == 7, r.stderr[-200:])
    dd = json.load(open(os.path.join(cik, 't3_lam4.json'))); del dd['kollar']['yok']
    json.dump(dd, open(os.path.join(cik, 't3_lam4.json'), 'w'))
    k, o = kos(['--asama', 'ayir', '--cikti', cik])
    chk('5c ayir: kol eksik -> DUR', k == 2 and 'kollar' in o)
    k, o = kos(['--asama', 'ayir', '--cikti', bos])
    chk('5d ayir: boş klasör -> DUR', k == 2)

    # 6. hız
    k, o = kos(['--hiz', '--girdi', gir, '--kucuk'])
    chk('6 --hiz: adım ve λ başına süre, birim', isinstance(k, dict) and k['adim_s'] > 0 and k['T7_s'] > k['lam_s'] > 0 and 'birim' in o)
finally:
    shutil.rmtree(tmp)
print(f'\n{sum(SONUC)}/{len(SONUC)} geçti', flush=True)
raise SystemExit(0 if all(SONUC) else 1)
