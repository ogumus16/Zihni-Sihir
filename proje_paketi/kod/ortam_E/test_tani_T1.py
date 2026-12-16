"""tani_T1.py sürüm 8 sınamaları (sürüm 7'nin 85'i, §24.94 için güncellenmiş: 1c sürüm 8 ve künyede j4, 7o --jkok olc ile de;
yeni 7t olc oturum kapısı, 7u kapısız t1 dosyası) (sürüm 7: sürüm 6'nın 83'ü, §24.93 için güncellenmiş: J2 izi koyan yardımcı aynı oturumda J4'ü
gerçek üreticiyle (ortam_J karsilastir) yazar, A1 ölçümü J4'ten sonra; yeni 0c, 7s) (sürüm 6: 79'u, §24.92 için güncellenmiş: ayrım --j0 --jkok, referanslar a1_bagla sürüm 4
ile (J2 a1_yolu ↔ A1; A1 girdisi gir2 = gir + λ₁), yeni 0b, 5a3, 7c9, 7r; sürüm 5: ayrım tekrarı 7c2–7c8, J0 eki 7d2, λ değeri
ve a1_j0 8a–8e) (küçük gölet, CPU; sonuçlar veri değildir). python3 test_tani_T1.py
o6_jax_e_v10.py ve olcum_A0B0_T4.py aynı klasörde olmalı. Referans dosyaları gerçek üreticisiyle (olcum_A0B0_T4.py --kucuk,
alt süreç) kurulur ve J0'a ortam_J'nin üreticileriyle bağlanır (J1 --kucuk, a1_bagla; A1, §24.80 A)."""
import contextlib, glob, io, json, os, re, shutil, subprocess, sys, tempfile, time
import numpy as np
import o6_jax_e as oe
import o6_degerC as dc
import tani_T1 as T
import kunye_ortak as ko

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


def jw(yol, d):
    with open(yol, 'w') as f:
        json.dump(d, f)


KISA0, TAM0, NK0 = dc.KISA, dc.TAM, dc.N_KLON
tmp = tempfile.mkdtemp()
try:
    LAMS = (1 / 256, 4.0)
    q = dc.params(4.0, True); D = dc.duzen(q)
    G_bz = dc.kinezis(q, D, -4, -1, 1).astype(np.float32); G_bl = dc.ema(q, D, 0.5, 0.01, 20, -1, 1).astype(np.float32)
    gir = os.path.join(tmp, 'es'); cik = os.path.join(tmp, 't1'); gun = os.path.join(tmp, 'gunluk'); os.makedirs(gir)
    for L in LAMS:
        jw(os.path.join(gir, f'df_lam{L:g}.json'), dict(G_bellekli_genom=G_bl.tolist(), G_belleksiz_genom=G_bz.tolist(),
                                                        G_ozgun_bellekli_genom=G_bl.tolist(), dF=0.123456789))
    chk('0 λ kümesi o6_degerC ile aynı; kanonik eşleme', T.LAMBDALAR == dc.LAMBDALAR and T.eslem(0.000976562) == 1 / 1024)
    L1 = dict(G_bellekli_genom=G_bl.tolist(), G_belleksiz_genom=G_bz.tolist(), G_ozgun_bellekli_genom=G_bl.tolist())
    gir2 = os.path.join(tmp, 'es_a1'); os.makedirs(gir2)   # A1 girdisi: gir'in iki dosyası + λ₁ (a1_yolu iki λ ister)
    for f in os.listdir(gir):
        shutil.copy(os.path.join(gir, f), gir2)
    jw(os.path.join(gir2, 'df_lam0.000976562.json'), L1)
    import datetime as _dt, jax as _jax, ortam_J as OJ
    JX = _jax.__version__
    tek = os.path.join(tmp, 'tekerlekler'); JR = os.path.join(tmp, 'J')
    def j0_kur(yeniden):
        ad, onc = OJ.j0_hedefi(tek, JX, yeniden); h = os.path.join(tek, ad); os.makedirs(h)
        open(os.path.join(h, 'jax-0-py3-none-any.whl'), 'wb').write(b'tekerlek')
        OJ.liste_yaz(h, JX, yeniden, onc); return os.path.join(h, 'liste.json')
    def oj(argv):
        with contextlib.redirect_stdout(io.StringIO()):
            return OJ.main(argv)
    IZ0 = []
    def iz_koy(liste, oturum=None, j4=True):
        """J2 izi: gerçek üreticinin izi (0b; iz --kucuk --girdi gir2) bu J0'ın kayıt klasörüne, J0 ve oturum alanlarıyla.
        j4: aynı oturumda J4 (§24.93) gerçek üreticiyle (ortam_J karsilastir); J3'ü tamamlanmış tur için klasöre bir kez üç
        eski oturumun izi (0b'nin kopyası; 80, 77, 50 saat önce) ve kesik izi (0b'nin istila_kopya'sıyla, ZORUNLU_KESIK)."""
        ad = os.path.basename(os.path.dirname(liste)); t = os.path.join(JR, ad, 'tur1'); os.makedirs(t, exist_ok=True)
        ot = oturum or OJ.oturum_kimligi(); var_ = glob.glob(os.path.join(t, 'iz_2*.json'))
        z0 = json.load(open(IZ0[0])); kim = OJ.j0_kimligi(liste)
        if not any(json.load(open(f)).get('oturum') == ot for f in var_):
            z = dict(z0, j0_klasor=ad, j0_kimligi=kim, oturum=ot)
            jw(os.path.join(t, f'iz_2099{len(var_)}.json'), z)
        if not j4 or any(json.load(open(f))['oturum'] == ot for f in glob.glob(os.path.join(t, 'j4_*.json'))):
            return
        if not os.path.exists(os.path.join(t, 'iz_20000.json')):
            t0 = OJ._zaman(z0['utc'])
            for i, sa in enumerate((-80, -77, -50)):
                jw(os.path.join(t, f'iz_2000{i}.json'), dict(z0, j0_klasor=ad, j0_kimligi=kim, oturum=f'eski-{i}',
                                                             utc=(t0 + _dt.timedelta(hours=sa)).isoformat()))
            jw(os.path.join(t, 'iz_kesik_20000.json'), dict(istila_kopya=z0['iz']['istila_kopya'], j0_klasor=ad,
                                                            j0_kimligi=kim, tur=1, utc=z0['utc'], surum=OJ.SURUM))
        eski = OJ.oturum_kimligi; OJ.oturum_kimligi = lambda: ot
        try:
            r_ = oj(['--asama', 'karsilastir', '--cikti', JR, '--klasor', tek, '--j0ad', ad])
        finally:
            OJ.oturum_kimligi = eski
        assert r_ == 0, 'sınama kurulumu: J4 geçmedi'
    def j4_son(liste, oturum):
        ad = os.path.basename(os.path.dirname(liste))
        return max((f for f in glob.glob(os.path.join(JR, ad, 'tur*', 'j4_*.json')) if json.load(open(f))['oturum'] == oturum),
                   key=lambda f: (OJ._zaman(json.load(open(f))['utc']), f))
    def a1_ref(klasor, liste, ek=(), girdi=None):
        """Gerçek üreticiler: J1 (--kucuk) → J2 izi ve J4 bu oturumda → olcum_A0B0_T4.py (alt süreç) → ortam_J a1_bagla (sürüm 5)."""
        ad = os.path.basename(os.path.dirname(liste))
        oj(['--asama', 'denetle', '--cikti', JR, '--klasor', tek, '--j0ad', ad, '--kucuk']); iz_koy(liste); time.sleep(1.1)
        r = subprocess.run([sys.executable, 'olcum_A0B0_T4.py', '--asama', 'olc', '--girdi', girdi or gir2, '--cikti', klasor,
                            '--kucuk'] + list(ek), capture_output=True, text=True)
        return r.returncode, oj(['--asama', 'a1_bagla', '--cikti', JR, '--klasor', tek, '--j0ad', ad, '--a1', klasor]), r.stderr
    LA = j0_kur(False)
    adA = os.path.basename(os.path.dirname(LA))
    kiz = oj(['--asama', 'iz', '--cikti', JR, '--klasor', tek, '--j0ad', adA, '--kucuk', '--girdi', gir2])
    IZ0[:] = sorted(glob.glob(os.path.join(JR, adA, 'tur1', 'iz_2*.json')))
    chk('0b J2 izi gerçek üreticiyle (ortam_J iz --kucuk --girdi gir2): oturum ve a1_yolu iki λ', kiz == 0 and len(IZ0) == 1
        and json.load(open(IZ0[0]))['oturum'] == OJ.oturum_kimligi()
        and sorted(json.load(open(IZ0[0]))['ayrinti']['a1_yolu']) == ['0.000976562', '4'])
    AY = ['--j0', LA, '--jkok', JR]
    chk('0c J4 kaydının zorunlu alanları ve j3_bastan adı ortam_J ile aynı (§24.93)', T.ZORUNLU_J4 == OJ.ZORUNLU_J4
        and T.BASTAN == OJ.BASTAN)

    # 1. uçtan uca --kucuk
    k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', cik, '--kucuk', '--gunluk', gun, '--j0', LA])
    chk('1a olc biter (0), iki λ dosyası', k == 0 and sorted(os.listdir(cik)) == ['t1_lam0.00390625.json', 't1_lam4.json'], o[-300:])
    with open(os.path.join(cik, 't1_lam4.json')) as f:
        d = json.load(f)
    chk('1b üç kip × üç genom × tohum sayısı', all(len(d[kip][g]) == len(dc.BAG_TOHUM) for kip in T.KIPLER for g in T.OLCU.values()))
    ku = d['kunye']
    chk('1c künye: kod (beş, kunye_ortak dahil), ortam (ortak adlar), sürüm 1 alanları, zorunlu alanlar',
        set(ku['kod']) == set(T.BEKLENEN) | {'tani_T1.py'} and all(ku['kod'][f] == h for f, h in T.BEKLENEN.items())
        and set(ku['ortam']) == set(ko.ORTAK_ADLAR)
        and all(x in ku for x in ('device_kind', 'jax', 'jaxlib', 'xla_flags', 'matmul_hassasiyeti', 'numpy', 'python',
                                   'argv', 'kipler', 'baslama_utc') + T.ZORUNLU_KUNYE_T1)
        and all(x in d for x in T.ZORUNLU_T1) and ku['surum'] == 8 and ku['onceki'] is None and ku['j4'] is None and ku['j0']['kimlik'] == OJ.j0_kimligi(LA)
        and d['denetim'] == 'gecti' and d['lam'] == 4.0 and d['lam_deger'] == 4.0 and d['lam_dizge'] == '4')
    satirlar = [s for s in o.splitlines() if s.strip()]
    kalip = [r'^jax \S+, jaxlib \S+, kart .*', r'^\[lam\S+\] denetim geçti .*', r'^\[lam\S+\] bitti \(\d+\.\d dk\)$', r'^bitti$']
    chk('1d ekran yalnızca künye, denetim ve ilerleme satırları (sonuç sayısı yok)',
        all(any(re.match(p, s) for p in kalip) for s in satirlar), str(satirlar[:6]))
    gl = glob.glob(os.path.join(gun, 't1_olc_*Z.log'))
    chk('1e günlük başlama zamanlı ad, sonuç klasörünün dışında', len(gl) == 1 and 'bitti' in open(gl[0], encoding='utf-8').read()
        and not any(x.endswith('.log') for x in os.listdir(cik)))
    mt = os.path.getmtime(os.path.join(cik, 't1_lam4.json'))
    k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', cik, '--kucuk', '--j0', LA])
    chk('1f var olan λ atlanır', os.path.getmtime(os.path.join(cik, 't1_lam4.json')) == mt and 'atlandı' in o)

    # 2. 'yok' kipi = sürüm 10 ile birebir; 'hep' ve 'yari' farklı
    import o6_jax_e_v10 as o10
    dc.KISA, dc.TAM, dc.N_KLON = 60, 120, 30
    eski = dc.oe; dc.oe = o10
    try:
        ref = {g: dc.tam_kazanc(dc.params(4.0, True), np.asarray(G, np.float32), dc.BAG_TOHUM).tolist()
               for g, G in (('G_bellekli', G_bl), ('G_belleksiz', G_bz))}
    finally:
        dc.oe = eski; dc._FN.clear()
    chk("2a 'yok' kipi (sürüm 11, bayraklar kapalı) sürüm 10 ile bayt düzeyinde aynı", all(d['yok'][g] == ref[g] for g in ref))
    chk("2b 'hep' ve 'yari' bellekli genomda 'yok'tan farklı", d['hep']['G_bellekli'] != d['yok']['G_bellekli']
        and d['yari']['G_bellekli'] != d['yok']['G_bellekli'] and d['hep']['G_bellekli'] != d['yari']['G_bellekli'])

    # 3. denetim (§24.69 B1)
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
    chk('3c bölünme benzetimi kapalıyken etkinlik denetimi kalır', any('shed = 0' in x for x in h) and any('etkisiz' in x for x in h), str(h))
    eski_fn = dc._fn
    import jax

    def fn_ureme(q, adim):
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
    chk('3d üreme açık işlevde etkinlik denetimi kalır', len(h) > 0 and any('shed = 0' in x or 'N_KLON' in x for x in h), str(h))
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0

    # 4. ortam ve girdi (A2)
    k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', os.path.join(tmp, 'x')])
    chk("4a ana ölçüm CPU'da durur (2)", k == 2 and 'ortam denetimi' in o)
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    iyi = dict(platform='gpu', kart='Tesla T4', xla_flags='--xla_gpu_deterministic_ops=true')
    chk('4b ortam_denetimi (ortak adlar): T4 + deterministik geçer; L4, bayraksız, eksik alan kalır',
        T.ortam_denetimi(iyi, False) == [] and T.ortam_denetimi(dict(iyi, kart='NVIDIA L4'), False)
        and T.ortam_denetimi(dict(iyi, xla_flags=''), False) and T.ortam_denetimi({}, False))
    k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', os.path.join(tmp, 'x'), '--kucuk', '--lambdalar', '0.015625'])
    chk('4c --lambdalar girdide olmayan λ -> DUR (sürüm 1 KeyError)', k == 2 and 'df_lam dosyası yok' in o, o[-200:])
    bos = os.path.join(tmp, 'bos'); os.makedirs(bos)
    k, o = kos(['--asama', 'olc', '--girdi', bos, '--cikti', os.path.join(tmp, 'x'), '--kucuk'])
    chk('4d boş girdi klasörü -> DUR', k == 2 and 'df_lam*.json yok' in o)
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0

    # 5. referans (§24.79 B3; A2; §24.81 B). Referans gerçek üreticiyle: olcum_A0B0_T4.py --kucuk (alt süreç, sürüm 10)
    rk = os.path.join(tmp, 'ref')
    rc_, kb_, er_ = a1_ref(rk, LA)
    chk('5.0 referans üreticisi (olcum_A0B0_T4.py --kucuk) ve a1_bagla biter', rc_ == 0 and kb_ == 0
        and sorted(os.listdir(rk)) == ['a1_j0.json', 'olcum_lam0.000976562.json', 'olcum_lam0.00390625.json', 'olcum_lam4.json'], er_[-300:])
    yol = os.path.join(rk, 'olcum_lam4.json'); asil = json.load(open(yol))
    k, o = kos(['--asama', 'referans', '--cikti', cik, '--referans', rk, '--kucuk'])
    rr = json.load(open(os.path.join(cik, 't1_referans.json')))
    chk('5a gerçek üretici biçimiyle birebir: çıkış 0, karar birebir', k == 0 and rr['karar'] == 'birebir'
        and o.count('birebir: True') == 2, o[-300:])
    chk('5a2 t1_referans.json: karar, birebir, en büyük fark, ortak künyeler', all(
        x in rr['tablo']['lam4'] for x in ('karar', 'birebir', 'en_buyuk_mutlak_fark', 'kunye_t1', 'kunye_referans')))
    rk3 = os.path.join(tmp, 'ref3'); shutil.copytree(rk, rk3); bj3 = json.load(open(os.path.join(rk3, 'a1_j0.json')))
    for x in bj3['kosular']:
        x['lambdalar'] = [n for n in x['lambdalar'] if n != 'olcum_lam4.json']
    jw(os.path.join(rk3, 'a1_j0.json'), bj3)
    k, o = kos(['--asama', 'referans', '--cikti', cik, '--referans', rk3, '--kucuk'])
    chk("5a3 referans: kullanılan olcum dosyası a1_j0.json'un ölçüm parçalarında yoksa DUR (§24.92)", k == 2
        and 'ölçüm parçalarında yok' in o, o[-150:])
    b = dict(asil); b['G_bellekli'] = list(asil['G_bellekli']); b['G_bellekli'][0] += 1e-7; jw(yol, b)
    k, o = kos(['--asama', 'referans', '--cikti', cik, '--referans', rk, '--kucuk'])
    chk('5b künye aynı, değer farklı -> DUR_B3 (2)', k == 2 and 'DUR' in o
        and json.load(open(os.path.join(cik, 't1_referans.json')))['karar'] == 'DUR_B3')
    k, o = kos(['--asama', 'oku', '--cikti', cik, '--kucuk'])
    chk('5c DUR_B3 iken ayrım yapılmadan okunmaz', k == 2 and 'önce --asama ayrim' in o)
    k, o = kos(AY + ['--asama', 'ayrim', '--cikti', cik, '--referans', rk, '--girdi', gir, '--kucuk'])
    ay = json.load(open(os.path.join(cik, 't1_ayrim.json')))
    chk('5d ayrım: sürüm 10 referansla birebir değil -> ortam_farki (2)', k == 2 and ay['karar'] == 'ortam_farki'
        and ay['tablo']['lam4']['a1_v10_referansla_birebir'] is False and ay['tablo']['lam4']['a2_v11_t1_ile_birebir'] is True)
    k, o = kos(AY + ['--asama', 'ayrim', '--cikti', cik, '--referans', rk, '--girdi', gir, '--kucuk'])
    chk('5e ayrım bir kez: ikinci çağrı DUR', k == 2 and 'bir kez' in o)
    k, o = kos(['--asama', 'oku', '--cikti', cik, '--kucuk'])
    chk('5f ilk ayrım kararı ortam_farki iken (tekrar yok) okunmaz', k == 2 and '--tekrar' in o, o[-150:])
    os.remove(os.path.join(cik, 't1_ayrim.json')); jw(yol, asil)
    # a2: t1 dosyası bozuk (yeniden üretilemedi)
    t1y = os.path.join(cik, 't1_lam4.json'); t1a = json.load(open(t1y)); t1b = json.loads(json.dumps(t1a))
    t1b['yok']['G_belleksiz'][0] += 1e-7; jw(t1y, t1b)
    kos(['--asama', 'referans', '--cikti', cik, '--referans', rk, '--kucuk'])
    k, o = kos(AY + ['--asama', 'ayrim', '--cikti', cik, '--referans', rk, '--girdi', gir, '--kucuk'])
    ay = json.load(open(os.path.join(cik, 't1_ayrim.json')))
    chk('5g ayrım: sürüm 11 t1 ile birebir değil -> yeniden_uretilemedi (2)', k == 2 and ay['karar'] == 'yeniden_uretilemedi')
    os.remove(os.path.join(cik, 't1_ayrim.json')); jw(t1y, t1a)
    # künye ve dosya hataları (A2)
    b = json.loads(json.dumps(asil)); del b['kunye']['xla_flags']; jw(yol, b)
    k, o = kos(['--asama', 'referans', '--cikti', cik, '--referans', rk, '--kucuk'])
    chk('5h referans künyesinde alan eksik -> DUR (sürüm 1: "aynı" sayıyordu)', k == 2 and 'eksik alan' in o, o[-200:])
    b = json.loads(json.dumps(asil)); b['kunye']['jax'] = '0.0.1'; jw(yol, b)
    k, o = kos(['--asama', 'referans', '--cikti', cik, '--referans', rk, '--kucuk'])
    chk('5i künye farklı (jax) -> kunye_farkli, T1 okunmaz (2)', k == 2 and 'okunmaz' in o
        and json.load(open(os.path.join(cik, 't1_referans.json')))['karar'] == 'kunye_farkli')
    b = json.loads(json.dumps(asil)); b['kunye']['kod']['olcum_A0B0_T4.py'] = '0' * 16; jw(yol, b)
    k, o = kos(['--asama', 'referans', '--cikti', cik, '--referans', rk, '--kucuk'])
    chk('5j referansın kodu beklenen değil -> DUR', k == 2 and 'kodu beklenen değil' in o)
    os.remove(yol)
    k, o = kos(['--asama', 'referans', '--cikti', cik, '--referans', rk, '--kucuk'])
    chk('5k referans dosyası olmayan λ -> DUR (sürüm 1 sessizce geçiyordu)', k == 2 and 'referans dosyası yok' in o)
    jw(yol, asil)
    k, o = kos(['--asama', 'referans', '--cikti', bos, '--referans', rk, '--kucuk'])
    chk('5l boş t1 klasörü -> DUR (sürüm 1: 0 dönüyordu)', k == 2 and 't1_lam*.json yok' in o)
    t1c = json.loads(json.dumps(t1a)); del t1c['hep']; jw(t1y, t1c)
    k, o = kos(['--asama', 'referans', '--cikti', cik, '--referans', rk, '--kucuk'])
    chk('5m t1 dosyasında zorunlu alan eksik -> DUR', k == 2 and 'zorunlu alan eksik' in o)
    jw(t1y, t1a)
    k, o = kos(['--asama', 'referans', '--cikti', cik, '--referans', rk])
    chk('5n --kucuk olmadan yedi λ istenir -> DUR', k == 2 and ('kucuk' in o or 'yedi λ' in o), o[-200:])

    # 5o–5q. program farkı dalı (§24.81 B (a3)): sürüm 11 programı yapay olarak farklılaştırılır (ic_gurultu 'sabit')
    cik2 = os.path.join(tmp, 't1b'); eski_ayar = T.ayar; eski_et = T.etkinlik_denetimi
    T.ayar = lambda dc_, lam, kucuk, kip: dict(eski_ayar(dc_, lam, kucuk, kip), ic_gurultu='sabit')
    T.etkinlik_denetimi = lambda *x: []          # yapay program; kip denetimi bu sınamanın konusu değil
    try:
        k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', cik2, '--kucuk', '--lambdalar', '4', '--j0', LA])
        T.etkinlik_denetimi = eski_et
        dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
        rk2 = os.path.join(tmp, 'ref2'); os.makedirs(rk2); shutil.copy(yol, rk2); shutil.copy(os.path.join(rk, 'a1_j0.json'), rk2)
        k, o = kos(['--asama', 'referans', '--cikti', cik2, '--referans', rk2, '--kucuk'])
        chk('5o yapay program farkı -> DUR_B3', k == 2 and json.load(open(os.path.join(cik2, 't1_referans.json')))['karar'] == 'DUR_B3')
        T.ESIK_B3, esik0 = 10.0, T.ESIK_B3
        k, o = kos(AY + ['--asama', 'ayrim', '--cikti', cik2, '--referans', rk2, '--girdi', gir, '--kucuk'])
        ay = json.load(open(os.path.join(cik2, 't1_ayrim.json')))
        chk('5p a1 ve a2 tutuyor, fark eşik altında -> program_farki_esik_alti (0)', k == 0 and ay['karar'] == 'program_farki_esik_alti'
            and ay['tablo']['lam4']['a1_v10_referansla_birebir'] and ay['tablo']['lam4']['a2_v11_t1_ile_birebir'], str(ay['tablo']))
        os.remove(os.path.join(cik2, 't1_ayrim.json')); T.ESIK_B3 = 0.0
        k, o = kos(AY + ['--asama', 'ayrim', '--cikti', cik2, '--referans', rk2, '--girdi', gir, '--kucuk'])
        ay2 = json.load(open(os.path.join(cik2, 't1_ayrim.json')))
        fark = ay2['tablo']['lam4']['dF_fark']
        chk('5q aynı fark eşik 0 ile -> program_farki_esik_ustu (2)', k == 2 and ay2['karar'] == 'program_farki_esik_ustu'
            and fark > 0, f'dF_fark {fark:.3g}')
        T.ESIK_B3 = esik0
        os.remove(os.path.join(cik2, 't1_ayrim.json')); T.ESIK_B3 = 10.0
        kos(AY + ['--asama', 'ayrim', '--cikti', cik2, '--referans', rk2, '--girdi', gir, '--kucuk']); T.ESIK_B3 = esik0
        k, o = kos(['--asama', 'oku', '--cikti', cik2, '--kucuk'])
        chk('5r eşik altı ayrımdan sonra okunur (0), not yazılır', k == 0 and 'program farkı' in o, o[-300:])
    finally:
        T.ayar = eski_ayar; T.etkinlik_denetimi = eski_et; dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0

    # 6. okuma kuralı (§24.83)
    kos(['--asama', 'referans', '--cikti', cik, '--referans', rk, '--kucuk'])
    k, o = kos(['--asama', 'oku', '--cikti', cik, '--girdi', gir, '--kucuk'])
    ok = json.load(open(os.path.join(cik, 't1_okuma.json')))
    chk('6a birebir referansla okuma: 0; kilitli iki λ, D_m, D_2, aile değişimi', k == 0 and set(ok['kilitli']) == {'lam0.00390625', 'lam4'}
        and all(x in ok['tablo']['lam4']['dF'] for x in ('dF_yok', 'dF_sifir_m', 'dF_sifir', 'D_m', 'D_2', 'D_yari_m'))
        and 'bellekli_hep' in ok['tablo']['lam4']['aile_degisimi'] and 'belleksiz_hep' in ok['tablo']['lam4']['aile_degisimi'], o[-400:])
    import olcum_A0B0_T4 as OL
    t1 = json.load(open(t1y))
    Dj, se, ga, _ = OL.jack_t((t1['yok']['G_bellekli'], t1['yok']['G_belleksiz']), (t1['hep']['G_bellekli'], t1['yok']['G_belleksiz']))
    x = ok['tablo']['lam4']['dF']['D_m']
    chk('6b D_m jackknife-t olcum_A0B0_T4.jack_t ile aynı (üretici yöntemi)', abs(x['D'] - Dj) < 1e-12
        and (not np.isfinite(se) or (abs(x['SE'] - se) < 1e-12 and abs(x['GA90'][0] - ga[0]) < 1e-12)), f'{x["D"]} {Dj}')
    rng = np.random.default_rng(1)
    def sahte(m_yok, m_hep, n=1.0, sd=0.01):
        tt = {kip: {} for kip in T.KIPLER}
        for kip, mm in (('yok', m_yok), ('hep', m_hep), ('yari', (m_yok + m_hep) / 2)):
            tt[kip] = dict(G_bellekli=(mm + sd * rng.standard_normal(12)).tolist(), G_ozgun=(mm + sd * rng.standard_normal(12)).tolist(),
                           G_belleksiz=(n + sd * rng.standard_normal(12)).tolist())
        return tt
    s1 = T.lam_oku(sahte(2.0, 1.2))['dF']['D_m']['sinif']; s2 = T.lam_oku(sahte(2.0, 2.0))['dF']['D_m']['sinif']
    s3 = T.lam_oku(sahte(2.0, -0.5))['dF']['D_m']['sinif']; s4 = T.lam_oku(sahte(-0.2, -0.3))['dF']['D_m']['sinif']
    s5 = T.lam_oku(sahte(2.0, 4.0, n=1.9))['dF']['D_m']['sinif']
    chk('6c sınıflar (sahte): düşüş -> dustu, aynı -> esdeger, hep ≤ 0 -> yasanamaz, yok ≤ 0 -> tanimsiz, artış -> artti',
        (s1, s2, s3, s4, s5) == ('dustu', 'esdeger', 'yasanamaz', 'tanimsiz', 'artti'), str((s1, s2, s3, s4, s5)))
    chk('6d sinif sırası: ±ε içindeki anlamlı düşüş esdeger', T.sinif(2.0, 1.99, [-0.02, -0.01]) == 'esdeger'
        and T.sinif(2.0, 1.5, [-0.3, 0.1]) == 'belirsiz')
    jw(os.path.join(cik, 't1_referans.json'), dict(karar='kunye_farkli', tablo={}))
    k, o = kos(['--asama', 'oku', '--cikti', cik, '--kucuk'])
    chk('6e referans kararı kunye_farkli -> okunmaz', k == 2 and 'okunmaz' in o)
    os.remove(os.path.join(cik, 't1_referans.json'))
    k, o = kos(['--asama', 'oku', '--cikti', cik, '--kucuk'])
    chk('6f t1_referans.json yoksa okunmaz', k == 2 and 'önce --asama referans' in o)
    chk('6g kunye_ortak: istila ↔ olcum ailesinde aygit farklı anlam; normal ile doğru karşılaştırma',
        ko.karsilastir(dict(aygit='Tesla T4', platform='gpu', jax_surumu='1', xla_flags='x'), 'istila',
                       dict(aygit='gpu', device_kind='Tesla T4', jax='1', xla_flags='x'), 'olcum', ('kart', 'platform', 'jax', 'xla_flags')) == [])
    try:
        ko.karsilastir(dict(aygit='Tesla T4'), 'istila', dict(device_kind='Tesla T4'), 'olcum', ('kart', 'numpy')); ek = False
    except ko.EksikKunye:
        ek = True
    try:
        ko.normal({}, 'bilinmeyen'); bil = False
    except ko.EksikKunye:
        bil = True
    chk('6h kunye_ortak: eksik alan ve bilinmeyen aile durdurur (A2)', ek and bil)

    # 7. §24.81 B (a1) → C (iii) yeniden tabanlama dalı (§24.87, §24.90). Dosyalar gerçek üreticiyle (olc, referans, ayrım;
    # J0 kayıtları ortam_J.j0_hedefi + liste_yaz). X' = X gerçek durum: aynı jax, iki ayrı J0 kaydı.
    time.sleep(1.1); LB = j0_kur(True)
    chk('7.0 J0 kimliği: ortam_J ile tani_T1 aynı tanım; iki kayıt ayrı kimlik, tekerlek özeti aynı; t2 klasörü',
        T.j0_oku(LA)['kimlik'] == OJ.j0_kimligi(LA) and T.j0_oku(LA)['kimlik'] != T.j0_oku(LB)['kimlik']
        and T.j0_oku(LA)['tekerlek_ozeti'] == T.j0_oku(LB)['tekerlek_ozeti']
        == OJ.tekerlek_ozeti(json.load(open(LA))['dosyalar']) and os.path.basename(os.path.dirname(LB)) == f'jax_{JX}_t2')
    cx = os.path.join(tmp, 't1_X'); cy = os.path.join(tmp, 't1_Xp')
    k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', cx, '--kucuk', '--lambdalar', '4', '--j0', LA])
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    d0 = json.load(open(os.path.join(cx, 't1_lam4.json')))
    chk('7.1 olc --j0: künyede j0 (klasör, kimlik, X)', k == 0 and d0['kunye']['j0']['kimlik'] == OJ.j0_kimligi(LA)
        and d0['kunye']['j0']['X'] == JX, o[-200:])
    k, o = kos(['--asama', 'yarim', '--cikti', cx, '--j0_yeni', LB, '--kucuk'])
    chk('7a ayrım yokken yarım yazılmaz (DUR)', k == 2 and 't1_ayrim.json yok' in o and not os.path.exists(os.path.join(cx, T.YARIM)))
    k, o = kos(['--asama', 'yarim', '--cikti', cik2, '--j0_yeni', LB, '--kucuk'])
    chk('7b ayrım kararı program_farki_esik_alti iken yarım yazılmaz (DUR)', k == 2 and 'yalnızca ortam_farki' in o, o[-200:])
    b = json.loads(json.dumps(asil)); b['G_bellekli'][0] += 1e-7; jw(yol, b)
    kos(['--asama', 'referans', '--cikti', cx, '--referans', rk, '--kucuk'])
    k, o = kos(AY + ['--asama', 'ayrim', '--cikti', cx, '--referans', rk, '--girdi', gir, '--kucuk'])
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    jw(yol, asil)
    chk('7c kurulum: ayrım ortam_farki ((a1) A1\'in üreticisiyle alt süreçte); ileti yeni oturumda tekrarı gösterir (§24.91)',
        json.load(open(os.path.join(cx, 't1_ayrim.json')))['karar'] == 'ortam_farki' and '--tekrar' in o, o[-200:])
    # §24.91: ayrım tekrarı (referans hâlâ bozuk: (a1) yine tutmaz)
    b = json.loads(json.dumps(asil)); b['G_bellekli'][0] += 1e-7; jw(yol, b)
    k, o = kos(['--asama', 'yarim', '--cikti', cx, '--j0_yeni', LB, '--kucuk'])
    chk('7c2 tekrar yokken yarım yazılmaz (DUR)', k == 2 and 't1_ayrim_2.json yok' in o and not os.path.exists(os.path.join(cx, T.YARIM)), o[-150:])
    cxx = os.path.join(tmp, 't1_XX'); shutil.copytree(cx, cxx); cxr = os.path.join(tmp, 't1_XR'); shutil.copytree(cx, cxr)
    k, o = kos(AY + ['--asama', 'ayrim', '--tekrar', '--cikti', cx, '--referans', rk, '--girdi', gir, '--kucuk'])
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    chk('7c3 tekrar aynı oturumda (oturum kimliği aynı) -> DUR; ret kaydı yazılır (§24.92)', k == 2 and 'yeni bir oturumda' in o
        and not os.path.exists(os.path.join(cx, T.AYRIM_2)) and len(glob.glob(os.path.join(cx, T.RET_ON + '*.json'))) == 1
        and 'ret 1/3' in o, o[-150:])
    eski_ot = T.oturum_kimligi; eski_oj = OJ.oturum_kimligi; OJ.oturum_kimligi = lambda: 'yeni-oturum'
    try:   # yeni oturum: J1 ve J2 o oturumda (gerçek üretici J1; iz 0b'nin kopyası)
        time.sleep(1.1); oj(['--asama', 'denetle', '--cikti', JR, '--klasor', tek, '--j0ad', adA, '--kucuk']); iz_koy(LA, 'yeni-oturum')
    finally:
        OJ.oturum_kimligi = eski_oj
    T.oturum_kimligi = lambda: 'yeni-oturum'
    try:
        k, o = kos(AY + ['--asama', 'ayrim', '--tekrar', '--cikti', cx, '--referans', rk, '--girdi', gir, '--kucuk'])
        dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
        a2 = json.load(open(os.path.join(cx, T.AYRIM_2))); a1_ = json.load(open(os.path.join(cx, T.AYRIM)))
        chk('7c4 tekrar yeni oturumda: ortam_farki (2); ikinci kayıt, birincisi yerinde; ileti yeniden tabanlama', k == 2
            and a2['karar'] == 'ortam_farki' and a2['tekrar'] is True and a2['ilk_karar'] == 'ortam_farki'
            and a2['oturum'] == 'yeni-oturum' and a1_['karar'] == 'ortam_farki' and 'iki kez' in o, o[-200:])
        k, o = kos(AY + ['--asama', 'ayrim', '--tekrar', '--cikti', cx, '--referans', rk, '--girdi', gir, '--kucuk'])
        chk('7c5 üçüncü ayrım yok (DUR)', k == 2 and 'üçüncü ayrım yok' in o)
        jw(yol, asil)
        k, o = kos(AY + ['--asama', 'ayrim', '--tekrar', '--cikti', cxx, '--referans', rk, '--girdi', gir, '--kucuk'])
        dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
        ax = json.load(open(os.path.join(cxx, T.AYRIM_2)))
        k2, o2 = kos(['--asama', 'oku', '--cikti', cxx, '--kucuk'])
        k3, o3 = kos(['--asama', 'yarim', '--cikti', cxx, '--j0_yeni', LB, '--kucuk'])
        chk("7c6 tekrarda (a1) tuttu: karar o kararın dalı (eşik altı, 0); okunur ve not 'oturuma özgü'; yarım yazılmaz",
            k == 0 and ax['karar'] == 'program_farki_esik_alti' and 'oturuma özgü' in o and k2 == 0 and 'oturuma özgü' in o2
            and k3 == 2 and 'tekrarının kararı' in o3, o[-150:] + ' | ' + o3[-150:])
        k, o = kos(AY + ['--asama', 'ayrim', '--tekrar', '--cikti', cik2, '--referans', rk2, '--girdi', gir, '--kucuk'])
        chk("7c7 ilk ayrım ortam_farki değilken --tekrar DUR", k == 2 and "yalnızca ilk ayrım 'ortam_farki'" in o, o[-150:])
    finally:
        T.oturum_kimligi = eski_ot; jw(yol, asil)
    ot = T.oturum_kimligi()
    chk('7c8 oturum kimliği okunuyor (Linux boot_id) ve ilk ayrımın kaydında; ayrım kaydında j0, j1 ve j2_izleri (§24.92)',
        ot is not None and a1_['oturum'] == ot and a1_['j0']['kimlik'] == OJ.j0_kimligi(LA) and a1_['j1']['dosya'].startswith('j1_')
        and a2['j2_izleri'] and a2['j1']['dosya'] != a1_['j1']['dosya'])
    rr_ = []
    for i_ in range(3):
        rr_.append(kos(AY + ['--asama', 'ayrim', '--tekrar', '--cikti', cxr, '--referans', rk, '--girdi', gir, '--kucuk']))
        time.sleep(1.1)
    T.oturum_kimligi = lambda: 'yeni-oturum'
    try:
        k4_, o4_ = kos(AY + ['--asama', 'ayrim', '--tekrar', '--cikti', cxr, '--referans', rk, '--girdi', gir, '--kucuk'])
    finally:
        T.oturum_kimligi = eski_ot
    chk('7c9 tekrarın oturum reddi en çok 3 kez; sonra yeni oturumda da DUR (karar kullanıcının; ölçmeden, ret kaydı eklenmez)',
        all(x[0] == 2 and 'yeni bir oturumda' in x[1] for x in rr_) and k4_ == 2 and 'karar kullanıcının' in o4_
        and len(glob.glob(os.path.join(cxr, T.RET_ON + '*.json'))) == 3 and not os.path.exists(os.path.join(cxr, T.AYRIM_2)),
        o4_[-150:])
    k, o = kos(['--asama', 'yarim', '--cikti', cx, '--j0_yeni', LA, '--kucuk'])
    chk("7d X' J0'ı X'inkiyle aynı kayıt ise yarım yazılmaz (DUR)", k == 2 and 'yeni bir J0 kaydı' in o)
    LN = os.path.join(tmp, 'j0n', 'liste.json'); os.makedirs(os.path.dirname(LN)); dn = json.load(open(LB))
    jw(LN, dict(dn, yeniden=False, utc='n'))
    LW = os.path.join(tmp, 'j0w', 'liste.json'); os.makedirs(os.path.dirname(LW))
    jw(LW, dict(dn, onceki_j0=dict(dn['onceki_j0'], kimlik='0' * 16), utc='w'))
    k, o = kos(['--asama', 'yarim', '--cikti', cx, '--j0_yeni', LN, '--kucuk'])
    k2, o2 = kos(['--asama', 'yarim', '--cikti', cx, '--j0_yeni', LW, '--kucuk'])
    chk("7d2 j0_yeni yeniden tabanlama J0'ı değil ya da önceki J0'ı T1'inki değil -> DUR (D-017 m. 4.3)", k == 2 and k2 == 2
        and 'yeniden tabanlama J0' in o and 'yeniden tabanlama J0' in o2 and not os.path.exists(os.path.join(cx, T.YARIM)))
    k, o = kos(['--asama', 'yarim', '--cikti', cx, '--j0_yeni', LB, '--kucuk'])
    y = json.load(open(os.path.join(cx, T.YARIM)))
    chk("7e X' = X (aynı jax, yeni J0) yarım kaydı (0): zorunlu alanlar, iki kimlik, tekerlekler aynı; dosyalar yerinde",
        k == 0 and all(x in y for x in T.ZORUNLU_YARIM) and y['jax_eski'] == y['jax_yeni'] == JX
        and y['j0_eski']['kimlik'] == OJ.j0_kimligi(LA) and y['j0_yeni']['kimlik'] == OJ.j0_kimligi(LB)
        and y['tekerlekler_ayni'] is True and y['ayrim_karari'] == 'ortam_farki'
        and {'t1_lam4.json', 't1_referans.json', 't1_ayrim.json'} <= set(os.listdir(cx)), o[-200:])
    k, o = kos(['--asama', 'yarim', '--cikti', cx, '--j0_yeni', LB, '--kucuk'])
    chk('7f yarım kaydı bir kez (ikinci çağrı DUR)', k == 2 and 'bir kez' in o)
    k1, o1 = kos(['--asama', 'oku', '--cikti', cx, '--kucuk'])
    k2, o2 = kos(['--asama', 'referans', '--cikti', cx, '--referans', rk, '--kucuk'])
    k3, o3 = kos(['--asama', 'olc', '--girdi', gir, '--cikti', cx, '--kucuk', '--lambdalar', '4', '--j0', LA])
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    chk('7g yarım klasör okunmaz, referansa ve ölçüme girmez (DUR)', (k1, k2, k3) == (2, 2, 2)
        and all('yarım sayıldı' in x for x in (o1, o2, o3)))
    k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', os.path.join(tmp, 'x7'), '--kucuk', '--j0', LB, '--onceki', cik])
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    chk('7h --onceki yarım kaydı olmayan klasör -> DUR', k == 2 and f'{T.YARIM} yok' in o)
    k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', cx, '--kucuk', '--j0', LB, '--onceki', cx])
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    chk('7i --cikti yarım klasörün kendisi (--onceki ile aynı) -> DUR', k == 2 and 'yarım sayıldı' in o)
    k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', os.path.join(tmp, 'x8'), '--kucuk', '--lambdalar', '4',
                '--j0', LA, '--onceki', cx])
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    chk("7j bu oturumun J0'ı yarım kaydının j0_yeni'si değil -> DUR", k == 2 and "X' J0'ıyla ölçülmeli" in o, o[-200:])
    cw = os.path.join(tmp, 't1_W'); shutil.copytree(cx, cw); jw(os.path.join(cw, T.YARIM), dict(y, jax_yeni='8.8.8'))
    k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', os.path.join(tmp, 'x9'), '--kucuk', '--j0', LB, '--onceki', cw])
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    chk("7j2 yarım kaydının jax_yeni'si bu oturumun jax'ı değil -> DUR", k == 2 and "X' ile ölçülmeli" in o)
    k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', cy, '--kucuk', '--lambdalar', '4', '--j0', LB, '--onceki', cx])
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    dy = json.load(open(os.path.join(cy, 't1_lam4.json')))
    on = dy['kunye']['onceki']
    chk("7k X' ile baştan (0): künyede onceki (klasör, X, X', iki J0 kimliği, yarım özeti), j0 = B; değerler aynı",
        k == 0 and on['klasor'] == 't1_X' and on['jax_eski'] == on['jax_yeni'] == JX and on['j0_eski'] == OJ.j0_kimligi(LA)
        and on['j0_yeni'] == OJ.j0_kimligi(LB) == dy['kunye']['j0']['kimlik']
        and on['yarim_ozet'] == T.ozet(os.path.join(cx, T.YARIM)) and all(dy[kip] == d0[kip] for kip in T.KIPLER)
        and 'yeniden tabanlama' in o, o[-300:])
    k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', cy, '--kucuk', '--lambdalar', '4', '--j0', LB])
    cz = os.path.join(tmp, 't1_Z'); os.makedirs(cz); shutil.copy(os.path.join(cx, 't1_lam4.json'), cz)
    k2, o2 = kos(['--asama', 'olc', '--girdi', gir, '--cikti', cz, '--kucuk', '--lambdalar', '4', '--j0', LB])
    cq = os.path.join(tmp, 't1_Q'); os.makedirs(cq); dq = json.loads(json.dumps(d0)); dq['kunye']['ortam']['jax'] = '0.0.X'
    jw(os.path.join(cq, 't1_lam4.json'), dq)
    k3, o3 = kos(['--asama', 'olc', '--girdi', gir, '--cikti', cq, '--kucuk', '--lambdalar', '4', '--j0', LA])
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    chk("7l karışık klasör: onceki'siz sürdürme, başka J0'lı dosya, başka jax'lı dosya -> DUR",
        k == 2 and 'aynı koşunun devamı değil' in o and k2 == 2 and 'iki J0' in o2 and k3 == 2 and 'iki jax' in o3,
        o[-120:] + ' | ' + o2[-120:] + ' | ' + o3[-120:])
    rkB = os.path.join(tmp, 'refB'); rcB, kbB, _ = a1_ref(rkB, LB)
    k0, o0 = kos(['--asama', 'referans', '--cikti', cy, '--referans', rk, '--kucuk'])
    chk("7l2 X' T1'i X J0'ının A1'iyle karşılaştırılmaz (a1_j0 kimliği farklı -> DUR; D-017 m. 4.2)", k0 == 2 and "A1'in J0'ı" in o0, o0[-150:])
    kos(['--asama', 'referans', '--cikti', cy, '--referans', rkB, '--kucuk'])
    k, o = kos(['--asama', 'oku', '--cikti', cy, '--kucuk'])
    ok7 = json.load(open(os.path.join(cy, 't1_okuma.json')))
    chk("7m X' klasörü okunur (0); okuma kuralı aynen, onceki rapora yazılır", k == 0 and ok7['onceki'] == on
        and ok7['kural'] == '§24.83' and 'yeniden tabanlamadan sonra' in o, o[-300:])
    yB = os.path.join(rkB, 'olcum_lam4.json'); aB = json.load(open(yB))
    b = json.loads(json.dumps(aB)); b['G_bellekli'][0] += 1e-7; jw(yB, b)
    kos(['--asama', 'referans', '--cikti', cy, '--referans', rkB, '--kucuk'])
    ka, oa = kos(['--j0', LB, '--jkok', JR, '--asama', 'ayrim', '--cikti', cy, '--referans', rkB, '--girdi', gir, '--kucuk'])
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    jw(yB, aB)
    ay7 = json.load(open(os.path.join(cy, 't1_ayrim.json')))
    LC = os.path.join(tmp, 'baska', 'liste.json'); os.makedirs(os.path.dirname(LC)); shutil.copy(LB, LC)
    d_ = json.load(open(LC)); d_['utc'] = 'baska'; jw(LC, d_)
    k, o = kos(['--asama', 'yarim', '--cikti', cy, '--j0_yeni', LC, '--kucuk'])
    chk("7n X' klasöründe ayrım sayacı yeniden başlar (ayrım koşar); ikinci yeniden tabanlama yok (DUR)",
        ay7['karar'] == 'ortam_farki' and k == 2 and 'ikinci yeniden tabanlama yok' in o
        and not os.path.exists(os.path.join(cy, T.YARIM)), o[-200:])
    # 7r. ayrım oturumu (§24.92): T1'in J0'ı, bu oturumun jax'ı, bu oturumda geçmiş J1 ve J2; DUR hesaptan önce, hak harcanmaz
    c9 = os.path.join(tmp, 't1_9'); shutil.copytree(cik2, c9); os.remove(os.path.join(c9, T.AYRIM))
    A9 = ['--asama', 'ayrim', '--cikti', c9, '--referans', rk2, '--girdi', gir, '--kucuk']
    r7 = {}
    r7["--j0 T1'inki değil"] = kos(['--j0', LB, '--jkok', JR] + A9) + ("T1'in J0'ı",)
    eski_ko = ko.ortam; ko.ortam = lambda: dict(eski_ko(), jax='9.9.9')
    try:
        r7["oturumun jax'ı J0'ın X'i değil"] = kos(AY + A9) + ('kurulum tutmamış',)
    finally:
        ko.ortam = eski_ko
    eski_ot = T.oturum_kimligi; eski_oj = OJ.oturum_kimligi
    try:
        T.oturum_kimligi = lambda: 'hic-j1'
        r7['bu oturumda J1 yok'] = kos(AY + A9) + ('J1 kaydı yok',)
        OJ.oturum_kimligi = lambda: 'sadece-j1'; time.sleep(1.1)
        oj(['--asama', 'denetle', '--cikti', JR, '--klasor', tek, '--j0ad', adA, '--kucuk'])
        T.oturum_kimligi = lambda: 'sadece-j1'
        r7['bu oturumda J2 yok'] = kos(AY + A9) + ('J2 izi yok',)
        OJ.oturum_kimligi = lambda: 'kaldi-ot'; time.sleep(1.1)
        oj(['--asama', 'denetle', '--cikti', JR, '--klasor', tek, '--j0ad', adA, '--kucuk']); iz_koy(LA, 'kaldi-ot')
        fk = max(glob.glob(os.path.join(JR, adA, 'j1_*.json')), key=os.path.getmtime); jw(fk, dict(json.load(open(fk)), gecti=False))
        T.oturum_kimligi = lambda: 'kaldi-ot'
        r7['bu oturumun J1\'i KALDI'] = kos(AY + A9) + ('J1 kaydı yok',)
        T.oturum_kimligi = lambda: None
        r7['oturum okunamadı'] = kos(AY + A9) + ('okunamadı',)
    finally:
        T.oturum_kimligi = eski_ot; OJ.oturum_kimligi = eski_oj; dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    kotu = {x: v[1][-120:] for x, v in r7.items() if not (v[0] == 2 and v[2] in v[1])}
    # 7s. §24.93: ayrım oturumu bu oturumun J4 GEÇTİ kaydını ister; J2 izinin J0'ı ve kucuk alanı (D-019 m. 5.1)
    s7 = {}
    def oturum_kur(ot_, j4_=True):
        eski = OJ.oturum_kimligi; OJ.oturum_kimligi = lambda: ot_
        try:
            time.sleep(1.1); oj(['--asama', 'denetle', '--cikti', JR, '--klasor', tek, '--j0ad', adA, '--kucuk'])
        finally:
            OJ.oturum_kimligi = eski
        iz_koy(LA, ot_, j4_)
    def ayr(ot_):
        eski = T.oturum_kimligi; T.oturum_kimligi = lambda: ot_
        try:
            v = kos(AY + A9)
        finally:
            T.oturum_kimligi = eski; dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
        return v
    t1A = os.path.join(JR, adA, 'tur1')
    def iz_of(ot_):
        return next(f for f in glob.glob(os.path.join(t1A, 'iz_2*.json')) if json.load(open(f))['oturum'] == ot_)
    oturum_kur('j4siz', False)
    s7['bu oturumda J4 yok'] = ayr('j4siz') + ('J4 kaydı yok',)
    oturum_kur('j4kotu'); y_ = j4_son(LA, 'j4kotu'); d_ = json.load(open(y_)); jw(y_, dict(d_, sonuc='iz_degisti'))
    s7['bu oturumun son J4 kaydı iz_degisti'] = ayr('j4kotu') + ('J4 GEÇTİ değil',); jw(y_, d_)
    oturum_kur('j4sonra'); f_ = iz_of('j4sonra'); y2 = os.path.join(t1A, 'iz_29999.json'); shutil.copy(f_, y2)
    s7["J4'ten sonra yazılmış iz"] = ayr('j4sonra') + ('kapsamında değil',); os.remove(y2)
    oturum_kur('j0f'); f_ = iz_of('j0f'); z_ = json.load(open(f_)); jw(f_, dict(z_, j0_klasor=adA, j0_kimligi='9' * 16))
    s7["J2 izinin J0'ı farklı"] = ayr('j0f') + ("J2 izinin J0'ı",); jw(f_, dict(z_, kucuk=False))
    s7['J2 izinin kucuk alanı farklı'] = ayr('j0f') + ("J2 izinin J0'ı",); jw(f_, z_)
    kotu7s = {x: v[1][-120:] for x, v in s7.items() if not (v[0] == 2 and v[2] in v[1])}
    k_, o_ = ayr('j0f')
    chk("7s ayrım oturumu J4 (§24.93) DUR (hesaptan önce, t1_ayrim.json yazılmaz): bu oturumda J4 yok, son J4 iz_degisti, J4'ten "
        "sonra yazılmış iz, J2 izinin J0'ı ya da kucuk alanı farklı; geri konunca ayrım koşar (kayıtta j4)", not kotu7s
        and len(s7) == 5 and k_ in (0, 2) and os.path.exists(os.path.join(c9, T.AYRIM))
        and json.load(open(os.path.join(c9, T.AYRIM)))['j4']['izler'] == [os.path.basename(f_)], str(kotu7s) + ' | ' + o_[-150:])
    os.remove(os.path.join(c9, T.AYRIM))
    k, o = kos(AY + A9); dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    ayk = json.load(open(os.path.join(c9, T.AYRIM)))
    chk("7r ayrım oturumu DUR (hesaptan önce, t1_ayrim.json yazılmaz): --j0 T1'inki değil, jax ≠ X, bu oturumda J1 yok, J2 yok, "
        "J1 KALDI, oturum okunamadı; doğru oturumda ayrım koşar (kayıtta j1 ve bu oturumun J4 kaydı)", not kotu and len(r7) == 6
        and ayk['j1']['dosya'].startswith('j1_') and ayk['j4']['dosya'] == os.path.relpath(j4_son(LA, T.oturum_kimligi()),
                                                                                        os.path.join(JR, adA)),
        str(kotu) + ' | ' + o[-150:])
    ka, _ = kos(['--asama', 'oku', '--cikti', cy, '--kucuk', '--onceki', cx])
    kb, _ = kos(['--asama', 'oku', '--cikti', cy, '--kucuk', '--j0', LB])
    kc, _ = kos(['--asama', 'yarim', '--cikti', cy, '--kucuk'])
    kd, _ = kos(['--asama', 'oku', '--cikti', cy, '--kucuk', '--tekrar'])
    ke, _ = kos(['--asama', 'ayrim', '--cikti', cy, '--referans', rkB, '--girdi', gir, '--kucuk', '--jkok', JR])
    kf_, _ = kos(['--asama', 'oku', '--cikti', cy, '--kucuk', '--jkok', JR])
    chk('7o --onceki yalnızca olc, --j0 olc ve ayrim, --jkok olc ve ayrim ile (§24.94), --tekrar yalnızca ayrim ile; --j0_yeni yarim, --j0 ayrim için '
        'zorunlu (argparse, 2)', (ka, kb, kc, kd, ke, kf_) == (2, 2, 2, 2, 2, 2))
    eski_od = T.ortam_denetimi; T.ortam_denetimi = lambda o_, k_: []
    try:
        k1, o1 = kos(['--asama', 'olc', '--girdi', gir, '--cikti', os.path.join(tmp, 'x10'), '--lambdalar', '4'])
        dq = json.load(open(LA)); dq['X'] = '0.0.0'; LD = os.path.join(tmp, 'eskiX', 'liste.json')
        os.makedirs(os.path.dirname(LD)); jw(LD, dq)
        k2, o2 = kos(['--asama', 'olc', '--girdi', gir, '--cikti', os.path.join(tmp, 'x11'), '--lambdalar', '4', '--j0', LD])
    finally:
        T.ortam_denetimi = eski_od; dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    chk("7p ana ölçüm (--kucuk değil) --j0'sız ya da X'i bu oturumun jax'ı olmayan J0 ile durur (ölçmeden)",
        k1 == 2 and '--j0 gerekli' in o1 and k2 == 2 and "J0 kaydının X'i" in o2
        and not os.path.exists(os.path.join(tmp, 'x10', 't1_lam4.json')), o1[-150:] + ' | ' + o2[-150:])
    dq = json.load(open(LA)); del dq['dosyalar']; LE = os.path.join(tmp, 'eksik', 'liste.json'); os.makedirs(os.path.dirname(LE)); jw(LE, dq)
    k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', os.path.join(tmp, 'x12'), '--kucuk', '--lambdalar', '4', '--j0', LE])
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    chk('7q J0 kaydında zorunlu alan eksik -> DUR (A2)', k == 2 and 'zorunlu alan eksik' in o)
    # 7t. §24.94: olc oturum kapısı (kapi_J4.oturum_kapisi). Oturumlar gerçek üreticilerle (J1 denetle, J2 izi, J4 karsilastir).
    def olc_k(ot_, cik_, ek=()):
        eski = T.oturum_kimligi; T.oturum_kimligi = lambda: ot_
        try:
            v = kos(['--asama', 'olc', '--girdi', gir, '--cikti', cik_, '--kucuk', '--lambdalar', '4', '--j0', LA, '--jkok', JR]
                    + list(ek))
        finally:
            T.oturum_kimligi = eski; dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
        return v
    t7 = {}
    def t7_dur(ad_, ot_, beklenen):
        c_ = os.path.join(tmp, 't7_' + str(len(t7)))
        k_, o_ = olc_k(ot_, c_)
        t7[ad_] = (k_, o_, beklenen, not os.path.exists(os.path.join(c_, 't1_lam4.json')))
    t7_dur('bu oturumda J1 yok', 'olc-hic', 'J1 kaydı yok')
    oturum_kur('olc-j4siz', False); t7_dur('bu oturumda J4 yok', 'olc-j4siz', 'J4 kaydı yok')
    oturum_kur('olc-kotu'); y_ = j4_son(LA, 'olc-kotu'); d_ = json.load(open(y_)); jw(y_, dict(d_, sonuc='iz_degisti'))
    t7_dur('son J4 iz_degisti', 'olc-kotu', 'J4 GEÇTİ değil'); jw(y_, dict(d_, sonuc='tamamlanmadi'))
    t7_dur('son J4 tamamlanmadi', 'olc-kotu', 'J4 GEÇTİ değil'); jw(y_, dict(d_, kucuk=False))
    t7_dur('son J4 kucuk farklı', 'olc-kotu', 'kucuk=False'); jw(y_, d_)
    f_ = iz_of('olc-kotu'); y2 = os.path.join(t1A, 'iz_29998.json'); shutil.copy(f_, y2)
    t7_dur("J4'ten sonra yazılmış iz", 'olc-kotu', 'kapsamında değil'); os.remove(y2)
    z_ = json.load(open(f_)); jw(f_, dict(z_, j0_kimligi='9' * 16))
    t7_dur("J2 izinin J0'ı farklı", 'olc-kotu', "J2 izinin J0'ı"); jw(f_, z_)
    jw(y_, dict(d_, izler=[dict(x, ozet='0' * 16) for x in d_['izler']]))
    t7_dur('kapsanan izin özeti değişmiş', 'olc-kotu', 'yok ya da değişmiş'); jw(y_, d_)
    k_, o_ = olc_k(None, os.path.join(tmp, 't7_ot'))
    t7['oturum okunamadı'] = (k_, o_, 'okunamadı', not os.path.exists(os.path.join(tmp, 't7_ot', 't1_lam4.json')))
    k_, o_ = kos(['--asama', 'olc', '--girdi', gir, '--cikti', os.path.join(tmp, 't7_j0'), '--kucuk', '--lambdalar', '4',
                  '--jkok', JR]); dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    t7['--jkok var, --j0 yok'] = (k_, o_, '--j0 de gerekli', not os.path.exists(os.path.join(tmp, 't7_j0', 't1_lam4.json')))
    eski_od = T.ortam_denetimi; T.ortam_denetimi = lambda o__, k__: []
    try:
        k_, o_ = kos(['--asama', 'olc', '--girdi', gir, '--cikti', os.path.join(tmp, 't7_ana'), '--lambdalar', '4', '--j0', LA])
    finally:
        T.ortam_denetimi = eski_od; dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    t7['ana ölçüm --jkok yok'] = (k_, o_, '--jkok gerekli', not os.path.exists(os.path.join(tmp, 't7_ana', 't1_lam4.json')))
    kotu7t = {x: v[1][-120:] for x, v in t7.items() if not (v[0] == 2 and v[2] in v[1] and v[3])}
    c_ok = os.path.join(tmp, 't7_ok'); k_, o_ = olc_k('olc-kotu', c_ok)
    d7 = json.load(open(os.path.join(c_ok, 't1_lam4.json'))); d1 = json.load(open(os.path.join(cik, 't1_lam4.json')))
    chk("7t olc oturum kapısı (§24.94) DUR, ölçmeden (t1 yazılmaz): J1 yok, J4 yok, son J4 iz_degisti / tamamlanmadi / kucuk "
        "farklı, J4'ten sonra iz, J2 izinin J0'ı, kapsanan iz değişmiş, oturum okunamadı, --jkok'suz --j0 yok, ana ölçümde "
        "--jkok yok; geri konunca ölçer, künyede j4 (bu oturumun J4'ü) ve sonuç kapısız ölçümle (1a) aynı",
        not kotu7t and len(t7) == 11 and k_ == 0 and d7['kunye']['j4']['oturum'] == 'olc-kotu'
        and d7['kunye']['j4']['j4']['dosya'] == os.path.relpath(y_, os.path.join(JR, adA))
        and all(d7[kip] == d1[kip] for kip in T.KIPLER) and 'J4 kapısı geçti' in o_, str(kotu7t) + ' | ' + o_[-150:])
    # 7u. §24.94: --kucuk dışında okuyan aşamalar her t1 dosyasında künye j4 ister (kapısız ölçüm DUR)
    c_u = os.path.join(tmp, 't7_u'); os.makedirs(c_u)
    for i, L in enumerate(T.LAMBDALAR):
        jw(os.path.join(c_u, f't1_lam{L:g}.json'), dict(d7, lam=L, lam_deger=float(f'{L:g}'), lam_dizge=f'{L:g}',
                                                         kunye=dict(d7['kunye'], kucuk=False, j4=None if i == 3 else d7['kunye']['j4'])))
    try:
        T.t1_dosyalari(c_u, False); u1 = None
    except T.Dur as e:
        u1 = str(e)
    jw(os.path.join(c_u, f't1_lam{T.LAMBDALAR[3]:g}.json'), dict(json.load(open(os.path.join(c_u, f't1_lam{T.LAMBDALAR[2]:g}.json'))),
                                                                lam=T.LAMBDALAR[3], lam_deger=float(f'{T.LAMBDALAR[3]:g}'),
                                                                lam_dizge=f'{T.LAMBDALAR[3]:g}'))
    u2 = len(T.t1_dosyalari(c_u, False))
    chk('7u --kucuk dışında künyesinde J4 kapı kaydı olmayan t1 dosyası -> DUR; kayıt varken yedi λ okunur',
        u1 is not None and 'J4 kapı kaydı yok' in u1 and u2 == 7, str(u1))

    # 8. §24.91: λ değeri A1 ile aynı (dosya adındaki dizge); a1_j0; ayrım (a1) A1'in üreticisiyle ve --iz
    gl = os.path.join(tmp, 'es_l1'); os.makedirs(gl)
    jw(os.path.join(gl, 'df_lam0.000976562.json'), L1)
    gl2 = os.path.join(tmp, 'es_l1_a1'); shutil.copytree(gl, gl2); shutil.copy(os.path.join(gir, 'df_lam4.json'), gl2)
    cl = os.path.join(tmp, 't1_l1'); rl = os.path.join(tmp, 'ref_l1')
    k, o = kos(['--asama', 'olc', '--girdi', gl, '--cikti', cl, '--kucuk', '--lambdalar', '0.0009765625', '--j0', LA])
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    dl = json.load(open(os.path.join(cl, 't1_lam0.000976562.json')))
    rcl, kbl, _ = a1_ref(rl, LA, girdi=gl2)
    rl1 = json.load(open(os.path.join(rl, 'olcum_lam0.000976562.json')))
    k2, o2 = kos(['--asama', 'referans', '--cikti', cl, '--referans', rl, '--kucuk'])
    chk("8a λ₁: kanonik lam 1/1024, ölçülen değer dosya adındaki 0.000976562 (A1 ile aynı); 'yok' A1 ile birebir (0)",
        k == 0 and dl['lam'] == 1 / 1024 and dl['lam_deger'] == 0.000976562 and dl['lam_dizge'] == '0.000976562'
        and rl1['lam'] == 0.000976562 and k2 == 0 and all(dl['yok'][g] == rl1[g] for g in T.OLCU.values()), o2[-200:])
    yl = os.path.join(rl, 'olcum_lam0.000976562.json'); jw(yl, dict(rl1, lam=1 / 1024))
    k, o = kos(['--asama', 'referans', '--cikti', cl, '--referans', rl, '--kucuk'])
    jw(yl, rl1)
    tl = os.path.join(cl, 't1_lam0.000976562.json'); jw(tl, dict(dl, lam_deger=1 / 1024))
    k2, o2 = kos(['--asama', 'referans', '--cikti', cl, '--referans', rl, '--kucuk'])
    jw(tl, dl)
    chk("8b referansın λ değeri t1'inkinden farklı -> DUR; t1'de lam_deger dizgeyle tutarsız -> DUR", k == 2 and 'λ değeri' in o
        and k2 == 2 and 'tutarsız' in o2, o[-150:] + ' | ' + o2[-150:])
    yj = os.path.join(rl, 'a1_j0.json'); bj = json.load(open(yj)); os.remove(yj)
    k, o = kos(['--asama', 'referans', '--cikti', cl, '--referans', rl, '--kucuk'])
    jw(yj, dict(bj, j0_kimligi='0' * 16))
    k2, o2 = kos(['--asama', 'referans', '--cikti', cl, '--referans', rl, '--kucuk'])
    jw(yj, dict(bj)); dj = dict(bj); del dj['j1_dosya']; jw(yj, dj)
    k3, o3 = kos(['--asama', 'referans', '--cikti', cl, '--referans', rl, '--kucuk'])
    jw(yj, bj)
    k4, _ = kos(['--asama', 'referans', '--cikti', cl, '--referans', rl, '--kucuk'])
    chk("8c a1_j0.json yok, J0 kimliği farklı ya da alanı eksik -> DUR; geri konunca geçer", k == 2 and 'a1_j0.json yok' in o
        and k2 == 2 and "A1'in J0'ı" in o2 and k3 == 2 and 'zorunlu alan eksik' in o3 and k4 == 0)
    dp = json.loads(json.dumps(dl)); dp['yok']['G_belleksiz'][0] += 1e-7; jw(tl, dp)
    kos(['--asama', 'referans', '--cikti', cl, '--referans', rl, '--kucuk'])
    izf = os.path.join(tmp, 'iz_sahte.json'); jw(izf, dict(iz=dict(a1_yolu='abc'), ayrinti=dict(a1_yolu={'4': 1}), j0_kimligi='k'))
    k, o = kos(AY + ['--asama', 'ayrim', '--cikti', cl, '--referans', rl, '--girdi', gl, '--kucuk', '--iz', izf])
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    jw(tl, dl)
    al = json.load(open(os.path.join(cl, T.AYRIM)))
    chk("8d ayrım λ₁: (a1) A1'in üreticisiyle dizgeden A1'i birebir verir; (a2) bozuk t1 -> yeniden_uretilemedi; üretici künyesi ve --iz kayıtta",
        k == 2 and al['karar'] == 'yeniden_uretilemedi' and al['tablo']['lam0.000976562']['a1_v10_referansla_birebir'] is True
        and al['a1_ureticisi']['kod']['olcum_A0B0_T4.py'] == T.REF_KOD['olcum_A0B0_T4.py'] and al['iz']['a1_yolu'] == 'abc'
        and al['iz']['ozet'] == T.ozet(izf), o[-200:])
    eski_kd = T.BEKLENEN_V10
    chk('8e ayrımın kod denetimi olcum_A0B0_T4.py\'yi de kapsar', 'olcum_A0B0_T4.py' in eski_kd and eski_kd['olcum_A0B0_T4.py'] == T.REF_KOD['olcum_A0B0_T4.py'])
finally:
    shutil.rmtree(tmp)
print(f'\n{sum(SONUC)}/{len(SONUC)} geçti', flush=True)
raise SystemExit(0 if all(SONUC) else 1)
