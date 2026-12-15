"""tani_T1.py sürüm 3 sınamaları (sürüm 2'nin 45'i + §24.87 yeniden tabanlama dalı, 7a–7n) (küçük gölet, CPU; sonuçlar veri değildir). python3 test_tani_T1.py
o6_jax_e_v10.py ve olcum_A0B0_T4.py aynı klasörde olmalı. Referans dosyaları gerçek üreticisiyle (olcum_A0B0_T4.py --kucuk,
alt süreç) kurulur (A1, §24.80 A; sürüm 1'in 5b zayıflığı)."""
import contextlib, glob, io, json, os, re, shutil, subprocess, sys, tempfile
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

    # 1. uçtan uca --kucuk
    k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', cik, '--kucuk', '--gunluk', gun])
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
        and all(x in d for x in T.ZORUNLU_T1) and ku['surum'] == 3 and ku['onceki'] is None and d['denetim'] == 'gecti')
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
    r = subprocess.run([sys.executable, 'olcum_A0B0_T4.py', '--asama', 'olc', '--girdi', gir, '--cikti', rk, '--kucuk'],
                       capture_output=True, text=True)
    chk('5.0 referans üreticisi (olcum_A0B0_T4.py --kucuk) biter', r.returncode == 0 and len(os.listdir(rk)) == 2, r.stderr[-300:])
    yol = os.path.join(rk, 'olcum_lam4.json'); asil = json.load(open(yol))
    k, o = kos(['--asama', 'referans', '--cikti', cik, '--referans', rk, '--kucuk'])
    rr = json.load(open(os.path.join(cik, 't1_referans.json')))
    chk('5a gerçek üretici biçimiyle birebir: çıkış 0, karar birebir', k == 0 and rr['karar'] == 'birebir'
        and o.count('birebir: True') == 2, o[-300:])
    chk('5a2 t1_referans.json: karar, birebir, en büyük fark, ortak künyeler', all(
        x in rr['tablo']['lam4'] for x in ('karar', 'birebir', 'en_buyuk_mutlak_fark', 'kunye_t1', 'kunye_referans')))
    b = dict(asil); b['G_bellekli'] = list(asil['G_bellekli']); b['G_bellekli'][0] += 1e-7; jw(yol, b)
    k, o = kos(['--asama', 'referans', '--cikti', cik, '--referans', rk, '--kucuk'])
    chk('5b künye aynı, değer farklı -> DUR_B3 (2)', k == 2 and 'DUR' in o
        and json.load(open(os.path.join(cik, 't1_referans.json')))['karar'] == 'DUR_B3')
    k, o = kos(['--asama', 'oku', '--cikti', cik, '--kucuk'])
    chk('5c DUR_B3 iken ayrım yapılmadan okunmaz', k == 2 and 'önce --asama ayrim' in o)
    k, o = kos(['--asama', 'ayrim', '--cikti', cik, '--referans', rk, '--girdi', gir, '--kucuk'])
    ay = json.load(open(os.path.join(cik, 't1_ayrim.json')))
    chk('5d ayrım: sürüm 10 referansla birebir değil -> ortam_farki (2)', k == 2 and ay['karar'] == 'ortam_farki'
        and ay['tablo']['lam4']['a1_v10_referansla_birebir'] is False and ay['tablo']['lam4']['a2_v11_t1_ile_birebir'] is True)
    k, o = kos(['--asama', 'ayrim', '--cikti', cik, '--referans', rk, '--girdi', gir, '--kucuk'])
    chk('5e ayrım bir kez: ikinci çağrı DUR', k == 2 and 'bir kez' in o)
    k, o = kos(['--asama', 'oku', '--cikti', cik, '--kucuk'])
    chk('5f ayrım kararı ortam_farki iken okunmaz', k == 2 and 'okunmaz' in o)
    os.remove(os.path.join(cik, 't1_ayrim.json')); jw(yol, asil)
    # a2: t1 dosyası bozuk (yeniden üretilemedi)
    t1y = os.path.join(cik, 't1_lam4.json'); t1a = json.load(open(t1y)); t1b = json.loads(json.dumps(t1a))
    t1b['yok']['G_belleksiz'][0] += 1e-7; jw(t1y, t1b)
    kos(['--asama', 'referans', '--cikti', cik, '--referans', rk, '--kucuk'])
    k, o = kos(['--asama', 'ayrim', '--cikti', cik, '--referans', rk, '--girdi', gir, '--kucuk'])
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
        k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', cik2, '--kucuk', '--lambdalar', '4'])
        T.etkinlik_denetimi = eski_et
        dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
        rk2 = os.path.join(tmp, 'ref2'); os.makedirs(rk2); shutil.copy(yol, rk2)
        k, o = kos(['--asama', 'referans', '--cikti', cik2, '--referans', rk2, '--kucuk'])
        chk('5o yapay program farkı -> DUR_B3', k == 2 and json.load(open(os.path.join(cik2, 't1_referans.json')))['karar'] == 'DUR_B3')
        T.ESIK_B3, esik0 = 10.0, T.ESIK_B3
        k, o = kos(['--asama', 'ayrim', '--cikti', cik2, '--referans', rk2, '--girdi', gir, '--kucuk'])
        ay = json.load(open(os.path.join(cik2, 't1_ayrim.json')))
        chk('5p a1 ve a2 tutuyor, fark eşik altında -> program_farki_esik_alti (0)', k == 0 and ay['karar'] == 'program_farki_esik_alti'
            and ay['tablo']['lam4']['a1_v10_referansla_birebir'] and ay['tablo']['lam4']['a2_v11_t1_ile_birebir'], str(ay['tablo']))
        os.remove(os.path.join(cik2, 't1_ayrim.json')); T.ESIK_B3 = 0.0
        k, o = kos(['--asama', 'ayrim', '--cikti', cik2, '--referans', rk2, '--girdi', gir, '--kucuk'])
        ay2 = json.load(open(os.path.join(cik2, 't1_ayrim.json')))
        fark = ay2['tablo']['lam4']['dF_fark']
        chk('5q aynı fark eşik 0 ile -> program_farki_esik_ustu (2)', k == 2 and ay2['karar'] == 'program_farki_esik_ustu'
            and fark > 0, f'dF_fark {fark:.3g}')
        T.ESIK_B3 = esik0
        os.remove(os.path.join(cik2, 't1_ayrim.json')); T.ESIK_B3 = 10.0
        kos(['--asama', 'ayrim', '--cikti', cik2, '--referans', rk2, '--girdi', gir, '--kucuk']); T.ESIK_B3 = esik0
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

    # 7. §24.81 B (a1) → C (iii) yeniden tabanlama dalı (§24.87). Dosyalar gerçek üreticiyle (olc, referans, ayrım);
    # X yalnızca t1 künyesindeki jax alanı değiştirilerek taklit edilir (bu kapsayıcıda tek jax var).
    import jax as _jax
    JX = _jax.__version__
    cx = os.path.join(tmp, 't1_X'); cy = os.path.join(tmp, 't1_Xp')
    k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', cx, '--kucuk', '--lambdalar', '4'])
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    k, o = kos(['--asama', 'yarim', '--cikti', cx, '--jax_yeni', '9.9.9', '--kucuk'])
    chk('7a ayrım yokken yarım yazılmaz (DUR)', k == 2 and 't1_ayrim.json yok' in o and not os.path.exists(os.path.join(cx, T.YARIM)))
    k, o = kos(['--asama', 'yarim', '--cikti', cik2, '--jax_yeni', '9.9.9', '--kucuk'])
    chk('7b ayrım kararı program_farki_esik_alti iken yarım yazılmaz (DUR)', k == 2 and 'yalnızca ortam_farki' in o, o[-200:])
    b = json.loads(json.dumps(asil)); b['G_bellekli'][0] += 1e-7; jw(yol, b)
    kos(['--asama', 'referans', '--cikti', cx, '--referans', rk, '--kucuk'])
    k, o = kos(['--asama', 'ayrim', '--cikti', cx, '--referans', rk, '--girdi', gir, '--kucuk'])
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    jw(yol, asil)
    chk('7c kurulum: ayrım ortam_farki (gerçek üretici)', json.load(open(os.path.join(cx, 't1_ayrim.json')))['karar'] == 'ortam_farki')
    tx = os.path.join(cx, 't1_lam4.json'); d0 = json.load(open(tx)); d0['kunye']['ortam']['jax'] = '0.0.X'; jw(tx, d0)
    k, o = kos(['--asama', 'yarim', '--cikti', cx, '--jax_yeni', '0.0.X', '--kucuk'])
    chk("7d X' = X ise yarım yazılmaz (DUR)", k == 2 and 'aynı olmamalı' in o)
    k, o = kos(['--asama', 'yarim', '--cikti', cx, '--jax_yeni', JX, '--kucuk'])
    y = json.load(open(os.path.join(cx, T.YARIM)))
    chk('7e ortam_farki dalında yarım kaydı (0): zorunlu alanlar, X, X\', hiçbir dosya silinmez',
        k == 0 and all(x in y for x in T.ZORUNLU_YARIM) and y['jax_eski'] == '0.0.X' and y['jax_yeni'] == JX
        and y['ayrim_karari'] == 'ortam_farki' and {'t1_lam4.json', 't1_referans.json', 't1_ayrim.json'} <= set(os.listdir(cx)), o[-200:])
    k, o = kos(['--asama', 'yarim', '--cikti', cx, '--jax_yeni', JX, '--kucuk'])
    chk('7f yarım kaydı bir kez (ikinci çağrı DUR)', k == 2 and 'bir kez' in o)
    k1, o1 = kos(['--asama', 'oku', '--cikti', cx, '--kucuk'])
    k2, o2 = kos(['--asama', 'referans', '--cikti', cx, '--referans', rk, '--kucuk'])
    k3, o3 = kos(['--asama', 'olc', '--girdi', gir, '--cikti', cx, '--kucuk', '--lambdalar', '4'])
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    chk('7g yarım klasör okunmaz, referansa ve ölçüme girmez (DUR)', (k1, k2, k3) == (2, 2, 2)
        and all('yarım sayıldı' in x for x in (o1, o2, o3)))
    k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', os.path.join(tmp, 'x7'), '--kucuk', '--onceki', cik])
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    chk('7h --onceki yarım kaydı olmayan klasör -> DUR', k == 2 and f'{T.YARIM} yok' in o)
    k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', cx, '--kucuk', '--onceki', cx])
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    chk('7i --cikti yarım klasörün kendisi (--onceki ile aynı) -> DUR', k == 2 and 'yarım sayıldı' in o)
    yy = dict(y, jax_yeni='8.8.8'); cw = os.path.join(tmp, 't1_W'); shutil.copytree(cx, cw); jw(os.path.join(cw, T.YARIM), yy)
    k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', os.path.join(tmp, 'x8'), '--kucuk', '--onceki', cw])
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    chk("7j yarım kaydının X'i bu oturumun jax'ı değil -> DUR", k == 2 and "X' ile ölçülmeli" in o)
    k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', cy, '--kucuk', '--lambdalar', '4', '--onceki', cx])
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    dy = json.load(open(os.path.join(cy, 't1_lam4.json')))
    on = dy['kunye']['onceki']
    chk("7k X' ile baştan (0): künyede onceki (klasör, X, X', yarım özeti); ölçüm --onceki'siz ölçümle aynı",
        k == 0 and on['klasor'] == 't1_X' and on['jax_eski'] == '0.0.X' and on['jax_yeni'] == JX
        and on['yarim_ozet'] == T.ozet(os.path.join(cx, T.YARIM)) and all(dy[kip] == d0[kip] for kip in T.KIPLER)
        and 'yeniden tabanlama' in o, o[-300:])
    k, o = kos(['--asama', 'olc', '--girdi', gir, '--cikti', cy, '--kucuk', '--lambdalar', '4'])
    cz = os.path.join(tmp, 't1_Z'); os.makedirs(cz); shutil.copy(tx, cz)
    k2, o2 = kos(['--asama', 'olc', '--girdi', gir, '--cikti', cz, '--kucuk', '--lambdalar', '4'])
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    chk("7l karışık klasör: onceki'siz sürdürme ve başka jax'lı dosya -> DUR", k == 2 and 'aynı koşunun devamı değil' in o
        and k2 == 2 and 'iki jax sürümü' in o2, o[-150:] + ' | ' + o2[-150:])
    kos(['--asama', 'referans', '--cikti', cy, '--referans', rk, '--kucuk'])
    k, o = kos(['--asama', 'oku', '--cikti', cy, '--kucuk'])
    ok7 = json.load(open(os.path.join(cy, 't1_okuma.json')))
    chk("7m X' klasörü okunur (0); okuma kuralı aynen, onceki rapora yazılır", k == 0 and ok7['onceki'] == on
        and ok7['kural'] == '§24.83' and 'yeniden tabanlamadan sonra' in o, o[-300:])
    b = json.loads(json.dumps(asil)); b['G_bellekli'][0] += 1e-7; jw(yol, b)
    kos(['--asama', 'referans', '--cikti', cy, '--referans', rk, '--kucuk'])
    ka, oa = kos(['--asama', 'ayrim', '--cikti', cy, '--referans', rk, '--girdi', gir, '--kucuk'])
    dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    jw(yol, asil)
    ay7 = json.load(open(os.path.join(cy, 't1_ayrim.json')))
    k, o = kos(['--asama', 'yarim', '--cikti', cy, '--jax_yeni', '7.7.7', '--kucuk'])
    chk("7n X' klasöründe ayrım sayacı yeniden başlar (ayrım koşar); ikinci yeniden tabanlama yok (DUR)",
        ay7['karar'] == 'ortam_farki' and k == 2 and 'ikinci yeniden tabanlama yok' in o
        and not os.path.exists(os.path.join(cy, T.YARIM)), o[-200:])
    k, o = kos(['--asama', 'oku', '--cikti', cy, '--kucuk', '--onceki', cx])
    chk('7o --onceki yalnızca olc ile (argparse, 2)', k == 2)
finally:
    shutil.rmtree(tmp)
print(f'\n{sum(SONUC)}/{len(SONUC)} geçti', flush=True)
raise SystemExit(0 if all(SONUC) else 1)
