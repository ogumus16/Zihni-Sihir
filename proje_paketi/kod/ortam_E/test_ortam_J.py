"""ortam_J.py sürüm 5 sınamaları (sürüm 4'ün 51'i, §24.93 için güncellenmiş: a1_bagla sınamalarında J4 GEÇTİ kaydı A1'den önce
(8n–8p2); yeni 3d (J4 kaydı), 8s (j4_denetimi), 8t (tur 2); sürüm 4: 4c, 8r; sürüm 3'ün 49'u) (CPU; ağ yok: pip download/install çağrılmaz, sahte indirici ve sahte subprocess; iz --kucuk).
python3 test_ortam_J.py. A1: her denetim durdurduğu ve geçtiği durumla sınanır; kayıtlar gerçek üreticiyle (liste_yaz, iz,
denetle, olcum_A0B0_T4.py alt süreçte)."""
import argparse, contextlib, datetime, glob, io, json, os, shutil, subprocess, sys, tempfile, time
import ortam_J as J

SONUC = []


def chk(ad, kosul, bilgi=''):
    SONUC.append(bool(kosul)); print(f'[{"GEÇTİ" if kosul else "KALDI"}] {ad} {bilgi}', flush=True)


def kos(argv, indir=None):
    t = io.StringIO()
    try:
        with contextlib.redirect_stdout(t), contextlib.redirect_stderr(io.StringIO()):
            k = J.main(argv, indir)
    except SystemExit as e:
        k = e.code
    return k, t.getvalue()


def j0_yap(klasor, X, yeniden=False, tek='jax-0.0.1-py3-none-any.whl'):
    ad, onc = J.j0_hedefi(klasor, X, yeniden); h = os.path.join(klasor, ad); os.makedirs(h)
    open(os.path.join(h, tek), 'wb').write(b'w'); k = J.liste_yaz(h, X, yeniden, onc)
    return ad, k


def jw(y, d):
    json.dump(d, open(y, 'w'))


tmp = tempfile.mkdtemp()
try:
    TK = os.path.join(tmp, 'tekerlekler'); JK = os.path.join(tmp, 'J')
    AD, KIM = j0_yap(TK, '1.2.3')
    A = ['--cikti', JK, '--klasor', TK, '--j0ad', AD]
    T1K = os.path.join(JK, AD, 'tur1')
    # 1. J2
    k1, o1 = kos(['--asama', 'iz'] + A + ['--kucuk'])
    izler = sorted(glob.glob(os.path.join(T1K, 'iz_2*.json')))
    d1 = json.load(open(izler[0]))
    chk('1a iz: sekiz yol, künye, kucuk, J0 (klasör, kimlik), tur 1, oturum (boot_id); a1_yolu iki λ (1/1024 dizgesi, 4); kayıt J0/tur klasöründe',
        k1 == 0 and sorted(d1['iz']) == sorted(J.YOLLAR) and all(x in d1 for x in J.ZORUNLU_IZ) and d1['kucuk'] is True
        and d1['j0_klasor'] == AD and d1['j0_kimligi'] == KIM and d1['tur'] == 1 and d1['oturum'] == J.oturum_kimligi() is not None
        and sorted(d1['ayrinti']['a1_yolu']) == ['0.000976562', '4'], o1[-300:])
    time.sleep(1.1)
    k2, _ = kos(['--asama', 'iz'] + A + ['--kucuk'])
    izler = sorted(glob.glob(os.path.join(T1K, 'iz_2*.json')))
    d2 = json.load(open(izler[1]))
    chk('1b ikinci iz bayt düzeyinde aynı (sekiz yol)', k2 == 0 and len(izler) == 2 and d1['iz'] == d2['iz'])
    k, o = kos(['--asama', 'karsilastir'] + A)
    chk('1c karsilastir: fark yok, J3 zamanı tamamlanmadı (0)', k == 0 and 'fark: yok' in o and 'J3 tamamlanmadı' in o, o)
    for i, s in enumerate((0, 3, 25, 73)):
        z = dict(d1); z['utc'] = (datetime.datetime(2026, 12, 20, tzinfo=datetime.timezone.utc) + datetime.timedelta(hours=s)).isoformat()
        jw(os.path.join(T1K, f'iz_2099{i}.json'), z)
    for f in izler:
        os.remove(f)
    k, o = kos(['--asama', 'karsilastir'] + A)
    chk('1d zaman tamam ama kesik sınanmadı -> tamamlanmadı', k == 0 and 'tamam: True' in o and 'tamamlanmadı' in o, o)
    # 2. kesik
    k, o = kos(['--asama', 'kesik_basla'] + A)
    chk('2a kesik başladı, kayıt noktası tur klasöründe', k == 0 and glob.glob(os.path.join(T1K, 'kesik', 'istila', '*.parca.json')), o)
    k, o = kos(['--asama', 'kesik_basla'] + A)
    chk('2b kesik tur başına bir kez', k == 2 and 'bir kez' in o)
    k, o = kos(['--asama', 'kesik_bitir'] + A)
    kf = glob.glob(os.path.join(T1K, 'iz_kesik_*.json'))[0]; kz = json.load(open(kf))
    chk('2c sürdürülen = kesintisiz; kesik izi J0 ve tur taşır', k == 0 and kz['istila_kopya'] == d1['iz']['istila_kopya']
        and all(x in kz for x in J.ZORUNLU_KESIK) and kz['j0_kimligi'] == KIM and kz['tur'] == 1)
    k, o = kos(['--asama', 'karsilastir'] + A)
    chk('2d karsilastir: J4 GEÇTİ', k == 0 and 'GEÇTİ' in o, o)
    T2X = os.path.join(tmp, 'J_bos')
    k, o = kos(['--asama', 'kesik_bitir', '--cikti', T2X, '--klasor', TK, '--j0ad', AD])
    chk('2e kayıt noktası yoksa kesik_bitir DUR', k == 2 and 'kayıt noktası yok' in o)
    # 3. iz değişirse
    f0 = sorted(glob.glob(os.path.join(T1K, 'iz_2*.json')))[0]; z0 = json.load(open(f0)); z = json.loads(json.dumps(z0))
    z['iz']['t1_yolu'] = '0' * 64; jw(f0, z)
    k, o = kos(['--asama', 'karsilastir'] + A)
    chk('3a bir yol farklı -> İZ DEĞİŞTİ (2)', k == 2 and 'İZ DEĞİŞTİ' in o and 't1_yolu' in o)
    del z['iz']['t1_yolu']; jw(f0, z)
    k, o = kos(['--asama', 'karsilastir'] + A)
    chk('3b yol eksik -> DUR', k == 2 and 'yol eksik' in o)
    jw(f0, z0)
    k, o = kos(['--asama', 'karsilastir', '--cikti', T2X, '--klasor', TK, '--j0ad', AD])
    chk('3c iz dosyası yok -> DUR', k == 2 and 'iz dosyası yok' in o)
    j4r = sorted(((json.load(open(f)), f) for f in glob.glob(os.path.join(T1K, 'j4_*.json'))),
                 key=lambda x: (J._zaman(x[0]['utc']), x[1]))
    chk('3d karsilastir J4 kaydını yazar (§24.93): 1c, 1d tamamlanmadi, 2d gecti, 3a iz_degisti; DUR\'da (3b, 3c) kayıt yok; '
        'zorunlu alanlar, oturum, izler ad ve özetle, kesik, J3 zamanı', [d['sonuc'] for d, _ in j4r]
        == ['tamamlanmadi', 'tamamlanmadi', 'gecti', 'iz_degisti'] and all(all(x in d for x in J.ZORUNLU_J4) for d, _ in j4r)
        and all(d['oturum'] == J.oturum_kimligi() and d['j0_kimligi'] == KIM and d['tur'] == 1 and d['kucuk'] is True for d, _ in j4r)
        and j4r[2][0]['kesik_ayni'] is True and j4r[2][0]['j3_zaman'] is True and len(j4r[2][0]['izler']) == 4
        and j4r[1][0]['kesik_ayni'] is None and j4r[3][0]['farkli_yollar'] == ['t1_yolu']
        and sorted(x['dosya'] for x in j4r[2][0]['izler']) == sorted(os.path.basename(f) for f in glob.glob(os.path.join(T1K, 'iz_2*.json')))
        and all(x['ozet'] == J.sha(os.path.join(T1K, x['dosya']))[:16] for x in j4r[2][0]['izler'] if x['dosya'] != os.path.basename(f0)),
        str([d['sonuc'] for d, _ in j4r]))
    # 4. J1
    k, o = kos(['--asama', 'denetle', '--cikti', JK, '--klasor', TK, '--j0ad', AD, '--kucuk'])
    j1s = glob.glob(os.path.join(JK, AD, 'j1_*.json')); j1 = json.load(open(j1s[0]))
    chk('4a J1 --kucuk: J0 klasöründe, künyede pip freeze, J0 kimliği ve oturum, geçer', k == 0 and len(j1s) == 1 and 'pip_freeze' in j1
        and j1['j0_kimligi'] == KIM and j1['gecti'] is True and j1['oturum'] == J.oturum_kimligi(), o[-200:])
    eski_ot = J.oturum_kimligi; J.oturum_kimligi = lambda: None
    try:
        k, o = kos(['--asama', 'denetle', '--cikti', os.path.join(tmp, 'J4c'), '--klasor', TK, '--j0ad', AD, '--kucuk'])
    finally:
        J.oturum_kimligi = eski_ot
    j4c = json.load(open(glob.glob(os.path.join(tmp, 'J4c', AD, 'j1_*.json'))[0]))
    chk('4c J1: oturum kimliği okunamazsa KALDI (§24.92)', k == 2 and 'oturum kimliği' in o and j4c['gecti'] is False
        and j4c['oturum'] is None, o[-150:])
    tk = os.path.join(tmp, 'tek'); os.makedirs(os.path.join(tk, 'jax_9.9.9'))
    open(os.path.join(tk, 'jax_9.9.9', 'jax-9.9.9-py3-none-any.whl'), 'wb').write(b'x')
    J.liste_yaz(os.path.join(tk, 'jax_9.9.9'), '9.9.9')
    k, o = kos(['--asama', 'denetle', '--cikti', os.path.join(tmp, 'J4'), '--klasor', tk, '--jax', '9.9.9'])
    chk("4b J1 CPU'da ve yanlış sürümde KALDI (2): jax, kart; tekerlek (ad, sürüm) uyuşmazlığı", k == 2 and 'KALDI' in o
        and 'jax ' in o and 'kart' in o and 'tekerlek: jax kurulu' in o, o[-300:])
    # 5. liste ve kur
    chk('5a liste_denetimi: doğru klasör geçer', J.liste_denetimi(os.path.join(tk, 'jax_9.9.9'))['X'] == '9.9.9')
    open(os.path.join(tk, 'jax_9.9.9', 'jax-9.9.9-py3-none-any.whl'), 'wb').write(b'y')
    try:
        J.liste_denetimi(os.path.join(tk, 'jax_9.9.9')); ok = False
    except J.Dur as e:
        ok = 'özeti farklı' in str(e)
    chk('5b tekerlek özeti değişmişse DUR', ok)
    open(os.path.join(tk, 'jax_9.9.9', 'b.whl'), 'wb').write(b'z')
    try:
        J.liste_denetimi(os.path.join(tk, 'jax_9.9.9')); ok = False
    except J.Dur as e:
        ok = 'fazla' in str(e)
    chk('5c listede olmayan tekerlek varsa DUR', ok)
    k, o = kos(['--asama', 'tekerlek', '--klasor', tk, '--jax', '9.9.9'])
    chk('5d klasörde J0 varken --yeniden olmadan DUR', k == 2 and 'J0 kaydı var' in o)
    k, o = kos(['--asama', 'kur', '--klasor', tk, '--jax', '1.0.0'])
    chk('5e kur: liste yoksa DUR', k == 2 and 'liste.json yok' in o)

    # 6. §24.90: J0 kimliği, yeniden tabanlama, --j0ad, kucuk alanı, a1_yolu
    tk2 = os.path.join(tmp, 'tek2')
    k, o = kos(['--asama', 'tekerlek', '--klasor', tk2, '--jax', '1.2.3', '--yeniden'])
    chk('6a --yeniden: önceki J0 yoksa DUR (indirmeden)', k == 2 and 'önceki J0 yok' in o and
        (not os.path.exists(tk2) or not os.listdir(tk2)), o[-150:])
    adA, kA = j0_yap(tk2, '1.2.3'); LA = json.load(open(os.path.join(tk2, adA, 'liste.json')))
    chk('6b liste_yaz: zorunlu alanlar, kimlik = liste.json özeti (16), yeniden False, liste_denetimi geçer',
        adA == 'jax_1.2.3' and all(x in LA for x in J.ZORUNLU_LISTE) and kA == J.sha(os.path.join(tk2, adA, 'liste.json'))[:16]
        and LA['yeniden'] is False and J.liste_denetimi(os.path.join(tk2, adA))['X'] == '1.2.3')
    k, o = kos(['--asama', 'tekerlek', '--klasor', tk2, '--jax', '1.2.3'])
    k2_, o2_ = kos(['--asama', 'tekerlek', '--klasor', tk2, '--jax', '7.7.7'])
    chk('6c --yeniden olmadan ikinci J0 yok: aynı X ve başka X (D-017 m. 4.3) -> DUR', k == 2 and k2_ == 2
        and 'J0 kaydı var' in o and 'J0 kaydı var' in o2_ and not os.path.exists(os.path.join(tk2, 'jax_7.7.7')))
    ad2, onc2 = J.j0_hedefi(tk2, '1.2.3', True); ad3, _ = J.j0_hedefi(tk2, '1.3.0', True)
    chk("6d --yeniden: X' = X ise jax_X_t2, X' ≠ X ise jax_X'; önceki J0 kayda", ad2 == 'jax_1.2.3_t2' and ad3 == 'jax_1.3.0'
        and onc2 == dict(klasor='jax_1.2.3', kimlik=kA, X='1.2.3'))
    time.sleep(1.1); adB, kB = j0_yap(tk2, '1.2.3', True); LB = json.load(open(os.path.join(tk2, adB, 'liste.json')))
    chk('6e yeni J0 ayrı kimlik; tekerlek özeti aynı (betimsel); yeniden True', kB != kA and adB == ad2
        and LB['tekerlek_ozeti'] == LA['tekerlek_ozeti'] and LB['yeniden'] is True and LB['onceki_j0']['kimlik'] == kA)
    k, o = kos(['--asama', 'tekerlek', '--klasor', tk2, '--jax', '1.3.0', '--yeniden'])
    chk('6f ikinci yeniden tabanlama yok (DUR, indirmeden)', k == 2 and 'ikinci yeniden tabanlama yok' in o
        and not os.path.exists(os.path.join(tk2, 'jax_1.3.0')) and not glob.glob(os.path.join(tk2, '.gecici*')))
    k, o = kos(['--asama', 'denetle', '--cikti', os.path.join(tmp, 'J6'), '--klasor', tk2, '--jax', '1.2.3', '--j0ad', adB])
    j6 = json.load(open(glob.glob(os.path.join(tmp, 'J6', adB, 'j1_*.json'))[0]))
    chk("6g denetle --j0ad: J1 künyesinde j0_klasor ve j0_kimligi; CPU'da KALDI (kart)", k == 2 and j6['j0_klasor'] == adB
        and j6['j0_kimligi'] == kB and 'kart' in o, o[-200:])
    k, o = kos(['--asama', 'denetle', '--cikti', os.path.join(tmp, 'J7'), '--klasor', tk2, '--jax', '1.2.3', '--j0ad', 'jax_yok'])
    chk('6h denetle: J0 klasörü yoksa KALDI (liste.json yok)', k == 2 and 'liste.json yok' in o)
    k, o = kos(['--asama', 'kur', '--klasor', tk2, '--jax', '9.9.9', '--j0ad', adB])
    chk("6i kur: liste.json'ın X'i --jax değilse DUR", k == 2 and '≠ --jax' in o)
    ka, _ = kos(['--asama', 'iz'] + A + ['--yeniden']); kb, _ = kos(['--asama', 'kur', '--klasor', TK, '--jax', '1', '--girdi', 'x'])
    kc, _ = kos(['--asama', 'iz'] + A + ['--tur', '3']); kd, _ = kos(['--asama', 'iz', '--cikti', JK, '--klasor', TK])
    chk('6j argparse (2): --yeniden yalnızca tekerlek, --girdi yalnızca iz, --tur ∈ {1, 2}, iz --j0ad zorunlu', (ka, kb, kc, kd) == (2, 2, 2, 2))
    J8 = os.path.join(tmp, 'J8'); t8 = os.path.join(J8, AD, 'tur1'); os.makedirs(t8)
    jw(os.path.join(t8, 'iz_20991.json'), dict(d1, utc='2026-12-20T00:00:00+00:00'))
    jw(os.path.join(t8, 'iz_20992.json'), dict(d1, utc='2026-12-20T03:00:00+00:00', kucuk=False))
    k, o = kos(['--asama', 'karsilastir', '--cikti', J8, '--klasor', TK, '--j0ad', AD])
    zc = dict(d1); del zc['kucuk']; jw(os.path.join(t8, 'iz_20992.json'), zc)
    k2, o2 = kos(['--asama', 'karsilastir', '--cikti', J8, '--klasor', TK, '--j0ad', AD])
    chk('6k karsilastir: kucuk alanı karışık ya da eksik iz -> DUR', k == 2 and 'karışık' in o and k2 == 2 and 'kucuk alanı yok' in o2)
    g6 = os.path.join(tmp, 'g6'); _, _, Gb, Gn = J._genomlar(__import__('o6_degerC'))
    J._gir(g6, Gb, Gn, J.A1_SENTETIK, 'es')
    r = subprocess.run([sys.executable, 'olcum_A0B0_T4.py', '--asama', 'olc', '--girdi', os.path.join(g6, 'es'), '--cikti',
                        os.path.join(g6, 'o'), '--lambdalar', '0.000976562,4', '--kucuk'], capture_output=True, text=True)
    ay = {}
    for d_ in ('0.000976562', '4'):
        dd = json.load(open(os.path.join(g6, 'o', f'olcum_lam{float(d_):g}.json')))
        ay[d_] = J.json_ozeti({k: dd[k] for k in ('G_bellekli', 'G_belleksiz', 'G_ozgun')})
    chk('6l a1_yolu = olcum_A0B0_T4.py çıktılarının özeti (iki λ, dizge dosya adından; gerçek üretici, ayrı süreç)',
        r.returncode == 0 and d1['iz']['a1_yolu'] == J.json_ozeti(ay)
        and all(d1['ayrinti']['a1_yolu'][x]['G'] == ay[x] for x in ay))

    # 8. §24.91: J0 başına kayıt, tur (J3 baştan), indirme, tekerlek karşılaştırması, kur komutu, a1_bagla
    J9 = os.path.join(tmp, 'J9'); t9 = os.path.join(J9, AD, 'tur1'); os.makedirs(t9)
    jw(os.path.join(t9, 'iz_20991.json'), d1)
    zx = dict(d1, j0_kimligi='f' * 16); jw(os.path.join(t9, 'iz_20992.json'), zx)
    k, o = kos(['--asama', 'karsilastir', '--cikti', J9, '--klasor', TK, '--j0ad', AD])
    zy = dict(d1); del zy['j0_kimligi']; jw(os.path.join(t9, 'iz_20992.json'), zy)
    k2, o2 = kos(['--asama', 'karsilastir', '--cikti', J9, '--klasor', TK, '--j0ad', AD])
    jw(os.path.join(t9, 'iz_20992.json'), dict(d1, tur=2))
    k3, o3 = kos(['--asama', 'karsilastir', '--cikti', J9, '--klasor', TK, '--j0ad', AD])
    os.remove(os.path.join(t9, 'iz_20992.json'))
    k4, o4 = kos(['--asama', 'karsilastir', '--cikti', J9, '--klasor', TK, '--j0ad', AD])
    chk('8a karsilastir: başka J0 kimlikli, J0 alanı eksik, başka turlu iz -> DUR; yalnızca bu J0/tur izi -> 0',
        k == 2 and 'karışık' in o and k2 == 2 and 'zorunlu alan eksik' in o2 and k3 == 2 and 'karışık' in o3 and k4 == 0,
        ' | '.join(x[-90:] for x in (o, o2, o3, o4)))
    jw(os.path.join(t9, 'iz_kesik_20991.json'), dict(kz, j0_kimligi='e' * 16))
    k, o = kos(['--asama', 'karsilastir', '--cikti', J9, '--klasor', TK, '--j0ad', AD])
    jw(os.path.join(t9, 'iz_kesik_20991.json'), kz)
    k2, o2 = kos(['--asama', 'karsilastir', '--cikti', J9, '--klasor', TK, '--j0ad', AD])
    chk('8b kesik izi başka J0 -> DUR; aynı J0 -> 0', k == 2 and 'karışık' in o and k2 == 0, o[-120:])
    jw(os.path.join(J9, AD, 'j1_20991.json'), dict(j1, j0_kimligi='d' * 16))
    k, o = kos(['--asama', 'karsilastir', '--cikti', J9, '--klasor', TK, '--j0ad', AD])
    jw(os.path.join(J9, AD, 'j1_20991.json'), dict(j1, gecti=False))
    k2, o2 = kos(['--asama', 'karsilastir', '--cikti', J9, '--klasor', TK, '--j0ad', AD])
    chk("8c J1 kaydı başka J0 -> DUR; aynı J0 -> 0 ve KALDI sayısı betimsel", k == 2 and "J1 kaydının J0'ı" in o
        and k2 == 0 and 'KALDI 1' in o2, o2[-200:])
    # D-017 m. 2.1 (A): X' J0'ının izleri ayrı klasörde; X'in izleriyle karşılaştırılmaz
    adX2, kX2 = j0_yap(TK, '1.2.3', True)
    tX2 = os.path.join(JK, adX2, 'tur1'); os.makedirs(tX2)
    zz = json.loads(json.dumps(d1)); zz.update(j0_klasor=adX2, j0_kimligi=kX2); zz['iz']['e11_kopya'] = '1' * 64
    jw(os.path.join(tX2, 'iz_20991.json'), zz)
    k, o = kos(['--asama', 'karsilastir', '--cikti', JK, '--klasor', TK, '--j0ad', adX2])
    k2, o2 = kos(['--asama', 'karsilastir'] + A)
    chk("8d (D-017 2.1 A) X' J0'ının farklı izi X'in J3'ünü bozmaz ve X'inkiyle karışmaz: iki karşılaştırma da 0",
        k == 0 and 'fark: yok' in o and 'tamamlanmadı' in o and k2 == 0 and 'GEÇTİ' in o2, o[-150:] + ' | ' + o2[-150:])
    # tur: J3 bir kez baştan, J0 başına
    k, o = kos(['--asama', 'karsilastir'] + A + ['--tur', '2'])
    shutil.rmtree(tX2)
    k2, o2 = kos(['--asama', 'j3_bastan', '--cikti', JK, '--klasor', TK, '--j0ad', adX2, '--neden', 'x'])
    chk("8e tur 2 j3_bastan olmadan DUR; j3_bastan tur1 olmadan DUR", k == 2 and 'j3_bastan' in o and k2 == 2 and 'tur1 yok' in o2)
    k, o = kos(['--asama', 'j3_bastan'] + A + ['--neden', 'sınama'])
    bj = json.load(open(os.path.join(JK, AD, J.BASTAN)))
    k2, o2 = kos(['--asama', 'j3_bastan'] + A + ['--neden', 'sınama'])
    k3, o3 = kos(['--asama', 'kesik_basla'] + A)
    k4, o4 = kos(['--asama', 'karsilastir'] + A)
    chk('8f j3_bastan yazılır (J0, kimlik, neden); ikinci kez DUR (J0 başına bir kez); sonra tur 1\'e yazma DUR, okuma 0',
        k == 0 and bj['j0_kimligi'] == KIM and bj['neden'] == 'sınama' and k2 == 2 and 'bir kez baştan' in o2
        and k3 == 2 and 'tur 2' in o3 and k4 == 0, o3[-150:])
    t2 = os.path.join(JK, AD, 'tur2'); os.makedirs(t2)
    jw(os.path.join(t2, 'iz_20991.json'), dict(d1, tur=2, utc='2026-12-25T00:00:00+00:00'))
    shutil.copy(kf, os.path.join(t2, 'iz_kesik_x.json')); jw(os.path.join(t2, 'iz_kesik_x.json'), dict(kz, tur=2))
    k, o = kos(['--asama', 'karsilastir'] + A + ['--tur', '2'])
    chk("8g (D-017 2.1 B) tur 2 eski oturumların zamanını kullanmaz: tek iz, J3 tamamlanmadı", k == 0 and 'tamam: False' in o
        and 'tamamlanmadı' in o and "1 iz" in o, o[-250:])
    # indirme (geçici klasör, sınır, sdist)
    tk3 = os.path.join(tmp, 'tek3')
    kotu = lambda h, x: (1, 'ağ yok')
    k, o = kos(['--asama', 'tekerlek', '--klasor', tk3, '--jax', '1.0.0'], kotu)
    chk('8h indirme başarısız -> DUR, hedef açılmaz, geçici klasör kalır', k == 2 and 'indirme başarısız' in o
        and not os.path.exists(os.path.join(tk3, 'jax_1.0.0')) and len(glob.glob(os.path.join(tk3, '.gecici_jax_1.0.0_*'))) == 1, o[-150:])
    time.sleep(1.1); kos(['--asama', 'tekerlek', '--klasor', tk3, '--jax', '1.0.0'], kotu)
    time.sleep(1.1); kos(['--asama', 'tekerlek', '--klasor', tk3, '--jax', '1.0.0'], kotu)
    cagri = []
    def iyi(h, x):
        cagri.append(x); open(os.path.join(h, f'jax-{x}-py3-none-any.whl'), 'wb').write(b'j'); return 0, ''
    k, o = kos(['--asama', 'tekerlek', '--klasor', tk3, '--jax', '1.0.0'], iyi)
    chk('8i üç başarısız indirmeden sonra DUR (indirici çağrılmadan; karar kullanıcının)', k == 2 and 'başarısız indirme' in o
        and not cagri and not os.path.exists(os.path.join(tk3, 'jax_1.0.0')), o[-150:])
    tk4 = os.path.join(tmp, 'tek4')
    k, o = kos(['--asama', 'tekerlek', '--klasor', tk4, '--jax', '1.0.0'], iyi)
    L4 = J.liste_denetimi(os.path.join(tk4, 'jax_1.0.0'))
    chk('8j başarılı indirme: geçici klasör hedefe taşınır; liste.json geçerli; geçici klasör kalmaz', k == 0 and L4['X'] == '1.0.0'
        and list(L4['dosyalar']) == ['jax-1.0.0-py3-none-any.whl'] and not glob.glob(os.path.join(tk4, '.gecici*')), o[-150:])
    def sdist(h, x):
        open(os.path.join(h, 'paket-1.0.tar.gz'), 'wb').write(b's'); return 0, ''
    k, o = kos(['--asama', 'tekerlek', '--klasor', os.path.join(tmp, 'tek5'), '--jax', '1.0.0'], sdist)
    chk('8k tekerlek olmayan dosya (sdist) -> DUR, hedef açılmaz', k == 2 and 'tekerlek olmayan' in o
        and not os.path.exists(os.path.join(tmp, 'tek5', 'jax_1.0.0')))
    # tekerlek (ad, sürüm) karşılaştırması
    import importlib.metadata as md
    nv = md.version('numpy')
    L = dict(dosyalar={f'numpy-{nv}-cp313-cp313-manylinux_2_28_x86_64.whl': 'x'})
    Lk = dict(dosyalar={'numpy-0.0.1-cp313-cp313-manylinux_2_28_x86_64.whl': 'x', 'yok_paket-1.0-py3-none-any.whl': 'y'})
    try:
        J.tekerlek_karsilastir(dict(dosyalar={'bozuk.whl': 'x'})); bz = False
    except J.Dur:
        bz = True
    uy = J.tekerlek_karsilastir(Lk)
    chk('8l tekerlek karşılaştırması: kurulu sürüm tutarsa boş; farklı sürüm ve kurulu olmayan dağıtım uyuşmazlık; çözülemeyen ad DUR',
        J.tekerlek_karsilastir(L) == [] and len(uy) == 2 and any('numpy kurulu' in x for x in uy)
        and any('kurulu değil' in x for x in uy) and bz, str(uy))
    # kur komutu (sahte subprocess): tekerlek yolları, --force-reinstall --no-deps, paket belirtimi yok
    cag = []
    class R:
        def __init__(s, rc): s.returncode, s.stdout, s.stderr = rc, '', 'hata'
    eski_run = J.subprocess.run
    J.subprocess.run = lambda arg, **kw: (cag.append(arg), R(0))[1]
    try:
        k, o = kos(['--asama', 'kur', '--klasor', tk4, '--jax', '1.0.0'])
        J.subprocess.run = lambda arg, **kw: R(1)
        k2, o2 = kos(['--asama', 'kur', '--klasor', tk4, '--jax', '1.0.0'])
    finally:
        J.subprocess.run = eski_run
    arg = cag[0] if cag else []
    chk('8m kur: J0 tekerlekleri dosya yoluyla, --no-index --force-reinstall --no-deps; pip hatası DUR', k == 0
        and all(x in arg for x in ('--no-index', '--force-reinstall', '--no-deps'))
        and os.path.join(tk4, 'jax_1.0.0', 'jax-1.0.0-py3-none-any.whl') in arg and not any('[cuda12]' in x for x in arg)
        and k2 == 2 and 'kurulum başarısız' in o2, str(arg)[-200:])
    # a1_bagla (sürüm 4: son parçanın J1'i bu oturumdan; J2 a1_yolu ↔ A1, parça başına kendi oturumunun J2 izi; sürüm 5: her
    # parçanın oturumunda, parçadan önce J4 GEÇTİ kaydı)
    JA1 = os.path.join(tmp, 'JA1'); A1k = os.path.join(tmp, 'A1')
    BA = ['--cikti', JA1, '--klasor', TK, '--j0ad', AD]
    OT = J.oturum_kimligi()
    def a1_olc(k_, lam='0.000976562,4'):
        return subprocess.run([sys.executable, 'olcum_A0B0_T4.py', '--asama', 'olc', '--girdi', os.path.join(g6, 'es'),
                               '--cikti', k_, '--lambdalar', lam, '--kucuk'], capture_output=True, text=True).returncode
    def iz_koy(jk, oturum, ad='iz_20991.json'):
        """Gerçek üreticinin izi (1a) bu J kayıt klasörüne, oturum alanı verilerek."""
        t = os.path.join(jk, AD, 'tur1'); os.makedirs(t, exist_ok=True)
        z = json.loads(json.dumps(d1)); z['oturum'] = oturum; jw(os.path.join(t, ad), z); return os.path.join(t, ad)
    def j3_gecmis(jk):
        """J3'ü tamamlanmış bir tur: üç eski oturumun izi (1a'nın kopyası; d1'den 80, 77 ve 50 saat önce) ve gerçek
        üreticinin kesik izi (2c). karsilastir bundan sonra bu oturumun iziyle J4 GEÇTİ verir (gerçek üretici)."""
        t = os.path.join(jk, AD, 'tur1'); os.makedirs(t, exist_ok=True); t0 = J._zaman(d1['utc'])
        for i, sa in enumerate((-80, -77, -50)):
            z = json.loads(json.dumps(d1)); z.update(oturum=f'eski-{i}', utc=(t0 + datetime.timedelta(hours=sa)).isoformat())
            jw(os.path.join(t, f'iz_2000{i}.json'), z)
        jw(os.path.join(t, 'iz_kesik_20000.json'), kz)
    def j4_son(jk):
        return max(glob.glob(os.path.join(jk, AD, 'tur*', 'j4_*.json')), key=lambda f: (J._zaman(json.load(open(f))['utc']), f))
    YJ = os.path.join(A1k, 'a1_j0.json')
    a1_olc(os.path.join(tmp, 'A1_once'))
    k, o = kos(['--asama', 'a1_bagla'] + BA + ['--a1', os.path.join(tmp, 'A1_once')])
    chk("8n a1_bagla: A1'den önce J1 yok -> DUR", k == 2 and 'J1 kaydı yok' in o, o[-120:])
    time.sleep(1.1); kos(['--asama', 'denetle'] + BA + ['--kucuk']); time.sleep(1.1)
    A1x = os.path.join(tmp, 'A1_j4once'); a1_olc(A1x)
    k0, o0 = kos(['--asama', 'a1_bagla'] + BA + ['--a1', A1x])
    yok0 = not os.path.exists(os.path.join(A1x, 'a1_j0.json'))
    j3_gecmis(JA1); izy = iz_koy(JA1, OT)
    kj4, oj4 = kos(['--asama', 'karsilastir'] + BA)
    kx, ox = kos(['--asama', 'a1_bagla'] + BA + ['--a1', A1x])
    time.sleep(1.1); a1_olc(A1k)
    k, o = kos(['--asama', 'a1_bagla'] + BA + ['--a1', A1k])
    b = json.load(open(YJ))
    j1y = glob.glob(os.path.join(JA1, AD, 'j1_*.json'))[0]; j4y = j4_son(JA1)
    k2, o2 = kos(['--asama', 'a1_bagla'] + BA + ['--a1', A1k])
    gA = {x: J.a1_g_ozeti(json.load(open(os.path.join(A1k, f'olcum_lam{float(x):g}.json')))) for x in ('0.000976562', '4')}
    chk('8o a1_bagla: bu oturumun J2 izi yoksa DUR (a1_j0 yazılmaz); J4 GEÇTİ (gerçek üretici) A1\'den sonra yazıldıysa DUR '
        '(§24.93); J4\'ten sonra ölçülen A1 ile a1_j0.json (J0, kimlik, son geçen J1 adı, özeti ve oturumu; parçanın J4 kaydı ve '
        'kapsadığı iz; J2 a1_yolu iki λ, A1 G özeti = iz ayrıntısı); ikinci kez DUR', k0 == 2 and 'J2 izi yok' in o0 and yok0
        and kj4 == 0 and 'GEÇTİ' in oj4 and kx == 2 and 'J4 kaydı yok' in ox and 'öncesinde' in ox and k == 0
        and all(x in b for x in J.ZORUNLU_A1J0) and b['j0_kimligi'] == KIM and b['j1_dosya'] == os.path.basename(j1y)
        and b['j1_ozet'] == J.sha(j1y)[:16] and b['oturum'] == OT and b['kosular'][0]['oturum'] == OT
        and b['kosular'][0]['j4']['dosya'] == os.path.relpath(j4y, os.path.join(JA1, AD))
        and b['kosular'][0]['j4']['izler'] == ['iz_20991.json']
        and sorted(x['lam_dizge'] for x in b['j2_a1_yolu']) == ['0.000976562', '4']
        and all(x['G'] == gA[x['lam_dizge']] == d1['ayrinti']['a1_yolu'][x['lam_dizge']]['G'] and x['oturum'] == OT
                and x['izler'] == ['iz_20991.json'] for x in b['j2_a1_yolu']) and k2 == 2 and 'bir kez' in o2,
        o0[-120:] + ' | ' + ox[-150:] + ' | ' + o[-200:])
    jj = json.load(open(j1y)); jw(j1y, dict(jj, gecti=False))
    os.remove(YJ)
    k, o = kos(['--asama', 'a1_bagla'] + BA + ['--a1', A1k])
    jw(j1y, dict(jj, j0_kimligi='c' * 16))
    k2, o2 = kos(['--asama', 'a1_bagla'] + BA + ['--a1', A1k])
    chk("8p a1_bagla: A1'den önceki son J1 KALDI ya da başka J0 -> DUR", k == 2 and 'KALDI' in o and k2 == 2, o[-120:] + ' | ' + o2[-120:])
    jw(j1y, jj)
    # 8r: J2 a1_yolu ↔ A1 ve oturum bağının durdurduğu durumlar (hepsinde a1_j0.json yazılmaz)
    r = {}
    f4 = os.path.join(A1k, 'olcum_lam4.json'); a4 = json.load(open(f4))
    b4 = json.loads(json.dumps(a4)); b4['G_bellekli'][0] += 1e-7; jw(f4, b4)
    r['A1 G farklı'] = kos(['--asama', 'a1_bagla'] + BA + ['--a1', A1k]) + ('FARKLI',); jw(f4, a4)
    zi = json.load(open(izy)); zg = json.loads(json.dumps(zi)); zg['ayrinti']['a1_yolu']['4']['girdi_ozet'] = '0' * 16; jw(izy, zg)
    r['girdi özeti farklı'] = kos(['--asama', 'a1_bagla'] + BA + ['--a1', A1k]) + ('girdi özeti',); jw(izy, zi)
    zf = json.loads(json.dumps(zi)); zf['ayrinti']['a1_yolu']['0.000976562']['G'] = '1' * 64
    iz2 = os.path.join(os.path.dirname(izy), 'iz_20992.json'); jw(iz2, zf)
    r['aynı oturumda farklı ikinci iz'] = kos(['--asama', 'a1_bagla'] + BA + ['--a1', A1k]) + ('FARKLI',); os.remove(iz2)
    zl = json.loads(json.dumps(zi)); zl['ayrinti']['a1_yolu']['0.0009765625'] = zl['ayrinti']['a1_yolu'].pop('0.000976562'); jw(izy, zl)
    r['λ dizgesi farklı'] = kos(['--asama', 'a1_bagla'] + BA + ['--a1', A1k]) + ('λ değeri',); jw(izy, zi)
    jw(j1y, {x: v for x, v in jj.items() if x != 'oturum'})
    r["J1'de oturum yok"] = kos(['--asama', 'a1_bagla'] + BA + ['--a1', A1k]) + ('oturum kimliği taşımıyor',); jw(j1y, jj)
    os.rename(os.path.join(A1k, 'olcum_lam0.000976562.json'), os.path.join(tmp, 'l1_yedek.json'))
    r["A1'de λ₁ yok"] = kos(['--asama', 'a1_bagla'] + BA + ['--a1', A1k]) + ("a1_yolu λ'sı",)
    os.rename(os.path.join(tmp, 'l1_yedek.json'), os.path.join(A1k, 'olcum_lam0.000976562.json'))
    eski_ot = J.oturum_kimligi
    try:
        J.oturum_kimligi = lambda: 'baska-oturum'
        r["son parçanın J1'i başka oturumdan"] = kos(['--asama', 'a1_bagla'] + BA + ['--a1', A1k]) + ('başka bir oturumdan',)
        J.oturum_kimligi = lambda: None
        r['oturum okunamadı'] = kos(['--asama', 'a1_bagla'] + BA + ['--a1', A1k]) + ('okunamadı',)
    finally:
        J.oturum_kimligi = eski_ot
    kotu = {ad: v[1][-120:] for ad, v in r.items() if not (v[0] == 2 and v[2] in v[1])}
    k, o = kos(['--asama', 'a1_bagla'] + BA + ['--a1', A1k])
    chk('8r a1_bagla DUR (bütünlük, a1_j0 yazılmaz): A1 G farklı, girdi özeti farklı, aynı oturumda farklı ikinci iz, λ dizgesi '
        "farklı, J1'de oturum yok, A1'de λ₁ yok, son parçanın J1'i başka oturumdan, oturum okunamadı; geri konunca geçer",
        not kotu and len(r) == 8 and k == 0, str(kotu) + ' | ' + o[-120:])
    os.remove(YJ)
    # 8s: j4_denetimi (§24.93). Gerçek üreticinin J4 kaydının bir alanı değiştirilerek; hepsinde a1_j0.json yazılmaz
    j4a = json.load(open(j4y)); bas = json.load(open(f4))['kunye']['baslama_utc']
    def j4d(**deg):
        jw(j4y, dict(j4a, **deg)); v = kos(['--asama', 'a1_bagla'] + BA + ['--a1', A1k]); jw(j4y, j4a); return v
    s8 = {}
    s8['sonuç iz_degisti'] = j4d(sonuc='iz_degisti') + ('J4 GEÇTİ değil',)
    s8['sonuç tamamlanmadi'] = j4d(sonuc='tamamlanmadi') + ('J4 GEÇTİ değil',)
    s8['başka oturum'] = j4d(oturum='baska') + ('J4 kaydı yok',)
    s8["A1'den sonra"] = j4d(utc=(J._zaman(bas) + datetime.timedelta(seconds=1)).isoformat()) + ('öncesinde',)
    s8['tur 2 (j3_bastan yok)'] = j4d(tur=2) + ('güncel tur',)
    s8['kucuk farklı'] = j4d(kucuk=False) + ('kucuk=',)
    s8['bu oturumun izi kapsamda değil'] = j4d(izler=[x for x in j4a['izler'] if x['dosya'] != 'iz_20991.json']) + ('kapsamında değil',)
    s8['kapsanan iz değişmiş'] = j4d(izler=[dict(x, ozet='0' * 16) if x['dosya'] == 'iz_20991.json' else x
                                           for x in j4a['izler']]) + ('değişmiş',)
    s8['başka J0'] = j4d(j0_kimligi='f' * 16) + ('karışık',)
    s8['zorunlu alan eksik'] = (lambda: (jw(j4y, {x: v for x, v in j4a.items() if x != 'izler'}),
                                         kos(['--asama', 'a1_bagla'] + BA + ['--a1', A1k]), jw(j4y, j4a))[1])() + ('zorunlu alan eksik',)
    j4b = os.path.join(os.path.dirname(j4y), 'j4_20000101T000000Z_9.json')       # A1'den önce, ilkinden sonra: son kayıt
    jw(j4y, dict(j4a, utc=(J._zaman(bas) - datetime.timedelta(seconds=20)).isoformat()))
    jw(j4b, dict(j4a, sonuc='iz_degisti', utc=(J._zaman(bas) - datetime.timedelta(seconds=10)).isoformat()))
    s8['son kayıt geçmedi (önceki geçti)'] = kos(['--asama', 'a1_bagla'] + BA + ['--a1', A1k]) + ('J4 GEÇTİ değil',)
    os.remove(j4b); jw(j4y, j4a)
    iz3 = os.path.join(os.path.dirname(izy), 'iz_20993.json'); jw(iz3, dict(zi, utc=bas))
    s8["J4'ten sonra yazılmış iz"] = kos(['--asama', 'a1_bagla'] + BA + ['--a1', A1k]) + ('kapsamında değil',); os.remove(iz3)
    kotu = {ad: v[1][-120:] for ad, v in s8.items() if not (v[0] == 2 and v[2] in v[1] and not os.path.exists(YJ))}
    k, o = kos(['--asama', 'a1_bagla'] + BA + ['--a1', A1k])
    chk("8s a1_bagla j4_denetimi DUR (a1_j0 yazılmaz): son J4 iz_degisti / tamamlanmadi, başka oturumun, A1'den sonra, tur "
        "güncel değil, kucuk farklı, bu oturumun izi kapsamda değil, kapsanan iz değişmiş, başka J0, zorunlu alan eksik, son "
        "kayıt geçmedi (önceki geçti), J4'ten sonra yazılmış iz; geri konunca geçer", not kotu and len(s8) == 12 and k == 0,
        str(kotu) + ' | ' + o[-120:])
    os.remove(YJ)
    # 8p2: sürdürülmüş A1, iki parça iki oturumda; her λ kendi parçasının oturumundaki J2 iziyle; her parça kendi oturumunun
    # J4 GEÇTİ kaydından sonra
    JA2 = os.path.join(tmp, 'JA2'); A2k = os.path.join(tmp, 'A2'); BA2 = ['--cikti', JA2, '--klasor', TK, '--j0ad', AD]
    j3_gecmis(JA2)
    try:
        J.oturum_kimligi = lambda: 'S1'
        time.sleep(1.1); kos(['--asama', 'denetle'] + BA2 + ['--kucuk']); iz_koy(JA2, 'S1')
        ks1, _ = kos(['--asama', 'karsilastir'] + BA2); j4s1 = j4_son(JA2); time.sleep(1.1)
        a1_olc(A2k, '4')
        J.oturum_kimligi = lambda: 'S2'
        time.sleep(1.1); kos(['--asama', 'denetle'] + BA2 + ['--kucuk']); iz_koy(JA2, 'S2', 'iz_20992.json')
        ks2, _ = kos(['--asama', 'karsilastir'] + BA2); time.sleep(1.1)
        a1_olc(A2k)
        k, o = kos(['--asama', 'a1_bagla'] + BA2 + ['--a1', A2k])
        b2 = json.load(open(os.path.join(A2k, 'a1_j0.json'))); os.remove(os.path.join(A2k, 'a1_j0.json'))
        os.rename(j4s1, j4s1 + '.yedek')
        k5, o5 = kos(['--asama', 'a1_bagla'] + BA2 + ['--a1', A2k])
        os.rename(j4s1 + '.yedek', j4s1)
        J.oturum_kimligi = lambda: 'S1'
        k2, o2 = kos(['--asama', 'a1_bagla'] + BA2 + ['--a1', A2k])
        J.oturum_kimligi = lambda: 'S2'
        j1ler = sorted(glob.glob(os.path.join(JA2, AD, 'j1_*.json')))
        jw(j1ler[-1], dict(json.load(open(j1ler[-1])), gecti=False))
        k3, o3 = kos(['--asama', 'a1_bagla'] + BA2 + ['--a1', A2k])
    finally:
        J.oturum_kimligi = eski_ot
    jm = {x['lam_dizge']: x for x in b2['j2_a1_yolu']}
    chk("8p2 sürdürülmüş A1 (iki parça, iki oturum): her parça kendinden önceki son J1'e ve kendi oturumunun J4 GEÇTİ kaydına, "
        "her a1_yolu λ'sı kendi parçasının oturumundaki J2 izine bağlanır; ilk parçanın oturumunda J4 yoksa DUR; bu oturum ilk "
        "parçanınki ise DUR; ikinci parçanın J1'i KALDI -> DUR",
        ks1 == 0 and ks2 == 0 and k == 0 and len(b2['kosular']) == 2 and [x['oturum'] for x in b2['kosular']] == ['S1', 'S2']
        and b2['kosular'][0]['j4']['izler'] == ['iz_20991.json'] and b2['kosular'][1]['j4']['izler'] == ['iz_20992.json']
        and b2['kosular'][1]['lambdalar'] == ['olcum_lam0.000976562.json'] and jm['4']['oturum'] == 'S1'
        and jm['4']['izler'] == ['iz_20991.json'] and jm['0.000976562']['oturum'] == 'S2'
        and jm['0.000976562']['izler'] == ['iz_20992.json'] and k5 == 2 and '(S1) J4 kaydı yok' in o5
        and k2 == 2 and 'başka bir oturumdan' in o2 and k3 == 2 and 'KALDI' in o3,
        o[-150:] + ' | ' + o5[-120:] + ' | ' + o2[-120:] + ' | ' + o3[-120:])
    # 8t: j3_bastan'dan sonra güncel tur 2: tur 1'deki J4 GEÇTİ kaydı yetmez
    JA3 = os.path.join(tmp, 'JA3'); A3k = os.path.join(tmp, 'A3'); BA3 = ['--cikti', JA3, '--klasor', TK, '--j0ad', AD]
    j3_gecmis(JA3); time.sleep(1.1); kos(['--asama', 'denetle'] + BA3 + ['--kucuk']); iz_koy(JA3, OT)
    kos(['--asama', 'karsilastir'] + BA3); kb3, _ = kos(['--asama', 'j3_bastan'] + BA3 + ['--neden', 'sınama'])
    time.sleep(1.1); a1_olc(A3k)
    k, o = kos(['--asama', 'a1_bagla'] + BA3 + ['--a1', A3k])
    chk("8t j3_bastan'dan sonra (güncel tur 2) bu oturumun J4 GEÇTİ kaydı tur 1'deyse a1_bagla DUR", kb3 == 0 and k == 2
        and 'güncel tur 2' in o and not os.path.exists(os.path.join(A3k, 'a1_j0.json')), o[-150:])
    # a1_dizgeleri ve iz --girdi
    gq = os.path.join(tmp, 'gq'); J._gir(tmp, Gb, Gn, ('df_lam4.json',), 'gq')
    try:
        J.a1_dizgeleri(gq); e1 = False
    except J.Dur:
        e1 = True
    J._gir(tmp, Gb, Gn, ('df_lam0.000976562.json', 'df_lam0.0009765625.json'), 'gq')
    try:
        J.a1_dizgeleri(gq); e2 = False
    except J.Dur:
        e2 = True
    k, o = kos(['--asama', 'iz'] + A + ['--tur', '2'])
    chk("8q a1_dizgeleri: λ dosyası eksik ya da çift -> DUR; A0B0 adlarıyla geçer; ana iz --girdi'siz DUR (ölçmeden)",
        e1 and e2 and J.a1_dizgeleri(os.path.join(g6, 'es')) == ['0.000976562', '4'] and k == 2 and '--girdi gerekli' in o, o[-120:])
finally:
    shutil.rmtree(tmp)
print(f'\n{sum(SONUC)}/{len(SONUC)} geçti', flush=True)
raise SystemExit(0 if all(SONUC) else 1)
