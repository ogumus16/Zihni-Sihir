"""ortam_J.py sürüm 2 sınamaları (CPU; ağ yok: pip download/install çağrılmaz; iz --kucuk). python3 test_ortam_J.py
A1: her denetim durdurduğu ve geçtiği durumla sınanır."""
import contextlib, glob, io, json, os, shutil, sys, tempfile, time
import ortam_J as J

SONUC = []


def chk(ad, kosul, bilgi=''):
    SONUC.append(bool(kosul)); print(f'[{"GEÇTİ" if kosul else "KALDI"}] {ad} {bilgi}', flush=True)


def kos(argv):
    t = io.StringIO()
    try:
        with contextlib.redirect_stdout(t), contextlib.redirect_stderr(io.StringIO()):
            k = J.main(argv)
    except SystemExit as e:
        k = e.code
    return k, t.getvalue()


tmp = tempfile.mkdtemp()
try:
    jk = os.path.join(tmp, 'J')
    # J2 iki kez: aynı süreçte iz aynı olmalı
    k1, o1 = kos(['--asama', 'iz', '--cikti', jk, '--kucuk'])
    izler = sorted(glob.glob(os.path.join(jk, 'iz_2*.json')))
    d1 = json.load(open(izler[0]))
    chk('1a iz: sekiz yol (a1_yolu dahil), özetler, künye, kucuk', k1 == 0 and sorted(d1['iz']) == sorted(J.YOLLAR) and len(J.YOLLAR) == 8
        and 'ortam' in d1 and 'kod' in d1 and d1['kucuk'] is True and 'olcum_A0B0_T4.py' in d1['kod'], o1[-300:])
    import time; time.sleep(1.1)
    k2, _ = kos(['--asama', 'iz', '--cikti', jk, '--kucuk'])
    izler = sorted(glob.glob(os.path.join(jk, 'iz_2*.json')))
    d2 = json.load(open(izler[1]))
    chk('1b ikinci iz bayt düzeyinde aynı (sekiz yol)', k2 == 0 and len(izler) == 2 and d1['iz'] == d2['iz'])
    k, o = kos(['--asama', 'karsilastir', '--cikti', jk])
    chk('1c karsilastir: fark yok, J3 zamanı tamamlanmadı (0)', k == 0 and 'fark: yok' in o and 'J3 tamamlanmadı' in o, o)
    # J3 zamanları (sahte utc) ve geçme
    for i, s in enumerate((0, 3, 25, 73)):
        z = dict(d1, utc=f'2026-12-20T{0:02d}:00:00+00:00')
        import datetime
        z['utc'] = (datetime.datetime(2026, 12, 20, tzinfo=datetime.timezone.utc) + datetime.timedelta(hours=s)).isoformat()
        json.dump(z, open(os.path.join(jk, f'iz_2099{i}.json'), 'w'))
    for f in izler:
        os.remove(f)
    k, o = kos(['--asama', 'karsilastir', '--cikti', jk])
    chk('1d zaman tamam ama kesik sınanmadı -> geçmedi sayılmaz, tamamlanmadı', k == 0 and 'tamam: True' in o and 'tamamlanmadı' in o, o)
    # kesik
    k, o = kos(['--asama', 'kesik_basla', '--cikti', jk])
    chk('2a kesik başladı, kayıt noktası var', k == 0 and glob.glob(os.path.join(jk, 'kesik', 'istila', '*.parca.json')), o)
    k, o = kos(['--asama', 'kesik_basla', '--cikti', jk])
    chk('2b kesik bir kez başlatılır', k == 2 and 'bir kez' in o)
    k, o = kos(['--asama', 'kesik_bitir', '--cikti', jk])
    kz = json.load(open(glob.glob(os.path.join(jk, 'iz_kesik_*.json'))[0]))
    chk('2c sürdürülen = kesintisiz (istila_kopya)', k == 0 and kz['istila_kopya'] == d1['iz']['istila_kopya'])
    k, o = kos(['--asama', 'karsilastir', '--cikti', jk])
    chk('2d karsilastir: J4 GEÇTİ', k == 0 and 'GEÇTİ' in o, o)
    k, o = kos(['--asama', 'kesik_bitir', '--cikti', os.path.join(tmp, 'yok')])
    chk('2e kayıt noktası yoksa kesik_bitir DUR', k == 2)
    # iz değişirse
    f0 = sorted(glob.glob(os.path.join(jk, 'iz_2*.json')))[0]; z = json.load(open(f0)); z['iz']['t1_yolu'] = '0' * 64
    json.dump(z, open(f0, 'w'))
    k, o = kos(['--asama', 'karsilastir', '--cikti', jk])
    chk('3a bir yol farklı -> İZ DEĞİŞTİ (2), §24.81 C atfı', k == 2 and 'İZ DEĞİŞTİ' in o and 't1_yolu' in o)
    del z['iz']['t1_yolu']; json.dump(z, open(f0, 'w'))
    k, o = kos(['--asama', 'karsilastir', '--cikti', jk])
    chk('3b yol eksik -> DUR', k == 2 and 'yol eksik' in o)
    k, o = kos(['--asama', 'karsilastir', '--cikti', os.path.join(tmp, 'bos')])
    chk('3c iz dosyası yok -> DUR', k == 2)
    # J1
    k, o = kos(['--asama', 'denetle', '--cikti', jk, '--kucuk'])
    chk('4a J1 --kucuk: künye yazılır (pip freeze, ortam), geçer', k == 0 and len(glob.glob(os.path.join(jk, 'j1_*.json'))) == 1
        and 'pip_freeze' in json.load(open(glob.glob(os.path.join(jk, 'j1_*.json'))[0])))
    tk = os.path.join(tmp, 'tek'); os.makedirs(os.path.join(tk, 'jax_9.9.9'))
    open(os.path.join(tk, 'jax_9.9.9', 'a.whl'), 'wb').write(b'x')
    J.liste_yaz(os.path.join(tk, 'jax_9.9.9'), '9.9.9')
    k, o = kos(['--asama', 'denetle', '--cikti', jk, '--klasor', tk, '--jax', '9.9.9'])
    chk("4b J1 CPU'da ve yanlış sürümde KALDI (2): jax, kart, XLA", k == 2 and 'KALDI' in o and 'jax ' in o and 'kart' in o, o[-300:])
    chk('5a liste_denetimi: doğru klasör geçer', J.liste_denetimi(os.path.join(tk, 'jax_9.9.9'))['X'] == '9.9.9')
    open(os.path.join(tk, 'jax_9.9.9', 'a.whl'), 'wb').write(b'y')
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
    chk('5d J0 klasörü varsa üzerine yazmaz (DUR)', k == 2 and 'bir kez' in o)
    k, o = kos(['--asama', 'kur', '--klasor', tk, '--jax', '1.0.0'])
    chk('5e kur: liste yoksa DUR', k == 2 and 'liste.json yok' in o)

    # 6. §24.90: J0 kimliği, yeniden tabanlama, --j0ad, a1_yolu, kucuk alanı
    tk2 = os.path.join(tmp, 'tek2')
    k, o = kos(['--asama', 'tekerlek', '--klasor', tk2, '--jax', '1.2.3', '--yeniden'])
    chk('6a --yeniden: önceki J0 yoksa DUR (pip çağrılmadan)', k == 2 and 'önceki J0 yok' in o and not os.path.exists(tk2) or
        (k == 2 and 'önceki J0 yok' in o and not os.listdir(tk2)), o[-150:])
    ad, onc = J.j0_hedefi(tk2, '1.2.3', False); h = os.path.join(tk2, ad); os.makedirs(h)
    open(os.path.join(h, 'jax-1.2.3-py3-none-any.whl'), 'wb').write(b'w'); kA = J.liste_yaz(h, '1.2.3')
    LA = json.load(open(os.path.join(h, 'liste.json')))
    chk('6b liste_yaz: zorunlu alanlar, kimlik = liste.json özeti (16), yeniden False, liste_denetimi geçer',
        ad == 'jax_1.2.3' and onc is None and all(x in LA for x in J.ZORUNLU_LISTE) and kA == J.sha(os.path.join(h, 'liste.json'))[:16]
        and LA['yeniden'] is False and J.liste_denetimi(h)['X'] == '1.2.3')
    k, o = kos(['--asama', 'tekerlek', '--klasor', tk2, '--jax', '1.2.3'])
    chk('6c --yeniden olmadan var olan J0 üzerine yazılmaz (DUR)', k == 2 and 'bir kez' in o)
    ad2, onc2 = J.j0_hedefi(tk2, '1.2.3', True)
    ad3, _ = J.j0_hedefi(tk2, '1.3.0', True)
    chk("6d --yeniden: X' = X ise jax_X_t2, X' ≠ X ise jax_X'; önceki J0 (klasör, kimlik, X) kayda", ad2 == 'jax_1.2.3_t2'
        and ad3 == 'jax_1.3.0' and onc2 == dict(klasor='jax_1.2.3', kimlik=kA, X='1.2.3'))
    time.sleep(1.1); h2 = os.path.join(tk2, ad2); os.makedirs(h2)
    open(os.path.join(h2, 'jax-1.2.3-py3-none-any.whl'), 'wb').write(b'w'); kB = J.liste_yaz(h2, '1.2.3', True, onc2)
    LB = json.load(open(os.path.join(h2, 'liste.json')))
    chk('6e yeni J0 ayrı kimlik; tekerlek özeti aynı (yazılım aynı, betimsel); yeniden True', kB != kA
        and LB['tekerlek_ozeti'] == LA['tekerlek_ozeti'] and LB['yeniden'] is True and LB['onceki_j0']['kimlik'] == kA)
    k, o = kos(['--asama', 'tekerlek', '--klasor', tk2, '--jax', '1.3.0', '--yeniden'])
    chk('6f ikinci yeniden tabanlama yok (DUR, pip çağrılmadan)', k == 2 and 'ikinci yeniden tabanlama yok' in o
        and not os.path.exists(os.path.join(tk2, 'jax_1.3.0')))
    k, o = kos(['--asama', 'denetle', '--cikti', os.path.join(tmp, 'J6'), '--klasor', tk2, '--jax', '1.2.3', '--j0ad', ad2])
    j6 = json.load(open(glob.glob(os.path.join(tmp, 'J6', 'j1_*.json'))[0]))
    chk("6g denetle --j0ad: J1 künyesinde j0_klasor ve j0_kimligi; CPU'da KALDI (kart)", k == 2 and j6['j0_klasor'] == ad2
        and j6['j0_kimligi'] == kB and 'kart' in o, o[-200:])
    k, o = kos(['--asama', 'denetle', '--cikti', os.path.join(tmp, 'J7'), '--klasor', tk2, '--jax', '1.2.3', '--j0ad', 'jax_yok'])
    chk('6h denetle: J0 klasörü yoksa KALDI (liste.json yok)', k == 2 and 'liste.json yok' in o)
    k, o = kos(['--asama', 'kur', '--klasor', tk2, '--jax', '9.9.9', '--j0ad', ad2])
    chk("6i kur: liste.json'ın X'i --jax değilse DUR", k == 2 and '≠ --jax' in o)
    ka, _ = kos(['--asama', 'iz', '--cikti', jk, '--yeniden']); kb, _ = kos(['--asama', 'iz', '--cikti', jk, '--j0ad', 'x'])
    chk('6j --yeniden yalnızca tekerlek, --j0ad yalnızca kur/denetle (argparse, 2)', (ka, kb) == (2, 2))
    j8 = os.path.join(tmp, 'J8'); os.makedirs(j8)
    za = dict(d1, utc='2026-12-20T00:00:00+00:00'); zb = dict(d1, utc='2026-12-20T03:00:00+00:00', kucuk=False)
    json.dump(za, open(os.path.join(j8, 'iz_20991.json'), 'w')); json.dump(zb, open(os.path.join(j8, 'iz_20992.json'), 'w'))
    k, o = kos(['--asama', 'karsilastir', '--cikti', j8])
    zc = dict(d1); del zc['kucuk']; json.dump(zc, open(os.path.join(j8, 'iz_20992.json'), 'w'))
    k2, o2 = kos(['--asama', 'karsilastir', '--cikti', j8])
    chk('6k karsilastir: kucuk alanı karışık ya da eksik iz -> DUR', k == 2 and 'karışık' in o and k2 == 2 and 'kucuk alanı yok' in o2)
    import subprocess
    g6 = os.path.join(tmp, 'g6'); _, _, Gb, Gn = J._genomlar(__import__('o6_degerC')); J._gir(g6, Gb, Gn)
    r = subprocess.run([sys.executable, 'olcum_A0B0_T4.py', '--asama', 'olc', '--girdi', os.path.join(g6, 'es'), '--cikti',
                        os.path.join(g6, 'o'), '--lambdalar', '4', '--kucuk'], capture_output=True, text=True)
    dd = json.load(open(os.path.join(g6, 'o', 'olcum_lam4.json')))
    chk('6l a1_yolu = olcum_A0B0_T4.py çıktısının (G üç dizi) özeti (gerçek üretici, ayrı süreç)', r.returncode == 0
        and d1['iz']['a1_yolu'] == J.json_ozeti({k: dd[k] for k in ('G_bellekli', 'G_belleksiz', 'G_ozgun')}))
finally:
    shutil.rmtree(tmp)
print(f'\n{sum(SONUC)}/{len(SONUC)} geçti', flush=True)
raise SystemExit(0 if all(SONUC) else 1)
