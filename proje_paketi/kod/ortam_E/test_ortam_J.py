"""ortam_J.py sınamaları (CPU; ağ yok: pip download/install çağrılmaz). python3 test_ortam_J.py
A1: her denetim durdurduğu ve geçtiği durumla sınanır."""
import contextlib, glob, io, json, os, shutil, sys, tempfile
import ortam_J as J

SONUC = []


def chk(ad, kosul, bilgi=''):
    SONUC.append(bool(kosul)); print(f'[{"GEÇTİ" if kosul else "KALDI"}] {ad} {bilgi}', flush=True)


def kos(argv):
    t = io.StringIO()
    with contextlib.redirect_stdout(t):
        k = J.main(argv)
    return k, t.getvalue()


tmp = tempfile.mkdtemp()
try:
    jk = os.path.join(tmp, 'J')
    # J2 iki kez: aynı süreçte iz aynı olmalı
    k1, o1 = kos(['--asama', 'iz', '--cikti', jk])
    izler = sorted(glob.glob(os.path.join(jk, 'iz_2*.json')))
    d1 = json.load(open(izler[0]))
    chk('1a iz: yedi yol, özetler, künye', k1 == 0 and sorted(d1['iz']) == sorted(J.YOLLAR) and 'ortam' in d1 and 'kod' in d1, o1[-300:])
    import time; time.sleep(1.1)
    k2, _ = kos(['--asama', 'iz', '--cikti', jk])
    izler = sorted(glob.glob(os.path.join(jk, 'iz_2*.json')))
    d2 = json.load(open(izler[1]))
    chk('1b ikinci iz bayt düzeyinde aynı (yedi yol)', k2 == 0 and len(izler) == 2 and d1['iz'] == d2['iz'])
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
    json.dump(dict(X='9.9.9', python='3.12.0', dosyalar={'a.whl': J.sha(os.path.join(tk, 'jax_9.9.9', 'a.whl'))}),
              open(os.path.join(tk, 'jax_9.9.9', 'liste.json'), 'w'))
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
finally:
    shutil.rmtree(tmp)
print(f'\n{sum(SONUC)}/{len(SONUC)} geçti', flush=True)
raise SystemExit(0 if all(SONUC) else 1)
