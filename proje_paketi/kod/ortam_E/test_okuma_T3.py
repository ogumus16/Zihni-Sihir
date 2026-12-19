"""okuma_T3.py sürüm 2 sınamaları (küçük gölet, CPU; sonuçlar veri değildir). python3 test_okuma_T3.py
Dosya biçimi gerçek üreticiden: tani_T3.py --asama olc --kucuk (A1). Sürüm 2 (§24.100): kapı kaydı (kapi_J4.kapi) ve eklenti
kaydı (eklenti_denetimi.denetle) gerçek üreticilerle, test_kapi_okuma.py'nin yardımcılarıyla; pencere başlamaları gerçek
dosyaların baslama_utc'sinden. Kapı kuralının bütün dalları test_kapi_okuma.py'de; burada okuyucuya bağlanışı (bölüm 5). Sınıflama sınamaları bu dosyanın serileri yerine
kurulan serilerle (r alanları o6_onkosul'un işlevleriyle yeniden hesaplanır, böylece analiz'in kayıt denetimi geçer).
Her denetim hem durdurduğu hem geçtiği durumla sınanır (§24.80 A1)."""
import contextlib, copy, io, json, os, shutil, sys, tempfile
import numpy as np
import o6_degerC as dc
import o6_onkosul as OK
import tani_T3 as T
import okuma_T3 as R
import test_kapi_okuma as TK
import datetime as _dt

SONUC = []


def chk(ad, kosul, bilgi=''):
    SONUC.append(bool(kosul)); print(f'[{"GEÇTİ" if kosul else "KALDI"}] {ad} {bilgi}', flush=True)


EK = None


def kos(mod, argv):
    if mod is R and '--eklenti' not in argv:
        argv = list(argv) + ['--eklenti', EK]
    tampon = io.StringIO()
    with contextlib.redirect_stdout(tampon):
        kod = mod.main(argv)
    return kod, tampon.getvalue()


def jw(yol, d):
    with open(yol, 'w') as f:
        json.dump(d, f, ensure_ascii=False)


def rekabet_kur(seriler, n0):
    """seriler: tohum → [(t, nA, nB)]; asama_rekabet'in alanlarını onkosul işlevleriyle yeniden hesaplar."""
    out = []
    for t, s in seriler:
        zs, nA, nB = s[-1]
        g = OK._son_iki_grup(s)
        out.append(dict(tohum=t, r_1000adim=OK._r(nA, nB, n0, zs), r_tukenme_oncesi=OK._r(g[1], g[2], n0, g[0]) if g else float('nan'),
                        tukenme=bool(min(nA, nB) == 0), seri=[list(x) for x in s]))
    return dict(tohumlar=out, r_ortalama=float(np.mean([x['r_1000adim'] for x in out])))


def seri(takvim, n0, hizA, hizB, tohum, gurultu=0.0):
    """Üstel büyüme/sönüm (1000 adım başına hız), doyumsuz; küçük tohum gürültüsü. Tamsayı sayımlar."""
    rng = np.random.default_rng(tohum); t, s = 0, []
    for d in takvim:
        t += d
        a = int(round(n0 * np.exp((hizA + gurultu * rng.normal()) * t / 1000)))
        b = int(round(n0 * np.exp((hizB + gurultu * rng.normal()) * t / 1000)))
        s.append((t, a, b))
    return s


def kol(takvim, n0, tohumlar, r_bb, r_kendi=0.0, gurultu=0.0):
    """r_bb: tohum başına bellekli–belleksiz hız farkı (liste); kendisiyle yarış r_kendi (± gürültü)."""
    bb = rekabet_kur([(t, seri(takvim, n0, r / 2, -r / 2, t)) for t, r in zip(tohumlar, r_bb)], n0)
    ke = rekabet_kur([(t, seri(takvim, n0, r_kendi / 2, -r_kendi / 2, 100 + t, gurultu)) for t in tohumlar], n0)
    return dict(bellekli_belleksiz=bb, denetim_kendisiyle=ke)


tmp = tempfile.mkdtemp()
try:
    q = dc.params(4.0, True); D = dc.duzen(q)
    G_bz = dc.kinezis(q, D, -4, -1, 1).astype(np.float32); G_bl = dc.ema(q, D, 0.5, 0.01, 20, -1, 1).astype(np.float32)
    gir = os.path.join(tmp, 'es'); uret = os.path.join(tmp, 'uret'); os.makedirs(gir)
    for lam in (4.0, 1 / 256):
        jw(os.path.join(gir, f'df_lam{lam:g}.json'),
           dict(G_bellekli_genom=G_bl.tolist(), G_belleksiz_genom=G_bz.tolist(), G_ozgun_bellekli_genom=G_bl.tolist(), lam=lam))

    # 0. gerçek üretici (tani_T3.py --kucuk), iki kilitli λ
    k, o = kos(T, ['--asama', 'olc', '--girdi', gir, '--cikti', uret, '--kucuk'])
    chk('0 üretici (tani_T3.py --asama olc --kucuk) iki λ dosyası yazar', k == 0 and sorted(os.listdir(uret)) ==
        ['t3_lam0.00390625.json', 't3_lam4.json'], o[-300:])
    gercek = {f: json.load(open(os.path.join(uret, f))) for f in os.listdir(uret)}

    # kapı ve eklenti kayıtları (gerçek üreticiler; §24.100): bir çağrı, bir kapı kaydı; kucuk ve üretim için iki oturum
    import jax as _jax
    X = _jax.__version__
    LJ = TK.liste_yaz(os.path.join(tmp, 'tekerlekler', f'jax_{X}'), X)
    EK = os.path.join(tmp, 'GUN', 'J'); os.makedirs(EK)
    bas = _dt.datetime.fromisoformat(gercek['t3_lam4.json']['kunye']['baslama_utc'])
    zz = lambda s_: (bas + _dt.timedelta(seconds=s_)).isoformat()
    KAPI_K = TK.kapi_listesi(LJ, [dict(utc=zz(-60), oturum='ot-k', bitis=zz(3600), cikis=0, kucuk=True)])
    KAPI_U = TK.kapi_listesi(LJ, [dict(utc=zz(-60), oturum='ot-u', bitis=zz(3600), cikis=0, kucuk=False)])
    TK.eklenti_yaz(EK, 'ot-k', zz(-120), LJ, kucuk=True); TK.eklenti_yaz(EK, 'ot-u', zz(-120), LJ, kucuk=False)
    jw(os.path.join(uret, 'j4_kapi.json'), KAPI_K)

    # 1. gerçek dosyalarla uçtan uca
    k, o = kos(R, ['--cikti', uret, '--girdi', gir, '--kucuk'])
    s = json.load(open(os.path.join(uret, 'okuma_T3.json'))) if k == 0 else {}
    chk('1a gerçek dosyalar okunur (0), okuma_T3.json', k == 0 and set(s.get('tablo', {})) == {'lam0.00390625', 'lam4'}, o[-400:])
    ok_sinif = all(v[kol_]['sinif'] in ('lehine', 'aleyhine', 'ayirt_edilmedi') for v in s['tablo'].values() for kol_ in R.KOLLAR)
    chk('1b sınıflar ve okuma tanımlı kümede; eşleşmiş fark üç gölet', ok_sinif
        and all(v['okuma'] in R.OKUMA for v in s['tablo'].values())
        and all(len(v['eslesmis_fark_betimsel']) == 3 for v in s['tablo'].values()))
    d4 = gercek['t3_lam4.json']
    for kol_ in R.KOLLAR:
        a = OK.analiz(d4['kollar'][kol_], n0=d4['kunye']['N_KLON'], adim=d4['kunye']['adim'])
        chk(f"1c {kol_}: 'lehine' ⇔ o6_onkosul birincil kararı; v ve eşik onkosul'un değerleri",
            (s['tablo']['lam4'][kol_]['sinif'] == 'lehine') == a['karar_birincil']
            and [g['v'] for g in s['tablo']['lam4'][kol_]['goletler']] == [g['deger'] for g in a['yeni'][a['birincil']]['goletler']]
            and [g['esik'] for g in s['tablo']['lam4'][kol_]['goletler']] == [g['esik'] for g in a['yeni'][a['birincil']]['goletler']])

    # 2. sınıflama: üretici dosyasının biçimi, kurulan seriler
    takvim = dc._gozlem_takvimi(T.ADIM_K, T.GOZLEM_K); n0 = d4['kunye']['N_KLON']; th = d4['kunye']['tohumlar']

    def kur(klasor, kollar_lam):
        """kollar_lam: λ → {kol: (r_bb listesi, r_kendi, gürültü)}; gerçek dosyanın künyesiyle yazar."""
        os.makedirs(klasor, exist_ok=True)
        for f in os.listdir(klasor):
            os.remove(os.path.join(klasor, f))
        for lam, kk in kollar_lam.items():
            dosya = f't3_lam{lam:g}.json'
            d = copy.deepcopy(gercek[dosya])
            for kol_, (rb, rk, gr) in kk.items():
                d['kollar'][kol_] = kol(takvim, n0, th, rb, rk, gr)
            jw(os.path.join(klasor, dosya), d)
        jw(os.path.join(klasor, 'j4_kapi.json'), KAPI_K)

    K = os.path.join(tmp, 'k')
    AL, LE, KA = [-1.0, -1.1, -0.9], [0.8, 0.9, 1.0], [0.8, -0.9, 0.05]
    def oku_k():
        k, o = kos(R, ['--cikti', K, '--girdi', gir, '--kucuk'])
        return k, o, (json.load(open(os.path.join(K, 'okuma_T3.json'))) if k == 0 else {})
    kur(K, {lam: dict(yok=(AL, 0.0, 0.05), kopya=(LE, 0.0, 0.05)) for lam in (4.0, 1 / 256)})
    k, o, s = oku_k()
    chk("2a yok aleyhine + kopya lehine → 'dondu', ortak 'dondu'", k == 0 and s['ortak_okuma'] == 'dondu'
        and all(v['yok']['sinif'] == 'aleyhine' and v['kopya']['sinif'] == 'lehine' for v in s['tablo'].values()), o[-300:])
    chk('2b eşleşmiş fark = v_kopya − v_yok (gölet başına)', all(abs(x['fark'] - (a['v'] - b['v'])) < 1e-12
        for v in s['tablo'].values() for x, a, b in zip(v['eslesmis_fark_betimsel'], v['kopya']['goletler'], v['yok']['goletler'])))
    kur(K, {lam: dict(yok=(AL, 0.0, 0.05), kopya=(AL, 0.0, 0.05)) for lam in (4.0, 1 / 256)})
    k, o, s = oku_k()
    chk("2c kopya aleyhine → 'donmedi'", k == 0 and s['ortak_okuma'] == 'donmedi')
    kur(K, {lam: dict(yok=(AL, 0.0, 0.05), kopya=(KA, 0.0, 0.05)) for lam in (4.0, 1 / 256)})
    k, o, s = oku_k()
    chk("2d kopya karışık → 'ayirt_edilmedi', okuma 'donmedi_ayirt_edilemez'", k == 0 and s['ortak_okuma'] == 'donmedi_ayirt_edilemez'
        and all(v['kopya']['sinif'] == 'ayirt_edilmedi' for v in s['tablo'].values()))
    kur(K, {lam: dict(yok=(KA, 0.0, 0.05), kopya=(LE, 0.0, 0.05)) for lam in (4.0, 1 / 256)})
    k, o, s = oku_k()
    chk("2e yok aleyhine değilse 'sinanamaz' (kopya lehine olsa bile)", k == 0 and s['ortak_okuma'] == 'sinanamaz')
    kur(K, {4.0: dict(yok=(AL, 0.0, 0.05), kopya=(LE, 0.0, 0.05)), 1 / 256: dict(yok=(AL, 0.0, 0.05), kopya=(AL, 0.0, 0.05))})
    k, o, s = oku_k()
    chk("2f iki kilitli λ farklı → 'karisik'", k == 0 and s['ortak_okuma'] == 'karisik' and s['kilitli'] ==
        {'lam0.00390625': 'donmedi', 'lam4': 'dondu'})
    kur(K, {4.0: dict(yok=(AL, 0.0, 0.05), kopya=(LE, 0.0, 0.05))})
    k, o, s = oku_k()
    chk("2g bir kilitli λ eksik → 'eksik' (DUR değil; karar kullanıcının)", k == 0 and s['ortak_okuma'] == 'eksik'
        and s['kilitli']['lam0.00390625'] == 'eksik')
    # eşik sınırı: kendisiyle yarışın gürültüsü büyükse aynı kayıp ayırt edilmez (ayna kural eşiği kullanır)
    kur(K, {lam: dict(yok=(AL, 0.0, 0.05), kopya=([-0.3, -0.3, -0.3], 0.0, 2.0)) for lam in (4.0, 1 / 256)})
    k, o, s = oku_k()
    esik_buyuk = all(g['esik'] > 0.3 for v in s['tablo'].values() for g in v['kopya']['goletler'])
    chk("2h kendisiyle yarışın eşiği kaybı aşarsa 'ayirt_edilmedi' (ayna kural eşiği kullanır)", k == 0 and esik_buyuk
        and all(v['kopya']['sinif'] == 'ayirt_edilmedi' for v in s['tablo'].values()))
    # ayna: bellekli ve belleksiz sayımları yer değiştirince lehine ↔ aleyhine
    rk = kol(takvim, n0, th, LE, 0.0, 0.05)
    ters = dict(bellekli_belleksiz=rekabet_kur([(x['tohum'], [(t, b, a) for t, a, b in x['seri']])
                                                for x in rk['bellekli_belleksiz']['tohumlar']], n0),
                denetim_kendisiyle=rk['denetim_kendisiyle'])
    chk('2i ayna: sayımlar yer değiştirince lehine ↔ aleyhine', R.kol_sinifi(OK, rk, n0, T.ADIM_K)[0] == 'lehine'
        and R.kol_sinifi(OK, ters, n0, T.ADIM_K)[0] == 'aleyhine')

    # 3. bütünlük denetimleri: üretim künyesi geçer, bozulanı durur
    P = os.path.join(tmp, 'p'); os.makedirs(P)
    takvim_t = dc._gozlem_takvimi(R.ADIM, R.GOZLEM)
    uretim = {}
    for f, d0 in gercek.items():
        d = copy.deepcopy(d0)
        d['kunye'].update(kucuk=False, adim=R.ADIM, gozlem=R.GOZLEM, kod=dict(R.KOD_T3),
                          ortam=dict(d['kunye']['ortam'], kart='Tesla T4', platform='gpu',
                                     xla_flags='--xla_gpu_deterministic_ops=true'))
        for kol_ in R.KOLLAR:
            d['kollar'][kol_] = kol(takvim_t, n0, th, AL if kol_ == 'yok' else LE, 0.0, 0.05)
        uretim[f] = d

    def yaz_p(degistir=None, dosya='t3_lam4.json'):
        for f in os.listdir(P):
            os.remove(os.path.join(P, f))
        for f, d in uretim.items():
            d = copy.deepcopy(d)
            if degistir and f == dosya:
                degistir(d)
            jw(os.path.join(P, f), d)
        jw(os.path.join(P, 'j4_kapi.json'), KAPI_U)
        return kos(R, ['--cikti', P, '--girdi', gir])
    k, o = yaz_p()
    chk('3a üretim künyesi (T4, deterministik, kod, 20 000 / 1000, --kucuk yok) geçer', k == 0 and 'Ortak okuma: dondu' in o, o[-300:])
    durumlar = [
        ('3b kod özeti farklı', lambda d: d['kunye']['kod'].update({'tani_T3.py': '0' * 16}), 'kod özetleri'),
        ('3c kart L4', lambda d: d['kunye']['ortam'].update(kart='NVIDIA L4'), 'ortam'),
        ('3d XLA bayraksız', lambda d: d['kunye']['ortam'].update(xla_flags=''), 'ortam'),
        ('3e adım 400', lambda d: d['kunye'].update(adim=400), 'adım'),
        ('3f künye kucuk=True (üretimde)', lambda d: d['kunye'].update(kucuk=True), 'kucuk'),
        ("3g denetim 'gecti' değil", lambda d: d.update(denetim='kaldi'), 'denetim'),
        ('3h zorunlu alan eksik (girdi_ozet)', lambda d: d.pop('girdi_ozet'), 'zorunlu alan'),
        ('3i künye alanı eksik (tohumlar)', lambda d: d['kunye'].pop('tohumlar'), 'künye alanı'),
        ('3j girdi özeti diskteki df ile farklı', lambda d: d.update(girdi_ozet='0' * 16), 'girdi özeti'),
        ('3k kol eksik', lambda d: d['kollar'].pop('yok'), 'kollar'),
        ('3l yarış eksik', lambda d: d['kollar']['kopya'].pop('denetim_kendisiyle'), 'yarışlar'),
        ('3m iki kolun gözlem takvimi farklı', lambda d: d['kollar']['kopya']['bellekli_belleksiz']['tohumlar'][0]['seri'].__setitem__(
            0, [50] + d['kollar']['kopya']['bellekli_belleksiz']['tohumlar'][0]['seri'][0][1:]), 'takvim'),
        ('3n kayıtlı r seriyle uyuşmuyor (onkosul denetimi)', lambda d: d['kollar']['yok']['bellekli_belleksiz']['tohumlar'][1]
            .update(r_1000adim=9.9), 'o6_onkosul.analiz'),
        ('3o tanı adı T1', lambda d: d['kunye'].update(tani='T1'), 'tanı/sürüm'),
    ]
    for ad, degistir, ipucu in durumlar:
        k, o = yaz_p(degistir)
        chk(f'{ad} → DUR', k == 2 and ipucu in o, o.strip()[-200:])
    k, o = kos(R, ['--cikti', uret, '--girdi', gir])
    chk('3p --kucuk ölçüm --kucuk olmadan okunmaz', k == 2 and 'kucuk' in o)
    bos = os.path.join(tmp, 'bos'); os.makedirs(bos)
    jw(os.path.join(bos, 'j4_kapi.json'), KAPI_U)
    k, o = kos(R, ['--cikti', bos, '--girdi', gir])
    chk('3q boş klasör → DUR', k == 2 and 't3_lam*.json yok' in o)
    kopya_dizin = os.path.join(tmp, 'kod'); os.makedirs(kopya_dizin)
    for f in ('okuma_T3.py', 'o6_onkosul.py', 'kapi_okuma.py', 'kapi_J4.py'):
        shutil.copy(f, kopya_dizin)
    with open(os.path.join(kopya_dizin, 'o6_onkosul.py'), 'a') as f:
        f.write('\n# değişti\n')
    import subprocess
    yaz_p()   # P'yi geçerli üretim dosyalarıyla yeniden yaz (son DUR durumu kalmasın)
    r = subprocess.run([sys.executable, os.path.join(kopya_dizin, 'okuma_T3.py'), '--cikti', P, '--girdi', gir, '--eklenti', EK],
                       capture_output=True, text=True)
    chk('3r o6_onkosul.py özeti farklıysa DUR', r.returncode == 2 and 'o6_onkosul.py özeti' in r.stdout, r.stdout[-200:])
    r = subprocess.run([sys.executable, 'okuma_T3.py', '--cikti', P, '--girdi', gir, '--eklenti', EK], capture_output=True, text=True)
    chk('3s aynı girdi, gerçek o6_onkosul.py ile geçer (alt süreç)', r.returncode == 0, r.stdout[-200:])
    # künye birliği: λ'lar farklı XLA_FLAGS (deterministik bayrak ikisinde de) → okunur, not düşer
    def xla_farkli(d):
        d['kunye']['ortam']['xla_flags'] = '--xla_gpu_deterministic_ops=true --xla_sinama_ek=1'
    k, o = yaz_p(xla_farkli)
    s = json.load(open(os.path.join(P, 'okuma_T3.json')))
    chk("3t λ'lar arası künye farkı: okunur, 'çalıştırma ortamı farkı' notu", k == 0 and not s['kunye_birligi'] and 'NOT' in o)
    # sürüm 2: λ'lar arası jax farkı artık kapı kuralında DUR (J0'ın X'i tek; aynı çağrıda iki jax olmaz)
    def jax_farkli(d):
        d['kunye']['ortam']['jax'] = '9.9.9'
    k, o = yaz_p(jax_farkli)
    chk("3t2 bir λ'nın jax'ı farklı → DUR (kapı kaydı; sürüm 2)", k == 2 and 'kapı kaydı' in o, o[-200:])
    # 4. A0B0 karşılaştırması (betimsel, tür (2)): --a0b0
    A = os.path.join(tmp, 'a0b0'); os.makedirs(A)
    jw(os.path.join(A, 'rekabet_lam4.json'), uretim['t3_lam4.json']['kollar']['yok'])
    yaz_p()
    k, o = kos(R, ['--cikti', P, '--girdi', gir, '--a0b0', A])
    s = json.load(open(os.path.join(P, 'okuma_T3.json')))
    chk("4a --a0b0: λ = 4 sınıfı 'yok' koluyla aynı veride aynı; dosyası olmayan λ 'dosya_yok'; okuma değişmez",
        k == 0 and s['a0b0_betimsel'] == {'lam0.00390625': 'dosya_yok', 'lam4': 'aleyhine'} and s['ortak_okuma'] == 'dondu', o[-300:])
    k, o = kos(R, ['--cikti', P, '--girdi', gir, '--a0b0', os.path.join(tmp, 'yok_klasor')])
    chk('4b --a0b0 klasörü yok → DUR', k == 2 and 'A0B0 klasörü yok' in o)

    # 5. kapı ve eklenti şartı (§24.95 B, D-020 Ek m. 2, D-021 Ek m. 1; kuralın dalları test_kapi_okuma.py'de)
    k, o = yaz_p()
    s = json.load(open(os.path.join(P, 'okuma_T3.json')))
    chk('5a geçen okuma okuma_T3.json\'a kapı özeti yazar (bir kayıt, bir çağrı, eklenti kaydı)', k == 0
        and s['kapi']['kayit_sayisi'] == 1 and len(s['kapi']['eslesme']) == 1 and len(s['kapi']['eslesme'][0]['kaynaklar']) == 2
        and s['kapi']['eklenti'][0]['dosya'].startswith('eklenti_') and 'kapı: 1 kayıt' in o, o[-300:])
    os.remove(os.path.join(P, 'j4_kapi.json'))
    k, o = kos(R, ['--cikti', P, '--girdi', gir])
    chk('5b j4_kapi.json yok → DUR', k == 2 and 'kapı kaydı: j4_kapi.json yok' in o, o[-200:])
    jw(os.path.join(P, 'j4_kapi.json'), KAPI_K)
    k, o = kos(R, ['--cikti', P, '--girdi', gir])
    chk('5c kapı kaydı kucuk=True, künye kucuk=False → DUR', k == 2 and 'kucuk' in o and 'kapı kaydı' in o, o[-200:])
    jw(os.path.join(P, 'j4_kapi.json'), KAPI_U)
    bos_ek = os.path.join(tmp, 'bos_ek'); os.makedirs(bos_ek)
    k, o = kos(R, ['--cikti', P, '--girdi', gir, '--eklenti', bos_ek])
    chk('5d kapı oturumunda eklenti kaydı yok → DUR', k == 2 and 'eklenti kaydı yok' in o, o[-200:])
    kayik = [dict(x, utc=zz(5)) for x in KAPI_U]
    jw(os.path.join(P, 'j4_kapi.json'), kayik)
    k, o = kos(R, ['--cikti', P, '--girdi', gir])
    chk('5e başlama kapı kaydından önce (kapısız) → DUR', k == 2 and 'kapısız' in o, o[-200:])
    k, o = yaz_p(lambda d: d['kunye'].pop('baslama_utc'))
    chk('5f künyede baslama_utc yok → DUR', k == 2 and 'künye alanı eksik' in o)
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            R.main(['--cikti', P, '--girdi', gir]); ke = 0
    except SystemExit as e:
        ke = e.code
    chk('5g --eklenti verilmezse reddedilir', ke == 2)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f'\n{sum(SONUC)}/{len(SONUC)} geçti')
sys.exit(0 if all(SONUC) else 1)
