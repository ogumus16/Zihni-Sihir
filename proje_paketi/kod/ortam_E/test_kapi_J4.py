"""kapi_J4.py sürüm 1 sınamaları (§24.94; küçük gölet, CPU; sonuçlar veri değildir). python3 test_kapi_J4.py [--eski <klasör>]
J kayıtları gerçek üreticilerle kurulur: J0 (ortam_J liste_yaz), J1 (ortam_J denetle --kucuk), J2 (ortam_J iz --kucuk; öbür
oturumların izleri onun kopyası, oturum/utc alanları değiştirilerek), J4 (ortam_J karsilastir). Hedefler (tani_T3.py,
o6_istila.py) alt süreçte gerçek kodlarıyla koşar. --eski: §24.93 sonundaki depo hâlinin (1c16af2) ortam_E kopyası; verilirse
J2 izinin (sekiz yol) eski ve yeni kodla aynı olduğu sınanır (sınama 5)."""
import contextlib, datetime as _dt, glob, io, json, os, shutil, subprocess, sys, tempfile, time
import numpy as np
import o6_degerC as dc
import ortam_J as OJ
import kapi_J4 as KJ
import tani_T1 as T1

SONUC = []
BURA = os.path.dirname(os.path.abspath(__file__))


def chk(ad, kosul, bilgi=''):
    SONUC.append(bool(kosul)); print(f'[{"GEÇTİ" if kosul else "KALDI"}] {ad} {bilgi}', flush=True)


def jw(yol, d):
    with open(yol, 'w') as f:
        json.dump(d, f)


def oj(argv):
    with contextlib.redirect_stdout(io.StringIO()):
        return OJ.main(argv)


def kj(argv):
    t = io.StringIO()
    with contextlib.redirect_stdout(t):
        k = KJ.main(argv)
    return k, t.getvalue()


ESKI = sys.argv[sys.argv.index('--eski') + 1] if '--eski' in sys.argv else None
KISA0, TAM0, NK0 = dc.KISA, dc.TAM, dc.N_KLON
tmp = tempfile.mkdtemp()
try:
    import jax as _jax
    JX = _jax.__version__
    q = dc.params(4.0, True); D = dc.duzen(q)
    G_bz = dc.kinezis(q, D, -4, -1, 1).astype(np.float32); G_bl = dc.ema(q, D, 0.5, 0.01, 20, -1, 1).astype(np.float32)
    gir = os.path.join(tmp, 'es'); os.makedirs(gir)
    for ad in ('df_lam4.json', 'df_lam0.000976562.json'):
        jw(os.path.join(gir, ad), dict(G_bellekli_genom=G_bl.tolist(), G_belleksiz_genom=G_bz.tolist(),
                                       G_ozgun_bellekli_genom=G_bl.tolist()))
    tek = os.path.join(tmp, 'tekerlekler'); JR = os.path.join(tmp, 'J')
    adA, _ = OJ.j0_hedefi(tek, JX, False); h = os.path.join(tek, adA); os.makedirs(h)
    open(os.path.join(h, 'jax-0-py3-none-any.whl'), 'wb').write(b'tekerlek'); OJ.liste_yaz(h, JX, False, None)
    LA = os.path.join(h, 'liste.json'); KIM = OJ.j0_kimligi(LA); T1D = os.path.join(JR, adA, 'tur1')
    t0 = time.time()
    r = oj(['--asama', 'iz', '--cikti', JR, '--klasor', tek, '--j0ad', adA, '--kucuk', '--girdi', gir])
    IZ0 = sorted(glob.glob(os.path.join(T1D, 'iz_2*.json')))
    chk('0a J2 izi gerçek üreticiyle (ortam_J iz --kucuk)', r == 0 and len(IZ0) == 1, f'{time.time() - t0:.0f} s')
    z0 = json.load(open(IZ0[0])); os.remove(IZ0[0])
    for i, sa in enumerate((-80, -77, -50)):                             # J3'ü tamamlanmış tur (eski oturumlar)
        jw(os.path.join(T1D, f'iz_2000{i}.json'), dict(z0, oturum=f'eski-{i}',
                                                       utc=(OJ._zaman(z0['utc']) + _dt.timedelta(hours=sa)).isoformat()))
    jw(os.path.join(T1D, 'iz_kesik_20000.json'), dict(istila_kopya=z0['iz']['istila_kopya'], j0_klasor=adA, j0_kimligi=KIM,
                                                      tur=1, utc=z0['utc'], surum=OJ.SURUM))

    def oturum(ot, j1=True, j2=True, j4=True):
        """Bir oturumun J kayıtları gerçek üreticilerle: J1 (denetle --kucuk), J2 (0a'nın izi bu oturumla), J4 (karsilastir)."""
        eski = OJ.oturum_kimligi; OJ.oturum_kimligi = lambda: ot
        try:
            time.sleep(1.1)
            if j1:
                oj(['--asama', 'denetle', '--cikti', JR, '--klasor', tek, '--j0ad', adA, '--kucuk'])
            if j2:
                n = len(glob.glob(os.path.join(T1D, 'iz_2*.json')))
                jw(os.path.join(T1D, f'iz_2099{n:02d}.json'), dict(z0, oturum=ot, utc=OJ.simdi()))
            if j4:
                assert oj(['--asama', 'karsilastir', '--cikti', JR, '--klasor', tek, '--j0ad', adA]) == 0, 'kurulum: J4'
        finally:
            OJ.oturum_kimligi = eski

    def j4_son(ot):
        return max((f for f in glob.glob(os.path.join(T1D, 'j4_*.json')) if json.load(open(f))['oturum'] == ot),
                   key=lambda f: (OJ._zaman(json.load(open(f))['utc']), f))

    def iz_of(ot):
        return next(f for f in glob.glob(os.path.join(T1D, 'iz_2*.json')) if json.load(open(f))['oturum'] == ot)

    # 0. kural birliği
    chk('0b sabitler ortam_J ve tani_T1 ile aynı; tani_T1 kapıyı kapi_J4\'ten alır (tek tanım)',
        KJ.ZORUNLU_J4 == OJ.ZORUNLU_J4 and KJ.BASTAN == OJ.BASTAN and KJ.ZORUNLU_LISTE == OJ.ZORUNLU_LISTE
        and T1.j4_denetimi is KJ.j4_denetimi and T1.j0_oku is KJ.j0_oku and T1.Dur is KJ.Dur
        and T1.BEKLENEN['kapi_J4.py'] == KJ.ozet(os.path.join(BURA, 'kapi_J4.py')))
    oturum('es-ok')
    jk = os.path.join(JR, adA); y = j4_son('es-ok'); d = json.load(open(y)); fi = iz_of('es-ok'); zi = json.load(open(fi))
    durumlar = [('geçer', lambda: None, lambda: None)]
    def bozan(ad_, yaz, geri):
        durumlar.append((ad_, yaz, geri))
    bozan('iz_degisti', lambda: jw(y, dict(d, sonuc='iz_degisti')), lambda: jw(y, d))
    bozan('tamamlanmadi', lambda: jw(y, dict(d, sonuc='tamamlanmadi')), lambda: jw(y, d))
    bozan('kucuk farklı', lambda: jw(y, dict(d, kucuk=False)), lambda: jw(y, d))
    bozan('tur farklı', lambda: jw(y, dict(d, tur=2)), lambda: jw(y, d))
    bozan('başka J0', lambda: jw(y, dict(d, j0_kimligi='0' * 16)), lambda: jw(y, d))
    bozan('alan eksik', lambda: jw(y, {k: v for k, v in d.items() if k != 'kesik_ayni'}), lambda: jw(y, d))
    bozan('kapsanan iz değişmiş', lambda: jw(y, dict(d, izler=[dict(x, ozet='0' * 16) for x in d['izler']])), lambda: jw(y, d))
    y2 = os.path.join(T1D, 'iz_29999.json')
    bozan("J4'ten sonra iz", lambda: shutil.copy(fi, y2), lambda: os.remove(y2))
    bozan('oturum yok', lambda: None, lambda: None)
    def iki(ad_):
        out = []
        for fn in (OJ.j4_denetimi, KJ.j4_denetimi):
            try:
                out.append(('ok', fn(jk, KIM, None if ad_ == 'oturum yok' else 'es-ok', True)))
            except Exception as e:                                      # OJ.Dur ve KJ.Dur ayrı sınıflar
                out.append(('dur', str(e)))
        return out
    farkli = {}
    for ad_, yaz, geri in durumlar:
        yaz()
        try:
            a_, b_ = iki(ad_)
        finally:
            geri()
        if a_ != b_ or (ad_ == 'geçer') != (a_[0] == 'ok'):
            farkli[ad_] = (a_, b_)
    chk('0c j4_denetimi ortam_J ile aynı davranır (gerçek J4 kaydı; geçen ve dokuz bozuk durumda aynı sonuç ve ileti)',
        not farkli and len(durumlar) == 10, str(farkli)[:400])

    # 1. önden kapı: tani_T3.py
    def kapi(ot, hedef_argv, jkok=JR, j0=LA):
        eski = KJ.oturum_kimligi; KJ.oturum_kimligi = lambda: ot
        try:
            return kj(['--j0', j0, '--jkok', jkok, '--'] + hedef_argv)
        finally:
            KJ.oturum_kimligi = eski
    T3A = lambda c: ['tani_T3.py', '--asama', 'olc', '--girdi', gir, '--cikti', c, '--kucuk', '--lambdalar', '4']
    c3 = os.path.join(tmp, 't3_kapi'); t0 = time.time()
    k, o = kapi('es-ok', T3A(c3))
    kd = json.load(open(os.path.join(c3, KJ.KAPI_DOSYASI)))
    c3d = os.path.join(tmp, 't3_dogrudan')
    r3 = subprocess.run([sys.executable, 'tani_T3.py'] + T3A(c3d)[1:], cwd=BURA, capture_output=True, text=True)
    a3 = json.load(open(os.path.join(c3, 't3_lam4.json'))); b3 = json.load(open(os.path.join(c3d, 't3_lam4.json')))
    chk('1a T3 kapıdan geçer: kayıt (oturum, J0, J1, J2, bu oturumun J4\'ü, hedef özeti, çıkış 0), sonra T3 ölçer; sonuç '
        'kapısız ölçümle aynı', k == 0 and r3.returncode == 0 and len(kd) == 1 and kd[0]['oturum'] == 'es-ok'
        and kd[0]['j0']['kimlik'] == KIM and kd[0]['j4']['dosya'] == os.path.relpath(j4_son('es-ok'), jk)
        and kd[0]['hedef'] == 'tani_T3.py' and kd[0]['hedef_ozet'] == KJ.BEKLENEN_HEDEF['tani_T3.py']
        and kd[0]['cikis'] == 0 and 'bitis_utc' in kd[0] and all(x in kd[0] for x in KJ.ZORUNLU_KAPI)
        and a3['kollar'] == b3['kollar'] and 'J4 kapısı geçti' in o, f'{time.time() - t0:.0f} s; ' + o[-200:])
    # durduran durumlar: T3 başlamaz (t3 dosyası yazılmaz)
    oturum('es-j4siz', j4=False); oturum('es-j1siz', j1=False); oturum('es-kotu')
    yk = j4_son('es-kotu'); dk = json.load(open(yk))
    du = {}
    def dur(ad_, ot, argv_, beklenen, c_, **kw):
        k_, o_ = kapi(ot, argv_, **kw)
        du[ad_] = (k_ == 2 and beklenen in o_ and not os.path.exists(os.path.join(c_, 't3_lam4.json'))
                   and not glob.glob(os.path.join(c_, 'istila_*.json')), o_[-150:])
    n = iter(range(100)); yeni = lambda: os.path.join(tmp, f'd{next(n)}')
    c_ = yeni(); dur('bu oturumda J4 yok', 'es-j4siz', T3A(c_), 'J4 kaydı yok', c_)
    c_ = yeni(); dur('bu oturumda J1 yok', 'es-j1siz', T3A(c_), 'J1 kaydı yok', c_)
    jw(yk, dict(dk, sonuc='iz_degisti')); c_ = yeni(); dur('son J4 iz_degisti', 'es-kotu', T3A(c_), 'J4 GEÇTİ değil', c_)
    jw(yk, dk)
    fk = iz_of('es-kotu'); zk = json.load(open(fk)); jw(fk, dict(zk, kucuk=False))
    c_ = yeni(); dur('J2 izinin kucuk alanı farklı', 'es-kotu', T3A(c_), "J2 izinin J0'ı", c_); jw(fk, zk)
    c_ = yeni(); dur('oturum okunamadı', None, T3A(c_), 'okunamadı', c_)
    eski_h = dict(KJ.BEKLENEN_HEDEF); KJ.BEKLENEN_HEDEF['tani_T3.py'] = '0' * 16
    c_ = yeni(); dur('hedef özeti farklı', 'es-ok', T3A(c_), 'özeti', c_); KJ.BEKLENEN_HEDEF.update(eski_h)
    c_ = yeni(); dur('hedef izinli değil', 'es-ok', ['okuma_T3.py', '--cikti', c_], 'yalnızca', c_)
    c_ = yeni(); dur('--hiz kapıdan geçmez', 'es-ok', ['tani_T3.py', '--hiz', '--girdi', gir, '--cikti', c_, '--kucuk'],
                     'kapıdan yalnızca', c_)
    dur('--cikti yok', 'es-ok', ['tani_T3.py', '--asama', 'olc', '--girdi', gir, '--kucuk'], '--cikti açıkça', yeni())
    c_ = yeni(); os.makedirs(c_); jw(os.path.join(c_, 't3_lam1.json'), {})
    dur('klasör dolu, kapı kaydı yok', 'es-ok', T3A(c_), 'kapısız ölçülmüş', c_)
    c_ = yeni(); os.makedirs(c_); jw(os.path.join(c_, KJ.KAPI_DOSYASI), [dict(kd[0], j0=dict(kd[0]['j0'], kimlik='1' * 16))])
    dur('önceki kaydın J0\'ı farklı', 'es-ok', T3A(c_), 'iki J0 olmaz', c_)
    c_ = yeni(); os.makedirs(c_); jw(os.path.join(c_, KJ.KAPI_DOSYASI), [{k_: v for k_, v in kd[0].items() if k_ != 'j4'}])
    dur('kapı kaydında alan eksik', 'es-ok', T3A(c_), 'zorunlu alan eksik', c_)
    c_ = yeni(); dur('J0 kaydı yok', 'es-ok', T3A(c_), 'J0 kaydı yok', c_, j0=os.path.join(tmp, 'yok.json'))
    kotu = {x: v[1] for x, v in du.items() if not v[0]}
    chk('1b kapı DUR (2), hedef başlamaz: J4 yok, J1 yok, son J4 iz_degisti, J2 izinin kucuk alanı, oturum okunamadı, hedef '
        'özeti, izinsiz hedef, --hiz, --cikti yok, kapısız dolu klasör, önceki kaydın J0\'ı, kayıtta alan eksik, J0 yok',
        not kotu and len(du) == 13, str(kotu)[:500])
    k, o = kapi('es-kotu', T3A(c3))                                     # ikinci oturum, aynı klasör: sürdürme
    kd2 = json.load(open(os.path.join(c3, KJ.KAPI_DOSYASI)))
    chk('1c aynı klasörde ikinci oturum: kendi kapısından geçer, kayıt eklenir (öncekine dokunulmaz); T3 var olan λ\'yı atlar',
        k == 0 and len(kd2) == 2 and kd2[0] == kd[0] and kd2[1]['oturum'] == 'es-kotu' and kd2[1]['cikis'] == 0
        and kd2[1]['j4']['dosya'] == os.path.relpath(yk, jk), o[-150:])

    # 2. önden kapı: o6_istila.py (T2 × 'kopya'), iki parça iki oturumda
    IA = lambda c, *ek: (['o6_istila.py', '--asama', 'kos', '--nakil', 'kopya', '--kucuk', '--lambdalar', '4', '--E', '2',
                          '--girdi', gir, '--cikti', c] + list(ek))
    ci = os.path.join(tmp, 'istila_kapi'); t0 = time.time()
    ka, oa = kapi('es-ok', IA(ci, '--en_cok_denge', '1'))
    kb, ob = kapi('es-kotu', IA(ci))
    cid = os.path.join(tmp, 'istila_dogrudan')
    ri = subprocess.run([sys.executable, 'o6_istila.py'] + IA(cid)[1:], cwd=BURA, capture_output=True, text=True)
    ki = json.load(open(os.path.join(ci, KJ.KAPI_DOSYASI)))
    chk("2a T2 × 'kopya' kapıdan geçer (iki parça, iki oturum, her biri kendi J4'üyle; çıkış 0); sonuç kapısız tek parçalı "
        "koşuyla aynı (J2'nin istila özetiyle)", ka == 0 and kb == 0 and ri.returncode == 0 and len(ki) == 2
        and [x['oturum'] for x in ki] == ['es-ok', 'es-kotu'] and all(x['cikis'] == 0 for x in ki)
        and ki[0]['hedef_ozet'] == KJ.BEKLENEN_HEDEF['o6_istila.py']
        and OJ._istila_ozeti(ci) == OJ._istila_ozeti(cid), f'{time.time() - t0:.0f} s; ' + ob[-200:])
    c_ = yeni(); k_, o_ = kapi('es-j4siz', IA(c_))
    chk("2b T2 × 'kopya' J4'süz oturumda başlamaz (istila dosyası, parcalar.json yok)", k_ == 2 and 'J4 kaydı yok' in o_
        and not os.path.exists(os.path.join(c_, 'parcalar.json')), o_[-150:])
    c_ = yeni(); k_, o_ = kapi('es-ok', ['o6_istila.py', '--hiz', '--nakil', 'kopya', '--kucuk', '--cikti', c_])
    chk('2c o6_istila --hiz kapıdan geçmez (doğrudan çağrılır)', k_ == 2 and 'kapıdan yalnızca' in o_)

    # 3. hedefin çıkış kodu aynen geçer; hedef koşarken kayıt değişirse DUR
    c_ = yeni(); k_, o_ = kapi('es-ok', ['tani_T3.py', '--asama', 'olc', '--girdi', os.path.join(tmp, 'bos'), '--cikti', c_,
                                         '--kucuk'])
    kc = json.load(open(os.path.join(c_, KJ.KAPI_DOSYASI)))
    chk('3a hedef DUR verirse (girdi yok) kapı çıkış kodunu (2) geçirir ve kayda yazar', k_ == 2 and kc[0]['cikis'] == 2)
    c_ = yeni(); os.makedirs(c_)
    class A: j0 = LA; jkok = JR
    eski = KJ.oturum_kimligi; KJ.oturum_kimligi = lambda: 'es-ok'
    try:
        def boz():
            jw(os.path.join(c_, KJ.KAPI_DOSYASI), []); return 0
        try:
            KJ.kapi(A, T3A(c_), calistir=boz); hata = None
        except KJ.Dur as e:
            hata = str(e)
    finally:
        KJ.oturum_kimligi = eski
    chk('3b hedef koşarken kapı kaydı silinirse DUR (bütünlük)', hata is not None and 'değişti' in hata, str(hata))

    # 4. tani_T1 olc kapısı aynı kuralla (ayrıntı test_tani_T1.py 7t)
    eski = T1.oturum_kimligi; T1.oturum_kimligi = lambda: 'es-j4siz'
    try:
        with contextlib.redirect_stdout(io.StringIO()) as t_:
            k1 = T1.main(['--asama', 'olc', '--girdi', gir, '--cikti', yeni(), '--kucuk', '--lambdalar', '4', '--j0', LA,
                          '--jkok', JR])
    finally:
        T1.oturum_kimligi = eski; dc.KISA, dc.TAM, dc.N_KLON = KISA0, TAM0, NK0
    chk('4a tani_T1 olc aynı kapıdan geçer (J4\'süz oturumda DUR)', k1 == 2 and 'J4 kaydı yok' in t_.getvalue())

    # 5. J2 izi (--kucuk yolları) eski ve yeni kodla aynı
    if ESKI:
        def iz_kos(kod_klasoru, ad_):
            JR_ = os.path.join(tmp, 'J_' + ad_)
            r_ = subprocess.run([sys.executable, 'ortam_J.py', '--asama', 'iz', '--cikti', JR_, '--klasor', tek, '--j0ad', adA,
                                 '--kucuk', '--girdi', gir], cwd=kod_klasoru, capture_output=True, text=True)
            f_ = glob.glob(os.path.join(JR_, adA, 'tur1', 'iz_2*.json'))
            return r_.returncode, (json.load(open(f_[0])) if f_ else {}), r_.stdout[-200:] + r_.stderr[-200:]
        t0 = time.time()
        re_, ze, oe_ = iz_kos(ESKI, 'eski'); ry, zy, oy = iz_kos(BURA, 'yeni')
        ayni = {k_: ze.get('iz', {}).get(k_) == zy.get('iz', {}).get(k_) for k_ in OJ.YOLLAR}
        chk('5a J2 izi (sekiz yol) §24.93 kodu (1c16af2) ve bu kodla aynı; değişen yalnızca kod özetleri alanı',
            re_ == 0 and ry == 0 and all(ayni.values()) and ze['kod']['tani_T1.py'] != zy['kod']['tani_T1.py']
            and ze['kod']['o6_istila.py'] == zy['kod']['o6_istila.py'] and ze['kod']['tani_T3.py'] == zy['kod']['tani_T3.py'],
            f'{time.time() - t0:.0f} s; {ayni}; {oe_} {oy}')
    else:
        print('[atlandı] 5a (--eski verilmedi)')
finally:
    shutil.rmtree(tmp)
print(f'\n{sum(SONUC)}/{len(SONUC)} geçti', flush=True)
raise SystemExit(0 if all(SONUC) else 1)
