"""kapi_okuma.py sürüm 2 sınamaları (§24.95 B, D-020 Ek m. 2, D-021 Ek m. 1; bulut CPU; jax gerekmez).
python3 test_kapi_okuma.py

Kayıtlar gerçek üreticilerle (A1): j4_kapi.json kapi_J4.kapi'nin kendisiyle yazılır (yalnızca J oturum kapısı, saat ve
oturum kimliği yerine konur; hedef koşmaz, çıkış kodu verilir ya da oturum kopar); eklenti_*.json eklenti_denetimi.denetle'nin
kendisiyle (yalnızca alt süreç yoklaması yerine konur; çıktının biçimi gerçek yoklamanınkiyle aynı, sınama 0c).
Bu dosyanın yardımcıları (kapi_listesi, eklenti_yaz, liste_yaz) test_okuma_T3.py ve test_acma_T2.py tarafından da kullanılır.
Her şart hem durdurduğu hem geçtiği durumla sınanır (§24.80 A1)."""
import contextlib, copy, datetime as _dt, io, json, os, shutil, subprocess, sys, tempfile
from types import SimpleNamespace

BURA = os.path.dirname(os.path.abspath(__file__))
if BURA not in sys.path:
    sys.path.insert(0, BURA)
import kapi_J4 as KJ
import kapi_okuma as KO
import eklenti_denetimi as E


class Kopma(Exception):
    """Oturumun kopması: hedef koşarken süreç ölür, kapı kaydına bitiş yazılmaz."""


def liste_yaz(dizin, X):
    """J0 liste.json (ortam_J ZORUNLU_LISTE alanları)."""
    os.makedirs(dizin, exist_ok=True)
    y = os.path.join(dizin, 'liste.json')
    with open(y, 'w') as f:
        json.dump(dict(X=X, python='3.13.18', utc='2026-12-16T13:53:16+00:00',
                       dosyalar={f'jax-{X}-py3-none-any.whl': '0' * 64, f'jaxlib-{X}-cp313-cp313-manylinux_2_27_x86_64.whl': '0' * 64,
                                 f'jax_cuda12_plugin-{X}-cp313-cp313-manylinux_2_27_x86_64.whl': '0' * 64,
                                 f'jax_cuda12_pjrt-{X}-py3-none-manylinux_2_27_x86_64.whl': '0' * 64},
                       yeniden=False, onceki_j0=None, surum=5), f)
    return y


def hedef_argv(hedef, cikti, kucuk):
    if hedef == 'tani_T3.py':
        a = ['tani_T3.py', '--asama', 'olc', '--girdi', 'es', '--cikti', cikti]
    else:
        a = ['o6_istila.py', '--asama', 'kos', '--nakil', 'kopya', '--girdi', 'es', '--cikti', cikti]
    return a + (['--kucuk'] if kucuk else [])


def kapi_listesi(j0_yolu, kayitlar, hedef='tani_T3.py'):
    """kayitlar: [dict(utc, oturum, bitis (None: kopan), cikis, kucuk)] → kapi_J4.kapi'nin yazdığı j4_kapi.json listesi."""
    C = tempfile.mkdtemp()
    eski = KJ.oturum_kimligi, KJ.simdi, KJ.oturum_kapisi, KJ.iz_kodu_denetimi; KJ.iz_kodu_denetimi = lambda *a: None   # iz dosyası yok
    try:
        for k in kayitlar:
            zaman = iter([k['utc'], k.get('bitis')])
            KJ.oturum_kimligi = lambda ot=k['oturum']: ot
            KJ.simdi = lambda z=zaman: next(z)
            KJ.oturum_kapisi = lambda j0, jkok, kucuk, jx, ot, u=k['utc']: dict(
                j0=KJ.j0_oku(j0), j1=dict(dosya='j1_x.json', ozet='0' * 16), j2_izleri=['tur1/iz_x.json'],
                j4=dict(dosya='tur1/j4_x.json', ozet='0' * 16, utc=u, izler=['iz_x.json']))

            def calistir(k=k):
                if k.get('bitis') is None:
                    raise Kopma()
                return k['cikis']
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    KJ.kapi(SimpleNamespace(j0=j0_yolu, jkok='J'), hedef_argv(hedef, C, k.get('kucuk', False)),
                            jax_simdi=json.load(open(j0_yolu))['X'], calistir=calistir)
            except Kopma:
                pass
        return json.load(open(os.path.join(C, KJ.KAPI_DOSYASI)))
    finally:
        KJ.oturum_kimligi, KJ.simdi, KJ.oturum_kapisi, KJ.iz_kodu_denetimi = eski
        shutil.rmtree(C, ignore_errors=True)


def cocuk_ciktisi(X, backend='gpu'):
    """eklenti_denetimi.COCUK'un çıktı biçimi (anahtarlar gerçek yoklamayla aynı; sınama 0c)."""
    g = backend == 'gpu'
    return dict(dagitimlar={'jax': X, 'jax_cuda12_pjrt': X, 'jax_cuda12_plugin': X, 'jaxlib': X,
                            'nvidia_cublas_cu12': '12.9.1.4'},
                kesif=dict(yollar=['/usr/lib/jax_plugins'], dizinler={'/usr/lib/jax_plugins': ['xla_cuda12']},
                           iter_modules=['jax_plugins.xla_cuda12'], entry_points=['jax_plugins.xla_cuda12']),
                backend=backend, device_count=1, device_kind='Tesla T4' if g else 'cpu',
                platform_version='cuda 12090' if g else 'cpu', ice_aktarilan={'jax_plugins.xla_cuda12': True}, gunluk=[])


def eklenti_yaz(klasor, oturum, utc, j0_yolu, kucuk=False, gecti=True, ad=None, degistir=None):
    """eklenti_denetimi.denetle'nin yazdığı kayıt (gecti=False: arka uç cpu → DUR kaydı)."""
    X = json.load(open(j0_yolu))['X']
    eski = E.yokla, E.oturum_kimligi, E.simdi
    try:
        E.yokla = lambda env=None: (cocuk_ciktisi(X, 'gpu' if gecti else 'tpu'), '')
        E.oturum_kimligi = lambda: oturum
        E.simdi = lambda: utc
        y = os.path.join(klasor, ad or f"eklenti_{utc.replace(':', '').replace('+0000', 'Z')}_{oturum}.json")
        with contextlib.redirect_stdout(io.StringIO()):
            E.denetle(SimpleNamespace(j0=j0_yolu, kayit=y, kucuk=kucuk))
    finally:
        E.yokla, E.oturum_kimligi, E.simdi = eski
    if degistir:
        d = json.load(open(y)); degistir(d); json.dump(d, open(y, 'w'))
    return y


def zm(dk, saat=10):
    return (_dt.datetime(2026, 12, 20, saat, 0, tzinfo=_dt.timezone.utc) + _dt.timedelta(minutes=dk)).isoformat()


if __name__ == '__main__':
    SONUC = []

    def chk(ad, kosul, bilgi=''):
        SONUC.append(bool(kosul)); print(f'[{"GEÇTİ" if kosul else "KALDI"}] {ad} {bilgi}', flush=True)

    tmp = tempfile.mkdtemp()
    try:
        X = '0.11.1'
        LJ = liste_yaz(os.path.join(tmp, 'tekerlekler', 'jax_0.11.1'), X)
        EK = os.path.join(tmp, 'GUN', 'J'); os.makedirs(EK)
        for ot in ('ot-1', 'ot-2', 'ot-3'):
            eklenti_yaz(EK, ot, zm(-30), LJ)
        C = os.path.join(tmp, 'C'); os.makedirs(C)

        def dene(kayitlar, baslamalar, hedef='tani_T3.py', jx=None, ek=EK, bozan=None):
            L = kapi_listesi(LJ, kayitlar, hedef)
            if bozan:
                bozan(L)
            json.dump(L, open(os.path.join(C, KJ.KAPI_DOSYASI), 'w'))
            try:
                return 'ok', KO.denetim(C, baslamalar, hedef, ek, jx)
            except KO.Dur as e:
                return 'dur', str(e)

        def b(dk, kucuk=False, jax=X, kaynak=None):
            return dict(utc=zm(dk), kucuk=kucuk, jax=jax, kaynak=kaynak or f'b{dk}')

        def kay(dk, ot='ot-1', bitis=None, cikis=0, kucuk=False):
            return dict(utc=zm(dk), oturum=ot, bitis=None if bitis is None else zm(bitis), cikis=cikis, kucuk=kucuk)

        # 0. birlik
        chk('0a ZORUNLU_EKLENTI = eklenti_denetimi.ZORUNLU', KO.ZORUNLU_EKLENTI == E.ZORUNLU)
        chk('0b BEKLENEN kapi_J4 özeti klasördeki dosyayla aynı', KO.BEKLENEN['kapi_J4.py'] == KO.ozet(os.path.join(BURA, 'kapi_J4.py')))
        y, _ = E.yokla(dict(os.environ))
        chk('0c sahte yoklama çıktısının anahtarları gerçek alt süreçle aynı (hata dışında)',
            set(cocuk_ciktisi(X)) == set(y) - {'hata'}, f'{sorted(set(y) ^ set(cocuk_ciktisi(X)))}')
        L0 = kapi_listesi(LJ, [kay(0, bitis=60)])
        chk('0d kapı kaydı kapi_J4.kapi biçiminde (ZORUNLU_KAPI + bitis_utc, cikis)', set(KJ.ZORUNLU_KAPI) <= set(L0[0])
            and L0[0]['bitis_utc'] == zm(60) and L0[0]['cikis'] == 0 and L0[0]['hedef_ozet'] == KJ.BEKLENEN_HEDEF['tani_T3.py'])
        Lk = kapi_listesi(LJ, [kay(0)])
        chk('0e kopan oturum: kayıtta bitis_utc ve cikis yok', 'bitis_utc' not in Lk[0] and 'cikis' not in Lk[0])

        # 1. pencere ve dört şart
        r = dene([kay(0, bitis=60)], [b(1, kaynak='t3_lam4.json'), b(1, kaynak='t3_lam0.00390625.json')])
        chk('1a tek kayıt, bir başlama (iki dosya aynı çağrı) → geçer', r[0] == 'ok' and r[1]['eslesme'][0]['kaynaklar'] ==
            ['t3_lam4.json', 't3_lam0.00390625.json'] and r[1]['eklenti'][0]['kayit'] == 0, str(r)[:300])
        os.remove(os.path.join(C, KJ.KAPI_DOSYASI))
        try:
            KO.denetim(C, [b(1)], 'tani_T3.py', EK); r = ('ok',)
        except KO.Dur as e:
            r = ('dur', str(e))
        chk('1b j4_kapi.json yok → DUR', r[0] == 'dur' and 'j4_kapi.json yok' in r[1])
        r = dene([kay(10, bitis=60)], [b(5)])
        chk('1c başlama ilk kayıttan önce → DUR (kapısız)', r[0] == 'dur' and 'kapısız' in r[1])
        r = dene([kay(0, bitis=20), kay(40, ot='ot-2', bitis=60)], [b(1), b(30)])
        chk('1d başlama iki kayıt arasında (bitişten sonra) → DUR (§24.95 B açık (ii))', r[0] == 'dur' and 'kapısız' in r[1])
        r = dene([kay(0, bitis=60)], [b(1), b(30)])
        chk('1e bir pencerede iki başlama → DUR (bire bir, m. 2 (1))', r[0] == 'dur' and 'bire bir' in r[1])
        r = dene([kay(0), kay(40, ot='ot-2', bitis=41)], [b(1)])
        chk('1f kopan kayıt + kapanış çağrısı (çıkış 0) → geçer (m. 2 (2), (3))', r[0] == 'ok', str(r)[:200])
        r = dene([kay(0), kay(40, ot='ot-2', bitis=41, cikis=2)], [b(1)])
        chk('1g kopan kayıt, sonraki bitişli kayıt çıkış 2 → DUR (m. 2 (3))', r[0] == 'dur' and 'kopan kayıt' in r[1])
        r = dene([kay(0)], [b(1)])
        chk('1h kopan son kayıt, kapanış yok → DUR (m. 2 (2); açık (i))', r[0] == 'dur' and 'kapanış' in r[1])
        r = dene([kay(0, bitis=20), kay(40, ot='ot-2')], [b(1), b(300)])
        chk('1i bitişsiz son kayıttan sonra kapısız doğrudan çağrı → DUR', r[0] == 'dur' and 'kapanış' in r[1], r[1][:150])
        r = dene([kay(0), kay(40, ot='ot-2', bitis=41), kay(50, ot='ot-3', bitis=90)], [b(1), b(51)])
        chk('1j kopan kayıt + sonraki parçalı bitişli kayıt (çıkış 0) → geçer', r[0] == 'ok', str(r)[:200])
        r = dene([kay(0, bitis=60, cikis=2)], [b(1)])
        chk('1k parçalı bitişli kayıt çıkış 2 → DUR', r[0] == 'dur' and 'çıkış kodu 2' in r[1])
        r = dene([kay(0, bitis=5, cikis=2), kay(10, ot='ot-2', bitis=60)], [b(11)])
        chk('1l parçasız kaydın çıkış kodu okumayı etkilemez (o6_istila bütçe DUR\'u gibi) → geçer', r[0] == 'ok', str(r)[:200])
        r = dene([kay(0, bitis=60, kucuk=True)], [b(1)])
        chk('1m kapı kucuk=True, künye kucuk=False → DUR (m. 2 (4))', r[0] == 'dur' and 'kucuk' in r[1])
        r = dene([kay(0, bitis=60, kucuk=True)], [b(1, kucuk=True)])
        chk('1n kucuk aynı (True) ve eklenti kaydı kucuk=False → DUR (eklenti kucuk)', r[0] == 'dur' and 'kucuk' in r[1])
        r = dene([kay(0, bitis=60)], [b(1, jax='0.12.1')])
        chk("1o künyenin jax'ı J0'ın X'i değil → DUR", r[0] == 'dur' and "jax'ı" in r[1])
        r = dene([kay(0, bitis=60)], [b(1)], jx='0.12.1')
        chk('1p beklenen jax (--jax) J0\'ın X\'i değil → DUR', r[0] == 'dur' and 'beklenen jax' in r[1])
        r = dene([kay(0, bitis=60)], [b(1)], jx=X)
        chk('1q beklenen jax aynı → geçer', r[0] == 'ok')
        r = dene([kay(0, bitis=60)], [b(1)], hedef='o6_istila.py')
        chk('1r hedef o6_istila (T2 × \'kopya\' kaydı) → geçer', r[0] == 'ok')
        L = kapi_listesi(LJ, [kay(0, bitis=60)], 'o6_istila.py'); json.dump(L, open(os.path.join(C, KJ.KAPI_DOSYASI), 'w'))
        try:
            KO.denetim(C, [b(1)], 'tani_T3.py', EK); r = ('ok',)
        except KO.Dur as e:
            r = ('dur', str(e))
        chk('1s kayıt başka hedefin → DUR', r[0] == 'dur' and 'hedef' in r[1])
        r = dene([kay(0, bitis=60)], [b(1)], bozan=lambda L: L[0].update(hedef_ozet='0' * 16))
        chk('1t hedef özeti beklenen değil → DUR', r[0] == 'dur' and 'hedef' in r[1])
        r = dene([kay(0, bitis=20), kay(40, ot='ot-2', bitis=60)], [b(1), b(41)],
                 bozan=lambda L: L[1]['j0'].update(kimlik='0' * 16))
        chk('1u iki J0 → DUR', r[0] == 'dur' and 'birden çok J0' in r[1])
        r = dene([kay(0, bitis=60)], [b(1)], bozan=lambda L: L[0].pop('argv'))
        chk('1v kapı kaydında zorunlu alan eksik → DUR (kapi_J4.ZORUNLU_KAPI)', r[0] == 'dur' and 'zorunlu alan eksik' in r[1])
        r = dene([kay(0, bitis=20), kay(40, ot='ot-2', bitis=60)], [b(1)], bozan=lambda L: L.reverse())
        chk('1w kayıtlar sırasız → DUR', r[0] == 'dur' and 'sıralı değil' in r[1])
        r = dene([kay(0, bitis=50), kay(40, ot='ot-2', bitis=60)], [b(1)])
        chk('1x örtüşen pencereler (bitiş sonraki kayıttan sonra) → DUR', r[0] == 'dur' and 'örtüşen' in r[1])
        r = dene([kay(0, bitis=60)], [])
        chk('1y başlama yok → DUR', r[0] == 'dur' and 'başlama yok' in r[1])
        r = dene([kay(0, bitis=60)], [dict(utc=zm(1), kucuk=False, jax=X, kaynak='x'), dict(utc=zm(1), kucuk=True, jax=X, kaynak='y')])
        chk('1z aynı başlama iki künyeyle → DUR', r[0] == 'dur' and 'iki farklı künye' in r[1])

        # 2. eklenti kaydı (D-021 Ek m. 1)
        EK2 = os.path.join(tmp, 'EK2')
        def ek_dene(hazirla):
            shutil.rmtree(EK2, ignore_errors=True); os.makedirs(EK2); hazirla()
            return dene([kay(0, bitis=60)], [b(1)], ek=EK2)
        r = ek_dene(lambda: None)
        chk('2a oturumda eklenti kaydı yok → DUR', r[0] == 'dur' and 'eklenti kaydı yok' in r[1])
        r = ek_dene(lambda: eklenti_yaz(EK2, 'ot-1', zm(5), LJ))
        chk('2b kayıt yalnızca kapıdan sonra → DUR', r[0] == 'dur' and 'eklenti kaydı yok' in r[1])
        r = ek_dene(lambda: eklenti_yaz(EK2, 'ot-2', zm(-5), LJ))
        chk('2c başka oturumun kaydı sayılmaz → DUR', r[0] == 'dur' and 'eklenti kaydı yok' in r[1])
        r = ek_dene(lambda: eklenti_yaz(EK2, 'ot-1', zm(-5), LJ, gecti=False))
        chk("2d son kayıt DUR → DUR", r[0] == 'dur' and "'dur'" in r[1])
        r = ek_dene(lambda: (eklenti_yaz(EK2, 'ot-1', zm(-9), LJ, gecti=False), eklenti_yaz(EK2, 'ot-1', zm(-5), LJ)))
        chk('2e DUR sonra gecti (Hücre K bir kez yeniden) → geçer', r[0] == 'ok', str(r)[:200])
        r = ek_dene(lambda: (eklenti_yaz(EK2, 'ot-1', zm(-9), LJ), eklenti_yaz(EK2, 'ot-1', zm(-5), LJ, gecti=False)))
        chk('2f gecti sonra DUR (son kayıt sayılır) → DUR', r[0] == 'dur' and "'dur'" in r[1])
        LJ2 = liste_yaz(os.path.join(tmp, 'tekerlekler', 'jax_0.11.1_t2'), X)
        json.dump(dict(json.load(open(LJ2)), yeniden=True), open(LJ2, 'w'))   # aynı X, başka J0 kaydı (§24.90)
        r = ek_dene(lambda: eklenti_yaz(EK2, 'ot-1', zm(-5), LJ2))
        chk("2g eklenti kaydının J0'ı başka (kimlik) → DUR", r[0] == 'dur' and 'J0' in r[1])
        r = ek_dene(lambda: eklenti_yaz(EK2, 'ot-1', zm(-5), LJ, kucuk=True))
        chk('2h eklenti kaydı kucuk=True, kapı False → DUR', r[0] == 'dur' and 'kucuk' in r[1])
        r = ek_dene(lambda: (eklenti_yaz(EK2, 'ot-1', zm(-5), LJ), eklenti_yaz(EK2, 'ot-9', zm(-5), LJ, degistir=lambda d: d.pop('kod'))))
        chk('2i klasörde zorunlu alanı eksik bir kayıt → DUR', r[0] == 'dur' and 'zorunlu alan eksik' in r[1])
        r = ek_dene(lambda: eklenti_yaz(EK2, 'ot-1', zm(-5), LJ, degistir=lambda d: d.update(platform_version=None)))
        chk('2j gecti kayıtta bilinmeyen değer → DUR (A2)', r[0] == 'dur' and 'bilinmeyen' in r[1])
        r = dene([kay(0, bitis=60)], [b(1)], ek=os.path.join(tmp, 'yok'))
        chk('2k eklenti klasörü yok → DUR', r[0] == 'dur' and 'klasörü yok' in r[1])
        r = dene([kay(0, bitis=20), kay(40, ot='ot-4', bitis=60)], [b(1), b(41)])
        chk('2l ikinci kaydın oturumunda eklenti kaydı yok → DUR (her kayıt)', r[0] == 'dur' and '[1]' in r[1])
        r = dene([kay(0, bitis=20), kay(40, ot='ot-2', bitis=60)], [b(1), b(41)])
        chk('2m iki oturum, ikisinde de gecti → geçer; özet iki eklenti kaydı', r[0] == 'ok' and len(r[1]['eklenti']) == 2)

        # 3. kapi_J4 özeti
        kd = os.path.join(tmp, 'kod'); os.makedirs(kd)
        shutil.copy(os.path.join(BURA, 'kapi_okuma.py'), kd); shutil.copy(os.path.join(BURA, 'kapi_J4.py'), kd)
        open(os.path.join(kd, 'kapi_J4.py'), 'a').write('\n# değişti\n')
        json.dump(kapi_listesi(LJ, [kay(0, bitis=60)]), open(os.path.join(C, KJ.KAPI_DOSYASI), 'w'))
        kod = (f"import sys; sys.path.insert(0, {kd!r}); import kapi_okuma as K\n"
               f"try:\n    K.denetim({C!r}, [dict(utc={zm(1)!r}, kucuk=False, jax={X!r}, kaynak='x')], 'tani_T3.py', {EK!r}); print('OK')\n"
               f"except K.Dur as e:\n    print('DUR', e)")
        r = subprocess.run([sys.executable, '-c', kod], capture_output=True, text=True)
        chk('3 kapi_J4.py özeti farklıysa DUR', r.stdout.startswith('DUR') and 'kapi_J4.py özeti' in r.stdout, r.stdout + r.stderr[-200:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f'\n{sum(SONUC)}/{len(SONUC)} geçti')
    sys.exit(0 if all(SONUC) else 1)
