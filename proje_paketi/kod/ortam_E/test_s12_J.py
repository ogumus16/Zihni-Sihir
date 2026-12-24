"""ortam_J.py sürüm 6 `--kip istila` ve kapi_J4.py sürüm 2 sınamaları (§24.122 Ek, §24.125; küçük gölet, CPU; ~4 dk). python3 test_s12_J.py
J kayıtları gerçek üreticilerle: J0 (liste_yaz), J1, iz, kesik_basla, kesik_bitir, karsilastir; oturum kimliği ve saat yerine konur. Hedef o6_istila.py alt süreçte."""
import contextlib, datetime as dt, glob, io, json, os, shutil, sys, tempfile
import numpy as np, jax
import o6_degerC as dc, ortam_J as O, kapi_J4 as K, o6_istila as I

N = [0, 0]; T0 = dt.datetime(2026, 12, 25, 8, tzinfo=dt.timezone.utc)


def ok(ad, k, ek=''):
    N[0] += bool(k); N[1] += 1; print(('GEÇTİ ' if k else 'KALDI ') + ad + (f'  ({ek})' if ek else ''), flush=True)


def kos(f, argv, ot, saat):
    """f: O.main ya da K.main; oturum ot, saat T0 + saat (her çağrıda bir saniye ilerler)."""
    e = O.oturum_kimligi, O.simdi, K.oturum_kimligi, K.simdi; n = iter(range(10 ** 6))
    s = lambda: (T0 + dt.timedelta(hours=saat, seconds=next(n))).isoformat(timespec='seconds')
    O.oturum_kimligi = K.oturum_kimligi = lambda: ot; O.simdi = K.simdi = s; t = io.StringIO()
    try:
        with contextlib.redirect_stdout(t): k = f(argv)
    finally: O.oturum_kimligi, O.simdi, K.oturum_kimligi, K.simdi = e
    return k, t.getvalue()


tmp = tempfile.mkdtemp(); X = jax.__version__; TEK = os.path.join(tmp, 'tek'); JR = os.path.join(tmp, 'J_s12')
ad, _ = O.j0_hedefi(TEK, X, False); h = os.path.join(TEK, ad); os.makedirs(h); open(os.path.join(h, 'jax-0-py3-none-any.whl'), 'wb').write(b'x'); O.liste_yaz(h, X, False, None)
L = os.path.join(h, 'liste.json'); T1 = os.path.join(JR, ad, 'tur1')
A = lambda asama, *ek, jr=JR, kip='istila': ['--asama', asama, '--cikti', jr, '--klasor', TEK, '--j0ad', ad] + (['--kip', kip] if kip else []) + list(ek)
J1 = ['--asama', 'denetle', '--cikti', JR, '--klasor', TEK, '--j0ad', ad, '--kucuk']; IZ = lambda: sorted(glob.glob(T1 + '/iz_2*.json')); jo = lambda f: json.load(open(f)); jw = lambda f, d: json.dump(d, open(f, 'w'))
kos(O.main, J1, 'A', 0); a = kos(O.main, A('iz', '--kucuk'), 'A', .1); z = jo(IZ()[0])
ok('1 iz yalnızca istila_kopya; kip, oturum ve kapi_kisa.py özeti kayıtta; --girdi gerekmez', a[0] == 0 and list(z['iz']) == ['istila_kopya'] and z['kip'] == 'istila' and z['oturum'] == 'A' and z['kod']['kapi_kisa.py'] == I.BEKLENEN_OZET['kapi_kisa.py'])
kos(O.main, A('kesik_basla', '--kucuk'), 'A', .2); a = kos(O.main, A('karsilastir'), 'A', .3); b = kos(O.main, A('kesik_bitir'), 'A', .4)
ok('2 tek oturum: tamamlanmadi; kesik koşu aynı oturumda sürdürülemez', a[0] == 0 and 'tamamlanmadi' in a[1] and b[0] == 2 and 'başka bir oturumda' in b[1])
yed = os.path.join(tmp, 'yedek'); shutil.copytree(JR, yed); r = {}
for ad_, ot, s in (('23,9 saat', 'B', 24.0), ('aynı oturum, 25 saat', 'A', 25), ('24,1 saat', 'B', 24.2)):
    shutil.rmtree(JR); shutil.copytree(yed, JR); kos(O.main, J1, ot, s); kos(O.main, A('iz', '--kucuk'), ot, s); f = kos(O.main, A('kesik_bitir'), 'B', s); r[ad_] = kos(O.main, A('karsilastir'), ot, s)[1].split('J4 kaydı: ')[1]
ok('3 iki oturum ve ≥ 24 saat şartı: 23,9 saat ve aynı oturum tamamlanmadi, 24,1 saat gecti (kesik ↔ kesintisiz aynı)', ['tamamlanmadi' in r['23,9 saat'], 'tamamlanmadi' in r['aynı oturum, 25 saat'], '(gecti)' in r['24,1 saat']] == [True] * 3, str(r))
# J4 GEÇTİ olan kök: kapı
q = I.params(4.0, True, 'kopya'); D = dc.duzen(q); g = os.path.join(tmp, 'es'); os.makedirs(g)
jw(os.path.join(g, 'df_lam4.json'), dict(G_belleksiz_genom=dc.kinezis(q, D, -4, -1, 1).tolist(), G_ozgun_bellekli_genom=dc.ema(q, D, .5, .01, 20, -1, 1).tolist())); n = iter(range(99))


def kapi(ot='B', jr=JR, s=26):
    c = os.path.join(tmp, f'c{next(n)}'); r = kos(K.main, ['--j0', L, '--jkok', jr, '--', 'o6_istila.py', '--asama', 'kos', '--nakil', 'kopya', '--girdi', g, '--cikti', c, '--kucuk', '--lambdalar', '4', '--E', '2'], ot, s); return r, c


(k, o), c = kapi(); ok('4 J4 GEÇTİ olan oturumda o6_istila.py sürüm 5 kapıdan geçer ve koşar', k == 0 and sorted(os.listdir(c)) == ['istila_s5_lam4_bellekli.json', 'istila_s5_lam4_belleksiz.json', 'j4_kapi.json', 'parcalar_s5.json'], o[-300:])
f2 = [f for f in IZ() if jo(f)['oturum'] == 'B'][0]; z = jo(f2); r = {}
def boz(deg):
    jw(f2, deg(jo(f2))); x = kos(O.main, A('karsilastir'), 'B', 24.4); y = kapi()[0]; jw(f2, z); return x, y
x, y = boz(lambda d: dict(d, kod=dict(d['kod'], **{'o6_istila.py': '0' * 16}))); ok('5 J2 izi başka o6_istila.py ile yazılmışsa kapı DUR (iz bu kod için baştan)', x[0] == 0 and y[0] == 2 and 'başka kodla' in y[1])
x, y = boz(lambda d: dict(d, kod={a_: b_ for a_, b_ in d['kod'].items() if a_ != 'o6_jax_e.py'})); ok('6 izde motor özeti yoksa DUR', y[0] == 2 and 'başka kodla' in y[1])
x, y = boz(lambda d: dict(d, iz=dict(istila_kopya='0' * 64))); ok('7 iz değişmişse J4 İZ DEĞİŞTİ, kapı geçirmez', x[0] == 2 and 'İZ DEĞİŞTİ' in x[1] and y[0] == 2 and 'GEÇTİ değil' in y[1])
kos(O.main, A('karsilastir'), 'B', 24.6); ok('8 düzeltilince yeniden geçer', kapi()[0][0] == 0)
x = kos(O.main, A('karsilastir', kip=None), 'B', 24.7); w = {k_: v for k_, v in z.items() if k_ != 'kip'}; jw(f2, w); y = kos(O.main, A('karsilastir'), 'B', 24.8); jw(f2, z)
ok('9 iki kip karışırsa DUR (iki yönde; eski kayıtta kip yoksa tam sayılır)', x[0] == y[0] == 2 and "kip 'istila'" in x[1] and "kip 'tam'" in y[1])
ok('10 bu oturumda J kaydı yoksa (başka J kökü, başka oturum) kapı DUR', kapi(jr=os.path.join(tmp, 'J'))[0][0] == 2 and kapi(ot='C')[0][0] == 2)
r = []
for asama in ('a1_bagla', 'denetle', 'j3_bastan'):
    try:
        with contextlib.redirect_stderr(io.StringIO()): O.main(A(asama, '--kucuk', '--a1', 'x', '--neden', 'x', '--jax', X))
    except SystemExit as e: r.append(e.code)
ok('11 --kip istila yalnızca dört aşamada', r == [2, 2, 2])
shutil.rmtree(tmp); print(f'\n{N[0]}/{N[1]}'); sys.exit(N[0] != N[1])
