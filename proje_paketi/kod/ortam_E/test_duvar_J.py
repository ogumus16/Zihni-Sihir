"""ortam_J.py sürüm 7 `--kip duvar` ve o6_duvar.py'nin oturum kapısı (§24.130 H, §24.133; küçük gölet, CPU; ~3 dk). python3 test_duvar_J.py
J kayıtları gerçek üreticilerle: J0 (liste_yaz), J1, iz, kesik_basla, kesik_bitir, karsilastir; eklenti kaydı eklenti_denetimi'nin alanlarıyla. Oturum kimliği ve
saat yerine konur. ortam_J'nin istila kipi test_s12_J.py'de."""
import contextlib, datetime as dt, glob, io, json, os, shutil, sys, tempfile
import jax
import o6_degerC as dc, ortam_J as O, kapi_J4 as K, kapi_okuma as KO, o6_duvar as A

N = [0, 0]; T0 = dt.datetime(2026, 12, 29, 8, tzinfo=dt.timezone.utc)


def ok(ad, k, ek=''):
    N[0] += bool(k); N[1] += 1; print(f"[{'GEÇTİ' if k else 'KALDI'}] {ad}" + (f'  ({ek})' if ek else ''), flush=True)


def kos(f, argv, ot, saat):
    e = O.oturum_kimligi, O.simdi, K.oturum_kimligi, A.simdi; n = iter(range(10 ** 6)); s = lambda: (T0 + dt.timedelta(hours=saat, seconds=next(n))).isoformat(timespec='seconds')
    O.oturum_kimligi = K.oturum_kimligi = lambda: ot; O.simdi = A.simdi = s; t = io.StringIO()
    try:
        with contextlib.redirect_stdout(t): k = f(argv)
    finally: O.oturum_kimligi, O.simdi, K.oturum_kimligi, A.simdi = e
    return k, t.getvalue()


tmp = tempfile.mkdtemp(); X = jax.__version__; TEK = os.path.join(tmp, 'tek'); JR = os.path.join(tmp, 'J_duvar'); jo = lambda f: json.load(open(f)); jw = lambda f, d: json.dump(d, open(f, 'w'))
ad, _ = O.j0_hedefi(TEK, X, False); h = os.path.join(TEK, ad); os.makedirs(h); open(os.path.join(h, 'jax-0-py3-none-any.whl'), 'wb').write(b'x'); O.liste_yaz(h, X, False, None); L = os.path.join(h, 'liste.json'); T1 = os.path.join(JR, ad, 'tur1')
AR = lambda asama, *ek, kip='duvar': ['--asama', asama, '--cikti', JR, '--klasor', TEK, '--j0ad', ad, '--kip', kip, *ek]
J1 = ['--asama', 'denetle', '--cikti', JR, '--klasor', TEK, '--j0ad', ad, '--kucuk']; IZ = lambda: sorted(glob.glob(T1 + '/iz_2*.json'))
kos(O.main, J1, 'A', 0); a = kos(O.main, AR('iz', '--kucuk'), 'A', .1); z = jo(IZ()[0]) if IZ() else {}
ok('1 iz yalnızca istila_duvar; kip ve ölçümü belirleyen bütün dosyaların özeti kayıtta', a[0] == 0 and list(z['iz']) == ['istila_duvar'] and z['kip'] == 'duvar' and all(z['kod'].get(f) == o for f, o in A.kod_ozetleri().items()), a[1][-200:])
b0 = kos(O.main, AR('kesik_basla', '--kucuk'), 'A', .2); y = glob.glob(T1 + '/kesik/istila/hata_*/*'); b = kos(O.main, AR('kesik_bitir'), 'A', .4)
ok('2 kesik koşu bir dengede durur; aynı oturumda sürdürülemez', b0[0] == 0 and [os.path.basename(x) for x in y] == ['duvar_lam4_eski.parca.json'] and len(jo(y[0])['dengeler']) == 1 and b[0] == 2 and 'başka bir oturumda' in b[1], b0[1][-200:])
kos(O.main, J1, 'B', 24.2); kos(O.main, AR('iz', '--kucuk'), 'B', 24.2); f = kos(O.main, AR('kesik_bitir'), 'B', 24.25); r = kos(O.main, AR('karsilastir'), 'B', 24.3)
ok('3 ikinci oturum, ≥ 24 saat: izler aynı, kesik ↔ kesintisiz aynı, J4 GEÇTİ', f[0] == r[0] == 0 and 'J4: GEÇTİ' in r[1], r[1][-300:])
q = dc.params(4.0, True); D = dc.duzen(q); g = os.path.join(tmp, 'es'); os.makedirs(g); jw(os.path.join(g, 'df_lam1.json'), dict(G_belleksiz_genom=dc.kinezis(q, D, -4, -1, 1).tolist(), G_ozgun_bellekli_genom=dc.ema(q, D, .5, .01, 20, -1, 1).tolist()))
E = os.path.join(tmp, 'ek'); os.makedirs(E); j0 = K.j0_oku(L)
ekl = lambda ot, sonuc='gecti', saat=24.2: jw(os.path.join(E, f'eklenti_{ot}.json'), {a_: 'x' for a_ in KO.ZORUNLU_EKLENTI} | dict(j0=dict(kimlik=j0['kimlik'], X=X), oturum=ot, kucuk=True, sonuc=sonuc, utc=(T0 + dt.timedelta(hours=saat)).isoformat(timespec='seconds')))
n = iter(range(99))


def olc(ot='B', jr=JR, *ek):
    c = os.path.join(tmp, f'c{next(n)}'); return kos(A.main, ['--asama', 'kos', '--girdi', g, '--cikti', c, '--kucuk', '--lambdalar', '1', '--E', '1', '--j0', L, '--jkok', jr, '--eklenti', E, *ek], ot, 26), c


(k, o), c = olc(); ok('4 eklenti kaydı yoksa DUR; hiçbir şey yazılmaz', k == 2 and 'eklenti' in o and not os.path.exists(c), o)
ekl('B', 'dur'); (k, o), c = olc(); ok('5 eklenti kaydı `gecti` değilse DUR', k == 2 and not os.path.exists(c), o)
ekl('B'); (k, o), c = olc(); P = jo(os.path.join(c, A.PARCALAR)) if k == 0 else [{}]
ok('6 J4 GEÇTİ olan oturumda koşar; parça kaydında oturum, J0, J1, J4, izler ve eklenti', k == 0 and P[0]['oturum']['kimlik'] == 'B' and {'j0', 'j1', 'j4', 'j2_izleri', 'eklenti'} <= set(P[0]['oturum']) and P[0]['oturum']['j0']['kimlik'] == j0['kimlik'], o[-200:])
f2 = [f for f in IZ() if jo(f)['oturum'] == 'B'][0]; z = jo(f2); r = {}
for ad_, deg, im in (('başka o6_duvar.py', lambda d: dict(d, kod=dict(d['kod'], **{'o6_duvar.py': '0' * 16})), 'bu kodun izi değil'), ('motor özeti yok', lambda d: dict(d, kod={a_: b_ for a_, b_ in d['kod'].items() if a_ != A.MOTOR}), 'bu kodun izi değil'), ('iz değişmiş', lambda d: dict(d, iz=dict(istila_duvar='0' * 64)), 'GEÇTİ değil')):
    jw(f2, deg(z)); x = kos(O.main, AR('karsilastir'), 'B', 24.4); (k, o), _ = olc(); jw(f2, z); r[ad_] = k == 2 and im in o
ok('7 iz başka kodla yazılmışsa, motor özeti yoksa ya da iz değişmişse DUR', all(r.values()), str(r))
kos(O.main, AR('karsilastir'), 'B', 24.6); ekl('C'); ok('8 düzeltilince geçer; J kaydı olmayan oturum ve başka J kökü DUR', olc()[0][0] == 0 and olc('C')[0][0] == 2 and olc('B', os.path.join(tmp, 'J'))[0][0] == 2)
x = kos(O.main, AR('karsilastir', kip='istila'), 'B', 24.7); ok('9 kipler karışırsa DUR', x[0] == 2 and "kip 'duvar'" in x[1], x[1][-160:])
shutil.rmtree(tmp); print(f'\n{N[0]}/{N[1]} geçti'); sys.exit(N[0] != N[1])
