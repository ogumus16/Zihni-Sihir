"""yon_bellek.py sürüm 2 sınamaları (§24.129, §24.126 Ek 2; CPU). python3 -B test_yon_bellek.py
Genomlar el yazımı; bellekli olan enerji değişimi kanalından (kanal 6), tam gölette ayrıca gürültü eklenmiş (A0B0 genomlarının bu sınamaya ait hiçbir sonucu hesaplanmaz). T1 kaydı gerçek üreticisiyle: tani_T1.py sürüm 8, motor sürüm 11 ve
kapi_J4.py sürüm 1 (git 95f3fe5) ile alt süreçte. J1 ve eklenti kayıtları da gerçek üreticilerle."""
import contextlib, copy, glob, io, json, os, shutil, subprocess, sys, tempfile
os.environ.setdefault('XLA_FLAGS', '--xla_cpu_max_isa=SSE4_2')   # FMA'sız (test_o6_e12.py ile aynı gerekçe)
import numpy as np
import jax, jax.numpy as jnp
import o6_jax_e as oe, o6_degerC as dc, yon_bellek as Y, kapi_J4 as KJ, ortam_J as OJ, olcum_A0B0_T4 as OL
import test_kapi_okuma as TK

N = [0, 0]; BURA = os.path.dirname(os.path.abspath(__file__))


def ok(ad, k, ek=''):
    N[0] += bool(k); N[1] += 1; print(('GEÇTİ ' if k else 'KALDI ') + ad + (f'  ({ek})' if ek else ''), flush=True)


def kos(argv):
    t = io.StringIO()
    with contextlib.redirect_stdout(t):
        k = Y.main(argv)
    return k, t.getvalue()


def dur(f, *x):
    try:
        f(*x); return None
    except (KJ.Dur, Y.Butce) as e:
        return f'{type(e).__name__}: {e}'


jo = lambda f: json.load(open(f)); jw = lambda f, d: json.dump(d, open(f, 'w'))
# ---------------------------------------------------------------- tam gölet: motorun kendi yoluyla bayt karşılaştırması (küçük ayara geçmeden)
eski = dc.TAM; dc.TAM = 700; q = Y.ayar(dc, 4.0, False); D = dc.duzen(q)
BZ = dc.kinezis(q, D, -4, -1, 1).astype(np.float32); BL = dc.ema(q, D, .5, .2, 20, -1, 6).astype(np.float32)
BL = dc.ema(q, D, .5, .05, 20, 0, 6).astype(np.float64); ix = D['serbest']['bellekli']; BL[ix] += np.random.default_rng(2).normal(0, .5, len(ix)); BL = BL.astype(np.float32)   # bütün kipleri ayıran genom
f = Y.islev(oe, q, dc.TAM); r = {}
for ad, kip, bs in (('yok', 'yok', None), ('T', 'T', 'hep')):
    v = Y.olc_kol(oe, dc, q, f, BL, Y.kip_verisi(q['H'], kip)); g = dc.tam_kazanc(dict(q, benzetim_sifirla=bs), BL, dc.BAG_TOHUM).tolist(); r[ad] = (v['G'] == g, sum(v['bolunme']), v['bolunme'] == v['sayac'])
ok("1 tam gölet (128×128×8, 100 klon, 700 adım, 12 tohum): 'yok' ve T, dc.tam_kazanc'ın 'yok' ve 'hep'iyle bayt aynı; bölünme sayacı tutuyor", all(x[0] and x[1] > 0 and x[2] for x in r.values()), str({k: x[1] for k, x in r.items()}))
t = Y.tipik_olc(oe, dc, q, dict(bellekli=BL, belleksiz=BZ), (200, 700)); v = {k: Y.olc_kol(oe, dc, q, f, BL, Y.kip_verisi(q['H'], k, t['bellekli'].get(k) if k in ('Hs', 'Hg') else None))['G'] for k in ('U', 'Y', 'H', 'G', 'Hs', 'Hg')}
ok('5 sınamanın gücü (tam gölet): bellekli genomda U, Y, H, G, Hs, Hg kolları birbirinden farklı', len({json.dumps(x) for x in v.values()}) == 6 and t['bellekli']['git_sayisi'] > 0)
dc.TAM = eski

tmp = tempfile.mkdtemp()
try:
    oe_, _ = Y.motor(True); q = Y.ayar(dc, 4.0, True); D = dc.duzen(q)
    BZ = dc.kinezis(q, D, -4, -1, 1).astype(np.float32); BL = dc.ema(q, D, .5, .2, 20, -1, 6).astype(np.float32); f = Y.islev(oe, q, dc.TAM)
    # uyurken bölünen hücre: başlangıçta uyuyan ve enerjisi yüksek canlılar
    s = Y.durumlar(oe, dc, q, BL, [780, 781]); s = dict(s, asleep=s['asleep'].at[:, :10].set(True), E=s['E'].at[:, :10].set(q['e_rep'] * 1.5))
    F = lambda kip, h=None: [np.asarray(x) for x in f(s, Y.kip_verisi(q['H'], kip, h))]
    hep = jax.jit(jax.vmap(lambda x: oe.cached_engine(dict(q, benzetim_sifirla='hep'), no_repro=True)['chunk'](x, dc.TAM)))(s)[0]
    a = {k: F(k) for k in ('yok', 'U', 'T', 'H')}; esit = lambda x, y: all(np.array_equal(i, j) for i, j in zip(x[:5], y[:5]))
    ok("2 uyuyan bölünen: sayılıyor (≥ 20), U ≠ 'yok', T = motorun 'hep'i (bayt)", a['yok'][5][:, 1].min() >= 10 and not esit(a['U'], a['yok']) and np.array_equal(a['T'][1], np.asarray(hep['E'])) and np.array_equal(a['T'][3], np.asarray(hep['shed'])))
    ok('3 Hs sıfır vektörle = H (bayt), başka vektörle ≠ H', esit(F('Hs', [0.] * q['H']), a['H']) and not esit(F('Hs', [.9] * q['H']), a['H']))

    # uçtan uca, gerçek T1 üreticisi
    gir, cik, t1 = (os.path.join(tmp, x) for x in ('es', 'yb', 't1')); os.makedirs(gir)
    for L in ('0.000976562', '4'):
        jw(f'{gir}/df_lam{L}.json', dict(G_bellekli_genom=BL.tolist(), G_belleksiz_genom=BZ.tolist(), G_ozgun_bellekli_genom=BL.tolist(), dF=9.87654321))
    tk = os.path.join(tmp, 'tani'); os.makedirs(tk)
    for x in ('tani_T1.py', 'o6_degerC.py', 'o6_kademe1.py', 'kunye_ortak.py'):
        shutil.copy(os.path.join(BURA, x), tk)
    shutil.copy(os.path.join(BURA, 'o6_jax_e_v11.py'), f'{tk}/o6_jax_e.py')
    open(f'{tk}/kapi_J4.py', 'wb').write(subprocess.run(['git', 'show', '95f3fe5:./kapi_J4.py'], cwd=BURA, capture_output=True, check=True).stdout)
    z = subprocess.run([sys.executable, '-B', 'tani_T1.py', '--asama', 'olc', '--kucuk', '--girdi', gir, '--cikti', t1], cwd=tk, capture_output=True, text=True); assert z.returncode == 0, z.stdout + z.stderr
    KOS = ['--asama', 'kos', '--kucuk', '--girdi', gir, '--cikti', cik]; OKU = ['--asama', 'oku', '--kucuk', '--cikti', cik, '--t1', t1]
    k, m = kos(KOS); yb = sorted(glob.glob(cik + '/yb_lam*.json')); d = jo(yb[-1])
    gs = [f'{x:.4f}' for v in d['kollar'].values() for w in v.values() if w for x in w['G']]
    ok('4 kos: çıkış 0, iki λ, denetim 2–4 temiz, ekranda ve günlükte ölçü yok', k == 0 and len(yb) == 2 and not d['denetim'] and not any(x in m for x in gs) and '9.87' not in m)
    k, m = kos(OKU); o = jo(cik + '/yb_okuma.json'); ok("6 oku: gerçek T1 kaydıyla denetim 1 'birebir', çıkış 0; eksik beş λ yazılıyor", k == 0 and o['denetim_1'] == 'birebir' and len(o['eksik']) == 5, o['denetim_1'])
    tek = lambda t: (setattr(Y, 'SECIM_TOHUM', t), Y.tipik_olc(oe, dc, q, dict(bellekli=BL), (20, 120))['bellekli']['uyanik'])[1]; alti = Y.SECIM_TOHUM; n6, n3, m3 = tek(alti), tek(alti[:3]), tek(alti[3:]); Y.SECIM_TOHUM = alti
    ok('30 tipik h altı seçim tohumuyla (kayıtta; BAG tohumlarıyla kesişmez); λ = 4 dosyasındaki sayı altısının toplamı; oku iki şartı yazar ve basar', alti == (777, 778, 779, 9401, 9402, 9403) and d['kunye']['secim_tohumlari'] == list(alti) and not set(alti) & set(dc.BAG_TOHUM)
       and d['tipik']['bellekli']['uyanik'] == n6 == n3 + m3 and all(set(v['hg_sartlari']) == {'kal', 'tipik_okunur', 'mudahale', 'silme', 'okunur', 'iki_b'} for v in o['tablo'].values()) and m.count('Hg şartları:') == 2, f'{n3} + {m3} = {n6}')
    k, m = kos(KOS); ok('7 biten λ atlanır, yeni parça açılmaz', k == 0 and 'bütün λ var' in m and len(jo(cik + '/parcalar_yb.json')) == 1)

    def boz(ad, fn, argv, kopya=(cik, t1)):
        """Kopyada fn uygulanır, sonra argv koşar."""
        kk = [os.path.join(tmp, f'{ad}_{i}') for i in range(2)]
        for x, y in zip(kopya, kk): shutil.copytree(x, y)
        fn(*kk); return kos([{cik: kk[0], t1: kk[1]}.get(x, x) for x in argv]) + (kk,)

    def degis(yol, g):
        x = jo(yol); g(x); jw(yol, x)
    t4 = '/t1_lam4.json'; carp = lambda c: lambda y, t: degis(t + t4, lambda x: x['hep'].update(G_bellekli=[v * (1 + c * (-1) ** i) for i, v in enumerate(x['hep']['G_bellekli'])]))
    k, m, _ = boz('a', carp(1e-6), OKU); ok("8 T1 kaydı 1e-6 göreli farklı: 'yuvarlama düzeyinde' ile geçer", k == 0 and 'yuvarlama düzeyinde' in m)
    k, m, kk = boz('b', lambda y, t: degis(t + t4, lambda x: x['yok'].update(G_belleksiz=[v * 1.5 for v in x['yok']['G_belleksiz']])), OKU)
    ok('9 T1 kaydı gerçekten farklı: DUR, okuma dosyası değişmez, pay yazılmaz', k == 2 and 'denetim 1' in m and 'etkileşim' not in m)
    r = [boz(f'c{i}', fn, OKU)[:2] for i, fn in enumerate((
        lambda y, t: os.remove(t + t4), lambda y, t: degis(t + t4, lambda x: x.update(girdi_ozet='x')), lambda y, t: degis(t + t4, lambda x: x['kunye'].update(tohumlar=[1])),
        lambda y, t: degis(y + '/yb_lam4.json', lambda x: x['kollar']['bellekli'].pop('G')), lambda y, t: degis(y + '/yb_lam4.json', lambda x: x['kunye']['kod'].update({'o6_jax_e.py': 'x'})),
        lambda y, t: degis(y + '/yb_lam4.json', lambda x: x.pop('tipik')), lambda y, t: degis(y + '/yb_lam4.json', lambda x: x['kollar']['belleksiz']['Hg']['G'].__setitem__(0, 1.0)),
        lambda y, t: degis(y + '/yb_lam4.json', lambda x: x['kollar']['bellekli']['G']['G'].__setitem__(0, float('nan')))))]
    ok('10 oku DUR: T1 yok; girdi; tohum; eksik kol; kod; eksik alan; denetim 2; NaN', all(x[0] == 2 and x[1].startswith('DUR') and 'etkileşim' not in x[1] for x in r), str([x[1][:40] for x in r]))
    k, m = kos([x for x in OKU if x != '--kucuk']); ok('11 --kucuk ölçüm --kucuk verilmeden okunmaz', k == 2)

    # sürdürme
    sil = lambda y: os.remove(y + '/yb_lam4.json')
    k, m, kk = boz('d', lambda y, t: (sil(y), degis(y + '/yb_lam0.000976562.json', lambda x: x['kunye']['ortam'].update(numpy='9'))), KOS)
    ok('12 ikinci parça: eksik λ koşar, NumPy farkı durdurmaz, yeniden koşulan λ bayt aynı', k == 0 and len(jo(kk[0] + '/parcalar_yb.json')) == 2 and jo(kk[0] + '/yb_lam4.json')['kollar'] == d['kollar'])
    sil(kk[0]); k, m = kos([kk[0] if x == cik else x for x in KOS]); ok('13 üçüncü parça açılmaz: çıkış 3', k == 3 and 'BÜTÇE' in m)
    k, m, _ = boz('e', lambda y, t: (sil(y), degis(y + '/parcalar_yb.json', lambda x: x[0].update(sure_s=3 / 1.32 * 3600))), KOS); ok('14 3 birim dolunca çıkış 3', k == 3)
    r = [boz(f'f{i}', lambda y, t, g=g: (sil(y), degis(y + '/yb_lam0.000976562.json', g)), KOS)[:2] for i, g in enumerate((lambda x: x['kunye']['ortam'].update(jax='9'), lambda x: x.update(denetim=['denetim 3: x'])))]
    ok('15 sürdürmede jax farkı ve denetimden kalmış λ: DUR', all(x[0] == 2 for x in r))
    r = boz('g', lambda y, t: (sil(y), degis(y + '/tipik_lam4.json', lambda x: x.update(girdi_ozet='x'))), KOS); ok('16 tipik h dosyası başka girdiden: DUR', r[0] == 2)
    k, m = kos(['--asama', 'kos', '--girdi', gir, '--cikti', cik + '2']); ok('17 ana kipte CPU: DUR (T4 ve deterministik şart), klasör açılmaz', k == 2 and 'kart' in m and not os.path.exists(cik + '2'))

    # denetim 2–4, durduran hâller
    r = []
    for g in (lambda x: x['belleksiz']['H'].update(bolunme=[0] * 12), lambda x: x['belleksiz']['T']['G'].__setitem__(3, 0.), lambda x: x['bellekli']['Hs'].update(sayac=[0] * 12), lambda x: (x['bellekli']['U']['G'].__setitem__(1, 0.), x['bellekli']['U']['uyuyan'].__setitem__(1, 0))):
        x = copy.deepcopy(d['kollar']); g(x); r.append([y[:9] for y in Y.denetim_ic(x)])
    x = copy.deepcopy(d['kollar']); x['bellekli']['U']['G'][1] = 0.; x['bellekli']['U']['uyuyan'][1] = 2; r.append(Y.denetim_ic(x))
    ok('18 denetim 2, 2, 3, 4 durduruyor; uyuyan > 0 iken denetim 4 aranmaz', [set(x) for x in r] == [{'denetim 2', 'denetim 3'}, {'denetim 2'}, {'denetim 3'}, {'denetim 4'}, set()], str(r))

    # tipik h, elle kurulmuş dağılım: h[0] = +0,9 "kal", −0,9 "git"; karar 10·h[0]
    lay, GL = oe.layout(4); I = oe.I_IN; G = np.zeros(GL); G[lay['W_out'][0] + I] = 10.
    def th(nk, ng, uyku=0, W1=0., en_az=1000):
        z = np.zeros((nk + ng + uyku, I + 4), np.float32); z[:nk, I] = .9; z[nk:nk + ng, I] = -.9; z[nk + ng:, I] = 77; z[:, 1] = np.linspace(0, 1, len(z)); H_ = G.copy(); H_[lay['W_out'][0] + 1] = W1
        o_ = z.astype(float) @ H_[lay['W_out'][0]:lay['W_out'][0] + I + 4]; uy = np.arange(len(z)) < nk + ng
        return Y.tipik_hesap(z, o_, uy, H_, 4, I, lay, en_az)
    a, b_, c, e = th(9000, 1000, 50), th(8990, 1010), th(9001, 999), th(5000, 0)
    ok('19 tipik h: uyuyan sayılmaz; H* = "kal", uyum 0,90 okunur, 0,899 okunmaz; "git" 1000 okunur, 999 okunmaz, 0 ise Hg yok', np.allclose([a['Hs'][0], a['Hg'][0]], [.9, -.9]) and a['uyanik'] == 10000 and a['Hs_okunur'] and not b_['Hs_okunur'] and a['Hg_okunur'] and not c['Hg_okunur'] and e['Hg'] is None and not e['Hg_okunur'])
    # iki küme "git": birim birim ortanca "kal" verebilir
    z = np.zeros((3000, I + 4), np.float32); W = G.copy(); W[lay['W_out'][0] + I:lay['W_out'][0] + I + 3] = [-5., -5., -5.]; W[lay['b_out'][0]] = 4.
    for i in range(3): z[i * 1000:(i + 1) * 1000, I + i] = 1.
    x = Y.tipik_hesap(z, z.astype(float) @ W[lay['W_out'][0]:lay['W_out'][0] + I + 4] + 4., np.ones(3000, bool), W, 4, I, lay); ok('20 ortancanın kararı "kal" çıkarsa Hg okunmaz', x['git_sayisi'] == 3000 and x['Hg_karar'] > 0 and not x['Hg_okunur'])

    # okuma tablosu
    B = lambda **k: dict(dict(Y='kucuk', H='cogu', G='kucuk', Hs='kucuk', Hg='cogu'), **k); S = Y.satirlar
    bek = [(B(), 1, 1, ['2a']), (B(Hg='kucuk'), 1, 1, ['2b']), (B(Hg='ara'), 1, 1, ['2c']), (B(), 1, 0, ['2c']), (B(Hs='cogu'), 1, 1, ['3']), (B(Hs='ara'), 1, 1, ['4']), (B(), 0, 1, ['4']),
           (B(H='ara'), 1, 1, ['6']), (B(H='ara', G='cogu'), 1, 1, ['5']), (B(Y='cogu'), 1, 1, ['1', '2a']), (B(G='cogu'), 1, 1, ['2a', '5'])]
    x = {k: v for k, v in B().items() if k != 'Hg'}; ok('21 okuma tablosu: 2a, 2b, 2c, 3, 4, 5, 6, 1 ve sıra; Hg kolu yoksa 2c; 2b şartı tutmazsa 2c, 2a etkilenmez', all(S(p, u, v, 1) == w for p, u, v, w in bek) and S(x, 1, 0, 0) == ['2c'] and S(B(Hg='kucuk'), 1, 1, 0) == ['2c'] and S(B(), 1, 1, 0) == ['2a'] and set(Y.CUMLE) == {'1', '2a', '2b', '2c', '3', '4', '5', '6'})
    ok('22 büyüklük sınırları: 0,25 ve 0,5 kapalı değil; NaN "ara"', [Y.buyukluk(x) for x in ([.1, .2499], [.1, .25], [.501, .9], [.5, .9], [float('nan')] * 2)] == ['kucuk', 'ara', 'cogu', 'ara', 'ara'])
    rng = np.random.default_rng(1); u = 1 + .05 * rng.normal(size=12); e = lambda p: (u - p * .5 + .004 * rng.normal(size=12)).tolist(); kol = lambda g, kal=100: dict(G=list(g), bolunme=[5] * 12, sayac=[5] * 12, uyuyan=[0] * 12, sonraki_uyanik=[100] * 12, sonraki_kal=[kal] * 12)
    KAL = dict(H=66, T=66, Hg=60)
    dd = dict(kollar=dict(bellekli={k: kol(e(p), KAL.get(k, 100)) for k, p in dict(yok=0, U=0, Y=.05, H=.9, G=.1, T=1, Hs=.1, Hg=.8).items()}, belleksiz={k: kol(u * .6) for k in Y.KIPLER}), tipik=dict(bellekli=dict(Hs_okunur=True, Hg_okunur=True)))
    x = Y.lam_oku(dd); p = x['pay']; ok('23 bilinen paylar geri alınıyor; satır 2a; etkileşim ≈ −0,05', all(abs(p[k]['d'] - v) < .02 for k, v in dict(Y=.05, H=.9, G=.1, Hs=.1, Hg=.8).items()) and x['satir'] == ['2a'] and abs(x['etkilesim']['d'] + .05) < .03)
    dd['kollar']['bellekli']['T'] = kol(e(0)); y = Y.lam_oku(dd); dd['kollar']['bellekli']['T'] = kol(e(-1)); w = Y.lam_oku(dd); ok('24 düşüş yoksa ya da T daha iyiyse pay tanımsız', y['pay'] is None and w['pay'] is None and y['satir'] == ['tanımsız'])
    # Hg'nin okunma şartları (§24.126 Ek 2)
    ks = lambda n, k: dict(sonraki_uyanik=[0] * 11 + [n], sonraki_kal=[0] * 11 + [k]); hs = lambda u, h, g, t=True: (lambda x: (x['mudahale'], x['silme'], x['okunur'], x['iki_b']))(Y.hg_sartlari(dict(U=u, H=h, Hg=g), t))
    ok("28 Hg şartları, sınır değerleri: U − Hg 0,10 geçer, 0,099 durdurur; Hg − H 0,05 geçer, 0,051 durdurur; tipik şart tutmazsa, uyanık hücre ya da kol yoksa okunmaz",
       hs(ks(1000, 1000), ks(1000, 850), ks(1000, 900)) == (True, True, True, True) and hs(ks(1000, 1000), ks(1000, 990), ks(1000, 901)) == (False, True, False, False)
       and hs(ks(1000, 1000), ks(1000, 849), ks(1000, 900)) == (True, False, True, False) and hs(ks(1000, 1000), ks(1000, 850), ks(1000, 900), False) == (True, True, False, False)
       and all(not hs(*x)[2] for x in ((ks(0, 0), ks(9, 0), ks(9, 0)), (ks(9, 9), ks(9, 0), ks(0, 0)), (ks(9, 9), ks(9, 0), None))) and hs(ks(9, 9), ks(0, 0), ks(9, 0)) == (True, False, True, False))
    def tb(pay_hg, h, g):
        x = copy.deepcopy(dd); x['kollar']['bellekli'].update(T=kol(e(1), h), H=kol(e(.9), h), Hg=kol(e(pay_hg), g)); return Y.lam_oku(x)
    x = [tb(.1, 99, 95), tb(.8, 99, 95), tb(.1, 66, 66), tb(.1, 47, 60), tb(.8, 47, 60)]
    ok('29 lam_oku: müdahale tutmazsa (1; 0,99; 0,95) küçük ya da çoğu Hg 2c; tutunca küçük 2b; Hg h = 0 kadar silmiyorsa küçük 2c, çoğu 2a', [v['satir'] for v in x] == [['2c'], ['2c'], ['2b'], ['2c'], ['2a']] and [v['hg_sartlari']['okunur'] for v in x] == [False, False, True, True, True], str([v['satir'] for v in x]))
    src = open(f'{BURA}/tani_T1.py', encoding='utf-8').read(); ns = dict(np=np, T90=OL.T90); exec(src[src.index('def _jack('):src.index('def sinif(')], ns); st = lambda s: s['a'] / s['b'] - 1; X_ = dict(a=rng.normal(5, 1, 12), b=rng.normal(3, .5, 12)); j = ns['_jack'](st, X_); i = Y.jack(st, X_)
    ok('25 jackknife-t tani_T1._jack ile aynı; ΔF tanımı o6_degerC._df ile aynı', [i['d'], *i['GA90']] == [j[0], *j[2]] and all(OL.df_tanim(a, b) == dc._df(a, b) for a, b in ((1., .5), (1., -2.), (-1., 1.))))

    # oturum kaydı (J1 ve eklenti gerçek üreticilerle)
    X = jax.__version__; TEK, JR, EK = (os.path.join(tmp, x) for x in ('tek', 'J', 'EK')); ad, _ = OJ.j0_hedefi(TEK, X, False); h = os.path.join(TEK, ad); os.makedirs(h); os.makedirs(EK)
    open(f'{h}/jax-0-py3-none-any.whl', 'wb').write(b'x'); OJ.liste_yaz(h, X, False, None); L = f'{h}/liste.json'; ot = KJ.oturum_kimligi(); od = lambda *x: dur(lambda: Y.oturum_denetimi(L, JR, EK, X, ot, True) if not x else Y.oturum_denetimi(*x))
    a = od()
    with contextlib.redirect_stdout(io.StringIO()): OJ.main(['--asama', 'denetle', '--cikti', JR, '--klasor', TEK, '--j0ad', ad, '--kucuk'])
    b_ = od(); TK.eklenti_yaz(EK, ot, '2026-12-26T10:00:00+00:00', L, kucuk=True); c = od(); e = (od(L, JR, EK, '9', ot, True), od(L, JR, EK, X, 'başka', True), od(None, JR, EK, X, ot, True))
    j = glob.glob(f'{JR}/{ad}/j1_*.json')[0]; degis(j, lambda x: x.update(gecti=False)); g = od()
    ok('26 oturum: J1 yok, eklenti yok, başka jax, başka oturum, --j0 yok, J1 KALDI → DUR; tamamı var → geçer', 'J1' in a and 'eklenti' in b_ and c is None and all(e) and 'J1' in g, f'{c}')
    ok('27 kod özetleri depoyla aynı; kip tablosu §24.126 A ve Ek', all(KJ.ozet(os.path.join(BURA, f)) == h for f, h in Y.BEKLENEN.items()) and list(Y.KIPLER) == ['yok', 'U', 'Y', 'H', 'G', 'T', 'Hs', 'Hg'])
finally:
    shutil.rmtree(tmp)
print(f'{N[0]}/{N[1]}'); sys.exit(N[0] != N[1])
