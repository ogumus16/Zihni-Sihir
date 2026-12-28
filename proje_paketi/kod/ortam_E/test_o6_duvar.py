"""o6_duvar.py sınamaları (§24.130, Ek–Ek 4; kayıt §24.133). python3 test_o6_duvar.py [--kapisiz]
CPU, küçük gölet, FMA'sız; el yazımı genomlar, sonuçlar veri değildir. Okuma sınamaları gerçek üreticinin yazdığı hücre biçimiyle, sayıları yerine konarak.
XLA kusuru CPU'da yok: kapının olumlu denetimi bellekteki taklitle (test_kapi_kisa.py ile aynı)."""
import contextlib, copy, io, json, math, os, re, shutil, sys, tempfile
os.environ.setdefault('XLA_FLAGS', '--xla_cpu_max_isa=SSE4_2')
import numpy as np
import o6_duvar as A, o6_istila as I, o6_degerC as dc, guc_duvar as GD, kapi_kisa as KK

N = [0, 0]; tmp = tempfile.mkdtemp(); J = lambda *y: json.load(open(os.path.join(*y))); JW = lambda d, *y: json.dump(d, open(os.path.join(*y), 'w'), default=float)


dunya0 = A.dunya; DN = {}


def dunya1(*a, **k):
    """Yalnızca sınamada: aynı dünya bir kez derlenir (işlevler aynı)."""
    if a or k: return dunya0(*a, **k)
    return DN.setdefault(0, None) or DN.__setitem__(0, dunya0()) or DN[0]


A.dunya = dunya1


def ok(ad, k, ek=''):
    N[0] += bool(k); N[1] += 1; print(f"[{'GEÇTİ' if k else 'KALDI'}] {ad}" + (f'  ({ek})' if ek else ''), flush=True)


def dur(f, *a, **k):
    """Döner: DUR iletisi ya da ''."""
    try: f(*a, **k)
    except A.Dur as e: return str(e)
    return ''


def main(*argv, **kw):
    t = io.StringIO()
    with contextlib.redirect_stdout(t): k = A.main(list(argv), **kw)
    return k, t.getvalue()


# ---- 1 kilitli sayılar (§24.130 Ek 3, Ek 4)
ok('1a plan 1200 denge/duvar, 2308 yeni; δ = ln 1,5; tetik, hedef, sınırlar; koşu sırası', sum(A.E_PLAN.values()) == 1200 and 2 * 1200 - 2 * (48 - A.YINELE) == 2308 and A.DELTA == math.log(1.5)
   and (A.TETIK, A.HEDEF, A.BIRIM_SINIRI, A.EN_COK_PARCA) == (0.24, 0.20, 45.0, 6) and A.SIRA == (4.0, 1.0, .25, 1 / 16, 1 / 256, 1 / 1024, 1 / 64) and A.AYAR['istila_adim'] == 2000 and A.AYAR['W'] == 1000)
ok('1b ayar, T2 × ‘kopya’nınkiyle aynı (süre dışında)', all(I.AYAR[k] == A.AYAR[k] for k in A.AYNI_AYAR))
r = [bool(dur(A.tohum_denetimi, *x)) for x in (('karar', 801, 2200), ('karar', 801, 2201), ('karar', 800, 1), ('hata', 3001, 2000), ('hata', 2001, 5), ('hata', 5000, 2), ('hata', 801, 2), ('kesif', 5001, 9999), ('kesif', 5000, 1), ('karar', 801, 0))]
ok('1c tohum aralıkları: uçlar geçer, aşan ve başka turunki durur', r == [False, True, True, False, True, True, True, False, True, True], str(r))

# ---- 2 küçük koşu, gerçek üretici: eski kol = o6_istila.py (sürüm 12), T2 × 'kopya'dan alma
q = I.params(4.0, True, 'kopya'); D = dc.duzen(q); g = os.path.join(tmp, 'es'); os.makedirs(g)
Gn, Gb = dc.kinezis(q, D, -4, -1, 1).tolist(), dc.ema(q, D, 0.5, 0.01, 20, -1, 1).tolist()
for L in A.SIRA: JW(dict(G_belleksiz_genom=Gn, G_ozgun_bellekli_genom=Gb, G_bellekli_genom=Gb), g, f'df_lam{L:g}.json')
t2 = os.path.join(tmp, 't2'); esk = dict(I.KUCUK)
with contextlib.redirect_stdout(io.StringIO()): I.main(['--asama', 'kos', '--nakil', 'kopya', '--girdi', g, '--cikti', t2, '--kucuk', '--lambdalar', '4', '--yerlesikler', 'belleksiz', '--E', '4'])
TD = A.T2K[4.0][0]; t2d = J(t2, TD); asil_plan, asil_olumlu = dict(A.E_PLAN), A.olumlu
c = os.path.join(tmp, 'c1'); kos = lambda c, *ek, **kw: main('--asama', 'kos', '--girdi', g, '--cikti', c, '--kucuk', *ek, **kw)
k, o = kos(c, '--lambdalar', '4', '--E', '5', '--t2kopya', t2); e, p = (J(c, 'karar', A.hucre_adi(4.0, w)) for w in A.DUVARLAR); ek = e['kosul']['eski_kol']
ok("2a eski kol, o6_istila.py sürüm 5'in (motor sürüm 12) sayımlarıyla aynı: ilk iki denge koşulur, 803–804 alınır, 805 yeni", ek['ayni'] is True and ek['fark'] == [] and [x['kaynak'] for x in e['dengeler']] == ['bu', 'bu', 'T2_kopya', 'T2_kopya', 'bu']
   and [x['tohum'] for x in e['dengeler']] == [801, 802, 803, 804, 805] and ek['ozet'] == A.ozet(os.path.join(t2, TD)), str(ek))
ok('2b alınan dengede takılı pay kaydı yok, seri istila_adim’da kesik; paralel kolda hepsi yeni', e['dengeler'][2]['sinanan']['seri']['takili'] is None and e['dengeler'][2]['sinanan']['seri']['adim'][-1] == A.KUCUK['istila_adim'] and p['kosul']['eski_kol'] is None and {x['kaynak'] for x in p['dengeler']} == {'bu'}
   and A.takili_pay(e['dengeler'], 'sinanan', 0, 100)[1] == 3)
topla = lambda d, a: sum(int(np.sum(x[kol]['seri'][a])) for x in d['dengeler'] if x['kaynak'] == 'bu' for kol in ('kontrol', 'sinanan'))
ok('2c paralelde takılı 0, çarpan > 0; eskide takılı = çarpan > 0; iki duvar ayrışıyor', topla(p, 'takili') == 0 < topla(p, 'carpan') and topla(e, 'takili') == topla(e, 'carpan') > 0 and e['dengeler'][0]['N_seri'] != p['dengeler'][0]['N_seri'], f"{topla(p, 'carpan')} {topla(e, 'takili')}")
ok('2d künyede ve dosya adında duvar, motor özeti; olumlu denetim kaydı; ekranda sonuç sayısı yok', all(d['kosul']['motor'] == dict(dosya=A.MOTOR, ozet=A.BEKLENEN[A.MOTOR], duvar=A.DUVARLAR[w]) for w, d in zip(A.DUVARLAR, (e, p)))
   and set(J(c, 'karar', A.OLUMLU)) == {'gecti', 'utc'} and not re.search(r'Δ|ΣS|\bD\b|GA90|takılı|sınıf', o) and k in (0, 4), o[-200:])
b = copy.deepcopy(t2d); b['dengeler'][1]['sinanan']['seri']['n'][3][1][0] += 1; t2b = os.path.join(tmp, 't2b'); os.makedirs(t2b); JW(b, t2b, TD); c = os.path.join(tmp, 'c2'); k, o = kos(c, '--lambdalar', '4', '--E', '3', '--t2kopya', t2b)
x = J(c, 'karar', A.hucre_adi(4.0, 'eski')); ok('2e tek bir sayım farklıysa kol baştan koşulur; DUR değil', k in (0, 4) and x['kosul']['eski_kol']['ayni'] is False and x['kosul']['eski_kol']['fark'] == ['802: sinanan.n'] and {y['kaynak'] for y in x['dengeler']} == {'bu'} and 'FARKLI' in o, str(x['kosul']['eski_kol']))
b = copy.deepcopy(t2d); b['dengeler'][0]['sinanan']['seri']['n'][5][0][0] += 1; JW(b, t2b, TD); ay = dict(A.KUCUK); gi = {f'df_lam4.json': A.ozet(os.path.join(g, 'df_lam4.json'))}
y = A.t2_oku(os.path.join(t2b, TD), None, gi, 4.0, ay, True)[0]; ok('2f istila_adim’dan sonraki fark (kullanılmayan adımlar) sayılmaz', A.sayim_farki(y[0], A.t2_oku(os.path.join(t2, TD), None, gi, 4.0, ay, True)[0][0]) == [])
r = {}
for ad, f in (('motor', lambda d: d['kosul']['kod'].update({'o6_jax_e.py': '0'})), ('nakil', lambda d: d['kosul'].update(nakil='sifir')), ('girdi', lambda d: d['kosul'].update(girdi={})), ('m', lambda d: d['kosul']['ayar'].update(m=9)), ('lam', lambda d: d['kosul'].update(lam=1.0))):
    b = copy.deepcopy(t2d); f(b); JW(b, t2b, TD); r[ad] = f"['{ad}']" in dur(A.t2_oku, os.path.join(t2b, TD), None, gi, 4.0, ay, True)
ok('2g başka motor, nakil, girdi, ayar ya da λ ile ölçülmüş dosya DUR', all(r.values()), str(r))
ok('2h ana koşuda dosya özeti §24.131 C0’daki olmalı; dosya yoksa DUR', 'beklenen 7eaa' in dur(A.t2_oku, os.path.join(t2, TD), A.T2K[4.0][1], gi, 4.0, ay, False) and 'dosyası yok' in dur(A.t2_oku, os.path.join(tmp, 'yok'), None, gi, 4.0, ay, True))

# ---- 3 sürdürme, bütün sıra, uzatma
A.E_PLAN = {L: 2 for L in asil_plan}; A.E_PLAN[4.0] = 3; A.olumlu = lambda r: True; asil_blok, asil_tetik = A.BLOK, A.TETIK; c = os.path.join(tmp, 'c3')
class Kop(BaseException): pass
asil = A.denge_kos; say = [0]
def kopan(*a_):
    say[0] += 1
    if say[0] == 5: raise Kop()
    return asil(*a_)
A.denge_kos = kopan
try: kos(c)
except Kop: pass
A.denge_kos = asil; ls = sorted(os.listdir(os.path.join(c, 'karar')))
ok('3a kopan oturum: yarım hücre kayıt noktasında, klasör kapanmaz', ls == ['duvar_lam4_eski.json', 'duvar_lam4_paralel.parca.json'], str(ls))
A.TETIK = 0.0; asil_plani = A.uzatma_plani
def plan(klasor, a_):                                                     # gerçek plan yazılır; sınamada yalnızca λ = 1 uzatılır
    y = os.path.join(klasor, A.UZATMA); ilk = not os.path.exists(y); pl = asil_plani(klasor, a_)
    if ilk:
        gercek.extend(copy.deepcopy(pl))
        for x in pl: x.update(ek=3 if x['lam'] == 1.0 else 0); x['hedef'] = x['E'] + x['ek']
        JW(dict(plan=pl), y)
    return pl
gercek = []; A.uzatma_plani = plan; A.BLOK = 2; sira = []; asil_h = A.hucre
def h_(D_, lam, E, *a_, **k_): sira.append((lam, D_.duvar, E)); return asil_h(D_, lam, E, *a_, **k_)
A.hucre = h_; k, o = kos(c); A.hucre = asil_h; d = {(L, w): J(c, 'karar', A.hucre_adi(L, w)) for L in A.SIRA for w in A.DUVARLAR}
ok('3b sürdürülen koşu bütün hücreleri bitirir; sıra 4 → … → 1/64, her λ’da eski sonra paralel; yarım kalan hücre baştan koşulmaz', k == 0 and [x[:2] for x in sira[:14]] == [(L, w) for L in A.SIRA for w in A.DUVARLAR] and len(d[4.0, 'paralel']['kosul']['surdurme']) == 1
   and d[4.0, 'paralel']['kosul']['surdurme'][0]['ilk_denge'] == 1, o[-300:] if k else '')
c0 = os.path.join(tmp, 'c3k'); A.uzatma_plani = asil_plani; A.TETIK = 9.0; kos(c0, '--lambdalar', '4'); x = J(c0, 'karar', A.hucre_adi(4.0, 'paralel')); ok('3c kesilip sürdürülen hücre kesintisizle aynı', x['dengeler'] == d[4.0, 'paralel']['dengeler'])
ok('3d uzatma bloklar hâlinde, iki duvara aynı sayıda, yalnızca plandaki λ’da; tohumlar 801’den kesintisiz', sira[14:] == [(1.0, 'eski', 4), (1.0, 'paralel', 4), (1.0, 'eski', 5), (1.0, 'paralel', 5)] and all(len(d[1.0, w]['dengeler']) == 5 and d[1.0, w]['dengeler'][-1]['tohum'] == 805 for w in A.DUVARLAR) and len(d[.25, 'eski']['dengeler']) == 2, str(sira[14:]))
ok('3e plan λ = 4’ü içermez; ekrana yalnızca genişlik ve sayı', sorted(x['lam'] for x in gercek) == sorted(asil_plan)[:6] and len(re.findall('uzatma λ', o)) == 6 and not re.search(r'Δ|ΣS|\bD\b|GA90', o))
P = J(c, A.PARCALAR); k, o = kos(c); ok('3f biten koşu yeniden çağrılınca ölçmez, parça açmaz (ikinci uzatma yok)', k == 0 and 'tamam' in o and len(J(c, A.PARCALAR)) == len(P) == 2 and [x['denge'] for x in P] == [4, 2 + 24 + 6], f"{[x['denge'] for x in P]}")
A.BLOK, A.TETIK, A.uzatma_plani = asil_blok, asil_tetik, asil_plani
k, o = main('--asama', 'oku', '--cikti', c, '--kucuk'); z = J(c, 'karar', A.OKUMA) if k == 0 else {}
ok('3g okuma uçtan uca: gerçek üreticinin dosyalarıyla tablo, eğilim, betimsel yazılır', k == 0 and len(z['tablo']) == 7 and z['satir'] in ('2', '3', '4') and 'GA90' in z['egilim'] and z['betimsel']['4']['eski']['takili']['bellekli istilacı']['denge'] == 3, o[-400:] if k else z['satir'])
k, o = kos(c, '--tur', 'hata', '--lambdalar', '1', '--E', '1'); hk = [x for x in os.listdir(c) if x.startswith('hata_3001_')]; ok('3h hata arama ayrı klasörde, 3001’den; ortak bütçeye yazılır; okunmaz', k == 0 and len(hk) == 1 and J(c, hk[0], A.hucre_adi(1.0, 'eski'))['dengeler'][0]['tohum'] == 3001
   and J(c, A.PARCALAR)[-1]['tur'] == 'hata' and "tur 'hata'" in dur(A.hucre_oku, os.path.join(c, hk[0], A.hucre_adi(1.0, 'eski')), 'karar') and not re.search(r'olumlu|uzatma', o), o[-200:])
r = [main('--asama', 'kos', '--girdi', g, '--cikti', os.path.join(tmp, 'x'), '--kucuk', *x) for x in (('--tur', 'hata', '--lambdalar', '1', '--E', '1', '--ilk_tohum', '900'), ('--tur', 'kesif', '--lambdalar', '1', '--E', '1'), ('--tur', 'hata'), ('--lambdalar', '3'))]
ok('3i başka turun tohumu, okumadan önce keşif, eksik --E ve kanonik olmayan λ DUR; klasör açılmaz', [x[0] for x in r] == [2] * 4 and not os.path.exists(os.path.join(tmp, 'x')), str([x[1][:70] for x in r]))
A.E_PLAN, A.olumlu = asil_plan, asil_olumlu
A.E_PLAN = {L: 1 for L in asil_plan}; A.olumlu = lambda r: False; c4 = os.path.join(tmp, 'c4'); k, o = kos(c4); n = len(J(c4, A.PARCALAR)); k2, o2 = kos(c4)
ok('3j olumlu denetim geçmezse öbür λ’lar koşulmaz (çıkış 4); yeniden çağrı ölçmez', k == k2 == 4 and 'GEÇMEDİ' in o and sorted(x for x in os.listdir(os.path.join(c4, 'karar')) if x.startswith('duvar')) == ['duvar_lam4_eski.json', 'duvar_lam4_paralel.json'] and len(J(c4, A.PARCALAR)) == n == 1)
A.E_PLAN, A.olumlu = asil_plan, asil_olumlu

# ---- 4 bütünlük (gerçek hücre dosyaları bozularak)
y = lambda w='eski', L=4.0, k_='karar': os.path.join(c, k_, A.hucre_adi(L, w)); e, p = J(y()), J(y('paralel'))
def boz(d, f): d = copy.deepcopy(d); f(d); return d
top0 = lambda d: [x['sinanan']['seri'].update(takili=np.zeros_like(x['sinanan']['seri']['takili']).tolist()) for x in d['dengeler'] if x['sinanan']['seri']['takili']]
ok('4a paralelde tek takılı birey-adım ve eskide λ = 4’te takılı 0 hata; gerçek dosyalar geçer; başka λ’da takılı 0 hata değil', A.denetim(p['dengeler'], 4.0, 'paralel', ay) == [] == A.denetim(e['dengeler'], 4.0, 'eski', ay)
   and len(A.denetim(boz(p, lambda d: d['dengeler'][0]['kontrol']['seri']['takili'][1].__setitem__(1, 1))['dengeler'], 4.0, 'paralel', ay)) == 1 and len(A.denetim(boz(e, top0)['dengeler'], 4.0, 'eski', ay)) == 1 and A.denetim(boz(e, top0)['dengeler'], 1.0, 'eski', ay) == [])
r = {}; kl = os.path.join(tmp, 'boz')
for ad, f, im in (('duvar değişmiş', lambda d: d['kosul'].update(duvar='eski'), 'uyuşmuyor'), ('motor duvarı', lambda d: d['kosul']['motor'].update(duvar=None), 'uyuşmuyor'), ('duvar alanı yok', lambda d: d['kosul'].pop('duvar'), 'zorunlu alan'), ('motor özeti', lambda d: d['kosul']['motor'].update(ozet='0' * 16), 'uyuşmuyor'),
                  ('kod', lambda d: d['kosul']['kod'].update({'o6_istila.py': '0'}), 'kod özeti'), ('ayar', lambda d: d['kosul']['ayar'].update(m=9), 'ayar'), ('ortam', lambda d: d['kosul']['ortam'].update(jax='9'), 'ortam'), ('girdi', lambda d: d['kosul'].update(girdi={}), 'girdisi'),
                  ('denetim', lambda d: d['denetim'].append('x'), 'denetim'), ('oran', lambda d: d['kopya_orani'].update(karar='DUR'), 'kopya oranı'), ('tur', lambda d: d['kosul'].update(tur='hata'), 'tur'), ('tohum', lambda d: d['dengeler'].pop(0), 'sıralı değil')):
    shutil.rmtree(kl, ignore_errors=True); shutil.copytree(os.path.join(c, 'karar'), kl); JW(boz(p, f), kl, A.hucre_adi(4.0, 'paralel')); r[ad] = im in dur(A.butunluk, kl, True)
ok('4b okuma: duvar, motor, kod, ayar, ortam, girdi, denetim, oran, tur ya da tohum tutmazsa DUR (12 hâl)', all(r.values()) and len(r) == 12, str([a_ for a_ in r if not r[a_]]))
shutil.rmtree(kl); shutil.copytree(os.path.join(c, 'karar'), kl); ok('4c bozulmamış kopya geçer; DUR kaydı ya da GECERSIZ_ dosya varsa okunmaz', len(A.butunluk(kl, True)) == 7 and (JW({}, kl, A.DURLAR), 'okunmaz' in dur(A.butunluk, kl, True))[1] and (os.remove(os.path.join(kl, A.DURLAR)), JW({}, kl, 'GECERSIZ_x.json'), 'okunmaz' in dur(A.butunluk, kl, True))[2])
os.remove(os.path.join(kl, 'GECERSIZ_x.json')); ok('4d ana okumada (kucuk değil) küçük dosya, eksik denge ve kapı kaydı yokluğu DUR', 'kucuk' in dur(A.butunluk, kl, False))
b = J(kl, A.OLUMLU); JW(dict(b, gecti=not A.olumlu(A.lam_oku(4.0, e, p, 100)[0])), kl, A.OLUMLU); shutil.copytree(kl, os.path.join(tmp, 'ol', 'karar')); k, o = main('--asama', 'oku', '--cikti', os.path.join(tmp, 'ol'), '--kucuk'); ok('4e olumlu denetim kaydı yeniden hesapla uyuşmuyorsa DUR', k == 2 and 'uyuşmuyor' in o, o[:120])
yk = os.path.join(tmp, 'yan'); os.makedirs(os.path.join(yk, 'karar')); JW({}, yk, 'karar', 'istila_s5_lam4_belleksiz.json'); k, o = kos(yk, '--lambdalar', '4', '--E', '1'); ok('4f klasörde tanınmayan dosya varsa DUR, açılmaz', k == 2 and 'tanınmayan' in o)

# 4g–4h ana koşunun okuma yolu: tam plan (2400 denge), sahte sayılar, gerçek künye biçimi
tk = os.path.join(tmp, 'tam', 'karar'); os.makedirs(tk); kod_ = A.kod_ozetleri(); rg = np.random.default_rng(5); AD = list(range(100, 2001, 100))
def tam_h(L, w, d_=-1.0):
    def sr(m, tkl): x = rg.poisson(m, (20, 8, 1)); return dict(seri=dict(adim=AD, n=np.concatenate([x, x * 0 + 400], 2).tolist(), **{q_: [[v, v]] * 20 if tkl else None for q_, v in (('takili', 5 if w == 'eski' else 0), ('carpan', 5), ('uyanik', 100))}))
    dl = []
    for i in range(asil_plan[L]):
        k_ = not (w == 'eski' and L in A.T2K and 2 <= i < 48); dl.append(dict(tohum=801 + i, N_ort=400.0, disarida=None, kaynak='bu' if k_ else 'T2_kopya', kontrol=sr(10, k_), sinanan=sr(10 * math.exp(d_), k_)))
    ks_ = dict(e['kosul'], duvar=w, motor=dict(dosya=A.MOTOR, ozet=kod_[A.MOTOR], duvar=A.DUVARLAR[w]), lam=L, lam_dizge=A.et(L), kucuk=False, E=len(dl), ayar=json.loads(json.dumps(A.AYAR)), kod=kod_, girdi={'x': str(L)})
    JW(dict(kosul=ks_, dengeler=dl, kopya_orani=dict(oran=1.0, karar='gecti'), denetim=[]), tk, A.hucre_adi(L, w))
for L in A.SIRA: [tam_h(L, w, -3.0 if (L, w) == (4.0, 'paralel') else -1.0) for w in A.DUVARLAR]
JW(dict(karar='gecti', duvar=dict.fromkeys(A.DUVARLAR), kod=kod_), tk, A.KAPI_KAYDI); JW(dict(gecti=True), tk, A.OLUMLU); pk = dict(tur='karar', klasor='karar', sure_s=1.0, denge=2308, ortam={}, oturum=dict(j0=dict(kimlik='a')), baslama_utc='x'); JW([pk], tmp, 'tam', A.PARCALAR)
k, o = main('--asama', 'oku', '--cikti', os.path.join(tmp, 'tam')); z = J(tk, A.OKUMA) if k == 0 else {}
ok('4g tam planlı ana okuma geçer: yalnızca λ = 4’te fark → satır 2; takılı payın denge sayısı λ = 4’te 2, 1/256’da 26 (Ek 4 (b))', k == 0 and z['satir'] == '2' and z['tablo']['4']['sinif'] == 'var' and [z['betimsel'][l]['eski']['takili']['bellekli istilacı']['denge'] for l in ('4', '0.00390625', '1')] == [2, 26, 240], o[-300:] if k else o.splitlines()[-4][:120])
r = {}
def dn(ad, f, im):
    f(); r[ad] = im in dur(A.butunluk, tk, False)
s_ = lambda y_: open(y_).read(); w4 = os.path.join(tk, A.hucre_adi(4.0, 'eski')); es_ = {y_: s_(y_) for y_ in (w4, os.path.join(tk, A.KAPI_KAYDI), os.path.join(tmp, 'tam', A.PARCALAR))}
geri = lambda: [open(y_, 'w').write(v) for y_, v in es_.items()]
def eks(): d = J(w4); d['dengeler'] = d['dengeler'][:47]; JW(d, w4)
def tk0(): d = J(w4); [x['sinanan']['seri'].update(takili=[[0, 0]] * 20) for x in d['dengeler'][:2]]; JW(d, w4)
dn('eksik denge', eks, '47 denge < plan 48'); geri(); dn('λ = 4 takılı 0', tk0, 'takılı payı'); geri(); dn('kapı tek duvarda', lambda: JW(dict(karar='gecti', duvar=dict(eski=1), kod=kod_), tk, A.KAPI_KAYDI), 'iki duvarda'); geri()
dn('kapı kaydı yok', lambda: os.remove(os.path.join(tk, A.KAPI_KAYDI)), 'iki duvarda'); geri(); dn('J4 kaydı olmayan parça', lambda: JW([pk, dict(pk, oturum=None)], tmp, 'tam', A.PARCALAR), 'J4'); geri(); dn('başka J0', lambda: JW([pk, dict(pk, oturum=dict(j0=dict(kimlik='b')))], tmp, 'tam', A.PARCALAR), 'J4'); geri()
ok('4h aynı klasörde eksik denge, takılı 0, tek duvarlı ya da yok kapı, J4 kaydı olmayan ya da başka J0’lı parça DUR; geri konunca geçer', all(r.values()) and len(A.butunluk(tk, False)) == 7, str(r))

# ---- 5 DUR, çökme, yineleme, bütçe
def coken(x):
    def f(*a_):
        raise x
    return f
ck = lambda ad: os.path.join(tmp, ad); r = {}
A.denge_kos = coken(OSError('Drive')); cc = ck('d1')
try: kos(cc, '--lambdalar', '1', '--E', '1'); r['çökme'] = 0
except OSError: r['çökme'] = J(cc, 'karar', A.DURLAR)['yinelenebilir'] is True
A.denge_kos = asil; k, o = kos(cc, '--lambdalar', '1', '--E', '1'); r['kapalı'] = k == 2 and 'kapalı' in o and '--yineleme' in o
A.denge_kos = coken(A.Dur('neden')); k, o = kos(cc, '--lambdalar', '1', '--E', '1', '--yineleme'); r['yineleme çöktü'] = k == 2 and J(cc, 'karar_2', A.DURLAR)['yinelenebilir'] is False
A.denge_kos = asil; k, o = kos(cc, '--lambdalar', '1', '--E', '1', '--yineleme'); r['üçüncü yok'] = k == 2 and 'karar kullanıcının' in o; k, o = kos(ck('d2'), '--lambdalar', '1', '--E', '1', '--yineleme'); r['DUR yokken yineleme'] = k == 2 and 'yinelenebilir bir DUR' in o
ok('5a çöken ya da DUR olan klasör kapanır; tek yineleme karar_2’de; üçüncü yok; DUR yokken yineleme yok', all(r.values()), str(r))
cc = ck('d3'); A.denge_kos = coken(OSError('x'))
try: kos(cc, '--lambdalar', '1', '--E', '1')
except OSError: pass
A.denge_kos = asil; P = J(cc, A.PARCALAR); P[0].update(sure_s=20 * 3600, denge=1800); JW(P, cc, A.PARCALAR); k, o = kos(cc, '--lambdalar', '1', '--E', '1', '--yineleme'); k2, _ = kos(cc, '--lambdalar', '1', '--E', '1', '--yineleme', '--onay_butce')
ok('5b yinelemenin kestirimi kalan bütçeyi aşıyorsa önce kullanıcıya sorulur; onayla başlar', k == 2 and 'kullanıcıya sorulur' in o and k2 == 0, o[:160])
cc = ck('d4'); os.makedirs(cc); P0 = dict(tur='karar', klasor='karar', sure_s=1.0, denge=1, ortam={}, oturum=None, baslama_utc='x'); r = {}
JW([P0] * 6, cc, A.PARCALAR); r['7. karar parçası'] = kos(cc, '--lambdalar', '1', '--E', '1')[0]; r['hata turu parça saymaz'] = kos(cc, '--tur', 'hata', '--lambdalar', '1', '--E', '1')[0]
JW([dict(P0, tur='hata', sure_s=45 / 1.32 * 3600 + 1)], cc, A.PARCALAR); r['45 birim (üç turun toplamı)'] = kos(cc, '--lambdalar', '1', '--E', '1')[0]
JW([{'tur': 'karar'}], cc, A.PARCALAR); r['eksik alan'] = kos(cc, '--lambdalar', '1', '--E', '1')[0]; ok('5c parça sınırı (6, yalnızca karar) ve 45 birim (ortak) → çıkış 3; bozuk kayıt DUR', list(r.values()) == [3, 0, 3, 2], str(r))
cc = ck('d5'); os.makedirs(cc); JW([dict(P0, sure_s=45 / 1.32 * 3600 - 1)], cc, A.PARCALAR); k, o = kos(cc, '--lambdalar', '1', '--E', '3'); x = [f for f in os.listdir(os.path.join(cc, 'karar'))]
ok('5d sınır koşu sırasında dolunca yeni denge başlamaz; kayıt noktası kalır, klasör kapanmaz', k == 3 and x == ['duvar_lam1_eski.parca.json'] and len(J(cc, 'karar', x[0])['dengeler']) == 1, str(x))
asil_w = A.dunya; W1 = A.dunya()['eski'].I; asil_or = W1.kopya_orani
def w_(*a_, **k_):
    W_ = asil_w(*a_, **k_); W_['eski'].I.kopya_orani = lambda d_, E_: dict(oran=1.02, sd=0, denge=2, sinir=.01, karar='DUR'); return W_
A.dunya = w_; asil_kapi = A.kapi; A.kapi = lambda *a_: None; cc = ck('d6'); k, o = kos(cc, '--lambdalar', '1', '--E', '1', '--kapili'); A.dunya, A.kapi, W1.kopya_orani = asil_w, asil_kapi, asil_or; k2, o2 = kos(cc, '--lambdalar', '1', '--E', '1', '--yineleme')
ok('5e kopya oranı DUR: sonuçlar GECERSIZ_ adıyla ayrılır; yineleme yok', k == 2 and 'GECERSIZ_duvar_lam1_eski.json' in os.listdir(os.path.join(cc, 'karar')) and k2 == 2 and 'yinelenebilir bir DUR' in o2, o[-160:])
k, o = main('--hiz', '--girdi', g, '--kucuk'); ok('5f --hiz planı ve birimi yazar', k == 0 and "'eski': 1108, 'paralel': 1200" in o and 'birim' in o, o[-150:])

asil_y, ya = A.yaz, []; A.yaz = lambda y_, d_: (ya.append(len(d_['dengeler'])) if y_.endswith('.parca.json') else None, asil_y(y_, d_)); sh = json.dumps(J(y(L=1.0))['dengeler'][0]); say = [0]
def hizli(D_, q_, gen_, t_, a_): return dict(json.loads(sh), tohum=t_)
A.denge_kos = hizli; cc = ck('d7'); k, o = kos(cc, '--lambdalar', '1', '--E', '200'); A.denge_kos, A.yaz = asil, asil_y; ya = ya[:ya.index(max(ya)) + 1]
ok('5g kayıt noktası: 96’ya kadar her denge, sonra en çok 200 // 48 = 4’te bir; hücre tam yazılır', k == 0 and ya[:96] == list(range(1, 97)) and max(np.diff(ya)) <= 4 and len(ya) < 160 and len(J(cc, 'karar', A.hucre_adi(1.0, 'eski'))['dengeler']) == 200, f'{len(ya)} yazım, son {ya[-3:]}')

# ---- 6 ölçü, sınıflar, tablo (sahte sayılar, gerçek biçim)
def hc(S, K, adim=(500, 1000, 2000), tk=None):
    """Denge başına toplam S ve K veren hücre."""
    sr = lambda v: dict(seri=dict(adim=list(adim), n=[[[int(v), 9]]] * len(adim), takili=tk, uyanik=tk, carpan=tk))
    return dict(dengeler=[dict(tohum=801 + i, N_ort=400.0, disarida=None if a_ is not None else 'x', **({} if a_ is None else dict(sinanan=sr(a_), kontrol=sr(b_)))) for i, (a_, b_) in enumerate(zip(S, K))])


def cift(d_e, d_p, n=60, K=80, g_=6, t=0):
    rg = np.random.default_rng([t, 1]); f = lambda d: (rg.poisson(K * math.exp(d) * rg.gamma(g_, 1 / g_, n)), rg.poisson(K * rg.gamma(g_ * 4, 1 / g_ / 4, n))); return hc(*f(d_e)), hc(*f(d_p))


x = A.lam_oku(1.0, hc([0, 0, 0], [80, 80, 80]), hc([40, 40, 40], [80, 80, 80]), 1000)[0]; ok('6a ΣS = 0 yerine 0,5 (nokta ve çekiliş); D ve sınıf verilir, "en az" işaretlenir', abs(x['eski']['Delta'] - math.log(.5 / 240)) < 1e-12 and x['eski']['GA90'] == [x['eski']['Delta']] * 2 and x['sinif'] == 'var' and x['en_az'] == ['eski'], str(x['D']))
x, z = A.lam_oku(1.0, hc([5, 5], [80, 0]), hc([5, 5], [80, 80]), 1000); ok('6b ΣK = 0 olan çekiliş varsa ya da ΣK = 0 ise "ayırt edilemedi", nedeni yazılı; çekiliş eğilime girmez', x['sinif'] == 'ayırt edilemedi' and x['neden'] == ['eski: ΣK = 0'] and z is None)
x = A.lam_oku(1.0, hc([5] * 9 + [None], [80] * 10), hc([5] * 10, [80] * 10), 1000)[0]; y2 = A.lam_oku(1.0, hc([5] * 8 + [None] * 2, [80] * 10), hc([5] * 10, [80] * 10), 1000)[0]
ok('6c dışarıda kalan denge = E/10 geçer, üstü "ayırt edilemedi"', x['sinif'] == 'yok' and x['eski']['disarida'] == 1 and y2['sinif'] == 'ayırt edilemedi')
a_, b_ = cift(-1.0, -1.3); x, z = A.lam_oku(1.0, a_, b_, 1000); P_ = lambda d: np.stack(A.toplamlar(d, 1000)[::-1], 1); nk = GD.araliklar(P_(a_), P_(b_), 1000, np.random.default_rng(1), 10000)
ok('6d D ve GA90, güç hesabının (guc_duvar.py) ölçüsüyle: nokta aynı, genişlik ≤ %6 farklı', abs(nk[0] - x['D']) < 1e-12 and abs((nk[1][1] - nk[1][0]) / 2 / x['yari_genislik'] - 1) < .06, f"{x['D']:.3f} {x['yari_genislik']:.3f}")
ok('6e W = 500’de 1000 adıma ölçeklenir; iki duvarda aynı sayıda denge kullanılır', abs(A.lam_oku(1.0, a_, b_, 500)[0]['D'] - 2 * x['D']) < 1e-12 and A.lam_oku(1.0, dict(dengeler=a_['dengeler'][:50]), b_, 1000)[0]['denge'] == 50)
d_ = A.DELTA; S_ = lambda *v: A.sinif(*v); az = (-.9, -.5)
ok('6f sınıf sınırları: [−δ; δ] tam sınırda "yok", 0’ı dışlasa da "yok"; aşınca Bonferroni 0’ı dışlıyorsa "var", dışlamıyorsa "ayırt edilemedi"; işaret en önce; nan', [S_(az, az, (-d_, d_), (-1, 1)), S_(az, az, (.1, .3), (.05, .4)), S_(az, az, (.1, d_ + 1e-9), (.05, .5)), S_(az, az, (.1, .6), (-.01, .7)),
   S_((-.3, -.1), (.1, .3), (.1, .4), (0, .5)), S_((-.3, -.1), (-.1, .3), (.1, .4), (0, .5)), S_(az, az, (np.nan, 1), (1, 2))] == ['yok', 'yok', 'var', 'ayırt edilemedi', 'var (işaret)', 'yok', 'ayırt edilemedi'])
kay = lambda s, D=-2.0, e_=(-.9, -.5), p_=(-.9, -.5): dict(sinif=s, D=D, eski=dict(GA90=list(e_)), paralel=dict(GA90=list(p_))); L6 = sorted(asil_plan)[:6]
def tb(alti=None, dort=kay('var'), eg='yok', **deg):
    r_ = {4.0: dort} | {L: kay(alti or 'yok') for L in L6}; [r_.update({L: v}) if v else r_.pop(L) for L, v in deg.get('ic', {}).items()]; return A.tablo_f(r_, dict(sinif=eg))
ok('6g F: 1 (var değil), 1a (var ama D > 0; işaret de var sayılır), 2, 3 (bir "var"; işaret; yalnızca eğilim), 4 (ayırt edilemedi; eğilim)', [tb(dort=kay('yok'))[0], tb(dort=kay('ayırt edilemedi'))[0], tb(dort=kay('var', .5))[0], tb(dort=kay('var (işaret)'))[0], tb()[0], tb(ic={.25: kay('var')})[0],
   tb(ic={1.0: kay('var (işaret)')})[0], tb(eg='var')[0], tb(ic={1 / 64: kay('ayırt edilemedi')})[0], tb(eg='ayırt edilemedi')[0]] == ['1', '1', '1a', '2', '2', '3', '3', '3', '4', '4'])
ok('6h 5. satır: eksik λ "ayırt edilemedi" sayılır; kalanlarda "var" varsa 3, yoksa 4; λ = 4 yoksa DUR', tb(ic={1 / 64: None}, eg='okunmadı')[:2] == ('4', ['0.015625']) and tb(ic={1 / 64: None, 1.0: kay('var')}, eg='okunmadı')[0] == '3' and 'λ = 4 yok' in dur(A.tablo_f, {1.0: kay('yok')}, dict(sinif='yok')))
sf = kay('yok', 0, (-.2, .1), (-.3, -.1)); ok('6i λ = 1’in ek cümlesi yalnızca 2 ve 4’te, iki Δ aynı işarette 0’ı dışlamıyorsa', tb(ic={1.0: sf})[2] == [A.LAM1] == tb(ic={1.0: sf, .25: kay('ayırt edilemedi')})[2] and tb()[2] == [] and tb(ic={1.0: sf, .25: kay('var')})[2] == []
   and tb(ic={1.0: kay('yok', 0, (-.3, -.1), (.1, .2))})[2] == [A.LAM1])
rg = np.random.default_rng(3); eg_ = lambda egim, sd=.02, bos=None: A.egilim({L: None if L == bos else egim * i + rg.normal(0, sd, 4000) for i, L in enumerate(L6)}, {L: egim * i for i, L in enumerate(L6)})
z = eg_(.05); X6 = np.arange(6.); nk = 5 * np.polyfit(X6, [.3, -.1, .2, .5, -.4, .1], 1)[0]; y6 = A.egilim({L: np.zeros(9) for L in L6}, dict(zip(L6, [.3, -.1, .2, .5, -.4, .1])))['degisim']
ok('6j eğilim: 5 × ağırlıksız eğim (polyfit ile aynı); küçük değişim "yok", büyüğü "var", geniş aralık "ayırt edilemedi", eksik λ "okunmadı"', abs(y6 - nk) < 1e-12 and abs(z['degisim'] - .25) < 1e-9 and [z['sinif'], eg_(.2)['sinif'], eg_(0, 1.)['sinif'], eg_(0, .1, 1 / 64)['sinif']] == ['yok', 'var', 'ayırt edilemedi', 'okunmadı'])
ok('6k dışlanan en büyük etki, oran olarak', abs(A.lam_oku(1.0, a_, b_, 1000)[0]['dislanan_oran'] - math.exp(max(map(abs, x['GA90'])))) < 1e-12)
# uzatma planı: gerçek işlev, sahte genişlikler
asil_l, asil_o = A.lam_oku, A.hucre_oku; gn = {1 / 1024: .24, 1 / 256: .2401, 1 / 64: .30, 1 / 16: .1, 1 / 4: float('nan'), 1.0: 5.0}; A.hucre_oku = lambda y_, t_=None: None
A.lam_oku = lambda L, *z_: (dict(denge=asil_plan[L], yari_genislik=gn[L], neden=['x'] if L == 1 / 16 else []), None); u = ck('uz'); os.makedirs(u); pl = {x_['lam']: x_ for x_ in A.uzatma_plani(u, dict(W=1000))}; s1 = [x_['ek'] for x_ in A.uzatma_plani(u, dict(W=1000))]; gn[1 / 1024] = 9.0; s2 = [x_['ek'] for x_ in A.uzatma_plani(u, dict(W=1000))]; A.lam_oku, A.hucre_oku = asil_l, asil_o
ok('6l uzatma: 0,24 tetiklemez, üstü tetikler; E·(g/0,20)² yukarı yuvarlanır; tohum sınırında (3000) kesilir; nan ve dışlanan λ uzatılmaz; ucuzdan pahalıya; bir kez yazılır', pl[1 / 1024]['ek'] == 0 and pl[1 / 256]['ek'] == math.ceil(72 * (.2401 / .2) ** 2) - 72 and pl[1 / 64]['ek'] == 1188 - 528 and pl[1.0]['hedef'] == 2200 and pl[1 / 16]['ek'] == pl[1 / 4]['ek'] == 0
   and s1 == sorted(s1) == s2, str({k_: v['ek'] for k_, v in pl.items()}))
# benzetim: kuralın davranışı
kn = {ad: [asil_l(1.0, *cift(-1.0, -1.0 + d0, t=t_), 1000)[0]['sinif'] for t_ in range(40)] for ad, d0 in (('yok', 0), ('var', -.8), ('işaret', 1.6))}; f_ = lambda ad, *s: np.mean([x_ in s for x_ in kn[ad]])
ok('6m benzetim (60 denge): etki yokken "yok" ≥ 0,9; −0,8’de "var" ≥ 0,9; işaret değişiminde "var (işaret)" ≥ 0,9', f_('yok', 'yok') >= .9 and f_('var', 'var') >= .9 and f_('işaret', 'var (işaret)') >= .9, f"{f_('yok', 'yok'):.2f} {f_('var', 'var'):.2f} {f_('işaret', 'var (işaret)'):.2f}")

# ---- 7 kapı, iki duvarda (gerçek ölçüm, taklit kusurla)
if '--kapisiz' not in sys.argv:
    W = A.dunya(); kod = A.kod_ozetleri(); A.temizle(W)
    class Pr:
        def isle(self, d_=1): pass
    kc = ck('k1'); os.makedirs(kc)
    with contextlib.redirect_stdout(io.StringIO()): h = dur(A.kapi, W, kc, kod, {}, True, Pr(), True)
    z = J(kc, A.KAPI_KAYDI); m = {w: z['olcum'][w]['4'] for w in A.DUVARLAR}
    ok('7a doğru motor iki duvarda da kapıdan geçer; sürüm 11’in taklit kusuru ve bedel +%0,1 iki duvarda da görülür', h == '' and z['karar'] == 'gecti' and set(z['duvar']) == set(A.DUVARLAR) and all(v['kisa']['v11'] >= KK.KISA_GUC and v['bir']['v11'] >= KK.BIR_GUC and v['bir']['bedel'] >= KK.BIR_GUC for v in m.values()),
       h or str({w: (v['kisa']['uyumsuz'], v['kisa']['v11'], v['bir']['uyumsuz'], v['bir']['v11'], v['bir']['bedel']) for w, v in m.items()}))
    n_ = len(W['eski'].fonksiyonlar.onbellek); A.temizle(W); ok('7a2 temizle(): derlenmiş işlevler bırakılır', n_ > 0 and not W['eski'].fonksiyonlar.onbellek)
    asil_olc = KK.olc; KK.olc = lambda *a_, **k_: 1 / 0; ok('7b geçmiş kapı yinelenmez; başka kodla yazılmış kayıt DUR', dur(A.kapi, W, kc, kod, {}, True, Pr()) == '' and 'başka kod' in dur(A.kapi, W, kc, dict(kod, x='0'), {}, True, Pr()))
    iyi = m['eski']; kt = {4.0: iyi, 1 / 256: z['olcum']['eski']['0.00390625']}
    def sahte(bozuk, alan):
        def f(D_, L, kucuk, eski=None, *a_, **k_): v = copy.deepcopy(kt[L]); (v['kisa'].update(alan) if D_.duvar == bozuk and L == 4.0 else None); return v
        return f
    r = {}
    for ad, w, al in (('paralel kötü', 'paralel', dict(uyumsuz=25)), ('paralelde güç yok', 'paralel', dict(v11=0)), ('eski kötü', 'eski', dict(uyumsuz=25)), ('paralelde sürüm 11 ölçülmemiş', 'paralel', dict(v11=None))):
        KK.olc = sahte(w, al); kx = ck('k_' + ad); os.makedirs(kx)
        with contextlib.redirect_stdout(io.StringIO()):
            h1 = dur(A.kapi, W, kx, kod, {}, True, Pr()); KK.olc = lambda *a_, **k_: 1 / 0; h2 = dur(A.kapi, W, kx, kod, {}, True, Pr())
        r[ad] = 'yineleme yok' in h1 and 'karar kullanıcının' in h2 and J(kx, A.KAPI_KAYDI)['karar'] == 'gecmedi'
    ok('7c tek duvarda kalan kapı koşuyu durdurur ve kalıcıdır; olumlu denetimin yokluğu da durdurur (Ek 4 (a))', all(r.values()), str(r))
    KK.olc = asil_olc; kx = ck('k_kop'); os.makedirs(kx); JW(dict(kod=kod, ortam={}, kucuk=True, denemeler=[{}, {}], karar=None), kx, A.KAPI_KAYDI); ok('7d iki kez kopan kapı durur', '2 deneme koptu' in dur(A.kapi, W, kx, kod, dict.fromkeys(A.ORTAM_ESIT), True, Pr()))
    y_ = A.YAMA_MOTOR; A.YAMA_MOTOR = ((y_[0][0] + 'x', y_[0][1]),) + y_[1:]; h = dur(A.v11_dunyasi, 'paralel'); A.YAMA_MOTOR = y_; ok('7e sürüm 11 metnine yama tam bir kez uymazsa DUR', 'kez geçiyor' in h, h[:90])
    b_ = KK.olc(A.dunya('o6_jax_e_v11.py', A.YAMA_MOTOR, True)['paralel'], 4.0, True, None, 30, 0, False); A.temizle(W); ok('7f koşunun yolu kusurlu olsaydı paralel duvarda da ≥ 25', b_['kisa']['uyumsuz'] >= KK.KISA_DUR, str(b_['kisa']['uyumsuz']))
    pay = z['olcum']['paralel']['0.00390625']['kisa']['uyumsuz']; x = A.incele(W['paralel'], 'paralel', 1 / 256, True, pay, True, lambda m_: None); ok('7g inceleme adımı duvarlı motorla: özgün kol kapının payını verir, düzeltilmiş kopyada güç var', x['durum'] == 'kapandi' and x['ozgun_240'] == pay, str(x))
shutil.rmtree(tmp); print(f'\n{N[0]}/{N[1]} geçti'); sys.exit(N[0] != N[1])
