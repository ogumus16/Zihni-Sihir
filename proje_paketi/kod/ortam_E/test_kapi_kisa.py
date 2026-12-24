"""kapi_kisa.py ve o6_istila.kapi sınamaları (§24.122 B, Ek 4, Ek 5; CPU, küçük boy; ~10 dk). python3 test_kapi_kisa.py
XLA kusuru CPU'da yok: olumlu denetim bellekteki taklitle (surum12_sinama.TAKLIT). FMA açık koşar (yuvarlama farkı ancak o zaman görünür)."""
import copy, json, os, shutil, sys, tempfile
import numpy as np
import o6_istila as I, kapi_kisa as K

N = [0, 0]; KOD = os.path.dirname(os.path.abspath(__file__)); L1 = 1 / 256


def ok(ad, k, ek=''):
    N[0] += bool(k); N[1] += 1; print(('GEÇTİ ' if k else 'KALDI ') + ad + (f'  ({ek})' if ek else ''), flush=True)


def sah(kisa=0, bir=0, acik=0, v11=(200, 90), bedel=480, cift=(240, 480), kapsam=1):
    return dict(kisa=dict(cift=cift[0], uyumsuz=kisa, v11=v11 and v11[0]), bir=dict(cift=cift[1], uyumsuz=bir, aciklanamayan=acik, bedel=bedel, v11=v11 and v11[1]), kapsam=dict(dogum=kapsam))


KR = lambda a, b=None, **k: K.karar({4.0: a, L1: b or sah(v11=None)}, **k)[0]
ok('1 13 geçer, 14 ve 24 inceleme, 25 başlamaz (10 adım)', [KR(sah(kisa=n)) for n in (0, 13, 14, 24, 25)] == ['gecti', 'gecti', 'incele', 'incele', 'baslamaz'])
ok('2 iki işte de 14–24 ya da T4 gözlemi varken tek iş: tekrar, başlamaz; incelenecek λ doğru', KR(sah(kisa=14), sah(kisa=14, v11=None)) == 'baslamaz' and KR(sah(kisa=14), t4_gozlem=True) == 'baslamaz'
   and K.karar({4.0: sah(), L1: sah(kisa=20, v11=None)})[2] == L1)
ok('3 4 geçer, 5 ve 9 sınırlılıkla, 10 başlamaz; açıklanamayan tek çift başlamaz (bir adım)', [KR(sah(bir=n)) for n in (4, 5, 9, 10)] == ['gecti', 'gecti_sinirli', 'gecti_sinirli', 'baslamaz'] and KR(sah(bir=1, acik=1)) == 'baslamaz')
ok('4 güç: 48/47 (10 adım, sürüm 11), 24/23 (bir adım: sürüm 11 ve bedel, iki λ)', KR(sah(v11=(48, 24), bedel=24)) == 'gecti' and all(x == 'guc_yok' for x in (
   KR(sah(v11=(47, 90))), KR(sah(v11=(200, 23))), KR(sah(bedel=23)), KR(sah(), sah(v11=None, bedel=23)), KR(sah(v11=None)))))
ok('5 güç yoksa öbür sonuçlar okunmaz; eksik çift ya da olaysız durum güç yok sayılır', KR(sah(kisa=100, v11=(0, 0))) == 'guc_yok' and KR(sah(cift=(232, 480))) == 'guc_yok' and KR(sah(kapsam=0)) == 'guc_yok')

V = K.dunya(KOD, K.V11[0], taklit=True)
ok('6 dunya() koşunun modüllerini değiştirmez', sys.modules['o6_istila'] is I and I.oe is sys.modules['o6_jax_e'] and V.oe is not I.oe)
m = {4.0: K.olc(I, 4.0, True, V), L1: K.olc(I, L1, True)}
ok('7 doğru motor gerçek ölçümle geçer (iki λ); üç olumlu denetim güçlü', K.karar(m)[0] in ('gecti', 'gecti_sinirli'),
   '; '.join(f"λ {l:g}: 10 adım {x['kisa']['uyumsuz']}/240 (v11 {x['kisa']['v11']}), bir adım {x['bir']['uyumsuz']}/480 (bedel {x['bir']['bedel']}, v11 {x['bir']['v11']}), ilk {x['kisa']['ilk']}" for l, x in m.items()))
b = K.olc(V, 4.0, True, V); ok('8 koşunun yolu kusurluysa ≥ 25 ve başlamaz', b['kisa']['uyumsuz'] >= K.KISA_DUR and K.karar({4.0: b, L1: m[L1]})[0] == 'baslamaz', f"{b['kisa']['uyumsuz']}/240; bir adım {b['bir']['uyumsuz']}/480, açıklanamayan {b['bir']['aciklanamayan']}")
v = K.olc(I, 4.0, True, K.dunya(KOD, K.V11[0]), betimsel=False); ok('9 kusursuz sürüm 11 (CPU) olumlu denetimi vermez → güç yok', K.karar({4.0: v, L1: m[L1]})[0] == 'guc_yok')

# itme kuralı: açıklanan ve açıklanamayan çift
q = K.ayar(I, 4.0, True); f = I.fonksiyonlar(q, 1)['tek']; fb = I.fonksiyonlar(K.ayar(I, 4.0, True, K.BEDEL), 1)['tek']; S = K.baslangic(I, 4.0, True); bul = []
for tur in range(60):
    S = K.bosalt(S)
    for k, s in enumerate(S):
        t = K._np(f(s)[0])
        for d in range(4):
            u = K._np(f(K.it(s, np.random.default_rng([9, tur, k, d])))[0]); a = K.ayrilan(u, t)
            if a: bul.append((s, u, a)); break
    if len(bul) >= 10: break
    S = [I.fonksiyonlar(q, 10)['tek'](s)[0] for s in S]
den = [K.aciklanir(f, s, u, a, [1, i]) for i, (s, u, a) in enumerate(bul)]
ok('10 yuvarlamadan ayrılan çiftler (itilmiş girdi) itmeyle açıklanır', len(bul) >= 3 and sum(x is None for x in den) <= len(bul) // 30, f'{len(bul)} çift, denemeler {den}, diziler {[a["dizi"] for _, _, a in bul[:3]]}')
boz = []
for s in S[:4]:
    u, t = K._np(fb(s)[0]), K._np(f(s)[0]); boz.append(K.aciklanir(f, s, u, K.ayrilan(u, t), [2]))
ok('11 bedeli +%0,1 bozuk motorun çiftleri açıklanmaz', boz == [None] * 4, str(boz))
x = K._np(S[0]); y = {k: w.copy() for k, w in x.items()}; olu = int(np.flatnonzero(~x['alive'])[-1]); diri = int(np.flatnonzero(x['alive'])[0]); y['h'][olu] += 1
z = {k: w.copy() for k, w in x.items()}; z['h'][diri] += 1; w = {k: c.copy() for k, c in x.items()}; w['births'] = w['births'] + 1; g = {k: c.copy() for k, c in x.items()}; g['C'][0, 0, 0] += 1
ok('12 ölü bireyin bayat değeri sayılmaz; yaşayan birey, sayaç ve alan sayılır', K.ayrilan(x, y) is None and K.ayrilan(x, z)['birey'].sum() == 1 and K.ayrilan(x, w)['sayac'] == ['births'] and 'C' in K.ayrilan(x, g)['goz'])

# inceleme adımı (gerçek; doğru motor)
pay = m[L1]['kisa']['uyumsuz']; r = K.incele(I, KOD, 'o6_jax_e.py', L1, True, pay, taklit=True)
ok('13 inceleme: özgün kol kapının payını aynen verir, düzeltilmiş kopyada güç var, ≤ 4/480 → kapandı', r['durum'] == 'kapandi' and r['ozgun_240'] == pay and r['duzeltilmis_v11_240'] >= 48, str(r))
asil = K.olc; tablo = {}


def yapay(d480, d11, o240=20):
    def f_(I_, lam, kucuk, eski=None, *a, **k): return dict(kisa=dict(ilk_240=o240, uyumsuz=(30 if I_ is I else d480), v11=None if eski is None else d11))
    return f_


for ad, a_, p in (('4', (4, 48), 20), ('5', (5, 48), 20), ('v11 47', (0, 47), 20), ('pay farklı', (0, 48), 19)):
    K.olc = yapay(*a_); tablo[ad] = K.incele(I, KOD, 'o6_jax_e.py', L1, True, p)['durum']
K.olc = asil
ok('14 incelemenin kararları: 4 kapandı, 5 kapanmadı; güç 47 ya da payın tutmaması DUR', tablo == {'4': 'kapandi', '5': 'kapanmadi', 'v11 47': 'DUR', 'pay farklı': 'DUR'}, str(tablo))

# o6_istila.kapi: kayıt, sürdürme, yineleme, dallar
tmp = tempfile.mkdtemp(); ort = I.ortam(); say = [0]; J = lambda c: json.load(open(os.path.join(c, I.KAPI_KAYDI)))


def yeni(): c = tempfile.mkdtemp(dir=tmp); return c


def dene(c, sonuc, ort_=ort, kucuk=True, inc=None):
    """sonuc: iki λ'nın sahte ölçümü ya da istisna. Döner: (geçti mi, ileti)."""
    def f_(I_, lam, k_, eski=None, **kw):
        say[0] += 1
        if isinstance(sonuc, Exception): raise sonuc
        return sonuc[0] if lam == 4.0 else sonuc[1]
    e_ = K.olc, K.incele; K.olc = f_; K.incele = lambda *a, **k: (inc.pop(0) if inc else 1 / 0)
    try: I.kapi(c, ort_, kucuk); return True, ''
    except SystemExit as e: return False, str(e.code)
    except RuntimeError as e: return False, 'ÇÖKTÜ ' + str(e)
    finally: K.olc, K.incele = e_


iyi = (dict(sah(), lam=4.0), sah(v11=None))
for x_ in iyi: x_['kisa'].update(ilk={}, ilk_aclik=0, ilk_bulunamadi=0)
def tam(**k): a = copy.deepcopy(iyi); a[0]['kisa'].update({q_: w_ for q_, w_ in k.items() if q_ != 'v11b'}); return a


c = yeni(); a1 = dene(c, iyi); n = say[0]; a2 = dene(c, iyi)
ok('15 kapı geçer, kayıt tam; ikinci çağrı ölçümü yinelemez', a1[0] and a2[0] and n == say[0] == 2 and J(c)['karar'] == 'gecti' and set(J(c)['kod']) == set(I.kod_ozeti()) | {K.V11[0]} and set(J(c)['ortam']) == set(I.ORTAM_ALANLARI))
k = J(c); d = {}
for ad, deg in (('kod', dict(kod=dict(k['kod'], **{'o6_jax_e.py': '0' * 16}))), ('alan eksik', dict(kod={x: w for x, w in k['kod'].items() if x != 'kapi_kisa.py'})), ('küçük', dict(kucuk=False))):
    json.dump(dict(k, **deg), open(os.path.join(c, I.KAPI_KAYDI), 'w')); d[ad] = dene(c, iyi)
ok('16 kayıttaki kod özeti farklı ya da eksikse, kucuk farklıysa DUR; ölçüm yapılmaz', all(not x[0] and 'bütünlük' in x[1] for x in d.values()) and say[0] == 2, str(d)[:200])
c = yeni(); a1 = dene(c, iyi, kucuk=False); a2 = dene(c, iyi, dict(ort, jax_surumu='9'), kucuk=False)
ok('17 ana koşuda ortam farkı DUR', a1[0] and not a2[0] and 'jax_surumu' in a2[1])
c = yeni(); a1 = dene(c, RuntimeError('bellek')); a2 = dene(c, iyi); c2 = yeni(); [dene(c2, RuntimeError('bellek')) for _ in range(2)]; s0 = say[0]; a3 = dene(c2, iyi)
ok('18 çöken kapı bir kez yinelenir; ikinci çökmeden sonra ölçmeden durur', 'ÇÖKTÜ' in a1[1] and a2[0] and [x['durum'] for x in J(c)['denemeler']] == ['coktu', 'bitti'] and not a3[0] and 'karar kullanıcının' in a3[1] and say[0] == s0)
c = yeni(); dene(c, iyi); k = J(c); k.update(karar=None, denemeler=[dict(utc='x', durum='basladi')]); json.dump(k, open(os.path.join(c, I.KAPI_KAYDI), 'w')); a1 = dene(c, iyi)
ok('19 kopan oturum (kayıtta basladi) deneme sayılır, yinelenir', a1[0] and len(J(c)['denemeler']) == 2)
r = {}
for ad, z in (('baslamaz', tam(uyumsuz=25)), ('guc_yok', tam(v11=0))):
    c = yeni(); a1 = dene(c, z); s0 = say[0]; a2 = dene(c, iyi); r[ad] = not a1[0] and ad in a1[1] and not a2[0] and say[0] == s0 and J(c)['karar'] == ad
ok('20 başlamaz ve güç yok kalıcıdır; yeni çağrı ölçmez', all(r.values()), str(r))
kap, kpm, du = (dict(durum=x, duzeltilmis_480=w) for x, w in (('kapandi', 2), ('kapanmadi', 9), ('DUR', 0))); r = {}
for ad, z, bek, uz in (('kapandı', [kap], 'gecti_sinirli', 1), ('kapanmadı', [kpm], 'baslamaz', 1), ('DUR sonra kapandı', [du, kap], 'gecti_sinirli', 2), ('iki DUR', [du, du], 'baslamaz', 2)):
    c = yeni(); a1 = dene(c, tam(uyumsuz=14), inc=list(z)); k = J(c); r[ad] = k['karar'] == bek and a1[0] == (bek != 'baslamaz') and len(k['inceleme']) == uz
ok('21 inceleme kapıya bağlı: kapandı → sınırlılıkla başlar; kapanmadı ya da iki DUR → başlamaz; DUR en çok bir kez yinelenir', all(r.values()), str(r))
c = yeni(); dene(c, iyi); k = J(c); k['oran'] = {'istila_s5_lam4_belleksiz': dict(karar='DUR')}; json.dump(k, open(os.path.join(c, I.KAPI_KAYDI), 'w')); open(os.path.join(c, 'istila_s5_lam4_belleksiz.json'), 'w').close(); a1 = dene(c, iyi)
ok('22 kayıtta oran DUR varken (ayırmadan kopmuş koşu) dosyalar ayrılır ve durur', not a1[0] and 'kopya oranı' in a1[1] and 'GECERSIZ_istila_s5_lam4_belleksiz.json' in os.listdir(c))
D = I.dc.duzen(q); g = os.path.join(tmp, 'es'); os.makedirs(g); G = [I.dc.kinezis(q, D, -4, -1, 1).tolist(), I.dc.ema(q, D, 0.5, 0.01, 20, -1, 1).tolist()]
json.dump(dict(G_belleksiz_genom=G[0], G_ozgun_bellekli_genom=G[1]), open(os.path.join(g, 'df_lam4.json'), 'w')); c = os.path.join(tmp, 'uc')
try: I.main(['--asama', 'kos', '--nakil', 'kopya', '--girdi', g, '--cikti', c, '--kucuk', '--kapili', '--lambdalar', '4']); h = ''
except SystemExit as e: h = str(e.code)
ok('23 uçtan uca, gerçek ölçüm: CPU’da kusur olmadığı için güç yok; hiçbir denge koşulmaz, kapının süresi parçada', 'guc_yok' in h and sorted(os.listdir(c)) == ['kapi_kisa_ufuk.json', 'parcalar_s5.json']
   and json.load(open(os.path.join(c, 'parcalar_s5.json')))[0]['sure_s'] > 0, h)
shutil.rmtree(tmp); print(f'\n{N[0]}/{N[1]}'); sys.exit(N[0] != N[1])
