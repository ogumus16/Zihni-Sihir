"""
Dolu gölette iki duvarlı istila sınaması (A; §24.130, Ek–Ek 5; kod kaydı §24.133 ve Ek'i). Sürüm 2, 28 Aralık 2026. Betimsel tanı; birincil veri üretmez.
Soru: bellekli istilacının dolu göletteki kaybı duvarda takılmaya bağlı mı, bağımlılık λ ile değişiyor mu?

İki kol da o6_jax_e_duvar.py ile koşar ('eski': duvar = None, 'paralel': yüzeye paralel dönme). O dosya, o6_jax_e.py sürüm 12 metnine YAMA_DOSYA uygulanmış
hâlidir (sınamada bayt bayt denetlenir). Düzenek o6_istila.py sürüm 5'inkidir ve onun işlevleriyle koşar (denge, catal; nakil 'kopya'; toplu yol); yerleşik
belleksiz, istilacı bellekli (sınanan) ya da belleksiz (kontrol). İstila 2000 adım, W = 1000 birincil, 500 ve 2000 betimsel.

Sürüm 2 (§24.130 Ek 5; D-031 Ek, Ek 2). Ölçü, duvar kuralı, eşikler, denge sayıları ve uzatma aynı:
  * Koşunun sonu tek kayıtta (kosu_sonu.json: bitti, olumlu_gecmedi, butce, teknik); `oku` onsuz DUR. Sonu yazılmış koşu yeniden ölçmez.
  * Teknik arıza (yalnızca `teknik()`in listesi) ve kopma klasörü kapatmaz. Üçüncü arıza ya da üst üste iki boş parça: teknik son, tamamlanmış λ'lar okunur.
    DUR, kod hatası ve listede olmayan her hata klasörü kapatır (dur.json); hiçbir λ okunmaz.
  * Drive yazımı en çok dört kez denenir ve geri okunur; 'yok' ile 'okunamadı' ayrılır. Parça kaydında bitis ve kalici. Yineleme kestirimi bitmiş dengeleri düşer.
  * İstilacı ve yerleşiğin enerjisi ve kaynağa uzaklığı kaydedilir: gözlemci verisi, betimsel; hücrelere verilmez, karara girmez, ekrana yazılmaz.

Adımlar
  --asama kos : --tur karar (varsayılan): kısa ufuk kapısı (iki duvarda) → λ = 4 → olumlu denetim → 1, 1/4, 1/16, 1/256, 1/1024, 1/64 → uzatma (en çok bir kez).
                1/256 ve 4'ün eski kolunda T2 × 'kopya'nın dengeleri, ilk ikisi (801–802) bayt aynıysa alınır; değilse kol baştan koşulur (DUR değil).
                --tur hata (tohum 3001–5000) ve kesif (5001'den): --lambdalar, --E, --ilk_tohum. Bu ikisinde Δ ve D hesaplanmaz; `oku` onları okumaz.
                Ekrana yalnızca ilerleme, kapı sayıları, kopya oranı, "olumlu denetim geçti / geçmedi", uzatmada genişlik ve denge sayısı yazılır.
  --asama oku : bütünlük (G), sonra E'nin sınıfları, eğilim ve F'nin tablosu (duvar_okuma.json).
  --hiz       : süre kestirimi (veri değil).      --kucuk : küçük gölet (sınama; veri değildir; kapı yalnızca --kapili ile).
Klasör: <cikti>/karar (DUR'dan sonraki tek yineleme: karar_2, --yineleme), /hata_<ilk tohum>_<kod>, /kesif_…; <cikti>/parcalar_duvar.json üçünün ortak bütçesi (45 birim; karar en çok 6 parça).
Çıkış kodu: 0 bitti; 2 DUR (bütünlük); 3 bütçe sınırı; 4 olumlu denetim geçmedi (öbür λ'lar koşulmaz); 5 teknik arıza (aynı komutla sürer);
6 teknik son (koşu bitti, eksik λ'larla okunur). Kopan koşu okunmaz: önce aynı komut yeniden çağrılır.
"""
import argparse, errno, glob, json, math, os, sys, time, types
import numpy as np
import kapi_J4 as KJ
import kapi_okuma as KO
from kapi_J4 import Dur, ozet, simdi, yukle, zorunlu

SURUM = 2
MOTOR = 'o6_jax_e_duvar.py'
BEKLENEN = {MOTOR: '215a86635f72a76c', 'o6_jax_e_v11.py': 'b9907bbd15b17ebc', 'o6_degerC.py': '3e72c2be3898b961', 'o6_kademe1.py': '1cbec5d3da7f0aa3',
            'o6_istila.py': 'fdc41fe11365bc2a', 'kapi_kisa.py': '2c4a106d5f988760', 'kunye_ortak.py': '5772753bcb2cde50',
            'kapi_J4.py': '2901e4bf64862a26', 'kapi_okuma.py': 'ff03e6e1bcba366e'}      # KOD_LISTESI.md
SIRA = (4.0, 1.0, 1 / 4, 1 / 16, 1 / 256, 1 / 1024, 1 / 64)                 # §24.130 H
E_PLAN = {1 / 1024: 48, 1 / 256: 72, 1 / 64: 528, 1 / 16: 192, 1 / 4: 72, 1.0: 240, 4.0: 48}   # Ek 3 m. 1
DUVARLAR = {'eski': None, 'paralel': 'paralel'}
DELTA, N_LAM, BOOT, BOOT_TOHUM = math.log(1.5), 7, 10000, 24130             # Ek 3 m. 1; §24.130 C
TETIK, HEDEF, BLOK = 0.24, 0.20, 8                                          # Ek 3 m. 3
TOHUMLAR = {'karar': (801, 3000), 'hata': (3001, 5000), 'kesif': (5001, 2 ** 31 // 100 - 1)}   # Ek 3 m. 4; üst uç secim()'in 100·tohum + k'sı için
T2K = {4.0: ('istila_s5_lam4_belleksiz.json', '7eaa11eab7db598b'), 1 / 256: ('istila_s5_lam0.00390625_belleksiz.json', '473f25400f09f0f1')}   # §24.131 C0
T2_MOTOR, YINELE = '4181744559f3414d', 2                                    # §24.130 A
AYAR = dict(n0=200, denge_adim=5000, pencere=3000, goz=100, istila_adim=2000, W=1000, W_betimsel=(500, 2000), R=8, m=10)
KUCUK = dict(n0=40, denge_adim=600, pencere=300, goz=50, istila_adim=200, W=100, W_betimsel=(50, 200), R=2, m=3)
AYNI_AYAR = ('n0', 'denge_adim', 'pencere', 'goz', 'm', 'R')                # T2 × 'kopya' ile aynı olmalı
KART, DET_BAYRAK = 'Tesla T4', '--xla_gpu_deterministic_ops=true'
BIRIM_SAAT, BIRIM_SINIRI, EN_COK_PARCA = 1.32, 45.0, 6                      # Ek 3
EN_COK_ARIZA, EN_COK_BOS, BEKLE = 3, 2, (5, 30, 60)                         # Ek 5 m. 2: teknik son; Drive yazımının yeniden deneme araları (s)
ARIZA_ERRNO = {getattr(errno, x) for x in ('EIO', 'ENOTCONN', 'ETIMEDOUT', 'ESTALE', 'EAGAIN', 'EBUSY', 'ENOSPC', 'EDQUOT', 'ENODEV', 'EREMOTEIO', 'ECONNRESET', 'ECONNABORTED')}
KART_HATASI = ('RESOURCE_EXHAUSTED', 'INTERNAL', 'UNAVAILABLE')
KAPI_LAMBDALAR = (4.0, 1 / 256)
ORTAM_ESIT = ('kart', 'platform', 'jax', 'jaxlib', 'cuda_eklentisi', 'numpy', 'xla_flags', 'matmul_hassasiyeti')   # tür (1)
ZORUNLU_HUCRE = ('kosul', 'dengeler', 'kopya_orani', 'denetim')
ZORUNLU_KOSUL = ('surum', 'tur', 'duvar', 'motor', 'lam', 'lam_dizge', 'kod', 'girdi', 'ortam', 'ayar', 'E', 'ilk_tohum', 'kucuk', 'eski_kol', 'surdurme')
ON_EK, GECERSIZ, KAPI_KAYDI, PARCALAR = 'duvar_lam', 'GECERSIZ_', 'kapi_kisa_ufuk.json', 'parcalar_duvar.json'
OLUMLU, UZATMA, DURLAR, OKUMA = 'olumlu_denetim.json', 'uzatma.json', 'dur.json', 'duvar_okuma.json'
SON, CIKIS = 'kosu_sonu.json', dict(bitti=0, olumlu_gecmedi=4, butce=3, teknik=6)
_BURA = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------ duvar yaması (§24.127 B; §24.130 Ek 4 (a), (d))
YAMA_MOTOR = (
    ("def make_engine(p, ablate=None, freeze=False, no_repro=False, sleep_off=False, tani=False):", '''def duvar_don(key, pos, head, mv, shp, dirs):
    """'paralel' duvar kuralı (§24.127 B): yürürken göletin dışına bakan canlının yeni yönü, öbür iki eksenin göletin içinde kalan yönlerinden
    eşit olasılıkla. Yüzde 4, kenarda 3, köşede 2 aday (her boyut ≥ 2). Duvara çarpmayanın yönü değişmez. Döner: (yön, çarpan)."""
    ic = lambda x: ((x >= 0) & (x < shp)).all(-1)
    d = dirs[head]; carpan = mv & ~ic(pos + d)
    izin = ic(pos[:, None] + dirs[None]) & ((dirs[None] * d[:, None]).sum(-1) == 0)
    n = izin.sum(1); k = jnp.minimum(jnp.floor(jax.random.uniform(key, head.shape) * n).astype(jnp.int32), n - 1)
    yeni = jnp.argmax(izin & (jnp.cumsum(izin, 1) - 1 == k[:, None]), 1).astype(head.dtype)
    return jnp.where(carpan, yeni, head), carpan


def make_engine(p, ablate=None, freeze=False, no_repro=False, sleep_off=False, tani=False, tani_duvar=False):'''),
    ('''    if BS is not None and YD == 'paylas': raise ValueError("benzetim_sifirla ile yavru_durum='paylas' birlikte olmaz")
''', '''    if BS is not None and YD == 'paylas': raise ValueError("benzetim_sifirla ile yavru_durum='paylas' birlikte olmaz")
    DV = p.get('duvar')      # §24.130 B: None = sürüm 12; 'paralel' = yüzeye paralel dönme
    if DV not in (None, 'paralel'): raise ValueError(f'duvar: {DV!r}')
    if DV is not None and min(shape) < 2: raise ValueError("duvar='paralel' her boyutta en az 2 hücre ister")
'''),
    ('''        pos = jnp.where(mv[:, None], jnp.clip(pos + dirs[head], 0, shp - 1), pos)
''', '''        if DV == 'paralel':   # yeni fold_in sabiti; var olan akışlar değişmez
            head, carp_ = duvar_don(jax.random.fold_in(ks[8], 401), pos, head, mv, shp, dirs)
        elif tani_duvar:
            carp_ = mv & ((pos + dirs[head] < 0) | (pos + dirs[head] >= shp)).any(1)
        once_ = pos
        pos = jnp.where(mv[:, None], jnp.clip(pos + dirs[head], 0, shp - 1), pos)
        if tani_duvar:        # nötr etikete göre (> 0 istilacı, < 0 yerleşik): yürüyüp yerinde kalan, duvara çarpan, uyanık
            et_ = gsl(G, 'neutral')[:, 0]
            duvar_say = [(x_ & y_).sum().astype(jnp.float32) for x_ in (mv & (pos == once_).all(1), carp_, awake) for y_ in (et_ > 0, et_ < 0)]
'''),
    ('''        if tani: cols.append(tani_say)
''', '''        if tani: cols.append(tani_say)
        if tani_duvar: cols += duvar_say
'''))
YAMA_DOSYA = (
    ('''"""
Ö6 – ortam modülü E (sürüm 12, ''', '''"""
İKİ DUVARLI SINAMANIN MOTORU (A; §24.130 B, Ek 4 (d); 28 Aralık 2026): o6_jax_e.py sürüm 12 + `duvar` ∈ {None, 'paralel'} + `make_engine(tani_duvar=True)`.
Modele GİRMEZ (kör hakem Sınıf 4; yalnızca A'nın ölçüm kolu); "sürüm 13" değildir, zincirin motoru o6_jax_e.py kalır. Bu dosya elle değiştirilmez:
o6_duvar.py'deki YAMA_DOSYA'nın sürüm 12 metnine uygulanmasıyla üretilir (test_o6_duvar.py bayt bayt denetler). duvar = None'da hesap sürüm 12'nin aynısıdır.
Aşağısı sürüm 12'nin kendi açıklamasıdır.

Ö6 – ortam modülü E (sürüm 12, '''),
    ('''    ic_gurultu=None, yavru_durum=None, say_duzelt=False, benzetim_sifirla=None,
''', '''    ic_gurultu=None, yavru_durum=None, say_duzelt=False, benzetim_sifirla=None,
    # A sınaması (§24.130): duvar kuralı (None = sürüm 12)
    duvar=None,
''')) + YAMA_MOTOR


def yamala(metin, yama):
    """Her eski metin tam bir kez geçmeli; değilse DUR (§24.130 Ek 4 (a))."""
    for a, b in yama:
        if metin.count(a) != 1:
            raise Dur(f'duvar yaması: {a.strip()[:60]!r} {metin.count(a)} kez geçiyor (tam bir kez olmalı)')
        metin = metin.replace(a, b)
    return metin


class Butce(Exception):
    pass


class Durak(Exception):
    """--en_cok_denge doldu (yalnızca --kucuk; J izinin kesik koşusu)."""


class SonDur(Dur):
    """Yinelenmesi yazılı olmayan DUR (belirlenimci: kapı kararı, kopya oranı); karar kullanıcının."""


def et(lam):
    return f'{lam:g}'


def satir(m):
    print(m, flush=True)


def var(yol):
    """Dosya var mı? os.path.exists her hatada False der; burada yalnızca 'yok' False'tur, okunamayan (Drive) hata verir (Ek 5)."""
    try:
        os.stat(yol)
    except (FileNotFoundError, NotADirectoryError):
        return False
    return True


def teknik(e, klasor=None):
    """Ek 5 m. 2'nin kapalı listesi. ENOENT yalnızca sonuç klasörünün kendisi görünmüyorsa (Drive bağı düşmüş)."""
    if isinstance(e, OSError):
        return e.errno in ARIZA_ERRNO or (e.errno == errno.ENOENT and klasor is not None and not os.path.isdir(klasor))
    if isinstance(e, MemoryError):
        return True
    import jax
    return isinstance(e, jax.errors.JaxRuntimeError) and str(e).startswith(KART_HATASI)


def yaz(yol, d):
    """Geçici dosyaya yazar, geri okur, aynıysa yerine koyar. Girdi/çıktı hatasında en çok len(BEKLE) kez daha dener. Klasörü oluşturmaz: Drive bağı
    düşmüşse aynı adla yerel klasör açılmasın."""
    b = json.dumps(d, ensure_ascii=False, default=float).encode('utf-8')
    for i in range(len(BEKLE) + 1):
        try:
            with open(yol + '.tmp', 'wb') as f:
                f.write(b)
            with open(yol + '.tmp', 'rb') as f:
                if f.read() != b:
                    raise OSError(errno.EIO, 'geri okunan içerik farklı', yol)
            os.replace(yol + '.tmp', yol)
            return
        except OSError as e:
            if i == len(BEKLE):
                raise
            satir(f'yazılamadı ({os.path.basename(yol)}: {e}); {BEKLE[i]} s sonra yeniden ({i + 1}/{len(BEKLE)})'); time.sleep(BEKLE[i])


def tohum_denetimi(tur, ilk, E):
    """Ek 3 m. 4: üç işin tohum aralığı. İki dengelik bayt denetimi 801–802 karar turundandır, hata arama sayılmaz (Ek 4)."""
    a, b = TOHUMLAR[tur]
    if E < 1 or ilk < a or ilk + E - 1 > b:
        raise Dur(f'tohum {ilk}–{ilk + E - 1}: {tur} turunun aralığı {a}–{b} (§24.130 Ek 3 m. 4)')
    return [ilk + e for e in range(E)]


# ------------------------------------------------------------------ motor dünyası
def _islevler(I):
    """o6_istila.fonksiyonlar'ın yerine: aynı adım, gözlemi istilacı ve yerleşik sayısı ile duvar sayıları."""
    import jax, jax.numpy as jnp
    onbellek = {}

    def f(q, goz):
        k = I.oe._key(q, goz)
        if k not in onbellek:
            eng = I.oe.make_engine(q, tani_duvar=True); a = I._notr(q)
            rock = np.asarray(eng['rock_of'](jnp.asarray(I.oe.test_src(q), jnp.float32)) > 0)

            (sx, sy), R0, zmax = I.oe.test_src(q), float(q['src_R']), q['shape'][2] - 1

            def ek_gozlem(s, maske, n):                                     # formüller o6_istila.fonksiyonlar'ın gozlem'iyle aynı (sınamada karşılaştırılır)
                pos = s['pos'].astype(jnp.float32); dxy = jnp.sqrt((pos[:, 0] - sx) ** 2 + (pos[:, 1] - sy) ** 2)
                uz = jnp.sqrt(jnp.maximum(dxy - R0, 0.0) ** 2 + (zmax - pos[:, 2]) ** 2)
                return dict(E=jnp.stack([jnp.where(k, s['E'], 0.0).sum() for k in maske]) / jnp.maximum(n.astype(jnp.float32), 1.0),
                            uzaklik=jnp.stack([jnp.nanmedian(jnp.where(k, uz, jnp.nan)) for k in maske]))

            def tek(s):
                s2, o = eng['chunk'](s, goz); return s2, o[-1, 0]

            def coklu(s):
                s2, o = eng['chunk'](s, goz); lab = s2['G'][:, a]; d = o[:, 6:].sum(0).reshape(3, 2)
                maske = (s2['alive'] & (lab > 0), s2['alive'] & (lab < 0)); n = jnp.stack([k.sum() for k in maske])
                return s2, dict(n=n, takili=d[0], carpan=d[1], uyanik=d[2], **ek_gozlem(s2, maske, n))
            onbellek[k] = dict(tek=jax.jit(tek), coklu=jax.jit(jax.vmap(coklu)), bir=jax.jit(coklu), rock=rock, ust=uzaklik_ust(I.oe, q))
        return onbellek[k]
    f.onbellek = onbellek
    return f


def temizle(W):
    """Derlenmiş işlevleri bırakır (kapıdan ve her λ'dan sonra): yedi λ × iki duvarın derlemeleri tek süreçte birikip belleği doldurmasın. Sonucu değiştirmez."""
    import gc, jax
    for D in W.values():
        getattr(D.fonksiyonlar, 'onbellek', {}).clear(); D.oe._ENG.clear(); D.oe._JIT.clear(); D.I._F.clear()
    gc.collect(); jax.clear_caches()


def dunya(motor=MOTOR, degistir=(), taklit=False, gozlemli=True):
    """Verilen motorla ayrı bir (oe, dc, o6_istila) ve duvar başına görünüm: kapi_kisa.olc'un ve bu betiğin beklediği adlar (I, oe, dc, params, fonksiyonlar)."""
    import kapi_kisa as KK
    try:
        I = KK.dunya(_BURA, motor, degistir, taklit)
    except KK.Dur as e:
        raise Dur(f'duvar yaması ya da taklit: {e}')
    if gozlemli:
        I.fonksiyonlar = _islevler(I)
    return {ad: types.SimpleNamespace(I=I, oe=I.oe, dc=I.dc, fonksiyonlar=I.fonksiyonlar, duvar=ad,
                                      params=lambda lam, kucuk=False, nakil='kopya', d=d: dict(I.params(lam, kucuk, nakil), duvar=d)) for ad, d in DUVARLAR.items()}


def v11_dunyasi(ad, ek=(), taklit=False):
    """Kapının olumlu denetimi (Ek 4 (a)): eski duvarda sürüm 11'in kendisi, paralelde aynı duvar yaması bellekte eklenmiş sürüm 11."""
    import kapi_kisa as KK
    return dunya(KK.V11[0], (YAMA_MOTOR if ad == 'paralel' else ()) + tuple(ek), taklit, gozlemli=False)[ad]


# ------------------------------------------------------------------ ölçüm
def uzaklik_ust(oe, q):
    """Gölette kaynak diskine olabilecek en büyük uzaklık (köşelerden)."""
    (sx, sy), (X, Y, Z) = oe.test_src(q), q['shape']
    return math.hypot(max(max(math.hypot(x - sx, y - sy) for x in (0, X - 1) for y in (0, Y - 1)) - float(q['src_R']), 0.0), Z - 1)


def ek_ozet(n, E, u, ust, ad):
    """Bir gözlemin (kopya, [istilacı, yerleşik]) enerji ve uzaklığı → kopyaların canlı sayısıyla ağırlıklı ortalaması; canlı yoksa None. Canlı varken
    geçersiz değer DUR (Ek 5 m. 4). Betimsel."""
    n, E, u = (np.asarray(x, float) for x in (n, E, u)); v = n > 0
    kotu = v & ~(np.isfinite(E) & (E >= 0) & np.isfinite(u) & (u >= 0) & (u <= ust + 1e-3))
    if kotu.any():
        k, i = np.argwhere(kotu)[0]
        raise Dur(f'{ad}: kopya {k}, {("istilacı", "yerleşik")[i]}: canlı varken geçersiz enerji {E[k, i]} ya da uzaklık {u[k, i]} (0–{ust:.2f}) (§24.130 Ek 5 m. 4)')
    ort = lambda x: [float(f'{(np.where(v, x, 0) * n)[:, i].sum() / n[:, i].sum():.7g}') if n[:, i].any() else None for i in (0, 1)]
    return ort(E), ort(u)


def istila(D, q, s, Gi, tohum, a):
    """o6_istila.istila'nın toplu yolu. n: (gözlem, kopya, [istilacı, yerleşik]); takili, carpan, uyanik: gözlem aralığının birey-adımı, kopyalar
    toplanmış (gözlem, [istilacı, yerleşik]). E, uzaklik: ek_ozet (betimsel)."""
    F = D.fonksiyonlar(q, a['goz']); st = D.oe.stack_states([D.I.catal(q, s, Gi, tohum, k, a['m'], 'kopya')[0] for k in range(a['R'])])
    r = {k: [] for k in ('n', 'takili', 'carpan', 'uyanik')}; ek = dict(E=[], uzaklik=[]); adim = list(range(a['goz'], a['istila_adim'] + 1, a['goz']))
    for t in adim:
        st, o = F['coklu'](st)
        for k in r:
            x = np.asarray(o[k]).astype(int); r[k].append((x if k == 'n' else x.sum(0)).tolist())
        e, u = ek_ozet(o['n'], o['E'], o['uzaklik'], F['ust'], f'denge {tohum}, {t}. adım'); ek['E'].append(e); ek['uzaklik'].append(u)
    return dict(adim=adim, **r, **ek)


def denge_kos(D, q, gen, tohum, a):
    s, k = D.I.denge(q, gen['belleksiz'], tohum, dict(a, ilk_tohum=tohum)); k['N_seri'] = [[int(t), int(n)] for t, n in k['N_seri']]
    k.update(kaynak='bu', disarida='yerlesik tukendi ya da m altinda' if k['N_son'] < a['m'] else None)
    if k['disarida'] is None:
        for kol, g in (('kontrol', 'belleksiz'), ('sinanan', 'bellekli')):
            k[kol] = dict(seri=istila(D, q, s, gen[g], tohum, a))
    return json.loads(json.dumps(k, default=float))


# ------------------------------------------------------------------ T2 × 'kopya'dan alınan eski kol (§24.130 A; Ek 4 (b))
def t2_oku(yol, beklenen, girdi, lam, a, kucuk, ust=math.inf):
    """Döner: (dengeler, bu betiğin biçiminde ve istila_adim'a kadar; kaynak kaydı). Başka düzenle ölçülmüş dosya DUR."""
    if not var(yol):
        raise Dur(f"T2 × 'kopya' dosyası yok: {yol} (--t2kopya)")
    oz = ozet(yol)
    if not kucuk and oz != beklenen:
        raise Dur(f'{os.path.basename(yol)} özeti {oz}, beklenen {beklenen} (§24.131 C0)')
    d = yukle(yol); k = d['kosul']
    fark = [x for x, y in (('motor', k['kod'].get('o6_jax_e.py') == T2_MOTOR), ('nakil', k['nakil'] == 'kopya'), ('yerlesik', k['yerlesik'] == 'belleksiz'),
                           ('lam', k['lam'] == lam), ('girdi', k['girdi'] == girdi), ('kucuk', k['kucuk'] == bool(kucuk)), ('tohum', k['tohumlar'][0] == TOHUMLAR['karar'][0]),
                           ('yol', k['yol'] == 'toplu')) if not y] + [x for x in AYNI_AYAR if k['ayar'].get(x) != a[x]]
    if fark:
        raise Dur(f'{os.path.basename(yol)}: başka düzenle ölçülmüş {fark}')
    out = []
    for e in d['dengeler']:
        y = {x: v for x, v in e.items() if x not in ('kontrol', 'sinanan')}; y['kaynak'] = 'T2_kopya'; y['N_seri'] = [[int(t), int(n)] for t, n in e['N_seri']]
        if e['disarida'] is None:
            for kol in ('kontrol', 'sinanan'):
                sr = e[kol]['seri']; i = sr['adim'].index(a['istila_adim']) + 1
                y[kol] = dict(seri=dict(adim=sr['adim'][:i], n=np.asarray(sr['n'][:i]).astype(int).tolist(), takili=None, carpan=None, uyanik=None))
                ek = [ek_ozet(sr['n'][j], sr['E'][j], sr['uzaklik'][j], ust, f'{os.path.basename(yol)} {e["tohum"]} {kol}') for j in range(i)]
                y[kol]['seri'].update(E=[x[0] for x in ek], uzaklik=[x[1] for x in ek])
        out.append(y)
    return out, dict(dosya=os.path.basename(yol), ozet=oz)


def sayim_farki(x, y):
    """Bayt denetimi: iki dengenin bütün sayımları (N serisi, doğum, son N, iki kolun istilacı ve yerleşik sayıları). Döner: farklı adlar."""
    f = [k for k in ('tohum', 'N_seri', 'dogum', 'N_son', 'disarida') if x[k] != y[k]]
    if x['disarida'] is None and y['disarida'] is None:
        f += [f'{kol}.{k}' for kol in ('kontrol', 'sinanan') for k in ('adim', 'n') if x[kol]['seri'][k] != y[kol]['seri'][k]]
    return f


def ek_fark(x, y):
    """Aynı iki dengenin enerji ve uzaklık kayıtlarındaki en büyük mutlak fark (sağlama; kolun alınmasına karar VERMEZ)."""
    if x['disarida'] is not None or y['disarida'] is not None:
        return {}
    r = {}
    for kol in ('kontrol', 'sinanan'):
        for k in ('E', 'uzaklik'):
            c = [(a, b) for u, v in zip(x[kol]['seri'][k], y[kol]['seri'][k]) for a, b in zip(u, v)]
            r[f'{kol}.{k}'] = 'boş yerler farklı' if any((a is None) != (b is None) for a, b in c) else max([abs(a - b) for a, b in c if a is not None], default=0.0)
    return r


# ------------------------------------------------------------------ bir (λ, duvar) hücresi
def hucre_adi(lam, duvar):
    return f'{ON_EK}{et(lam)}_{duvar}.json'


def hucre_oku(yol, tur=None):
    d = yukle(yol); ad = os.path.basename(yol); zorunlu(d, ZORUNLU_HUCRE, ad); k = d['kosul']; zorunlu(k, ZORUNLU_KOSUL, ad + ' kosul')
    if ad.replace('.parca', '') != hucre_adi(k['lam'], k['duvar']) or k['motor'] != dict(dosya=MOTOR, ozet=k['kod'].get(MOTOR), duvar=DUVARLAR.get(k['duvar'], '?')):
        raise Dur(f"{ad}: λ, duvar ya da motor kaydı dosya adıyla uyuşmuyor ({k['lam']}, {k['duvar']}, {k['motor']})")
    if tur and k['tur'] != tur:
        raise Dur(f"{ad}: tur {k['tur']!r}, beklenen {tur!r}")
    if [e['tohum'] for e in d['dengeler']] != [k['ilk_tohum'] + i for i in range(len(d['dengeler']))]:
        raise Dur(f'{ad}: denge tohumları sıralı değil')
    return d


def takili_pay(dengeler, kol, i, adim):
    """Σ yürüyüp yerinde kalan / Σ uyanık birey-adım, ilk `adim` adımda. i: 0 istilacı, 1 yerleşik. Kaydı olmayan (T2 × 'kopya') dengeler dışarıda.
    Döner: (pay ya da None, denge sayısı, takılı birey-adım)."""
    t = u = n = 0
    for e in dengeler:
        if e['disarida'] is None and e[kol]['seri']['takili'] is not None:
            sr = e[kol]['seri']; j = sr['adim'].index(adim) + 1; n += 1
            t += int(np.asarray(sr['takili'])[:j, i].sum()); u += int(np.asarray(sr['uyanik'])[:j, i].sum())
    return (t / u if u else None), n, t


def olcu_ort(dengeler, kol, i, ad, adim):
    """Enerji ya da uzaklığın ilk `adim` adımdaki, canlı sayısıyla ağırlıklı ortalaması (betimsel)."""
    p = t = m = 0
    for e in dengeler:
        if e['disarida'] is None:
            sr = e[kol]['seri']; j = sr['adim'].index(adim) + 1; m += 1
            for n, v in zip(np.asarray(sr['n'])[:j, :, i].sum(1), sr[ad][:j]):
                if n:
                    p += int(n) * v[i]; t += int(n)
    return dict(ort=p / t if t else None, denge=m)


def denetim(dengeler, lam, duvar, a):
    """§24.130 G'nin hücre denetimleri. Döner: hata listesi."""
    h = []; ic = [e for e in dengeler if e['disarida'] is None]
    if duvar == 'paralel':
        t = sum(int(np.asarray(e[kol]['seri']['takili']).sum()) for e in ic for kol in ('kontrol', 'sinanan'))
        if t:
            h.append(f'paralel duvarda yürüyüp yerinde kalan {t} birey-adım (0 olmalı)')
    elif lam == 4.0:
        p, n, _ = takili_pay(dengeler, 'sinanan', 0, a['W'])
        if not p:
            h.append(f'eski duvarda λ = 4 bellekli istilacıların takılı payı {p} ({n} denge; > 0 olmalı)')
    return h


def hucre(D, lam, E, gen, ks, a, klasor, parca, t2=None, sert=True):
    """Hücreyi E dengeye tamamlar (yeni, yarım ya da uzatılan). Kayıt noktası her denge; 96'dan sonra her len // 48 denge (Drive'a yazılan toplam;
    kopan oturumda en çok ~10 denge yinelenir, süresi bütçede kalır). t2: t2_oku çıktısı ya da None."""
    q = D.params(lam, ks['kucuk']); y = os.path.join(klasor, hucre_adi(lam, D.duvar)); yp = y[:-5] + '.parca.json'; dl = []; eski = None
    if not os.path.isdir(klasor):                                          # Drive bağı düşmüşse "dosya yok" sanılıp hücre baştan koşulmasın
        raise FileNotFoundError(errno.ENOENT, 'sonuç klasörü görünmüyor', klasor)
    for f in (y, yp):
        if var(f):
            d = hucre_oku(f, ks['tur'])
            fark = [k for k in ('kod', 'girdi', 'ayar', 'kucuk', 'ilk_tohum', 'lam', 'surum') if d['kosul'][k] != ks[k]] + [k for k in ORTAM_ESIT if not ks['kucuk'] and d['kosul']['ortam'].get(k) != ks['ortam'].get(k)]
            if fark:
                raise Dur(f'{os.path.basename(f)} başka kod, girdi ya da ortamla yazılmış {fark}; aynı klasörde sürdürülmez')
            if eski is None or len(d['dengeler']) >= len(dl):
                eski, dl = d['kosul'], d['dengeler']
    bitti = var(y) and len(hucre_oku(y)['dengeler']) >= E
    if bitti:
        return hucre_oku(y)
    ks = dict(eski or ks, E=E, surdurme=(eski or ks)['surdurme'] + ([dict(utc=simdi(), ilk_denge=len(dl))] if eski else []))
    if t2 is not None and ks['eski_kol'] is None:
        ks['eski_kol'] = dict(t2[1], ayni=None, fark=[], betimsel_fark={})
    t0 = time.time(); im = f'[{ks["tur"]} λ {et(lam)} {D.duvar}]'
    while len(dl) < E:
        e = len(dl); ek = ks['eski_kol']; alinabilir = ek is not None and t2 is not None and e < len(t2[0])
        if alinabilir and e >= YINELE and ek['ayni']:
            dl.append(t2[0][e]); continue
        parca.denge_oncesi(); k = denge_kos(D, q, gen, ks['ilk_tohum'] + e, a); dl.append(k)
        if alinabilir and e < YINELE and ek['ayni'] is not False:
            f = sayim_farki(k, t2[0][e]); ek['betimsel_fark'][str(k['tohum'])] = ek_fark(k, t2[0][e]); ek['fark'] += [f'{k["tohum"]}: {x}' for x in f]; ek['ayni'] = False if ek['fark'] else True if e == YINELE - 1 else None
            if ek['ayni'] is not None:
                satir(f"{im} T2 × 'kopya' ile {YINELE} dengelik bayt denetimi: {'aynı, kalan dengeleri alınır' if ek['ayni'] else 'FARKLI, kol baştan koşulur (DUR değil)'}")
        kalici = len(dl) % max(1, len(dl) // 48) == 0
        if kalici:
            yaz(yp, dict(kosul=ks, dengeler=dl, kopya_orani=None, denetim=[]))
        parca.isle(1, kalici)
        satir(f'{im} denge {e + 1}/{E} bitti ({(time.time() - t0) / 60:.1f} dk)')
    o = D.I.kopya_orani(dl, E); h = denetim(dl, lam, D.duvar, a)
    if not sert:
        o['karar'] = 'betimsel'; h = [x + ' (küçük; betimsel)' for x in h]
    d = dict(kosul=ks, dengeler=dl, kopya_orani=o, denetim=h if sert else [], denetim_kucuk=[] if sert else h); yaz(y, d); parca.isle(0, True)
    if var(yp):
        os.remove(yp)
    satir(f"{im} yazıldı: {len(dl)} denge; kopya oranı {o['karar']} {o['oran']:.5f}")
    hata_varsa(klasor, d, os.path.basename(y))
    return d


def hata_varsa(klasor, d, ad):
    if d['kopya_orani']['karar'] == 'DUR':
        for x in sorted(os.listdir(klasor)):
            if x.startswith(ON_EK):
                os.replace(os.path.join(klasor, x), os.path.join(klasor, GECERSIZ + x))
        raise SonDur(f'{ad}: kopya oranı sınır dışında (§24.122 C); sonuçlar {GECERSIZ} adıyla ayrıldı, açılmaz; yineleme yok, karar kullanıcının')
    if d['denetim']:
        raise Dur(f"{ad}: {'; '.join(d['denetim'])} (§24.130 G)")


# ------------------------------------------------------------------ bütçe
def birim(liste):
    return sum(float(x['sure_s']) for x in liste) / 3600 * BIRIM_SAAT


class Parca:
    """parcalar_duvar.json: üç turun ortak bütçesi. Her başlatma bir parça; süre her dengeden ve kapıdan sonra yazılır. bitis: bitti, ariza, butce, dur
    (kesik: yalnızca --kucuk); None: koptu ya da öldürüldü. kalici: bu parçada koşulup dosyaya yazılmış denge sayısı (Ek 5 m. 2)."""

    def __init__(self, kok, tur, klasor, kayit, en_cok=None):
        self.yol = os.path.join(kok, PARCALAR); self.liste = parcalar(kok); n = sum(x['tur'] == 'karar' for x in self.liste)
        if tur == 'karar' and n >= EN_COK_PARCA:
            raise Butce(f'karar turu {n} parça = {EN_COK_PARCA}')
        self.en_cok = None; self.denge_oncesi(); self.en_cok = en_cok; self.t0 = time.time()
        self.liste.append(dict(tur=tur, klasor=klasor, baslama_utc=simdi(), son_utc=simdi(), sure_s=0.0, denge=0, kalici=0, bitis=None, neden=None, **kayit)); yaz(self.yol, self.liste)

    def denge_oncesi(self):
        if birim(self.liste) >= BIRIM_SINIRI:
            raise Butce(f'~{birim(self.liste):.2f} birim ≥ {BIRIM_SINIRI:g}; yeni denge başlamaz')
        if self.en_cok is not None and self.liste[-1]['denge'] >= self.en_cok:
            raise Durak

    def isle(self, denge=1, kalici=False):
        x = self.liste[-1]; x.update(son_utc=simdi(), sure_s=time.time() - self.t0, denge=x['denge'] + denge)
        if kalici:
            x['kalici'] = x['denge']
        yaz(self.yol, self.liste)

    def bitir(self, bitis, neden=None):
        """Parçanın nasıl bittiği. Yazılamazsa (Drive) parça kopmuş sayılır; asıl sonucu örtmez."""
        self.liste[-1].update(bitis=bitis, neden=neden)
        try:
            self.isle(0)
        except OSError as e:
            satir(f'parça kaydı yazılamadı ({e}); parça kopmuş sayılır')


def parcalar(kok):
    y = os.path.join(kok, PARCALAR); L = yukle(y) if var(y) else []
    for i, x in enumerate(L):
        zorunlu(x, ('tur', 'klasor', 'sure_s', 'denge', 'kalici', 'bitis', 'ortam', 'oturum', 'baslama_utc'), f'{PARCALAR}[{i}]')
    return L


def teknik_son(liste, ad):
    """Ek 5 m. 2: `ad` klasörünün parçalarında üçüncü teknik arıza ya da sonda üst üste iki boş parça. Döner: neden ya da None."""
    P = [x for x in liste if x['klasor'] == ad]; n = sum(x['bitis'] == 'ariza' for x in P); s = P[-EN_COK_BOS:]
    if n >= EN_COK_ARIZA:
        return f'{n} teknik arıza (sınır {EN_COK_ARIZA})'
    if len(s) == EN_COK_BOS and all(x['bitis'] is None and not x['kalici'] for x in s):
        return f'üst üste {EN_COK_BOS} parça koptu ve yeni denge yazmadı'
    return None


def son_yaz(klasor, durum, neden=''):
    """Karar turunun sonu, bir kez; üzerine yazılmaz."""
    y = os.path.join(klasor, SON)
    if not var(y):
        yaz(y, dict(durum=durum, neden=neden, utc=simdi()))


def son_oku(klasor):
    """Döner: son kaydı ya da None. Tanınmayan kayıt DUR."""
    y = os.path.join(klasor, SON)
    if not var(y):
        return None
    d = yukle(y); zorunlu(d, ('durum', 'neden', 'utc'), SON)
    if d['durum'] not in CIKIS:
        raise Dur(f"{SON}: tanınmayan son {d['durum']!r}")
    return d


# ------------------------------------------------------------------ kısa ufuk kapısı, iki duvarda (§24.122 B; §24.130 G ve Ek 4 (a))
def incele(D, ad, lam, kucuk, pay, taklit, ilerle):
    """kapi_kisa.incele'nin aynısı, duvarlı motorla (14–24 çıkan tek iş)."""
    import kapi_kisa as KK
    oz = KK.olc(D, lam, kucuk, None, 2 * KK.KISA_TUR, 0, False, ilerle); d12 = dunya(degistir=KK.OLUM)[ad]; d11 = v11_dunyasi(ad, KK.OLUM, taklit)
    dz = KK.olc(d12, lam, kucuk, None, 2 * KK.KISA_TUR, 0, False, ilerle); dg = KK.olc(d12, 4.0, kucuk, d11, KK.KISA_TUR, 0, False, ilerle)
    r = dict(lam=lam, ozgun_240=oz['kisa']['ilk_240'], ozgun_480=oz['kisa']['uyumsuz'], duzeltilmis_480=dz['kisa']['uyumsuz'], duzeltilmis_v11_240=dg['kisa']['v11'], kapi_payi=pay)
    if r['ozgun_240'] != pay or r['duzeltilmis_v11_240'] < KK.KISA_GUC:
        return dict(r, durum='DUR')
    return dict(r, durum='kapandi' if r['duzeltilmis_480'] <= KK.INCELEME_GECER else 'kapanmadi')


def kapi(W, klasor, kod, ort, kucuk, parca, taklit=False):
    """Klasör başına bir kez. Karar verilmiş kapı yinelenmez (belirlenimci); kopan ya da teknik arızalı kapı baştan koşulur, sayısını teknik_son sınırlar (Ek 5)."""
    import kapi_kisa as KK
    y = os.path.join(klasor, KAPI_KAYDI); oa = {k: ort.get(k) for k in ORTAM_ESIT}
    k = yukle(y) if var(y) else dict(kod=kod, ortam=oa, kucuk=bool(kucuk), denemeler=[], karar=None)
    if k['kod'] != kod or k['kucuk'] != bool(kucuk) or (not kucuk and k['ortam'] != oa):
        raise Dur(f'{KAPI_KAYDI} başka kod ya da ortamla yazılmış; kayıt değiştirilmedi')
    if k['karar'] == 'gecti':
        return k
    if k['karar'] is not None:
        raise SonDur(f"KAPI: {k['karar']} {k['duvar']}; koşu başlamaz, karar kullanıcının (§24.122)")
    k['denemeler'].append(dict(utc=simdi())); yaz(y, k); k['duvar'] = {}; k['olcum'] = {}

    def ilerle(m):
        parca.isle(0); satir(m)
    for ad, D in W.items():
        v = v11_dunyasi(ad, (), taklit); m = {L: KK.olc(D, L, kucuk, v if i == 0 else None, yaz=ilerle) for i, L in enumerate(KAPI_LAMBDALAR)}
        s, neden, L = KK.karar(m); inc = []; temizle(dict(v=v))
        while s == 'incele' and len(inc) < 2:                             # DUR en çok bir kez yinelenir (§24.117 Ek 2 m. 4)
            inc.append(incele(D, ad, L, kucuk, m[L]['kisa']['uyumsuz'], taklit, ilerle))
            if inc[-1]['durum'] != 'DUR' or len(inc) == 2:
                s = 'gecti_sinirli' if inc[-1]['durum'] == 'kapandi' else 'baslamaz'
        k['duvar'][ad] = dict(karar=s, neden=neden, inceleme=inc); k['olcum'][ad] = {et(x): z for x, z in m.items()}
        for x, z in m.items():
            satir(f"KAPI {ad} λ {et(x)}: 10 adım {z['kisa']['uyumsuz']}/{z['kisa']['cift']} (sürüm 11 toplu {z['kisa']['v11']}); bir adım {z['bir']['uyumsuz']}/{z['bir']['cift']}, "
                  f"açıklanamayan {z['bir']['aciklanamayan']} (bedel {z['bir']['bedel']}, sürüm 11 toplu {z['bir']['v11']})")
        satir(f'KAPI {ad}: {s} {neden or ""}')
    k['karar'] = 'gecti' if all(x['karar'] in ('gecti', 'gecti_sinirli') for x in k['duvar'].values()) else 'gecmedi'; yaz(y, k); parca.isle(0)
    if k['karar'] != 'gecti':
        raise SonDur(f"KAPI: {({a: x['karar'] for a, x in k['duvar'].items()})}; koşu başlamaz, yineleme yok (belirlenimci), karar kullanıcının")
    return k


# ------------------------------------------------------------------ ölçü, aralık, sınıflar (§24.130 C, E; Ek 3; Ek 4 (c))
def toplamlar(d, W, n=None):
    """Denge başına (ΣS, ΣK), içerideki dengeler. n: yalnızca ilk n denge."""
    ic = [e for e in d['dengeler'][:n] if e['disarida'] is None]
    al = lambda kol: np.array([sum(x[0] for x in e[kol]['seri']['n'][e[kol]['seri']['adim'].index(W)]) for e in ic], float)
    return al('sinanan'), al('kontrol')


def delta(S, K, W):
    """(1000/W)·ln(max(ΣS; 0,5) / ΣK); ΣK = 0 ise nan."""
    S, K = np.asarray(S, float), np.asarray(K, float)
    return 1000.0 / W * np.log(np.maximum(S, 0.5) / np.where(K > 0, K, np.nan))


def cekim(S, K, W, tohum):
    """Dengeler üzerinde yüzdelik bootstrap; iki kol aynı dengeden birlikte. İki duvar bağımsız çekilir (§24.130 A, D: eşleşme varsayılmaz)."""
    i = np.random.default_rng(tohum).integers(0, len(S), (BOOT, len(S)))
    return delta(S[i].sum(1), K[i].sum(1), W)


def sinif(ga_e, ga_p, ga, gb, d=DELTA):
    """E'nin tablosu, ilk uyan."""
    if not np.all(np.isfinite([*ga_e, *ga_p, *ga, *gb])):
        return 'ayırt edilemedi'
    if (ga_e[0] > 0 and ga_p[1] < 0) or (ga_e[1] < 0 and ga_p[0] > 0):
        return 'var (işaret)'
    if -d <= ga[0] and ga[1] <= d:
        return 'yok'
    return 'var' if gb[0] > 0 or gb[1] < 0 else 'ayırt edilemedi'


def lam_oku(L, eski, par, W):
    """Bir λ'nın ölçüsü ve sınıfı. İki duvarda aynı sayıda denge (uzatma yarıda kaldıysa küçüğü). Döner: (kayıt, D'nin çekilişleri ya da None)."""
    n = min(len(eski['dengeler']), len(par['dengeler'])); r = dict(denge=n); B = {}; il = SIRA.index(L)
    for j, (ad, d) in enumerate((('eski', eski), ('paralel', par))):
        S, K = toplamlar(d, W, n); dis = n - len(S); x = cekim(S, K, W, [BOOT_TOHUM, il, j]) if len(S) else np.full(BOOT, np.nan)
        B[ad] = x; r[ad] = dict(S=int(S.sum()), K=int(K.sum()), disarida=dis, tukenen=int((S == 0).sum()), tukenen_kontrol=int((K == 0).sum()),
                                Delta=float(delta(S.sum(), K.sum(), W)), GA90=[float(v) for v in np.quantile(x, [.05, .95])])
    D = B['paralel'] - B['eski']; ga, gb = np.quantile(D, [.05, .95]), np.quantile(D, [.05 / N_LAM, 1 - .05 / N_LAM])
    r.update(D=r['paralel']['Delta'] - r['eski']['Delta'], GA90=[float(v) for v in ga], Bonferroni=[float(v) for v in gb], yari_genislik=float((ga[1] - ga[0]) / 2),
             dislanan_oran=float(np.exp(np.max(np.abs(ga)))), en_az=[ad for ad in DUVARLAR if r[ad]['S'] < 10])
    neden = [f'{ad}: {r[ad]["disarida"]}/{n} denge dışarıda' for ad in DUVARLAR if r[ad]['disarida'] > n / 10] + [f'{ad}: ΣK = 0' for ad in DUVARLAR if not np.all(np.isfinite(B[ad]))]
    r.update(neden=neden, sinif='ayırt edilemedi' if neden else sinif(r['eski']['GA90'], r['paralel']['GA90'], ga, gb))
    return r, None if neden else D


def olumlu(r):
    """Ek 3 m. 2 (a): λ = 4 'var' (ya da 'var (işaret)') ve D < 0."""
    return r['sinif'].startswith('var') and r['D'] < 0


def egilim(cek, nokta):
    """λ = 4 dışındaki altı D'ye log₄λ'ya karşı ağırlıksız en küçük kareler; ölçü 5 × eğim. Biri eksikse okunmaz."""
    L = sorted(E_PLAN)[:6]
    if any(cek.get(x) is None for x in L):
        return dict(sinif='okunmadı', eksik=[et(x) for x in L if cek.get(x) is None])
    x = np.log(L) / np.log(4); w = 5 * (x - x.mean()) / ((x - x.mean()) ** 2).sum(); b = sum(a * cek[l] for a, l in zip(w, L)); ga = np.quantile(b, [.05, .95])
    return dict(degisim=float(sum(a * nokta[l] for a, l in zip(w, L))), GA90=[float(v) for v in ga],
                sinif='yok' if -DELTA <= ga[0] and ga[1] <= DELTA else 'var' if ga[0] > 0 or ga[1] < 0 else 'ayırt edilemedi')


CUMLE = {'1': "Bu sınama duvarın bilinen etkisini göremedi; öbür λ'lar hakkında bir şey söylemez. Öneri: zincir başlamaz; neden aranır, karar kullanıcının",
         '1a': "Duvar λ = 4'te önemli, ama bilinen yönün tersine. Öbür λ'lar okunmaz; karar kullanıcının",
         '2': "A0B0 genomlarında, dolu gölette duvarın önemli etkisi yalnızca λ = 4'te. Öneri: zincir eski duvarla; AS-48 gerekçeli sınırlılık adayı",
         '3': "Belleğin dolu göletteki değeri, λ = 4 dışında da duvar kuralına bağlı. Öneri: yeni duvarlı ayrı zincir ya da evrim pilotu zincirden önce kararlaştırılır",
         '4': "Etki gösterilemedi, dışlanamadı da. Öneri: zincir eski duvarla başlayabilir; duvar duyarlılığı raporun ana sınırlılığı"}
KAPSAM = 'Kapsam: genomlar eski duvarla ve seyrek sınamada seçildi. "Yok", evrimde de fark olmayacağını göstermez. "Var", etkinin 1,5 kattan büyük olduğunu söylemez.'
LAM1 = "λ = 1'de belleğin kazanıp kaybetmesinin duvara bağlı olup olmadığı ayırt edilemedi."


def tablo_f(r, eg):
    """r: {λ: lam_oku kaydı} (eksik λ yok). Döner: (satır, eksik λ'lar, ek cümleler). Eksik λ 'ayırt edilemedi' sayılır (Ek 3 m. 2 (b))."""
    if 4.0 not in r:
        raise Dur('λ = 4 yok: olumlu denetim yapılamadı, hiçbir λ okunmaz')
    if not olumlu(r[4.0]):
        return ('1a' if r[4.0]['sinif'].startswith('var') else '1'), [], []
    alti = {L: r[L]['sinif'] if L in r else 'ayırt edilemedi' for L in E_PLAN if L != 4.0}; eksik = [et(L) for L in sorted(alti) if L not in r]; ek = []
    s = '3' if any(x.startswith('var') for x in alti.values()) or eg['sinif'] == 'var' else '2' if set(alti.values()) == {'yok'} and eg['sinif'] == 'yok' else '4'
    if s in '24' and alti[1.0] == 'yok':                                   # Ek 3 m. 2 (c)
        a, b = r[1.0]['eski']['GA90'], r[1.0]['paralel']['GA90']
        if not (min(a[0], b[0]) > 0 or max(a[1], b[1]) < 0):
            ek.append(LAM1)
    return s, eksik, ek


# ------------------------------------------------------------------ uzatma (Ek 3 m. 3)
def uzatma_plani(klasor, a):
    """Bir kez yazılır; yalnızca genişliğe bakar. Döner: ucuzdan pahalıya [dict(lam, E, yari_genislik, ek, hedef)]."""
    y = os.path.join(klasor, UZATMA)
    if not var(y):
        pl = []
        for L in sorted(E_PLAN):
            if L == 4.0:
                continue
            e, p = (hucre_oku(os.path.join(klasor, hucre_adi(L, d))) for d in DUVARLAR); r, _ = lam_oku(L, e, p, a['W']); E, g = r['denge'], r['yari_genislik']
            ust = TOHUMLAR['karar'][1] - TOHUMLAR['karar'][0] + 1
            ek = 0 if r['neden'] or not math.isfinite(g) or g <= TETIK else min(math.ceil(E * (g / HEDEF) ** 2 - 1e-9), ust) - E
            pl.append(dict(lam=L, E=E, yari_genislik=g, ek=ek, hedef=E + ek, neden=r['neden']))
        yaz(y, dict(plan=sorted(pl, key=lambda x: (x['ek'], x['lam'])), utc=simdi()))
    return yukle(y)['plan']


# ------------------------------------------------------------------ oturum, künye, klasör
def oturum_denetimi(a, jax_simdi):
    """J4 GEÇTİ olan, bu kodun iziyle bağlı oturum (§24.130 H; kapi_J4'ün kuralı) ve eklenti kaydı. Döner: parça kaydına girecek sözlük."""
    ot = KJ.oturum_kimligi(); k = KJ.oturum_kapisi(a.j0, a.jkok, a.kucuk, jax_simdi, ot); jk = os.path.join(a.jkok, k['j0']['klasor'])
    for x in k['j2_izleri']:
        z = yukle(os.path.join(jk, x)); fark = [f for f, o in kod_ozetleri().items() if (z.get('kod') or {}).get(f) != o]
        if fark or z.get('kip') != 'duvar':
            raise Dur(f"{x}: J2 izi bu kodun izi değil (kip {z.get('kip')!r}, farklı {fark}); iz bu kod için baştan (§24.122 Ek)")
    try:
        ek = KO.eklenti_kaydi(a.eklenti, ot, simdi(), k['j0'], a.kucuk)
    except KO.Dur as e:
        raise Dur(str(e))
    return dict(kimlik=ot, eklenti=ek, **k)


def kod_ozetleri():
    """Ölçümü belirleyen dosyalar (kapi_J4 ve kapi_okuma dışında; onlar BEKLENEN ile denetlenir)."""
    return {f: ozet(os.path.join(_BURA, f)) for f in BEKLENEN if not f.startswith(('kapi_J4', 'kapi_okuma'))} | {'o6_duvar.py': ozet(os.path.abspath(__file__))}


def kod_denetimi():
    fark = {f: ozet(os.path.join(_BURA, f)) if os.path.exists(os.path.join(_BURA, f)) else 'YOK' for f, h in BEKLENEN.items()}; fark = {f: h for f, h in fark.items() if h != BEKLENEN[f]}
    if fark:
        raise Dur(f'kod özeti KOD_LISTESI.md ile aynı değil: {fark}')


def ortam_denetimi(o, kucuk):
    h = [] if kucuk else [f'{k} {o[k]!r}' for k, iyi in (('platform', o['platform'] == 'gpu'), ('kart', o['kart'] == KART), ('xla_flags', DET_BAYRAK in str(o['xla_flags']).split())) if not iyi]
    if h:
        raise Dur('ortam: ' + '; '.join(h) + f' (beklenen gpu, {KART}, {DET_BAYRAK})')


def kalan_denge(klasor):
    """Karar planından bu klasörde henüz koşulmamış, yeni ölçülecek denge sayısı (T2 × 'kopya'dan alınanlar düşülür)."""
    t = 0
    for L in SIRA:
        for w in DUVARLAR:
            y = os.path.join(klasor, hucre_adi(L, w)); d = max((hucre_oku(f) for f in (y, y[:-5] + '.parca.json') if var(f)), key=lambda x: len(x['dengeler']), default=None)
            ek = d and d['kosul']['eski_kol']; al = 48 - YINELE if w == 'eski' and L in T2K and not (ek and ek['ayni'] is False) else 0
            t += max(0, E_PLAN[L] - al - sum(e['kaynak'] == 'bu' for e in (d['dengeler'] if d else ())))
    return t


def klasor_sec(a):
    """karar_2 yalnızca karar'da yinelenebilir bir DUR ya da çökme kaydı varken; kayıtlı klasör yeniden kullanılmaz (§24.130 H; §24.125 Ek 2)."""
    k = os.path.join(a.cikti, a.tur if a.tur == 'karar' else f"{a.tur}_{a.ilk_tohum or TOHUMLAR[a.tur][0]}_{ozet(os.path.abspath(__file__))[:8]}")
    dk = lambda x: yukle(os.path.join(x, DURLAR)) if var(os.path.join(x, DURLAR)) else None
    if a.yineleme:
        d = dk(k)
        if a.tur != 'karar' or not d or not d['yinelenebilir']:
            raise Dur(f'--yineleme: {k} klasöründe yinelenebilir bir DUR ya da çökme kaydı yok ({d and d["neden"]}); karar kullanıcının')
        L = parcalar(a.cikti); n = sum(x['denge'] for x in L); plan = kalan_denge(k + '_2')
        if n and not a.onay_butce and birim(L) + birim(L) / n * plan > BIRIM_SINIRI:
            raise Dur(f'yinelemenin kestirimi ~{birim(L) / n * plan:.1f} birim, kalan {BIRIM_SINIRI - birim(L):.1f}: başlamadan kullanıcıya sorulur (Ek 3 m. 4; onaydan sonra --onay_butce)')
        k += '_2'
    d = dk(k); pd = [x for x in parcalar(a.cikti) if x['klasor'] == os.path.basename(k) and x['bitis'] == 'dur']
    if pd and not d:                                                       # dur.json yazılamamış ya da elle kaldırılmış
        d = dict(neden=f'{DURLAR} yok ama parça kaydı DUR: {pd[-1].get("neden")}', utc=pd[-1]['baslama_utc'], yinelenebilir=False)
    if d:
        raise SonDur(f"{k} kapalı: {d['neden']} ({d['utc']}); " + ('neden giderilince --yineleme ile yeni klasörde en çok bir kez' if d['yinelenebilir'] and not a.yineleme else 'karar kullanıcının'))
    taninan = {KAPI_KAYDI, OLUMLU, UZATMA, OKUMA, SON} | {hucre_adi(L, w)[:-5] + e for L in SIRA for w in DUVARLAR for e in ('.json', '.parca.json')}
    yab = [x for x in sorted(os.listdir(k)) if x.removesuffix('.tmp') not in taninan] if os.path.isdir(k) else []
    if yab:
        raise Dur(f'{k}: tanınmayan dosya {yab[:5]}; açılmadı')
    return k


def kos(a, argv, taklit=False):
    kod_denetimi()
    import kunye_ortak as ko
    o = ko.ortam(); ortam_denetimi(o, a.kucuk); ay = dict(KUCUK if a.kucuk else AYAR); karar_ = a.tur == 'karar'; sert = not a.kucuk or a.kapili
    if karar_ and not a.kucuk and (a.lambdalar or a.E or a.ilk_tohum):
        raise Dur('karar turunda λ kümesi, denge sayısı ve tohum kilitli (§24.130 Ek 3)')
    if not karar_ and not (a.lambdalar and a.E):
        raise Dur(f'{a.tur} turu --lambdalar ve --E ister')
    if a.tur == 'kesif' and not any(var(os.path.join(a.cikti, k, OKUMA)) for k in ('karar', 'karar_2')):
        raise Dur('keşif yalnızca karar okumasından sonra (§24.130 Ek 2)')
    lams = [next((L for L in SIRA if abs(L - float(x)) / L <= 1e-5), None) for x in a.lambdalar.split(',')] if a.lambdalar else list(SIRA)
    if None in lams or len(set(lams)) != len(lams):
        raise Dur(f'--lambdalar {a.lambdalar!r}: kanonik λ değil ya da yinelenmiş')
    lams = [L for L in SIRA if L in lams]; ilk = a.ilk_tohum or TOHUMLAR[a.tur][0]; Es = {L: a.E or E_PLAN[L] for L in lams}
    for E in Es.values():
        tohum_denetimi(a.tur, ilk, E)
    ot = None if a.kucuk and not a.jkok else oturum_denetimi(a, o['jax']); klasor = klasor_sec(a); kod = kod_ozetleri(); sd = son_oku(klasor) if karar_ else None
    if sd:
        satir(f"koşu daha önce bitti ({sd['durum']}: {sd['neden'] or 'tamam'}); ölçülmez"); return CIKIS[sd['durum']]
    if karar_ and var(os.path.join(klasor, OKUMA)):
        raise Dur(f'{OKUMA} var ama {SON} yok: okunmuş karar turu sürdürülmez (§24.130 Ek 5 m. 1)')
    W = dunya(); I = W['eski'].I; gen = {L: I.genomlar(a.girdi, L) for L in lams}; t2 = {}
    for L in (set(lams) & set(T2K) if karar_ and (a.t2kopya or not a.kucuk) else ()):
        t2[L] = t2_oku(os.path.join(a.t2kopya or '', T2K[L][0]), T2K[L][1], gen[L][1], L, ay, a.kucuk, uzaklik_ust(I.oe, W['eski'].params(L, a.kucuk)))
    for f in sorted(glob.glob(os.path.join(klasor, ON_EK + '*.json'))):    # biten hücrenin denetimi de geçmiş olmalı
        if '.parca.' not in f:
            hata_varsa(klasor, hucre_oku(f, a.tur), os.path.basename(f))
    if karar_ and var(os.path.join(klasor, OLUMLU)) and not yukle(os.path.join(klasor, OLUMLU))['gecti']:
        son_yaz(klasor, 'olumlu_gecmedi'); satir('olumlu denetim önceki çağrıda geçmedi; koşulmaz'); return 4
    if karar_ and set(lams) == set(SIRA) and var(os.path.join(klasor, UZATMA)):
        hedef = {4.0: Es[4.0]} | {x['lam']: x['hedef'] for x in uzatma_plani(klasor, ay)}
        if all(len(hucre_oku(os.path.join(klasor, hucre_adi(L, w)))['dengeler']) >= E for L, E in hedef.items() for w in DUVARLAR):
            son_yaz(klasor, 'bitti'); satir('bütün hücreler ve uzatma tamam; bitti'); return 0

    def teknik_bitir(neden):
        if karar_:
            son_yaz(klasor, 'teknik', neden)
        satir(f"TEKNİK SON: {neden}; koşu biter" + (", tamamlanmış λ'lar okunur (F, 5. satır)" if karar_ else '')); return CIKIS['teknik']
    ts = teknik_son(parcalar(a.cikti), os.path.basename(klasor))
    if ts:
        return teknik_bitir(ts)
    satir(f"jax {o['jax']}, kart {o['kart']} ({o['platform']}), XLA_FLAGS '{o['xla_flags']}', tur {a.tur}, kod {kod}")
    os.makedirs(klasor, exist_ok=True); cikis = 0
    try:
        parca = Parca(a.cikti, a.tur, os.path.basename(klasor), dict(ortam=o, oturum=ot, argv=list(argv), kod=kod), a.en_cok_denge)
    except Butce as e:
        if karar_:
            son_yaz(klasor, 'butce', str(e))
        raise
    try:
        if sert:
            kapi(W, klasor, kod, o, a.kucuk, parca, taklit); temizle(W)

        def ks(L, w):
            return dict(surum=SURUM, tur=a.tur, duvar=w, motor=dict(dosya=MOTOR, ozet=kod[MOTOR], duvar=DUVARLAR[w]), lam=L, lam_dizge=et(L), kod=kod, girdi=gen[L][1], ortam=o,
                        ayar=json.loads(json.dumps(ay)), E=0, ilk_tohum=ilk, kucuk=bool(a.kucuk), eski_kol=None, surdurme=[], baslama_utc=simdi())
        tamamla = lambda L, E: {w: hucre(D, L, E, gen[L][0], ks(L, w), ay, klasor, parca, t2.get(L) if w == 'eski' else None, sert) for w, D in W.items()}
        for L in lams:
            h = tamamla(L, Es[L]); temizle(W)
            if karar_ and L == 4.0:
                g = olumlu(lam_oku(L, h['eski'], h['paralel'], ay['W'])[0]); yaz(os.path.join(klasor, OLUMLU), dict(gecti=bool(g), utc=simdi()))
                satir('olumlu denetim ' + ('geçti' if g else "GEÇMEDİ: öbür λ'lar koşulmaz (§24.130 E)"))
                if not g:
                    son_yaz(klasor, 'olumlu_gecmedi'); cikis = 4; break
        if karar_ and set(lams) == set(SIRA) and not cikis:
            for x in uzatma_plani(klasor, ay):
                satir(f"uzatma λ {et(x['lam'])}: yarı genişlik {x['yari_genislik']:.3f}, eklenecek {x['ek']}" + (f" ({'; '.join(x['neden'])})" if x['neden'] else ''))
                tohum_denetimi('karar', ilk, x['hedef'])
                for E in [*range(x['E'] + BLOK, x['hedef'], BLOK), x['hedef']] if x['ek'] else ():
                    tamamla(x['lam'], E)
                temizle(W)
            son_yaz(klasor, 'bitti')
    except Butce as e:
        parca.bitir('butce', str(e))
        if karar_:
            son_yaz(klasor, 'butce', str(e))
        raise
    except Durak:
        parca.bitir('kesik'); satir('denge sınırı doldu; kayıt noktasından sürdürülür'); return 0
    except BrokenPipeError:                                                # çıktı borusu kapandı: oturum koptu; kayıt bırakılmaz (Ek 5 m. 2)
        raise
    except Exception as e:
        neden = f'{type(e).__name__}: {e}'[:800]
        if teknik(e, klasor):                                              # klasör açık kalır
            parca.bitir('ariza', neden); ts = teknik_son(parca.liste, os.path.basename(klasor)); satir(f'TEKNİK ARIZA: {neden}')
            if ts:
                return teknik_bitir(ts)
            satir(f"klasör açık; aynı komutla sürer ({sum(x['bitis'] == 'ariza' for x in parca.liste if x['klasor'] == os.path.basename(klasor))}/{EN_COK_ARIZA})"); return 5
        try:                                                               # DUR, kod hatası ya da tanınmayan hata: klasör kapanır, hiçbir λ okunmaz
            yaz(os.path.join(klasor, DURLAR), dict(neden=neden, yinelenebilir=not isinstance(e, SonDur) and not a.yineleme, utc=simdi()))
        except OSError as e2:
            satir(f'{DURLAR} yazılamadı ({e2}); klasör kapalı sayılır, aynı komut yeniden çağrılmaz')
        parca.bitir('dur', neden); raise
    parca.bitir('bitti'); satir('bitti'); return cikis


# ------------------------------------------------------------------ okuma
def butunluk(klasor, kucuk):
    """§24.130 G, künye ve koşunun sonu (Ek 5 m. 1). Döner: {λ: (eski, paralel)}."""
    if var(os.path.join(klasor, DURLAR)) or glob.glob(os.path.join(klasor, GECERSIZ + '*')):
        raise Dur(f'{klasor}: DUR kaydı ya da geçersiz sayılmış sonuç var; okunmaz')
    sd = son_oku(klasor)
    if sd is None:
        raise Dur(f'{klasor}: koşu kesin bitmemiş ({SON} yok); okunmaz. Önce koşu komutu (Hücre C) aynen yeniden çağrılır (§24.130 Ek 5 m. 1)')
    H = {}; ilk = None
    for L in SIRA:
        y = [os.path.join(klasor, hucre_adi(L, w)) for w in DUVARLAR]
        if not all(map(var, y)):
            continue
        H[L] = tuple(hucre_oku(f, 'karar') for f in y)
        for f, d in zip(y, H[L]):
            k = d['kosul']; ilk = ilk or k; ad = os.path.basename(f)
            if k['kod'] != ilk['kod'] or k['kod'].get('o6_duvar.py') != ozet(os.path.abspath(__file__)) or k['kod'].get(MOTOR) != BEKLENEN[MOTOR]:
                raise Dur(f'{ad}: kod özeti farklı')
            if k['ayar'] != ilk['ayar'] or k['kucuk'] != bool(kucuk) or any(k['ortam'].get(x) != ilk['ortam'].get(x) for x in ORTAM_ESIT):
                raise Dur(f'{ad}: ayar, kucuk ya da ortam farklı (tür (1))')
            if d['denetim'] or d['kopya_orani']['karar'] not in (('gecti', 'denetlenemedi', 'betimsel') if kucuk else ('gecti', 'denetlenemedi')):
                raise Dur(f"{ad}: denetim {d['denetim']}, kopya oranı {d['kopya_orani']['karar']}")
            if not kucuk and (len(d['dengeler']) < E_PLAN[L] or k['ilk_tohum'] != TOHUMLAR['karar'][0]):
                raise Dur(f"{ad}: {len(d['dengeler'])} denge < plan {E_PLAN[L]} ya da ilk tohum {k['ilk_tohum']}")
        if H[L][0]['kosul']['girdi'] != H[L][1]['kosul']['girdi']:
            raise Dur(f'λ {et(L)}: iki duvarın girdisi farklı')
        h = [x for d, w in zip(H[L], DUVARLAR) for x in denetim(d['dengeler'], L, w, d['kosul']['ayar'])] if not kucuk else []
        if h:
            raise Dur(f'λ {et(L)}: ' + '; '.join(h))
    if not H:
        raise Dur(f'{klasor}: iki duvarı da bitmiş λ yok')
    if sd['durum'] == 'bitti' and len(H) != len(SIRA):
        raise Dur(f"{SON} 'bitti' diyor ama {len(H)}/{len(SIRA)} λ var")
    if not kucuk:
        y = os.path.join(klasor, KAPI_KAYDI); k = yukle(y) if var(y) else {}
        if k.get('karar') != 'gecti' or set(k.get('duvar', ())) != set(DUVARLAR) or k.get('kod') != ilk['kod']:
            raise Dur(f'{KAPI_KAYDI}: kapı iki duvarda geçmiş değil')
        P = [x for x in parcalar(os.path.dirname(os.path.abspath(klasor))) if x['klasor'] == os.path.basename(klasor)]
        if not P or any(not x['oturum'] or x['oturum']['j0']['kimlik'] != P[0]['oturum']['j0']['kimlik'] for x in P):
            raise Dur(f"{PARCALAR}: J4 kapısı kaydı olmayan ya da başka J0'lı parça")
    return H


def betimsel(L, h, a, t2_klasor):
    """Karara girmez: takılı pay, çarpma, N, W = 500 ve 2000, T2'nin ölçüsü (denge başına logaritma), T2'nin karşılığı."""
    n = min(len(d['dengeler']) for d in h); r = {}
    log = lambda S, K, W: float(np.mean(1000 / W * np.log(np.maximum(S, .5) / np.maximum(K, .5)))) if len(S) else float('nan')
    for w, d in zip(DUVARLAR, h):
        dl = d['dengeler'][:n]; x = r[w] = dict(N_ort=float(np.mean([e['N_ort'] for e in dl])), eski_kol=d['kosul']['eski_kol'], kopya_orani=d['kopya_orani']['oran'], takili={}, W={})
        for ad, kol, i in (('bellekli istilacı', 'sinanan', 0), ('belleksiz istilacı', 'kontrol', 0), ('yerleşik', 'kontrol', 1)):
            p, m, _ = takili_pay(dl, kol, i, a['W']); x['takili'][ad] = dict(pay=p, denge=m)
            x.setdefault('enerji', {})[ad], x.setdefault('uzaklik', {})[ad] = (olcu_ort(dl, kol, i, z, a['W']) for z in ('E', 'uzaklik'))   # yalnızca JSON'a
        for W in (a['W'],) + tuple(a['W_betimsel']):
            S, K = toplamlar(d, W, n); x['W'][str(W)] = dict(Delta=float(delta(S.sum(), K.sum(), W)), tukenen=int((S == 0).sum()), T2_olcusu=log(S, K, W))
    y = os.path.join(t2_klasor or '', f'istila_lam{et(L)}_belleksiz.json')
    if t2_klasor and L in (1 / 64, 1 / 16) and var(y):          # Ek m. 3: yavru kuralı farkı, tür (2)
        S, K = toplamlar(yukle(y), a['W']); r['T2'] = dict(Delta=float(delta(S.sum(), K.sum(), a['W'])), tukenen=int((S == 0).sum()), denge=len(S))
    return r


def oku(a):
    klasor = os.path.join(a.cikti, 'karar_2' if a.yineleme else 'karar'); H = butunluk(klasor, a.kucuk); ay = next(iter(H.values()))[0]['kosul']['ayar']; r, cek = {}, {}
    for L, h in H.items():
        r[L], cek[L] = lam_oku(L, *h, ay['W'])
        if L == 4.0 and not olumlu(r[L]):
            break
    y = os.path.join(klasor, OLUMLU); sd = son_oku(klasor)                   # kayıt yazılamadan bütçe ya da teknik son: aynı işlevle burada hesaplanır (Ek 5 m. 3)
    if 4.0 in r and (yukle(y)['gecti'] != olumlu(r[4.0]) if var(y) else sd['durum'] not in ('butce', 'teknik')):
        raise Dur(f'{OLUMLU} yok ya da yeniden hesapla uyuşmuyor')
    tam = 4.0 in r and olumlu(r[4.0]); eg = egilim(cek, {L: x['D'] for L, x in r.items()}) if tam else dict(sinif='okunmadı'); s, eksik, ek = tablo_f(r, eg)
    b = {L: betimsel(L, H[L], ay, a.t2) for L in r}; anahtar = lambda d: {et(L): v for L, v in d.items()}
    yaz(os.path.join(klasor, OKUMA), dict(kural='§24.130 C, E, F; Ek 3, Ek 4, Ek 5', son=sd, delta=DELTA, satir=s, eksik=eksik, cumle=CUMLE[s], ek=ek, kapsam=KAPSAM, egilim=eg, tablo=anahtar(r), betimsel=anahtar(b), utc=simdi(), surum=SURUM))
    g = lambda v: f'[{v[0]:+.3f}; {v[1]:+.3f}]'
    for L in sorted(r):
        x = r[L]; satir(f"λ {et(L)}: {x['sinif']}; D {x['D']:+.3f} GA90 {g(x['GA90'])}, Bonferroni {g(x['Bonferroni'])}; {x['dislanan_oran']:.2f} kattan büyük etki dışlandı" +
                        (f"; {', '.join(x['en_az'])} kolunda ΣS < 10: D en az bu kadar, aralığına güvenilmez" if x['en_az'] else '') + (f"; {'; '.join(x['neden'])}" if x['neden'] else ''))
        for w in DUVARLAR:
            v, z = x[w], b[L][w]; tk = ', '.join(f"{k} {'—' if p['pay'] is None else format(p['pay'], '.3f')} ({p['denge']} denge)" for k, p in z['takili'].items())
            satir(f"   {w}: Δ {v['Delta']:+.3f} {g(v['GA90'])}, ΣS {v['S']}, ΣK {v['K']}, tükenen {v['tukenen']}/{x['denge']}, dışarıda {v['disarida']}, N {z['N_ort']:.0f}; takılı pay: {tk}; "
                  + ', '.join(f"W {W}: {q['Delta']:+.2f} (T2 ölçüsü {q['T2_olcusu']:+.2f})" for W, q in z['W'].items()))
        if 'T2' in b[L]:
            satir(f"   T2 (yavru belleği sıfırlanan, tür (2)): Δ {b[L]['T2']['Delta']:+.3f}, tükenen {b[L]['T2']['tukenen']}/{b[L]['T2']['denge']}")
    if tam:
        satir(f"eğilim: {eg['sinif']}" + (f"; 1/1024'ten 1'e değişim {eg['degisim']:+.3f} {g(eg['GA90'])}" if 'GA90' in eg else f"; eksik {eg['eksik']}"))
    satir(f"koşunun sonu: {sd['durum']}" + (f" ({sd['neden']})" if sd['neden'] else ''))
    satir(f'F satırı {s}' + (f" (5. satır da: eksik λ {eksik})" if eksik else '') + f': {CUMLE[s]}'); [satir(x) for x in ek + [KAPSAM, 'Son karar her satırda kullanıcınındır.']]
    return 0


def hiz(a, tekrar=3):
    """Süre kestirimi. Sınır aşılıyorsa çıkış 3."""
    kod_denetimi(); W = dunya(); ay = dict(KUCUK if a.kucuk else AYAR); gen = W['eski'].I.genomlar(a.girdi, 4.0)[0]; t = {}
    import jax
    for w, D in W.items():
        q = D.params(4.0, a.kucuk); F = D.fonksiyonlar(q, ay['goz']); s, _ = D.I.denge(q, gen['belleksiz'], 1, dict(ay, denge_adim=ay['goz'] * 2, pencere=ay['goz']))
        t0 = time.time()
        for _ in range(tekrar):
            s, _ = F['tek'](s)
        jax.block_until_ready(s); td = (time.time() - t0) / tekrar; z = dict(ay, istila_adim=ay['goz']); istila(D, q, s, gen['bellekli'], 1, z); t0 = time.time()
        istila(D, q, s, gen['bellekli'], 1, dict(ay, istila_adim=ay['goz'] * tekrar)); ti = (time.time() - t0) / tekrar
        t[w] = (td * ay['denge_adim'] + 2 * ti * ay['istila_adim']) / ay['goz']
        satir(f'{w}: denge başına {t[w] / 60:.2f} dk')
    n = {'eski': sum(E_PLAN.values()) - len(T2K) * (48 - YINELE), 'paralel': sum(E_PLAN.values())}; b = sum(n[w] * t[w] for w in t) / 3600 * BIRIM_SAAT; k = birim(parcalar(a.cikti)) if a.cikti else 0.0
    satir(f'plan {n}: ~{b / BIRIM_SAAT:.1f} saat (~{b:.1f} birim); kullanılan ~{k:.1f}; sınır {BIRIM_SINIRI:g} (kapı ve J izi dahil değil)')
    return 3 if b + k > BIRIM_SINIRI else 0


def main(argv=None, taklit=False):
    ap = argparse.ArgumentParser()
    ap.add_argument('--asama', choices=['kos', 'oku']); ap.add_argument('--hiz', action='store_true')
    ap.add_argument('--tur', choices=list(TOHUMLAR), default='karar'); ap.add_argument('--cikti'); ap.add_argument('--girdi', help='A0B0 klasörü (df_lam<λ>.json)')
    ap.add_argument('--t2kopya', help="T2_kopya_s5 klasörü (eski kolun 1/256 ve 4'ü)"); ap.add_argument('--t2', help='oku: T2 klasörü (betimsel; 1/64 ve 1/16)')
    ap.add_argument('--lambdalar'); ap.add_argument('--E', type=int); ap.add_argument('--ilk_tohum', type=int)
    ap.add_argument('--yineleme', action='store_true', help="karar_2: DUR'dan sonraki tek yineleme"); ap.add_argument('--onay_butce', action='store_true', help='kullanıcı onayından sonra')
    ap.add_argument('--j0'); ap.add_argument('--jkok'); ap.add_argument('--eklenti', help='eklenti_*.json klasörü')
    ap.add_argument('--en_cok_denge', type=int, help='yalnızca --kucuk ile'); ap.add_argument('--kucuk', action='store_true'); ap.add_argument('--kapili', action='store_true', help='yalnızca --kucuk ile')
    a = ap.parse_args(argv)
    if a.asama is None and not a.hiz or not a.hiz and not a.cikti or (a.hiz or a.asama == 'kos') and not a.girdi or (a.kapili or a.en_cok_denge) and not a.kucuk:
        ap.error('--asama kos|oku ve --cikti (kos ve --hiz için --girdi); --kapili ve --en_cok_denge yalnızca --kucuk ile')
    try:
        return hiz(a) if a.hiz else kos(a, sys.argv if argv is None else argv, taklit) if a.asama == 'kos' else oku(a)
    except Dur as e:
        satir(f'DUR: {e}'); return 2
    except Butce as e:
        satir(f'BÜTÇE SINIRI (§24.130 Ek 3: {BIRIM_SINIRI:g} birim, {EN_COK_PARCA} parça): {e}'); return 3
    except Exception as e:                                                 # parça açılmadan ya da son kaydı yazılırken; sayılmaz
        if not teknik(e):
            raise
        satir(f'TEKNİK ARIZA (parça kaydı dışında): {type(e).__name__}: {e}; aynı komut yeniden, aynı oturumda ikinci kez olursa çıktı sohbete'); return 5


if __name__ == '__main__':
    sys.exit(main())
