"""Kısa ufuk kapısı: o6_istila.py sürüm 5'in toplu (vmap) yolu, tek kopyalık yolla aynı kuralı mı hesaplıyor? (§24.122 B, Ek 4, Ek 5; inceleme
adımı §24.117 Ek 2 m. 4). Sürüm 1, 24 Aralık 2026. Yardımcı; veri üretmez: el yazımı genomlar, yalnızca uyumsuz çift sayıları. Kural koddan önce §24.122'de.

Ortak durum: yarısı anlık kinezis, yarısı belleği kullanan ema; 1000 adım ısınma; 8 kopya (anahtar fold_in 1000 + k). Her turda 0. yuva boşaltılır
(XLA kusurunun koşulu), ölçülür, sonra tek kopyalık yolla 10 adım ilerlenir. İşlevler koşunun kendi `fonksiyonlar`'ı ('tek' ve 'coklu'), nakil 'kopya'.
  10 adım : 30 tur × 8 = 240 çift. Uyumsuz: bir tam sayı dizisi farklı ya da ondalıklı fark > 1e-3 · max(1, |değer|) (surum12_sinama.uyumsuz ile aynı).
            Olumlu denetim: sürüm 11'in toplu yolu (λ = 4) ≥ 48.
  bir adım: 60 tur × 8 = 480 çift. Yaşayan bireyler (iki sonuçtan birinde canlı), alanlar, sayaçlar; tam sayılar aynı, ondalıklılar 1e-5 · max(1, |değer|).
            Her uyumsuz çift itmeyle açıklanmalı: girdinin bütün ondalıklıları ±1 son basamak oynatılır, tek yol 64 kez koşulur; en az birinde ayrılan
            bireylerde, ayrılan alan gözlerinde ve sayaçlarda toplu yolun sonucunu tolerans içinde vermeli.
            Olumlu denetim: taban bedeli +%0,1 (iki λ) ve sürüm 11'in toplu yolu (λ = 4), her biri ≥ 24.
  betimsel: 10 adımda uyumsuz çiftlerde ilk ayrılan adımın dizileri; kaçında `alive` ya da `starved` var (AS-46'nın dolaylı izi).
karar(): dalların tablosu. incele(): 10 adımda 14–24 çıkan tek iş için 480 çift, özgün ve ölüm koşulu `E + kazanç < bedel` olan bellek içi kopya.
"""
import hashlib, os, re, sys, types
import numpy as np

SURUM = 1
V11 = ('o6_jax_e_v11.py', 'b9907bbd15b17ebc')
KISA, KISA_TUR, BIR_TUR, R = 10, 30, 60, 8
KISA_GECER, KISA_DUR, KISA_GUC = 13, 25, 48             # ≤ 13 geçer; 14–24 inceleme; ≥ 25 başlamaz; olumlu ≥ 48 (240 çiftte)
BIR_GECER, BIR_DUR, BIR_GUC = 4, 10, 24                 # ≤ 4 geçer; 5–9 sınırlılıkla; ≥ 10 başlamaz; olumlu ≥ 24 (480 çiftte)
INCELEME_GECER = 4                                      # ≤ 4/480 (%1): neden açlık eşiği
ITME, TOL_KISA, TOL_BIR, BEDEL = 64, 1e-3, 1e-5, 1.001
T4_GOZLEM = False                                       # §24.123 B: T4 sınamasında 14–24 aralığında pay yok
ALANLAR = ('C', 'V', 'N', 'S', 'F', 'W')
OLUM = ((" cost = jnp.where(alive, jnp.minimum(cost, jnp.maximum(E + gain, 0.0)), 0.0)", " acik_ = E + gain < cost; cost = jnp.where(alive, jnp.minimum(cost, jnp.maximum(E + gain, 0.0)), 0.0)"),
        ("starve = alive & (E <= 1e-9)", "starve = alive & acik_"))


class Dur(Exception):
    pass


def sha16(yol):
    with open(yol, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def dunya(klasor, motor, degistir=(), taklit=False):
    """Başka bir motor metniyle ayrı bir (oe, dc, o6_istila) üçlüsü; koşunun modüllerine dokunmaz. degistir: (eski, yeni) metin çiftleri, her biri tam
    bir kez geçmeli. taklit: XLA kusurunun bellekteki taklidi (yalnızca CPU sınamaları; surum12_sinama.TAKLIT)."""
    with open(os.path.join(klasor, motor), encoding='utf-8') as f:
        s = f.read()
    for a, b in degistir:
        if s.count(a) != 1:
            raise Dur(f'{motor}: değiştirilecek satır {s.count(a)} kez geçiyor')
        s = s.replace(a, b)
    if taklit:
        import surum12_sinama as S12
        s, n = re.subn(r"(\bE|\barr|jnp\.zeros\(M, bool\))\.at\[(par|slot|jnp\.where\(ok, prey, M\))\]\.set\((\w+), mode='drop'\)", r"_yaz(\1, \2, \3)", s)
        if n < 3:
            raise Dur(f'taklit: {n} yazma bulundu')
        s = s.replace('def make_engine(', S12.TAKLIT + '\ndef make_engine(', 1)
    adlar = ('o6_jax_e', 'o6_degerC', 'o6_istila'); eski = {a: sys.modules.get(a) for a in adlar}; m = {}
    try:
        for a in adlar:
            yol = os.path.join(klasor, motor if a == 'o6_jax_e' else a + '.py')
            if a != 'o6_jax_e':
                with open(yol, encoding='utf-8') as f:
                    metin = f.read()
            m[a] = types.ModuleType(a); m[a].__file__ = yol; sys.modules[a] = m[a]
            exec(compile(s if a == 'o6_jax_e' else metin, yol, 'exec'), m[a].__dict__)
    finally:
        for a in adlar:
            sys.modules.pop(a, None)
            if eski[a] is not None:
                sys.modules[a] = eski[a]
    return m['o6_istila']


# ------------------------------------------------------------------ durumlar ve karşılaştırma
def _np(s):
    return {k: np.asarray(v) for k, v in s.items()}


def _ayir(s, n):
    s = _np(s); return [{k: v[i] for k, v in s.items()} for i in range(n)]


def ayar(I, lam, kucuk, bedel=1.0):
    q = I.params(lam, kucuk, 'kopya')
    return q if bedel == 1.0 else dict(q, cost_base=q['cost_base'] * bedel)


def baslangic(I, lam, kucuk):
    """surum12_sinama'nın başlangıcı (kalabalık; kinezis ve ema), koşunun ayarıyla; ısınma tek kopyalık yolla."""
    import jax
    oe, dc = I.oe, I.dc; q = ayar(I, lam, kucuk); D = dc.duzen(q); n0 = 60 if kucuk else 200
    G = np.concatenate([np.repeat(dc.kinezis(q, D, -4, 0, 1)[None], n0 // 2, 0), np.repeat(dc.ema(q, D, 0.5, 0.05, 4.0, 0.0, 1)[None], n0 // 2, 0)])
    s = oe.init_state(q, 801, G_init=G, pos_init=oe.test_pos(q, 801, n0), src_init=oe.test_src(q)); f = I.fonksiyonlar(q, KISA)['tek']
    for _ in range(10 if kucuk else 100):
        s, _n = f(s)
    return [dict(s, key=jax.random.fold_in(s['key'], 1000 + k)) for k in range(R)]


def bosalt(S):
    import jax.numpy as jnp
    return [dict(s, alive=jnp.asarray(s['alive']).at[0].set(False)) for s in S]


def uyumsuz(a, b):
    """10 adımın tanımı: ayrılan dizilerin adları (boşsa uyumlu). nan uyumsuzdur."""
    r = []
    for k in a:
        u, v = a[k], b[k]
        if not (np.array_equal(u, v) if u.dtype.kind != 'f' else np.all(np.abs(u.astype(np.float64) - v) <= TOL_KISA * np.maximum(1.0, np.abs(v)))):
            r.append(k)
    return r


def _yakin(u, v):
    return u == v if u.dtype.kind != 'f' else np.abs(u.astype(np.float64) - v) <= TOL_BIR * np.maximum(1.0, np.abs(v))


def ayrilan(a, b):
    """Bir adımın tanımı. Döner: None (uyumlu) ya da dict(birey: ayrılan yaşayan bireyler, goz: alan → ayrılan gözler, sayac: ayrılan sayaçlar, dizi)."""
    M = len(a['alive']); canli = a['alive'] | b['alive']; birey = np.zeros(M, bool); goz = {}; sayac = []; dizi = []
    for k in a:
        d = ~_yakin(a[k], b[k])
        if k in ALANLAR:
            if d.any(): goz[k] = d; dizi.append(k)
        elif d.ndim and d.shape[0] == M:
            x = d.reshape(M, -1).any(1) & canli
            if x.any(): birey |= x; dizi.append(k)
        elif d.any():
            sayac.append(k); dizi.append(k)
    return dict(birey=birey, goz=goz, sayac=sayac, dizi=sorted(dizi)) if dizi else None


def it(s, rng):
    """Bütün ondalıklı öğeler ±1 son basamak (yön öğe başına rastgele); tam sayılar ve anahtar aynı."""
    r = {}
    for k, v in s.items():
        v = np.asarray(v)
        r[k] = v if v.dtype.kind != 'f' else np.nextafter(v, np.where(rng.integers(0, 2, v.shape), np.inf, -np.inf).astype(v.dtype)).astype(v.dtype)
    return r


def aciklanir(f, s, hedef, f_, tohum):
    """Tek yol, itilmiş girdiyle, ayrılan yerlerde ve bütün sayaçlarda `hedef`i veriyor mu? Döner: kaçıncı denemede (1…64) ya da None."""
    M = len(hedef['alive']); rng = np.random.default_rng(tohum); b = f_['birey']
    for i in range(ITME):
        t = _np(f(it(s, rng))[0]); iyi = True; canli = b & (t['alive'] | hedef['alive'])
        for k in t:
            y = _yakin(t[k], hedef[k])
            if k in ALANLAR:
                iyi = k not in f_['goz'] or bool(y[f_['goz'][k]].all())
            elif y.ndim and y.shape[0] == M:
                iyi = bool((y[b] if k == 'alive' else y[canli]).all())
            else:
                iyi = bool(y.all())
            if not iyi: break
        if iyi: return i + 1
    return None


# ------------------------------------------------------------------ ölçüm
def olc(I, lam, kucuk, eski=None, kisa_tur=KISA_TUR, bir_tur=BIR_TUR, betimsel=True, yaz=lambda m: None):
    """Bir λ. eski: sürüm 11 dünyası (olumlu denetim) ya da None. Döner: sayılar. bir_tur = 0 ise yalnızca 10 adımlık ölçü."""
    import jax
    q = ayar(I, lam, kucuk); stack = I.oe.stack_states; F10 = I.fonksiyonlar(q, KISA); F1 = I.fonksiyonlar(q, 1)
    E10 = E1 = B1 = None
    if eski is not None:
        qe = ayar(eski, lam, kucuk); E10 = eski.fonksiyonlar(qe, KISA)['coklu']; E1 = eski.fonksiyonlar(qe, 1)['coklu']
    if bir_tur: B1 = I.fonksiyonlar(ayar(I, lam, kucuk, BEDEL), 1)['coklu']
    S = baslangic(I, lam, kucuk); b0 = [int(s['births']) for s in S]; a0 = [int(s['starved']) for s in S]
    r = dict(lam=lam, kisa=dict(cift=0, uyumsuz=0, v11=None if eski is None else 0, ilk={}, ilk_aclik=0, ilk_bulunamadi=0),
             bir=dict(cift=0, uyumsuz=0, aciklanamayan=0, deneme=[], dizi={}, bedel=0, v11=None if eski is None else 0))
    for tur in range(max(kisa_tur, bir_tur)):
        S = bosalt(S); T = [F10['tek'](s)[0] for s in S]
        if tur < kisa_tur:
            Th = [_np(t) for t in T]; U = _ayir(F10['coklu'](stack(S))[0], R); kotu = [k for k in range(R) if uyumsuz(U[k], Th[k])]
            r['kisa']['cift'] += R; r['kisa']['uyumsuz'] += len(kotu)
            if E10 is not None: r['kisa']['v11'] += sum(bool(uyumsuz(u, t)) for u, t in zip(_ayir(E10(stack(S))[0], R), Th))
            if kotu and betimsel: _ilk(F1, stack, S, kotu, r['kisa'])
        if tur < bir_tur:
            Th = [_np(F1['tek'](s)[0]) for s in S]; U = _ayir(F1['coklu'](stack(S))[0], R); r['bir']['cift'] += R
            for k in range(R):
                f = ayrilan(U[k], Th[k])
                if f is None: continue
                r['bir']['uyumsuz'] += 1; n = aciklanir(F1['tek'], S[k], U[k], f, [int(round(1024 * lam)), tur, k])
                r['bir']['aciklanamayan'] += n is None; r['bir']['deneme'].append(n)
                for d in f['dizi']: r['bir']['dizi'][d] = r['bir']['dizi'].get(d, 0) + 1
            r['bir']['bedel'] += sum(ayrilan(u, t) is not None for u, t in zip(_ayir(B1(stack(S))[0], R), Th))
            if E1 is not None: r['bir']['v11'] += sum(ayrilan(u, t) is not None for u, t in zip(_ayir(E1(stack(S))[0], R), Th))
        if tur + 1 == KISA_TUR: r['kisa']['ilk_240'] = r['kisa']['uyumsuz']
        S = T
        if (tur + 1) % 10 == 0: yaz(f'kısa ufuk [λ {lam:g}] tur {tur + 1}/{max(kisa_tur, bir_tur)}')
    r['kapsam'] = dict(dogum=min(int(s['births']) - b for s, b in zip(S, b0)), aclik=sum(int(s['starved']) - b for s, b in zip(S, a0)),
                       canli=min(int(np.asarray(s['alive']).sum()) for s in S))
    return r


def _ilk(F1, stack, S, kotu, k_):
    """Betimsel: uyumsuz çiftlerde adım adım yeniden; ilk ayrılan adımın dizileri (abece sırası değil)."""
    bekleyen = set(kotu); T = list(S); U = stack(S)
    for _ in range(KISA):
        T = [F1['tek'](t)[0] if i in kotu else t for i, t in enumerate(T)]; U = F1['coklu'](U)[0]; u = _ayir(U, R)
        for i in sorted(bekleyen):
            d = uyumsuz(u[i], _np(T[i]))
            if d:
                bekleyen.discard(i); k_['ilk_aclik'] += bool({'alive', 'starved'} & set(d))
                for x in d: k_['ilk'][x] = k_['ilk'].get(x, 0) + 1
        if not bekleyen: return
    k_['ilk_bulunamadi'] += len(bekleyen)


# ------------------------------------------------------------------ karar (§24.122 B, Ek 4, Ek 5; sayılar)
def karar(m, t4_gozlem=T4_GOZLEM):
    """m: λ → olc() sonucu (ilki λ = 4; sürüm 11 onda). Döner: (karar, nedenler, incelenecek λ). karar: 'gecti', 'gecti_sinirli', 'incele',
    'baslamaz', 'guc_yok'. Son ikisinde yineleme yok (belirlenimci); karar kullanıcının."""
    guc = []
    for l, x in m.items():
        if x['kisa']['cift'] != KISA_TUR * R or x['bir']['cift'] != BIR_TUR * R or min(x['kapsam'].values()) <= 0:
            guc.append(f'λ {l:g}: kapsam eksik ({x["kisa"]["cift"]}, {x["bir"]["cift"]}, {x["kapsam"]})')
        if x['bir']['bedel'] < BIR_GUC: guc.append(f'λ {l:g}: bir adım, bedel +%0,1: {x["bir"]["bedel"]} < {BIR_GUC}')
        for ad, n in (('kisa', KISA_GUC), ('bir', BIR_GUC)):
            if x[ad]['v11'] is not None and x[ad]['v11'] < n: guc.append(f'λ {l:g}: {ad}, sürüm 11 toplu: {x[ad]["v11"]} < {n}')
    if not any(x['kisa']['v11'] is not None for x in m.values()): guc.append('sürüm 11 toplu ölçülmedi')
    if guc: return 'guc_yok', guc, None
    kotu = [f'λ {l:g}: 10 adım {x["kisa"]["uyumsuz"]}/240 ≥ {KISA_DUR}' for l, x in m.items() if x['kisa']['uyumsuz'] >= KISA_DUR]
    kotu += [f'λ {l:g}: bir adım {x["bir"]["uyumsuz"]}/480 (açıklanamayan {x["bir"]["aciklanamayan"]})' for l, x in m.items()
             if x['bir']['uyumsuz'] >= BIR_DUR or x['bir']['aciklanamayan']]
    if kotu: return 'baslamaz', kotu, None
    sinir = [f'λ {l:g}: bir adım {x["bir"]["uyumsuz"]}/480, hepsi itmeyle açıklanıyor' for l, x in m.items() if x['bir']['uyumsuz'] > BIR_GECER]
    orta = [l for l, x in m.items() if x['kisa']['uyumsuz'] > KISA_GECER]; ad = [f'λ {l:g}: 10 adım {m[l]["kisa"]["uyumsuz"]}/240' for l in orta]
    if len(orta) > 1: return 'baslamaz', ['tekrar (iki iş de 14–24): ' + ', '.join(ad)], None
    if orta and t4_gozlem: return 'baslamaz', ['tekrar (T4 sınamasında da gözlem vardı): ' + ad[0]], None
    if orta: return 'incele', ad + sinir, orta[0]
    return ('gecti_sinirli', sinir, None) if sinir else ('gecti', [], None)


def incele(I, klasor, motor, lam, kucuk, pay, taklit=False, yaz=lambda m: None):
    """§24.117 Ek 2 m. 4, '12' payı için. pay: kapının bu λ'daki uyumsuz sayısı (240 çiftte). Döner: dict(durum: 'kapandi' | 'kapanmadi' | 'DUR', …)."""
    oz = olc(I, lam, kucuk, None, 2 * KISA_TUR, 0, False, yaz)
    d12 = dunya(klasor, motor, OLUM); d11 = dunya(klasor, V11[0], OLUM, taklit)
    dz = olc(d12, lam, kucuk, None, 2 * KISA_TUR, 0, False, yaz); dg = olc(d12, 4.0, kucuk, d11, KISA_TUR, 0, False, yaz)
    r = dict(lam=lam, ozgun_240=oz['kisa']['ilk_240'], ozgun_480=oz['kisa']['uyumsuz'], duzeltilmis_480=dz['kisa']['uyumsuz'], duzeltilmis_v11_240=dg['kisa']['v11'], kapi_payi=pay)
    if r['ozgun_240'] != pay or r['duzeltilmis_v11_240'] < KISA_GUC:
        return dict(r, durum='DUR', neden='özgün kol kapının payını vermedi' if r['ozgun_240'] != pay else 'düzeltilmiş kopyada olumlu denetim < 48')
    return dict(r, durum='kapandi' if r['duzeltilmis_480'] <= INCELEME_GECER else 'kapanmadi')
