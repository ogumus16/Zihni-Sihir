"""
acma_T2.py - T2 (istila uygunlugu) sonuclarinin basamakli acilmasi (§24.53 C ve D). Surum 1, 9 Aralik 2026.

Veri uretmez; olcu ve kestirici o6_istila.py surum 2'dedir (yeniden hesap yalnizca denetim icindir).
Standart kutuphane ve NumPy. Her basamak yalnizca kendi alanlarini yazdirir (AS-43'un acmadaki karsiligi).

  C0  dosya listesi: ad, boyut, SHA-256 (ilk 16); icerik okunmaz.
  C1  *.log -> gunluk/ (adla tasinir); yalnizca satir turleri sayilir.
  C2  kunye: kosul, kollar, len(dengeler). ozet ve dengeler'in icerigi okunmaz.
  C3  lambda eslemesi: goreli tolerans 1e-5, adla capraz denetim, lambda_1 dallari.
  C4  kilitli ongoru: yalnizca 1/256 ve 4, belleksiz yerlesik, W = 1000; bagimsiz yeniden hesap.
  C5  betimsel (VERI SONRASI): gecerli butun dosyalar, W = 1000/2000/3000, denge kayitlari.

Kullanim: python3 acma_T2.py --basamak C0 --klasor <T2_A0B0> --girdi <es_v3_A0B0> [--cikti <metin>]
gunluk/ klasorunu yalnizca C1 okur. Durma kosulunda cikis kodu 2.
"""
import argparse, datetime, hashlib, json, math, os, re, shutil, sys
import numpy as np

SURUM = 1
LAMBDALAR = (1 / 1024, 1 / 256, 1 / 64, 1 / 16, 1 / 4, 1.0, 4.0)        # o6_degerC.LAMBDALAR
KILITLI = (1 / 256, 4.0)                                                # §24.47 m. 3
YERLESIKLER = ('belleksiz', 'bellekli')
ETIKET = [f'{x:g}' for x in LAMBDALAR]
SONUC_ADLARI = [f'istila_lam{e}_{y}.json' for e in ETIKET for y in YERLESIKLER]   # kosu sirasi
GUNLUK_ADLARI = ('sinama_L4.log', 'hiz_L4.log', 'kos_L4.log')
TOLERANS = 1e-5
L1_KOSU, L1_TAM = 0.000976562, 0.0009765625
KOD = {'o6_istila.py': '863504fb7d8eb381', 'o6_jax_e.py': 'feddeaec49eec69c',
       'o6_degerC.py': '3e72c2be3898b961', 'o6_kademe1.py': '1cbec5d3da7f0aa3'}
AYAR = dict(n0=200, denge_adim=5000, pencere=3000, goz=100, istila_adim=3000, W=1000, W_betimsel=[2000, 3000],
            R=8, m=10, ilk_tohum=801, E=48, bootstrap=10000, bootstrap_tohum=0)   # o6_istila.AYAR (JSON hali)
SABIT = dict(halka='A0B0', tani='T2', surum=2, motor_surumu=10, asama='kos', kucuk=False, E=48, R=8, m=10, W=1000)
TOHUMLAR = list(range(801, 849))
KOSUL_ANAHTARLARI = ('halka', 'tani', 'surum', 'motor_surumu', 'kod', 'girdi', 'aygit', 'platform', 'jax_surumu',
                     'numpy_surumu', 'asama', 'lam', 'yerlesik', 'tohumlar', 'R', 'm', 'W', 'E', 'ayar', 'kucuk',
                     'baslama_utc', 'surdurme')
W_HEPSI = ('1000', '2000', '3000')


class Dur(Exception):
    pass


_CIKTI = None


def yaz(*s):
    m = ' '.join(str(x) for x in s)
    print(m, flush=True)
    if _CIKTI:
        with open(_CIKTI, 'a', encoding='utf-8') as f:
            f.write(m + '\n')


def sha16(yol):
    h = hashlib.sha256()
    with open(yol, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()[:16]


def yukle(klasor, ad):
    with open(os.path.join(klasor, ad), encoding='utf-8') as f:
        return json.load(f)


def adin_parcalari(ad):
    m = re.fullmatch(r'istila_lam(.+)_(belleksiz|bellekli)\.json', ad)
    return (m.group(1), m.group(2)) if m else (None, None)


# ------------------------------------------------------------------ C0
def c0(klasor, girdi):
    yaz('C0 dosya listesi (icerik okunmaz): ad | boyut (bayt) | SHA-256 ilk 16')
    bulunan = []
    for kok, dizinler, dosyalar in os.walk(klasor):
        dizinler.sort()
        for d in sorted(dosyalar):
            yol = os.path.join(kok, d)
            goreli = os.path.relpath(yol, klasor).replace(os.sep, '/')
            bulunan.append(goreli)
            yaz(f'  {goreli} | {os.path.getsize(yol)} | {sha16(yol)}')
    ust = set(bulunan)
    eksik_s = [a for a in SONUC_ADLARI if a not in ust]
    eksik_g = [a for a in GUNLUK_ADLARI if a not in ust and f'gunluk/{a}' not in ust]
    yarim = [a for a in bulunan if a.endswith('.parca.json') or a.endswith('.tmp')]
    beklenmeyen = [a for a in bulunan if a not in SONUC_ADLARI and a not in GUNLUK_ADLARI
                   and a not in [f'gunluk/{g}' for g in GUNLUK_ADLARI]]
    yaz(f'toplam {len(bulunan)} dosya; beklenen sonuc {len(SONUC_ADLARI) - len(eksik_s)}/14, '
        f'gunluk {len(GUNLUK_ADLARI) - len(eksik_g)}/3')
    yaz(f'eksik sonuc: {eksik_s or "yok"}; eksik gunluk: {eksik_g or "yok"}')
    yaz(f'yarim (*.parca.json, *.tmp): {yarim or "yok"}')
    yaz(f'beklenmeyen (acilmaz): {beklenmeyen or "yok"}')
    if girdi:
        yaz('girdi klasoru (C2 icin; yalnizca df_lam dosyalari):')
        for e in ETIKET:
            yol = os.path.join(girdi, f'df_lam{e}.json')
            yaz(f'  df_lam{e}.json | ' + (f'{os.path.getsize(yol)} | {sha16(yol)}' if os.path.exists(yol) else 'YOK'))
    if eksik_s or yarim:
        yaz('NOT: eksik ya da yarim sonuc var; ilgili hucreler C2\'ye girmez.')


# ------------------------------------------------------------------ C1
KALIPLAR = [
    ('kunye', r'^jax \S+, aygıt .*'),
    ('ilerleme', r'^\[λ \S+ (belleksiz|bellekli)\] denge \d+/\d+ bitti \(\d+\.\d dk\)$'),
    ('yazildi', r'^\[λ \S+ (belleksiz|bellekli)\] yazıldı: istila_lam\S+\.json$'),
    ('bitti', r'^bitti$'),
    ('butce', r'.*denge bütçesi doldu.*'),
    ('kayit_uyusmuyor', r'.*kayıt noktası bu koşuyla uyuşmuyor.*'),
    ('hiz', r'^(denge: |E = \d+: |§24\.49 D1).*'),
    ('pytest', r'^(=+|-+|_+| *PASSED| *FAILED|.*::.*|.*\d+ passed.*|platform |rootdir|cachedir|collected|plugins).*'),
    ('hata_izi', r'^(Traceback|  File |\S*Error|\S*Exception|    ).*'),
    ('bos', r'^\s*$'),
]


def tur(satir):
    for ad, k in KALIPLAR:
        if re.match(k, satir):
            return ad
    return 'diger'


def c1(klasor):
    gd = os.path.join(klasor, 'gunluk')
    os.makedirs(gd, exist_ok=True)
    for g in GUNLUK_ADLARI:
        kaynak = os.path.join(klasor, g)
        if os.path.exists(kaynak):
            if os.path.exists(os.path.join(gd, g)):
                raise Dur(f'{g} hem ustte hem gunluk/ icinde')
            os.replace(kaynak, os.path.join(gd, g))
            yaz(f'tasindi: {g} -> gunluk/{g}')
    yaz('C1 gunlukler: yalnizca satir turleri sayilir (icerik yazdirilmaz; kunye satirlari haric)')
    for g in GUNLUK_ADLARI:
        yol = os.path.join(gd, g)
        if not os.path.exists(yol):
            yaz(f'  {g}: YOK')
            continue
        with open(yol, encoding='utf-8', errors='replace') as f:
            satirlar = f.read().splitlines()
        say, sayili, hucre = {}, 0, {}
        for s in satirlar:
            t = tur(s)
            say[t] = say.get(t, 0) + 1
            if t == 'diger' and re.search(r'\d+\.\d+', s):
                sayili += 1
            if t == 'ilerleme':
                m = re.match(r'^\[λ (\S+) (belleksiz|bellekli)\]', s)
                hucre[m.groups()] = hucre.get(m.groups(), 0) + 1
        yaz(f'  {g}: {len(satirlar)} satir, SHA-256 ilk 16 {sha16(yol)}; turler {dict(sorted(say.items()))}; '
            f'ondalik sayi tasiyan "diger" satiri {sayili}')
        if g == 'kos_L4.log':
            for s in satirlar:
                if tur(s) == 'kunye':
                    yaz(f'    kunye: {s}')
            yaz(f'    ilerleme hucre basina: {sorted(hucre.items())}')


# ------------------------------------------------------------------ C2
def kunye_denetimi(klasor, ad, girdi):
    """Dondurur: (hatalar, sinirliliklar, k, kollar, nd). Sonuc alanlarini dondurmez."""
    d = yukle(klasor, ad)
    k, kollar, nd = d.get('kosul', {}), d.get('kollar'), len(d.get('dengeler', []))
    del d
    h, s = [], []
    eksik = [a for a in KOSUL_ANAHTARLARI if a not in k]
    if eksik:
        h.append(f'kosul eksik {eksik}')
    for a, b in SABIT.items():
        if k.get(a) != b or type(k.get(a)) is not type(b):
            h.append(f'{a}={k.get(a)!r} (beklenen {b!r})')
    if k.get('kod') != KOD:
        h.append(f'kod={k.get("kod")}')
    etiket, yerl = adin_parcalari(ad)
    gk = k.get('girdi') or {}
    gad = f'df_lam{etiket}.json'
    if list(gk) != [gad]:
        h.append(f'girdi adi {list(gk)} (beklenen [{gad}])')
    else:
        dy = os.path.join(girdi, gad)
        if not os.path.exists(dy):
            h.append(f'girdi diskte yok: {gad}')
        elif sha16(dy) != gk[gad]:
            h.append(f'girdi ozeti {gk[gad]} != disk {sha16(dy)}')
    if k.get('yerlesik') != yerl:
        h.append(f'yerlesik={k.get("yerlesik")!r} (ad {yerl})')
    if k.get('tohumlar') != TOHUMLAR:
        h.append('tohumlar 801..848 degil')
    if k.get('ayar') != AYAR:
        h.append(f'ayar farkli: {k.get("ayar")}')
    if kollar != ['kontrol', 'sinanan']:
        h.append(f'kollar={kollar}')
    if nd != 48:
        h.append(f'len(dengeler)={nd}')
    if k.get('aygit') != 'Tesla T4' or k.get('platform') != 'gpu':
        s.append(f'aygit/platform {k.get("aygit")!r}/{k.get("platform")!r}')
    if k.get('jax_surumu') != '0.11.1':
        s.append(f'jax_surumu {k.get("jax_surumu")!r}')
    if k.get('surdurme'):
        s.append(f'surdurme {k.get("surdurme")}')
    return h, s, k, kollar, nd


def c2(klasor, girdi):
    yaz('C2 kunye (okunan: kosul, kollar, len(dengeler); ozet ve dengeler icerigi okunmaz)')
    satir, gecersiz, zaman = [], [], []
    aygitlar = set()
    for ad in SONUC_ADLARI:
        if not os.path.exists(os.path.join(klasor, ad)):
            yaz(f'  {ad}: YOK (C2\'ye girmez)')
            gecersiz.append(ad)
            continue
        h, s, k, kollar, nd = kunye_denetimi(klasor, ad, girdi)
        aygitlar.add((k.get('aygit'), k.get('platform'), k.get('jax_surumu'), k.get('numpy_surumu')))
        zaman.append((ad, k.get('baslama_utc')))
        yaz(f'  {ad}: {"GECERLI" if not h else "GECERSIZ"}; aygit {k.get("aygit")!r} {k.get("platform")!r}, '
            f'jax {k.get("jax_surumu")}, numpy {k.get("numpy_surumu")}, surdurme {k.get("surdurme")}, '
            f'baslama {k.get("baslama_utc")}, kollar {kollar}, len(dengeler) {nd}')
        for x in h:
            yaz(f'      hata: {x}')
        for x in s:
            yaz(f'      sinirlilik: {x}')
        if h:
            gecersiz.append(ad)
    yaz(f'aygit/platform/jax/numpy kumesi: {sorted(map(str, aygitlar))} ({"14unde ayni" if len(aygitlar) == 1 else "FARKLI"})')
    t = [z for _, z in zaman]
    artan = all(a is not None and b is not None and a < b for a, b in zip(t, t[1:]))
    yaz(f'baslama_utc kosu sirasiyla (λ artan, belleksiz -> bellekli) kesin artan: {artan}')
    if not artan:
        for (a1, z1), (a2, z2) in zip(zaman, zaman[1:]):
            if not (z1 and z2 and z1 < z2):
                yaz(f'      sapma: {a1} {z1} -> {a2} {z2}')
    yaz(f'gecersiz: {gecersiz or "yok"}')
    kilitli_gecersiz = [a for a in gecersiz if a in kilitli_adlar()]
    if kilitli_gecersiz:
        yaz(f'KILITLI HUCRE GECERSIZ: {kilitli_gecersiz} -> o λ\'da ongoru okunmaz')


def kilitli_adlar():
    return [f'istila_lam{x:g}_belleksiz.json' for x in KILITLI]


# ------------------------------------------------------------------ C3
def eslem(lam):
    """Dondurur: (k, goreli fark). Sifir ya da birden cok eslesmede Dur."""
    es = [(i, abs(lam - L) / L) for i, L in enumerate(LAMBDALAR) if abs(lam - L) / L <= TOLERANS]
    if len(es) != 1:
        raise Dur(f'lam {lam!r}: {len(es)} kanonik eslesme')
    return es[0]


def c3_tek(klasor, ad):
    lam = yukle(klasor, ad)['kosul']['lam']
    if not isinstance(lam, float):
        lam = float(lam)
    i, fark = eslem(lam)
    etiket, _ = adin_parcalari(ad)
    if etiket != ETIKET[i]:
        raise Dur(f'{ad}: ad etiketi {etiket} != kanonik {ETIKET[i]}')
    return lam, i, fark


def c3(klasor):
    yaz(f'C3 λ eslemesi (tolerans {TOLERANS:g}, adla capraz denetim)')
    for ad in SONUC_ADLARI:
        if not os.path.exists(os.path.join(klasor, ad)):
            yaz(f'  {ad}: YOK')
            continue
        lam, i, fark = c3_tek(klasor, ad)
        yaz(f'  {ad}: lam {lam!r} -> λ_{i + 1} = {LAMBDALAR[i]!r} ({ETIKET[i]}); goreli fark {fark:.3e}')
        if i == 0:
            if lam == L1_KOSU:
                yaz('      λ1: D-008 sinirliligi GERCEKLESTI (0.000976562); betimsel tabloya dipnotla')
            elif lam == L1_TAM:
                yaz('      λ1: GERCEKLESMEDI (0.0009765625)')
            else:
                raise Dur(f'λ1 degeri beklenen iki degerden biri degil: {lam!r}')
        if LAMBDALAR[i] in KILITLI and fark != 0:
            yaz(f'      kilitli λ\'da goreli fark 0 degil: {fark!r}')


# ------------------------------------------------------------------ C4 ve C5 icin ortak
def r_hat(n_toplam, R, m, W):
    """o6_istila.r_hat'in bagimsiz yazimi (§24.46 C4)."""
    return (1000.0 / W) * math.log(max(float(n_toplam), 0.5) / (R * m))


def yeniden_hesap(dengeler, W, R, m, B, tohum):
    """Seriden r-hat (n'nin istilaci sutunu), Delta = sinanan - kontrol, bootstrap %90 GA."""
    dl = []
    for d in dengeler:
        if d['disarida'] is not None:
            continue
        r = {}
        for kol in ('kontrol', 'sinanan'):
            seri = d[kol]['seri']
            i = seri['adim'].index(W)
            n = np.asarray(seri['n'], float)[i, :, 0]
            if n.shape != (R,):
                raise Dur(f'seri n boyutu {n.shape}')
            r[kol] = r_hat(n.sum(), R, m, W)
        dl.append(r['sinanan'] - r['kontrol'])
    x = np.asarray(dl, float)
    if len(x) == 0:
        return float('nan'), [float('nan'), float('nan')]
    rng = np.random.default_rng(tohum)
    bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    lo, hi = np.percentile(bs, [5, 95])
    return float(np.mean(dl)), [float(lo), float(hi)]


def karar(ga):
    if ga[0] > 0:
        return 1, 'alt uc > 0: ongoru TUTMADI (bu λ\'da A1 terslige aciklama olmuyor)'
    if ga[1] < 0:
        return 3, 'ust uc < 0: ongoruyle UYUMLU (bellekli istilaci belleksiz yerleside geriliyor)'
    return 2, 'GA 0\'i iceriyor: ongoruyle uyumlu, ZAYIF (bellekli ustunlugu ayirt edilmedi)'


def ayni(a, b):
    return abs(a - b) <= 1e-12 * max(1.0, abs(a), abs(b))


# ------------------------------------------------------------------ C4
def c4(klasor, girdi):
    yaz('C4 kilitli ongoru: λ = 1/256 ve 4, belleksiz yerlesik, W = 1000 (§24.46 C7, §24.47 m. 2, §24.53 C4)')
    satirlar = []
    for ad in kilitli_adlar():
        if not os.path.exists(os.path.join(klasor, ad)):
            yaz(f'  {ad}: YOK -> bu λ\'da ongoru okunmaz')
            continue
        h, _, _, _, _ = kunye_denetimi(klasor, ad, girdi)
        if h:
            yaz(f'  {ad}: kunye GECERSIZ {h} -> bu λ\'da ongoru okunmaz')
            continue
        lam, i, _ = c3_tek(klasor, ad)
        d = yukle(klasor, ad)
        oz = d['ozet']; w = oz['W1000']
        yaz(f'  {ad} (λ = {ETIKET[i]}):')
        yaz(f'    ozet: denge_sayisi {oz["denge_sayisi"]}, disarida {oz["disarida"]}'
            + (f' -> etkin E = {oz["denge_sayisi"] - oz["disarida"]}' if oz['disarida'] else ''))
        yaz(f'    ozet W1000: Delta_ort {w["Delta_ort"]!r}, Delta_GA90 {w["Delta_GA90"]!r}, '
            f'GA90_genislik {w["GA90_genislik"]!r}, ayirt_edildi {w["ayirt_edildi"]}, r_kontrol_ort {w["r_kontrol_ort"]!r}')
        a = d['kosul']['ayar']
        Dr, GAr = yeniden_hesap(d['dengeler'], 1000, d['kosul']['R'], d['kosul']['m'], a['bootstrap'], a['bootstrap_tohum'])
        del d
        yaz(f'    yeniden hesap (seriden): Delta_ort {Dr!r}, Delta_GA90 {GAr!r}')
        if not (ayni(Dr, w['Delta_ort']) and ayni(GAr[0], w['Delta_GA90'][0]) and ayni(GAr[1], w['Delta_GA90'][1])):
            raise Dur(f'{ad}: yeniden hesap ozet ile ayni degil')
        yaz('    yeniden hesap ozet ile ayni')
        sira, metin = karar(w['Delta_GA90'])
        yaz(f'    karar tablosu satir {sira}: {metin}')
        satirlar.append((ETIKET[i], sira))
    if len(satirlar) == 2:
        if satirlar[0][1] == satirlar[1][1]:
            yaz(f'ortak: iki λ ayni satirda ({satirlar[0][1]})')
        else:
            yaz(f'ortak: KARISIK ({satirlar}); ortak karar turetilmez (coklu λ duzeltmesi yok, §24.46 C4)')
    else:
        yaz(f'ortak: yalnizca {len(satirlar)} λ okunabildi')


# ------------------------------------------------------------------ C5
def c5(klasor, girdi):
    yaz('C5 BETIMSEL (VERI SONRASI damgasi; ongoru degil; λ1 hucreleri D-008 dipnotuyla)')
    tablo = {}
    for ad in SONUC_ADLARI:
        if not os.path.exists(os.path.join(klasor, ad)):
            continue
        h, _, _, _, _ = kunye_denetimi(klasor, ad, girdi)
        if h:
            yaz(f'  {ad}: gecersiz, girmez')
            continue
        lam, i, _ = c3_tek(klasor, ad)
        _, yerl = adin_parcalari(ad)
        d = yukle(klasor, ad)
        oz = d['ozet']
        ic = [x for x in d['dengeler'] if x['disarida'] is None]
        dip = ' [λ1: 0.000976562, D-008]' if i == 0 else ''
        kil = ' [kilitli hucre]' if ad in kilitli_adlar() else ''
        yaz(f'  {ad}{dip}{kil}: denge {oz["denge_sayisi"]}, disarida {oz["disarida"]}')
        for W in W_HEPSI:
            w = oz['W' + W]
            yaz(f'    W{W}: Delta {w["Delta_ort"]:+.4f} GA90 [{w["Delta_GA90"][0]:+.4f}, {w["Delta_GA90"][1]:+.4f}] '
                f'genislik {w["GA90_genislik"]:.4f} ayirt {w["ayirt_edildi"]}; r_kontrol {w["r_kontrol_ort"]:+.4f} '
                f'(sd {w["r_kontrol_sd"]:.4f}), r_sinanan {w["r_sinanan_ort"]:+.4f} (sd {w["r_sinanan_sd"]:.4f})')
            tablo[(i, yerl, W)] = w
        for alan in ('N_ort', 'dogum', 'devir_suresi', 'demografik_kusak', 'kimyasal_giris', 'C_toplam', 'C_disk', 'N_son'):
            x = np.asarray([v[alan] for v in d['dengeler']], float)
            x = x[np.isfinite(x)]
            yaz(f'    {alan}: ort {x.mean():.4g}, sd {x.std(ddof=1) if len(x) > 1 else float("nan"):.4g}, '
                f'min {x.min():.4g}, max {x.max():.4g} (n {len(x)})' if len(x) else f'    {alan}: yok')
        del d
    yaz('  iki yerlesikli tablo, W = 1000: λ | Delta (belleksiz yerlesik) GA90 | Delta\' (bellekli yerlesik) GA90')
    for i, e in enumerate(ETIKET):
        p = []
        for y in YERLESIKLER:
            w = tablo.get((i, y, '1000'))
            p.append(f'{w["Delta_ort"]:+.4f} [{w["Delta_GA90"][0]:+.4f}, {w["Delta_GA90"][1]:+.4f}]' if w else '—')
        yaz(f'    {e}{"*" if i == 0 else ""} | {p[0]} | {p[1]}')
    yaz('  * λ1 = 0.000976562 ile kostu (1/1024\'ten goreli 5,12e-7; D-008, §24.54 C3)')


# ------------------------------------------------------------------ calistirici
def main(argv=None):
    global _CIKTI
    ap = argparse.ArgumentParser()
    ap.add_argument('--basamak', required=True, choices=['C0', 'C1', 'C2', 'C3', 'C4', 'C5'])
    ap.add_argument('--klasor', required=True, help='T2 sonuc klasoru (istila_lam*.json)')
    ap.add_argument('--girdi', required=True, help='A0B0 klasoru (df_lam*.json; C2 girdi denetimi)')
    ap.add_argument('--cikti', default=None, help='ciktinin eklenecegi metin dosyasi')
    g = ap.parse_args(argv)
    _CIKTI = g.cikti
    yaz(f'== acma_T2.py surum {SURUM} ({sha16(os.path.abspath(__file__))}), basamak {g.basamak}, '
        f'{datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")} ==')
    try:
        dict(C0=lambda: c0(g.klasor, g.girdi), C1=lambda: c1(g.klasor), C2=lambda: c2(g.klasor, g.girdi),
             C3=lambda: c3(g.klasor), C4=lambda: c4(g.klasor, g.girdi), C5=lambda: c5(g.klasor, g.girdi))[g.basamak]()
    except Dur as e:
        yaz(f'DUR: {e}')
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
