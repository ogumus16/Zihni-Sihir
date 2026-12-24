"""
acma_T2.py - T2 ve T2 x 'kopya' (istila uygunlugu) sonuclarinin basamakli acilmasi (§24.53 C ve D; §24.56 B; §24.71 K1-K2;
§24.79 C; §24.84 D; §24.100; §24.122 E 5, §24.125). Surum 5, 24 Aralik 2026 (surum 4 `5de7ed3624896a52`, 20 Aralik, hic kosulmadi; surum 3 `dbc3e60ccc062152`, 14 Aralik, hic kosulmadi; surum 2 ayni
gun, hic kosulmadi, depoda; surum 1: 9 Aralik 2026, yalnizca T2).

Surum 5'te degisenler (--tani T2kopya; okuma tablosu K1, aralik yontemi, basamaklar ve --tani T2 degismedi): o6_istila.py surum 5
dosyalari (istila_s5_lam*.json, parcalar_s5.json, motor surum 12, kunyede yol 'toplu'). C2, C4, C5'ten once iki butunluk satiri:
  * kisa ufuk kapisi: kapi_kisa_ufuk.json var, karari gecti ya da gecti_sinirli, kod ozetleri ve ortami sonuc dosyalarininki;
  * kopya orani: her sonuc dosyasinda ve kapi kaydinda ayni; kontrol kolu serisinden bagimsiz yeniden hesapla ayni. Biri yoksa ya da
    DUR ise hicbir sonuc acilmaz; 'denetlenemedi' olan hucre okunmaz (karar kullanicinin). GECERSIZ_ dosya varsa DUR.

Surum 4'te degisenler (§24.95 B, D-020 Ek m. 2, D-021 Ek m. 1; §24.100; okuma tablosu K1, aralik yontemi ve basamaklar
degismedi, yalnizca butunluk on kosulu eklendi, veriden once): --tani T2kopya C2, C4, C5 once kapi kaydi sartini uygular
(kapi_okuma.py surum 1, ozeti denetlenir): sonuc klasorunde j4_kapi.json (kapi_J4.py onden kapi); parcalar.json'daki her
parcanin baslamasi bir kapi kaydinin penceresinde, bire bir; baslamasi olan son kayittan sonra bitisli kayit; cikis kodu 0
(kopan kayitta sonraki bitisli kaydinki); kapi kaydinin kucuk'u istila dosyalarininkiyle, J0'in X'i parcanin jax_surumu ve
--jax ile ayni; her kapi kaydinin oturumunda kayittan onceki son eklenti_<UTC>.json `gecti` (--eklenti zorunlu, gunluk/J).
Tutmazsa DUR (§24.81 E). C0 j4_kapi.json'u beklenen yardimci dosya sayar.

Surum 3'te degisenler (§24.84 D; A1-A4, §24.80 A): T2kopya dosyalari o6_istila.py surum 4'unkiler (kod ozeti, surum, kunyede
cuda_eklentisi ve `ortam`; surdurmede ayni olmasi gereken alanlar o6_istila.ORTAM_ALANLARI ile ayni). T2kopya'da --jax
zorunlu (C2, C4, C5; A2: bilinmeyen beklenen deger durdurur). Sonuc klasorunde parcalar.json beklenir (§24.81 A5); C2 parca
sayisini ve kestirilen birimi yazar, yoksa ya da 6'yi asarsa DUR. --tani T2 davranisi degismedi.

Veri uretmez; olcu ve kestirici o6_istila.py'dedir (yeniden hesap yalnizca denetim icindir).
Standart kutuphane ve NumPy. Her basamak yalnizca kendi alanlarini yazdirir (AS-43'un acmadaki karsiligi).

  --tani T2      surum 1'in davranisi (o6_istila.py surum 2 dosyalari; §24.53, §24.54).
  --tani T2kopya o6_istila.py surum 3, --nakil kopya dosyalari (§24.56, §24.71, §24.79):
    C0  dosya listesi: ad, boyut, SHA-256 (ilk 16); icerik okunmaz. Gunlukler sonuc klasorunde beklenmez.
    C1  --gunluk klasorundeki kos_*.log (baslama zamanli adlar): yalnizca satir turleri sayilir; tasima yok.
    C2  kunye: surum 3 alanlari (nakil, bayraklar, kart, jax/jaxlib, XLA_FLAGS, argv, lam_dizge, surdurme ortami).
    C3  lambda eslemesi: kosul['lam'] kanonik olmali (o6_istila.py surum 3 esler); ham dizge yazilir.
    C4  kilitli okuma (K1): yalnizca 1/256 ve 4, belleksiz yerlesik, W = 1000. Karar bootstrap GA90 ile; t araligi
        yaninda (K2). T2'nin karsilik hucresi --t2_klasor'den, surum 1 kunye denetimiyle ve §24.54 C4'te raporlanmis
        degerlerle denetlenir. Bagimsiz yeniden hesap (bootstrap, t, tukenen).
    C5  betimsel (VERI SONRASI): gecerli butun dosyalar; Delta_kopya - Delta_T2 yalnizca iki hucrede de tukenen 0 iken.

Kullanim: python3 acma_T2.py --tani T2kopya --basamak C4 --klasor <T2kopya_A0B0> --girdi <es_v3_A0B0>
          --t2_klasor <T2_A0B0> --jax <X> --eklenti <gunluk/J> [--gunluk <gunluk/T2kopya>] [--cikti <metin>]
Durma kosulunda cikis kodu 2.
"""
import argparse, datetime, hashlib, json, math, os, re, sys
import numpy as np

SURUM = 5
LAMBDALAR = (1 / 1024, 1 / 256, 1 / 64, 1 / 16, 1 / 4, 1.0, 4.0)        # o6_degerC.LAMBDALAR
KILITLI = (1 / 256, 4.0)                                                # §24.47 m. 3
YERLESIKLER = ('belleksiz', 'bellekli')
ETIKET = [f'{x:g}' for x in LAMBDALAR]
SONUC_ADLARI = [f'istila_lam{e}_{y}.json' for e in ETIKET for y in YERLESIKLER]   # kosu sirasi
S5_ADLARI = [a.replace('istila_lam', 'istila_s5_lam') for a in SONUC_ADLARI]        # T2 x 'kopya' (o6_istila.py surum 5)
GUNLUK_ADLARI = ('sinama_L4.log', 'hiz_L4.log', 'kos_L4.log')                     # yalnizca T2
TOLERANS = 1e-5
L1_KOSU, L1_TAM = 0.000976562, 0.0009765625
AYAR = dict(n0=200, denge_adim=5000, pencere=3000, goz=100, istila_adim=3000, W=1000, W_betimsel=[2000, 3000],
            R=8, m=10, ilk_tohum=801, E=48, bootstrap=10000, bootstrap_tohum=0)   # o6_istila.AYAR (JSON hali; s2 = s3)
TOHUMLAR = list(range(801, 849))
W_HEPSI = ('1000', '2000', '3000')
KART = 'Tesla T4'
DET_BAYRAK = '--xla_gpu_deterministic_ops=true'

# ---- T2 (surum 1 ile ayni)
KOD_T2 = {'o6_istila.py': '863504fb7d8eb381', 'o6_jax_e.py': 'feddeaec49eec69c',
          'o6_degerC.py': '3e72c2be3898b961', 'o6_kademe1.py': '1cbec5d3da7f0aa3'}
SABIT_T2 = dict(halka='A0B0', tani='T2', surum=2, motor_surumu=10, asama='kos', kucuk=False, E=48, R=8, m=10, W=1000)
KOSUL_T2 = ('halka', 'tani', 'surum', 'motor_surumu', 'kod', 'girdi', 'aygit', 'platform', 'jax_surumu',
            'numpy_surumu', 'asama', 'lam', 'yerlesik', 'tohumlar', 'R', 'm', 'W', 'E', 'ayar', 'kucuk',
            'baslama_utc', 'surdurme')
# §24.54 C4'te raporlanan T2 kilitli hucreleri (W = 1000, belleksiz yerlesik); C4 (T2kopya) bunlarla denetler
REF_T2 = {'0.00390625': dict(Delta_ort=-1.4412943924136232, Delta_GA90=[-1.5880683187325533, -1.299565688167428],
                             GA90_genislik=0.28850263056512526),
          '4': dict(Delta_ort=-2.6022844349927667, Delta_GA90=[-2.7311708090909748, -2.471449154996252],
                    GA90_genislik=0.2597216540947227)}

# ---- T2 x 'kopya' (o6_istila.py surum 3)
KOD_KOPYA = {'o6_istila.py': 'fdc41fe11365bc2a', 'o6_jax_e.py': '4181744559f3414d', 'kapi_kisa.py': '2c4a106d5f988760',
             'o6_degerC.py': '3e72c2be3898b961', 'o6_kademe1.py': '1cbec5d3da7f0aa3', 'kunye_ortak.py': '5772753bcb2cde50'}
SABIT_KOPYA = dict(halka='A0B0', tani='T2_kopya', nakil='kopya', surum=5, motor_surumu=12, yol='toplu', asama='kos', kucuk=False,
                   E=48, R=8, m=10, W=1000)
BAYRAK_KOPYA = dict(ic_gurultu=None, yavru_durum='kopya', say_duzelt=False, benzetim_sifirla=None)
KOSUL_KOPYA = ('halka', 'tani', 'nakil', 'surum', 'motor_surumu', 'bayraklar', 'kod', 'girdi', 'aygit', 'platform',
               'jax_surumu', 'jaxlib_surumu', 'numpy_surumu', 'python_surumu', 'xla_flags', 'matmul_hassasiyeti',
               'cuda_eklentisi', 'ortam', 'argv', 'asama', 'lam', 'lam_dizge', 'yerlesik', 'tohumlar', 'R', 'm', 'W',
               'E', 'ayar', 'kucuk', 'baslama_utc', 'surdurme', 'yol')
ORTAM = ('aygit', 'platform', 'jax_surumu', 'jaxlib_surumu', 'cuda_eklentisi', 'numpy_surumu', 'matmul_hassasiyeti',
         'xla_flags')                                                  # o6_istila.ORTAM_ALANLARI (sinamada denetlenir)
PARCA_DOSYASI, EN_COK_PARCA, BIRIM_SAAT = 'parcalar_s5.json', 6, 1.32     # §24.81 A3, A5 (o6_istila.py surum 5)
KISA_KAYDI, ORAN_SINIRI = 'kapi_kisa_ufuk.json', 0.01                   # §24.122 B, C
V11_OZETI = 'b9907bbd15b17ebc'
KAPI_DOSYASI = 'j4_kapi.json'                                           # kapi_J4.KAPI_DOSYASI (sinamada denetlenir)
BEKLENEN_KAPI_OKUMA = 'ff03e6e1bcba366e'                                # kapi_okuma.py surum 2 (KOD_LISTESI.md)
# t(0,95; sd), sd = 1..47 (scipy.stats.t.ppf; o6_istila.T95 ile ayni, sinamada denetlenir)
T95 = (6.313751514675, 2.919985580354, 2.353363434802, 2.131846786327, 2.015048373333, 1.943180280515, 1.89457860509,
       1.859548037531, 1.833112932656, 1.812461122812, 1.795884818704, 1.782287555649, 1.770933395987, 1.761310135775,
       1.753050355693, 1.745883676276, 1.739606726075, 1.734063606618, 1.729132811521, 1.724718242921, 1.720742902812,
       1.71714437438, 1.713871527747, 1.710882079909, 1.708140761252, 1.705617919759, 1.703288445722, 1.701130934266,
       1.699127026533, 1.697260886594, 1.695518782546, 1.693888748384, 1.69236030903, 1.690924255187, 1.68957245778,
       1.688297714117, 1.687093619596, 1.685954460167, 1.684875121711, 1.683851013336, 1.682878002133, 1.681952357468,
       1.681070703203, 1.680229976572, 1.679427392652, 1.678660413557, 1.677926721642)
GUC_KAT = 2.0                                                           # K1 "iki kat" (§24.71)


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
    m = re.fullmatch(r'istila_(?:s5_)?lam(.+)_(belleksiz|bellekli)\.json', ad)
    return (m.group(1), m.group(2)) if m else (None, None)


def adlar(tani):
    return SONUC_ADLARI if tani == 'T2' else S5_ADLARI


def kilitli_adlar(tani='T2'):
    return [f"istila_{'' if tani == 'T2' else 's5_'}lam{x:g}_belleksiz.json" for x in KILITLI]


# ------------------------------------------------------------------ C0
def c0(klasor, girdi, tani):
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
    gunluk = GUNLUK_ADLARI if tani == 'T2' else (PARCA_DOSYASI, KAPI_DOSYASI, KISA_KAYDI)
    eksik_s = [a for a in adlar(tani) if a not in ust]
    eksik_g = [a for a in gunluk if a not in ust and f'gunluk/{a}' not in ust]
    yarim = [a for a in bulunan if a.endswith('.parca.json') or a.endswith('.tmp')]
    beklenmeyen = [a for a in bulunan if a not in adlar(tani) and a not in gunluk
                   and a not in [f'gunluk/{g}' for g in gunluk]]
    yaz(f'toplam {len(bulunan)} dosya; beklenen sonuc {len(SONUC_ADLARI) - len(eksik_s)}/14'
        + (f', gunluk {len(gunluk) - len(eksik_g)}/3' if tani == 'T2' else ' (gunlukler sonuc klasorunde beklenmez)'))
    yaz(f'eksik sonuc: {eksik_s or "yok"}' + (f'; eksik gunluk: {eksik_g or "yok"}' if tani == 'T2' else
                                              ''.join(f'; {a}: {"YOK" if a in eksik_g else "var"}' for a in gunluk)))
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
    ('kunye', r'^jax \S+, (aygıt|jaxlib) .*'),
    ('ilerleme', r'^\[λ \S+ (belleksiz|bellekli)\] denge \d+/\d+ bitti \(\d+\.\d dk\)$'),
    ('yazildi', r'^\[λ \S+ (belleksiz|bellekli)\] yazıldı: istila_(s5_)?lam\S+\.json$'),
    ('bitti', r'^bitti$'),
    ('kapi', r'^(KAPI|kısa ufuk \[).*'),
    ('kopya_orani', r'^\[λ \S+ (belleksiz|bellekli)\] kopya oranı .*|^DUR \(kopya oranı.*'),
    ('butce', r'.*denge bütçesi doldu.*'),
    ('kayit_uyusmuyor', r'.*(kayıt noktası bu koşuyla uyuşmuyor|sürdürme ortamı ilk başlatmadan farklı).*'),
    ('ortam_denetimi', r'^ortam denetimi geçmedi.*'),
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


def _say(yol, ad, kunye_yaz=True):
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
    yaz(f'  {ad}: {len(satirlar)} satir, SHA-256 ilk 16 {sha16(yol)}; turler {dict(sorted(say.items()))}; '
        f'ondalik sayi tasiyan "diger" satiri {sayili}')
    if kunye_yaz:
        for s in satirlar:
            if tur(s) == 'kunye':
                yaz(f'    kunye: {s}')
        yaz(f'    ilerleme hucre basina: {sorted(hucre.items())}')


def c1(klasor, tani, gunluk=None):
    if tani == 'T2kopya':
        if not gunluk:
            raise Dur('C1 (T2kopya) --gunluk ister (gunlukler sonuc klasorunun disinda)')
        adlar = sorted(f for f in os.listdir(gunluk) if f.endswith('.log'))
        yaz(f'C1 gunlukler ({gunluk}; tasima yok): {len(adlar)} dosya; yalnizca satir turleri sayilir '
            '(icerik yazdirilmaz; kunye satirlari haric)')
        for g in adlar:
            _say(os.path.join(gunluk, g), g, kunye_yaz=g.startswith('kos_'))
        return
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
        _say(yol, g, kunye_yaz=(g == 'kos_L4.log'))


# ------------------------------------------------------------------ C2
def _girdi_denetimi(k, ad, girdi, h):
    etiket, _ = adin_parcalari(ad)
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


def kunye_denetimi(klasor, ad, girdi, tani='T2', jax_beklenen=None):
    """Dondurur: (hatalar, sinirliliklar, k, kollar, nd). Sonuc alanlarini dondurmez."""
    d = yukle(klasor, ad)
    k, kollar, nd = d.get('kosul', {}), d.get('kollar'), len(d.get('dengeler', []))
    del d
    h, s = [], []
    anah, sabit, kod = (KOSUL_T2, SABIT_T2, KOD_T2) if tani == 'T2' else (KOSUL_KOPYA, SABIT_KOPYA, KOD_KOPYA)
    eksik = [a for a in anah if a not in k]
    if eksik:
        h.append(f'kosul eksik {eksik}')
    for a, b in sabit.items():
        if k.get(a) != b or type(k.get(a)) is not type(b):
            h.append(f'{a}={k.get(a)!r} (beklenen {b!r})')
    if k.get('kod') != kod:
        h.append(f'kod={k.get("kod")}')
    _girdi_denetimi(k, ad, girdi, h)
    _, yerl = adin_parcalari(ad)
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
    if tani == 'T2':
        if k.get('aygit') != 'Tesla T4' or k.get('platform') != 'gpu':
            s.append(f'aygit/platform {k.get("aygit")!r}/{k.get("platform")!r}')
        if k.get('jax_surumu') != '0.11.1':
            s.append(f'jax_surumu {k.get("jax_surumu")!r}')
        if k.get('surdurme'):
            s.append(f'surdurme {k.get("surdurme")}')
        return h, s, k, kollar, nd
    # T2kopya (§24.79 A, C)
    if k.get('bayraklar') != BAYRAK_KOPYA:
        h.append(f'bayraklar={k.get("bayraklar")}')
    if k.get('aygit') != KART or k.get('platform') != 'gpu':
        h.append(f'kart/platform {k.get("aygit")!r}/{k.get("platform")!r} (beklenen {KART!r}/gpu)')
    if DET_BAYRAK not in str(k.get('xla_flags', '')).split():
        h.append(f'XLA_FLAGS {k.get("xla_flags")!r} (deterministik bayrak yok)')
    if jax_beklenen is not None and k.get('jax_surumu') != jax_beklenen:
        h.append(f'jax_surumu {k.get("jax_surumu")!r} (beklenen {jax_beklenen!r}, J)')
    for x in k.get('surdurme') or []:
        fark = [a for a in ORTAM if x.get(a) != k.get(a)]
        if fark:
            h.append(f'surdurme ortami farkli {fark} ({x.get("utc")})')
    if k.get('surdurme'):
        s.append(f'surdurme {[(x.get("utc"), x.get("ilk_denge")) for x in k["surdurme"]]}')
    return h, s, k, kollar, nd


def parcalar(klasor):
    """§24.81 A5: parcalar.json (o6_istila.py surum 4). Dondurur: (parca sayisi, kestirilen birim). Yoksa, okunamazsa ya da
    parca sayisi 6'yi asarsa Dur (butunluk)."""
    yol = os.path.join(klasor, PARCA_DOSYASI)
    if not os.path.exists(yol):
        raise Dur(f'{PARCA_DOSYASI} yok (o6_istila.py surum 5 her parcayi yazar; butunluk, §24.81 E)')
    d = yukle(klasor, PARCA_DOSYASI)
    if not isinstance(d, list) or not d or any('sure_s' not in x or 'no' not in x for x in d):
        raise Dur(f'{PARCA_DOSYASI} okunamiyor ya da alan eksik')
    if len(d) > EN_COK_PARCA:
        raise Dur(f'{PARCA_DOSYASI}: {len(d)} parca > {EN_COK_PARCA} (§24.81 A3)')
    return len(d), sum(float(x['sure_s']) for x in d) / 3600 * BIRIM_SAAT


def c2(klasor, girdi, tani, jax_beklenen=None):
    yaz('C2 kunye (okunan: kosul, kollar, len(dengeler); ozet ve dengeler icerigi okunmaz)')
    if tani == 'T2kopya':
        n, b = parcalar(klasor)
        yaz(f'{PARCA_DOSYASI}: {n} parca, kestirilen ~{b:.2f} birim (T4 {BIRIM_SAAT} birim/saat; sinir 20, §24.81 A3)')
    gecersiz, zaman, ortamlar = [], [], set()
    for ad in adlar(tani):
        if not os.path.exists(os.path.join(klasor, ad)):
            yaz(f'  {ad}: YOK (C2\'ye girmez)')
            gecersiz.append(ad)
            continue
        h, s, k, kollar, nd = kunye_denetimi(klasor, ad, girdi, tani, jax_beklenen)
        if tani == 'T2':
            ortamlar.add((k.get('aygit'), k.get('platform'), k.get('jax_surumu'), k.get('numpy_surumu')))
        else:
            ortamlar.add(tuple(k.get(a) for a in ORTAM + ('numpy_surumu', 'python_surumu', 'matmul_hassasiyeti')))
        zaman.append((ad, k.get('baslama_utc')))
        ek = '' if tani == 'T2' else (f', jaxlib {k.get("jaxlib_surumu")}, XLA_FLAGS {k.get("xla_flags")!r}, '
                                      f'lam_dizge {k.get("lam_dizge")!r}, argv {k.get("argv")}')
        sd = k.get('surdurme') if tani == 'T2' else len(k.get('surdurme') or [])
        yaz(f'  {ad}: {"GECERLI" if not h else "GECERSIZ"}; aygit {k.get("aygit")!r} {k.get("platform")!r}, '
            f'jax {k.get("jax_surumu")}, numpy {k.get("numpy_surumu")}{ek}, surdurme {sd}, '
            f'baslama {k.get("baslama_utc")}, kollar {kollar}, len(dengeler) {nd}')
        for x in h:
            yaz(f'      hata: {x}')
        for x in s:
            yaz(f'      sinirlilik: {x}')
        if h:
            gecersiz.append(ad)
    if tani == 'T2':
        yaz(f'aygit/platform/jax/numpy kumesi: {sorted(map(str, ortamlar))} ({"14unde ayni" if len(ortamlar) == 1 else "FARKLI"})')
    else:
        yaz(f'ortam kumesi: {sorted(map(str, ortamlar))} ({"hepsinde ayni" if len(ortamlar) == 1 else "FARKLI"})')
    if tani == 'T2kopya' and len(ortamlar) > 1:
        yaz('      sinirlilik: hucreler arasi ortam farki (tur (2), "calistirma ortami farki"); kollar arasi eslesme '
            'her dosyanin icinde (§24.79 A3)')
    t = [z for _, z in zaman]
    artan = all(a is not None and b is not None and a < b for a, b in zip(t, t[1:]))
    yaz(f'baslama_utc kosu sirasiyla (λ artan, belleksiz -> bellekli) kesin artan: {artan}')
    if not artan:
        for (a1, z1), (a2, z2) in zip(zaman, zaman[1:]):
            if not (z1 and z2 and z1 < z2):
                yaz(f'      sapma: {a1} {z1} -> {a2} {z2}')
    yaz(f'gecersiz: {gecersiz or "yok"}')
    kilitli_gecersiz = [a for a in gecersiz if a in kilitli_adlar(tani)]
    if kilitli_gecersiz:
        yaz(f'KILITLI HUCRE GECERSIZ: {kilitli_gecersiz} -> o λ\'da ' + ('ongoru okunmaz' if tani == 'T2' else 'okuma yapilmaz'))


# ------------------------------------------------------------------ kapi kaydi sarti (surum 4; §24.100)
def kapi_okuma_yukle():
    d = os.path.dirname(os.path.abspath(__file__)); yol = os.path.join(d, 'kapi_okuma.py')
    if not os.path.exists(yol) or sha16(yol) != BEKLENEN_KAPI_OKUMA:
        raise Dur(f'kapi_okuma.py ozeti {sha16(yol) if os.path.exists(yol) else "YOK"}, beklenen {BEKLENEN_KAPI_OKUMA}')
    if d not in sys.path:
        sys.path.insert(0, d)
    import kapi_okuma
    return kapi_okuma


def kapi_kosulu(klasor, eklenti, jax_beklenen):
    """§24.95 B, D-020 Ek m. 2, D-021 Ek m. 1: parcalar.json'daki her parca bir kapi kaydina. Okunan: parcalar.json,
    istila dosyalarinin kosul.kucuk alani. Dondurur: kapi_okuma.denetim ozeti; tutmazsa Dur."""
    KO = kapi_okuma_yukle()
    yol = os.path.join(klasor, PARCA_DOSYASI)
    if not os.path.exists(yol):
        raise Dur(f'{PARCA_DOSYASI} yok (kapi sarti parcalara baglanamaz; butunluk, §24.81 E)')
    P = yukle(klasor, PARCA_DOSYASI)
    if not isinstance(P, list) or not P:
        raise Dur(f'{PARCA_DOSYASI} okunamiyor')
    kucuk = set()
    for ad in S5_ADLARI:
        if os.path.exists(os.path.join(klasor, ad)):
            d = yukle(klasor, ad)
            kucuk.add(bool((d.get('kosul') or {}).get('kucuk')))
            del d
    if len(kucuk) != 1:
        raise Dur(f'istila dosyalarinda kucuk kumesi {sorted(kucuk)} (tek deger olmali)')
    kv = next(iter(kucuk)); bas = []
    for x in P:
        if not x.get('baslama_utc') or not x.get('jax_surumu'):
            raise Dur(f"{PARCA_DOSYASI} parca {x.get('no')}: baslama_utc ya da jax_surumu yok")
        bas.append(dict(utc=x['baslama_utc'], kucuk=kv, jax=x['jax_surumu'], kaynak=f"parca {x.get('no')}"))
    try:
        return KO.denetim(klasor, bas, 'o6_istila.py', eklenti, jax_beklenen)
    except KO.Dur as e:
        raise Dur(f'kapi kaydi: {e}')


# ------------------------------------------------------------------ surum 5'in iki butunluk satiri (§24.122 B, C)
def s5_kosulu(klasor, jax_beklenen):
    """Kisa ufuk kapisi ve kopya orani. Okunan: kapi_kisa_ufuk.json; sonuc dosyalarinin kosul, kopya_orani alanlari ve yalnizca kontrol kolunun
    toplam nufusu. Dondurur: (satirlar, denetlenemeyen hucreler). Tutmazsa Dur: hicbir sonuc acilmaz."""
    if any(a.startswith('GECERSIZ_') for a in os.listdir(klasor)):
        raise Dur('klasorde GECERSIZ_ sonuc var (kopya orani DUR; §24.122 C): hicbir sonuc acilmaz')
    if not os.path.exists(os.path.join(klasor, KISA_KAYDI)):
        raise Dur(f'{KISA_KAYDI} yok (kisa ufuk kapisi; §24.122 B)')
    k = yukle(klasor, KISA_KAYDI)
    if k.get('karar') not in ('gecti', 'gecti_sinirli') or k.get('kucuk') is not False or k.get('yol') != 'toplu':
        raise Dur(f"{KISA_KAYDI}: karar {k.get('karar')!r}, kucuk {k.get('kucuk')!r}, yol {k.get('yol')!r}")
    if k.get('kod') != dict(KOD_KOPYA, **{'o6_jax_e_v11.py': V11_OZETI}):
        raise Dur(f"{KISA_KAYDI}: kod {k.get('kod')}")
    o = k.get('ortam') or {}
    if o.get('jax_surumu') != jax_beklenen or o.get('aygit') != KART or DET_BAYRAK not in str(o.get('xla_flags', '')).split():
        raise Dur(f'{KISA_KAYDI}: ortam {o}')
    kapali, sat = [], []
    var = [a for a in S5_ADLARI if os.path.exists(os.path.join(klasor, a))]
    if sorted(x + '.json' for x in k.get('oran') or {}) != sorted(var):
        raise Dur(f"{KISA_KAYDI}: oran satirlari {sorted(k.get('oran') or {})}, sonuc dosyalari {var}")
    for ad in var:
        d = yukle(klasor, ad); r = d.get('kopya_orani'); q = d.get('kosul') or {}
        x = [np.asarray(e['kontrol']['seri']['n'], float).sum(-1).mean(0) for e in d.get('dengeler', []) if e['disarida'] is None]
        del d
        if r is None or json.dumps(r, sort_keys=True) != json.dumps(k['oran'][ad[:-5]], sort_keys=True):   # nan = nan
            raise Dur(f'{ad}: kopya_orani yok ya da kapi kaydindakiyle ayni degil')
        if any(q.get(a) != o.get(a) for a in ORTAM):
            raise Dur(f'{ad}: ortam kisa ufuk kapisininkinden farkli')
        with np.errstate(divide='ignore', invalid='ignore'):
            y = float(np.exp(np.mean([np.log(n[1:].mean() / n[0]) for n in x]))) if x else float('nan')
        if r['denge'] != len(x) or not (ayni(y, r['oran']) or (math.isnan(y) and math.isnan(r['oran']))):
            raise Dur(f'{ad}: kopya orani yeniden hesapla ayni degil')
        if r['karar'] == 'denetlenemedi' and len(x) < 24:
            kapali.append(ad)
        elif r['karar'] != 'gecti' or len(x) < 24 or not abs(y - 1) <= ORAN_SINIRI:
            raise Dur(f"{ad}: kopya orani {r['karar']} ({y:.5f}, {len(x)} denge)")
        sat.append(f"{ad[:-5]} {y:.5f} ({r['karar']})")
    return [f"kisa ufuk kapisi {k['karar']} {k.get('neden') or ''}; kopya orani {len(sat)} hucrede denetlendi, denetlenemeyen {len(kapali)}"] + sat, kapali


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


def c3(klasor, tani):
    yaz(f'C3 λ eslemesi (tolerans {TOLERANS:g}, adla capraz denetim)')
    for ad in adlar(tani):
        if not os.path.exists(os.path.join(klasor, ad)):
            yaz(f'  {ad}: YOK')
            continue
        lam, i, fark = c3_tek(klasor, ad)
        dz = '' if tani == 'T2' else f'; ham dizge {yukle(klasor, ad)["kosul"].get("lam_dizge")!r}'
        yaz(f'  {ad}: lam {lam!r} -> λ_{i + 1} = {LAMBDALAR[i]!r} ({ETIKET[i]}); goreli fark {fark:.3e}{dz}')
        if tani == 'T2kopya':
            if lam != LAMBDALAR[i]:
                raise Dur(f'{ad}: lam kanonik degil ({lam!r}); o6_istila.py kanonik yazar')
            continue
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


def _deltalar(dengeler, W, R, m):
    """Seriden Delta = r_sinanan - r_kontrol (disaridakiler haric) ve kol basina tukenen denge sayisi."""
    dl, tuk = [], {'kontrol': 0, 'sinanan': 0}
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
            tuk[kol] += int(n.sum() == 0)
            r[kol] = r_hat(n.sum(), R, m, W)
        dl.append(r['sinanan'] - r['kontrol'])
    return np.asarray(dl, float), tuk


def _bs(x, B, tohum):
    if len(x) == 0:
        return [float('nan'), float('nan')]
    rng = np.random.default_rng(tohum)
    bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    lo, hi = np.percentile(bs, [5, 95])
    return [float(lo), float(hi)]


def _t(x):
    if len(x) < 2:
        return [float('nan'), float('nan')]
    hw = T95[len(x) - 2] * float(np.std(x, ddof=1)) / math.sqrt(len(x))
    return [float(np.mean(x)) - hw, float(np.mean(x)) + hw]


def yeniden_hesap(dengeler, W, R, m, B, tohum):
    """Seriden r-hat (n'nin istilaci sutunu), Delta = sinanan - kontrol, bootstrap %90 GA (surum 1 ile ayni)."""
    x, _ = _deltalar(dengeler, W, R, m)
    if len(x) == 0:
        return float('nan'), [float('nan'), float('nan')]
    return float(np.mean(x)), _bs(x, B, tohum)


def yeniden_hesap_tam(dengeler, W, R, m, B, tohum):
    """Surum 2: ortalama, bootstrap GA90, t GA90 ve tukenen sayilari."""
    x, tuk = _deltalar(dengeler, W, R, m)
    g1 = float(np.mean((x - x.mean()) ** 3) / np.mean((x - x.mean()) ** 2) ** 1.5) if len(x) > 2 and np.std(x) > 0 else float('nan')
    return dict(Delta_ort=float(np.mean(x)) if len(x) else float('nan'), Delta_GA90=_bs(x, B, tohum),
                Delta_GA90_t=_t(x), tukenen_kontrol=tuk['kontrol'], tukenen_sinanan=tuk['sinanan'], n=len(x), carpiklik=g1)


def karar(ga):
    """T2 karar tablosu (§24.53 C4)."""
    if ga[0] > 0:
        return 1, 'alt uc > 0: ongoru TUTMADI (bu λ\'da A1 terslige aciklama olmuyor)'
    if ga[1] < 0:
        return 3, 'ust uc < 0: ongoruyle UYUMLU (bellekli istilaci belleksiz yerleside geriliyor)'
    return 2, 'GA 0\'i iceriyor: ongoruyle uyumlu, ZAYIF (bellekli ustunlugu ayirt edilmedi)'


K1_METIN = {
    '1': 'alt uc > 0: A2 istilayi pozitif yapmaya tek basina yetiyor; yogunluga bagli mekanizma istilayi engellemiyor. '
         'A1 dislanmaz (A1 + A2 birlikte olabilir), yalnizca bu λ\'da belirleyici degil.',
    '2': '0\'i iceriyor ve T2 hucresinin ust ucu < 0: A2 gerilemeyi gideriyor ama kalabalikta ustunluk saglamiyor; '
         'A1 dislanamaz.',
    '2g': '0\'i iceriyor ve T2 hucresinin ust ucu < 0, ama GA90 genisligi T2 hucresininkinin iki katini asiyor: '
          'GUC YETERSIZ, ayirt edilemedi.',
    '3': '0\'i iceriyor, obur durum: AYIRT EDILEMEDI (kilitli hucrelerde beklenmez; yalnizca betimsel hucrelerde).',
    '4': 'ust uc < 0: A2 tek basina yetmez; aktarimla da bellekli istilaci geriliyor; yogunluga bagli bir mekanizma '
         'gerekir. A1 bunlardan biri; ozgul mekanizmasi (sahte egim) bununla gosterilmis olmaz.',
    'tanimsiz': 'GA90 tanimsiz (etkin E < 2): okunmaz.',
}


def k1_satir(ga, ust_T2, gen, gen_T2):
    """K1 okuma tablosu (§24.71; §24.56 B'nin yerine). ga: Delta_kopya'nin GA90'i; ust_T2, gen_T2: T2 karsilik hucresi."""
    if not (np.isfinite(ga[0]) and np.isfinite(ga[1])):
        return 'tanimsiz'
    if ga[0] > 0:
        return '1'
    if ga[1] < 0:
        return '4'
    if ust_T2 < 0:
        return '2g' if gen > GUC_KAT * gen_T2 else '2'
    return '3'


def ayni(a, b):
    return abs(a - b) <= 1e-12 * max(1.0, abs(a), abs(b))


# ------------------------------------------------------------------ C4
def c4(klasor, girdi, tani='T2', t2_klasor=None, jax_beklenen=None, kapali=()):
    if tani == 'T2kopya':
        return c4_kopya(klasor, girdi, t2_klasor, jax_beklenen, kapali)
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


def t2_hucre(t2_klasor, girdi, ad, W='1000', denetle_ref=True):
    """T2'nin karsilik hucresi: surum 1 kunye denetimi, seriden yeniden hesap ve (kilitlide) §24.54 C4 degerleri.
    Dondurur: dict(Delta_ort, Delta_GA90, GA90_genislik, tukenen_kontrol, tukenen_sinanan) ya da Dur."""
    if not t2_klasor or not os.path.exists(os.path.join(t2_klasor, ad)):
        raise Dur(f'T2 karsilik hucresi yok: {ad} (--t2_klasor)')
    h, _, _, _, _ = kunye_denetimi(t2_klasor, ad, girdi, 'T2')
    if h:
        raise Dur(f'T2 karsilik hucresi kunye GECERSIZ: {ad} {h}')
    d = yukle(t2_klasor, ad); a = d['kosul']['ayar']; w = d['ozet'][f'W{W}']
    yh = yeniden_hesap_tam(d['dengeler'], int(W), d['kosul']['R'], d['kosul']['m'], a['bootstrap'], a['bootstrap_tohum'])
    del d
    if not (ayni(yh['Delta_ort'], w['Delta_ort']) and all(ayni(x, y) for x, y in zip(yh['Delta_GA90'], w['Delta_GA90']))):
        raise Dur(f'T2 {ad}: yeniden hesap ozet ile ayni degil')
    etiket, _ = adin_parcalari(ad)
    if denetle_ref and W == '1000' and ad in kilitli_adlar():
        r = REF_T2[etiket]
        if not (ayni(w['Delta_ort'], r['Delta_ort']) and all(ayni(x, y) for x, y in zip(w['Delta_GA90'], r['Delta_GA90']))):
            raise Dur(f'T2 {ad}: §24.54 C4\'te raporlanan degerlerle ayni degil')
    return dict(Delta_ort=w['Delta_ort'], Delta_GA90=w['Delta_GA90'], GA90_genislik=w['GA90_genislik'],
                tukenen_kontrol=yh['tukenen_kontrol'], tukenen_sinanan=yh['tukenen_sinanan'])


def _ozet_denetle(ad, w, yh):
    ok = ayni(yh['Delta_ort'], w['Delta_ort'])
    ok &= all(ayni(x, y) for x, y in zip(yh['Delta_GA90'], w['Delta_GA90']))
    ok &= all(ayni(x, y) for x, y in zip(yh['Delta_GA90_t'], w['Delta_GA90_t']))
    ok &= yh['tukenen_kontrol'] == w['tukenen_kontrol'] and yh['tukenen_sinanan'] == w['tukenen_sinanan']
    if not ok:
        raise Dur(f'{ad}: yeniden hesap (bootstrap, t, tukenen) ozet ile ayni degil')


def c4_kopya(klasor, girdi, t2_klasor, jax_beklenen, kapali=()):
    yaz('C4 T2 x \'kopya\' kilitli okuma (K1, §24.71; §24.56 B\'nin yerine): λ = 1/256 ve 4, belleksiz yerlesik, W = 1000. '
        'Karar bootstrap GA90 ile; t araligi betimsel (K2).')
    satirlar = []
    for ad in kilitli_adlar('T2kopya'):
        if not os.path.exists(os.path.join(klasor, ad)):
            yaz(f'  {ad}: YOK -> bu λ\'da okuma yapilmaz')
            continue
        if ad in kapali:
            yaz(f'  {ad}: kopya orani denetlenemedi -> okunmaz, karar kullanicinin (§24.122 C)')
            continue
        h, _, _, _, _ = kunye_denetimi(klasor, ad, girdi, 'T2kopya', jax_beklenen)
        if h:
            yaz(f'  {ad}: kunye GECERSIZ {h} -> bu λ\'da okuma yapilmaz')
            continue
        lam, i, _ = c3_tek(klasor, ad)
        if lam != LAMBDALAR[i]:
            yaz(f'  {ad}: lam kanonik degil -> okunmaz'); continue
        t2 = t2_hucre(t2_klasor, girdi, ad.replace('_s5_', '_'))
        d = yukle(klasor, ad)
        oz = d['ozet']; w = oz['W1000']; a = d['kosul']['ayar']
        yh = yeniden_hesap_tam(d['dengeler'], 1000, d['kosul']['R'], d['kosul']['m'], a['bootstrap'], a['bootstrap_tohum'])
        del d
        etkin = oz['denge_sayisi'] - oz['disarida']
        yaz(f'  {ad} (λ = {ETIKET[i]}):')
        yaz(f'    ozet: denge_sayisi {oz["denge_sayisi"]}, disarida {oz["disarida"]}, etkin E {etkin}')
        yaz(f'    W1000: Delta_ort {w["Delta_ort"]!r}; GA90 (bootstrap, karar) {w["Delta_GA90"]!r}, genislik '
            f'{w["GA90_genislik"]!r}; GA90 (t, betimsel) {w["Delta_GA90_t"]!r}, genislik {w["GA90_t_genislik"]!r}')
        yaz(f'    r_kontrol_ort {w["r_kontrol_ort"]!r} (beklenen ~0; yas sifirlamasi ve uyaniklik); tukenen denge '
            f'(W = 1000, havuzlanmis istilaci 0): sinanan {w["tukenen_sinanan"]}, kontrol {w["tukenen_kontrol"]}')
        _ozet_denetle(ad, w, yh)
        yaz('    yeniden hesap (seriden: bootstrap, t, tukenen) ozet ile ayni')
        yaz(f'    betimsel (§24.79 R22-2): Delta dagiliminin carpikligi g1 = {yh["carpiklik"]:+.3f} '
            '(|g1| buyukse iki aralik da nominalin altinda kapsayabilir)')
        yaz(f'    T2 karsilik hucresi (§24.54 C4 ile ayni): Delta {t2["Delta_ort"]!r}, GA90 {t2["Delta_GA90"]!r}, '
            f'genislik {t2["GA90_genislik"]!r}; tukenen sinanan {t2["tukenen_sinanan"]}, kontrol {t2["tukenen_kontrol"]}')
        sb = k1_satir(w['Delta_GA90'], t2['Delta_GA90'][1], w['GA90_genislik'], t2['GA90_genislik'])
        st = k1_satir(w['Delta_GA90_t'], t2['Delta_GA90'][1], w['GA90_t_genislik'], t2['GA90_genislik'])
        oran = w['GA90_genislik'] / t2['GA90_genislik']
        yaz(f'    K1 satir {sb} (bootstrap): {K1_METIN[sb]}')
        yaz(f'    genislik orani (kopya / T2) {oran:.4f} (esik {GUC_KAT:g})')
        yaz(f'    t araligiyla satir {st}' + ('' if st == sb else ' -> YONTEMLER FARKLI SATIRDA; ikisi de raporlanir, '
                                              'karar bootstrap ile (K2)'))
        icinde = w['Delta_GA90'][0] <= t2['Delta_ort'] <= w['Delta_GA90'][1]
        yaz(f'    betimsel (D-013): Delta_T2 Delta_kopya\'nin GA90\'inda mi: {icinde}')
        sifir = (w['tukenen_sinanan'] == w['tukenen_kontrol'] == t2['tukenen_sinanan'] == t2['tukenen_kontrol'] == 0)
        if sifir:
            yaz(f'    betimsel: Delta_kopya - Delta_T2 = {w["Delta_ort"] - t2["Delta_ort"]!r} (iki hucrede tukenen 0)')
        else:
            yaz('    betimsel: Delta_kopya - Delta_T2 yazilmaz (tukenen denge var; §24.56 B)')
        satirlar.append((ETIKET[i], sb))
    if len(satirlar) == 2:
        if satirlar[0][1] == satirlar[1][1]:
            yaz(f'ortak: iki λ ayni satirda ({satirlar[0][1]})')
        else:
            yaz(f'ortak: KARISIK ({satirlar}); ortak karar turetilmez (coklu λ duzeltmesi yok)')
    else:
        yaz(f'ortak: yalnizca {len(satirlar)} λ okunabildi')
    yaz('yorum sinirlari: R19-4 (kanit gucu sinirli, yalnizca A0B0 genomlari), §24.70 B2 (yon rastgelelestirmesi; '
        '\'paylas\'a genellenemez), §24.79 R (kontrol kolunda |W_in| > 5 kirpmasi A0B0\'da etkisiz).')


# ------------------------------------------------------------------ C5
def c5(klasor, girdi, tani='T2', t2_klasor=None, jax_beklenen=None, kapali=()):
    yaz('C5 BETIMSEL (VERI SONRASI damgasi; ongoru degil' + ('; λ1 hucreleri D-008 dipnotuyla)' if tani == 'T2' else ')'))
    tablo = {}
    for ad in adlar(tani):
        if not os.path.exists(os.path.join(klasor, ad)):
            continue
        if ad in kapali:
            yaz(f'  {ad}: kopya orani denetlenemedi, girmez')
            continue
        h, _, _, _, _ = kunye_denetimi(klasor, ad, girdi, tani, jax_beklenen)
        if h:
            yaz(f'  {ad}: gecersiz, girmez')
            continue
        lam, i, _ = c3_tek(klasor, ad)
        _, yerl = adin_parcalari(ad)
        d = yukle(klasor, ad)
        oz = d['ozet']
        dip = ' [λ1: 0.000976562, D-008]' if (i == 0 and tani == 'T2') else ''
        kil = ' [kilitli hucre]' if ad in kilitli_adlar(tani) else ''
        yaz(f'  {ad}{dip}{kil}: denge {oz["denge_sayisi"]}, disarida {oz["disarida"]}')
        for W in W_HEPSI:
            w = oz['W' + W]
            ek = ''
            if tani == 'T2kopya':
                ek = (f'; t GA90 [{w["Delta_GA90_t"][0]:+.4f}, {w["Delta_GA90_t"][1]:+.4f}]; tukenen sinanan '
                      f'{w["tukenen_sinanan"]}, kontrol {w["tukenen_kontrol"]}')
            yaz(f'    W{W}: Delta {w["Delta_ort"]:+.4f} GA90 [{w["Delta_GA90"][0]:+.4f}, {w["Delta_GA90"][1]:+.4f}] '
                f'genislik {w["GA90_genislik"]:.4f} ayirt {w["ayirt_edildi"]}; r_kontrol {w["r_kontrol_ort"]:+.4f} '
                f'(sd {w["r_kontrol_sd"]:.4f}), r_sinanan {w["r_sinanan_ort"]:+.4f} (sd {w["r_sinanan_sd"]:.4f}){ek}')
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
        yaz(f'    {e}{"*" if (i == 0 and tani == "T2") else ""} | {p[0]} | {p[1]}')
    if tani == 'T2':
        yaz('  * λ1 = 0.000976562 ile kostu (1/1024\'ten goreli 5,12e-7; D-008, §24.54 C3)')
        return
    if not t2_klasor:
        yaz('  Delta_kopya - Delta_T2: --t2_klasor verilmedi, yazilmaz')
        return
    yaz('  Delta_kopya - Delta_T2, W = 1000 (yalnizca iki hucrede de tukenen 0 iken; §24.56 B); λ1 T2\'de 0.000976562 ile kostu:')
    for i, e in enumerate(ETIKET):
        for y in YERLESIKLER:
            w = tablo.get((i, y, '1000'))
            if not w:
                continue
            ad = f'istila_lam{e}_{y}.json'
            try:
                t2 = t2_hucre(t2_klasor, girdi, ad, '1000', denetle_ref=False)
            except Dur as x:
                yaz(f'    {e} {y}: T2 hucresi okunamadi ({x})'); continue
            if w['tukenen_sinanan'] == w['tukenen_kontrol'] == t2['tukenen_sinanan'] == t2['tukenen_kontrol'] == 0:
                yaz(f'    {e} {y}: {w["Delta_ort"] - t2["Delta_ort"]:+.4f}')
            else:
                yaz(f'    {e} {y}: yazilmaz (tukenen: kopya {w["tukenen_sinanan"]}/{w["tukenen_kontrol"]}, '
                    f'T2 {t2["tukenen_sinanan"]}/{t2["tukenen_kontrol"]})')


# ------------------------------------------------------------------ calistirici
def main(argv=None):
    global _CIKTI
    ap = argparse.ArgumentParser()
    ap.add_argument('--tani', required=True, choices=['T2', 'T2kopya'])
    ap.add_argument('--basamak', required=True, choices=['C0', 'C1', 'C2', 'C3', 'C4', 'C5'])
    ap.add_argument('--klasor', required=True, help='sonuc klasoru (istila_lam*.json)')
    ap.add_argument('--girdi', required=True, help='A0B0 klasoru (df_lam*.json; C2 girdi denetimi)')
    ap.add_argument('--t2_klasor', default=None, help='T2kopya C4/C5: T2 sonuc klasoru (T2_A0B0)')
    ap.add_argument('--gunluk', default=None, help='T2kopya C1: gunluk klasoru (kos_*.log)')
    ap.add_argument('--jax', default=None, help='T2kopya: beklenen jax surumu (J0; verilirse farki gecersiz sayar)')
    ap.add_argument('--eklenti', default=None, help='T2kopya C2/C4/C5: eklenti_<UTC>.json klasoru (gunluk/J; D-021 Ek m. 1)')
    ap.add_argument('--cikti', default=None, help='ciktinin eklenecegi metin dosyasi')
    g = ap.parse_args(argv)
    _CIKTI = g.cikti
    if g.tani == 'T2kopya' and g.basamak in ('C2', 'C4', 'C5') and not g.jax:
        ap.error('--tani T2kopya ' + g.basamak + ': --jax X zorunlu (J0\'da sabitlenen surum; A2, §24.84 D)')
    if g.tani == 'T2kopya' and g.basamak in ('C2', 'C4', 'C5') and not g.eklenti:
        ap.error('--tani T2kopya ' + g.basamak + ': --eklenti <gunluk/J> zorunlu (D-021 Ek m. 1; §24.100)')
    yaz(f'== acma_T2.py surum {SURUM} ({sha16(os.path.abspath(__file__))}), tani {g.tani}, basamak {g.basamak}, '
        f'{datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")} ==')
    t = g.tani; kapali = ()
    try:
        if t == 'T2kopya' and g.basamak in ('C2', 'C4', 'C5'):
            k = kapi_kosulu(g.klasor, g.eklenti, g.jax)
            yaz(f"kapi kaydi: {k['kayit_sayisi']} kayit, {len(k['eslesme'])} parca bire bir, J0 {k['j0']['kimlik']} (X "
                f"{k['j0']['X']}); eklenti kayitlari {[x['dosya'] for x in k['eklenti']]} gecti (§24.95 B, D-021 Ek m. 1)")
            m, kapali = s5_kosulu(g.klasor, g.jax); yaz('\n  '.join(m if g.basamak == 'C2' else m[:1]))
        dict(C0=lambda: c0(g.klasor, g.girdi, t), C1=lambda: c1(g.klasor, t, g.gunluk),
             C2=lambda: c2(g.klasor, g.girdi, t, g.jax), C3=lambda: c3(g.klasor, t),
             C4=lambda: c4(g.klasor, g.girdi, t, g.t2_klasor, g.jax, kapali),
             C5=lambda: c5(g.klasor, g.girdi, t, g.t2_klasor, g.jax, kapali))[g.basamak]()
    except Dur as e:
        yaz(f'DUR: {e}')
        yaz('(butunluk DUR\'u karar dali degildir: neden kaydi, duzeltme yeni kod surumu ve yeni bolumle; okuma kurali '
            'degismez; §24.81 E)')
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
