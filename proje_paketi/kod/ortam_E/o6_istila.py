"""
Ö6 – 1b-bellek, tanı T2 ve T2 × 'kopya': taşıma kapasitesinde istila uygunluğu (§24.35 T2; tasarım §24.46 C;
kararlar §24.47, §24.49; T2 × 'kopya' §24.56, §24.59 D, §24.71 K1–K2; kayıt §24.79).
Sürüm 5, 24 Aralık 2026. Birincil veri üretmez (tanı; betimsel). o6_jax_e.py sürüm 12'yi ve o6_degerC.py sürüm 6'yı
DEĞİŞTİRMEDEN kullanır; motor değişikliği yoktur (istila analiz katmanında, nötr gen etiketiyle).

Sürüm 5'te değişenler (tasarım §24.122, Ek 4 ve Ek 5; kayıt §24.125). Ölçü, nakil, λ, E, R ve özet alanları aynı:
  * Motor sürüm 12 (o6_jax_e.py `4181744559f3414d`). YOL 'toplu' (vmap); künyede `yol`. 'tek' yalnızca --kucuk ile (sınama).
  * Kısa ufuk kapısı (kapi_kisa.py): sonuç klasörü başına bir kez, ilk dengeden önce; kayıt kapi_kisa_ufuk.json. Geçmeden denge
    koşulmaz; 14–24 çıkan tek işte inceleme adımı kendiliğinden koşar. Sürdürmede özetler ve ortam denetlenir, kapı yinelenmez.
  * Kopya oranı satırı: hücre bitince yalnızca kontrol kolunda kopya 1–7 / kopya 0 toplam nüfusu; |oran − 1| > 0,01 ise DUR: kalan
    hücreler koşulmaz, bütün sonuçlar GECERSIZ_ ön ekiyle ayrılır. Ekrana yalnızca GEÇTİ / DUR ve oran yazılır.
  * Dosya adları istila_s5_lam<λ>_<yerleşik>.json, parcalar_s5.json. Klasörde tanınmayan ad (başka sürümün dosyası) DUR; dosya açılmaz.
  * --hiz iletisi: {1/256, 4}'ün sınırı aşıp aşmadığı kendi süresinden (§24.107).

Sürüm 4'te değişenler (§24.81, §24.84 C; A1–A4, §24.80 A):
  * Sürdürmede aynı olması gereken ortam alanlarına NumPy sürümü, matmul hassasiyeti ve CUDA eklentisi sürümü eklendi
    (D-015 m. 2 (b), kullanıcı kararı 10:47). Künyeye ortak adlarla `ortam` (kunye_ortak.py; `aygit` sorunu, AS-42).
  * 12 saat kuralının yerine (§24.81 A): yedi λ, parçalı koşu; toplam ≤ 20 Colab birimi (T4 1,32 birim/saat), en çok 6 parça.
    Her parça sonuç klasöründeki parcalar.json'a yazılır (başlama, son denge zamanı, süre); sınır dolunca yeni parça
    başlamadan durur. --hiz kestirimi birimle verir.
  * Bütünlük DUR'u (§24.81 E): kayıt noktası uyuşmazlığında "elle incelenmeli" yerine neden kaydı ve yeni sürüm kuralı.
Sürüm 3'te değişenler (§24.79):
  * Motor sürüm 11 (o6_jax_e.py `b9907bbd15b17ebc`). --nakil zorunlu:
      'kopya' (T2 × 'kopya', §24.56 A): motor yavru_durum='kopya', ic_gurultu None, say_duzelt kapalı, benzetim_sifirla
              None (denge evresinde de); çatalda seçilen yerleşiğin durumu oe.yavru_kopya ile istilacıya geçer (tek kaynak,
              §24.59 D): Wl = clip(Wl_i + (clip(W_in(G_ist)) − clip(W_in(G_i)))), KOPYA_ANAHTAR kopya; uyanık, wake_t 0,
              yaş 0; E, konum, yön, bst yerleşikten.
      'sifir' (sürüm 2'nin kuralı; bayraklar kapalı = sürüm 10): yalnızca sürüm 2 ile birebirlik sınaması ve karşılaştırma
              içindir; kosul['tani'] 'T2'.
  * K2 (§24.71): özette yüzdelik bootstrap aralığının yanına t aralığı (ortalama ± t(0,95; n − 1)·s/√n), betimsel.
  * Ortam (talimat sürüm 7, tür (1): bir koşunun kolları ve kesilen koşunun sürdürülmesi): --kucuk olmadan yalnızca
    ekran kartında, kart 'Tesla T4' ve XLA_FLAGS'te --xla_gpu_deterministic_ops=true ise koşar; değilse durur.
  * Künye: device_kind (aygit), platform, jax ve jaxlib sürümü, XLA_FLAGS, matmul hassasiyeti, Python sürümü, sys.argv,
    --lambdalar'ın ham dizgesi; λ kanonik değere göreli 1e-5 toleransla eşlenir (§24.53 E1, E3, E5).
  * Sürdürme: kayda utc, ilk_denge, aygıt, jax/jaxlib, XLA_FLAGS yazılır; biri ilk başlatmadan farklıysa durur (§24.53 E2;
    tür (1)).
  * --gunluk KLASOR: ilerleme satırları ayrıca KLASOR/kos_<başlama UTC>.log dosyasına eklenir (sonuç klasörünün dışında;
    başlama zamanlı ad; üzerine yazılmaz; §24.53 E4, D-014 m. 8.4).

Düzenek (§24.46 C3; sürüm 2 ile aynı)
  ayar      : o6_degerC.params(λ), condition '0', mut_sd 0, üreme açık, kaynak merkezde (test_src), nmax 3000.
  denge     : yerleşik genomun 200 klonu, karışık başlangıç (test_pos), 5000 adım; 3000. adımda reset_window;
              N serisi 100 adımda bir. Denge tohumları 801–848.
  çatal     : denge durumundan R kopya. Kopya k'da yaşayan yerleşiklerden m tanesi default_rng(100·tohum + k) ile,
              yerine koymadan seçilir; genomları istilacınınkiyle değişir (nötr gen +1; yerleşikler −1); iç durum nakil
              kipine göre. Kopyanın anahtarı fold_in(anahtar, 1000 + k).
  kollar    : kontrol (istilacı = yerleşik genom) ve sınanan (istilacı = öbür aile); aynı denge, aynı seçilen bireyler,
              aynı anahtar (ortak rastgele sayılar).
  süre      : 3000 adım, gözlem 100 adımda bir; ölçü W = 1000 (2000 ve 3000 betimsel).
Ölçü (§24.46 C4)
  r̂ = (1000 / W) · ln(Σ_k n_k(W) / (R·m)), Σ = 0 ise 0,5;  Δ_e = r̂_sınanan,e − r̂_kontrol,e;
  dengeler üzerinde 10 000 bootstrap, %90 yüzdelik aralık (karar; §24.71 K2); t aralığı betimsel.
Adımlar
  --asama kos : ana koşu; E = 48. Çıktı istila_s5_lam<λ>_<yerlesik>.json. Kapının süresi ilk parçada sayılır.
  --hiz       : adım hızını ölçer, süre kestirimi (veri değildir).
  --kucuk     : küçük gölette uçtan uca deneme (sonuçlar veri değildir; ortam denetimi yapılmaz; kapı ve oran kararı yalnızca --kapili ile).
Ekrana yalnızca ilerleme satırı yazılır; sonuç sayısı yazılmaz (AS-43). Her JSON'da `kosul` künyesi vardır (AS-42).
"""
import argparse, datetime, hashlib, json, math, os, platform as _platform, re, sys, time
import numpy as np
import jax, jax.numpy as jnp
import o6_jax_e as oe
import o6_degerC as dc
import kunye_ortak as ko
import kapi_kisa as KK

SURUM = 5
MOTOR_SURUMU = 12
YOLLAR = ('toplu', 'tek')
YOL = 'toplu'                                                    # §24.122 A, Ek 5 m. 1
BEKLENEN_OZET = {'o6_jax_e.py': '4181744559f3414d', 'o6_degerC.py': '3e72c2be3898b961',
                 'o6_kademe1.py': '1cbec5d3da7f0aa3', 'kunye_ortak.py': '5772753bcb2cde50',
                 'kapi_kisa.py': '2c4a106d5f988760'}   # KOD_LISTESI.md
LAMBDALAR = dc.LAMBDALAR                                         # yedi λ (§24.47 m. 3)
KILITLI_LAMBDALAR = (1 / 256, 4.0)                               # kilitli okuma yalnızca bunlarda
GERI_CEKILME = (1 / 1024, 1 / 256, 1 / 16, 4.0)                  # geri çekilme sırası (§24.47 m. 3; §24.81 A4)
BIRIM_SINIRI = 20.0                                              # toplam Colab birimi (§24.81 A3; kullanıcı kararı)
BIRIM_SAAT = 1.32                                                # T4 birim/saat (§24.76 E)
EN_COK_PARCA = 6                                                 # ilk başlatma + en çok 5 sürdürme (§24.81 A3)
PARCA_DOSYASI = 'parcalar_s5.json'
ON_EK = 'istila_s5_lam'
GECERSIZ = 'GECERSIZ_'
KAPI_KAYDI = 'kapi_kisa_ufuk.json'
TANINAN = re.compile(r'(istila_s5_lam.+_(belleksiz|bellekli)(\.parca)?|parcalar_s5|kapi_kisa_ufuk|j4_kapi)\.json(\.tmp)?')
KAPI_LAMBDALAR = (4.0, 1 / 256)                                   # sürüm 11'in olumlu denetimi ilkinde (λ = 4)
EN_COK_KAPI = 2                                                  # ilk + çökmeden sonra bir yineleme (iki ölçünün ortak hakkı)
ORAN_SINIRI = 0.01                                               # §24.122 C
LAM_TOLERANS = 1e-5                                              # §24.53 C3
E_SABIT, R_SABIT = 48, 8                                         # §24.49 D3, D5
YERLESIKLER = ('belleksiz', 'bellekli')
GENOM = {'belleksiz': 'G_belleksiz_genom', 'bellekli': 'G_ozgun_bellekli_genom'}
OBUR = {'belleksiz': 'bellekli', 'bellekli': 'belleksiz'}
NAKILLER = ('kopya', 'sifir')
TANI = {'kopya': 'T2_kopya', 'sifir': 'T2'}
KART = 'Tesla T4'                                                # §24.79 A1 (kart sınaması yok)
DET_BAYRAK = '--xla_gpu_deterministic_ops=true'                  # §24.79 A2
BAYRAK_ADLARI = ('ic_gurultu', 'yavru_durum', 'say_duzelt', 'benzetim_sifirla')

AYAR = dict(n0=200, denge_adim=5000, pencere=3000, goz=100, istila_adim=3000, W=1000, W_betimsel=(2000, 3000),
            R=R_SABIT, m=10, ilk_tohum=801, E=E_SABIT, bootstrap=10000, bootstrap_tohum=0)
KUCUK = dict(n0=40, denge_adim=600, pencere=300, goz=50, istila_adim=300, W=100, W_betimsel=(200, 300),
             R=2, m=3, E=2)
# t(0,95; sd), sd = 1..47 (scipy.stats.t.ppf; sınamada denetlenir). K2'nin t aralığı için.
T95 = (6.313751514675, 2.919985580354, 2.353363434802, 2.131846786327, 2.015048373333, 1.943180280515, 1.89457860509,
       1.859548037531, 1.833112932656, 1.812461122812, 1.795884818704, 1.782287555649, 1.770933395987, 1.761310135775,
       1.753050355693, 1.745883676276, 1.739606726075, 1.734063606618, 1.729132811521, 1.724718242921, 1.720742902812,
       1.71714437438, 1.713871527747, 1.710882079909, 1.708140761252, 1.705617919759, 1.703288445722, 1.701130934266,
       1.699127026533, 1.697260886594, 1.695518782546, 1.693888748384, 1.69236030903, 1.690924255187, 1.68957245778,
       1.688297714117, 1.687093619596, 1.685954460167, 1.684875121711, 1.683851013336, 1.682878002133, 1.681952357468,
       1.681070703203, 1.680229976572, 1.679427392652, 1.678660413557, 1.677926721642)
KOSUL_ANAHTARLARI = ('halka', 'tani', 'nakil', 'surum', 'motor_surumu', 'bayraklar', 'kod', 'girdi', 'aygit', 'platform',
                     'jax_surumu', 'jaxlib_surumu', 'numpy_surumu', 'python_surumu', 'xla_flags', 'matmul_hassasiyeti',
                     'cuda_eklentisi', 'ortam', 'argv', 'asama', 'lam', 'lam_dizge', 'yerlesik', 'tohumlar', 'R', 'm', 'W',
                     'E', 'ayar', 'kucuk', 'baslama_utc', 'surdurme', 'yol')
ORTAM_ALANLARI = ('aygit', 'platform', 'jax_surumu', 'jaxlib_surumu', 'cuda_eklentisi', 'numpy_surumu', 'matmul_hassasiyeti',
                  'xla_flags')                                   # sürdürmede aynı olmalı (tür (1); §24.84 C)


# ------------------------------------------------------------------ ayarlar ve künye
def params(lam, kucuk=False, nakil='kopya'):
    if nakil not in NAKILLER:
        raise ValueError(f'nakil: {nakil!r}')
    p = dict(dc.params(lam, kucuk), condition='0', mut_sd=0.0,
             ic_gurultu=None, say_duzelt=False, benzetim_sifirla=None,
             yavru_durum='kopya' if nakil == 'kopya' else None)
    if kucuk:
        p['nmax'] = 300
    return p


def sha16(yol):
    with open(yol, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def kod_ozeti():
    d = os.path.dirname(os.path.abspath(__file__))
    return {f: sha16(os.path.join(d, f)) for f in ('o6_istila.py', 'o6_jax_e.py', 'o6_degerC.py', 'o6_kademe1.py', 'kunye_ortak.py', 'kapi_kisa.py')
            if os.path.exists(os.path.join(d, f))}


def simdi():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def ortam():
    """Çalıştırma ortamının künyesi: sürüm 3'ün alan adları (aygit = device_kind; acma_T2.py bunları okur) ve ortak adlarla
    `ortam` (kunye_ortak.py). İkisi aynı kaynaktan (ko.ortam())."""
    o = ko.ortam()
    return dict(aygit=o['kart'], platform=o['platform'], jax_surumu=o['jax'], jaxlib_surumu=o['jaxlib'],
                cuda_eklentisi=o['cuda_eklentisi'], numpy_surumu=o['numpy'], python_surumu=o['python'],
                xla_flags=o['xla_flags'], matmul_hassasiyeti=o['matmul_hassasiyeti'], ortam=o)


def ortam_denetimi(o, kucuk):
    """§24.79 A1–A2: ana koşu yalnızca T4'te ve deterministik işlemlerle. Döner: hata listesi (boşsa geçer)."""
    if kucuk:
        return []
    h = []
    if o['platform'] != 'gpu':
        h.append(f"platform {o['platform']!r} (beklenen 'gpu')")
    if o['aygit'] != KART:
        h.append(f"kart {o['aygit']!r} (beklenen {KART!r}; başka kart için kart sınaması yok)")
    if DET_BAYRAK not in o['xla_flags'].split():
        h.append(f"XLA_FLAGS {o['xla_flags']!r} ({DET_BAYRAK} yok)")
    return h


def eslem(x):
    """λ'yı kanonik kümeye eşler (§24.53 C3 ve E1): |x − λ_k| / λ_k ≤ 1e-5 olan tek λ_k; yoksa ya da birden çoksa hata."""
    es = [L for L in LAMBDALAR if abs(x - L) / L <= LAM_TOLERANS]
    if len(es) != 1:
        raise ValueError(f'λ {x!r}: {len(es)} kanonik eşleşme')
    return es[0]


def kosul(asama, lam, lam_dizge, yerlesik, tohumlar, R, m, W, E, girdi, a, kucuk, nakil, q, ort, argv, yol=YOL):
    return dict(halka='A0B0', tani=TANI[nakil], nakil=nakil, yol=yol, surum=SURUM, motor_surumu=MOTOR_SURUMU,
                bayraklar={k: q.get(k) for k in BAYRAK_ADLARI}, kod=kod_ozeti(), girdi=girdi, **ort,
                argv=list(argv), asama=asama, lam=lam, lam_dizge=lam_dizge, yerlesik=yerlesik, tohumlar=list(tohumlar),
                R=R, m=m, W=W, E=E, ayar=dict(a), kucuk=bool(kucuk), baslama_utc=simdi(), surdurme=[])


def genomlar(girdi, lam):
    """A0B0'ın df_lam<λ>.json dosyasından özgün bellekli ve belleksiz genomlar (§24.46 C2)."""
    yol = os.path.join(girdi, f'df_lam{lam:g}.json')
    with open(yol) as f:
        d = json.load(f)
    return {k: np.asarray(d[v], np.float32) for k, v in GENOM.items()}, {os.path.basename(yol): sha16(yol)}


# ------------------------------------------------------------------ ilerleme satırı ve günlük
_GUNLUK = None


def satir(m):
    """İlerleme satırı: ekrana ve (--gunluk verildiyse) başlama zamanlı günlüğe eklenir. Sonuç sayısı taşımaz."""
    print(m, flush=True)
    if _GUNLUK:
        with open(_GUNLUK, 'a', encoding='utf-8') as f:
            f.write(m + '\n')


# ------------------------------------------------------------------ derlenmiş işlevler
_F = {}


def _notr(q):
    return oe.layout(q['H'])[0]['neutral'][0]


def fonksiyonlar(q, goz):
    """tek: tek durumda goz adım; coklu: R kopyada (vmap) goz adım + gözlem; bir: aynı gözlemle tek kopya. Önbellekli."""
    k = oe._key(q, goz)
    if k in _F:
        return _F[k]
    eng = oe.cached_engine(q); a = _notr(q); zmax = q['shape'][2] - 1
    sx, sy = oe.test_src(q); R0 = float(q['src_R'])
    rock = eng['rock_of'](jnp.asarray((sx, sy), jnp.float32)) > 0

    def gozlem(s):
        al = s['alive']; lab = s['G'][:, a]; maske = (al & (lab > 0), al & (lab < 0))
        pos = s['pos'].astype(jnp.float32)
        dxy = jnp.sqrt((pos[:, 0] - sx) ** 2 + (pos[:, 1] - sy) ** 2)
        uz = jnp.sqrt(jnp.maximum(dxy - R0, 0.0) ** 2 + (zmax - pos[:, 2]) ** 2)   # kaynak diskine uzaklık (sürekli disk)
        n = jnp.stack([mk.sum() for mk in maske]).astype(jnp.float32)
        E = jnp.stack([jnp.where(mk, s['E'], 0.0).sum() for mk in maske]) / jnp.maximum(n, 1.0)
        u = jnp.stack([jnp.nanmedian(jnp.where(mk, uz, jnp.nan)) for mk in maske])
        Cd = jnp.where(rock, s['C'], 0.0).sum() / rock.sum()
        return dict(n=n, E=E, uzaklik=u, C_toplam=s['C'].sum(), C_disk=Cd)

    def tek(s):
        s2, o = eng['chunk'](s, goz)
        return s2, o[-1, 0]

    def coklu(s):
        s2, _ = eng['chunk'](s, goz)
        return s2, gozlem(s2)

    _F[k] = dict(tek=jax.jit(tek), coklu=jax.jit(jax.vmap(coklu)), bir=jax.jit(coklu), rock=np.asarray(rock))
    return _F[k]


# ------------------------------------------------------------------ denge evresi
def denge(q, Gy, tohum, a):
    """Yerleşik tek kültür dengesi. Döner: son durum ve C5 kayıtları (ortam ve demografi)."""
    n0 = a['n0']; nt = _notr(q); F = fonksiyonlar(q, a['goz'])
    G = np.repeat(np.asarray(Gy, np.float32)[None], n0, 0); G[:, nt] = -1.0
    pos = oe.test_pos(q, tohum, n0) if q.get('test_baslangic') == 'karisik' else None
    s = oe.init_state(q, tohum, G_init=G, pos_init=pos, src_init=oe.test_src(q))
    seri, t, b0 = [], 0, None
    while t < a['denge_adim']:
        if t == a['pencere']:
            s = oe.reset_window(s); b0 = int(s['births'])
        s, n = F['tek'](s); t += a['goz']; seri.append((t, int(n)))
    son = [n for (tt, n) in seri if tt > a['pencere']]
    Nort = float(np.mean(son)); dogum = int(s['births']) - b0; sure = a['denge_adim'] - a['pencere']
    C = np.asarray(s['C'])
    kayit = dict(tohum=tohum, N_seri=seri, N_ort=Nort, dogum=dogum,
                 devir_suresi=Nort * sure / dogum if dogum > 0 else float('nan'),
                 demografik_kusak=float(s['rep_age_w']) / max(float(s['rep_n_w']), 1.0),
                 kimyasal_giris=float(s['chem_in_w']) / max(float(s['win_t']), 1.0),
                 C_toplam=float(C.sum()), C_disk=float(C[F['rock']].mean()), N_son=int(np.asarray(s['alive']).sum()))
    return s, kayit


# ------------------------------------------------------------------ çatal ve istila
def secim(s, tohum, k, m):
    rng = np.random.default_rng(100 * tohum + k)
    return np.sort(rng.choice(np.flatnonzero(np.asarray(s['alive'])), m, replace=False))


def catal(q, s, Gi, tohum, k, m, nakil='kopya', anahtar=True):
    """Kopya k: m yerleşiğin genomu Gi (nötr +1) olur; iç durum nakil kipine göre; anahtar: fold_in(1000 + k).
    nakil: 'kopya' (§24.56 A; oe.yavru_kopya), 'sifir' (sürüm 2: yenidoğan durumu), 'yok' (durum değişmez; yalnızca
    sınama 1). anahtar=False yalnızca sınama 1 içindir."""
    if nakil not in NAKILLER + ('yok',):
        raise ValueError(f'nakil: {nakil!r}')
    lay, _ = oe.layout(q['H']); nt = lay['neutral'][0]; a_, b_ = lay['W_in']
    idx = secim(s, tohum, k, m)
    c = {kk: np.array(v) for kk, v in s.items()}
    G_eski = c['G'][idx].copy()
    g = np.asarray(Gi, np.float32).copy(); g[nt] = 1.0
    c['G'][idx] = g
    if nakil == 'sifir':                   # sürüm 2 / sürüm 10 yenidoğan kuralı (Wl = W_in(G), kırpılmadan)
        c['Wl'][idx] = g[a_:b_].reshape(q['H'], oe.I_IN)
        for kk in oe.SIFIR_ANAHTAR:
            c[kk][idx] = 0.0
    elif nakil == 'kopya':                 # sürüm 11 'kopya' yavru kuralı, tek kaynak (§24.59 D)
        eb = {kk: jnp.asarray(c[kk][idx]) for kk in oe.KOPYA_ANAHTAR + ('Wl',)}
        cs = oe.yavru_kopya(eb, jnp.asarray(c['G'][idx]), jnp.asarray(G_eski), q['H'])
        for kk, v in cs.items():
            c[kk][idx] = np.asarray(v)
    if nakil != 'yok':
        c['asleep'][idx] = False; c['wake_t'][idx] = 0; c['age'][idx] = 0
    if anahtar:
        c['key'] = np.asarray(jax.random.fold_in(jnp.asarray(s['key']), 1000 + k))
    return jax.tree_util.tree_map(jnp.asarray, c), idx


def istila(q, s, Gi, tohum, R, a, nakil='kopya', anahtar=True, yol=YOL):
    """R kopyada istila; goz adımda bir gözlem. yol: 'toplu' (vmap) ya da 'tek' (kopyalar sırayla; yalnızca sınama).
    Döner: dizi sözlüğü, her öğe (gözlem, R, ...)."""
    if yol not in YOLLAR:
        raise ValueError(f'yol: {yol!r}')
    F = fonksiyonlar(q, a['goz'])
    st = [catal(q, s, Gi, tohum, k, a['m'], nakil, anahtar)[0] for k in range(R)]
    if yol == 'toplu':
        st = oe.stack_states(st)
    seri = {k: [] for k in ('n', 'E', 'uzaklik', 'C_toplam', 'C_disk')}; zaman = []
    t = 0
    while t < a['istila_adim']:
        if yol == 'toplu':
            st, o = F['coklu'](st)
        else:
            z = [F['bir'](x) for x in st]; st = [x[0] for x in z]
            o = {kk: np.stack([np.asarray(x[1][kk]) for x in z]) for kk in seri}
        t += a['goz']; zaman.append(t)
        for kk in seri:
            seri[kk].append(np.asarray(o[kk]))
    return dict(adim=zaman, **{kk: np.stack(v) for kk, v in seri.items()})


# ------------------------------------------------------------------ kestirici ve aralıklar
def r_hat(n_toplam, R, m, W):
    """Havuzlanmış soy büyüme hızı, 1000 adım başına (§24.46 C4); Σ = 0 ise 0,5 düzeltmesi."""
    return (1000.0 / W) * math.log(max(float(n_toplam), 0.5) / (R * m))


def r_istila(sonuc, R, m, W):
    i = sonuc['adim'].index(W)
    return r_hat(sonuc['n'][i, :, 0].sum(), R, m, W)


def bootstrap_ga(x, n=10000, tohum=0):
    """Dengeler üzerinde ortalamanın %90 yüzdelik aralığı (karar yöntemi; §24.71 K2)."""
    x = np.asarray(x, float)
    if len(x) == 0:
        return [float('nan'), float('nan')]
    rng = np.random.default_rng(tohum)
    bs = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    lo, hi = np.percentile(bs, [5, 95])
    return [float(lo), float(hi)]


def t_ga(x):
    """Betimsel %90 t aralığı: ortalama ± t(0,95; n − 1)·s/√n (§24.71 K2). n < 2 ise nan."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return [float('nan'), float('nan')]
    h = T95[len(x) - 2] * float(np.std(x, ddof=1)) / math.sqrt(len(x))
    m = float(np.mean(x))
    return [m - h, m + h]


def tukenen(dengeler, kol, W):
    """W'de istilacı soyu R kopyanın hepsinde tükenmiş (havuzlanmış n = 0) denge sayısı (§24.56 B)."""
    say = 0
    for d in dengeler:
        if d['disarida'] is not None:
            continue
        sr = d[kol]['seri']; i = sr['adim'].index(W)
        if float(np.asarray(sr['n'], float)[i, :, 0].sum()) == 0.0:
            say += 1
    return say


# ------------------------------------------------------------------ kopya oranı satırı (§24.122 C)
def kopya_orani(dengeler, E):
    """Yalnızca kontrol kolu: denge başına kopya 1…R−1'in ortalama toplam nüfusu / kopya 0'ınki (bütün gözlemlerin ortalaması); dengeler
    üzerinde log ortalaması. Döner: dict(oran, sd, denge, karar): 'gecti', 'DUR' (|oran − 1| > 0,01 ya da tanımsız), 'denetlenemedi'
    (kullanılabilir denge < E / 2; 48'de 24)."""
    x = []
    for d in dengeler:
        if d['disarida'] is None:
            n = np.asarray(d['kontrol']['seri']['n'], float).sum(-1).mean(0)          # (R,)
            with np.errstate(divide='ignore', invalid='ignore'):
                x.append(float(np.log(n[1:].mean() / n[0])))
    o = float(np.exp(np.mean(x))) if x else float('nan'); sd = float(np.std(x, ddof=1)) if len(x) > 1 else float('nan')
    k = 'denetlenemedi' if 2 * len(x) < E or not x else 'gecti' if np.all(np.isfinite(x)) and abs(o - 1) <= ORAN_SINIRI else 'DUR'
    return dict(oran=o, sd=sd, denge=len(x), sinir=ORAN_SINIRI, karar=k)


# ------------------------------------------------------------------ dosya
def yaz(cikti, ad, obj):
    os.makedirs(cikti, exist_ok=True); yol = os.path.join(cikti, ad + '.json'); tmp = yol + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, ensure_ascii=False, default=float)
    os.replace(tmp, yol)


def oku(cikti, ad):
    with open(os.path.join(cikti, ad + '.json')) as f:
        return json.load(f)


def var(cikti, ad):
    return os.path.exists(os.path.join(cikti, ad + '.json'))


def klasor_denetimi(cikti):
    """§24.122 E 2: yalnızca bu sürümün dosya adları. Yabancı ad ya da GECERSIZ_ dosya DUR; hiçbir dosya açılmaz."""
    ad = sorted(os.listdir(cikti)) if os.path.isdir(cikti) else []
    if any(x.startswith(GECERSIZ) for x in ad):
        raise SystemExit(f'DUR (kopya oranı, §24.122 C): {cikti} geçersiz sayılmış sonuç taşıyor; koşulmaz, açılmaz, karar kullanıcının')
    yabanci = [x for x in ad if not TANINAN.fullmatch(x)]
    if yabanci:
        raise SystemExit(f'DUR (bütünlük, §24.122 E 2): {cikti} bu sürümün olmayan dosya taşıyor {yabanci[:5]}; açılmadı, yeni klasör gerekir')


def _json(o):
    return json.loads(json.dumps(o, ensure_ascii=False, default=float))


# ------------------------------------------------------------------ bir (λ, yerleşik) hücresi
def _seri_json(r):
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()}


SURDURME_ALANLARI = ('kod', 'girdi', 'lam', 'yerlesik', 'tohumlar', 'R', 'm', 'W', 'E', 'ayar', 'kucuk', 'surum',
                     'nakil', 'tani', 'motor_surumu', 'bayraklar', 'yol')


def hucre(lam, yerlesik, gen, ks, a, kollar, kucuk, cikti, ad, butce=None, ilerleme='', nakil='kopya', parcalar=None):
    """Bir hücre, denge düzeyinde kayıt noktasıyla. ks: bu çağrının künyesi. butce: bu çağrıda en çok kaç yeni denge
    (None = sınırsız). Döner: (künye, dengeler, bitti mi, koşulan denge sayısı)."""
    q = params(lam, kucuk, nakil); Gy = gen[yerlesik]; Gi = {'kontrol': Gy, 'sinanan': gen[OBUR[yerlesik]]}
    parca = ad + '.parca'; dengeler = []
    if var(cikti, parca):
        p = oku(cikti, parca); eski = p['kosul']; yeni = _json(ks)
        fark = [k for k in SURDURME_ALANLARI if eski.get(k) != yeni.get(k)] + ([] if p['kollar'] == list(kollar) else ['kollar'])
        if fark:
            raise SystemExit(f'{ilerleme} DUR (bütünlük, §24.81 E): kayıt noktası bu koşuyla uyuşmuyor ({fark}); {parca}.json '
                             f'değiştirilmez; neden kaydı, düzeltme yeni kod sürümü ve yeni bölümle')
        of = [k for k in ORTAM_ALANLARI if eski.get(k) != yeni.get(k)]
        if of and not kucuk:
            raise SystemExit(f'{ilerleme} sürdürme ortamı ilk başlatmadan farklı ({of}); tür (1): aynı kart, jax ve '
                             f'XLA_FLAGS ile sürdürülür (§24.79 A3)')
        ks = eski; dengeler = p['dengeler']
        ks['surdurme'] = list(ks.get('surdurme', [])) + [dict(utc=simdi(), ilk_denge=len(dengeler), argv=yeni['argv'],
                                                              **{k: yeni.get(k) for k in ORTAM_ALANLARI})]
    E = ks['E']; R = ks['R']; kosulan = 0; t0 = time.time()
    for e in range(len(dengeler), E):
        if butce is not None and kosulan >= butce:
            return ks, dengeler, False, kosulan
        if parcalar is not None:
            parcalar.baslat()
        tohum = a['ilk_tohum'] + e
        s, kay = denge(q, Gy, tohum, a)
        if kay['N_son'] < a['m']:
            kay['disarida'] = 'yerlesik tukendi ya da m altinda (R19-14)'
        else:
            kay['disarida'] = None
            for kol in kollar:
                r = istila(q, s, Gi[kol], tohum, R, a, nakil, yol=ks['yol'])
                kay[kol] = dict(seri=_seri_json(r), r_hat={str(W): r_istila(r, R, a['m'], W)
                                                          for W in (a['W'],) + tuple(a['W_betimsel'])})
        dengeler.append(_json(kay)); kosulan += 1
        yaz(cikti, parca, dict(kosul=ks, kollar=list(kollar), dengeler=dengeler))
        if parcalar is not None:
            parcalar.isle()
        satir(f'{ilerleme} denge {e + 1}/{E} bitti ({(time.time() - t0) / 60:.1f} dk)')
    return ks, dengeler, True, kosulan


def ozet(dengeler, a, kollar):
    ic = [d for d in dengeler if d['disarida'] is None]
    out = dict(denge_sayisi=len(dengeler), disarida=len(dengeler) - len(ic))
    for W in (a['W'],) + tuple(a['W_betimsel']):
        w = str(W); o = {}
        for kol in kollar:
            x = [d[kol]['r_hat'][w] for d in ic]
            o[f'r_{kol}_ort'] = float(np.mean(x)) if x else float('nan')
            o[f'r_{kol}_sd'] = float(np.std(x, ddof=1)) if len(x) > 1 else float('nan')
            o[f'tukenen_{kol}'] = tukenen(dengeler, kol, W)
        if 'sinanan' in kollar:
            dl = [d['sinanan']['r_hat'][w] - d['kontrol']['r_hat'][w] for d in ic]
            ga = bootstrap_ga(dl, a['bootstrap'], a['bootstrap_tohum'])
            gt = t_ga(dl)
            o.update(Delta_ort=float(np.mean(dl)) if dl else float('nan'), Delta_GA90=ga,
                     GA90_genislik=float(ga[1] - ga[0]),
                     ayirt_edildi=bool(np.isfinite(ga[0]) and (ga[0] > 0 or ga[1] < 0)),
                     Delta_GA90_t=gt, GA90_t_genislik=float(gt[1] - gt[0]),
                     ayirt_edildi_t=bool(np.isfinite(gt[0]) and (gt[0] > 0 or gt[1] < 0)))
        out[f'W{w}'] = o
    return out


def ozet_denetimi(kucuk, izin):
    oz = kod_ozeti(); fark = {f: oz.get(f) for f, h in BEKLENEN_OZET.items() if oz.get(f) != h}
    if fark and not (kucuk or izin):
        raise SystemExit(f'kod özeti KOD_LISTESI.md ile aynı değil: {fark} (--izin_farkli_ozet ile geçilebilir)')
    return oz


# ------------------------------------------------------------------ hız ve süre kestirimi
def birim(saniye):
    return saniye / 3600.0 * BIRIM_SAAT


def lambda_kumesi(T7, T4, T2):
    """§24.81 A4 (12 saat kuralının yerine): 7 λ birim sınırı içindeyse 7 λ; değilse 4 λ; o da aşarsa {1/256, 4}.
    İkinci öğe: {1/256, 4} de sınırı aşıyor mu (o zaman koşu bütçe sınırında kesilir; §24.81 A5)."""
    if birim(T7) <= BIRIM_SINIRI:
        return list(LAMBDALAR), False
    if birim(T4) <= BIRIM_SINIRI:
        return list(GERI_CEKILME), False
    return list(KILITLI_LAMBDALAR), birim(T2) > BIRIM_SINIRI


class Parcalar:
    """§24.81 A3–A5: parça kaydı (sonuç klasöründe parcalar.json). baslat(): bu çağrının parçasını ilk yeni dengede açar;
    sınır doluysa durur. isle(): her dengeden sonra son zamanı ve süreyi yazar (oturum kesilse de süre kaybolmaz)."""

    def __init__(self, cikti, argv, ort):
        self.yol = os.path.join(cikti, PARCA_DOSYASI); self.argv = list(argv); self.ort = ort
        self.kayit = None; self.t0 = None

    def oku(self):
        if not os.path.exists(self.yol):
            return []
        with open(self.yol) as f:
            d = json.load(f)
        if not isinstance(d, list) or any('sure_s' not in x for x in d):
            raise SystemExit(f'DUR (bütünlük, §24.81 E): {PARCA_DOSYASI} okunamıyor ya da süre alanı eksik')
        return d

    def sinir(self, liste):
        """Döner: (dolu mu, gerekçe)."""
        b = birim(sum(float(x['sure_s']) for x in liste))
        if len(liste) >= EN_COK_PARCA:
            return True, f'parça sayısı {len(liste)} = {EN_COK_PARCA} (§24.81 A3)'
        if b >= BIRIM_SINIRI:
            return True, f'kullanılan ~{b:.2f} birim ≥ {BIRIM_SINIRI:g} (§24.81 A3)'
        return False, f'{len(liste)} parça, ~{b:.2f} birim'

    def baslat(self):
        if self.kayit is not None:
            return
        liste = self.oku()
        dolu, neden = self.sinir(liste)
        if dolu:
            raise SystemExit(f'DUR (bütçe sınırı, §24.81 A5): {neden}; yeni parça başlamaz. Tamamlanan hücreler raporlanır, '
                             f'eksikler "bütçe sınırı"; kilitli hücre eksikse okuma yok, karar kullanıcının')
        self.t0 = time.time()
        self.kayit = dict(no=len(liste) + 1, baslama_utc=simdi(), son_utc=simdi(), sure_s=0.0, argv=self.argv,
                          **{k: self.ort.get(k) for k in ORTAM_ALANLARI})
        self._yaz(liste + [self.kayit])

    def isle(self):
        if self.kayit is None:
            return
        liste = self.oku()
        self.kayit.update(son_utc=simdi(), sure_s=float(time.time() - self.t0))
        liste[self.kayit['no'] - 1] = self.kayit
        self._yaz(liste)

    def _yaz(self, liste):
        os.makedirs(os.path.dirname(self.yol) or '.', exist_ok=True); tmp = self.yol + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(liste, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.yol)


def hiz(a, girdi, kucuk, nakil='kopya', lam=4.0, tekrar=3):
    """Adım hızı ölçümü ve toplam süre kestirimi, E = 48. Sonuç sayısı değildir; ortam hızı."""
    q = params(lam, kucuk, nakil)
    if girdi:
        gen, _ = genomlar(girdi, lam)
    else:
        D = dc.duzen(q); T = dc.taban_genom(q, D); gen = {'belleksiz': T, 'bellekli': T}
    F = fonksiyonlar(q, a['goz'])
    s = oe.init_state(q, a['ilk_tohum'], G_init=np.repeat(gen['belleksiz'][None], a['n0'], 0),
                      pos_init=oe.test_pos(q, a['ilk_tohum'], a['n0']), src_init=oe.test_src(q))
    s, _ = F['tek'](s); jax.block_until_ready(s)
    t = time.time()
    for _ in range(tekrar):
        s, _ = F['tek'](s)
    jax.block_until_ready(s); td = (time.time() - t) / tekrar
    istila(q, s, gen['bellekli'], a['ilk_tohum'], a['R'], dict(a, istila_adim=a['goz']), nakil)   # derleme
    t = time.time(); istila(q, s, gen['bellekli'], a['ilk_tohum'], a['R'], dict(a, istila_adim=a['goz'] * tekrar), nakil)
    tf = (time.time() - t) / tekrar
    dn = a['denge_adim'] / a['goz'] * td; kol = a['istila_adim'] / a['goz'] * tf
    E = a['E']

    def ana(nl): return nl * len(YERLESIKLER) * E * (dn + 2 * kol)
    T7, T4, T2 = ana(len(LAMBDALAR)), ana(len(GERI_CEKILME)), ana(len(KILITLI_LAMBDALAR))
    kume, parca = lambda_kumesi(T7, T4, T2)
    o = ortam()
    satir(f"jax {o['jax_surumu']}, jaxlib {o['jaxlib_surumu']}, kart {o['aygit']} ({o['platform']}), "
          f"XLA_FLAGS '{o['xla_flags']}', nakil {nakil}, kod {kod_ozeti()}")
    satir(f'denge: {a["goz"]} adım {td:.3f} s -> denge başına {dn / 60:.1f} dk; istila (R = {a["R"]}, vmap): '
          f'{a["goz"]} adım {tf:.3f} s -> kol başına {kol / 60:.1f} dk')
    satir(f'E = {E}: 7 λ {T7 / 3600:.2f} saat (~{birim(T7):.1f} birim); 4 λ {T4 / 3600:.2f} saat (~{birim(T4):.1f} birim); '
          f'2 λ {T2 / 3600:.2f} saat (~{birim(T2):.1f} birim); sınır {BIRIM_SINIRI:g} birim, en çok {EN_COK_PARCA} parça')
    satir(f'§24.81 A4 önerisi: λ = {[f"{x:g}" for x in kume]}' + (' (2 λ da sınırı aşıyor: koşu bütçe sınırında kesilir)'
          if parca else '') + '. Karar koşudan önce yeni bölüme yazılır. Kısa ufuk kapısının süresi dahil değil. '
          f"T2 × 'kopya'da küme önceden sabit: {[f'{x:g}' for x in KILITLI_LAMBDALAR]} (§24.122 m. 4).")
    return dict(denge_s=dn, kol_s=kol, T7_s=T7, T4_s=T4, T2_s=T2, kume=kume, parca=parca)


# ------------------------------------------------------------------ kısa ufuk kapısı (§24.122 B, Ek 4, Ek 5)
def _kapi_oku(cikti):
    y = os.path.join(cikti, KAPI_KAYDI)
    if not os.path.exists(y):
        return None
    with open(y, encoding='utf-8') as f:
        return json.load(f)


def _kapi_yaz(cikti, k):
    yaz(cikti, KAPI_KAYDI[:-5], k)


def kapi(cikti, ort, kucuk, parcalar=None, taklit=False):
    """Klasör başına bir kez. Geçerse kaydı döndürür; geçmezse SystemExit. Yalnızca çökme (ya da kopma) bir kez yinelenir: karar verilmiş kapı
    belirlenimcidir. Kayıt varsa özetler ve ortam aynı olmalı; ölçüm yinelenmez."""
    klasor = os.path.dirname(os.path.abspath(__file__)); v11 = os.path.join(klasor, KK.V11[0])
    kod = dict(kod_ozeti(), **{KK.V11[0]: sha16(v11) if os.path.exists(v11) else None}); oa = {a: ort.get(a) for a in ORTAM_ALANLARI}
    k = _kapi_oku(cikti)
    if k is None:
        if kod[KK.V11[0]] != KK.V11[1]:
            raise SystemExit(f'DUR (bütünlük): {KK.V11[0]} özeti {kod[KK.V11[0]]}, beklenen {KK.V11[1]}')
        k = dict(surum=KK.SURUM, yol=YOL, kod=kod, ortam=oa, kucuk=bool(kucuk), denemeler=[], karar=None, oran={})
    fark = [a for a in kod if k['kod'].get(a) != kod[a]] + ([] if kucuk else [a for a in oa if k['ortam'].get(a) != oa[a]])
    if fark or k['kucuk'] != bool(kucuk):
        raise SystemExit(f'DUR (bütünlük, §24.122 B): {KAPI_KAYDI} başka kod ya da ortamla yazılmış {fark}; kayıt değiştirilmedi')
    if any(o['karar'] == 'DUR' for o in k['oran'].values()):
        gecersiz_ayir(cikti)
        raise SystemExit('DUR (kopya oranı, §24.122 C): önceki hücre sınır dışında; koşulmaz, karar kullanıcının')
    if k['karar'] in ('gecti', 'gecti_sinirli'):
        return k
    if k['karar'] is not None:
        raise SystemExit(f"KAPI: {k['karar']} {k['neden']}; koşu başlamaz, yineleme yok (belirlenimci), karar kullanıcının (§24.122)")
    if len(k['denemeler']) >= EN_COK_KAPI:
        raise SystemExit(f'KAPI: {len(k["denemeler"])} deneme çöktü ya da koptu; karar kullanıcının (§24.122 B)')
    if parcalar is not None:
        parcalar.baslat()
    d = dict(utc=simdi(), durum='basladi'); k['denemeler'].append(d); _kapi_yaz(cikti, k); t0 = time.time()

    def ilerle(m):
        if parcalar is not None:
            parcalar.isle()
        satir(m)
    try:
        ben = sys.modules[__name__]; eski = KK.dunya(klasor, KK.V11[0], taklit=taklit)
        m = {L: KK.olc(ben, L, kucuk, eski if i == 0 else None, yaz=ilerle) for i, L in enumerate(KAPI_LAMBDALAR)}
        sonuc, neden, L = KK.karar(m); k['olcum'] = {f'{x:g}': v for x, v in m.items()}
        if sonuc == 'incele':
            k['inceleme'] = []
            for _ in range(2):                                    # DUR en çok bir kez yinelenir; sonra "> %1" gibi (§24.117 Ek 2 m. 4)
                k['inceleme'].append(KK.incele(ben, klasor, 'o6_jax_e.py', L, kucuk, m[L]['kisa']['uyumsuz'], taklit, ilerle))
                if k['inceleme'][-1]['durum'] != 'DUR':
                    break
            i = k['inceleme'][-1]; sonuc = 'gecti_sinirli' if i['durum'] == 'kapandi' else 'baslamaz'
            neden = neden + [f"inceleme: {i['durum']}, düzeltilmiş kopyada {i['duzeltilmis_480']}/480"]
    except Exception as e:
        d.update(durum='coktu', hata=f'{type(e).__name__}: {e}'[:500]); _kapi_yaz(cikti, k); raise
    d.update(durum='bitti', sure_s=float(time.time() - t0)); k.update(karar=sonuc, neden=neden); _kapi_yaz(cikti, k)
    for L_, x in m.items():
        satir(f"KAPI λ {L_:g}: 10 adım {x['kisa']['uyumsuz']}/{x['kisa']['cift']} (sürüm 11 toplu {x['kisa']['v11']}); bir adım "
              f"{x['bir']['uyumsuz']}/{x['bir']['cift']}, açıklanamayan {x['bir']['aciklanamayan']} (bedel {x['bir']['bedel']}, sürüm 11 toplu {x['bir']['v11']}); "
              f"ilk ayrılan {x['kisa']['ilk']}, açlık {x['kisa']['ilk_aclik']}, izlenemeyen {x['kisa']['ilk_bulunamadi']}")
    satir(f"KAPI: {sonuc} {neden or ''} ({d['sure_s'] / 60:.1f} dk)")
    if sonuc not in ('gecti', 'gecti_sinirli'):
        raise SystemExit(f'KAPI: {sonuc}; koşu başlamaz, yineleme yok (belirlenimci), karar kullanıcının (§24.122)')
    return k


def gecersiz_ayir(cikti):
    for x in sorted(os.listdir(cikti)):
        if x.startswith(ON_EK):
            os.replace(os.path.join(cikti, x), os.path.join(cikti, GECERSIZ + x))


# ------------------------------------------------------------------ çalıştırıcı
def main(argv=None):
    global _GUNLUK
    _GUNLUK = None
    argv_kayit = list(sys.argv if argv is None else ['o6_istila.py'] + list(argv))
    ap = argparse.ArgumentParser()
    ap.add_argument('--asama', choices=['kos'])
    ap.add_argument('--nakil', choices=list(NAKILLER), help="'kopya' (T2 × 'kopya') ya da 'sifir' (sürüm 2'nin kuralı)")
    ap.add_argument('--girdi', help="A0B0 klasörü (df_lam<λ>.json)")
    ap.add_argument('--cikti', default='sonuc_T2kopya')
    ap.add_argument('--gunluk', default=None, help='ilerleme günlüğünün klasörü (sonuç klasörünün dışında)')
    ap.add_argument('--lambdalar', default=None, help='virgüllü; kanonik değere eşlenir; varsayılan yedi λ')
    ap.add_argument('--yerlesikler', default=','.join(YERLESIKLER))
    ap.add_argument('--E', type=int, default=None, help='yalnızca --kucuk ile; ana koşuda 48 sabit (§24.49 D3)')
    ap.add_argument('--R', type=int, default=None, help='yalnızca --kucuk ile; ana koşuda 8 sabit (§24.49 D5)')
    ap.add_argument('--en_cok_denge', type=int, default=None, help='bu çağrıda en çok kaç yeni denge (parça parça)')
    ap.add_argument('--kucuk', action='store_true')
    ap.add_argument('--kapili', action='store_true', help='yalnızca --kucuk ile: kısa ufuk kapısı ve oran kararı da koşar (ana koşuda hep)')
    ap.add_argument('--yol', choices=list(YOLLAR), default=YOL, help="'tek' yalnızca --kucuk ile")
    ap.add_argument('--hiz', action='store_true')
    ap.add_argument('--izin_farkli_ozet', action='store_true')
    g = ap.parse_args(argv)
    a = dict(AYAR)
    if g.kucuk:
        a.update(KUCUK)
    for ad, deger, sabit in (('E', g.E, E_SABIT), ('R', g.R, R_SABIT)):
        if deger is not None:
            if not g.kucuk and deger != sabit:
                ap.error(f'--{ad} {deger}: ana koşuda {ad} = {sabit} kilitli (§24.49); yalnızca --kucuk ile değişir')
            a[ad] = deger
    if (g.kapili or g.yol != YOL) and not g.kucuk:
        ap.error('--kapili ve --yol tek yalnızca --kucuk ile')
    if not g.nakil:
        ap.error("--nakil gerekli ('kopya' ya da 'sifir')")
    try:
        lams = [(eslem(float(x)), x) for x in g.lambdalar.split(',')] if g.lambdalar else [(L, None) for L in LAMBDALAR]
    except ValueError as e:
        ap.error(str(e))
    if not g.kucuk and not g.hiz and g.asama and any(L not in KAPI_LAMBDALAR for L, _ in lams):
        ap.error('--lambdalar 0.00390625,4: λ kümesi sabit (§24.122 m. 4); kısa ufuk kapısı yalnızca bu ikisinde ölçer')
    oz = ozet_denetimi(g.kucuk, g.izin_farkli_ozet)
    ort = ortam()
    if g.gunluk:
        os.makedirs(g.gunluk, exist_ok=True)
        _GUNLUK = os.path.join(g.gunluk, f"kos_{simdi().replace(':', '').replace('+0000', 'Z')}.log")
    if g.hiz:
        return hiz(a, g.girdi, g.kucuk, g.nakil)
    if not g.asama or not g.girdi:
        ap.error('--asama kos ve --girdi gerekli (ya da --hiz)')
    h = ortam_denetimi(ort, g.kucuk)
    if h:
        raise SystemExit('ortam denetimi geçmedi (§24.79 A1–A2): ' + '; '.join(h))
    yerl = g.yerlesikler.split(',')
    E, R, kollar = a['E'], a['R'], ('kontrol', 'sinanan')
    butce = g.en_cok_denge
    klasor_denetimi(g.cikti)
    parcalar = Parcalar(g.cikti, argv_kayit, ort); kapili = g.kapili or not g.kucuk
    eksik = [f'{ON_EK}{L:g}_{y}' for L, _d in lams for y in yerl if not var(g.cikti, f'{ON_EK}{L:g}_{y}')]
    satir(f"jax {ort['jax_surumu']}, jaxlib {ort['jaxlib_surumu']}, kart {ort['aygit']} ({ort['platform']}), "
          f"XLA_FLAGS '{ort['xla_flags']}', nakil {g.nakil}, yol {g.yol}, kod {oz}")
    kk = kapi(g.cikti, ort, g.kucuk, parcalar) if kapili and eksik else None
    for lam, dizge in lams:
        gen, gir = genomlar(g.girdi, lam)
        for y in yerl:
            ad = f'{ON_EK}{lam:g}_{y}'
            if var(g.cikti, ad):
                continue
            if butce is not None and butce <= 0:
                satir('denge bütçesi doldu; kayıt noktasından sürdürülecek'); return
            q = params(lam, g.kucuk, g.nakil)
            ks = kosul(g.asama, lam, dizge, y, [a['ilk_tohum'] + e for e in range(E)], R, a['m'], a['W'], E, gir, a,
                       g.kucuk, g.nakil, q, ort, argv_kayit, g.yol)
            ks, dl, bitti, n = hucre(lam, y, gen, ks, a, kollar, g.kucuk, g.cikti, ad, butce,
                                     ilerleme=f'[λ {lam:g} {y}]', nakil=g.nakil, parcalar=parcalar)
            if butce is not None:
                butce -= n
            if not bitti:
                satir(f'[λ {lam:g} {y}] denge bütçesi doldu; kayıt noktası: {ad}.parca.json'); return
            ko_ = kopya_orani(dl, E)
            if kapili:                                            # önce kayıt: kopsa da sonraki çağrı DUR'u görür
                kk['oran'][ad] = ko_; _kapi_yaz(g.cikti, kk)
            else:
                ko_['karar'] = 'betimsel'
            yaz(g.cikti, ad, dict(kosul=ks, kollar=list(kollar), dengeler=dl, ozet=ozet(dl, a, kollar), kopya_orani=ko_))
            os.remove(os.path.join(g.cikti, ad + '.parca.json'))
            if kapili:
                satir(f"[λ {lam:g} {y}] kopya oranı {'GEÇTİ' if ko_['karar'] == 'gecti' else ko_['karar']}: {ko_['oran']:.5f}")
            if ko_['karar'] == 'DUR':
                gecersiz_ayir(g.cikti)
                raise SystemExit('DUR (kopya oranı, §24.122 C): kalan hücreler koşulmaz, sonuçlar GECERSIZ_ adıyla ayrıldı, açılmaz; '
                                 'yineleme yok (belirlenimci), karar kullanıcının (önerilen yol: tek tek)')
            satir(f'[λ {lam:g} {y}] yazıldı: {ad}.json')
    satir('bitti')


if __name__ == '__main__':
    main()
