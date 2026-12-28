"""
Ortam sınaması J (§24.78 A4; ekler D-015 m. 4, m. 10.4; sınırlar §24.81 C; kod §24.84 F; sürüm 2 §24.90; sürüm 3 §24.91;
sürüm 4 §24.92; sürüm 5 §24.93; sürüm 6 §24.122 Ek, §24.125; sürüm 7 §24.133). Sürüm 7, 28 Aralık 2026 (sürüm 6 `ad54c59106e33290`
kod/s12'nin J izini koştu, Drive kod/s12'de kalır; sürüm 5 `88cc73ec1f63ffb5` J3'ü ve
A1c12, T1, T3, T2 × 'kopya' oturumlarını koştu, Drive kod/tani'de kalır; sürüm 4 `68cd3b29ea4f65ac`, sürüm 3 `8b088316b64b4b0b`, sürüm 2
`e5cd098824d5de87`, sürüm 1 `07dbd09d73aa98b2`; bu dördü koşulmadı).

Sürüm 7'de değişenler (--kip tam ve istila'nın kuralları aynen):
  * --kip duvar: A sınaması (o6_duvar.py, o6_jax_e_duvar.py; §24.130 H) için ayrı J kökünde yalnızca `istila_duvar` izi (iki duvar, λ = 4,
    küçük gölet) ve kesik sınama. Zaman ve oturum şartı istila kipininki: iki ayrı oturum, ≥ 24 saat.

Sürüm 6'da değişenler (varsayılan --kip tam aynen):
  * --kip istila: motor sürüm 12 ve o6_istila.py sürüm 5 için ayrı J kökünde (aynı J0) yalnızca `istila_kopya` izi ve kesik sınama;
    tani_T1, tani_T3 ve A1 yolu koşmaz, --girdi gerekmez. Zaman şartı: en az iki ayrı oturum, ilk izden ≥ 24 saat (§24.111 C, J5 kuralı).
    kesik_bitir, kesik_basla'nın oturumunda DUR. Kayıtlarda `kip`; bir J kökünde iki kip karışırsa DUR.

Sürüm 5'te değişenler (§24.93; D-019 m. 4 ve m. 10.1, kullanıcı kararı 16 Aralık 13:22, J0'dan önce; ölçüt, okuma kuralı ve
eşik değişmedi):
  * karsilastir (J4) sonucunu <cikti>/<J0AD>/tur<N>/j4_<UTC>.json'a yazar: oturum, J0 klasörü ve kimliği, tur, kucuk, okunan
    iz dosyaları (ad, özet, oturum), kesik ↔ kesintisiz, J3 zamanı, sonuç (gecti / tamamlanmadi / iz_degisti). Bütünlük
    DUR'unda (karışık J0, eksik alan) kayıt yazılmaz. Zorunlu alanlar ZORUNLU_J4 (tani_T1 sürüm 7 ile aynı liste).
  * a1_bagla, J2 a1_yolu ↔ A1 karşılaştırmasından sonra, her ölçüm parçası için j4_denetimi ister: parçanın J1 oturumunda, parçanın başlamasından önce yazılmış son J4
    kaydı `gecti`, J0 kimliği bu J0'ınki, turu güncel tur (j3_bastan.json varsa 2), kucuk aynı ve o oturumun o turdaki,
    parçadan önce yazılmış bütün J2 izlerini (ad ve özetle) kapsıyor olmalı. Böylece "A1, J4 GEÇTİ'den sonra" kodda kapı
    (D-019 m. 4; önceden yalnızca hücre notu). Tutmazsa bütünlük DUR'u: a1_j0.json yazılmaz, yeniden deneme yok (operatör
    Hücre B'yi geçen bir oturumda A1'i sürdürür ya da karar kullanıcının).

Sürüm 4'te değişenler (§24.92; D-018 m. 12.1 ve Ek m. 1, kullanıcı onayı 16 Aralık 10:24, J0'dan önce):
  * Oturum kimliği (Linux boot_id; okunamazsa None): J1 künyesine ve J2 izine `oturum` (ZORUNLU_IZ'e eklendi). J1'de
    None KALDI (oturum bağı kurulamaz).
  * a1_bagla: (i) son ölçüm parçasının J1'i bu oturumdan olmalı (a1_bagla A1 ile aynı oturumda koşar; D-018 m. 2.4);
    (ii) J2 `a1_yolu` ↔ A1: her a1_yolu λ'sı (1/1024, 4) için, o λ'yı ölçen parçanın J1 oturumunda yazılmış J2 izlerinin
    (bu J0'ın bütün tur klasörleri) λ başına G özeti ve girdi özeti, A1'in olcum_lam*.json'undan aynı tanımla hesaplananla
    aynı olmalı (D-018 m. 3.1). Fark, eksik iz ya da aynı oturumda farklı iki iz bütünlük DUR'udur (§24.81 E; karar dalı
    değil): a1_j0.json yazılmaz, T1'e geçilmez; Senaryo B1'in ön koşulu (oturum içi birebirlik) sorgulanır, karar
    kullanıcının. Karşılaştırma a1_j0.json'a (`j2_a1_yolu`; zorunlu alan).
  * iz --kucuk --girdi: a1_yolu verilen klasörle (yalnızca sınama; sınamalarda A1 ile aynı girdi). --kucuk'suz iz aynen.

Sürüm 3'te değişenler (§24.91; D-017 m. 2, m. 4, m. 6, m. 14.1; kullanıcı kararları 16 Aralık 07:42–08:00, veriden önce):
  * J kayıtları J0 başına: --cikti J kök klasörü; J1 kayıtları <cikti>/<J0AD>/, izler ve kesik sınama
    <cikti>/<J0AD>/tur<N>/ (N = 1, 2). iz, iz_kesik ve j1 dosyaları j0_klasor ve j0_kimligi taşır; karsilastir J0'ı karışık
    ya da eksik kayıtta durur (D-017 m. 2.1).
  * J3'ün "bir kez baştan" hakkı J0 başına (kullanıcı onayı 08:00): --asama j3_bastan --neden "..." <J0AD>/j3_bastan.json
    yazar (J0 başına bir kez); sonra izler tur2'ye. tur2 j3_bastan.json olmadan, tur1'e yazma j3_bastan.json'dan sonra
    durur. İkinci başarısızlıkta o J0'da J ve sonrası durur; karar kullanıcının (yazılım dalı yok).
  * kur: liste.json'daki tekerlekler açıkça, --force-reinstall --no-deps ile kurulur (görüntüde kurulu paket J0'ın yerine
    geçmez). J1: liste.json'daki her tekerleğin (ad, sürüm) çifti kurulu dağıtımla karşılaştırılır; uyuşmazlık KALDI (m. 2.2).
  * tekerlek: --yeniden olmadan klasörde herhangi bir J0 kaydı varsa DUR (m. 4.3). İndirme geçici klasöre
    (.gecici_<ad>_<UTC>); liste.json yazıldıktan sonra ad değiştirilir; başarısızlıkta hedef açılmaz. Geçici klasör sayısı
    EN_COK_INDIRME'ye ulaştıysa DUR (karar kullanıcının). Tekerlek olmayan dosya (sdist) DUR (m. 4.4).
  * a1_yolu: A0B0 genomlarıyla (--girdi; açık veri), λ ∈ {1/1024, 4}; λ dizgesi A1 gibi df dosyasının adından (kullanıcı
    kararı 07:42; m. 6). --kucuk'ta sentetik genomlu iki λ dosyası. Öbür yollar sentetik genomla, değişmedi.
  * --asama a1_bagla --a1 <A1 klasörü>: A1 klasörüne a1_j0.json (J0 klasörü ve kimliği; her ölçüm parçası için kendinden
    önceki son J1 kaydının adı ve özeti, geçmiş ve bu J0'ın olmalı); tani_T1 referans bunu zorunlu tutar (m. 4.2).
  * karsilastir: J1 KALDI kayıtlarının sayısı betimsel yazılır (§24.81 C (i) sayacı operatörün).
Yardımcı; birincil veri üretmez.

  --asama tekerlek  J0: jax X için tekerlekler indirilir (`pip download "jax[cuda12]==X"`), liste.json'a dosya başına SHA-256.
  --asama kur       Kurulum yalnızca J0'ın tekerlekleriyle (dosya yollarıyla, --no-index --force-reinstall --no-deps).
  --asama denetle   J1: jax, jaxlib, CUDA eklentisi X; tekerlek (ad, sürüm) = kurulu; kart T4; XLA_FLAGS deterministik.
  --asama iz        J2: referans izi (YOLLAR); iz_<UTC>.json.
  --asama kesik_basla / kesik_bitir   J3'ün sürdürme sınaması.
  --asama karsilastir  J3/J4: bu J0'ın bu turundaki izler ve kesik izi; oturum zamanları; J1 sürücüleri; j4_<UTC>.json.
  --asama j3_bastan    J3 bu J0'da bir kez baştan.
  --asama a1_bagla     A1 ölçümünü J0'a ve J1 kaydına bağlar.
Ekrana yalnızca sürümler, özetler ve geçti/kaldı yazılır.
"""
import argparse, datetime, glob, hashlib, io, json, os, platform as _platform, shutil, subprocess, sys, tempfile
import contextlib
import numpy as np

SURUM = 7
KOD = ('o6_jax_e.py', 'o6_jax_e_v10.py', 'o6_degerC.py', 'o6_kademe1.py', 'kunye_ortak.py', 'o6_istila.py', 'tani_T1.py',
       'tani_T3.py', 'ortam_J.py', 'olcum_A0B0_T4.py', 'kapi_kisa.py', 'o6_jax_e_v11.py', 'o6_jax_e_duvar.py', 'o6_duvar.py')
KART = 'Tesla T4'
DET_BAYRAK = '--xla_gpu_deterministic_ops=true'
YOLLAR = ('e11_paylas', 'e11_kopya', 'es_adimi', 'istila_kopya', 't1_yolu', 't3_yolu', 'v10_standart', 'a1_yolu')
KIP_YOLLARI = {'tam': YOLLAR, 'istila': ('istila_kopya',), 'duvar': ('istila_duvar',)}
KESIK_YOL = {'tam': 'istila_kopya', 'istila': 'istila_kopya', 'duvar': 'istila_duvar'}           # kesik sınamanın yolu
KESIK_OTURUM = 'kesik_oturum.json'
ZORUNLU_LISTE = ('X', 'python', 'utc', 'dosyalar', 'yeniden', 'onceki_j0', 'surum')     # liste.json
ZORUNLU_IZ = ('iz', 'ortam', 'kod', 'kucuk', 'j0_klasor', 'j0_kimligi', 'tur', 'oturum', 'utc', 'surum')   # iz_*.json, s4
ZORUNLU_KESIK = ('j0_klasor', 'j0_kimligi', 'tur', 'utc', 'surum')               # iz_kesik_*.json, sürüm 3
ZORUNLU_A1J0 = ('j0_klasor', 'j0_kimligi', 'j1_dosya', 'j1_ozet', 'a1_baslama_utc', 'kosular', 'j2_a1_yolu', 'oturum', 'utc',
                'surum')                                                # a1_j0.json, sürüm 4
ZORUNLU_J4 = ('j0_klasor', 'j0_kimligi', 'tur', 'oturum', 'kucuk', 'izler', 'kesik_ayni', 'j3_zaman', 'sonuc', 'utc',
              'surum')                                                  # j4_*.json, sürüm 5 (tani_T1 sürüm 7 ile aynı)
J4_SONUC = ('gecti', 'tamamlanmadi', 'iz_degisti')
A1_LAMBDALAR = (1 / 1024, 4.0)                                          # §24.91 (kullanıcı kararı 07:42)
LAM_TOLERANS = 1e-5
ZAMAN_ESIKLERI_SAAT = (24, 72)                                          # §24.78 J3
EN_COK_ARDISIK_DENEME = 3                                               # §24.81 C (i)
EN_COK_INDIRME = 3                                                      # §24.91 (J0 indirme denemesi)
TURLAR = (1, 2)                                                         # J3 ilk + bir kez baştan, J0 başına (§24.91)
BASTAN = 'j3_bastan.json'
_BURA = os.path.dirname(os.path.abspath(__file__))


class Dur(Exception):
    pass


def simdi():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def utc_ad():
    return simdi().replace(':', '').replace('+0000', 'Z')


def sha(yol):
    h = hashlib.sha256()
    with open(yol, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def oturum_kimligi():
    """Oturum (çalışma zamanı makinesi) kimliği: Linux boot_id; okunamazsa None (§24.92; tani_T1.oturum_kimligi ile aynı)."""
    try:
        with open('/proc/sys/kernel/random/boot_id') as f:
            return f.read().strip() or None
    except OSError:
        return None


def kod_ozetleri():
    return {f: sha(os.path.join(_BURA, f))[:16] for f in KOD if os.path.exists(os.path.join(_BURA, f))}


def durum_ozeti(s):
    """Durum sözlüğünün (dizi) anahtar sırasıyla bayt özeti."""
    h = hashlib.sha256()
    for k in sorted(s):
        a = np.ascontiguousarray(np.asarray(s[k]))
        h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def json_ozeti(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=float).encode()).hexdigest()


def zorunlu(d, alanlar, ad):
    eksik = [x for x in alanlar if x not in d]
    if eksik:
        raise Dur(f'{ad}: zorunlu alan eksik {eksik}')


# ------------------------------------------------------------------ J0 ve kurulum
def j0_kimligi(liste_yolu):
    """§24.90: J0 kaydının kimliği = liste.json'ın SHA-256'sının ilk 16 hanesi (tani_T1.j0_oku ile aynı tanım)."""
    return sha(liste_yolu)[:16]


def tekerlek_ozeti(dosyalar):
    return json_ozeti(dosyalar)[:16]


def onceki_j0lar(klasor):
    """Klasördeki J0 kayıtları: [(klasör adı, liste sözlüğü, kimlik)]. Nokta ile başlayan (geçici) klasörler sayılmaz."""
    out = []
    if os.path.isdir(klasor):
        for d in sorted(os.listdir(klasor)):
            y = os.path.join(klasor, d, 'liste.json')
            if not d.startswith('.') and os.path.isfile(y):
                out.append((d, json.load(open(y)), j0_kimligi(y)))
    return out


def liste_yaz(hedef, X, yeniden=False, onceki=None):
    """J0 kaydını yazar (pip download'dan sonra; sınamalar da bu üreticiyi kullanır). Döner: kimlik."""
    dosyalar = {f: sha(os.path.join(hedef, f)) for f in sorted(os.listdir(hedef)) if f != 'liste.json'}
    yol = os.path.join(hedef, 'liste.json')
    with open(yol, 'w') as f:
        json.dump(dict(X=X, python=_platform.python_version(), utc=simdi(), dosyalar=dosyalar,
                       tekerlek_ozeti=tekerlek_ozeti(dosyalar), yeniden=bool(yeniden), onceki_j0=onceki, surum=SURUM),
                  f, indent=1)
    return j0_kimligi(yol)


def j0_hedefi(klasor, X, yeniden):
    """Hedef klasör adı (§24.90, §24.91). Döner: (ad, onceki_j0 ya da None). Denetimler indirmeden önce."""
    var_ = onceki_j0lar(klasor)
    if not yeniden:
        if var_:
            raise Dur(f'klasörde J0 kaydı var ({[d for d, _, _ in var_]}): J0 bir kez yapılır; yeniden tabanlamada '
                      f'--yeniden (§24.91)')
        if os.path.exists(os.path.join(klasor, f'jax_{X}')):
            raise Dur(f'{klasor}/jax_{X} var: J0 bir kez yapılır, üzerine yazılmaz (yeniden tabanlamada --yeniden)')
        return f'jax_{X}', None
    if not var_:
        raise Dur('--yeniden: klasörde önceki J0 yok (yeniden tabanlama ancak bir J0\'dan sonra)')
    if any(L.get('yeniden') for _, L, _ in var_):
        raise Dur('ikinci yeniden tabanlama yok: bütün T koşuları ve zincir durur; karar kullanıcının (§24.81 C (iii))')
    ilk = [(d, L, k) for d, L, k in var_ if not L.get('yeniden')]
    if len(ilk) != 1:
        raise Dur(f'önceki J0 tek değil: {[d for d, _, _ in ilk]}')
    ad = f'jax_{X}' if not os.path.exists(os.path.join(klasor, f'jax_{X}')) else f'jax_{X}_t2'
    if os.path.exists(os.path.join(klasor, ad)):
        raise Dur(f'{ad} var')
    return ad, dict(klasor=ilk[0][0], kimlik=ilk[0][2], X=ilk[0][1]['X'])


def gecici_klasorler(klasor, ad):
    return sorted(glob.glob(os.path.join(klasor, f'.gecici_{ad}_*')))


def tekerlek(a, indir=None):
    """indir(hedef, X) -> (çıkış kodu, hata metni); varsayılan pip download (sınamalar sahte indirici verir)."""
    import jax
    X = a.jax or jax.__version__
    ad, onceki = j0_hedefi(a.klasor, X, a.yeniden)
    eski = gecici_klasorler(a.klasor, ad)
    if len(eski) >= EN_COK_INDIRME:
        raise Dur(f'{len(eski)} başarısız indirme ({[os.path.basename(x) for x in eski]}); en çok {EN_COK_INDIRME}. '
                  f'Karar kullanıcının (§24.91)')
    os.makedirs(a.klasor, exist_ok=True)
    gec = os.path.join(a.klasor, f'.gecici_{ad}_{utc_ad()}')
    os.makedirs(gec)
    if indir is None:
        def indir(h, x):
            r = subprocess.run([sys.executable, '-m', 'pip', 'download', f'jax[cuda12]=={x}', '-d', h],
                               capture_output=True, text=True)
            return r.returncode, r.stderr
    rc, hata = indir(gec, X)
    if rc != 0:
        raise Dur(f'indirme başarısız (geçici klasör {os.path.basename(gec)} kaldı; hedef açılmadı; '
                  f'deneme {len(eski) + 1}/{EN_COK_INDIRME}): {str(hata)[-400:]}')
    yabanci = sorted(f for f in os.listdir(gec) if not f.endswith('.whl'))
    if yabanci:
        raise Dur(f'tekerlek olmayan dosya {yabanci} (kurulum --no-deps ile derlemesiz olmalı); geçici klasör kaldı')
    if not os.listdir(gec):
        raise Dur('indirme boş klasör bıraktı; geçici klasör kaldı')
    k = liste_yaz(gec, X, a.yeniden, onceki)
    hedef = os.path.join(a.klasor, ad)
    os.rename(gec, hedef)
    n = len(os.listdir(hedef)) - 1
    print(f'J0: {n} tekerlek, jax {X}, Python {_platform.python_version()} -> {hedef}; J0 klasörü {ad}, kimlik {k}'
          + (f"; yeniden tabanlama, önceki {onceki['klasor']} ({onceki['kimlik']})" if onceki else ''))
    return 0


def liste_denetimi(hedef):
    yol = os.path.join(hedef, 'liste.json')
    if not os.path.exists(yol):
        raise Dur(f'liste.json yok: {hedef}')
    L = json.load(open(yol))
    zorunlu(L, ZORUNLU_LISTE, 'liste.json')
    var_ = sorted(f for f in os.listdir(hedef) if f != 'liste.json')
    if var_ != sorted(L['dosyalar']):
        raise Dur(f'tekerlek kümesi liste.json ile aynı değil: fazla {sorted(set(var_) - set(L["dosyalar"]))}, '
                  f'eksik {sorted(set(L["dosyalar"]) - set(var_))}')
    bozuk = [f for f, h in L['dosyalar'].items() if sha(os.path.join(hedef, f)) != h]
    if bozuk:
        raise Dur(f'tekerlek özeti farklı: {bozuk}')
    return L


def j0_ad(a):
    if a.j0ad:
        return a.j0ad
    if a.jax:
        return f'jax_{a.jax}'
    raise Dur('--j0ad (ya da --jax) gerekli')


def j0_klasoru(a):
    return os.path.join(a.klasor, j0_ad(a))


def j0_bilgi(a):
    """J0 kaydını (yalnızca liste.json) okur; tekerlek özetleri kur ve J1'de. Döner: (klasör adı, kimlik, liste)."""
    yol = os.path.join(j0_klasoru(a), 'liste.json')
    if not os.path.isfile(yol):
        raise Dur(f'J0 kaydı yok: {yol}')
    L = json.load(open(yol))
    zorunlu(L, ZORUNLU_LISTE, 'liste.json')
    return j0_ad(a), j0_kimligi(yol), L


def tekerlek_adi(f):
    """Tekerlek dosya adından (dağıtım adı, sürüm) (PEP 427: ad-sürüm(-yapı)?-py-abi-platform.whl)."""
    p = f[:-len('.whl')].split('-')
    if not f.endswith('.whl') or len(p) not in (5, 6):
        raise Dur(f'tekerlek adı çözülemedi: {f}')
    return p[0], p[1]


def _norm(ad):
    return ad.replace('-', '_').replace('.', '_').lower()


def tekerlek_karsilastir(L, surum_bul=None):
    """§24.91 (D-017 m. 2.2): liste.json'daki her tekerleğin sürümü kurulu dağıtımınkiyle aynı mı. Döner: uyuşmazlıklar."""
    if surum_bul is None:
        import importlib.metadata as md
        kurulu = {}
        for d in md.distributions():
            ad = d.metadata.get('Name')
            if ad:
                kurulu.setdefault(_norm(ad), d.version)
        surum_bul = lambda ad: kurulu.get(_norm(ad))
    h = []
    for f in sorted(L['dosyalar']):
        ad, s = tekerlek_adi(f)
        k = surum_bul(ad)
        if k is None:
            h.append(f'{ad} kurulu değil (J0: {s})')
        elif k != s:
            h.append(f'{ad} kurulu {k} ≠ J0 {s}')
    return h


def kur(a):
    hedef = j0_klasoru(a)
    L = liste_denetimi(hedef)
    if L['X'] != a.jax:
        raise Dur(f"liste.json X {L['X']} ≠ --jax {a.jax}")
    if L['python'].rsplit('.', 1)[0] != _platform.python_version().rsplit('.', 1)[0]:
        raise Dur(f"Python {_platform.python_version()} ≠ J0'ın {L['python']} (tekerlekler kurulmaz; güvenli yön)")
    yollar = [os.path.join(hedef, f) for f in sorted(L['dosyalar'])]
    for f in L['dosyalar']:
        tekerlek_adi(f)
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--force-reinstall', '--no-deps'] + yollar,
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise Dur(f'kurulum başarısız: {r.stderr[-500:]}')
    print(f'kuruldu: jax {a.jax} ({len(L["dosyalar"])} tekerlek, özetler aynı, --force-reinstall --no-deps; J0 '
          f'{os.path.basename(hedef)}, kimlik {j0_kimligi(os.path.join(hedef, "liste.json"))}). Çalışma zamanını yeniden '
          f'başlatın, sonra J1.')
    return 0


# ------------------------------------------------------------------ J kayıt klasörleri (§24.91)
def j0_kayit_klasoru(a):
    return os.path.join(a.cikti, j0_ad(a))


def tur_klasoru(a, yazma):
    base = j0_kayit_klasoru(a)
    bastan = os.path.exists(os.path.join(base, BASTAN))
    if a.tur == 2 and not bastan:
        raise Dur(f'tur 2: {BASTAN} yok (önce --asama j3_bastan; J3 J0 başına bir kez baştan)')
    if a.tur == 1 and bastan and yazma:
        raise Dur(f'{BASTAN} var: bu J0\'da J3 baştan; kayıtlar tur 2\'ye (--tur 2)')
    return os.path.join(base, f'tur{a.tur}')


def j3_bastan(a):
    _, kim, _ = j0_bilgi(a)
    base = j0_kayit_klasoru(a); y = os.path.join(base, BASTAN)
    if os.path.exists(y):
        raise Dur(f'{BASTAN} var: J3 bu J0\'da bir kez baştan koşulur; ikinci başarısızlıkta J ve sonrası durur, karar '
                  f'kullanıcının (§24.81 C, §24.91)')
    if not os.path.isdir(os.path.join(base, 'tur1')):
        raise Dur('tur1 yok: baştan için önce bir J3 denemesi olmalı')
    with open(y, 'w') as f:
        json.dump(dict(j0_klasor=j0_ad(a), j0_kimligi=kim, neden=a.neden, utc=simdi(), surum=SURUM), f,
                  ensure_ascii=False, indent=1)
    print(f'J3 baştan ({j0_ad(a)}, {kim}): kayıtlar bundan sonra tur2\'de (--tur 2); tur1 kayıtları silinmez')
    return 0


# ------------------------------------------------------------------ J1
def j1_kunye(a):
    import jax, kunye_ortak as ko
    o = ko.ortam()
    try:
        smi = subprocess.run(['nvidia-smi', '--query-gpu=driver_version,name', '--format=csv,noheader'],
                             capture_output=True, text=True).stdout.strip()
        cuda = subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout
        cuda = next((x.split('CUDA Version:')[1].split()[0] for x in cuda.splitlines() if 'CUDA Version' in x), None)
    except FileNotFoundError:
        smi, cuda = None, None
    freeze = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout.splitlines()
    return dict(ortam=o, surucu=smi, cuda=cuda, pip_freeze=freeze, kod=kod_ozetleri(), oturum=oturum_kimligi(), utc=simdi(),
                surum=SURUM)


def denetle(a):
    k = j1_kunye(a); o = k['ortam']; h = []
    k['j0_klasor'] = j0_ad(a); k['j0_kimligi'] = None
    if not k['oturum']:
        h.append('oturum kimliği (boot_id) okunamadı: A1 ve ayrım bu oturuma bağlanamaz (§24.92)')
    if not a.kucuk:
        if o['jax'] != a.jax:
            h.append(f"jax {o['jax']} ≠ X {a.jax}")
        if o['jaxlib'] != a.jax:
            h.append(f"jaxlib {o['jaxlib']} ≠ X {a.jax}")
        if not o['cuda_eklentisi'] or not o['cuda_eklentisi'].endswith(' ' + a.jax):
            h.append(f"CUDA eklentisi {o['cuda_eklentisi']!r} (X {a.jax} değil)")
        if o['platform'] != 'gpu' or o['kart'] != KART:
            h.append(f"kart {o['kart']!r} / {o['platform']!r} (beklenen {KART!r} / 'gpu')")
        if DET_BAYRAK not in str(o['xla_flags']).split():
            h.append(f"XLA_FLAGS {o['xla_flags']!r}")
        try:
            L = liste_denetimi(j0_klasoru(a))
            if L['X'] != a.jax:
                h.append(f"liste.json X {L['X']} ≠ --jax {a.jax}")
            k['j0_kimligi'] = j0_kimligi(os.path.join(j0_klasoru(a), 'liste.json'))
            uy = tekerlek_karsilastir(L)
            k['tekerlek_uyusmazligi'] = uy
            h += [f'tekerlek: {x}' for x in uy]
        except Dur as e:
            h.append(str(e))
    else:
        try:
            k['j0_kimligi'] = j0_bilgi(a)[1]
        except Dur as e:
            h.append(str(e))
    k['hatalar'] = h; k['gecti'] = not h
    base = j0_kayit_klasoru(a)
    os.makedirs(base, exist_ok=True)
    with open(os.path.join(base, f'j1_{utc_ad()}.json'), 'w') as f:
        json.dump(k, f, ensure_ascii=False, indent=1)
    print(f"J1: jax {o['jax']}, jaxlib {o['jaxlib']}, eklenti {o['cuda_eklentisi']}, kart {o['kart']}, sürücü {k['surucu']}, "
          f"CUDA {k['cuda']}, NumPy {o['numpy']}, Python {o['python']}, matmul {o['matmul_hassasiyeti']}")
    print(f"J1 J0: {k['j0_klasor']} ({k['j0_kimligi']}); oturum {k['oturum']}")
    print('J1 ' + ('GEÇTİ' if not h else 'KALDI: ' + '; '.join(h)))
    return 0 if not h else 2


# ------------------------------------------------------------------ J2: referans izi
def _sessiz(fn, *x, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*x, **kw)


def _genomlar(dc, lam=4.0):
    q = dc.params(lam, True); D = dc.duzen(q)
    return q, D, dc.ema(q, D, 0.5, 0.01, 20, -1, 1).astype(np.float32), dc.kinezis(q, D, -4, -1, 1).astype(np.float32)


def _gir(tmp, Gb, Gn, adlar=('df_lam4.json',), klasor='es'):
    g = os.path.join(tmp, klasor); os.makedirs(g, exist_ok=True)
    for ad in adlar:
        with open(os.path.join(g, ad), 'w') as f:
            json.dump(dict(G_bellekli_genom=Gb.tolist(), G_belleksiz_genom=Gn.tolist(), G_ozgun_bellekli_genom=Gb.tolist()), f)
    return g


A1_SENTETIK = ('df_lam0.000976562.json', 'df_lam4.json')   # --kucuk: A0B0'ın dosya adlarıyla (λ dizgesi)


def _istila_ozeti(klasor):
    out = {}
    for f in sorted(glob.glob(os.path.join(klasor, 'istila_*.json'))):
        d = json.load(open(f))
        for k in ('baslama_utc', 'surdurme', 'argv'):
            d['kosul'].pop(k, None)
        out[os.path.basename(f)] = json_ozeti(d)
    if not out:
        raise Dur(f'istila çıktısı yok: {klasor}')
    return json_ozeti(out)


ISTILA_ARGV = ['--asama', 'kos', '--nakil', 'kopya', '--kucuk', '--lambdalar', '4', '--E', '2']
DUVAR_ARGV = ['--asama', 'kos', '--tur', 'hata', '--kucuk', '--lambdalar', '4', '--E', '2']


def istila_kos(kip, gir, cikti, en_cok=None):
    """Kipin küçük istila koşusu (tam ya da en_cok yeni dengeye kadar)."""
    ek = ['--girdi', gir, '--cikti', cikti] + (['--en_cok_denge', str(en_cok)] if en_cok else [])
    if kip == 'duvar':
        import o6_duvar as A
        if _sessiz(A.main, DUVAR_ARGV + ek) != 0:
            raise Dur('o6_duvar.py küçük koşusu DUR verdi')
        return
    import o6_istila as I
    I._F.clear(); _sessiz(I.main, ISTILA_ARGV + ek)


def istila_ozeti(kip, cikti):
    if kip != 'duvar':
        return _istila_ozeti(cikti)
    out = {}
    for f in sorted(glob.glob(os.path.join(cikti, 'hata_*', 'duvar_lam*.json'))):
        d = json.load(open(f))
        for k in ('baslama_utc', 'surdurme'):
            d['kosul'].pop(k, None)
        out[os.path.basename(f)] = json_ozeti(d)
    if len(out) != 2 or any('.parca' in x for x in out):
        raise Dur(f'iki duvarın bitmiş çıktısı yok: {sorted(out)}')
    return json_ozeti(out)


def yarim(cikti):
    return glob.glob(os.path.join(cikti, '*.parca.json')) + glob.glob(os.path.join(cikti, 'hata_*', '*.parca.json'))


def a1_dizgeleri(girdi):
    """A1_LAMBDALAR'ın df dosya adlarındaki dizgeleri (A1 λ'yı dosya adından alır; §24.91). Tek eşleşme yoksa DUR."""
    if not girdi or not os.path.isdir(girdi):
        raise Dur(f'a1_yolu: girdi klasörü yok: {girdi!r}')
    es = {L: [] for L in A1_LAMBDALAR}
    for f in sorted(os.listdir(girdi)):
        if f.startswith('df_lam') and f.endswith('.json'):
            d = f[len('df_lam'):-len('.json')]
            for L in A1_LAMBDALAR:
                if abs(float(d) - L) / L <= LAM_TOLERANS:
                    es[L].append(d)
    if any(len(v) != 1 for v in es.values()):
        raise Dur(f'a1_yolu: λ dosyaları tek değil ya da yok: {es}')
    return [es[L][0] for L in A1_LAMBDALAR]


def a1_yolu(tmp, gir, kucuk):
    """§24.90, §24.91: A1'in ölçüm yolu, olcum_A0B0_T4.py'nin kendisi (alt süreç, bu klasörde), λ ∈ {1/1024, 4}.
    Döner: (bileşik özet, λ başına özet)."""
    c = os.path.join(tmp, 'a1')
    dz = a1_dizgeleri(gir)
    r = subprocess.run([sys.executable, 'olcum_A0B0_T4.py', '--asama', 'olc', '--girdi', gir, '--cikti', c,
                        '--lambdalar', ','.join(dz)] + (['--kucuk'] if kucuk else []), cwd=_BURA, capture_output=True, text=True)
    if r.returncode != 0:
        raise Dur(f'a1_yolu: olcum_A0B0_T4.py başarısız: {(r.stdout + r.stderr)[-400:]}')
    ayr = {}
    for d in dz:
        o = json.load(open(os.path.join(c, f'olcum_lam{float(d):g}.json')))
        ayr[d] = dict(G=json_ozeti({k: o[k] for k in ('G_bellekli', 'G_belleksiz', 'G_ozgun')}), girdi_ozet=o['girdi_ozet'])
    return json_ozeti({d: v['G'] for d, v in ayr.items()}), ayr


def istila_izi(tmp, kip='istila'):
    import o6_degerC as dc
    _, _, Gb, Gn = _genomlar(dc); c = os.path.join(tmp, 'istila')
    istila_kos(kip, _gir(tmp, Gb, Gn), c)
    return {KESIK_YOL[kip]: istila_ozeti(kip, c)}, {}


def izler(tmp, kucuk=False, girdi=None):
    import o6_jax_e as oe, o6_degerC as dc, o6_jax_e_v10 as o10
    import o6_istila as I, tani_T1 as T1, tani_T3 as T3
    K0 = (dc.KISA, dc.TAM, dc.N_KLON); ES0 = dict(dc.ES)
    out = {}; ayrinti = {}
    try:
        q, D, Gb, Gn = _genomlar(dc)
        for yd, ig in (('paylas', 'sabit'), ('kopya', None)):
            p = dict(q, condition='0', mut_sd=0.0, ic_gurultu=ig, yavru_durum=yd, say_duzelt=False, benzetim_sifirla=None)
            G = np.concatenate([np.repeat(Gb[None], 40, 0), np.repeat(Gn[None], 40, 0)])
            s = oe.init_state(p, 901, G_init=G, pos_init=oe.test_pos(p, 901, 80), src_init=oe.test_src(p))
            s, _ = oe.cached_engine(p)['chunk'](s, 300)
            out[f'e11_{yd}'] = durum_ozeti(s)
        dc.KISA, dc.TAM, dc.N_KLON = 60, 120, 30; dc.ES.update(pop=8, kusak=2, tam_aralik=2)
        idx = D['serbest']['bellekli']
        r = dc.es_kos(q, D, 'bellekli', np.asarray(Gb, np.float64)[idx], 902)
        out['es_adimi'] = json_ozeti(r)
        dc.KISA, dc.TAM, dc.N_KLON = K0; dc.ES.clear(); dc.ES.update(ES0)
        gir = _gir(tmp, Gb, Gn)
        I._F.clear(); _sessiz(I.main, ISTILA_ARGV + ['--girdi', gir, '--cikti', os.path.join(tmp, 'istila')])
        out['istila_kopya'] = _istila_ozeti(os.path.join(tmp, 'istila'))
        _sessiz(T1.main, ['--asama', 'olc', '--girdi', gir, '--cikti', os.path.join(tmp, 't1'), '--kucuk'])
        t1 = json.load(open(os.path.join(tmp, 't1', 't1_lam4.json')))
        out['t1_yolu'] = json_ozeti({k: t1[k] for k in T1.KIPLER})
        dc.KISA, dc.TAM, dc.N_KLON = K0
        _sessiz(T3.main, ['--asama', 'olc', '--girdi', gir, '--cikti', os.path.join(tmp, 't3'), '--kucuk'])
        out['t3_yolu'] = json_ozeti(json.load(open(os.path.join(tmp, 't3', 't3_lam4.json')))['kollar'])
        eski = dc.oe; dc.oe = o10; dc._FN.clear(); dc.KISA, dc.TAM, dc.N_KLON = 60, 120, 30
        try:
            out['v10_standart'] = json_ozeti({k: dc.tam_kazanc(dc.params(4.0, True), G, dc.BAG_TOHUM).tolist()
                                             for k, G in (('bellekli', Gb), ('belleksiz', Gn))})
        finally:
            dc.oe = eski; dc._FN.clear()
        dc.KISA, dc.TAM, dc.N_KLON = K0
        ga1 = girdi or _gir(tmp, Gb, Gn, A1_SENTETIK, 'es_a1')   # --kucuk'ta --girdi isteğe bağlı (sınama; §24.92)
        out['a1_yolu'], ayrinti['a1_yolu'] = a1_yolu(tmp, ga1, kucuk)
    finally:
        dc.KISA, dc.TAM, dc.N_KLON = K0; dc.ES.clear(); dc.ES.update(ES0)
    if sorted(out) != sorted(YOLLAR):
        raise Dur(f'iz yolları eksik: {sorted(set(YOLLAR) - set(out))}')
    return out, ayrinti


def iz(a):
    import kunye_ortak as ko
    j0k, kim, _ = j0_bilgi(a)
    hedef = tur_klasoru(a, True)
    if a.kip == 'tam' and not a.kucuk and not a.girdi:
        raise Dur('--girdi gerekli (a1_yolu A0B0 genomlarıyla; §24.91)')
    o = ko.ortam(); tmp = tempfile.mkdtemp()
    try:
        z, ayr = izler(tmp, a.kucuk, a.girdi) if a.kip == 'tam' else istila_izi(tmp, a.kip)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(hedef, exist_ok=True)
    with open(os.path.join(hedef, f'iz_{utc_ad()}.json'), 'w') as f:
        json.dump(dict(iz=z, ayrinti=ayr, ortam=o, kod=kod_ozetleri(), kucuk=bool(a.kucuk), j0_klasor=j0k, j0_kimligi=kim,
                       tur=a.tur, oturum=oturum_kimligi(), utc=simdi(), surum=SURUM, kip=a.kip), f, ensure_ascii=False, indent=1)
    for k in KIP_YOLLARI[a.kip]:
        print(f'J2 {k}: {z[k][:16]}')
    print(f'J2 kaydı: {j0k} ({kim}), tur {a.tur}')
    return 0


def kesik_basla(a):
    import o6_degerC as dc
    j0_bilgi(a)
    k = os.path.join(tur_klasoru(a, True), 'kesik')
    if os.path.exists(k):
        raise Dur(f'{k} var: kesik sınama tur başına bir kez başlatılır')
    _, _, Gb, Gn = _genomlar(dc)
    gir = _gir(k, Gb, Gn)
    istila_kos(a.kip, gir, os.path.join(k, 'istila'), 1)
    if not yarim(os.path.join(k, 'istila')):
        raise Dur('kesik koşu kayıt noktası bırakmadı')
    with open(os.path.join(k, KESIK_OTURUM), 'w') as f:
        json.dump(dict(oturum=oturum_kimligi(), utc=simdi(), kip=a.kip), f)
    print('J3 kesik koşu başladı ve kayıt noktasında durdu; başka oturumda --asama kesik_bitir')
    return 0


def kesik_bitir(a):
    j0k, kim, _ = j0_bilgi(a)
    t = tur_klasoru(a, True)
    k = os.path.join(t, 'kesik')
    if not yarim(os.path.join(k, 'istila')):
        raise Dur('sürdürülecek kayıt noktası yok (önce kesik_basla)')
    if a.kip != 'tam':
        y = os.path.join(k, KESIK_OTURUM); o = json.load(open(y)) if os.path.exists(y) else {}
        if o.get('kip') != a.kip or not o.get('oturum') or o['oturum'] == oturum_kimligi():
            raise Dur('kesik koşu başka bir oturumda sürdürülmeli (§24.111 C); kayıt noktası değiştirilmedi')
    istila_kos(a.kip, os.path.join(k, 'es'), os.path.join(k, 'istila')); yol = KESIK_YOL[a.kip]
    z = istila_ozeti(a.kip, os.path.join(k, 'istila'))
    with open(os.path.join(t, f'iz_kesik_{utc_ad()}.json'), 'w') as f:
        json.dump(dict(**{yol: z}, j0_klasor=j0k, j0_kimligi=kim, tur=a.tur, utc=simdi(), surum=SURUM, kip=a.kip), f, indent=1)
    print(f'J3 kesik koşu sürdürüldü: {yol} {z[:16]}')
    return 0


def _zaman(s):
    return datetime.datetime.fromisoformat(s)


def karsilastir(a):
    j0k, kim, _ = j0_bilgi(a)
    t = tur_klasoru(a, False)
    base = j0_kayit_klasoru(a)
    dosyalar = sorted(glob.glob(os.path.join(t, 'iz_2*.json')))
    if not dosyalar:
        raise Dur(f'iz dosyası yok: {t}')
    izs = [json.load(open(f)) for f in dosyalar]; yollar = KIP_YOLLARI[a.kip]
    for f, d in zip(dosyalar, izs):
        ad = os.path.basename(f)
        if d.get('kip', 'tam') != a.kip:
            raise Dur(f"{ad}: kip {d.get('kip', 'tam')!r}, bu çağrı {a.kip!r} (J kökleri ayrıdır; §24.122 Ek)")
        eks = [k for k in yollar if k not in d.get('iz', {})]
        if eks:
            raise Dur(f'{ad}: yol eksik {eks}')
        if 'kucuk' not in d:
            raise Dur(f'{ad}: kucuk alanı yok (sürüm 1 izi)')
        zorunlu(d, ZORUNLU_IZ, ad)
        if d['j0_kimligi'] != kim or d['j0_klasor'] != j0k or d['tur'] != a.tur:
            raise Dur(f"{ad}: J0 {d['j0_klasor']} ({d['j0_kimligi']}), tur {d['tur']}; bu karşılaştırma {j0k} ({kim}), "
                      f"tur {a.tur} (J0 ya da tur karışık; §24.91)")
    if len({bool(d['kucuk']) for d in izs}) != 1:
        raise Dur('iz dosyalarının kucuk alanı karışık (sınama izi ile Colab izi karşılaştırılmaz)')
    fark = {k: sorted({d['iz'][k] for d in izs}) for k in yollar}
    farkli = [k for k, v in fark.items() if len(v) > 1]
    kesik = sorted(glob.glob(os.path.join(t, 'iz_kesik_*.json')))
    kesik_ayni = None
    if kesik:
        kd = [json.load(open(f)) for f in kesik]
        for f, d in zip(kesik, kd):
            zorunlu(d, ZORUNLU_KESIK, os.path.basename(f))
            if d.get('kip', 'tam') == a.kip:
                zorunlu(d, (KESIK_YOL[a.kip],), os.path.basename(f))
            if d['j0_kimligi'] != kim or d['tur'] != a.tur or d.get('kip', 'tam') != a.kip:
                raise Dur(f'{os.path.basename(f)}: J0, kip ya da tur karışık (§24.91)')
        kesik_ayni = all(d[KESIK_YOL[a.kip]] == izs[0]['iz'][KESIK_YOL[a.kip]] for d in kd)
    t_ = sorted(_zaman(d['utc']) for d in izs); t0 = t_[0]
    farklar = [(x - t0).total_seconds() / 3600 for x in t_]
    j3_zaman = (len(t_) >= 2 and any(0 < x < 24 for x in farklar[1:])
                and all(any(x >= e for x in farklar) for e in ZAMAN_ESIKLERI_SAAT))
    if a.kip != 'tam':   # iki ayrı oturum, ≥ 24 saat
        j3_zaman = any(x >= 24 and d.get('oturum') and d['oturum'] != izs[0].get('oturum') for x, d in
                       (((_zaman(d['utc']) - t0).total_seconds() / 3600, d) for d in izs))
    j1d = sorted(glob.glob(os.path.join(base, 'j1_*.json')))
    j1 = [json.load(open(f)) for f in j1d]
    for f, d in zip(j1d, j1):
        if d.get('j0_kimligi') not in (None, kim):
            raise Dur(f"{os.path.basename(f)}: J1 kaydının J0'ı {d.get('j0_kimligi')} ≠ {kim} (karışık; §24.91)")
    suruculer = sorted({d.get('surucu') or '?' for d in j1})
    kaldi = sum(1 for d in j1 if not d.get('gecti'))
    print(f'J2/J3: {j0k} ({kim}), tur {a.tur}: {len(izs)} iz; yollar arası fark: {farkli or "yok"}')
    print(f'J3 oturum zamanları (saat, ilkine göre): {[round(x, 1) for x in farklar]}; {"aynı gün + ≥24 + ≥72" if a.kip == "tam" else "iki oturum, ≥24"} tamam: {j3_zaman}')
    print(f'J3 kesik ↔ kesintisiz: {"sınanmadı" if kesik_ayni is None else kesik_ayni}')
    print(f'J1 kayıtları: {len(j1)}, KALDI {kaldi} (betimsel; §24.81 C (i) sayacı operatörün); sürücüler: {suruculer}'
          + (' (değişti: kayda geçer, iz aynıysa sorun değil; §24.78 J4)' if len(suruculer) > 1 else ''))
    sonuc = ('iz_degisti' if farkli or kesik_ayni is False else 'gecti' if j3_zaman and kesik_ayni else 'tamamlanmadi')
    y = j4_yaz(t, dict(j0_klasor=j0k, j0_kimligi=kim, tur=a.tur, oturum=oturum_kimligi(), kucuk=bool(izs[0]['kucuk']),
                       izler=[dict(dosya=os.path.basename(f), ozet=sha(f)[:16], oturum=d.get('oturum'), utc=d.get('utc'))
                              for f, d in zip(dosyalar, izs)],
                       kesik=[os.path.basename(f) for f in kesik], kesik_ayni=kesik_ayni, j3_zaman=bool(j3_zaman),
                       farkli_yollar=farkli, sonuc=sonuc, utc=simdi(), surum=SURUM, kip=a.kip))
    print(f'J4 kaydı: {os.path.basename(y)} ({sonuc})')
    if sonuc == 'iz_degisti':
        print(f'J4: İZ DEĞİŞTİ -> §24.81 C (en çok {EN_COK_ARDISIK_DENEME} yeni çalışma zamanı; sonra yeniden tabanlama, '
              f'en çok bir kez; ikincisinde karar kullanıcının)')
        return 2
    print('J4: ' + ('GEÇTİ (sabitleme yeterli)' if sonuc == 'gecti' else 'şimdiye kadar aynı; J3 tamamlanmadı'))
    return 0


def j4_yaz(t, d):
    """J4 kaydı (§24.93): <tur klasörü>/j4_<UTC>.json; aynı saniyede ikinci kayıt _<n> ekiyle (üzerine yazılmaz)."""
    zorunlu(d, ZORUNLU_J4, 'J4 kaydı')
    os.makedirs(t, exist_ok=True)
    kok = os.path.join(t, f'j4_{utc_ad()}')
    for n in range(100):
        y = kok + ('' if n == 0 else f'_{n}') + '.json'
        try:
            with open(y, 'x') as f:
                json.dump(d, f, ensure_ascii=False, indent=1)
            return y
        except FileExistsError:
            continue
    raise Dur(f'{kok}: aynı saniyede 100 J4 kaydı')


def j4_denetimi(jk, kim, oturum, kucuk, sinir=None):
    """§24.93 (D-019 m. 4): bu oturumun (sinir verilirse ondan önceki) son J4 kaydı `gecti` olmalı; J0 kimliği kim, turu güncel
    tur (j3_bastan.json varsa 2), kucuk aynı; o oturumun o turdaki (sinir'den önce yazılmış) bütün J2 izlerini ad ve özetle
    kapsamalı; kayıttaki izler değişmemiş olmalı. tani_T1.j4_denetimi ile aynı kural. Döner: kayda girecek sözlük. Bütünlük
    DUR'u (§24.81 E), karar dalı değil."""
    if not oturum:
        raise Dur('oturum kimliği yok: J4 kaydı oturuma bağlanamaz (§24.93)')
    tur = 2 if os.path.exists(os.path.join(jk, BASTAN)) else 1
    kay = []
    for f in sorted(glob.glob(os.path.join(jk, 'tur*', 'j4_*.json'))):
        d = json.load(open(f))
        zorunlu(d, ZORUNLU_J4, os.path.basename(f))
        if d['j0_kimligi'] != kim:
            raise Dur(f"{os.path.basename(f)}: J0 {d['j0_kimligi']} ≠ {kim} (karışık kayıt; §24.91)")
        if d['oturum'] == oturum and (sinir is None or _zaman(d['utc']) <= _zaman(sinir)):
            kay.append((f, d))
    ek = '' if sinir is None else f' ({sinir} öncesinde)'
    if not kay:
        raise Dur(f'bu oturumda ({oturum}) J4 kaydı yok{ek}: Hücre B\'nin J4\'ü koşulmamış (§24.93)')
    f, d = max(kay, key=lambda x: (_zaman(x[1]['utc']), x[0]))
    ad = os.path.relpath(f, jk)
    if d['sonuc'] != 'gecti':
        raise Dur(f"bu oturumun son J4 kaydı{ek} {ad}: {d['sonuc']} (J4 GEÇTİ değil; §24.78 J4, §24.93)")
    if d['tur'] != tur:
        raise Dur(f"bu oturumun son J4 kaydı {ad}: tur {d['tur']}, güncel tur {tur} (§24.91, §24.93)")
    if bool(d['kucuk']) != bool(kucuk):
        raise Dur(f"bu oturumun son J4 kaydı {ad}: kucuk={d['kucuk']} (bu çağrı {kucuk})")
    t = os.path.join(jk, f'tur{tur}')
    kapsanan = {x['dosya']: x['ozet'] for x in d['izler']}
    for x, oz in kapsanan.items():
        y = os.path.join(t, x)
        if not os.path.exists(y) or sha(y)[:16] != oz:
            raise Dur(f'{ad}: kapsadığı iz {x} yok ya da değişmiş (§24.93)')
    benim = []
    for y in sorted(glob.glob(os.path.join(t, 'iz_2*.json'))):
        z = json.load(open(y))
        if z.get('oturum') == oturum and (sinir is None or _zaman(z['utc']) <= _zaman(sinir)):
            benim.append(os.path.basename(y))
    if not benim:
        raise Dur(f'bu oturumda ({oturum}) tur {tur}\'de J2 izi yok{ek} (§24.93)')
    disarida = [x for x in benim if x not in kapsanan]
    if disarida:
        raise Dur(f'bu oturumun J2 izleri {disarida} son J4 kaydının ({ad}) kapsamında değil: J4\'ten sonra yazılmış (§24.93)')
    return dict(dosya=ad, ozet=sha(f)[:16], utc=d['utc'], izler=benim)


# ------------------------------------------------------------------ A1 ↔ J0 bağı (§24.91; D-017 m. 4.2; sürüm 4 §24.92)
def a1_g_ozeti(o):
    """A1 ölçüm dosyasının G özeti; a1_yolu'nun λ başına özetiyle aynı tanım (json_ozeti {G_bellekli, G_belleksiz, G_ozgun})."""
    return json_ozeti({k: o[k] for k in ('G_bellekli', 'G_belleksiz', 'G_ozgun')})


def _lam_es(d, L):
    return abs(float(d) - L) / L <= LAM_TOLERANS


def j2_a1_karsilastir(a, kim, od, kosular):
    """§24.92 (D-018 m. 3.1): her a1_yolu λ'sı için, o λ'yı ölçen A1 parçasının J1 oturumunda yazılmış J2 izleri (bu J0'ın
    bütün tur klasörleri) A1 ile aynı G özetini ve girdi özetini taşımalı. Bütünlük DUR'u (§24.81 E), karar dalı değil."""
    izs = []
    for f in sorted(glob.glob(os.path.join(j0_kayit_klasoru(a), 'tur*', 'iz_2*.json'))):
        d = json.load(open(f))
        zorunlu(d, ZORUNLU_IZ, os.path.basename(f))
        if d['j0_kimligi'] != kim:
            raise Dur(f"{os.path.basename(f)}: J0 {d['j0_kimligi']} ≠ {kim} (karışık kayıt; §24.91)")
        izs.append((f, d))
    adlar = {os.path.basename(x): x for x in od}
    out = []
    for L in A1_LAMBDALAR:
        es = [n for n in adlar if _lam_es(n[len('olcum_lam'):-len('.json')], L)]
        if len(es) != 1:
            raise Dur(f"A1'de a1_yolu λ'sı ({L:g}) için ölçüm dosyası tek değil ya da yok: {es}")
        n = es[0]; o = json.load(open(adlar[n])); g = a1_g_ozeti(o)
        parca = next(x for x in kosular if n in x['lambdalar'])
        ilgili = [(f, d) for f, d in izs if d['oturum'] == parca['oturum']]
        if not ilgili:
            raise Dur(f"{n}: ölçüldüğü oturumda ({parca['oturum']}) J2 izi yok; J2 a1_yolu ↔ A1 sınanamaz (§24.92)")
        for f, d in ilgili:
            ay = (d.get('ayrinti') or {}).get('a1_yolu') or {}
            dz = [x for x in ay if _lam_es(x, L)]
            if len(dz) != 1:
                raise Dur(f'{os.path.basename(f)}: a1_yolu ayrıntısında λ {L:g} tek değil ya da yok')
            v = ay[dz[0]]
            if bool(d['kucuk']) != bool(o['kunye'].get('kucuk')):
                raise Dur(f'{os.path.basename(f)} ↔ {n}: kucuk alanı farklı')
            if float(dz[0]) != float(o['lam']):
                raise Dur(f"{os.path.basename(f)} ↔ {n}: λ değeri {dz[0]} ≠ {o['lam']!r} (§24.91 D)")
            if v.get('girdi_ozet') != o['girdi_ozet']:
                raise Dur(f'{os.path.basename(f)} ↔ {n}: girdi özeti farklı (J2 ve A1 aynı A0B0 dosyasıyla ölçülmeli)')
            if v.get('G') != g:
                raise Dur(f"J2 a1_yolu ↔ A1 FARKLI ({n}; oturum {parca['oturum']}; iz {os.path.basename(f)}): A1'in programı "
                          f"aynı oturumda kendini vermiyor. Bütünlük DUR'u (§24.81 E, §24.92): a1_j0.json yazılmadı, T1'e "
                          f"geçilmez; Senaryo B1'in ön koşulu (oturum içi birebirlik, §24.91 E) sorgulanır; karar kullanıcının")
        out.append(dict(a1_dosya=n, lam_dizge=dz[0], G=g, girdi_ozet=o['girdi_ozet'], oturum=parca['oturum'],
                        izler=[os.path.basename(f) for f, _ in ilgili]))
    return out


def a1_bagla(a):
    """A1 klasörünü J0'a bağlar. A1 ölçümü kesilip başka oturumda sürdürüldüyse (olcum_A0B0_T4.py var olan λ'yı atlar;
    §24.81 C (ii)) her ölçüm parçası (ayrı baslama_utc) kendinden önceki son J1'e bağlanır; hepsi geçmiş ve bu J0'ın olmalı.
    Sürüm 4 (§24.92): son parçanın J1'i bu oturumdan; J2 a1_yolu ↔ A1 (j2_a1_karsilastir). Sürüm 5 (§24.93): her parçanın
    oturumunda, parçadan önce J4 GEÇTİ kaydı (j4_denetimi)."""
    j0k, kim, _ = j0_bilgi(a)
    y = os.path.join(a.a1, 'a1_j0.json')
    if os.path.exists(y):
        raise Dur('a1_j0.json var: A1 J0\'a bir kez bağlanır')
    ot = oturum_kimligi()
    if not ot:
        raise Dur('oturum kimliği (boot_id) okunamadı: A1 bu oturuma bağlanamaz (§24.92)')
    od = sorted(glob.glob(os.path.join(a.a1, 'olcum_lam*.json')))
    if not od:
        raise Dur(f'A1 ölçüm dosyası yok: {a.a1}')
    ku = [json.load(open(f))['kunye'] for f in od]
    j1d = sorted(glob.glob(os.path.join(j0_kayit_klasoru(a), 'j1_*.json')))
    j1 = [(f, json.load(open(f))) for f in j1d]
    kosular = []
    for bas in sorted({k['baslama_utc'] for k in ku}, key=_zaman):
        aday = [(f, d) for f, d in j1 if _zaman(d['utc']) <= _zaman(bas)]
        if not aday:
            raise Dur(f'A1 ölçüm parçasından ({bas}) önce J1 kaydı yok')
        f, d = max(aday, key=lambda x: _zaman(x[1]['utc']))
        if not d.get('gecti'):
            raise Dur(f'A1 parçasından ({bas}) önceki son J1 ({os.path.basename(f)}) KALDI: geçerli bir oturumda ölçülmemiş')
        if d.get('j0_kimligi') != kim:
            raise Dur(f"A1 parçasından ({bas}) önceki son J1'in J0'ı {d.get('j0_kimligi')} ≠ {kim}")
        if any(k['jax'] != d['ortam']['jax'] for k in ku if k['baslama_utc'] == bas):
            raise Dur(f'A1 parçasının ({bas}) jax sürümü J1 kaydınınkiyle aynı değil')
        if not d.get('oturum'):
            raise Dur(f'A1 parçasından ({bas}) önceki son J1 ({os.path.basename(f)}) oturum kimliği taşımıyor (§24.92)')
        kosular.append(dict(a1_baslama_utc=bas, j1_dosya=os.path.basename(f), j1_ozet=sha(f)[:16], oturum=d['oturum'],
                            lambdalar=sorted(os.path.basename(x) for x, k in zip(od, ku) if k['baslama_utc'] == bas)))
    if kosular[-1]['oturum'] != ot:
        raise Dur(f"son A1 parçasının ({kosular[-1]['a1_baslama_utc']}) J1'i ({kosular[-1]['j1_dosya']}) başka bir oturumdan "
                  f"({kosular[-1]['oturum']}; bu oturum {ot}): bu oturumda J1 geçmemiş (Hücre B atlanmış olabilir; §24.92)")
    j2 = j2_a1_karsilastir(a, kim, od, kosular)
    for x in kosular:                                                   # §24.93: her parça J4 GEÇTİ'den sonra
        kucuk = {bool(k.get('kucuk')) for k in ku if k['baslama_utc'] == x['a1_baslama_utc']}
        if len(kucuk) != 1:
            raise Dur(f"A1 parçasının ({x['a1_baslama_utc']}) kucuk alanı karışık")
        x['j4'] = j4_denetimi(j0_kayit_klasoru(a), kim, x['oturum'], kucuk.pop(), sinir=x['a1_baslama_utc'])
    with open(y, 'w') as fo:
        json.dump(dict(j0_klasor=j0k, j0_kimligi=kim, j1_dosya=kosular[0]['j1_dosya'], j1_ozet=kosular[0]['j1_ozet'],
                       a1_baslama_utc=kosular[0]['a1_baslama_utc'], kosular=kosular, j2_a1_yolu=j2, oturum=ot, utc=simdi(),
                       surum=SURUM), fo, ensure_ascii=False, indent=1)
    print(f"A1 bağlandı: {j0k} ({kim}); {len(kosular)} ölçüm parçası; J1 {[x['j1_dosya'] for x in kosular]}; "
          f"J4 {[x['j4']['dosya'] for x in kosular]}; J2 a1_yolu ↔ A1 aynı ({[x['lam_dizge'] for x in j2]}; izler "
          f"{sum(len(x['izler']) for x in j2)})")
    return 0


def main(argv=None, indir=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--asama', required=True, choices=['tekerlek', 'kur', 'denetle', 'iz', 'kesik_basla', 'kesik_bitir',
                                                         'karsilastir', 'j3_bastan', 'a1_bagla'])
    ap.add_argument('--klasor', help='tekerlek deposu (Drive: tekerlekler/)')
    ap.add_argument('--jax', help='X (J0\'da sabitlenen sürüm)')
    ap.add_argument('--cikti', help='J kök klasörü (kayıtlar <cikti>/<J0AD>/ ve <cikti>/<J0AD>/tur<N>/)')
    ap.add_argument('--kucuk', action='store_true', help='yalnızca sınama: J1 sürüm ve kart denetimi yapılmaz; iz küçük boy')
    ap.add_argument('--yeniden', action='store_true', help='yalnızca tekerlek: §24.81 C (iii) yeniden tabanlaması (§24.90)')
    ap.add_argument('--j0ad', default=None, help='J0 klasörünün adı (kur ve denetlede varsayılan jax_<X>)')
    ap.add_argument('--tur', type=int, choices=TURLAR, default=1, help='J3 turu (2 yalnızca j3_bastan\'dan sonra)')
    ap.add_argument('--girdi', default=None, help='iz: A0B0 klasörü (df_lam*.json; a1_yolu)')
    ap.add_argument('--kip', choices=sorted(KIP_YOLLARI), default='tam', help='istila: yalnızca istila_kopya izi (s12); duvar: yalnızca istila_duvar izi (A); ayrı J kökleri')
    ap.add_argument('--neden', default=None, help='j3_bastan: neden')
    ap.add_argument('--a1', default=None, help='a1_bagla: A1 ölçüm klasörü')
    a = ap.parse_args(argv)
    kayit = ('klasor', 'cikti', 'j0ad')
    gerek = dict(tekerlek=('klasor',), kur=('klasor', 'jax'), denetle=('cikti', 'klasor'),
                 iz=kayit, kesik_basla=kayit, kesik_bitir=kayit, karsilastir=kayit, j3_bastan=kayit + ('neden',),
                 a1_bagla=kayit + ('a1',))[a.asama]
    for x in gerek:
        if not getattr(a, x):
            ap.error(f'--{x} gerekli')
    if a.asama == 'denetle' and not (a.jax or a.j0ad):
        ap.error('denetle: --jax ya da --j0ad gerekli')
    if a.asama == 'denetle' and not a.kucuk and not a.jax:
        ap.error('denetle: --jax gerekli')
    if a.yeniden and a.asama != 'tekerlek':
        ap.error('--yeniden yalnızca --asama tekerlek ile')
    if a.kip != 'tam' and a.asama not in ('iz', 'kesik_basla', 'kesik_bitir', 'karsilastir'):
        ap.error('--kip istila ve duvar yalnızca iz, kesik_basla, kesik_bitir ve karsilastir ile')
    if a.girdi and a.asama != 'iz':
        ap.error('--girdi yalnızca --asama iz ile')
    try:
        if a.asama == 'tekerlek':
            return tekerlek(a, indir)
        return dict(kur=kur, denetle=denetle, iz=iz, kesik_basla=kesik_basla, kesik_bitir=kesik_bitir,
                    karsilastir=karsilastir, j3_bastan=j3_bastan, a1_bagla=a1_bagla)[a.asama](a)
    except Dur as e:
        print(f'DUR: {e}', flush=True)
        return 2


if __name__ == '__main__':
    sys.exit(main())
