# Ortam sınaması J ve tanı koşuları (A1 tabanı, T1, T3, T2 × 'kopya'): Colab hücreleri (§24.78 A4, §24.79 A5 b, §24.80 B,
# §24.81, §24.84 G, §24.85, §24.87, §24.90, §24.91, §24.92, §24.93, §24.94, §24.96, §24.98, §24.99, §24.100). Yardımcı;
# veri üretmez. Sürüm 10, 20 Aralık 2026 (§24.100: Hücre K'da cuda13 eklentisinin koşullu kaldırılması ve eklenti_denetimi,
# Hücre B'de J1'den önce eklenti_denetimi (tek CUDA eklentisi, §24.98); Hücre A1 ve A1o yerine A1c12 (A1 cuda12 ile yeniden,
# taban; klasör J0AD'den) ve A1c12o (okuma_A1 13 Aralık ↔ A1c12; bayt A1 (cuda13) ↔ A1c12, λ ∈ {1/1024, 4}'ün altı hücresinde
# fark bütünlük (D-021 Ek m. 2); bayt 13 Aralık ↔ A1c12 betimsel; A1c12 oturumunun eklenti kaydı); T1 referansı A1c12 ve
# t1_referans.json'daki a1_j0 A1c12'nin (D-021 m. 1.9); T1c'de T1 oturumlarının eklenti kaydı (D-021 Ek m. 1); T3o okuma_T3 s2
# --eklenti; Hücre B'ye eklenti_denetimi.py, kapi_okuma.py ve okuma_T3 s2 özetleri; sürüm 9 `e06514dbf72b25b8`
# (§24.96: Hücre B'ye j3_denetimi.py özeti; Hücre A1'de A1 ölçümünden önce j3_denetimi (üç pencere üç ayrı
# oturumla, kesik ↔ kesintisiz; D-020 Ek m. 1); Hücre A1o'da okuma_A1'den sonra A1 ↔ 13 Aralık bayt karşılaştırması
# (karsilastir_kart.py, betimsel; D-020 Ek m. 3); sürüm 8 `4f3a47f82bae86b2` (§24.94: tani_T1 sürüm 8 ve kapi_J4.py özetleri; J4 kapısı T1 ölçümüne (--jkok), T3 ve T2 × 'kopya'ya (kapi_J4.py önden
# kapı; tani_T3.py ve o6_istila.py değişmedi); Hücre B'de PYTHONUNBUFFERED=1; sürüm 7 `1ce86654643d35ef` (§24.93):
# ortam_J sürüm 5 ve tani_T1 sürüm 7 özetleri; J4 kaydı (j4_<UTC>.json) Hücre A1'in ve T1b/T1b2'nin kapısı; Hücre A1 notuna
# kalıcı DUR cümlesi (D-019 m. 5.3); sürüm 6 `53d445e219c11af1`: ortam_J sürüm 4 ve tani_T1 sürüm 6 özetleri; Hücre T1b ve
# T1b2'de --j0 {J0L} --jkok {JK}; Hücre J0 notu: geçici klasörler silinmez; sürüm 5 `a0a285791d05e621`: J kayıtları J0 başına ve J3 turu TUR, iz --girdi, Hücre J3x, a1_bagla, T1_{J0AD},
# Hücre T1b2; sürüm 4 `ce361184322e1bd7`, sürüm 3 `a34d805ade83ccf5`, sürüm 2 `11141d08fa60ac2a`, sürüm 1
# `12b12a51549bffe7`). Çalışma zamanı: T4 GPU. Her bölüm ayrı hücre.
# Önkoşul: Drive'da MyDrive/YZDeney/kod/tani/ içinde KOD dosyaları (depodan; özetleri KOD_LISTESI.md); A0B0 df_lam*.json
#   MyDrive/YZDeney/sonuclar/es_v3/ içinde.
# Sıra (§24.80 B, §24.81, §24.99 E): J0 (bir kez) → her oturum: K (kurulum, cuda13 kaldırma, eklenti denetimi) → çalışma
#   zamanını yeniden başlat → B (eklenti denetimi, J1, J2, J4) → J3 (üç oturum: aynı gün, ≥ 24 saat, ≥ 72 saat; kesik sınama;
#   bu J0'da 19 Aralık'ta tamamlandı) → A1c12 (j3_denetimi, ölçüm, a1_bagla) → A1c12o (okuma, iki bayt karşılaştırması) →
#   T1 → T3 → T3o → T2 × 'kopya'. Hücre A1 ve A1o (sürüm 9) 19 Aralık'ta koşuldu (A1 cuda13 ile; betimsel kalır, §24.99 B);
#   bu J0'da yeniden koşulmaz, defterden çıkarıldı.
# Sınırlar (§24.81 C, §24.91): J1 ya da J2 geçmeyen oturum kullanılmaz; arka arkaya en çok 3 yeni çalışma zamanı; sonra
#   yeniden tabanlama (bir kez) ya da karar kullanıcının. J3 J0 başına en çok bir kez baştan (TUR = 2; Hücre J3x).
# Değişkenler (her hücrede aynı): X, J0AD (J0'ın ekrana yazdığı klasör adı), TUR (1; J3 baştan'dan sonra 2). Günlükler `tee -a`, başlama zamanlı ad, sonuç klasörünün dışında; hiçbiri silinmez.

# ---- Hücre J0 (yalnızca bir kez, zincirin ve tanıların jax sürümü X'i sabitler; §24.78 J0)
from google.colab import drive; drive.mount('/content/drive')
import os, jax
KOK = '/content/drive/MyDrive/YZDeney'; os.chdir(f'{KOK}/kod/tani')
X = jax.__version__; print('X =', X, "ve J0AD = jax_" + X, '(bu iki değeri aşağıdaki hücrelere yazın)')
!python ortam_J.py --asama tekerlek --klasor {KOK}/tekerlekler --jax {X}

# İndirme başarısız olursa geçici klasör kalır, hedef açılmaz; aynı hücre en çok 3 kez (ortam_J durdurur; sonra karar
# kullanıcının). Geçici klasörler (.gecici_*) SİLİNMEZ: deneme sayacı onlara dayanır (yer gerekirse karar kullanıcının;
# §24.92). Klasörde bir J0 varken bu hücre durur (yeniden tabanlamada Hücre J0y).

# ---- Hücre J0y (yalnızca §24.81 C (iii) yeniden tabanlamasında, bir kez; §24.90). Hücre J0'ın yerine. X' = X olabilir:
# J0 klasörü o zaman jax_<X>_t2. Ekrana yazılan J0 klasörünü J0AD olarak aşağıdaki hücrelere yazın (önceki J0AD'yi
# J0AD_ESKI olarak saklayın); TUR = 1; J kayıtları yeni J0'ın klasöründe baştan (§24.91).
# from google.colab import drive; drive.mount('/content/drive')
# import os, jax
# KOK = '/content/drive/MyDrive/YZDeney'; os.chdir(f'{KOK}/kod/tani'); X = jax.__version__; print('X =', X)
# !python ortam_J.py --asama tekerlek --klasor {KOK}/tekerlekler --jax {X} --yeniden

# ---- Hücre K (her oturumun başı): tekerleklerden kurulum, cuda13 eklentisinin koşullu kaldırılması, eklenti denetimi;
# sonra çalışma zamanını yeniden başlat (§24.98 C, §24.100)
from google.colab import drive; drive.mount('/content/drive')
import os, hashlib, datetime, subprocess
KOK = '/content/drive/MyDrive/YZDeney'; X = 'X_BURAYA'; J0AD = 'J0AD_BURAYA'; os.chdir(f'{KOK}/kod/tani')
GUN = f'{KOK}/gunluk'; J0L = f'{KOK}/tekerlekler/{J0AD}/liste.json'
assert hashlib.sha256(open('eklenti_denetimi.py', 'rb').read()).hexdigest()[:16] == 'f43fc87ddc5f49e2', 'eklenti_denetimi.py özeti'
def utc(): return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H%M%SZ')
def kos(klasor, ad, komut):
    """Çıktı ekranda ve GUN/<klasor>/<ad>_<başlama UTC>.log'da (tee -a). Döner: çıkış kodu."""
    os.makedirs(f'{GUN}/{klasor}', exist_ok=True); g = f'{GUN}/{klasor}/{ad}_{utc()}.log'
    r = subprocess.run(f'set -o pipefail; {komut} 2>&1 | tee -a {g} | grep --line-buffered -v "^WARNING"', shell=True,
                       executable='/bin/bash')
    return r.returncode
assert kos('J', 'K_kur', f'python ortam_J.py --asama kur --klasor {KOK}/tekerlekler --jax {X} --j0ad {J0AD}') == 0, 'kurulum DUR'
assert kos('J', 'K_kaldir', 'python eklenti_denetimi.py --asama kaldir') == 0, 'cuda13 kaldırma DUR (§24.98 C)'
assert kos('J', 'K_eklenti', f'python eklenti_denetimi.py --asama denetle --j0 {J0L} --kayit {GUN}/J/eklenti_{utc()}.json') == 0, \
    'EKLENTİ DUR: Hücre K bir kez yeniden; ikinci DUR → J ve sonrası durur, karar kullanıcının (§24.98 C)'
# kaldır: jax-cuda13-plugin ve jax-cuda13-pjrt kuruluysa pip uninstall (listeler günlükte); cu13 kütüphaneleri, cupy,
# tensorflow_cuda13 kaldırılmaz (D-021 m. 1.7 (b)). Denetim yeni bir yorumlayıcıda: jax'ın keşfinde içe aktarılabilen eklenti
# yalnızca xla_cuda12, dört sürüm X, arka uç gpu, eklenti hatası günlüğü yok; kayıt GUN/J/eklenti_<UTC>.json.
os.kill(os.getpid(), 9)   # çalışma zamanını yeniden başlatır (kurulan sürüm yüklensin)

# ---- Hücre B (yeniden başlatmadan sonra, her oturum): özetler, J1, J2. Geçmezse bu oturum kullanılmaz (§24.81 C (i)).
from google.colab import drive; drive.mount('/content/drive')
import os, hashlib, datetime, subprocess
os.environ['XLA_FLAGS'] = '--xla_gpu_deterministic_ops=true'   # §24.79 A2 (alt süreçlere geçer); dizge sabit (R22-6)
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ['PYTHONUNBUFFERED'] = '1'   # §24.94: alt süreçlerin çıktısı tee'ye beklemeden geçer
KOK = '/content/drive/MyDrive/YZDeney'; X = 'X_BURAYA'; J0AD = 'J0AD_BURAYA'; TUR = 1; os.chdir(f'{KOK}/kod/tani')
GIRDI = f'{KOK}/sonuclar/es_v3'; JK = f'{KOK}/J'; GUN = f'{KOK}/gunluk'; J0L = f'{KOK}/tekerlekler/{J0AD}/liste.json'
TEK = f'{KOK}/tekerlekler'; JA = f'--cikti {JK} --klasor {TEK} --j0ad {J0AD}'   # kayıtlar JK/J0AD/ ve JK/J0AD/turTUR/ (§24.91)
BEKLENEN = {
    'o6_jax_e.py': 'b9907bbd15b17ebc',
    'o6_jax_e_v10.py': 'feddeaec49eec69c',
    'o6_degerC.py': '3e72c2be3898b961',
    'o6_kademe1.py': '1cbec5d3da7f0aa3',
    'kunye_ortak.py': '5772753bcb2cde50',
    'o6_istila.py': 'e6c9e420e9b48b05',
    'tani_T1.py': '00f332e477aedb11',
    'kapi_J4.py': '674425f66380fa5c',
    'tani_T3.py': '540743421e7a15a1',
    'ortam_J.py': '88cc73ec1f63ffb5',
    'olcum_A0B0_T4.py': 'ce610a4905b0f14e',
    'karsilastir_kart.py': '1418c40ad8896e96',
    'okuma_A1.py': '417bf3e1484174d7',
    'o6_onkosul.py': '15c9961d3ddf5dd1',
    'okuma_T3.py': '1059b1cae9408727',
    'seri_A0B0.py': '2e4ec385bd776204',
    'test_o6_e11.py': 'b985401c9323cab8',
    'j3_denetimi.py': '7256616e24ccc02f',
    'eklenti_denetimi.py': 'f43fc87ddc5f49e2',
    'kapi_okuma.py': '024f9bc3c24a8b99'}   # KOD_LISTESI.md (§24.84, §24.85, §24.87, §24.90–§24.94, §24.96, §24.100)
tutmayan = [f for f, h in BEKLENEN.items() if hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16] != h]
assert BEKLENEN and not tutmayan, f'özet tutmuyor: {tutmayan}'
def utc(): return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H%M%SZ')
def kos(klasor, ad, komut):
    """Çıktı ekranda ve GUN/<klasor>/<ad>_<başlama UTC>.log'da (tee -a; hata izleri dahil). Döner: çıkış kodu."""
    os.makedirs(f'{GUN}/{klasor}', exist_ok=True); g = f'{GUN}/{klasor}/{ad}_{utc()}.log'
    r = subprocess.run(f'set -o pipefail; {komut} 2>&1 | tee -a {g} | grep --line-buffered -v "^WARNING"', shell=True,
                       executable='/bin/bash')
    return r.returncode
assert kos('J', 'eklenti', f'python eklenti_denetimi.py --asama denetle --j0 {J0L} --kayit {GUN}/J/eklenti_{utc()}.json') == 0, \
    'EKLENTİ DUR: Hücre K bir kez yeniden (sonra K ve B); ikinci DUR → karar kullanıcının (§24.98 C)'
# §24.98 C, §24.100: J1'den önce, bu oturumun tek CUDA eklentisi. Okuyucular (okuma_T3 s2, acma_T2 s4; T1 için Hücre T1c,
# A1c12 için Hücre A1c12o) kapı kaydının oturumunda kayıttan önceki son eklenti kaydının `gecti` olmasını ister.
assert kos('J', 'J1', f'python ortam_J.py --asama denetle --cikti {JK} --klasor {TEK} --jax {X} --j0ad {J0AD}') == 0, 'J1 KALDI'
assert kos('J', 'sinama_e11', 'python test_o6_e11.py') == 0, 'test_o6_e11.py tam geçmedi'
assert kos('J', 'J2', f'python ortam_J.py --asama iz {JA} --tur {TUR} --girdi {GIRDI}') == 0
assert kos('J', 'J4', f'python ortam_J.py --asama karsilastir {JA} --tur {TUR}') == 0, 'İZ DEĞİŞTİ: §24.81 C'
# J4 sonucu turTUR/j4_<UTC>.json'a yazılır (§24.93). Hücre A1c12'nin a1_bagla'sı ve Hücre T1b/T1b2'nin ayrımı bu oturumun son J4
# kaydının GEÇTİ olmasını ve bu oturumun J2 izini kapsamasını ister; yukarıdaki assert aşılsa da kod durdurur.
# §24.94: T1 ölçümü (tani_T1 olc --jkok), T3 ve T2 × 'kopya' (kapi_J4.py önden kapı) da aynı kapıdan geçer; kapı DUR'unda
# ölçüm başlamaz (bütünlük; Hücre K ve B'yi geçen bir oturumda yeniden çağrılır).

# ---- Hücre J3a (J3'ün ilk oturumunda, Hücre B'den sonra): kesik koşu (tur başına bir kez)
assert kos('J', 'J3_kesik', f'python ortam_J.py --asama kesik_basla {JA} --tur {TUR}') == 0
# ---- Hücre J3b (başka bir oturumda, Hücre B'den sonra): sürdürme, sonra karşılaştırma
assert kos('J', 'J3_surdur', f'python ortam_J.py --asama kesik_bitir {JA} --tur {TUR}') == 0
assert kos('J', 'J4', f'python ortam_J.py --asama karsilastir {JA} --tur {TUR}') == 0
# ---- Hücre J3x (yalnızca J3 bu J0'da geçmezse, bir kez; §24.81 C son madde, §24.91): J3 baştan. Sonra her hücrede TUR = 2
# ve J3 (üç oturum, ≥ 72 saat, kesik) baştan. İkinci başarısızlıkta J ve sonrası durur; karar kullanıcının.
# kos('J', 'J3_bastan', f'python ortam_J.py --asama j3_bastan {JA} --neden "NEDEN_BURAYA"')

# ---- Hücre A1c12 (tek eklentili ilk oturumda, Hücre K ve B geçtikten sonra; §24.99 B): A0B0 genomlarının jax X ve cuda12 ile
# T4'te yeniden ölçümü. Taban A1c12 (T1 referansı ve zincir); eski A1 (cuda13, sonuclar/A0B0_T4_{J0AD}) betimsel kalır.
A1C = f'{KOK}/sonuclar/A0B0_T4_{J0AD}_c12'   # J0 klasör adından türetilir (§24.99 B); elle yazılmaz
assert kos('A1c12', 'j3', f'python j3_denetimi.py --j0 {J0L} --jkok {JK} --kayit {GUN}/A1c12/j3_denetimi_{utc()}.json') == 0, \
    'J3 denetimi DUR: A1c12 başlamaz (ileti "Sonra:" yolu yazar; §24.96 A)'
# j3_denetimi bu oturumun J4 GEÇTİ kaydının izlerinden üç pencereyi okur; bu oturumun izi [72, ∞)'a düşer (§24.99 C).
assert kos('A1c12', 'olcum', f'python olcum_A0B0_T4.py --asama olc --girdi {GIRDI} --cikti {A1C}') == 0
assert kos('A1c12', 'bagla', f'python ortam_J.py --asama a1_bagla {JA} --a1 {A1C}') == 0   # a1_j0.json (§24.91)
# a1_bagla: bu oturumun J1'i, J2 a1_yolu ↔ A1c12 (iki λ, ilk kez aynı eklenti içinde; §24.99 F) ve her parçanın oturumunda
# parçadan önce J4 GEÇTİ. DUR bütünlüktür (Senaryo B'nin erken belirtisi, §24.92 A): T1'e geçilmez, karar kullanıcının.
# Sonra ne olur (§24.99 B): eklenti_denetimi iki DUR → karar kullanıcının; J4 geçmezse (kaldırmadan sonraki J2 izi tur 1'den
# farklı) bütünlük, karar kullanıcının; oturum koparsa bu hücre yeni oturumda (K, B'den sonra) en çok bir kez yeniden, sonra
# karar kullanıcının. A1c12'nin son λ'sı yazıldıktan sonra a1_bagla koşmadan oturum koparsa D-019 m. 5.3 aynen.

# ---- Hücre A1c12o (A1c12'den hemen sonra, aynı oturum; §24.99 B, D-021 Ek m. 2). Taban her durumda yeni ölçüm (A1c12).
# A0B0 açık veri (körlük yok). DUR bütünlüktür (§24.81 E): T1'e geçilmez, karar kullanıcının.
import json, kapi_okuma as KO
A1 = f'{KOK}/sonuclar/A0B0_T4_{J0AD}'; A1C = f'{KOK}/sonuclar/A0B0_T4_{J0AD}_c12'; A1T = f'{KOK}/sonuclar/A0B0_T4'
ESKI_A1 = True   # yalnızca J0 jax_0.11.1'de (cuda13 ile ölçülmüş A1 var); yeniden tabanlama dalında (yeni J0) False yazılır
assert os.path.isdir(A1) == ESKI_A1, f'eski A1 klasörü {A1}: var={os.path.isdir(A1)}, ESKI_A1={ESKI_A1} (bütünlük)'
a1j = json.load(open(f'{A1C}/a1_j0.json'))
for k_ in a1j['kosular']:   # her ölçüm parçasının oturumu, parça başlamasından önce
    KO.eklenti_kaydi(f'{GUN}/J', k_['oturum'], k_['a1_baslama_utc'], dict(kimlik=a1j['j0_kimligi'], X=X), False)
KO.eklenti_kaydi(f'{GUN}/J', a1j['oturum'], a1j['utc'], dict(kimlik=a1j['j0_kimligi'], X=X), False)   # Dur → bütünlük
# (a) A1c12'nin her parçasının ve a1_bagla'nın oturumunda son eklenti kaydı gecti (D-021 Ek m. 1'in A1c12'ye uygulanışı).
assert kos('A1c12', 'oku', f'python okuma_A1.py --taban {A1T} --yeni {A1C} --girdi {GIRDI} --jax {X}') == 0, 'okuma DUR'
s = json.load(open(f'{A1C}/okuma_A1.json')); print('karar:', s['karar']); print(s['ileti'])
# (b) okuma_A1 13 Aralık ↔ A1c12 (§24.78 A2; aynı jax: 'anlamsiz_ayni_jax' beklenir; kural aynen).
if ESKI_A1:   # (i); yeni J0'da (ESKI_A1 = False, yukarıda klasörle denetlendi) yapılmaz
    B1 = f'{A1C}/bayt_A1cuda13_{utc()}.json'
    assert kos('A1c12', 'bayt_cuda13', f'python karsilastir_kart.py --taban {A1} --aday {A1C} --cikti {B1}') == 0, \
        'bayt karşılaştırması DUR (bütünlük; karar kullanıcının)'
    b = json.load(open(B1)); OLC = ('G_bellekli', 'G_belleksiz', 'G_ozgun')
    alti = [(l, k) for l in b['tablo'] if any(abs(float(l[3:]) - L) / L <= 1e-5 for L in (1 / 1024, 4.0)) for k in OLC]
    fark6 = [(l, k) for l, k in alti if not b['tablo'][l][k]['birebir']]
    assert len(alti) == 6 and not fark6, (f'BÜTÜNLÜK: A1 (cuda13) ↔ A1c12 λ ∈ {{1/1024, 4}} hücreleri {alti}, farklı {fark6}: J4 '
                                           f"GEÇTİ ve iki a1_bagla ile çelişir; T1'e geçilmez, karar kullanıcının (D-021 Ek m. 2)")
    bes = {l: all(b['tablo'][l][k]['birebir'] for k in OLC) for l in b['tablo'] if (l, OLC[0]) not in alti}
    print('(i) A1 (cuda13) ↔ A1c12: altı hücre (1/1024, 4) birebir; öbür beş λ (betimsel):',
          'HEPSİ AYNI (iki eklenti bu kodda yedi λ\'da bayt düzeyinde aynı; §24.99 B)' if all(bes.values()) else
          f'FARK {[l for l, v in bes.items() if not v]} (dal açmaz; sınırlılık, A1 cuda13 betimsel; §24.99 B)',
          f"en büyük mutlak fark {b['en_buyuk_mutlak']:.3e}")
# (c) §24.99 B (i), D-021 Ek m. 2 (veriden önce): λ ∈ {1/1024, 4}'ün altı hücresinden birinde fark bütünlüktür (J4 GEÇTİ ve
# iki a1_bagla bu hücrelerde eşitliği zorunlu kılar; D-021 m. 1.6). Öbür beş λ'da fark dal açmaz: sınırlılık "eklentiler bu
# kodda bayt düzeyinde farklı; A1 (cuda13) yalnızca betimsel; taban A1c12", T1'e geçilir.
B2 = f'{A1C}/bayt_13aralik_{utc()}.json'
assert kos('A1c12', 'bayt_13aralik', f'python karsilastir_kart.py --taban {A1T} --aday {A1C} --cikti {B2}') == 0, \
    'bayt karşılaştırması DUR (bütünlük; karar kullanıcının)'
b2 = json.load(open(B2)); print('(ii) 13 Aralık ↔ A1c12 (betimsel; 13 Aralık\'ın eklentisi bilinmiyor):',
                               'AYNI' if b2['hepsi_birebir'] else 'FARK VAR (betimsel)', f"en büyük mutlak fark {b2['en_buyuk_mutlak']:.3e}")
# (d) §24.99 B (ii): yalnızca betimsel. karsilastir_kart çıkış ≠ 0: bütünlük, karar kullanıcının (§24.96 B ile aynı).

# ---- Hücre T1 (A1c12o'dan sonra): ölçüm ve referans denetimi (§24.79 B, §24.81 B). Ekrana sayı yazmaz.
T1 = f'{KOK}/sonuclar/T1_{J0AD}'   # J0 klasör adıyla (§24.90 B, §24.91)
A1 = f'{KOK}/sonuclar/A0B0_T4_{J0AD}_c12'   # referans: A1c12 (§24.99 B; a1_j0.json zorunlu; §24.91)
assert kos('T1', 'olc', f'python tani_T1.py --asama olc --girdi {GIRDI} --cikti {T1} --j0 {J0L} --jkok {JK} --gunluk {GUN}/T1') == 0
# §24.94: ölçümden önce bu oturumun J4 GEÇTİ kaydı (kapı); kesilirse sürdürme de yeni oturumda Hücre K ve B'den sonra.
k = kos('T1', 'referans', f'python tani_T1.py --asama referans --cikti {T1} --referans {A1}')
print('referans çıkış kodu', k, '(2 ise t1_referans.json: DUR_B3 -> Hücre T1b, bir kez; kunye_farkli -> T1 okunmaz)')
import json, hashlib
assert os.path.exists(f'{T1}/t1_referans.json'), 'referans kaydı yazılmadı: bütünlük (ileti yukarıda), karar kullanıcının'
r_ = json.load(open(f'{T1}/t1_referans.json'))['a1_j0']; a_ = json.load(open(f'{A1}/a1_j0.json'))
assert r_['oturum'] == a_['oturum'] and r_['ozet'] == hashlib.sha256(open(f'{A1}/a1_j0.json', 'rb').read()).hexdigest()[:16], \
    "T1 referansı A1c12 değil (D-021 m. 1.9): T1 okunmaz, karar kullanıcının"
# D-021 m. 1.9: t1_referans.json'daki a1_j0 (oturum ve dosya özeti) A1c12'ninki; eski A1 (aynı J0 kimliği) kodda engellenmez.
# ---- Hücre T1b (yalnızca DUR_B3'te, bir kez; §24.81 B). (a1) A1'in üreticisiyle alt süreçte (§24.91). IZ: bu oturumun
# Hücre B'sinin yazdığı iz dosyası (betimsel). Karar 'ortam_farki' ise yeni bir oturumda Hücre T1b2. --j0 ve --jkok
# (§24.92): T1'in J0'ı, bu oturumun jax'ı ve bu oturumda geçmiş J1 + J2 hesaptan önce denetlenir (DUR ayrım hakkını harcamaz);
# §24.93: bu oturumun son J4 kaydı GEÇTİ ve bu oturumun J2 izini kapsıyor olmalı.
# IZ = sorted(__import__('glob').glob(f'{JK}/{J0AD}/tur{TUR}/iz_2*.json'))[-1]
# kos('T1', 'ayrim', f'python tani_T1.py --asama ayrim --cikti {T1} --referans {A1} --girdi {GIRDI} --iz {IZ} --j0 {J0L} --jkok {JK}')
# ---- Hücre T1b2 (yalnızca T1b 'ortam_farki' iken, YENİ bir oturumda Hücre K ve B'den sonra, bir kez; §24.91). İkisinde de
# 'ortam_farki' → iz kalıcı değişti (§24.90 (i)): yeniden tabanlama (Hücre J0y, J3, A1c12, A1c12o), sonra Hücre T1y. Tekrarda
# başka karar → o kararın dalı (eşik altı → Hücre T1c; öbürleri T1 okunmaz). Üçüncü ayrım yok.
# T1 = f'{KOK}/sonuclar/T1_{J0AD}'; A1 = f'{KOK}/sonuclar/A0B0_T4_{J0AD}_c12'
# IZ = sorted(__import__('glob').glob(f'{JK}/{J0AD}/tur{TUR}/iz_2*.json'))[-1]
# kos('T1', 'ayrim2', f'python tani_T1.py --asama ayrim --tekrar --cikti {T1} --referans {A1} --girdi {GIRDI} --iz {IZ} --j0 {J0L} --jkok {JK}')
# Aynı oturumda (çalışma zamanı silinmeden) tekrar reddedilir ve ret kaydı yazılır; 3 retten sonra karar kullanıcının (§24.92).
# ---- Hücre T1y (yalnızca iki ayrım da ortam_farki → §24.90 (i) iz kalıcı değişti → §24.81 C (iii) yeniden tabanlama
# dalında; bir kez; §24.87, §24.90, §24.91). Önce Hücre J0y, sonra K, B, J3a/b, A1c12 (a1_bagla dahil), A1c12o (ESKI_A1 = False;
# (i) yapılmaz, yeni J0'da cuda13 ile A1 yok) yeni J0AD ile
# (X değişkeni X', J0AD yeni J0 klasörü, J0AD_ESKI önceki; X' = X olabilir; TUR = 1). T1 X ile yarım sayılır (dosyaları silinmez); X' ile yeni klasörde baştan,
# §24.81 C (ii)'nin sayacına girmez. Ayrım sayacı X' klasöründe yeniden başlar; ikinci yeniden tabanlama yok (ortam_J ve
# tani_T1.py durdurur; karar kullanıcının).
# J0AD_ESKI = 'J0AD_ESKI_BURAYA'
# kos('T1', 'yarim', f'python tani_T1.py --asama yarim --cikti {KOK}/sonuclar/T1_{J0AD_ESKI} --j0_yeni {J0L}')
# T1 = f'{KOK}/sonuclar/T1_{J0AD}'
# kos('T1', 'olc', f'python tani_T1.py --asama olc --girdi {GIRDI} --cikti {T1} --j0 {J0L} --jkok {JK} --onceki {KOK}/sonuclar/T1_{J0AD_ESKI} --gunluk {GUN}/T1')
# kos('T1', 'referans', f'python tani_T1.py --asama referans --cikti {T1} --referans {A1}')
# Sonra DUR_B3'te Hücre T1b, okuma Hücre T1c; ikisi de T1 = T1_{J0AD} ile.
# ---- Hücre T1c (okuma, §24.83; kullanıcı onayıyla)
ONAY_T1_OKU = False
assert ONAY_T1_OKU
import glob, json, kapi_okuma as KO
for f_ in sorted(glob.glob(f'{T1}/t1_lam*.json')):   # D-021 Ek m. 1: her T1 ölçüm oturumunun eklenti kaydı (yalnızca künye)
    ku_ = json.load(open(f_))['kunye']
    KO.eklenti_kaydi(f'{GUN}/J', ku_['j4']['oturum'], ku_['j4']['j4']['utc'], ku_['j0'], False); del ku_   # Dur → bütünlük
kos('T1', 'oku', f'python tani_T1.py --asama oku --cikti {T1} --girdi {GIRDI}')

# ---- Hücre T3 (T1'den sonra; okuma kuralı veriden önce yazıldıktan sonra). Önce --hiz, kestirim yeni bölüme (§24.81 A3).
T3 = f'{KOK}/sonuclar/T3'
kos('T3', 'hiz', f'python tani_T3.py --hiz --girdi {GIRDI}')
ONAY_T3 = False     # kestirim yeni bölüme yazıldıktan sonra (okuma kuralı §24.85 A'da)
assert ONAY_T3
assert kos('T3', 'olc', f'python kapi_J4.py --j0 {J0L} --jkok {JK} -- tani_T3.py --asama olc --girdi {GIRDI} --cikti {T3} '
                      f'--gunluk {GUN}/T3') == 0   # §24.94: önden kapı; kayıt {T3}/j4_kapi.json

# ---- Hücre T3o (T3 ölçümü bittikten sonra; okuma §24.85 A; kullanıcı onayıyla). Önce karar (okuma_T3.py), sonra betimsel
# seri özetleri (iki kol ve A0B0; tür (2) karşılaştırması 'çalıştırma ortamı farkı'). DUR bütünlüktür (§24.81 E).
T3 = f'{KOK}/sonuclar/T3'
ONAY_T3_OKU = False
assert ONAY_T3_OKU
assert kos('T3', 'oku', f'python okuma_T3.py --cikti {T3} --girdi {GIRDI} --eklenti {GUN}/J --a0b0 {GIRDI}') == 0, 'T3 okuması DUR'
assert kos('T3', 'ayir', f'python tani_T3.py --asama ayir --cikti {T3}') == 0
for kol in ('kopya', 'yok'):
    kos('T3', f'seri_{kol}', f'python seri_A0B0.py {T3}/ayrik/{kol}')
kos('T3', 'seri_A0B0', f'python seri_A0B0.py {GIRDI}')   # A0B0 rekabeti (betimsel; es_v3'te rekabet_lam*.json)

# ---- Hücre T2k (T3'ten sonra): T2 × 'kopya'. Önce --hiz; λ kümesi kararı yeni bölüme (§24.81 A4). Parça başına bütçe:
# BUTCE denge; her parça yeni bir oturumda Hücre K ve B'den sonra (en çok 6 parça, ≤ 20 birim; o6_istila.py durdurur).
T2K = f'{KOK}/sonuclar/T2_kopya'
kos('T2kopya', 'hiz', f'python o6_istila.py --hiz --nakil kopya --girdi {GIRDI}')
ONAY_T2K = False; LAMBDALAR = ''; BUTCE = 0   # λ kararı ve parça bütçesi yazıldıktan sonra
assert ONAY_T2K and LAMBDALAR and BUTCE > 0
kos('T2kopya', 'kos', f'python kapi_J4.py --j0 {J0L} --jkok {JK} -- o6_istila.py --asama kos --nakil kopya --girdi {GIRDI} '
                      f'--cikti {T2K} --lambdalar {LAMBDALAR} --en_cok_denge {BUTCE} --gunluk {GUN}/T2kopya')
# §24.94: önden kapı (her parça kendi oturumunun J4 GEÇTİ kaydıyla); kayıt {T2K}/j4_kapi.json. --hiz kapısız.
# §24.100 (D-020 Ek m. 2 (2)): oturum koparsa sonraki oturumda (K, B'den sonra) aynı komut kapıdan bir kez daha çağrılır:
# var olan iş atlanır, kayda bitiş ve çıkış kodu yazılır (kapanış çağrısı). T3 için de aynı: Hücre T3'ün olc satırı.
# Açma (acma_T2.py s4) --jax {X} --eklenti {GUN}/J ister; okuma_T3 s2 --eklenti {GUN}/J.
