# Ortam sınaması J ve tanı koşuları (A1 tabanı, T1, T3, T2 × 'kopya'): Colab hücreleri (§24.78 A4, §24.79 A5 b, §24.80 B,
# §24.81, §24.84 G, §24.85, §24.87, §24.90). Yardımcı; veri üretmez. Sürüm 4, 16 Aralık 2026 (J0 klasör adı J0AD ve J0 kimliği,
# Hücre J0y, A1 ve T1 klasörleri J0AD ile, T1 --j0; sürüm 3 `a34d805ade83ccf5`, sürüm 2 `11141d08fa60ac2a`, sürüm 1
# `12b12a51549bffe7`). Çalışma zamanı: T4 GPU. Her bölüm ayrı hücre.
# Önkoşul: Drive'da MyDrive/YZDeney/kod/tani/ içinde KOD dosyaları (depodan; özetleri KOD_LISTESI.md); A0B0 df_lam*.json
#   MyDrive/YZDeney/sonuclar/es_v3/ içinde.
# Sıra (§24.80 B, §24.81): J0 (bir kez) → her oturum: K (kurulum) → çalışma zamanını yeniden başlat → B (J1 + J2) →
#   J3 (üç oturum: aynı gün, ≥ 24 saat, ≥ 72 saat; kesik sınama) → A1 → A1o → T1 → T3 → T3o → T2 × 'kopya'.
# Sınırlar (§24.81 C): J1 ya da J2 geçmeyen oturum kullanılmaz; arka arkaya en çok 3 yeni çalışma zamanı; sonra yeniden
#   tabanlama (bir kez) ya da karar kullanıcının. Günlükler `tee -a`, başlama zamanlı ad, sonuç klasörünün dışında; hiçbiri silinmez.

# ---- Hücre J0 (yalnızca bir kez, zincirin ve tanıların jax sürümü X'i sabitler; §24.78 J0)
from google.colab import drive; drive.mount('/content/drive')
import os, jax
KOK = '/content/drive/MyDrive/YZDeney'; os.chdir(f'{KOK}/kod/tani')
X = jax.__version__; print('X =', X, "ve J0AD = jax_" + X, '(bu iki değeri aşağıdaki hücrelere yazın)')
!python ortam_J.py --asama tekerlek --klasor {KOK}/tekerlekler --jax {X}

# ---- Hücre J0y (yalnızca §24.81 C (iii) yeniden tabanlamasında, bir kez; §24.90). Hücre J0'ın yerine. X' = X olabilir:
# J0 klasörü o zaman jax_<X>_t2. Ekrana yazılan J0 klasörünü J0AD olarak aşağıdaki hücrelere yazın; sonra J3 baştan.
# from google.colab import drive; drive.mount('/content/drive')
# import os, jax
# KOK = '/content/drive/MyDrive/YZDeney'; os.chdir(f'{KOK}/kod/tani'); X = jax.__version__; print('X =', X)
# !python ortam_J.py --asama tekerlek --klasor {KOK}/tekerlekler --jax {X} --yeniden

# ---- Hücre K (her oturumun başı): tekerleklerden kurulum, sonra çalışma zamanını yeniden başlat
from google.colab import drive; drive.mount('/content/drive')
import os
KOK = '/content/drive/MyDrive/YZDeney'; X = 'X_BURAYA'; J0AD = 'J0AD_BURAYA'; os.chdir(f'{KOK}/kod/tani')
!python ortam_J.py --asama kur --klasor {KOK}/tekerlekler --jax {X} --j0ad {J0AD}
os.kill(os.getpid(), 9)   # çalışma zamanını yeniden başlatır (kurulan sürüm yüklensin)

# ---- Hücre B (yeniden başlatmadan sonra, her oturum): özetler, J1, J2. Geçmezse bu oturum kullanılmaz (§24.81 C (i)).
from google.colab import drive; drive.mount('/content/drive')
import os, hashlib, datetime, subprocess
os.environ['XLA_FLAGS'] = '--xla_gpu_deterministic_ops=true'   # §24.79 A2 (alt süreçlere geçer); dizge sabit (R22-6)
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
KOK = '/content/drive/MyDrive/YZDeney'; X = 'X_BURAYA'; J0AD = 'J0AD_BURAYA'; os.chdir(f'{KOK}/kod/tani')
GIRDI = f'{KOK}/sonuclar/es_v3'; JK = f'{KOK}/J'; GUN = f'{KOK}/gunluk'; J0L = f'{KOK}/tekerlekler/{J0AD}/liste.json'
BEKLENEN = {
    'o6_jax_e.py': 'b9907bbd15b17ebc',
    'o6_jax_e_v10.py': 'feddeaec49eec69c',
    'o6_degerC.py': '3e72c2be3898b961',
    'o6_kademe1.py': '1cbec5d3da7f0aa3',
    'kunye_ortak.py': '5772753bcb2cde50',
    'o6_istila.py': 'e6c9e420e9b48b05',
    'tani_T1.py': 'b6e57c84b6cd03f4',
    'tani_T3.py': '540743421e7a15a1',
    'ortam_J.py': 'e5cd098824d5de87',
    'olcum_A0B0_T4.py': 'ce610a4905b0f14e',
    'karsilastir_kart.py': '1418c40ad8896e96',
    'okuma_A1.py': '417bf3e1484174d7',
    'o6_onkosul.py': '15c9961d3ddf5dd1',
    'okuma_T3.py': 'ee71a047dab213fd',
    'seri_A0B0.py': '2e4ec385bd776204',
    'test_o6_e11.py': 'b985401c9323cab8'}   # KOD_LISTESI.md (§24.84, §24.85, §24.87, §24.90)
tutmayan = [f for f, h in BEKLENEN.items() if hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16] != h]
assert BEKLENEN and not tutmayan, f'özet tutmuyor: {tutmayan}'
def utc(): return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H%M%SZ')
def kos(klasor, ad, komut):
    """Çıktı ekranda ve GUN/<klasor>/<ad>_<başlama UTC>.log'da (tee -a; hata izleri dahil). Döner: çıkış kodu."""
    os.makedirs(f'{GUN}/{klasor}', exist_ok=True); g = f'{GUN}/{klasor}/{ad}_{utc()}.log'
    r = subprocess.run(f'set -o pipefail; {komut} 2>&1 | tee -a {g} | grep --line-buffered -v "^WARNING"', shell=True,
                       executable='/bin/bash')
    return r.returncode
assert kos('J', 'J1', f'python ortam_J.py --asama denetle --cikti {JK} --klasor {KOK}/tekerlekler --jax {X} --j0ad {J0AD}') == 0, 'J1 KALDI'
assert kos('J', 'sinama_e11', 'python test_o6_e11.py') == 0, 'test_o6_e11.py tam geçmedi'
assert kos('J', 'J2', f'python ortam_J.py --asama iz --cikti {JK}') == 0
assert kos('J', 'J4', f'python ortam_J.py --asama karsilastir --cikti {JK}') == 0, 'İZ DEĞİŞTİ: §24.81 C'

# ---- Hücre J3a (J3'ün ilk oturumunda, Hücre B'den sonra): kesik koşu
assert kos('J', 'J3_kesik', f'python ortam_J.py --asama kesik_basla --cikti {JK}') == 0
# ---- Hücre J3b (başka bir oturumda, Hücre B'den sonra): sürdürme, sonra karşılaştırma
assert kos('J', 'J3_surdur', f'python ortam_J.py --asama kesik_bitir --cikti {JK}') == 0
assert kos('J', 'J4', f'python ortam_J.py --asama karsilastir --cikti {JK}') == 0

# ---- Hücre A1 (J4 GEÇTİ'den sonra): A0B0 genomlarının jax X ile T4'te yeniden ölçümü (§24.78 A1; T1'in referansı, §24.80 B)
A1 = f'{KOK}/sonuclar/A0B0_T4_{J0AD}'   # J0 klasör adıyla (§24.90): X' = X olsa da ayrı klasör
assert kos('A1', 'olcum', f'python olcum_A0B0_T4.py --asama olc --girdi {GIRDI} --cikti {A1}') == 0
# Okuma (§24.78 A2) Hücre A1o'da.

# ---- Hücre A1o (A1'den hemen sonra, aynı oturum; §24.78 A2 kuralı, §24.85 B). Taban her durumda yeni ölçüm; karar
# yalnızca raporlanır. A0B0 açık veri (körlük yok). DUR bütünlüktür (§24.81 E): T1'e geçilmez, neden kaydı ve yeni sürüm.
import json
A1 = f'{KOK}/sonuclar/A0B0_T4_{J0AD}'; A1T = f'{KOK}/sonuclar/A0B0_T4'   # A1T: 13 Aralık T4 ölçümü (§24.72)
assert kos('A1', 'oku', f'python okuma_A1.py --taban {A1T} --yeni {A1} --girdi {GIRDI} --jax {X}') == 0, 'A1 okuması DUR'
s = json.load(open(f'{A1}/okuma_A1.json')); print('karar:', s['karar']); print(s['ileti'])
# 'fark_var': §24.65 B karşılığı zincir tasarım kaydına (yeni bölüm); T1, T3, T2 × 'kopya' yine A0B0 genomlarıyla sürer.

# ---- Hücre T1 (A1'den sonra): ölçüm ve referans denetimi (§24.79 B, §24.81 B). Ekrana sayı yazmaz.
T1 = f'{KOK}/sonuclar/T1'
assert kos('T1', 'olc', f'python tani_T1.py --asama olc --girdi {GIRDI} --cikti {T1} --j0 {J0L} --gunluk {GUN}/T1') == 0
k = kos('T1', 'referans', f'python tani_T1.py --asama referans --cikti {T1} --referans {A1}')
print('referans çıkış kodu', k, '(2 ise t1_referans.json: DUR_B3 -> Hücre T1b, bir kez; kunye_farkli -> T1 okunmaz)')
# ---- Hücre T1b (yalnızca DUR_B3'te, bir kez; §24.81 B). Karar 'ortam_farki' ise iz kalıcı değişti sayılır (§24.90 (i)):
# doğrudan yeniden tabanlama (Hücre J0y, J3 baştan, A1, A1o), sonra Hücre T1y.
# kos('T1', 'ayrim', f'python tani_T1.py --asama ayrim --cikti {T1} --referans {A1} --girdi {GIRDI}')
# ---- Hücre T1y (yalnızca §24.81 B (a1) ayrım kararı ortam_farki → §24.90 (i) iz kalıcı değişti → §24.81 C (iii)
# yeniden tabanlama dalında; bir kez; §24.87, §24.90). Önce Hücre J0y, sonra K, B, J3a/b, A1, A1o yeni J0AD ile (X değişkeni
# X', J0AD yeni J0 klasörü; X' = X olabilir). T1 X ile yarım sayılır (dosyaları silinmez); X' ile yeni klasörde baştan,
# §24.81 C (ii)'nin sayacına girmez. Ayrım sayacı X' klasöründe yeniden başlar; ikinci yeniden tabanlama yok (ortam_J ve
# tani_T1.py durdurur; karar kullanıcının).
# kos('T1', 'yarim', f'python tani_T1.py --asama yarim --cikti {KOK}/sonuclar/T1 --j0_yeni {J0L}')
# T1 = f'{KOK}/sonuclar/T1_{J0AD}'
# kos('T1', 'olc', f'python tani_T1.py --asama olc --girdi {GIRDI} --cikti {T1} --j0 {J0L} --onceki {KOK}/sonuclar/T1 --gunluk {GUN}/T1')
# kos('T1', 'referans', f'python tani_T1.py --asama referans --cikti {T1} --referans {A1}')
# Sonra DUR_B3'te Hücre T1b, okuma Hücre T1c; ikisi de T1 = T1_{J0AD} ile.
# ---- Hücre T1c (okuma, §24.83; kullanıcı onayıyla)
ONAY_T1_OKU = False
assert ONAY_T1_OKU
kos('T1', 'oku', f'python tani_T1.py --asama oku --cikti {T1} --girdi {GIRDI}')

# ---- Hücre T3 (T1'den sonra; okuma kuralı veriden önce yazıldıktan sonra). Önce --hiz, kestirim yeni bölüme (§24.81 A3).
T3 = f'{KOK}/sonuclar/T3'
kos('T3', 'hiz', f'python tani_T3.py --hiz --girdi {GIRDI}')
ONAY_T3 = False     # kestirim yeni bölüme yazıldıktan sonra (okuma kuralı §24.85 A'da)
assert ONAY_T3
assert kos('T3', 'olc', f'python tani_T3.py --asama olc --girdi {GIRDI} --cikti {T3} --gunluk {GUN}/T3') == 0

# ---- Hücre T3o (T3 ölçümü bittikten sonra; okuma §24.85 A; kullanıcı onayıyla). Önce karar (okuma_T3.py), sonra betimsel
# seri özetleri (iki kol ve A0B0; tür (2) karşılaştırması 'çalıştırma ortamı farkı'). DUR bütünlüktür (§24.81 E).
T3 = f'{KOK}/sonuclar/T3'
ONAY_T3_OKU = False
assert ONAY_T3_OKU
assert kos('T3', 'oku', f'python okuma_T3.py --cikti {T3} --girdi {GIRDI} --a0b0 {GIRDI}') == 0, 'T3 okuması DUR'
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
kos('T2kopya', 'kos', f'python o6_istila.py --asama kos --nakil kopya --girdi {GIRDI} --cikti {T2K} --lambdalar {LAMBDALAR} '
                      f'--en_cok_denge {BUTCE} --gunluk {GUN}/T2kopya')
