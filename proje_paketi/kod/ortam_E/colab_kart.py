# Betimsel kart sınaması (§24.73, ek 15:15: T4 dışında her ekran kartı): sürüm 11 sınamaları, A0B0'ın o kartta ölçümü, okuma ve T4 ile doğrudan karşılaştırma.
# Yardımcı; birincil veri üretmez; zincire girmez. Okuma kuralı §24.73 C'de, koşudan önce yazıldı.
# Aynı hücreler defter olarak: kod/defterler/o6_colab_kart.ipynb. colab_A100.py'nin yerine (hiç koşulmadı).
# Çalışma zamanı: T4 dışında bir GPU (L4, A100, H100 …). Önkoşul: MyDrive/YZDeney/kod/e11/ içinde dokuz .py (e11'in yedisi + karsilastir_kart.py,
#   test_karsilastir_kart.py); sonuclar/es_v3/ içinde yedi df_lam*.json; sonuclar/A0B0_T4/ içinde T4 ölçümü (7 olcum_lam*.json).

# ---- Hücre 1: bağlan, özetler, kart türü, sınamalar (yaklaşık 10–20 dk). YENİ ÇALIŞMA ZAMANINDA başlat.
HASSASIYET = ''   # '' = JAX varsayılanı (L4, A100, H100'de float32 matris çarpımı TF32 olabilir). §24.73 C3 tetiklenirse 'highest'.
from google.colab import drive; drive.mount('/content/drive')
import os
os.environ['XLA_FLAGS'] = '--xla_gpu_deterministic_ops=true'   # §24.66, §24.73: T4 ölçümüyle aynı ayar
if HASSASIYET: os.environ['JAX_DEFAULT_MATMUL_PRECISION'] = HASSASIYET   # jax yüklenmeden önce; alt süreçlere geçer
else: os.environ.pop('JAX_DEFAULT_MATMUL_PRECISION', None)
import hashlib, datetime, re, jax
KOK = '/content/drive/MyDrive/YZDeney'
KOD = f'{KOK}/kod/e11'
GIRDI = f'{KOK}/sonuclar/es_v3'
TABAN = f'{KOK}/sonuclar/A0B0_T4'
EK = '_highest' if HASSASIYET else ''
os.chdir(KOD)
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
BEKLENEN = {   # KOD_LISTESI.md (13 Aralık); tutmazsa sonuç kayıt sayılmaz
    'o6_jax_e.py': 'b9907bbd15b17ebc', 'o6_jax_e_v10.py': 'feddeaec49eec69c', 'test_o6_e11.py': 'b985401c9323cab8',
    'o6_degerC.py': '3e72c2be3898b961', 'o6_kademe1.py': '1cbec5d3da7f0aa3',
    'olcum_A0B0_T4.py': 'ce610a4905b0f14e', 'test_olcum_A0B0_T4.py': 'f53a58b2d6bc2c88',
    'karsilastir_kart.py': '1418c40ad8896e96', 'test_karsilastir_kart.py': 'a3b8eb900f561af9'}
tutmayan = []
for f, h in BEKLENEN.items():
    o = hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16]; print(o, f, '' if o == h else f'<-- BEKLENEN {h}')
    if o != h: tutmayan.append(f)
kart = jax.devices()[0].device_kind
kunye = (f"jax {jax.__version__}, aygıt {jax.devices()[0].platform}, kart {kart}, XLA_FLAGS '{os.environ['XLA_FLAGS']}', "
         f"JAX_DEFAULT_MATMUL_PRECISION '{os.environ.get('JAX_DEFAULT_MATMUL_PRECISION', '')}' "
         f"(config: {getattr(jax.config, 'jax_default_matmul_precision', '?')}), {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%dT%H:%M:%SZ}")
print(kunye)
print('df_lam dosyası:', len([f for f in os.listdir(GIRDI) if f.startswith('df_lam')]), '(7 olmalı);',
      'T4 ölçümü:', len([f for f in os.listdir(TABAN) if f.startswith('olcum_lam')]), '(7 olmalı)')
assert not tutmayan, f'özet tutmuyor: {tutmayan}'
assert jax.devices()[0].platform == 'gpu' and 'T4' not in kart, f'kart uygun değil ({kart}): T4 dışında bir GPU gerekli'
KISA = next((k for k in ('H100', 'A100', 'L4') if k in kart), re.sub(r'[^A-Za-z0-9]+', '_', kart))
CIKTI = f'{KOK}/sonuclar/e11_{KISA}{EK}'
OLCUM = f'{KOK}/sonuclar/A0B0_{KISA}{EK}'   # kart başına ayrı klasör
os.makedirs(CIKTI, exist_ok=True); print('çıktı:', CIKTI, OLCUM)
ad = kart.replace(' ', '_') + '_det' + EK
with open(f'{CIKTI}/kunye_{ad}.txt', 'w') as f:
    f.write(kunye + '\n' + '\n'.join(f'{h} {k}' for k, h in BEKLENEN.items()) + '\n')
!python test_o6_e11.py 2>&1 | tee {CIKTI}/sinama_e11_{ad}.log | grep --line-buffered -v "^WARNING"
!python test_olcum_A0B0_T4.py 2>&1 | tee {CIKTI}/sinama_olcum_{ad}.log | grep --line-buffered -v "^WARNING"
!python test_karsilastir_kart.py 2>&1 | tee {CIKTI}/sinama_kk_{ad}.log | grep --line-buffered -v "^WARNING"

# ---- Hücre 2: A0B0 genomlarının bu kartta ölçümü (yaklaşık 10 dk; ekrana sayı yazmaz).
# Yalnızca Hücre 1'in üç sınaması tam geçtiyse (71/71, 26/26, 12/12). Oturum koparsa yeniden çalıştır: biten λ'lar atlanır.
for f in ('sinama_e11', 'sinama_olcum', 'sinama_kk'):
    son = open(f'{CIKTI}/{f}_{ad}.log').read().strip().splitlines()[-1]
    a_, b_ = son.split()[0].split('/'); assert a_ == b_, f'{f}: {son} (önce Hücre 1 tam geçmeli; §24.73 C1)'
!python olcum_A0B0_T4.py --asama olc --girdi {GIRDI} --cikti {OLCUM} 2>&1 | tee -a {OLCUM}_olc.log | grep --line-buffered -v "^WARNING"

# ---- Hücre 3: okuma (§24.73 C2: §24.64 F kuralı aynen, L4 değerlerine karşı) ve T4 ile doğrudan karşılaştırma.
# Tablodaki "T4" sütunu burada bu kartın ölçümüdür (betik T4 için yazıldı; adlar değişmedi). Çıktının tamamını sohbete yapıştır.
!python olcum_A0B0_T4.py --asama oku --girdi {GIRDI} --cikti {OLCUM} 2>&1 | tee {OLCUM}/okuma.txt
!python karsilastir_kart.py --taban {TABAN} --aday {OLCUM} --cikti {OLCUM}/karsilastirma_T4.json 2>&1 | tee {OLCUM}/karsilastirma_T4.txt
