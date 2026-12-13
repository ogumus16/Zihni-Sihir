# Sürüm 11 ekran kartı sınaması ve A0B0'ın T4'te yeniden ölçümü: Colab hücreleri (§24.64 H, §24.65, §24.66). Yardımcı; veri üretmez.
# Aynı hücreler defter olarak: kod/defterler/o6_colab_e11.ipynb (Colab'da Dosya → Not defteri yükle).
# Her bölümü ayrı hücreye yapıştırın. Çalışma zamanı: T4 GPU.
# Önkoşul: Drive'da MyDrive/YZDeney/kod/e11/ içinde yedi .py dosyası (YZ_Deney\özet\e11_colab\'dan):
#   o6_jax_e.py, o6_jax_e_v10.py, test_o6_e11.py, o6_degerC.py, o6_kademe1.py, olcum_A0B0_T4.py, test_olcum_A0B0_T4.py
#   MyDrive/YZDeney/sonuclar/es_v3/ içinde A0B0'ın df_lam*.json dosyaları (T2'de kullanılan klasör; yol farklıysa GIRDI).

# ---- Hücre 1: bağlan, özetler, kart türü, sınamalar (yaklaşık 10–20 dk)
from google.colab import drive; drive.mount('/content/drive')
import os
os.environ['XLA_FLAGS'] = '--xla_gpu_deterministic_ops=true'   # §24.66: ekran kartında deterministik işlemler (alt süreçlere geçer)
import hashlib, datetime, subprocess, jax
KOK = '/content/drive/MyDrive/YZDeney'
KOD = f'{KOK}/kod/e11'
GIRDI = f'{KOK}/sonuclar/es_v3'
CIKTI = f'{KOK}/sonuclar/e11_T4'
os.makedirs(CIKTI, exist_ok=True); os.chdir(KOD)
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
BEKLENEN = {   # KOD_LISTESI.md (13 Aralık); tutmazsa sonuç kayıt sayılmaz
    'o6_jax_e.py': 'b9907bbd15b17ebc', 'o6_jax_e_v10.py': 'feddeaec49eec69c', 'test_o6_e11.py': 'b985401c9323cab8',
    'o6_degerC.py': '3e72c2be3898b961', 'o6_kademe1.py': '1cbec5d3da7f0aa3',
    'olcum_A0B0_T4.py': 'ce610a4905b0f14e', 'test_olcum_A0B0_T4.py': 'f53a58b2d6bc2c88'}
tutmayan = []
for f, h in BEKLENEN.items():
    o = hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16]; print(o, f, '' if o == h else f'<-- BEKLENEN {h}')
    if o != h: tutmayan.append(f)
kart = jax.devices()[0].device_kind
kunye = f"jax {jax.__version__}, aygıt {jax.devices()[0].platform}, kart {kart}, XLA_FLAGS '{os.environ['XLA_FLAGS']}', {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%dT%H:%M:%SZ}"
print(kunye)
print('df_lam dosyası:', len([f for f in os.listdir(GIRDI) if f.startswith('df_lam')]), '(7 olmalı)')
assert not tutmayan, f'özet tutmuyor: {tutmayan}'
assert 'T4' in kart, f'kart T4 değil ({kart}): talimat sürümü 5, zincir ve tanılar T4\'te'
ad = kart.replace(' ', '_') + '_det'
with open(f'{CIKTI}/kunye_{ad}.txt', 'w') as f:
    f.write(kunye + '\n' + '\n'.join(f'{h} {k}' for k, h in BEKLENEN.items()) + '\n')
!python test_o6_e11.py 2>&1 | tee {CIKTI}/sinama_e11_{ad}.log | grep --line-buffered -v "^WARNING"
!python test_olcum_A0B0_T4.py 2>&1 | tee {CIKTI}/sinama_olcum_{ad}.log | grep --line-buffered -v "^WARNING"

# ---- Hücre 2: A0B0 genomlarının T4'te yeniden ölçümü (§24.64 F). Ekrana sayı yazmaz.
# Hücre 1'in iki sınaması da tam geçtikten ve §24.64 F kullanıcı tarafından onaylandıktan SONRA çalıştırın.
# Oturum kapanırsa aynı hücreyi yeniden çalıştırın: biten λ'lar atlanır.
ONAY = False   # §24.64 F onayı (kullanıcı) yazılınca True
assert ONAY, 'önce §24.64 F onayı'
assert 'xla_gpu_deterministic_ops=true' in os.environ.get('XLA_FLAGS', ''), 'önce Hücre 1 (deterministik işlemler, §24.66)'
OLCUM = f'{KOK}/sonuclar/A0B0_T4'
!python olcum_A0B0_T4.py --asama olc --girdi {GIRDI} --cikti {OLCUM} 2>&1 | tee -a {OLCUM}_olc.log | grep --line-buffered -v "^WARNING"

# ---- Hücre 3: okuma (§24.64 F; yedi λ ölçüldükten sonra). Çıktı okuma_A0B0_T4.json ve tablo.
# Gemini 8'in S8–S9 yanıtı değerlendirildikten SONRA (§24.65, 02). Yeni oturumdaysan önce Hücre 1'i çalıştır.
OLCUM = f'{KOK}/sonuclar/A0B0_T4'
!python olcum_A0B0_T4.py --asama oku --girdi {GIRDI} --cikti {OLCUM} 2>&1 | tee {OLCUM}/okuma.txt
