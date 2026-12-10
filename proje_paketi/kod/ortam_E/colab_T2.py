# T2 sürüm 2: Colab (L4) hücreleri (§24.50 D). Her bölümü ayrı hücreye yapıştırın.
# Önkoşul: Drive'da MyDrive/YZDeney/kod/T2_istila_v2/ içinde bu klasörün beş .py dosyası,
#          MyDrive/YZDeney/sonuclar/es_v3/ içinde df_lam*.json dosyaları (yol farklıysa GIRDI'yi düzeltin).

# ---- Hücre 1: bağlan, özetler, sınamalar
from google.colab import drive; drive.mount('/content/drive')
import os, subprocess, hashlib
KOK = '/content/drive/MyDrive/YZDeney'
KOD = f'{KOK}/kod/T2_istila_v2'
GIRDI = f'{KOK}/sonuclar/es_v3'   # A0B0; özetler diskteki sonuclar_C/es_v3_A0B0 ile aynı (7 Aralık)
CIKTI = f'{KOK}/sonuclar/T2'
os.makedirs(CIKTI, exist_ok=True); os.chdir(KOD)
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
for f in ('o6_istila.py', 'test_o6_istila.py', 'o6_jax_e.py', 'o6_degerC.py', 'o6_kademe1.py'):
    print(hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16], f)
print('df_lam dosyası:', len([f for f in os.listdir(GIRDI) if f.startswith('df_lam')]), '(7 olmalı)')
!python -c "import jax; print('jax', jax.__version__, jax.devices())"
!python test_o6_istila.py 2>&1 | grep --line-buffered -v "denge .* bitti" | tee {CIKTI}/sinama_L4.log

# ---- Hücre 2: süre kestirimi (yalnızca ortam hızı; sonuç sayısı yazmaz)
!python o6_istila.py --hiz --girdi {GIRDI} 2>&1 | tee {CIKTI}/hiz_L4.log

# ---- Hücre 3: ANA KOŞU — λ kümesi yeni bölüme yazıldıktan SONRA çalıştırın.
# LAMBDALAR'ı Hücre 2'nin önerisine göre doldurun (ör. '0.00390625,4'). Oturum kapanırsa aynı hücreyi
# yeniden çalıştırın: kaldığı dengeden sürer. Bir oturuma sığdırmak için --en_cok_denge N ekleyebilirsiniz.
LAMBDALAR = ''   # karar yazılmadan boş kalsın
assert LAMBDALAR, 'önce λ kümesi kararı yazılmalı (§24.50 D)'
!python o6_istila.py --asama kos --girdi {GIRDI} --cikti {CIKTI} --lambdalar {LAMBDALAR} 2>&1 | tee -a {CIKTI}/kos_L4.log
