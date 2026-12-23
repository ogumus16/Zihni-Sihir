# Motor sürüm 12: T4 bayt sınaması, Colab hücreleri (§24.116 Ek E6, Ek 2). Yardımcı; veri üretmez (el yazımı genomlar), sonuç dosyası açmaz.
# Çalışma zamanı: T4 GPU. Süre kestirimi: S ~1,5–2,5 saat, T ~0,5 saat (~3–4 birim). Sıra: K → çalışma zamanı kendiliğinden yeniden başlar → Y → S → T.
# Değer doldurulmaz. Y, dosyaları depodan sabit commit ve özetle Drive'daki KENDİ klasörüne (kod/s12) indirir; kod/tani sürüm 11 ile kalır, dokunulmaz.
# Oturum koparsa: K → Y → S; S kaldığı işten sürer (en çok 3 kez). DUR'da çıktı sohbete getirilir; en çok bir yineleme.

# ---- Hücre K (colab_tani.py sürüm 10'un Hücre K'sı, X ve J0AD dolu): kurulum, cuda13'ün kaldırılması, eklenti denetimi
from google.colab import drive; drive.mount('/content/drive')
import os, hashlib, datetime, subprocess
KOK = '/content/drive/MyDrive/YZDeney'; X = '0.11.1'; J0AD = 'jax_0.11.1'; os.chdir(f'{KOK}/kod/tani')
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
    'EKLENTİ DUR: Hücre K bir kez yeniden; ikinci DUR → karar kullanıcının (§24.98 C)'
os.kill(os.getpid(), 9)   # çalışma zamanını yeniden başlatır; Colab'ın "oturum çöktü" iletisi beklenir, sonra Hücre Y

# ---- Hücre Y (yeniden başlatmadan sonra): dosyalar
from google.colab import drive; drive.mount('/content/drive')
import hashlib, os, urllib.request
KOK = '/content/drive/MyDrive/YZDeney'; S12 = f'{KOK}/kod/s12'; os.makedirs(S12, exist_ok=True)
COMMIT = '579c33a7a076e2ca78a8459cee74f72bbd57b9b5'
DOSYA = {'o6_jax_e.py': '4181744559f3414d',
         'o6_jax_e_v11.py': 'b9907bbd15b17ebc',
         'o6_jax_e_v10.py': 'feddeaec49eec69c',
         'o6_degerC.py': '3e72c2be3898b961',
         'o6_kademe1.py': '1cbec5d3da7f0aa3',
         'o6_istila.py': 'e6c9e420e9b48b05',
         'kunye_ortak.py': '5772753bcb2cde50',
         'surum12_sinama.py': 'd4ea718a6a152361',
         'test_o6_e11.py': 'b985401c9323cab8',
         'test_o6_e12.py': '87222e8e30fe742f'}
for ad, oz in DOSYA.items():
    b = urllib.request.urlopen(f'https://raw.githubusercontent.com/ogumus16/Zihni-Sihir/{COMMIT}/proje_paketi/kod/ortam_E/{ad}', timeout=60).read()
    assert hashlib.sha256(b).hexdigest()[:16] == oz, f'{ad} özeti'
    open(f'{S12}/{ad}', 'wb').write(b)
print('on dosya yazıldı ve özetleri doğru:', S12)

# ---- Hücre S: bayt sınaması. Sonundaki ÖZET sohbete yapıştırılır.
import subprocess, sys
p = subprocess.Popen([sys.executable, '-u', f'{S12}/surum12_sinama.py', '--kod', S12, '--cikti', f'{KOK}/gunluk/surum12', '--jax', '0.11.1'],
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for s in p.stdout:
    print(s, end='', flush=True)
print('çıkış kodu', p.wait(), '(0: karar verildi; 2: DUR, neden yukarıda)')

# ---- Hücre T: test_o6_e12.py'nin tamamı, deterministik ayarla. Son satırı (N/N geçti) sohbete yapıştırılır.
import datetime, os, subprocess, sys
os.makedirs(f'{KOK}/gunluk/surum12', exist_ok=True)
g = open(f"{KOK}/gunluk/surum12/test_e12_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H%M%SZ')}.log", 'w')
p = subprocess.Popen([sys.executable, '-u', f'{S12}/test_o6_e12.py'], cwd=S12, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                     env=dict(os.environ, XLA_FLAGS='--xla_gpu_deterministic_ops=true', XLA_PYTHON_CLIENT_PREALLOCATE='false'))
for s in p.stdout:
    print(s, end='', flush=True); g.write(s); g.flush()
print('çıkış kodu', p.wait()); g.close()
