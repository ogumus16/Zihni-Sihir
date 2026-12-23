# Motor sürüm 12 adayları: T4 hız ve bayt eşitliği ölçümü, Colab hücreleri (§24.115). Yardımcı; veri üretmez (el yazımı genomlar).
# Çalışma zamanı: T4 GPU. Süre ~30–40 dk. Sıra: Hücre K → çalışma zamanı kendiliğinden yeniden başlar → Hücre H. Değer doldurulmaz,
# Drive'a dosya yüklenmez. Kayıt: YZDeney/gunluk/hiz_aday/. DUR'da ya da kopmada Hücre H (gerekirse önce K) en çok bir kez yeniden.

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
os.kill(os.getpid(), 9)   # çalışma zamanını yeniden başlatır; Colab'ın "oturum çöktü" iletisi beklenir, sonra Hücre H

# ---- Hücre H (yeniden başlatmadan sonra): on yedi ölçüm. Sonundaki ÖZET sohbete yapıştırılır.
from google.colab import drive; drive.mount('/content/drive')
import hashlib, subprocess, sys, urllib.request
KOK = '/content/drive/MyDrive/YZDeney'; X = '0.11.1'
COMMIT = '82e20dc59e8fa286f6f4f4e07c29fa41273229f5'
for ad, oz in (('hiz_aday.py', '8876b08f51c5ee01'), ('hiz_dongu.py', '22504c99c0b02538')):
    u = f'https://raw.githubusercontent.com/ogumus16/Zihni-Sihir/{COMMIT}/proje_paketi/kod/ortam_E/{ad}'
    b = urllib.request.urlopen(u, timeout=60).read()
    assert hashlib.sha256(b).hexdigest()[:16] == oz, f'{ad} özeti'
    open(f'/content/{ad}', 'wb').write(b)
p = subprocess.Popen([sys.executable, '-u', '/content/hiz_aday.py', '--kod', f'{KOK}/kod/tani', '--cikti', f'{KOK}/gunluk/hiz_aday',
                      '--jax', X], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for s in p.stdout:
    print(s, end='', flush=True)
print('çıkış kodu', p.wait(), '(0: geçti; 2: DUR, neden yukarıda)')
