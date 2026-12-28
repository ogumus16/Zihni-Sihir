# Yön ↔ bellek sınaması (§24.126, Ek ve Ek 2; kod §24.129; yon_bellek.py sürüm 2): Colab hücreleri. Betimsel; ölçüt ya da ön kayıt değil.
# ⛔ C, T2 × 'kopya' AÇILDIKTAN sonra koşulur (kullanıcı sırası, D-028 Ek 6). Çalışma zamanı: T4 GPU.
# Sıra: K → (kendiliğinden yeniden başlar) → Y → B → C → O. Kopan C: yeni oturumda K → Y → B → C (biten λ atlanır; en çok 2 parça, 3 birim).
# DUR'da çıktı sohbete getirilir; neden giderilince yeni klasörde en çok bir yineleme (YB satırı elle değişir), ikincide karar kullanıcının.

# ---- Hücre K (colab_surum12.py'nin Hücre K'sı aynen): kurulum, cuda13'ün kaldırılması, eklenti denetimi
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

# ---- Hücre Y (yeniden başlatmadan sonra, her oturum): dosyalar ve kısayollar
from google.colab import drive; drive.mount('/content/drive')
import datetime, hashlib, os, re, subprocess, time, urllib.request
KOK = '/content/drive/MyDrive/YZDeney'; S12 = f'{KOK}/kod/s12'; os.makedirs(S12, exist_ok=True); X = '0.11.1'; J0AD = 'jax_0.11.1'
COMMIT = '752f10187294e2bc8fc2bb7c915af446870fd772'
DOSYA = {'yon_bellek.py': 'ddee9e8422789ab7',
         'olcum_A0B0_T4.py': 'ce610a4905b0f14e',
         'o6_jax_e.py': '4181744559f3414d',
         'o6_degerC.py': '3e72c2be3898b961',
         'o6_kademe1.py': '1cbec5d3da7f0aa3',
         'kunye_ortak.py': '5772753bcb2cde50',
         'ortam_J.py': 'ad54c59106e33290',
         'eklenti_denetimi.py': 'f43fc87ddc5f49e2',
         'kapi_J4.py': '2901e4bf64862a26',
         'kapi_okuma.py': 'ff03e6e1bcba366e'}
def ozet(b): return hashlib.sha256(b).hexdigest()[:16]
def indir(ad):
    """Önce raw, sonra GitHub API; ağ hatasında en çok 3 tur. Dönen baytların özeti aşağıda denetlenir."""
    yol = f'proje_paketi/kod/ortam_E/{ad}'; hata = None
    for i in range(3):
        for u, b in ((f'https://raw.githubusercontent.com/ogumus16/Zihni-Sihir/{COMMIT}/{yol}', {}),
                     (f'https://api.github.com/repos/ogumus16/Zihni-Sihir/contents/{yol}?ref={COMMIT}', {'Accept': 'application/vnd.github.raw+json'})):
            try: return urllib.request.urlopen(urllib.request.Request(u, headers=b), timeout=60).read()
            except OSError as e: hata = e; print(f'{ad}: indirilemedi ({e})')
        time.sleep(15 * (i + 1))
    raise RuntimeError(f'{ad} indirilemedi (AĞ; bütünlük DUR\'u değil): {hata}')
var = 0
for ad, oz in DOSYA.items():   # Drive'daki kopyanın özeti doğruysa indirilmez (§24.125 Ek 3)
    f = f'{S12}/{ad}'
    if os.path.exists(f) and ozet(open(f, 'rb').read()) == oz: var += 1; continue
    b = indir(ad); assert ozet(b) == oz, f'{ad} özeti'
    open(f, 'wb').write(b)
for ad, oz in DOSYA.items(): assert ozet(open(f'{S12}/{ad}', 'rb').read()) == oz, f'{ad} özeti (Drive)'
print(var, "dosya Drive'da hazırdı,", len(DOSYA) - var, 'indirildi')
os.chdir(S12); print(len(DOSYA), 'dosyanın özetleri doğru:', S12)
os.environ.update(XLA_FLAGS='--xla_gpu_deterministic_ops=true', XLA_PYTHON_CLIENT_PREALLOCATE='false', PYTHONUNBUFFERED='1')
GIRDI = f'{KOK}/sonuclar/es_v3'; T1 = f'{KOK}/sonuclar/T1_{J0AD}'; YB = f'{KOK}/sonuclar/yon_bellek'   # DUR'dan sonraki tek yineleme: '…/yon_bellek_2'
JK = f'{KOK}/J_yb'; GUN = f'{KOK}/gunluk'; TEK = f'{KOK}/tekerlekler'; J0L = f'{TEK}/{J0AD}/liste.json'   # yalnızca bu sınamanın J1 kayıtları
def utc(): return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H%M%SZ')
def kos(klasor, ad, komut):
    """Çıktı ekranda ve GUN/<klasor>/<ad>_<başlama UTC>.log'da. Döner: (çıkış kodu, günlük yolu)."""
    os.makedirs(f'{GUN}/{klasor}', exist_ok=True); g = f'{GUN}/{klasor}/{ad}_{utc()}.log'
    with open(g, 'x', encoding='utf-8') as f:
        p = subprocess.Popen(komut, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for s in p.stdout:
            f.write(s); f.flush()
            if not s.startswith('WARNING'): print(s, end='', flush=True)
    return p.wait(), g

# ---- Hücre B (her oturum): eklenti kaydı ve J1. Geçmezse bu oturum kullanılmaz (arka arkaya en çok 3 yeni çalışma zamanı).
assert kos('J', 'eklenti', f'python eklenti_denetimi.py --asama denetle --j0 {J0L} --kayit {GUN}/J/eklenti_{utc()}.json')[0] == 0, \
    'EKLENTİ DUR: Hücre K bir kez yeniden; ikinci DUR → karar kullanıcının (§24.98 C)'
assert kos('J_yb', 'J1', f'python ortam_J.py --asama denetle --cikti {JK} --klasor {TEK} --jax {X} --j0ad {J0AD}')[0] == 0, 'J1 KALDI'
print('B tamam')

# ---- Hücre C: ölçüm (~1 birim). Ekrana sonuç sayısı yazılmaz.
T2_KOPYA_ACILDI = False   # T2 × 'kopya' açılıp §24.71 K1 ile okunduktan sonra elle True yapılır
assert T2_KOPYA_ACILDI, "önce T2 × 'kopya' açılır (§24.126 F)"
k, g = kos('yon_bellek', 'kos', f'python yon_bellek.py --asama kos --girdi {GIRDI} --cikti {YB} --j0 {J0L} --jkok {JK} --eklenti {GUN}/J')
print('çıkış kodu', k, '(0: bitti → Hücre O; 2: DUR, çıktı sohbete; 3: bütçe sınırı, Hücre O eksik λ ile okur)')

# ---- Hücre O: okuma (denetim 1 T1 kayıtlarıyla, sonra §24.126 D, Ek ve Ek 2'nin tablosu); çıktının tamamı sohbete
k, g = kos('yon_bellek', 'oku', f'python yon_bellek.py --asama oku --cikti {YB} --t1 {T1}'); print('çıkış kodu', k)
