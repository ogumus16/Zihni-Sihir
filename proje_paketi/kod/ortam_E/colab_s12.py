# Motor sürüm 12 ve o6_istila.py sürüm 5 (kod/s12): kendi J izi, sonra T2 × 'kopya'nın yeniden ölçümü. Colab hücreleri (§24.122, §24.125).
# Çalışma zamanı: T4 GPU. Ekrana sonuç sayısı yazılmaz; yalnızca kapı sayıları, kopya oranı ve ilerleme.
# 1. oturum: K → (kendiliğinden yeniden başlar) → Y → B → JA.   2. oturum, JA'dan ≥ 24 saat sonra: K → Y → B → JB → H → C.
# Kopan C: yeni oturumda K → Y → B → C (aynı komut; biten dengeler ve geçmiş kapı yinelenmez). DUR'da çıktı sohbete getirilir.
# Sınırlar: J1 ya da iz geçmeyen oturum kullanılmaz, arka arkaya en çok 3 yeni çalışma zamanı; J bu kod için en çok bir kez baştan (§24.122 Ek).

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
COMMIT = '96ff29c10b4495a146b535c20985fb4d60b06dd5'
DOSYA = {'o6_istila.py': 'fdc41fe11365bc2a',
         'kapi_kisa.py': '2c4a106d5f988760',
         'o6_jax_e.py': '4181744559f3414d',
         'o6_jax_e_v11.py': 'b9907bbd15b17ebc',
         'o6_degerC.py': '3e72c2be3898b961',
         'o6_kademe1.py': '1cbec5d3da7f0aa3',
         'kunye_ortak.py': '5772753bcb2cde50',
         'ortam_J.py': 'ad54c59106e33290',
         'eklenti_denetimi.py': 'f43fc87ddc5f49e2',
         'kapi_J4.py': '2901e4bf64862a26',
         'kapi_okuma.py': 'ff03e6e1bcba366e',
         'acma_T2.py': '1c82985b6aad4bcf'}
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
GIRDI = f'{KOK}/sonuclar/es_v3'; JK = f'{KOK}/J_s12'; GUN = f'{KOK}/gunluk'; TEK = f'{KOK}/tekerlekler'; J0L = f'{TEK}/{J0AD}/liste.json'
JA_ = f'--cikti {JK} --klasor {TEK} --j0ad {J0AD} --kip istila'; T2K = f'{KOK}/sonuclar/T2_kopya_s5'   # eski sonuclar/T2_kopya geçersiz: dokunulmaz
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

# ---- Hücre B (her oturum): eklenti kaydı, J1, istila izi, J4. Geçmezse bu oturum kullanılmaz.
assert kos('J', 'eklenti', f'python eklenti_denetimi.py --asama denetle --j0 {J0L} --kayit {GUN}/J/eklenti_{utc()}.json')[0] == 0, \
    'EKLENTİ DUR: Hücre K bir kez yeniden; ikinci DUR → karar kullanıcının (§24.98 C)'
assert kos('J_s12', 'J1', f'python ortam_J.py --asama denetle --cikti {JK} --klasor {TEK} --jax {X} --j0ad {J0AD}')[0] == 0, 'J1 KALDI'
assert kos('J_s12', 'J2', f'python ortam_J.py --asama iz {JA_}')[0] == 0, 'iz yazılamadı'
assert kos('J_s12', 'J4', f'python ortam_J.py --asama karsilastir {JA_}')[0] == 0, 'İZ DEĞİŞTİ: §24.122 Ek'
print('B tamam')

# ---- Hücre JA (yalnızca 1. oturumda, bir kez): kesik koşu başlar ve kayıt noktasında durur
assert kos('J_s12', 'kesik_basla', f'python ortam_J.py --asama kesik_basla {JA_}')[0] == 0
print('JA tamam. En erken 2. oturum:', (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=27)).strftime('%d.%m %H:%M'), '(İstanbul saatiyle)')

# ---- Hücre JB (yalnızca 2. oturumda, B'den sonra, bir kez): kesik koşu sürer, J4 GEÇTİ beklenir
assert kos('J_s12', 'kesik_bitir', f'python ortam_J.py --asama kesik_bitir {JA_}')[0] == 0
k, g = kos('J_s12', 'J4', f'python ortam_J.py --asama karsilastir {JA_}')
assert k == 0 and 'J4: GEÇTİ' in open(g, encoding='utf-8').read(), 'J4 GEÇTİ değil: ölçüme geçilmez, çıktı sohbete'

# ---- Hücre H (J4 GEÇTİ'den sonra): süre kestirimi. λ kümesi sabit {1/256, 4}; 2 λ kestirimi > 20 birim ise C başlamaz, kullanıcıya sorulur
k, g = kos('T2kopya_s5', 'hiz', f'python o6_istila.py --hiz --nakil kopya --girdi {GIRDI}'); assert k == 0
BIRIM = float(re.search(r'; 2 λ [\d.]+ saat \(~([\d.]+) birim\)', open(g, encoding='utf-8').read()).group(1)); print('2 λ kestirimi:', BIRIM, 'birim')

# ---- Hücre C: kısa ufuk kapısı, sonra T2 × 'kopya' (λ = 1/256 ve 4, iki yerleşik, 192 denge; tek parça)
KL = f'{GUN}/T2kopya_s5'; BIRIM = float(re.search(r'; 2 λ [\d.]+ saat \(~([\d.]+) birim\)', open(sorted(f'{KL}/{x}' for x in os.listdir(KL) if x.startswith('hiz_'))[-1], encoding='utf-8').read()).group(1))
assert BIRIM <= 20, f'{BIRIM} birim > 20: başlamadan kullanıcıya sorulur (§24.116 E1 m. 2)'
k, g = kos('T2kopya_s5', 'kos', f'python kapi_J4.py --j0 {J0L} --jkok {JK} -- o6_istila.py --asama kos --nakil kopya --girdi {GIRDI} '
                                f'--cikti {T2K} --lambdalar 0.00390625,4 --gunluk {GUN}/T2kopya_s5/ilerleme')
print('çıkış kodu', k, "(0: bitti, sonuç kapalı kalır; 1 ya da 2: DUR, çıktı sohbete, yeniden deneme yok)")
