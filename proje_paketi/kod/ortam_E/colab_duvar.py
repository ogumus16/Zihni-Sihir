# A sınaması: dolu gölette iki duvarlı istila (§24.130, Ek–Ek 5; kod §24.133 ve Ek'i; o6_duvar.py sürüm 2). Colab hücreleri. Betimsel; ölçüt ya da ön kayıt değil.
# Çalışma zamanı: T4 GPU. Ekrana Δ, D ya da takılı pay yazılmaz; yalnızca kapı sayıları, kopya oranı, "olumlu denetim geçti / geçmedi", uzatmada genişlik ve ilerleme.
# 1. oturum: K → (kendiliğinden yeniden başlar) → Y → B → JA.   2. oturum, JA'dan ≥ 24 saat sonra: K → Y → B → JB → H → C.
# C ~21 saat sürer, bir oturuma sığmayabilir. Kopan C: yeni oturumda K → Y → B → C (aynı komut; biten dengeler ve geçmiş kapı yinelenmez). En çok 6 parça, 45 birim.
# C'nin çıkış kodu (§24.130 Ek 5):
#   0 (bitti), 4 (olumlu denetim geçmedi), 3 (bütçe ya da parça doldu), 6 (teknik son) → Hücre O. 3 ve 6'da λ = 4 bitmemişse Hücre O DUR verir, sonuç açılmaz.
#   5 (teknik arıza: Drive, bellek, kart) ya da eksi sayı (süreç öldürüldü) → Hücre Y, sonra C aynen. Kod sayar: üçüncü arızada ya da üst üste iki boş parçada kendisi bitirir (6).
#   2 (DUR) ya da 1 (hata) → çıktı sohbete, yeniden deneme yok.
# Hücre O yalnızca koşu kesin bitince okur. Kopan koşudan sonra önce C.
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
KOK = '/content/drive/MyDrive/YZDeney'; KD = f'{KOK}/kod/s_duvar'; os.makedirs(KD, exist_ok=True); X = '0.11.1'; J0AD = 'jax_0.11.1'
COMMIT = '2d425de842bd5dd30673f8a08fa9d47d55456b16'
DOSYA = {'o6_duvar.py': 'ee6274c5610951e4',
         'o6_jax_e_duvar.py': '215a86635f72a76c',
         'o6_jax_e.py': '4181744559f3414d',
         'o6_jax_e_v11.py': 'b9907bbd15b17ebc',
         'o6_istila.py': 'fdc41fe11365bc2a',
         'kapi_kisa.py': '2c4a106d5f988760',
         'o6_degerC.py': '3e72c2be3898b961',
         'o6_kademe1.py': '1cbec5d3da7f0aa3',
         'kunye_ortak.py': '5772753bcb2cde50',
         'ortam_J.py': 'd282bdc15ec38925',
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
    f = f'{KD}/{ad}'
    if os.path.exists(f) and ozet(open(f, 'rb').read()) == oz: var += 1; continue
    b = indir(ad); assert ozet(b) == oz, f'{ad} özeti'
    open(f, 'wb').write(b)
for ad, oz in DOSYA.items(): assert ozet(open(f'{KD}/{ad}', 'rb').read()) == oz, f'{ad} özeti (Drive)'
print(var, "dosya Drive'da hazırdı,", len(DOSYA) - var, 'indirildi')
os.chdir(KD); print(len(DOSYA), 'dosyanın özetleri doğru:', KD)
os.environ.update(XLA_FLAGS='--xla_gpu_deterministic_ops=true', XLA_PYTHON_CLIENT_PREALLOCATE='false', PYTHONUNBUFFERED='1')
GIRDI = f'{KOK}/sonuclar/es_v3'; JK = f'{KOK}/J_duvar'; GUN = f'{KOK}/gunluk'; TEK = f'{KOK}/tekerlekler'; J0L = f'{TEK}/{J0AD}/liste.json'
JA_ = f'--cikti {JK} --klasor {TEK} --j0ad {J0AD} --kip duvar'; A_ = f'{KOK}/sonuclar/A_duvar'; T2K = f'{KOK}/sonuclar/T2_kopya_s5'   # eski sonuclar/T2_kopya geçersiz: dokunulmaz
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
assert kos('J_duvar', 'J1', f'python ortam_J.py --asama denetle --cikti {JK} --klasor {TEK} --jax {X} --j0ad {J0AD}')[0] == 0, 'J1 KALDI'
assert kos('J_duvar', 'J2', f'python ortam_J.py --asama iz {JA_}')[0] == 0, 'iz yazılamadı'
assert kos('J_duvar', 'J4', f'python ortam_J.py --asama karsilastir {JA_}')[0] == 0, 'İZ DEĞİŞTİ: §24.122 Ek'
print('B tamam')

# ---- Hücre JA (yalnızca 1. oturumda, bir kez): kesik koşu başlar ve kayıt noktasında durur
assert kos('J_duvar', 'kesik_basla', f'python ortam_J.py --asama kesik_basla {JA_}')[0] == 0
print('JA tamam. En erken 2. oturum:', (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=27)).strftime('%d.%m %H:%M'), '(İstanbul saatiyle)')

# ---- Hücre JB (yalnızca 2. oturumda, B'den sonra, bir kez): kesik koşu sürer, J4 GEÇTİ beklenir
assert kos('J_duvar', 'kesik_bitir', f'python ortam_J.py --asama kesik_bitir {JA_}')[0] == 0
k, g = kos('J_duvar', 'J4', f'python ortam_J.py --asama karsilastir {JA_}')
assert k == 0 and 'J4: GEÇTİ' in open(g, encoding='utf-8').read(), 'J4 GEÇTİ değil: ölçüme geçilmez, çıktı sohbete'

# ---- Hücre H (J4 GEÇTİ'den sonra): süre kestirimi. 45 birimi aşıyorsa C başlamaz, kullanıcıya sorulur
k, g = kos('A_duvar', 'hiz', f'python o6_duvar.py --hiz --girdi {GIRDI} --cikti {A_}'); print('çıkış kodu', k, '(0: C başlayabilir; 3: kestirim sınırı aşıyor, çıktı sohbete)')

# ---- Hücre C: iki duvarda kısa ufuk kapısı, sonra karar okumasının koşusu (~27 birim)
KL = f'{GUN}/A_duvar'; son = open(sorted(f'{KL}/{x}' for x in os.listdir(KL) if x.startswith('hiz_'))[-1], encoding='utf-8').read()
BIRIM = float(re.search(r'saat \(~([\d.]+) birim\)', son).group(1)); assert BIRIM <= 45, f'{BIRIM} birim > 45: başlamadan kullanıcıya sorulur'
EK = ''   # yalnızca DUR'dan sonraki tek yinelemede, karar sohbette verildikten sonra: ' --yineleme'
k, g = kos('A_duvar', 'kos', f'python o6_duvar.py --asama kos --girdi {GIRDI} --cikti {A_} --t2kopya {T2K} --j0 {J0L} --jkok {JK} --eklenti {GUN}/J{EK}')
print('çıkış kodu', k, '→', {0: 'bitti: Hücre O', 4: 'olumlu denetim geçmedi: Hücre O', 3: 'bütçe ya da parça doldu: Hücre O', 6: 'teknik son: Hücre O', 5: 'teknik arıza: Hücre Y, sonra bu hücre aynen'}.get(
    k, 'süreç öldürüldü: Hücre Y, sonra bu hücre aynen' if k < 0 or k == 137 else 'DUR ya da hata: çıktı sohbete, yeniden deneme yok'))

# ---- Hücre O: okuma (bütünlük, sınıflar, eğilim, F tablosu). ⚠ Sonuçlar burada açılır; çıktının tamamı sohbete
k, g = kos('A_duvar', 'oku', f'python o6_duvar.py --asama oku --cikti {A_} --t2 {KOK}/sonuclar/T2{EK}'); print('çıkış kodu', k)
if k == 0:   # §24.130 Ek 5 m. 3
    import json
    o = open(g, encoding='utf-8').read(); K_ = f"{A_}/{'karar_2' if 'yineleme' in EK else 'karar'}"
    print('T2 satırı:', o.count('T2 (yavru belleği sıfırlanan'), "(1/64 ve 1/16'nın okunanı kadar olmalı)")
    print('kapı:', {w: x['karar'] for w, x in json.load(open(f'{K_}/kapi_kisa_ufuk.json'))['duvar'].items()}, '(gecti_sinirli varsa raporda yazılır)')
