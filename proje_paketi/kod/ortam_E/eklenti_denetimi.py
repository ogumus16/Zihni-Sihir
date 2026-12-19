"""
Tek CUDA eklentisi denetimi (§24.98 C, §24.99, D-021 m. 1.7 ve Ek; kullanıcı kararları 20 Aralık 2026 01:26 ve 02:05).
Sürüm 1, 20 Aralık 2026. Yardımcı; birincil veri üretmez. HİÇBİR DOSYA BUNU İÇE AKTARMAZ (j3_denetimi düzeni): ortam_J,
kapi_J4, kunye_ortak değişmez, J0 tur 1'in kayıtları ve kod özetleri bozulmaz. Komutla çağrılır.

Neden: J0 `jax_0.11.1` tur 1'de Colab görüntüsünden gelen cuda13 eklentisi (jax-cuda13-plugin / jax-cuda13-pjrt 0.11.1,
J0 dışında, kayan cu13 kütüphaneleriyle) de kuruluydu; etkin eklenti süreçten sürece değişti ve künyeye yazılmadı (§24.97 D,
§24.98, D-021 m. 2). Bu J0'a bağlı her iş yalnızca cuda12 ile koşar (§24.98 B).

--asama kaldir   (Hücre K, ortam_J --asama kur'dan sonra, çalışma zamanı yeniden başlatılmadan önce)
  KALDIR'daki dağıtımlardan kurulu olanları `pip uninstall -y` ile kaldırır; yoksa hiçbir şey yapmaz. Kaldırma öncesi ve
  sonrası liste ekrana (Hücre K'nın günlüğüne). Sonra hâlâ kurulu olan varsa DUR. cu13 kütüphaneleri, cupy, tensorflow_cuda13
  kaldırılmaz (jax yüklemez; D-021 m. 1.7 (b)).
--asama denetle  (Hücre K'da kaldırmadan sonra; Hücre B'de J1'den önce)  --j0 <liste.json> --kayit <yeni json>
  Ayrı bir alt süreçte (yeni yorumlayıcı) jax'ın kendi eklenti keşfi yeniden yapılır ve jax yüklenir. İster:
  1. Keşfedilen eklenti modülleri (jax_plugins ad alanında pkgutil.iter_modules + `jax_plugins` giriş noktaları; jax'ın
     discover_pjrt_plugins'i ile aynı yöntem) içinde İÇE AKTARILABİLEN küme tam olarak {jax_plugins.xla_cuda12}
     (D-021 m. 1.7 (c): dizin varlığına değil keşfe dayanır; pip uninstall'un bıraktığı __init__'siz artık dizin
     keşfedilmez, keşfedilip içe aktarılamayan modül DUR).
  2. Kurulu dağıtımlar arasında cuda12 dışında jax CUDA eklentisi (jax-cuda<N>-plugin / -pjrt) yok.
  3. jax, jaxlib, jax-cuda12-plugin ve jax-cuda12-pjrt sürümü J0'ın X'i (D-021 m. 1.7 (a)).
  4. jax yüklenirken "Jax plugin configuration error" günlüğü yok (tek eklenti).
  5. Arka uç gpu, aygıt sayısı ≥ 1; aygıt türü ve platform_version (CUDA sürümü) kayda. --kucuk (yalnızca sınama): cpu da
     kabul edilir; kayıtta kucuk true.
  6. Oturum kimliği (boot_id) okunabiliyor.
  Betimsel (karar yok): J0 tekerlek listesinde olmayan kurulu jax* ve nvidia-* dağıtımları (`j0_disi`; D-021 m. 1.7 (b)).
  Kayıt (her durumda; üzerine yazılmaz): ZORUNLU alanlar veriden önce yazıldı; geçen kayıtta eksik ya da bilinmeyen (None,
  boş) değer DUR'a çevrilir (A2).
Sonra ne olur (veriden önce, §24.98 C): DUR → Hücre K bir kez yeniden (kaldırma ve denetim), denetim bir kez yeniden; ikinci
  DUR → J ve sonrası durur, karar kullanıcının. Yeni döngü yok. Bütünlük DUR'u karar dalı değildir (§24.80 A, D-015 m. 5).
Okuyucular (okuma_T3 s2, acma_T2 s4, kapi_okuma.py; D-021 Ek m. 1): kapı kaydının oturumunda, kayıttan önceki son eklenti
  kaydı `gecti` olmalı. T1 için colab_tani Hücre T1c aynı kuralı kapi_okuma ile uygular (tani_T1 değişmez).
Çıkış kodu: 0 geçti; 2 DUR.
"""
import argparse, datetime, hashlib, json, os, re, subprocess, sys

SURUM = 1
KALDIR = ('jax-cuda13-plugin', 'jax-cuda13-pjrt')                     # D-021 m. 1.7 (b): J1 pip_freeze'den bilinen adlar
BEKLENEN_EKLENTI = ('jax_plugins.xla_cuda12',)                         # §24.98 B
SURUM_ADLARI = ('jax', 'jaxlib', 'jax-cuda12-plugin', 'jax-cuda12-pjrt')   # hepsi X olmalı (D-021 m. 1.7 (a))
CUDA_DAGITIM = re.compile(r'^jax[-_]cuda(\d+)[-_](plugin|pjrt)$')
HATA_IZI = 'Jax plugin configuration error'
ZORUNLU = ('j0', 'eklentiler', 'surumler', 'backend', 'platform_version', 'device_kind', 'oturum', 'kucuk', 'sonuc',
           'ileti', 'kod', 'utc', 'surum')                              # §24.98 C (+ kucuk, surum)
ZORUNLU_LISTE = ('X', 'dosyalar')                                       # J0 liste.json'dan okunanlar
COCUK_ZAMAN_ASIMI = 900

# Alt süreç: önce jax'ın keşif yöntemi (jax içe aktarılmadan), sonra jax günlük yakalanarak yüklenir. Son satır JSON.
COCUK = r'''
import importlib, importlib.metadata as md, json, logging, os, pkgutil, sys, traceback
def norm(a):
    return a.replace('-', '_').replace('.', '_').lower()
out = {}
d = {}
for x in md.distributions():
    n = x.metadata.get('Name')
    if n:
        d.setdefault(norm(n), x.version)
out['dagitimlar'] = {k: v for k, v in sorted(d.items()) if k.startswith('jax') or k.startswith('nvidia')}
try:
    import jax_plugins
    yollar = [str(p) for p in jax_plugins.__path__]
except ModuleNotFoundError:
    yollar = []
dizin = {}
for p in yollar:
    try:
        dizin[p] = sorted(os.listdir(p))
    except OSError:
        dizin[p] = None
im = sorted(n for _, n, _ in pkgutil.iter_modules(yollar, 'jax_plugins.'))
ep = sorted(e.value for e in md.entry_points(group='jax_plugins'))
out['kesif'] = dict(yollar=yollar, dizinler=dizin, iter_modules=im, entry_points=ep)
kayit = []
class Yakala(logging.Handler):
    def emit(self, r):
        try:
            kayit.append(dict(duzey=r.levelname, ileti=r.getMessage()))
        except Exception:
            kayit.append(dict(duzey=r.levelname, ileti=str(r.msg)))
lg = logging.getLogger('jax._src.xla_bridge'); lg.addHandler(Yakala())
try:
    import jax
    dv = jax.devices()
    out['backend'] = jax.default_backend()
    out['device_count'] = len(dv)
    out['device_kind'] = getattr(dv[0], 'device_kind', None) if dv else None
    pv = None
    try:
        pv = dv[0].client.platform_version
    except Exception:
        try:
            from jax.extend import backend as _b
            pv = _b.get_backend().platform_version
        except Exception:
            pv = None
    out['platform_version'] = pv
except Exception:
    out['hata'] = traceback.format_exc()[-2000:]
ice = {}
for n in sorted(set(im) | set(ep)):
    try:
        importlib.import_module(n)
        ice[n] = True
    except Exception as e:
        ice[n] = f'{type(e).__name__}: {e}'
out['ice_aktarilan'] = ice
out['gunluk'] = kayit
print('\n' + json.dumps(out, ensure_ascii=False))
'''

_KALDIR_LISTE = r'''
import importlib.metadata as md, json, sys
out = {}
for a in sys.argv[1:]:
    try:
        out[a] = md.version(a)
    except md.PackageNotFoundError:
        pass
print(json.dumps(out))
'''


def ozet(yol):
    with open(yol, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def simdi():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def oturum_kimligi():
    """Linux boot_id; okunamazsa None (ortam_J, kapi_J4, tani_T1 ile aynı tanım)."""
    try:
        with open('/proc/sys/kernel/random/boot_id') as f:
            return f.read().strip() or None
    except OSError:
        return None


def _norm(ad):
    return ad.replace('-', '_').replace('.', '_').lower()


def tekerlek_adi(f):
    """Tekerlek dosya adından (dağıtım adı, sürüm) (PEP 427; ortam_J.tekerlek_adi ile aynı kural, içe aktarılmadan)."""
    p = f[:-len('.whl')].split('-')
    if not f.endswith('.whl') or len(p) not in (5, 6):
        raise ValueError(f'tekerlek adı çözülemedi: {f}')
    return p[0], p[1]


def j0_oku(yol):
    """J0 kaydı: klasör adı, kimlik (liste.json'un SHA-256'sı, ilk 16; ortam_J.j0_kimligi), X, tekerlek adları."""
    if not yol or not os.path.isfile(yol):
        raise ValueError(f'J0 kaydı yok: {yol!r}')
    with open(yol) as f:
        L = json.load(f)
    eksik = [a for a in ZORUNLU_LISTE if a not in L]
    if eksik:
        raise ValueError(f'liste.json: zorunlu alan eksik {eksik}')
    adlar = sorted({_norm(tekerlek_adi(x)[0]) for x in L['dosyalar']})
    return dict(klasor=os.path.basename(os.path.dirname(os.path.abspath(yol))), kimlik=ozet(yol), X=L['X'], tekerlekler=adlar)


def _calistir(argv, env=None, zaman=COCUK_ZAMAN_ASIMI):
    return subprocess.run(argv, capture_output=True, text=True, env=env, timeout=zaman)


def yokla(env=None):
    """COCUK'u yeni bir yorumlayıcıda koşar. Döner: (sözlük, stderr). Çıkış ≠ 0 ya da JSON yoksa sözlükte 'hata'."""
    try:
        r = _calistir([sys.executable, '-c', COCUK], env=env)
    except subprocess.TimeoutExpired:
        return dict(hata=f'alt süreç {COCUK_ZAMAN_ASIMI} s içinde bitmedi'), ''
    son = (r.stdout.strip().splitlines() or [''])[-1]
    try:
        y = json.loads(son)
    except ValueError:
        y = dict(hata=f'alt süreç JSON yazmadı (çıkış {r.returncode}): {r.stdout[-500:]} {r.stderr[-1500:]}')
    if r.returncode != 0 and 'hata' not in y:
        y['hata'] = f'alt süreç çıkış {r.returncode}: {r.stderr[-1500:]}'
    return y, r.stderr


def degerlendir(y, stderr, j0, kucuk, oturum):
    """Kurallar 1–6. Döner: (hatalar, kayıt alanları)."""
    h = []
    ke = y.get('kesif') or {}
    ice = y.get('ice_aktarilan') or {}
    da = y.get('dagitimlar') or {}
    if y.get('hata'):
        h.append(f"jax yüklenemedi ya da yoklama hatası: {str(y['hata'])[-600:]}")
    yuklenebilir = sorted(n for n, v in ice.items() if v is True)
    yuklenemeyen = {n: v for n, v in ice.items() if v is not True}
    if yuklenemeyen:
        h.append(f'keşfedilen ama içe aktarılamayan eklenti modülü {yuklenemeyen} (jax onu yine dener; §24.98, D-021 m. 1.7 (c))')
    if tuple(yuklenebilir) != BEKLENEN_EKLENTI:
        h.append(f'içe aktarılabilen eklenti modülleri {yuklenebilir}, beklenen {list(BEKLENEN_EKLENTI)} (§24.98 B)')
    cuda = {k: v for k, v in da.items() if CUDA_DAGITIM.match(k)}
    yabanci = {k: v for k, v in cuda.items() if CUDA_DAGITIM.match(k).group(1) != '12'}
    if yabanci:
        h.append(f'cuda12 dışında kurulu jax CUDA eklentisi {yabanci} (Hücre K kaldırmadı; §24.98 C)')
    surumler = {a: da.get(_norm(a)) for a in SURUM_ADLARI}
    for a, v in surumler.items():
        if v != j0['X']:
            h.append(f"{a} sürümü {v!r}, J0'ın X'i {j0['X']!r} (D-021 m. 1.7 (a))")
    hatali = [g['ileti'] for g in (y.get('gunluk') or []) if HATA_IZI in str(g.get('ileti'))]
    if hatali or HATA_IZI in (stderr or ''):
        h.append(f'"{HATA_IZI}" günlüğü var: {hatali or "stderr"} (tek eklenti beklenir; §24.98 C)')
    bk = y.get('backend')
    if bk not in (('gpu', 'cpu') if kucuk else ('gpu',)):
        h.append(f"arka uç {bk!r} (beklenen 'gpu'{', sınamada cpu' if kucuk else ''})")
    if not isinstance(y.get('device_count'), int) or y['device_count'] < 1:
        h.append(f"aygıt sayısı {y.get('device_count')!r} (≥ 1 olmalı)")
    for a in ('device_kind', 'platform_version'):
        if not y.get(a):
            h.append(f'{a} bilinmiyor ({y.get(a)!r})')
    if not oturum:
        h.append('oturum kimliği (boot_id) okunamadı: kayıt oturuma bağlanamaz')
    j0_disi = {k: v for k, v in da.items() if k not in j0['tekerlekler']}
    alanlar = dict(eklentiler=yuklenebilir, surumler=surumler, backend=bk, platform_version=y.get('platform_version'),
                   device_kind=y.get('device_kind'), device_count=y.get('device_count'), kesif=ke, ice_aktarilan=ice,
                   kurulu_cuda_eklentileri=cuda, gunluk_hatalari=hatali, j0_disi_betimsel=j0_disi,
                   yoklama_hatasi=y.get('hata'))
    return h, alanlar


def denetle(a, env=None):
    if os.path.exists(a.kayit):
        print(f'DUR: {a.kayit} var (kayıt üzerine yazılmaz)', flush=True)
        return 2
    ot = oturum_kimligi()
    kod = {'eklenti_denetimi.py': ozet(os.path.abspath(__file__))}
    try:
        j0 = j0_oku(a.j0)
    except (ValueError, OSError) as e:
        s = dict(j0=None, eklentiler=None, surumler=None, backend=None, platform_version=None, device_kind=None,
                 sonuc='dur', ileti=f'J0: {e}')
    else:
        y, err = yokla(env)
        h, alanlar = degerlendir(y, err, j0, a.kucuk, ot)
        s = dict(alanlar, j0={k: j0[k] for k in ('klasor', 'kimlik', 'X')}, sonuc='dur' if h else 'gecti',
                 ileti='; '.join(h) if h else 'tek CUDA eklentisi: yalnızca jax_plugins.xla_cuda12, sürümler X, arka uç '
                                                 f"{alanlar['backend']}")
    s.update(oturum=ot, kucuk=bool(a.kucuk), kod=kod, utc=simdi(), surum=SURUM)
    if s['sonuc'] == 'gecti':
        bos = [k for k in ZORUNLU if s.get(k) is None or s.get(k) == '' or s.get(k) == [] or s.get(k) == {}]
        bos += [f'surumler.{k}' for k, v in s['surumler'].items() if not v]
        if bos:
            s.update(sonuc='dur', ileti=f'zorunlu alan bilinmiyor {bos} (A2)')
    d = os.path.dirname(os.path.abspath(a.kayit))
    os.makedirs(d, exist_ok=True)
    with open(a.kayit, 'x') as f:
        json.dump(s, f, ensure_ascii=False, indent=1)
    print(f"eklentiler {s.get('eklentiler')}; sürümler {s.get('surumler')}; arka uç {s.get('backend')}, "
          f"{s.get('device_kind')}, {s.get('platform_version')}; oturum {ot}", flush=True)
    if s.get('j0_disi_betimsel'):
        print(f"J0 dışı jax*/nvidia-* (betimsel): {s['j0_disi_betimsel']}", flush=True)
    print(('EKLENTİ DENETİMİ GEÇTİ: ' if s['sonuc'] == 'gecti' else 'DUR: ') + s['ileti'], flush=True)
    print(f'kayıt: {a.kayit}', flush=True)
    return 0 if s['sonuc'] == 'gecti' else 2


def kurulu(adlar, env=None):
    r = _calistir([sys.executable, '-c', _KALDIR_LISTE] + list(adlar), env=env, zaman=300)
    if r.returncode != 0:
        raise RuntimeError(f'dağıtım listesi okunamadı: {r.stderr[-500:]}')
    return json.loads(r.stdout.strip().splitlines()[-1])


def kaldir(env=None, pip_ek=()):
    once = kurulu(KALDIR, env)
    print(f'kaldırmadan önce kurulu ({", ".join(KALDIR)}): {once or "yok"}', flush=True)
    if once:
        r = _calistir([sys.executable, '-m', 'pip', 'uninstall', '-y'] + list(pip_ek) + sorted(once), env=env, zaman=600)
        print(r.stdout[-2000:], flush=True)
        if r.returncode != 0:
            print(f'DUR: pip uninstall çıkış {r.returncode}: {r.stderr[-1000:]}', flush=True)
            return 2
    sonra = kurulu(KALDIR, env)
    print(f'kaldırılan: {sorted(once) or "yok"}; kaldırmadan sonra kurulu: {sonra or "yok"}', flush=True)
    if sonra:
        print(f'DUR: {sorted(sonra)} hâlâ kurulu (§24.98 C)', flush=True)
        return 2
    return 0


def main(argv=None, env=None, pip_ek=()):
    ap = argparse.ArgumentParser()
    ap.add_argument('--asama', required=True, choices=['kaldir', 'denetle'])
    ap.add_argument('--j0', default=None, help='J0 kaydı (tekerlekler/<J0 klasörü>/liste.json); denetle')
    ap.add_argument('--kayit', default=None, help='denetim kaydının yolu (yeni dosya; üzerine yazılmaz); denetle')
    ap.add_argument('--kucuk', action='store_true', help='yalnızca sınama: cpu arka ucu kabul edilir, kayıtta kucuk')
    a = ap.parse_args(argv)
    if a.asama == 'kaldir':
        return kaldir(env, pip_ek)
    if not a.j0 or not a.kayit:
        print('DUR: denetle --j0 ve --kayit ister', flush=True)
        return 2
    return denetle(a, env)


if __name__ == '__main__':
    sys.exit(main())
