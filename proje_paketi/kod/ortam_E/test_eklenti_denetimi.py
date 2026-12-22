"""eklenti_denetimi.py sürüm 1 sınamaları (§24.98 C, D-021 m. 1.7; bulut CPU; sonuçlar veri değildir).
python3 test_eklenti_denetimi.py

Gerçek düzen (A1): eklentiler gerçek jax-cuda12/13 tekerleklerinin dizin düzeniyle (jax_plugins/xla_cudaN/__init__.py ve
`jax_plugins` giriş noktası; jax_cudaN_plugin paketi) kurulmuş küçük tekerleklerdir; gerçek pip ile, gerçek bir sanal ortama
(--system-site-packages; jax ve jaxlib sistemdeki gerçek kurulum) kurulur ve kaldırılır. Denetim o ortamın yorumlayıcısıyla
koşar; jax'ın keşfi ve günlüğü gerçektir. CPU'da arka uç cpu olduğundan geçen durumlar --kucuk ile (yalnızca sınama); gpu
yolu (--kucuk'suz geçen ve A2) gerçek alt süreç çıktısının yalnızca arka uç alanları değiştirilerek sınanır.
Her denetim hem durdurduğu hem geçtiği durumla sınanır (§24.80 A1)."""
import base64, hashlib, io, json, os, shutil, subprocess, sys, tempfile, zipfile
import contextlib

BURA = os.path.dirname(os.path.abspath(__file__))
import eklenti_denetimi as E

SONUC = []


def chk(ad, kosul, bilgi=''):
    SONUC.append(bool(kosul)); print(f'[{"GEÇTİ" if kosul else "KALDI"}] {ad} {bilgi}', flush=True)


def tekerlek(dizin, dagitim, surum, dosyalar, giris=None):
    """Gerçek tekerlek biçimi (PEP 427): dosyalar + dist-info (METADATA, WHEEL, entry_points.txt, RECORD)."""
    ad = dagitim.replace('-', '_'); di = f'{ad}-{surum}.dist-info'
    icerik = dict(dosyalar)
    icerik[f'{di}/METADATA'] = f'Metadata-Version: 2.1\nName: {dagitim}\nVersion: {surum}\n'
    icerik[f'{di}/WHEEL'] = 'Wheel-Version: 1.0\nGenerator: sinama\nRoot-Is-Purelib: true\nTag: py3-none-any\n'
    if giris:
        icerik[f'{di}/entry_points.txt'] = '[jax_plugins]\n' + ''.join(f'{k} = {v}\n' for k, v in giris.items())
    rec = []
    for y, m in icerik.items():
        b = m.encode()
        rec.append(f"{y},sha256={base64.urlsafe_b64encode(hashlib.sha256(b).digest()).rstrip(b'=').decode()},{len(b)}")
    rec.append(f'{di}/RECORD,,')
    icerik[f'{di}/RECORD'] = '\n'.join(rec) + '\n'
    yol = os.path.join(dizin, f'{ad}-{surum}-py3-none-any.whl')
    with zipfile.ZipFile(yol, 'w') as z:
        for y, m in icerik.items():
            z.writestr(y, m)
    return yol


def eklenti_tekerlekleri(dizin, n, surum, ilklendir='pass'):
    """jax-cudaN-pjrt (jax_plugins/xla_cudaN + giriş noktası) ve jax-cudaN-plugin (jax_cudaN_plugin paketi)."""
    pj = tekerlek(dizin, f'jax-cuda{n}-pjrt', surum,
                  {f'jax_plugins/xla_cuda{n}/__init__.py': f'def initialize():\n    {ilklendir}\n',
                   f'jax_plugins/xla_cuda{n}/version.py': f'__version__ = "{surum}"\n'},
                  giris={f'xla_cuda{n}': f'jax_plugins.xla_cuda{n}'})
    pl = tekerlek(dizin, f'jax-cuda{n}-plugin', surum, {f'jax_cuda{n}_plugin/__init__.py': '',
                                                        f'jax_cuda{n}_plugin/version.py': f'__version__ = "{surum}"\n'})
    return pj, pl


tmp = tempfile.mkdtemp()
try:
    import jax as _jax, jaxlib as _jl
    X = _jax.__version__
    chk('0a jax ve jaxlib aynı sürüm (sınama ortamı)', _jl.__version__ == X, f'{X} / {_jl.__version__}')
    V = os.path.join(tmp, 'V')
    r = subprocess.run([sys.executable, '-m', 'venv', '--system-site-packages', V], capture_output=True, text=True)
    VP = os.path.join(V, 'bin', 'python')
    chk('0b sanal ortam (--system-site-packages) kuruldu', r.returncode == 0 and os.path.exists(VP), r.stderr[-300:])
    ENV = {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'VIRTUAL_ENV')}
    W = os.path.join(tmp, 'w'); os.makedirs(W)

    def pip(*x):
        return subprocess.run([VP, '-m', 'pip', '--disable-pip-version-check', *x], capture_output=True, text=True, env=ENV)

    def kur(*y):
        return pip('install', '--no-index', '--no-deps', '--force-reinstall', *y)

    def koş(argv):
        return subprocess.run([VP, os.path.join(BURA, 'eklenti_denetimi.py')] + argv, capture_output=True, text=True,
                              env=ENV, cwd=tmp)

    # J0 kaydı (gerçek biçim: ortam_J liste.json'un okunan alanları; tekerlek adları gerçek J0'dakiler)
    J0D = os.path.join(tmp, 'tekerlekler', f'jax_{X}'); os.makedirs(J0D)
    dosyalar = {f'jax-{X}-py3-none-any.whl': 'x', f'jaxlib-{X}-cp313-cp313-manylinux_2_27_x86_64.whl': 'x',
                f'jax_cuda12_plugin-{X}-cp313-cp313-manylinux_2_27_x86_64.whl': 'x',
                f'jax_cuda12_pjrt-{X}-py3-none-manylinux_2_27_x86_64.whl': 'x',
                'nvidia_cublas_cu12-12.9.1.4-py3-none-manylinux_2_27_x86_64.whl': 'x'}
    L = os.path.join(J0D, 'liste.json')
    json.dump(dict(X=X, python='3.13', utc='2026-12-16T13:53:16+00:00', dosyalar=dosyalar, yeniden=False, onceki_j0=None,
                   surum=5), open(L, 'w'))
    sayac = [0]

    def denetle(*ek, j0=L):
        sayac[0] += 1; k = os.path.join(tmp, 'GUN', 'J', f'eklenti_{sayac[0]:03d}.json')
        r = koş(['--asama', 'denetle', '--j0', j0, '--kayit', k] + list(ek))
        return r.returncode, r.stdout + r.stderr, (json.load(open(k)) if os.path.exists(k) else None)

    p12 = eklenti_tekerlekleri(W, 12, X)
    r = kur(*p12)
    chk('0c cuda12 tekerlekleri gerçek pip ile kuruldu', r.returncode == 0, r.stderr[-300:])

    # 1. geçen durum: yalnızca cuda12 (gerçek keşif, gerçek jax; cpu arka ucu --kucuk ile)
    k, o, s = denetle('--kucuk')
    chk('1a yalnızca xla_cuda12 → GEÇTİ (--kucuk, cpu)', k == 0 and s['sonuc'] == 'gecti'
        and s['eklentiler'] == ['jax_plugins.xla_cuda12'], o[-400:])
    chk('1b kayıtta zorunlu alanların hepsi, J0 kimliği, oturum, kod özeti', all(a in s for a in E.ZORUNLU)
        and s['j0']['kimlik'] == E.ozet(L) and s['j0']['X'] == X and s['oturum'] == E.oturum_kimligi()
        and s['kod']['eklenti_denetimi.py'] == E.ozet(os.path.join(BURA, 'eklenti_denetimi.py')) and s['kucuk'] is True)
    chk('1c dört sürüm X (jax, jaxlib, jax-cuda12-plugin, jax-cuda12-pjrt; D-021 m. 1.7 (a))',
        s['surumler'] == {a: X for a in E.SURUM_ADLARI}, str(s['surumler']))
    chk('1d keşif jax yöntemiyle (iter_modules ve giriş noktası ikisi de xla_cuda12)',
        s['kesif']['iter_modules'] == ['jax_plugins.xla_cuda12'] and s['kesif']['entry_points'] == ['jax_plugins.xla_cuda12'])
    k, o, s = denetle()
    chk('1e --kucuk olmadan cpu arka ucu → DUR', k == 2 and s['sonuc'] == 'dur' and "arka uç 'cpu'" in s['ileti'], o[-300:])

    # 2. iki eklenti (Colab görüntüsünün durumu): cuda13 de kurulu; cuda13'ün ilklendirmesi hata verir (kaydolamayan)
    p13 = eklenti_tekerlekleri(W, 13, X, ilklendir="raise RuntimeError('ALREADY_EXISTS: PJRT_Api already exists')")
    r = kur(*p13)
    chk('2a cuda13 tekerlekleri gerçek pip ile kuruldu (aynı jax_plugins ad alanına)', r.returncode == 0
        and os.path.isdir(os.path.join(V, 'lib', f'python{sys.version_info[0]}.{sys.version_info[1]}', 'site-packages',
                                       'jax_plugins', 'xla_cuda13')), r.stderr[-300:])
    k, o, s = denetle('--kucuk')
    chk('2b iki eklenti → DUR (içe aktarılabilen iki modül; cuda12 dışında dağıtım)', k == 2
        and 'jax_plugins.xla_cuda13' in s['eklentiler'] and 'cuda12 dışında kurulu' in s['ileti'], s['ileti'][:300])
    chk('2c jax\'ın gerçek "Jax plugin configuration error" günlüğü yakalandı ve DUR iletisinde',
        s['gunluk_hatalari'] and E.HATA_IZI in s['ileti'], str(s['gunluk_hatalari'])[:200])

    # 3. kaldır (Hücre K), gerçek pip uninstall; görüntüde RECORD dışı bir dosya artık dizin bırakır (D-021 m. 1.7 (d))
    sp = os.path.dirname(os.path.dirname(subprocess.run([VP, '-c', 'import jax_plugins.xla_cuda13 as m; print(m.__file__)'],
                                                        capture_output=True, text=True, env=ENV).stdout.strip()))
    artik = os.path.join(sp, 'xla_cuda13', '__pycache__', '__init__.cpython-311.pyc')
    os.makedirs(os.path.dirname(artik), exist_ok=True); open(artik, 'wb').write(b'\x00' * 16)   # başka yorumlayıcının izi
    r = koş(['--asama', 'kaldir'])
    chk('3a kaldir: iki cuda13 dağıtımı kaldırıldı, listeler günlükte, çıkış 0', r.returncode == 0
        and "kaldırılan: ['jax-cuda13-pjrt', 'jax-cuda13-plugin']" in r.stdout and 'sonra kurulu: yok' in r.stdout, r.stdout[-400:])
    chk('3b pip uninstall artık dizini bıraktı (jax_plugins/xla_cuda13, __init__.py yok)',
        os.path.isdir(os.path.join(sp, 'xla_cuda13')) and not os.path.exists(os.path.join(sp, 'xla_cuda13', '__init__.py')))
    k, o, s = denetle('--kucuk')
    chk('3c artık dizin keşfedilmez → GEÇTİ (denetim dizine değil keşfe dayanır; D-021 m. 1.7 (c), (d))', k == 0
        and s['eklentiler'] == ['jax_plugins.xla_cuda12'] and 'xla_cuda13' in json.dumps(s['kesif']['dizinler']), o[-300:])
    r = koş(['--asama', 'kaldir'])
    chk('3d kaldırılacak yoksa hiçbir şey yapılmaz, çıkış 0', r.returncode == 0 and 'kaldırılan: yok' in r.stdout)

    # 4. yalnızca cuda13 (cuda12 yok)
    shutil.rmtree(os.path.join(sp, 'xla_cuda13'))
    kur(*eklenti_tekerlekleri(W, 13, X)); pip('uninstall', '-y', 'jax-cuda12-pjrt', 'jax-cuda12-plugin')
    k, o, s = denetle('--kucuk')
    chk('4 yalnızca cuda13 → DUR', k == 2 and s['eklentiler'] == ['jax_plugins.xla_cuda13'] and 'jax-cuda12-pjrt' in s['ileti'],
        s['ileti'][:300])
    pip('uninstall', '-y', 'jax-cuda13-pjrt', 'jax-cuda13-plugin'); kur(*p12)

    # 5. sürüm ≠ X (D-021 m. 1.7 (a)): pjrt ve plugin ayrı ayrı
    for dag, i in (('jax-cuda12-pjrt', 0), ('jax-cuda12-plugin', 1)):
        os.makedirs(os.path.join(W, dag), exist_ok=True)
        kur(eklenti_tekerlekleri(os.path.join(W, dag), 12, '0.0.1')[i])
        k, o, s = denetle('--kucuk')
        chk(f'5 {dag} sürümü 0.0.1 → DUR', k == 2 and f"{dag} sürümü '0.0.1'" in s['ileti'], s['ileti'][:200])
        kur(p12[i])
    k, o, s = denetle('--kucuk')
    chk('5c sürümler geri → GEÇTİ', k == 0, s['ileti'][:200])

    # 6. yarım kaldırma: giriş noktası duruyor, modül yok (jax "does not exist" günlüğü; keşfedilip içe aktarılamayan)
    yarim = tekerlek(W, 'jax-cuda13-pjrt', X, {'jax_cuda13_bos/__init__.py': ''}, giris={'xla_cuda13': 'jax_plugins.xla_cuda13'})
    kur(yarim)
    k, o, s = denetle('--kucuk')
    chk('6 giriş noktası var, modül yok → DUR (içe aktarılamayan modül, jax günlüğü)', k == 2
        and 'içe aktarılamayan' in s['ileti'] and E.HATA_IZI in s['ileti'], s['ileti'][:300])
    pip('uninstall', '-y', 'jax-cuda13-pjrt')

    # 7. kayıt ve J0 denetimleri
    k, o, s = denetle('--kucuk')
    chk('7a temiz ortam yeniden GEÇTİ', k == 0)
    var = os.path.join(tmp, 'GUN', 'J', 'eklenti_001.json'); once = open(var).read()
    r = koş(['--asama', 'denetle', '--j0', L, '--kayit', var, '--kucuk'])
    chk('7b kayıt üzerine yazılmaz → DUR, dosya değişmedi', r.returncode == 2 and 'üzerine yazılmaz' in r.stdout
        and open(var).read() == once)
    k, o, s = denetle('--kucuk', j0=os.path.join(tmp, 'yok', 'liste.json'))
    chk('7c J0 kaydı yok → DUR (kayıt yazılır)', k == 2 and s['sonuc'] == 'dur' and 'J0 kaydı yok' in s['ileti'])
    L2 = os.path.join(tmp, 'eksik', 'liste.json'); os.makedirs(os.path.dirname(L2)); json.dump(dict(X=X), open(L2, 'w'))
    k, o, s = denetle('--kucuk', j0=L2)
    chk('7d liste.json zorunlu alan eksik → DUR', k == 2 and 'dosyalar' in s['ileti'])
    L3 = os.path.join(tmp, 'baska', 'liste.json'); os.makedirs(os.path.dirname(L3))
    json.dump(dict(json.load(open(L)), X='9.9.9'), open(L3, 'w'))
    k, o, s = denetle('--kucuk', j0=L3)
    chk("7e X ≠ kurulu sürümler → DUR (dört ad)", k == 2 and all(f'{a} sürümü' in s['ileti'] for a in E.SURUM_ADLARI))
    r = koş(['--asama', 'denetle', '--j0', L])
    chk('7f denetle --kayit olmadan → DUR', r.returncode == 2 and '--kayit' in r.stdout)

    # 8. gpu yolu (--kucuk'suz): gerçek alt süreç çıktısı, yalnızca arka uç alanları gpu değerleriyle (A1, A2)
    y, err = E.yokla(dict(ENV, PYTHONPATH=sp.rsplit(os.sep, 1)[0]))
    j0 = E.j0_oku(L)
    def gpu(**ek):
        return dict(y, backend='gpu', device_count=1, device_kind='Tesla T4', platform_version='cuda 12090', **ek)
    h, al = E.degerlendir(gpu(), err, j0, False, 'ot-1')
    chk('8a gpu, T4, platform_version → kural geçer', not h, str(h))
    h, al = E.degerlendir(gpu(), err, j0, False, None)
    chk('8b oturum kimliği yok → DUR', any('boot_id' in x for x in h))
    for alan, deger in (('platform_version', None), ('device_kind', ''), ('device_count', 0)):
        h, al = E.degerlendir(dict(gpu(), **{alan: deger}), err, j0, False, 'ot-1')
        chk(f'8c {alan} bilinmiyor ({deger!r}) → DUR (A2)', bool(h), str(h)[:150])
    h, al = E.degerlendir(dict(gpu(), hata='Traceback ...'), err, j0, False, 'ot-1')
    chk('8d jax yüklenemedi → DUR', any('yüklenemedi' in x for x in h))
    h, al = E.degerlendir(gpu(), err + '\nWARNING ... Jax plugin configuration error: x', j0, False, 'ot-1')
    chk('8e stderr\'de eklenti hatası → DUR', any(E.HATA_IZI in x for x in h))
    eski = E.yokla, E.oturum_kimligi
    try:
        E.yokla = lambda env=None: (gpu(), err); E.oturum_kimligi = lambda: 'ot-gpu'
        class A_: pass
        a_ = A_(); a_.j0 = L; a_.kucuk = False; a_.kayit = os.path.join(tmp, 'GUN', 'J', 'eklenti_gpu.json')
        with contextlib.redirect_stdout(io.StringIO()):
            kg = E.denetle(a_)
        sg = json.load(open(a_.kayit))
        E.yokla = lambda env=None: (dict(gpu(), platform_version=''), err)
        a_.kayit = os.path.join(tmp, 'GUN', 'J', 'eklenti_gpu2.json')
        with contextlib.redirect_stdout(io.StringIO()):
            kg2 = E.denetle(a_)
        sg2 = json.load(open(a_.kayit))
    finally:
        E.yokla, E.oturum_kimligi = eski
    chk('8f --kucuk\'suz gpu kaydı GEÇTİ, kucuk false, oturum', kg == 0 and sg['sonuc'] == 'gecti' and sg['kucuk'] is False
        and sg['oturum'] == 'ot-gpu' and sg['device_kind'] == 'Tesla T4')
    chk('8g J0 dışı jax*/nvidia-* betimsel (J0\'da olmayan; kurulu J0 adları listede yok)',
        'jax' not in sg['j0_disi_betimsel'] and 'jax_cuda12_pjrt' not in sg['j0_disi_betimsel'])
    chk('8h boş platform_version → kayıt DUR', kg2 == 2 and sg2['sonuc'] == 'dur')

    # 9. bağımsızlık: hiçbir üretim dosyası eklenti_denetimi'ni içe aktarmaz (test_*.py dışarıda: test_kapi_okuma.py gerçek
    # üreticiyi çağırır; D-022 m. 4, §24.102 C); eklenti_denetimi proje dosyası içe aktarmaz
    ice = [f for f in os.listdir(BURA) if f.endswith('.py') and f != 'eklenti_denetimi.py' and not f.startswith('test_')
           and ('import eklenti_denetimi' in open(os.path.join(BURA, f), encoding='utf-8').read()
                or 'from eklenti_denetimi' in open(os.path.join(BURA, f), encoding='utf-8').read())]
    proje = {f[:-3] for f in os.listdir(BURA) if f.endswith('.py')}
    import ast
    agac = ast.parse(open(os.path.join(BURA, 'eklenti_denetimi.py'), encoding='utf-8').read())
    alinan = {n.name.split('.')[0] for x in ast.walk(agac) if isinstance(x, ast.Import) for n in x.names} | \
             {x.module.split('.')[0] for x in ast.walk(agac) if isinstance(x, ast.ImportFrom) and x.module}
    chk('9 hiçbir üretim dosyası onu içe aktarmaz; o da proje dosyası içe aktarmaz', not ice and not (alinan & proje), f'{ice} {alinan & proje}')
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f'\n{sum(SONUC)}/{len(SONUC)} geçti')
sys.exit(0 if all(SONUC) else 1)
