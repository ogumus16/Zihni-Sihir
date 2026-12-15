"""
Ortam sınaması J (§24.78 A4; ekler D-015 m. 4, m. 10.4; sınırlar §24.81 C; kod §24.84 F). Sürüm 1, 14 Aralık 2026.
Yardımcı; birincil veri üretmez. Bütün yollar SENTETİK genomlarla ve küçük gölette koşar (A0B0 ya da tanı verisi okunmaz).

  --asama tekerlek  J0: Colab'ın o günkü jax sürümü X için tekerlekler Drive'a indirilir (`pip download "jax[cuda12]==X"`),
                    liste.json'a dosya başına SHA-256 ve Python sürümü yazılır. Klasör varsa durur (üzerine yazılmaz).
  --asama kur       Kurulum yalnızca bu klasörden (`pip install --no-index --find-links`); önce liste.json özetleri denetlenir.
  --asama denetle   J1: jax, jaxlib, CUDA eklentisi sürümleri X; tekerlek özetleri liste.json ile aynı; kart T4; XLA_FLAGS
                    deterministik. Künyeye ayrıca pip freeze, nvidia-smi (sürücü ve CUDA), Python, NumPy, matmul.
                    j1_<UTC>.json yazılır; uyuşmazlıkta 2.
  --asama iz        J2: referans izi. Yollar (her biri son durumun/çıktının SHA-256'sı):
                      e11_paylas, e11_kopya  : sürüm 11 ekoloji, üreme açık ('paylas' ic_gurultu 'sabit' ile; 'kopya');
                      es_adimi               : o6_degerC.es_kos, iki kuşak (Adam dahil), küçük nüfus;
                      istila_kopya           : o6_istila.py sürüm 4 --kucuk --nakil kopya (çatal ve nakil);
                      t1_yolu                : tani_T1.py sürüm 2 --kucuk ölçüm yolu (üç kip);
                      t3_yolu                : tani_T3.py --kucuk ölçüm yolu (iki kol);
                      v10_standart           : sürüm 10 standart sınama yolu (olcum_A0B0_T4.py'nin yolu: dc.oe = sürüm 10).
                    iz_<UTC>.json yazılır. Ek: test_o6_e11.py hücrede ayrıca koşulur (colab_J.py).
  --asama kesik_basla / kesik_bitir   J3'ün sürdürme sınaması: istila yolu --en_cok_denge 1 ile kesilir, başka oturumda
                    sürdürülür; kesik_bitir son çıktının özetini iz_kesik_<UTC>.json'a yazar.
  --asama karsilastir  J3/J4: bütün iz dosyaları ve kesik izi yol yol aynı mı; oturum zamanları (aynı gün, ≥ 24 saat,
                    ≥ 72 saat) tamam mı; J1 künyelerinde sürücü değişti mi (kayda geçer, sorun sayılmaz). Fark varsa 2.
Ekrana yalnızca sürümler, özetler ve geçti/kaldı yazılır.
"""
import argparse, datetime, glob, hashlib, io, json, os, platform as _platform, shutil, subprocess, sys, tempfile
import contextlib
import numpy as np

SURUM = 1
KOD = ('o6_jax_e.py', 'o6_jax_e_v10.py', 'o6_degerC.py', 'o6_kademe1.py', 'kunye_ortak.py', 'o6_istila.py', 'tani_T1.py',
       'tani_T3.py', 'ortam_J.py')
KART = 'Tesla T4'
DET_BAYRAK = '--xla_gpu_deterministic_ops=true'
YOLLAR = ('e11_paylas', 'e11_kopya', 'es_adimi', 'istila_kopya', 't1_yolu', 't3_yolu', 'v10_standart')
ZAMAN_ESIKLERI_SAAT = (24, 72)                                          # §24.78 J3
EN_COK_ARDISIK_DENEME = 3                                               # §24.81 C (i)
_BURA = os.path.dirname(os.path.abspath(__file__))


class Dur(Exception):
    pass


def simdi():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def utc_ad():
    return simdi().replace(':', '').replace('+0000', 'Z')


def sha(yol):
    h = hashlib.sha256()
    with open(yol, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def kod_ozetleri():
    return {f: sha(os.path.join(_BURA, f))[:16] for f in KOD if os.path.exists(os.path.join(_BURA, f))}


def durum_ozeti(s):
    """Durum sözlüğünün (dizi) anahtar sırasıyla bayt özeti."""
    h = hashlib.sha256()
    for k in sorted(s):
        a = np.ascontiguousarray(np.asarray(s[k]))
        h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def json_ozeti(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=float).encode()).hexdigest()


# ------------------------------------------------------------------ J0 ve kurulum
def tekerlek(a):
    import jax
    X = a.jax or jax.__version__
    hedef = os.path.join(a.klasor, f'jax_{X}')
    if os.path.exists(hedef):
        raise Dur(f'{hedef} var: J0 bir kez yapılır, üzerine yazılmaz')
    os.makedirs(hedef)
    r = subprocess.run([sys.executable, '-m', 'pip', 'download', f'jax[cuda12]=={X}', '-d', hedef], capture_output=True, text=True)
    if r.returncode != 0:
        raise Dur(f'pip download başarısız: {r.stderr[-500:]}')
    liste = {f: sha(os.path.join(hedef, f)) for f in sorted(os.listdir(hedef))}
    with open(os.path.join(hedef, 'liste.json'), 'w') as f:
        json.dump(dict(X=X, python=_platform.python_version(), utc=simdi(), dosyalar=liste), f, indent=1)
    print(f'J0: {len(liste)} tekerlek, jax {X}, Python {_platform.python_version()} -> {hedef}')
    return 0


def liste_denetimi(hedef):
    yol = os.path.join(hedef, 'liste.json')
    if not os.path.exists(yol):
        raise Dur(f'liste.json yok: {hedef}')
    L = json.load(open(yol))
    for k in ('X', 'python', 'dosyalar'):
        if k not in L:
            raise Dur(f'liste.json alanı eksik: {k}')
    var_ = sorted(f for f in os.listdir(hedef) if f != 'liste.json')
    if var_ != sorted(L['dosyalar']):
        raise Dur(f'tekerlek kümesi liste.json ile aynı değil: fazla {sorted(set(var_) - set(L["dosyalar"]))}, '
                  f'eksik {sorted(set(L["dosyalar"]) - set(var_))}')
    bozuk = [f for f, h in L['dosyalar'].items() if sha(os.path.join(hedef, f)) != h]
    if bozuk:
        raise Dur(f'tekerlek özeti farklı: {bozuk}')
    return L


def kur(a):
    hedef = os.path.join(a.klasor, f'jax_{a.jax}')
    L = liste_denetimi(hedef)
    if L['python'].rsplit('.', 1)[0] != _platform.python_version().rsplit('.', 1)[0]:
        raise Dur(f"Python {_platform.python_version()} ≠ J0'ın {L['python']} (tekerlekler kurulmaz; güvenli yön)")
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--find-links', hedef, f'jax[cuda12]=={a.jax}'],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise Dur(f'kurulum başarısız: {r.stderr[-500:]}')
    print(f'kuruldu: jax {a.jax} ({len(L["dosyalar"])} tekerlek, özetler aynı). Çalışma zamanını yeniden başlatın, sonra J1.')
    return 0


# ------------------------------------------------------------------ J1
def j1_kunye(a):
    import jax, kunye_ortak as ko
    o = ko.ortam()
    try:
        smi = subprocess.run(['nvidia-smi', '--query-gpu=driver_version,name', '--format=csv,noheader'],
                             capture_output=True, text=True).stdout.strip()
        cuda = subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout
        cuda = next((x.split('CUDA Version:')[1].split()[0] for x in cuda.splitlines() if 'CUDA Version' in x), None)
    except FileNotFoundError:
        smi, cuda = None, None
    freeze = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout.splitlines()
    return dict(ortam=o, surucu=smi, cuda=cuda, pip_freeze=freeze, kod=kod_ozetleri(), utc=simdi(), surum=SURUM)


def denetle(a):
    k = j1_kunye(a); o = k['ortam']; h = []
    if not a.kucuk:
        if o['jax'] != a.jax:
            h.append(f"jax {o['jax']} ≠ X {a.jax}")
        if o['jaxlib'] != a.jax:
            h.append(f"jaxlib {o['jaxlib']} ≠ X {a.jax}")
        if not o['cuda_eklentisi'] or not o['cuda_eklentisi'].endswith(' ' + a.jax):
            h.append(f"CUDA eklentisi {o['cuda_eklentisi']!r} (X {a.jax} değil)")
        if o['platform'] != 'gpu' or o['kart'] != KART:
            h.append(f"kart {o['kart']!r} / {o['platform']!r} (beklenen {KART!r} / 'gpu')")
        if DET_BAYRAK not in str(o['xla_flags']).split():
            h.append(f"XLA_FLAGS {o['xla_flags']!r}")
        try:
            liste_denetimi(os.path.join(a.klasor, f'jax_{a.jax}'))
        except Dur as e:
            h.append(str(e))
    k['hatalar'] = h; k['gecti'] = not h
    os.makedirs(a.cikti, exist_ok=True)
    with open(os.path.join(a.cikti, f'j1_{utc_ad()}.json'), 'w') as f:
        json.dump(k, f, ensure_ascii=False, indent=1)
    print(f"J1: jax {o['jax']}, jaxlib {o['jaxlib']}, eklenti {o['cuda_eklentisi']}, kart {o['kart']}, sürücü {k['surucu']}, "
          f"CUDA {k['cuda']}, NumPy {o['numpy']}, Python {o['python']}, matmul {o['matmul_hassasiyeti']}")
    print('J1 ' + ('GEÇTİ' if not h else 'KALDI: ' + '; '.join(h)))
    return 0 if not h else 2


# ------------------------------------------------------------------ J2: referans izi (sentetik genomlar)
def _sessiz(fn, *x, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*x, **kw)


def _genomlar(dc, lam=4.0):
    q = dc.params(lam, True); D = dc.duzen(q)
    return q, D, dc.ema(q, D, 0.5, 0.01, 20, -1, 1).astype(np.float32), dc.kinezis(q, D, -4, -1, 1).astype(np.float32)


def _gir(tmp, Gb, Gn):
    g = os.path.join(tmp, 'es'); os.makedirs(g, exist_ok=True)
    with open(os.path.join(g, 'df_lam4.json'), 'w') as f:
        json.dump(dict(G_bellekli_genom=Gb.tolist(), G_belleksiz_genom=Gn.tolist(), G_ozgun_bellekli_genom=Gb.tolist()), f)
    return g


def _istila_ozeti(klasor):
    out = {}
    for f in sorted(glob.glob(os.path.join(klasor, 'istila_*.json'))):
        d = json.load(open(f))
        for k in ('baslama_utc', 'surdurme', 'argv'):
            d['kosul'].pop(k, None)
        out[os.path.basename(f)] = json_ozeti(d)
    if not out:
        raise Dur(f'istila çıktısı yok: {klasor}')
    return json_ozeti(out)


ISTILA_ARGV = ['--asama', 'kos', '--nakil', 'kopya', '--kucuk', '--lambdalar', '4', '--E', '2']


def izler(tmp):
    import o6_jax_e as oe, o6_degerC as dc, o6_jax_e_v10 as o10
    import o6_istila as I, tani_T1 as T1, tani_T3 as T3
    K0 = (dc.KISA, dc.TAM, dc.N_KLON); ES0 = dict(dc.ES)
    out = {}
    try:
        q, D, Gb, Gn = _genomlar(dc)
        for yd, ig in (('paylas', 'sabit'), ('kopya', None)):
            p = dict(q, condition='0', mut_sd=0.0, ic_gurultu=ig, yavru_durum=yd, say_duzelt=False, benzetim_sifirla=None)
            G = np.concatenate([np.repeat(Gb[None], 40, 0), np.repeat(Gn[None], 40, 0)])
            s = oe.init_state(p, 901, G_init=G, pos_init=oe.test_pos(p, 901, 80), src_init=oe.test_src(p))
            s, _ = oe.cached_engine(p)['chunk'](s, 300)
            out[f'e11_{yd}'] = durum_ozeti(s)
        dc.KISA, dc.TAM, dc.N_KLON = 60, 120, 30; dc.ES.update(pop=8, kusak=2, tam_aralik=2)
        idx = D['serbest']['bellekli']
        r = dc.es_kos(q, D, 'bellekli', np.asarray(Gb, np.float64)[idx], 902)
        out['es_adimi'] = json_ozeti(r)
        dc.KISA, dc.TAM, dc.N_KLON = K0; dc.ES.clear(); dc.ES.update(ES0)
        gir = _gir(tmp, Gb, Gn)
        I._F.clear(); _sessiz(I.main, ISTILA_ARGV + ['--girdi', gir, '--cikti', os.path.join(tmp, 'istila')])
        out['istila_kopya'] = _istila_ozeti(os.path.join(tmp, 'istila'))
        _sessiz(T1.main, ['--asama', 'olc', '--girdi', gir, '--cikti', os.path.join(tmp, 't1'), '--kucuk'])
        t1 = json.load(open(os.path.join(tmp, 't1', 't1_lam4.json')))
        out['t1_yolu'] = json_ozeti({k: t1[k] for k in T1.KIPLER})
        dc.KISA, dc.TAM, dc.N_KLON = K0
        _sessiz(T3.main, ['--asama', 'olc', '--girdi', gir, '--cikti', os.path.join(tmp, 't3'), '--kucuk'])
        out['t3_yolu'] = json_ozeti(json.load(open(os.path.join(tmp, 't3', 't3_lam4.json')))['kollar'])
        eski = dc.oe; dc.oe = o10; dc._FN.clear(); dc.KISA, dc.TAM, dc.N_KLON = 60, 120, 30
        try:
            out['v10_standart'] = json_ozeti({k: dc.tam_kazanc(dc.params(4.0, True), G, dc.BAG_TOHUM).tolist()
                                             for k, G in (('bellekli', Gb), ('belleksiz', Gn))})
        finally:
            dc.oe = eski; dc._FN.clear()
    finally:
        dc.KISA, dc.TAM, dc.N_KLON = K0; dc.ES.clear(); dc.ES.update(ES0)
    if sorted(out) != sorted(YOLLAR):
        raise Dur(f'iz yolları eksik: {sorted(set(YOLLAR) - set(out))}')
    return out


def iz(a):
    import kunye_ortak as ko
    o = ko.ortam(); tmp = tempfile.mkdtemp()
    try:
        z = izler(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(a.cikti, exist_ok=True)
    with open(os.path.join(a.cikti, f'iz_{utc_ad()}.json'), 'w') as f:
        json.dump(dict(iz=z, ortam=o, kod=kod_ozetleri(), utc=simdi(), surum=SURUM), f, ensure_ascii=False, indent=1)
    for k in YOLLAR:
        print(f'J2 {k}: {z[k][:16]}')
    return 0


def kesik_basla(a):
    import o6_jax_e as oe, o6_degerC as dc, o6_istila as I
    k = os.path.join(a.cikti, 'kesik')
    if os.path.exists(k):
        raise Dur(f'{k} var: kesik sınama bir kez başlatılır')
    _, _, Gb, Gn = _genomlar(dc)
    gir = _gir(k, Gb, Gn)
    I._F.clear(); _sessiz(I.main, ISTILA_ARGV + ['--girdi', gir, '--cikti', os.path.join(k, 'istila'), '--en_cok_denge', '1'])
    if not glob.glob(os.path.join(k, 'istila', '*.parca.json')):
        raise Dur('kesik koşu kayıt noktası bırakmadı')
    print('J3 kesik koşu başladı ve kayıt noktasında durdu; başka oturumda --asama kesik_bitir')
    return 0


def kesik_bitir(a):
    import o6_istila as I
    k = os.path.join(a.cikti, 'kesik')
    if not glob.glob(os.path.join(k, 'istila', '*.parca.json')):
        raise Dur('sürdürülecek kayıt noktası yok (önce kesik_basla)')
    I._F.clear(); _sessiz(I.main, ISTILA_ARGV + ['--girdi', os.path.join(k, 'es'), '--cikti', os.path.join(k, 'istila')])
    z = _istila_ozeti(os.path.join(k, 'istila'))
    with open(os.path.join(a.cikti, f'iz_kesik_{utc_ad()}.json'), 'w') as f:
        json.dump(dict(istila_kopya=z, utc=simdi()), f, indent=1)
    print(f'J3 kesik koşu sürdürüldü: istila_kopya {z[:16]}')
    return 0


def _zaman(s):
    return datetime.datetime.fromisoformat(s)


def karsilastir(a):
    dosyalar = sorted(glob.glob(os.path.join(a.cikti, 'iz_2*.json')))
    if not dosyalar:
        raise Dur(f'iz dosyası yok: {a.cikti}')
    izs = [json.load(open(f)) for f in dosyalar]
    for f, d in zip(dosyalar, izs):
        eks = [k for k in YOLLAR if k not in d.get('iz', {})]
        if eks:
            raise Dur(f'{os.path.basename(f)}: yol eksik {eks}')
    fark = {k: sorted({d['iz'][k] for d in izs}) for k in YOLLAR}
    farkli = [k for k, v in fark.items() if len(v) > 1]
    kesik = sorted(glob.glob(os.path.join(a.cikti, 'iz_kesik_*.json')))
    kesik_ayni = None
    if kesik:
        kesik_ayni = all(json.load(open(f))['istila_kopya'] == izs[0]['iz']['istila_kopya'] for f in kesik)
    t = sorted(_zaman(d['utc']) for d in izs); t0 = t[0]
    farklar = [(x - t0).total_seconds() / 3600 for x in t]
    j3_zaman = (len(t) >= 2 and any(0 < x < 24 for x in farklar[1:])
                and all(any(x >= e for x in farklar) for e in ZAMAN_ESIKLERI_SAAT))
    j1 = sorted(glob.glob(os.path.join(a.cikti, 'j1_*.json')))
    suruculer = sorted({json.load(open(f)).get('surucu') or '?' for f in j1})
    print(f'J2/J3: {len(izs)} iz; yollar arası fark: {farkli or "yok"}')
    print(f'J3 oturum zamanları (saat, ilkine göre): {[round(x, 1) for x in farklar]}; aynı gün + ≥24 + ≥72 tamam: {j3_zaman}')
    print(f'J3 kesik ↔ kesintisiz: {"sınanmadı" if kesik_ayni is None else kesik_ayni}')
    print(f'J1 sürücüleri: {suruculer}' + (' (değişti: kayda geçer, iz aynıysa sorun değil; §24.78 J4)' if len(suruculer) > 1 else ''))
    if farkli or kesik_ayni is False:
        print(f'J4: İZ DEĞİŞTİ -> §24.81 C (en çok {EN_COK_ARDISIK_DENEME} yeni çalışma zamanı; sonra yeniden tabanlama, '
              f'en çok bir kez; ikincisinde karar kullanıcının)')
        return 2
    print('J4: ' + ('GEÇTİ (sabitleme yeterli)' if j3_zaman and kesik_ayni else 'şimdiye kadar aynı; J3 tamamlanmadı'))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--asama', required=True, choices=['tekerlek', 'kur', 'denetle', 'iz', 'kesik_basla', 'kesik_bitir',
                                                         'karsilastir'])
    ap.add_argument('--klasor', help='tekerlek deposu (Drive: tekerlekler/)')
    ap.add_argument('--jax', help='X (J0\'da sabitlenen sürüm)')
    ap.add_argument('--cikti', help='J kayıt klasörü (j1_*, iz_*)')
    ap.add_argument('--kucuk', action='store_true', help='yalnızca sınama: J1 sürüm ve kart denetimi yapılmaz')
    a = ap.parse_args(argv)
    gerek = dict(tekerlek=('klasor',), kur=('klasor', 'jax'), denetle=('cikti',) + (() if a.kucuk else ('klasor', 'jax')),
                 iz=('cikti',), kesik_basla=('cikti',), kesik_bitir=('cikti',), karsilastir=('cikti',))[a.asama]
    for x in gerek:
        if not getattr(a, x):
            ap.error(f'--{x} gerekli')
    try:
        return dict(tekerlek=tekerlek, kur=kur, denetle=denetle, iz=iz, kesik_basla=kesik_basla, kesik_bitir=kesik_bitir,
                    karsilastir=karsilastir)[a.asama](a)
    except Dur as e:
        print(f'DUR: {e}', flush=True)
        return 2


if __name__ == '__main__':
    sys.exit(main())
