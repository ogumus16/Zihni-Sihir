"""acma_T2.py surum 5 sinamalari (surum 4'un 78'i yeni dosya adlariyla + K16 kisa ufuk kapisi ve kopya orani). Surum 4 sinamalari (surum 3 sinamalari + §24.100: K15a-K15i, K3c degisti): sahte kucuk dosyalarla (sonuc verisi degildir). python3 test_acma_T2.py
1-7: surum 1 sinamalari (--tani T2); R: surum 1 ile cikti birebirligi (acma_T2_v1.py); K: T2 x 'kopya' (§24.79 C).
Surum 4: kapi kaydi (kapi_J4.kapi) ve eklenti kaydi (eklenti_denetimi.denetle) gercek ureticilerle, test_kapi_okuma.py'nin
yardimcilariyla; kuralin butun dallari test_kapi_okuma.py'de, burada acma_T2'ye baglanisi (K15)."""
import io, json, math, os, shutil, subprocess, sys, tempfile, contextlib
import numpy as np

BURA = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BURA)
import acma_T2 as A
import test_kapi_okuma as TK
import kapi_J4 as KJ

EKA = None; KAPI_A = None                 # eklenti klasoru ve kapi kaydi listesi (main'de kurulur; §24.100)


# --- o6_istila.py surum 2'den olduğu gibi (r_hat, r_istila, bootstrap_ga, ozet)
def r_hat(n_toplam, R, m, W):
    return (1000.0 / W) * math.log(max(float(n_toplam), 0.5) / (R * m))


def r_istila(sonuc, R, m, W):
    i = sonuc['adim'].index(W)
    return r_hat(sonuc['n'][i, :, 0].sum(), R, m, W)


def bootstrap_ga(x, n=10000, tohum=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return [float('nan'), float('nan')]
    rng = np.random.default_rng(tohum)
    bs = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    lo, hi = np.percentile(bs, [5, 95])
    return [float(lo), float(hi)]


def ozet(dengeler, a, kollar):
    ic = [d for d in dengeler if d['disarida'] is None]
    out = dict(denge_sayisi=len(dengeler), disarida=len(dengeler) - len(ic))
    for W in (a['W'],) + tuple(a['W_betimsel']):
        w = str(W); o = {}
        for kol in kollar:
            x = [d[kol]['r_hat'][w] for d in ic]
            o[f'r_{kol}_ort'] = float(np.mean(x)) if x else float('nan')
            o[f'r_{kol}_sd'] = float(np.std(x, ddof=1)) if len(x) > 1 else float('nan')
        if 'sinanan' in kollar:
            dl = [d['sinanan']['r_hat'][w] - d['kontrol']['r_hat'][w] for d in ic]
            ga = bootstrap_ga(dl, a['bootstrap'], a['bootstrap_tohum'])
            o.update(Delta_ort=float(np.mean(dl)) if dl else float('nan'), Delta_GA90=ga,
                     GA90_genislik=float(ga[1] - ga[0]),
                     ayirt_edildi=bool(np.isfinite(ga[0]) and (ga[0] > 0 or ga[1] < 0)))
        out[f'W{w}'] = o
    return out


AYAR = dict(A.AYAR, W_betimsel=(2000, 3000))
LAMS = [0.000976562, 0.00390625, 0.015625, 0.0625, 0.25, 1.0, 4.0]


def sahte_hucre(lam, y, kaydir, rng, disarida=0):
    R, m = 8, 10
    dengeler = []
    for e in range(48):
        kay = dict(tohum=801 + e, N_seri=[[100, 5]], N_ort=float(rng.uniform(150, 500)), dogum=int(rng.integers(100, 900)),
                   devir_suresi=float(rng.uniform(300, 700)), demografik_kusak=float(rng.uniform(100, 400)),
                   kimyasal_giris=0.1, C_toplam=1.0, C_disk=0.5, N_son=int(rng.integers(100, 400)))
        if e < disarida:
            kay['disarida'] = 'yerlesik tukendi ya da m altinda (R19-14)'
        else:
            kay['disarida'] = None
            for kol in ('kontrol', 'sinanan'):
                adim = list(range(100, 3001, 100))
                taban = 10 * (1 + (kaydir if kol == 'sinanan' else 0.0))
                n = np.zeros((30, R, 2), np.float32)
                for t in range(30):
                    n[t, :, 0] = rng.poisson(max(taban * (1 + 0.05 * t * (kaydir if kol == 'sinanan' else 0)), 0.1), R)
                    n[t, :, 1] = 200
                s = dict(adim=adim, n=n)
                kay[kol] = dict(seri=dict(adim=adim, n=n.tolist(), E=[[0.0]]), r_hat={str(W): r_istila(s, R, m, W) for W in (1000, 2000, 3000)})
        dengeler.append(kay)
    return dengeler


def kur(kok, degistir=None, eksik=None, ekle=None, disarida=0):
    sk = os.path.join(kok, 'T2'); gk = os.path.join(kok, 'es'); os.makedirs(sk); os.makedirs(gk)
    rng = np.random.default_rng(5)
    for lam in LAMS:
        with open(os.path.join(gk, f'df_lam{lam:g}.json'), 'w') as f:
            json.dump(dict(G_belleksiz_genom=[0.0], G_ozgun_bellekli_genom=[1.0], x=lam), f)
    saat = 0
    for lam in LAMS:
        for y in ('belleksiz', 'bellekli'):
            ad = f'istila_lam{lam:g}_{y}'
            gad = f'df_lam{lam:g}.json'
            k = dict(halka='A0B0', tani='T2', surum=2, motor_surumu=10, kod=dict(A.KOD_T2), girdi={gad: A.sha16(os.path.join(gk, gad))},
                     aygit='Tesla T4', platform='gpu', jax_surumu='0.11.1', numpy_surumu='2.0.2', asama='kos', lam=lam,
                     yerlesik=y, tohumlar=list(range(801, 849)), R=8, m=10, W=1000, E=48, ayar=dict(AYAR), kucuk=False,
                     baslama_utc=f'2026-12-08T02:{28 + saat:02d}:00+00:00', surdurme=[])
            saat += 1
            kaydir = -0.3 if lam == 0.00390625 else (0.4 if lam == 4.0 and y == 'belleksiz' else 0.0)
            dl = sahte_hucre(lam, y, kaydir, rng, disarida if y == 'belleksiz' and lam == 4.0 else 0)
            obj = json.loads(json.dumps(dict(kosul=k, kollar=['kontrol', 'sinanan'], dengeler=dl, ozet=ozet(dl, AYAR, ('kontrol', 'sinanan'))), default=float))
            if degistir and ad in degistir:
                degistir[ad](obj)
            if eksik and ad in eksik:
                continue
            with open(os.path.join(sk, ad + '.json'), 'w') as f:
                json.dump(obj, f)
    for g in A.GUNLUK_ADLARI:
        with open(os.path.join(sk, g), 'w', encoding='utf-8') as f:
            if g == 'kos_L4.log':
                f.write('jax 0.11.1, aygıt gpu, kod {}\n')
                for lam in LAMS:
                    for y in ('belleksiz', 'bellekli'):
                        for e in range(48):
                            f.write(f'[λ {lam:g} {y}] denge {e + 1}/48 bitti ({e * 1.5:.1f} dk)\n')
                        f.write(f'[λ {lam:g} {y}] yazıldı: istila_lam{lam:g}_{y}.json\n')
                f.write('bitti\n')
            else:
                f.write('== 50 passed in 3.2s ==\n')
    for a in (ekle or []):
        open(os.path.join(sk, a), 'w').write('{}')
    return sk, gk


def kos(basamak, sk, gk, *ek):
    tampon = io.StringIO()
    with contextlib.redirect_stdout(tampon):
        kod = A.main(['--tani', 'T2', '--basamak', basamak, '--klasor', sk, '--girdi', gk] + list(ek))
    return kod, tampon.getvalue()


# --- o6_istila.py surum 3'ten olduğu gibi (t_ga, tukenen, ozet); sinama K11 kaynakla aynılığını denetler
T95 = A.T95


def t_ga(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return [float('nan'), float('nan')]
    h = T95[len(x) - 2] * float(np.std(x, ddof=1)) / math.sqrt(len(x))
    m = float(np.mean(x))
    return [m - h, m + h]


def tukenen(dengeler, kol, W):
    say = 0
    for d in dengeler:
        if d['disarida'] is not None:
            continue
        sr = d[kol]['seri']; i = sr['adim'].index(W)
        if float(np.asarray(sr['n'], float)[i, :, 0].sum()) == 0.0:
            say += 1
    return say


def ozet3(dengeler, a, kollar):
    ic = [d for d in dengeler if d['disarida'] is None]
    out = dict(denge_sayisi=len(dengeler), disarida=len(dengeler) - len(ic))
    for W in (a['W'],) + tuple(a['W_betimsel']):
        w = str(W); o = {}
        for kol in kollar:
            x = [d[kol]['r_hat'][w] for d in ic]
            o[f'r_{kol}_ort'] = float(np.mean(x)) if x else float('nan')
            o[f'r_{kol}_sd'] = float(np.std(x, ddof=1)) if len(x) > 1 else float('nan')
            o[f'tukenen_{kol}'] = tukenen(dengeler, kol, W)
        if 'sinanan' in kollar:
            dl = [d['sinanan']['r_hat'][w] - d['kontrol']['r_hat'][w] for d in ic]
            ga = bootstrap_ga(dl, a['bootstrap'], a['bootstrap_tohum'])
            gt = t_ga(dl)
            o.update(Delta_ort=float(np.mean(dl)) if dl else float('nan'), Delta_GA90=ga,
                     GA90_genislik=float(ga[1] - ga[0]),
                     ayirt_edildi=bool(np.isfinite(ga[0]) and (ga[0] > 0 or ga[1] < 0)),
                     Delta_GA90_t=gt, GA90_t_genislik=float(gt[1] - gt[0]),
                     ayirt_edildi_t=bool(np.isfinite(gt[0]) and (gt[0] > 0 or gt[1] < 0)))
        out[f'W{w}'] = o
    return out


ORT = dict(aygit='Tesla T4', platform='gpu', jax_surumu='0.12.9', jaxlib_surumu='0.12.9', cuda_eklentisi='jax-cuda12-plugin 0.12.9',
           numpy_surumu='2.0.2', matmul_hassasiyeti='None', xla_flags='--xla_gpu_deterministic_ops=true')
ORTAM_ORTAK = dict(kart='Tesla T4', platform='gpu', jax='0.12.9', jaxlib='0.12.9', cuda_eklentisi='jax-cuda12-plugin 0.12.9',
                   numpy='2.0.2', python='3.12.0', xla_flags='--xla_gpu_deterministic_ops=true', matmul_hassasiyeti='None')
KAYDIR_K = {0.00390625: 0.0, 4.0: 0.45}          # kilitli hucrelerde sahte Delta_kopya: ~0 ve > 0


def _kaynaktan(ad):
    """o6_istila.py'den bir islev, jax yuklemeden (kaynak metinden)."""
    import ast
    m = open(os.path.join(BURA, 'o6_istila.py'), encoding='utf-8').read()
    f = next(n for n in ast.parse(m).body if isinstance(n, ast.FunctionDef) and n.name == ad)
    g = dict(np=np, ORAN_SINIRI=A.ORAN_SINIRI); exec(ast.get_source_segment(m, f), g); return g[ad]


kopya_orani = _kaynaktan('kopya_orani')


def kur_kopya(kok, degistir=None, eksik=None, ekle=None, tuken=None):
    sk = os.path.join(kok, 'T2kopya'); gk = os.path.join(kok, 'es'); gg = os.path.join(kok, 'gunluk'); t2 = os.path.join(kok, 'T2')
    os.makedirs(sk); os.makedirs(gk); os.makedirs(gg)
    rng = np.random.default_rng(7)
    for lam in LAMS:
        with open(os.path.join(gk, f'df_lam{lam:g}.json'), 'w') as f:
            json.dump(dict(G_belleksiz_genom=[0.0], G_ozgun_bellekli_genom=[1.0], x=lam), f)
    saat = 0; oran = {}
    for lam in A.LAMBDALAR:
        for y in ('belleksiz', 'bellekli'):
            ad = f'istila_s5_lam{lam:g}_{y}'; gad = f'df_lam{lam:g}.json'
            k = dict(halka='A0B0', tani='T2_kopya', nakil='kopya', surum=5, motor_surumu=12, yol='toplu', bayraklar=dict(A.BAYRAK_KOPYA),
                     kod=dict(A.KOD_KOPYA), girdi={gad: A.sha16(os.path.join(gk, gad))}, **ORT, ortam=dict(ORTAM_ORTAK),
                     python_surumu='3.12.0', argv=['o6_istila.py', '--nakil', 'kopya'],
                     asama='kos', lam=lam, lam_dizge=None, yerlesik=y, tohumlar=list(range(801, 849)), R=8, m=10, W=1000,
                     E=48, ayar=dict(AYAR), kucuk=False, baslama_utc=f'2026-12-20T02:{10 + saat:02d}:00+00:00', surdurme=[])
            saat += 1
            kd = KAYDIR_K.get(lam, -0.2) if y == 'belleksiz' else 0.1
            dl = sahte_hucre(lam, y, kd, rng)
            for e in dl:                                       # kontrol kolunda kopyalarin toplam nufusu esit: oran 1
                e['kontrol']['seri']['n'] = [[[a, 400 - a] for a, _ in g] for g in e['kontrol']['seri']['n']]
            if tuken and ad in tuken:
                n0 = np.zeros_like(np.asarray(dl[0]['sinanan']['seri']['n'], np.float32))
                dl[0]['sinanan']['seri']['n'] = n0.tolist()
                sr = dict(adim=dl[0]['sinanan']['seri']['adim'], n=n0)
                dl[0]['sinanan']['r_hat'] = {str(W): r_istila(sr, 8, 10, W) for W in (1000, 2000, 3000)}
            obj = json.loads(json.dumps(dict(kosul=k, kollar=['kontrol', 'sinanan'], dengeler=dl,
                                             ozet=ozet3(dl, AYAR, ('kontrol', 'sinanan'))), default=float))
            obj['kopya_orani'] = json.loads(json.dumps(kopya_orani(dl, 48)))
            if degistir and ad in degistir:
                degistir[ad](obj)
            if eksik and ad in eksik:
                continue
            with open(os.path.join(sk, ad + '.json'), 'w') as f:
                json.dump(obj, f)
            oran[ad] = obj['kopya_orani']
    with open(os.path.join(sk, 'kapi_kisa_ufuk.json'), 'w') as f:   # o6_istila.kapi'nin yazdigi alanlar (K16a)
        json.dump(dict(surum=1, yol='toplu', kod=dict(A.KOD_KOPYA, **{'o6_jax_e_v11.py': A.V11_OZETI}), ortam=dict(ORT), kucuk=False,
                       denemeler=[], karar='gecti', neden=[], oran=oran), f)
    with open(os.path.join(sk, 'parcalar_s5.json'), 'w') as f:     # o6_istila.py surum 5 Parcalar._yaz bicimi (K13c)
        json.dump([dict(no=1, baslama_utc='2026-12-20T02:10:00+00:00', son_utc='2026-12-20T09:00:00+00:00', sure_s=6.5 * 3600,
                        argv=['o6_istila.py'], **ORT)], f, ensure_ascii=False, indent=1)
    with open(os.path.join(sk, 'j4_kapi.json'), 'w') as f:       # kapi_J4.kapi'nin yazdigi liste (§24.100)
        json.dump(KAPI_A, f, ensure_ascii=False, indent=1)
    with open(os.path.join(gg, 'kos_2026-12-20T021000Z.log'), 'w', encoding='utf-8') as f:
        f.write("jax 0.12.9, jaxlib 0.12.9, kart Tesla T4 (gpu), XLA_FLAGS '--xla_gpu_deterministic_ops=true', nakil kopya, kod {}\n")
        for e in range(3):
            f.write(f'[λ 0.000976562 belleksiz] denge {e + 1}/48 bitti ({e * 1.5:.1f} dk)\n')
        f.write('bitti\n')
    for a in (ekle or []):
        open(os.path.join(sk, a), 'w').write('{}')
    # T2 karsilik klasoru (surum 1 sahte dosyalari) ve REF_T2'nin sahte degerleri
    t2k, _ = kur(os.path.join(kok, 't2kok'))
    return sk, gk, gg, t2k


def kosk(basamak, sk, gk, *ek):
    tampon = io.StringIO()
    with contextlib.redirect_stdout(tampon):
        jx = [] if '--jax' in ek or basamak not in ('C2', 'C4', 'C5') else ['--jax', '0.12.9']
        if basamak in ('C2', 'C4', 'C5') and '--eklenti' not in ek:
            jx += ['--eklenti', EKA]
        kod = A.main(['--tani', 'T2kopya', '--basamak', basamak, '--klasor', sk, '--girdi', gk] + list(ek) + jx)
    return kod, tampon.getvalue()


def ref_kur(t2k):
    ref = {}
    for x in A.KILITLI:
        d = json.load(open(os.path.join(t2k, f'istila_lam{x:g}_belleksiz.json')))
        w = d['ozet']['W1000']
        ref[f'{x:g}'] = dict(Delta_ort=w['Delta_ort'], Delta_GA90=w['Delta_GA90'], GA90_genislik=w['GA90_genislik'])
    return ref


def kaynak_fonk(yol, ad):
    import ast
    src = open(yol, encoding='utf-8').read(); agac = ast.parse(src)
    for n in agac.body:
        if isinstance(n, ast.FunctionDef) and n.name == ad:
            if n.body and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], 'value', None), ast.Constant):
                n.body = n.body[1:]            # belge dizgesi karşılaştırılmaz
            return ast.dump(n)
    return None


SONUC = []


def sina(ad, kosul, bilgi=''):
    SONUC.append((ad, bool(kosul)))
    print(('GECTI ' if kosul else 'KALDI ') + ad + (f' {bilgi}' if bilgi else ''))


def main():
    global EKA, KAPI_A
    t = tempfile.mkdtemp()
    try:
        LJA = TK.liste_yaz(os.path.join(t, 'tekerlekler', 'jax_0.12.9'), '0.12.9')
        EKA = os.path.join(t, 'GUN', 'J'); os.makedirs(EKA)
        TK.eklenti_yaz(EKA, 'ot-a', '2026-12-20T02:00:00+00:00', LJA); TK.eklenti_yaz(EKA, 'ot-b', '2026-12-20T09:30:00+00:00', LJA)
        KAPI_A = TK.kapi_listesi(LJA, [dict(utc='2026-12-20T02:09:00+00:00', oturum='ot-a', bitis='2026-12-20T09:01:00+00:00',
                                            cikis=0, kucuk=False)], 'o6_istila.py')
        # 1. Normal yol: C0..C5
        sk, gk = kur(os.path.join(t, 'n'))
        k, o = kos('C0', sk, gk)
        sina('1a C0 17 dosya, eksik yok', k == 0 and 'toplam 17 dosya; beklenen sonuc 14/14, gunluk 3/3' in o and 'beklenmeyen (acilmaz): yok' in o)
        sina('1b C0 sonuc alani yazdirmaz', 'Delta' not in o and 'r_kontrol' not in o)
        k, o = kos('C1', sk, gk)
        sina('1c C1 tasidi', k == 0 and os.path.exists(os.path.join(sk, 'gunluk', 'kos_L4.log')) and not os.path.exists(os.path.join(sk, 'kos_L4.log')))
        sina('1d C1 satir turleri', "'ilerleme': 672" in o and "'yazildi': 14" in o and "'bitti': 1" in o and "'kunye': 1" in o and 'ondalik sayi tasiyan "diger" satiri 0' in o)
        k, o = kos('C1', sk, gk)
        sina('1e C1 yeniden calisir (tasinmis)', k == 0 and 'tasindi' not in o)
        k, o = kos('C2', sk, gk)
        sina('1f C2 14 gecerli', k == 0 and o.count(': GECERLI;') == 14 and 'gecersiz: yok' in o and 'kesin artan: True' in o and '14unde ayni' in o)
        sina('1g C2 sonuc alani yazdirmaz', 'Delta' not in o and 'r_kontrol' not in o and 'r_hat' not in o)
        k, o = kos('C3', sk, gk)
        sina('1h C3 λ1 gerceklesti', k == 0 and 'GERCEKLESTI' in o and '5.120e-07' in o and o.count('-> λ_') == 14)
        sina('1i C3 sonuc alani yazdirmaz', 'Delta' not in o)
        k, o = kos('C4', sk, gk)
        sina('1j C4 yeniden hesap ayni (iki dosya)', k == 0 and o.count('yeniden hesap ozet ile ayni') == 2)
        sina('1k C4 yalniz W1000 ve iki dosya', 'W2000' not in o and 'W3000' not in o and 'bellekli.json' not in o and '0.015625' not in o)
        sina('1l C4 karar satiri 3 ve 1 -> karisik', 'satir 3' in o and 'satir 1' in o and 'KARISIK' in o)
        k, o = kos('C5', sk, gk)
        sina('1m C5 14 hucre ve tablo', k == 0 and o.count('W3000:') == 14 and 'iki yerlesikli tablo' in o and 'VERI SONRASI' in o)

        # 2. parca/tmp ve beklenmeyen ad
        sk, gk = kur(os.path.join(t, 'p'), eksik=['istila_lam1_bellekli'], ekle=['istila_lam1_bellekli.parca.json', 'eski.tmp', 'tuhaf.json'])
        k, o = kos('C0', sk, gk)
        sina('2a C0 yarim ve beklenmeyen', "istila_lam1_bellekli.parca.json" in o.split('yarim')[1] and 'tuhaf.json' in o.split('beklenmeyen')[1] and "eksik sonuc: ['istila_lam1_bellekli.json']" in o)
        k, o = kos('C2', sk, gk)
        sina('2b C2 eksik hucre girmez', 'istila_lam1_bellekli.json: YOK' in o)

        # 3. kunye hatalari
        def kod_bozuk(o): o['kosul']['kod']['o6_istila.py'] = 'x'
        def surdur(o): o['kosul']['surdurme'] = [dict(utc='2026-12-08T09:00:00+00:00', ilk_denge=20)]
        def aygit(o): o['kosul']['aygit'] = 'NVIDIA L4'
        def girdi_bozuk(o): o['kosul']['girdi'] = {'df_lam4.json': '0000000000000000'}
        def E_bozuk(o): o['dengeler'] = o['dengeler'][:47]
        def zaman(o): o['kosul']['baslama_utc'] = '2026-12-08T01:00:00+00:00'
        sk, gk = kur(os.path.join(t, 'k'), degistir={'istila_lam0.00390625_belleksiz': kod_bozuk, 'istila_lam1_belleksiz': surdur,
                                                     'istila_lam0.25_bellekli': aygit, 'istila_lam4_belleksiz': girdi_bozuk,
                                                     'istila_lam0.0625_belleksiz': E_bozuk, 'istila_lam0.015625_bellekli': zaman})
        k, o = kos('C2', sk, gk)
        sina('3a kod farki gecersiz', 'istila_lam0.00390625_belleksiz.json: GECERSIZ' in o)
        sina('3b surdurme sinirlilik, gecerli', 'istila_lam1_belleksiz.json: GECERLI' in o and 'sinirlilik: surdurme' in o)
        sina('3c aygit farki sinirlilik', 'istila_lam0.25_bellekli.json: GECERLI' in o and "sinirlilik: aygit/platform 'NVIDIA L4'" in o and 'FARKLI' in o)
        sina('3d girdi ozeti gecersiz', 'istila_lam4_belleksiz.json: GECERSIZ' in o and 'girdi ozeti' in o)
        sina('3e len(dengeler) gecersiz', 'istila_lam0.0625_belleksiz.json: GECERSIZ' in o)
        sina('3f baslama sapmasi', 'kesin artan: False' in o and 'sapma:' in o)
        sina('3g kilitli gecersiz bildirimi', 'KILITLI HUCRE GECERSIZ' in o)
        k, o = kos('C4', sk, gk)
        sina('3h C4 gecersiz kilitlide okumaz', k == 0 and 'ongoru okunmaz' in o and 'Delta_ort' not in o)

        # 4. λ eslemesi
        def lam_kotu(o): o['kosul']['lam'] = 0.0009
        sk, gk = kur(os.path.join(t, 'l1'), degistir={'istila_lam0.000976562_belleksiz': lam_kotu})
        k, o = kos('C3', sk, gk)
        sina('4a eslesme yok -> DUR', k == 2 and 'DUR' in o)
        def lam_tam(o): o['kosul']['lam'] = 0.0009765625
        sk, gk = kur(os.path.join(t, 'l2'), degistir={'istila_lam0.000976562_belleksiz': lam_tam, 'istila_lam0.000976562_bellekli': lam_tam})
        k, o = kos('C3', sk, gk)
        sina('4b λ1 tam -> gerceklesmedi', k == 0 and 'GERCEKLESMEDI' in o)
        def lam_yakin(o): o['kosul']['lam'] = 0.0009765625 * (1 + 3e-6)
        sk, gk = kur(os.path.join(t, 'l3'), degistir={'istila_lam0.000976562_belleksiz': lam_yakin})
        k, o = kos('C3', sk, gk)
        sina('4c λ1 ucuncu deger -> DUR', k == 2 and 'beklenen iki' in o)
        def ad_yanlis(o): o['kosul']['lam'] = 1.0
        sk, gk = kur(os.path.join(t, 'l4'), degistir={'istila_lam0.25_belleksiz': ad_yanlis})
        k, o = kos('C3', sk, gk)
        sina('4d ad-etiket uyusmaz -> DUR', k == 2 and 'ad etiketi' in o)
        sina('4e tolerans: komsu λ\'lar ayri', all(len([L for L in A.LAMBDALAR if abs(x - L) / L <= A.TOLERANS]) == 1 for x in A.LAMBDALAR))

        # 5. yeniden hesap ozetle uyusmazsa DUR
        def ozet_bozuk(o): o['ozet']['W1000']['Delta_ort'] += 1e-6
        sk, gk = kur(os.path.join(t, 'y'), degistir={'istila_lam4_belleksiz': ozet_bozuk})
        k, o = kos('C4', sk, gk)
        sina('5a ozet bozuk -> DUR', k == 2 and 'yeniden hesap ozet ile ayni degil' in o)

        # 6. disarida > 0 : etkin E
        sk, gk = kur(os.path.join(t, 'd'), disarida=3)
        k, o = kos('C4', sk, gk)
        sina('6a disarida 3 -> etkin E 45, yeniden hesap ayni', k == 0 and 'etkin E = 45' in o and o.count('yeniden hesap ozet ile ayni') == 2)

        # 7. karar tablosu sinirlari
        sina('7a karar', A.karar([0.1, 0.2])[0] == 1 and A.karar([-0.1, 0.2])[0] == 2 and A.karar([-0.3, -0.1])[0] == 3 and A.karar([0.0, 0.2])[0] == 2)

        # R. surum 1 ile cikti birebirligi (--tani T2; baslik satiri haric)
        import importlib
        A1 = importlib.import_module('acma_T2_v1')
        for b in ('C0', 'C1', 'C2', 'C3', 'C4', 'C5'):
            k1d = os.path.join(t, f'r1_{b}'); k2d = os.path.join(t, f'r2_{b}')
            s1, g1 = kur(k1d); s2, g2 = kur(k2d)
            t1 = io.StringIO(); t2 = io.StringIO()
            with contextlib.redirect_stdout(t1):
                c1 = A1.main(['--basamak', b, '--klasor', s1, '--girdi', g1])
            with contextlib.redirect_stdout(t2):
                c2 = A.main(['--tani', 'T2', '--basamak', b, '--klasor', s2, '--girdi', g2])
            o1 = '\n'.join(t1.getvalue().splitlines()[1:]).replace(k1d, 'K'); o2 = '\n'.join(t2.getvalue().splitlines()[1:]).replace(k2d, 'K')
            sina(f'R {b} surum 2 (--tani T2) ciktisi surum 1 ile ayni', c1 == c2 and o1 == o2)

        # K. T2 x 'kopya'
        sk, gk, gg, t2k = kur_kopya(os.path.join(t, 'K'))
        k, o = kosk('C0', sk, gk)
        sina('K1a C0 14 sonuc, gunluk beklenmez, sonuc alani yazdirmaz', k == 0 and 'beklenen sonuc 14/14 (gunlukler sonuc klasorunde beklenmez)' in o
             and 'beklenmeyen (acilmaz): yok' in o and 'Delta' not in o)
        open(os.path.join(sk, 'kos_x.log'), 'w').write('x')
        k, o = kosk('C0', sk, gk)
        sina('K1b sonuc klasorundeki gunluk beklenmeyen', "kos_x.log" in o.split('beklenmeyen')[1])
        os.remove(os.path.join(sk, 'kos_x.log'))
        k, o = kosk('C1', sk, gk)
        sina('K2a C1 --gunluk olmadan DUR', k == 2 and '--gunluk' in o)
        k, o = kosk('C1', sk, gk, '--gunluk', gg)
        sina('K2b C1 gunluk satir turleri; kunye satiri yazilir; tasima yok', k == 0 and "'ilerleme': 3" in o and "'kunye': 1" in o
             and 'kunye: jax 0.12.9, jaxlib' in o and os.path.exists(os.path.join(gg, 'kos_2026-12-20T021000Z.log')))
        k, o = kosk('C2', sk, gk)
        sina('K3a C2 14 gecerli, ortam hepsinde ayni, sonuc alani yazdirmaz', k == 0 and o.count(': GECERLI;') == 14
             and 'gecersiz: yok' in o and 'hepsinde ayni' in o and 'Delta' not in o and 'kesin artan: True' in o)
        k, o = kosk('C2', sk, gk, '--jax', '0.12.9')
        sina('K3b beklenen jax ayniysa gecerli', o.count(': GECERLI;') == 14)
        k, o = kosk('C2', sk, gk, '--jax', '0.13.0')
        sina('K3c beklenen jax farkliysa DUR (surum 4: kapi kaydinin J0 X\'i; surum 3\'te dosya basina gecersiz)', k == 2
             and 'beklenen jax' in o and 'GECERLI' not in o)
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                A.main(['--tani', 'T2kopya', '--basamak', 'C2', '--klasor', sk, '--girdi', gk]); kj = 0
        except SystemExit as e:
            kj = e.code
        sina('K3f T2kopya C2 --jax olmadan reddedilir (A2)', kj == 2)
        sina('K14a C2 parca kaydini yazar (1 parca, ~8,58 birim)', '1 parca, kestirilen ~8.58 birim' in o or
             '1 parca, kestirilen ~8.58 birim' in kosk('C2', sk, gk)[1])
        pj = os.path.join(sk, 'parcalar_s5.json'); asil_p = open(pj).read()
        os.remove(pj)
        k, o = kosk('C2', sk, gk)
        sina('K14b parcalar_s5.json yoksa C2 DUR (butunluk)', k == 2 and 'parcalar_s5.json yok' in o)
        k0, o0 = kosk('C0', sk, gk)
        sina('K14c C0 parcalar_s5.json yoksa YOK yazar', 'parcalar_s5.json: YOK' in o0)
        json.dump([dict(json.loads(asil_p)[0], no=i + 1) for i in range(7)], open(pj, 'w'))
        k, o = kosk('C2', sk, gk)
        sina('K14d 7 parca -> DUR', k == 2 and '7 parca > 6' in o)
        open(pj, 'w').write(asil_p)

        def kart(o): o['kosul']['aygit'] = 'NVIDIA L4'
        def xla(o): o['kosul']['xla_flags'] = ''
        def bay(o): o['kosul']['bayraklar']['yavru_durum'] = None
        def nak(o): o['kosul']['nakil'] = 'sifir'
        def kod_b(o): o['kosul']['kod']['o6_jax_e.py'] = 'x'
        def sur_k(o): o['kosul']['surdurme'] = [dict(utc='u', ilk_denge=5, **dict(ORT, jax_surumu='0.11.1'))]
        def sur_i(o): o['kosul']['surdurme'] = [dict(utc='u', ilk_denge=5, **ORT)]
        sk2, gk2, _, _ = kur_kopya(os.path.join(t, 'K3'), degistir={'istila_s5_lam0.015625_belleksiz': bay, 'istila_s5_lam0.015625_bellekli': nak,
            'istila_s5_lam0.0625_belleksiz': kod_b, 'istila_s5_lam0.0625_bellekli': sur_k, 'istila_s5_lam0.25_belleksiz': sur_i})
        k, o = kosk('C2', sk2, gk2)
        def gecersiz(ad): return f'{ad}.json: GECERSIZ' in o
        sina('K3d bayrak, nakil, kod, surdurme ortami farkli -> gecersiz',
             all(gecersiz(a) for a in ('istila_s5_lam0.015625_belleksiz', 'istila_s5_lam0.015625_bellekli',
                                       'istila_s5_lam0.0625_belleksiz', 'istila_s5_lam0.0625_bellekli')))
        for no, f_ in (('kart', kart), ('XLA', xla)):          # surum 5: ortam kapininkinden farkli -> butun klasor DUR
            s7, g7, _, _ = kur_kopya(os.path.join(t, 'K3' + no), degistir={'istila_s5_lam1_belleksiz': f_}); k7, o7 = kosk('C2', s7, g7)
            sina(f'K3d2 {no} farkli tek hucre -> DUR', k7 == 2 and 'kisa ufuk kapisininkinden farkli' in o7)
        sina('K3e ayni ortamla surdurme gecerli, sinirlilik', 'istila_s5_lam0.25_belleksiz.json: GECERLI' in o and 'sinirlilik: surdurme' in o)
        k, o = kosk('C3', sk, gk)
        sina('K4a C3 kanonik λ, ham dizge yazilir', k == 0 and o.count('-> λ_') == 14 and 'ham dizge' in o and 'Delta' not in o)
        def lam_k(o): o['kosul']['lam'] = 0.000976562
        sk3, gk3, _, _ = kur_kopya(os.path.join(t, 'K4'), degistir={'istila_s5_lam0.000976562_belleksiz': lam_k})
        k, o = kosk('C3', sk3, gk3)
        sina('K4b kanonik olmayan λ -> DUR', k == 2 and 'kanonik degil' in o)
        # C4
        k, o = kosk('C4', sk, gk)
        sina('K5a C4 --t2_klasor olmadan DUR', k == 2 and 'T2 karsilik' in o)
        k, o = kosk('C4', sk, gk, '--t2_klasor', t2k)
        sina('K5b T2 hucresi §24.54 C4 degerleriyle ayni degilse DUR', k == 2 and '§24.54 C4' in o)
        eski_ref = A.REF_T2; A.REF_T2 = ref_kur(t2k)
        try:
            k, o = kosk('C4', sk, gk, '--t2_klasor', t2k)
        finally:
            A.REF_T2 = eski_ref
        sina('K5c C4 iki kilitli dosya, yeniden hesap (bootstrap, t, tukenen) ayni', k == 0 and o.count('ozet ile ayni') == 2)
        sina('K5d C4 yalniz W1000 ve iki dosya; t araligi, oran, Delta_T2 satiri, tukenen',
             'W2000' not in o and 'bellekli.json' not in o and '0.015625' not in o and o.count('GA90 (t, betimsel)') == 2
             and o.count('genislik orani') == 2 and o.count('Delta_T2 Delta_kopya') == 2 and o.count('tukenen denge') == 2)
        dd = {x: json.load(open(os.path.join(sk, f'istila_s5_lam{x:g}_belleksiz.json')))['ozet']['W1000'] for x in A.KILITLI}
        tt = {x: json.load(open(os.path.join(t2k, f'istila_lam{x:g}_belleksiz.json')))['ozet']['W1000'] for x in A.KILITLI}
        bek = [A.k1_satir(dd[x]['Delta_GA90'], tt[x]['Delta_GA90'][1], dd[x]['GA90_genislik'], tt[x]['GA90_genislik']) for x in A.KILITLI]
        sina('K5e C4 K1 satirlari beklenen hesapla ayni ve ortak karar', all(f'K1 satir {b} (bootstrap)' in o for b in bek)
             and (('KARISIK' in o) == (bek[0] != bek[1])), str(bek))
        sina('K5f sahte veride kilitli satirlar 0\'i iceren ve > 0', bek[1] == '1' and bek[0] in ('2', '2g', '3'), str(bek))
        def ozet_t(o): o['ozet']['W1000']['Delta_GA90_t'][0] += 1e-6
        sk4, gk4, _, t2k4 = kur_kopya(os.path.join(t, 'K7'), degistir={'istila_s5_lam4_belleksiz': ozet_t})
        A.REF_T2 = ref_kur(t2k4)
        try:
            k, o = kosk('C4', sk4, gk4, '--t2_klasor', t2k4)
        finally:
            A.REF_T2 = eski_ref
        sina('K7 ozetin t araligi bozuk -> DUR', k == 2 and 'bootstrap, t, tukenen' in o)
        sk5, gk5, _, t2k5 = kur_kopya(os.path.join(t, 'K9'), tuken=['istila_s5_lam0.00390625_belleksiz'])
        A.REF_T2 = ref_kur(t2k5)
        try:
            k, o = kosk('C4', sk5, gk5, '--t2_klasor', t2k5)
            k9, o9 = kosk('C5', sk5, gk5, '--t2_klasor', t2k5)
        finally:
            A.REF_T2 = eski_ref
        sina('K9a tukenen denge varsa Delta_kopya - Delta_T2 yazilmaz; yoksa yazilir',
             k == 0 and o.count('yazilmaz (tukenen denge var') == 1 and o.count('(iki hucrede tukenen 0)') == 1)
        sina('K9b C5 14 hucre, t ve tukenen, fark tablosu', k9 == 0 and o9.count('W3000:') == 14 and o9.count('t GA90') == 42
             and 'Delta_kopya - Delta_T2, W = 1000' in o9 and '0.00390625 belleksiz: yazilmaz' in o9 and 'VERI SONRASI' in o9)
        # K6 k1_satir dallari (genislik esigi kesin buyuk)
        sina('K6 k1_satir dallari', A.k1_satir([0.1, 0.3], -1, 0.2, 0.3) == '1' and A.k1_satir([-0.3, -0.1], -1, 0.2, 0.3) == '4'
             and A.k1_satir([-0.1, 0.1], -1.0, 0.6, 0.3) == '2' and A.k1_satir([-0.1, 0.1], -1.0, 0.6000001, 0.3) == '2g'
             and A.k1_satir([-0.1, 0.1], 0.2, 0.2, 0.3) == '3' and A.k1_satir([float('nan')] * 2, -1, 0.2, 0.3) == 'tanimsiz'
             and A.k1_satir([0.0, 0.1], -1, 0.1, 0.3) == '2')
        # K10-K12 o6_istila.py ile tutarlilik (jax gerekmez: kaynak metinden)
        oi = os.path.join(BURA, 'o6_istila.py')
        import ast
        agac = ast.parse(open(oi, encoding='utf-8').read())
        T95_oi = [ast.literal_eval(n.value) for n in agac.body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'T95'][0]
        try:
            from scipy.stats import t as _t
            sc = all(abs(A.T95[d - 1] - _t.ppf(0.95, d)) < 1e-10 for d in range(1, 48))
        except ImportError:
            sc = True
        sina('K10 T95 o6_istila.py ile ayni (ve scipy varsa onunla)', tuple(T95_oi) == A.T95 and sc)
        ayni_f = all(kaynak_fonk(oi, ad) == kaynak_fonk(os.path.abspath(__file__), ad2)
                     for ad, ad2 in (('t_ga', 't_ga'), ('tukenen', 'tukenen'), ('r_hat', 'r_hat'), ('r_istila', 'r_istila'),
                                     ('bootstrap_ga', 'bootstrap_ga')))
        oz_oi = kaynak_fonk(oi, 'ozet'); oz_t = kaynak_fonk(os.path.abspath(__file__), 'ozet3')
        sina('K11 sahte dosyalari ureten islevler o6_istila.py surum 3\'unkilerle ayni (ast)', ayni_f and oz_oi == oz_t.replace("name='ozet3'", "name='ozet'"))
        sina('K12 KOD_KOPYA o6_istila.py ve kunye_ortak.py ozeti klasordeki dosyalarla ayni', A.KOD_KOPYA['o6_istila.py'] == A.sha16(oi)
             and A.KOD_KOPYA['kunye_ortak.py'] == A.sha16(os.path.join(BURA, 'kunye_ortak.py')))
        # K13 gercek ureticinin bicimi (A1): alan listeleri o6_istila.py kaynagindan (ast), sahte kunye bunlarla kurulu
        def sabit(ad):
            return [ast.literal_eval(n.value) for n in agac.body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == ad][0]
        sina('K13a KOSUL_KOPYA = o6_istila.KOSUL_ANAHTARLARI; ORTAM = o6_istila.ORTAM_ALANLARI; PARCA_DOSYASI, EN_COK_PARCA, BIRIM_SAAT ayni',
             tuple(sabit('KOSUL_ANAHTARLARI')) == A.KOSUL_KOPYA and tuple(sabit('ORTAM_ALANLARI')) == A.ORTAM
             and sabit('PARCA_DOSYASI') == A.PARCA_DOSYASI and sabit('EN_COK_PARCA') == A.EN_COK_PARCA and sabit('BIRIM_SAAT') == A.BIRIM_SAAT
             and sabit('SURUM') == A.SABIT_KOPYA['surum'])
        kk = json.load(open(os.path.join(sk, 'istila_s5_lam4_belleksiz.json')))['kosul']
        sina('K13b sahte kunye anahtarlari uretici listesiyle ayni (fazla ya da eksik yok)', set(kk) == set(sabit('KOSUL_ANAHTARLARI')))
        pk = json.load(open(os.path.join(sk, 'parcalar_s5.json')))[0]
        sina('K13c sahte parca kaydi Parcalar.baslat alanlariyla ayni', set(pk) == {'no', 'baslama_utc', 'son_utc', 'sure_s', 'argv'}
             | set(sabit('ORTAM_ALANLARI')) and 'self.kayit = dict(no=len(liste) + 1, baslama_utc=simdi(), son_utc=simdi(), sure_s=0.0, '
             'argv=self.argv,' in open(oi, encoding='utf-8').read())
        # K15 kapi kaydi sarti (surum 4; §24.95 B, D-020 Ek m. 2, D-021 Ek m. 1)
        k, o = kosk('C2', sk, gk)
        sina('K15a C2 once kapi kaydi: 1 kayit, 1 parca bire bir, eklenti kaydi gecti', k == 0
             and 'kapi kaydi: 1 kayit, 1 parca bire bir' in o and "eklenti kayitlari ['eklenti_" in o, o[:400])
        sina('K15b KAPI_DOSYASI kapi_J4 ile ayni; BEKLENEN_KAPI_OKUMA klasordeki kapi_okuma.py ozeti',
             A.KAPI_DOSYASI == KJ.KAPI_DOSYASI and A.BEKLENEN_KAPI_OKUMA == A.sha16(os.path.join(BURA, 'kapi_okuma.py')))
        kp = os.path.join(sk, 'j4_kapi.json'); asil_k = open(kp).read(); os.remove(kp)
        k, o = kosk('C2', sk, gk); k4, o4 = kosk('C4', sk, gk, '--t2_klasor', t2k)
        sina('K15c j4_kapi.json yok -> C2 ve C4 DUR', k == 2 and k4 == 2 and 'kapi kaydi: j4_kapi.json yok' in o
             and 'kapi kaydi: j4_kapi.json yok' in o4)
        open(kp, 'w').write(asil_k)
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                A.main(['--tani', 'T2kopya', '--basamak', 'C4', '--klasor', sk, '--girdi', gk, '--jax', '0.12.9']); ke = 0
        except SystemExit as e:
            ke = e.code
        sina('K15d --eklenti olmadan C4 reddedilir', ke == 2)
        bos = os.path.join(t, 'bos_ek'); os.makedirs(bos)
        k, o = kosk('C2', sk, gk, '--eklenti', bos)
        sina('K15e kapi oturumunda eklenti kaydi yok -> DUR', k == 2 and 'eklenti kaydı yok' in o)
        pj = os.path.join(sk, 'parcalar_s5.json'); asil_p = open(pj).read()
        p2 = json.loads(asil_p) + [dict(json.loads(asil_p)[0], no=2, baslama_utc='2026-12-20T10:00:00+00:00')]
        json.dump(p2, open(pj, 'w'))
        k, o = kosk('C2', sk, gk)
        sina('K15f ikinci parca kapisiz (bitisli kayittan sonra) -> DUR', k == 2 and 'kapısız' in o, o[-200:])
        KAPI_B = TK.kapi_listesi(LJA, [dict(utc='2026-12-20T02:09:00+00:00', oturum='ot-a', bitis='2026-12-20T09:01:00+00:00',
                                            cikis=0, kucuk=False),
                                       dict(utc='2026-12-20T09:59:00+00:00', oturum='ot-b', bitis='2026-12-20T11:00:00+00:00',
                                            cikis=0, kucuk=False)], 'o6_istila.py')
        json.dump(KAPI_B, open(kp, 'w'))
        k, o = kosk('C2', sk, gk)
        sina('K15g ikinci parca kendi kapi kaydiyla (ikinci oturum, eklenti gecti) -> gecer', k == 0
             and 'kapi kaydi: 2 kayit, 2 parca bire bir' in o, o[:300])
        json.dump(json.loads(asil_p)[:1] + [dict(json.loads(asil_p)[0], no=2, baslama_utc='2026-12-20T09:00:00+00:00')], open(pj, 'w'))
        k, o = kosk('C2', sk, gk)
        sina('K15h bir kapi penceresinde iki parca -> DUR (bire bir)', k == 2 and 'bire bir' in o, o[-200:])
        json.dump([dict(json.loads(asil_p)[0], baslama_utc='2026-12-20T01:00:00+00:00')], open(pj, 'w'))
        open(kp, 'w').write(asil_k)
        k, o = kosk('C2', sk, gk)
        sina('K15i parca kapi kaydindan once -> DUR (kapisiz)', k == 2 and 'kapısız' in o, o[-200:])
        open(pj, 'w').write(asil_p)
        # K16 surum 5'in iki butunluk satiri (§24.122 B, C)
        yk = os.path.join(sk, 'kapi_kisa_ufuk.json'); asil = open(yk).read(); kd = json.loads(asil)
        k, o = kosk('C2', sk, gk)
        import ast
        ky = open(oi, encoding='utf-8').read()
        sina('K16a satirlar geciyor ve yaziliyor; sabitler o6_istila.py ile ayni; kapi kaydinin alanlari kaynakta', k == 0 and 'kisa ufuk kapisi gecti' in o and o.count('1.00000 (gecti)') == 14
             and sabit('KAPI_KAYDI') == A.KISA_KAYDI and sabit('ORAN_SINIRI') == A.ORAN_SINIRI and sabit('YOL') == 'toplu' and sabit('GECERSIZ') == 'GECERSIZ_'
             and A.KOD_KOPYA['kapi_kisa.py'] == A.sha16(os.path.join(BURA, 'kapi_kisa.py')) and A.V11_OZETI == A.sha16(os.path.join(BURA, 'o6_jax_e_v11.py'))
             and "k = dict(surum=KK.SURUM, yol=YOL, kod=kod, ortam=oa, kucuk=bool(kucuk), denemeler=[], karar=None, oran={})" in ky, o[:300])
        def dur(ad, beklenen, **deg):
            open(yk, 'w').write(json.dumps(dict(kd, **deg))); q = [kosk(b, sk, gk, *(['--t2_klasor', t2k] if b != 'C2' else [])) for b in ('C2', 'C4', 'C5')]
            open(yk, 'w').write(asil); sina(f'K16b {ad} -> C2, C4, C5 DUR; hicbir sonuc yazilmaz', all(x[0] == 2 and beklenen in x[1] and 'Delta_ort' not in x[1] and 'GA90 [' not in x[1] for x in q), q[1][1][-200:])
        dur('kapi baslamaz', 'karar', karar='baslamaz'); dur('kapi karari yok', 'karar', karar=None); dur('kapi kucuk', 'kucuk', kucuk=True)
        dur('kapi kod ozeti farkli', 'kod', kod=dict(kd['kod'], **{'kapi_kisa.py': 'x'})); dur('kapi ortami farkli', 'ortam', ortam=dict(ORT, jax_surumu='0'))
        dur('hucre ortami kapininkinden farkli', 'ortam kisa ufuk', ortam=dict(ORT, numpy_surumu='0')); dur('oran satiri eksik', 'oran satirlari', oran={})
        dur('kayitta baska oran', 'ayni degil', oran=dict(kd['oran'], istila_s5_lam4_belleksiz=dict(kd['oran']['istila_s5_lam4_belleksiz'], oran=1.001)))
        open(yk, 'w').write(json.dumps(dict(kd, karar='gecti_sinirli', neden=['x']))); k, o = kosk('C2', sk, gk); open(yk, 'w').write(asil)
        sina('K16c gecti_sinirli acilir, sinirlilik yazilir', k == 0 and "gecti_sinirli ['x']" in o)
        os.rename(yk, yk + '_'); k, o = kosk('C4', sk, gk, '--t2_klasor', t2k); os.rename(yk + '_', yk)
        sina('K16d kapi kaydi yok -> DUR', k == 2 and 'kapi_kisa_ufuk.json yok' in o)
        g_ = os.path.join(sk, 'GECERSIZ_istila_s5_lam1_bellekli.json'); open(g_, 'w').write('acilirsa hata'); k, o = kosk('C4', sk, gk, '--t2_klasor', t2k); os.remove(g_)
        sina('K16e GECERSIZ_ dosya -> DUR', k == 2 and 'GECERSIZ_' in o)
        def oran_boz(ob, kac=48, kat=1.02, yeniden=True):
            for e in ob['dengeler'][:kac]: e['kontrol']['seri']['n'] = [[g[0]] + [[a, b * kat] for a, b in g[1:]] for g in e['kontrol']['seri']['n']]
            if yeniden: ob['kopya_orani'] = json.loads(json.dumps(kopya_orani(ob['dengeler'], 48)))
        def az(ob, n):
            for e in ob['dengeler'][n:]: e['disarida'] = 'x'
            ob['kopya_orani'] = json.loads(json.dumps(kopya_orani(ob['dengeler'], 48))); ob['ozet'] = json.loads(json.dumps(ozet3(ob['dengeler'], AYAR, ('kontrol', 'sinanan'))))
        for no, ad, f, bek in (('f', 'oran DUR', oran_boz, 'kopya orani DUR'), ('g', 'seri ile oran uyusmuyor', lambda ob: oran_boz(ob, yeniden=False), 'yeniden hesapla'),
                               ('h', 'satir yok', lambda ob: ob.update(kopya_orani=None), 'kopya_orani yok')):
            s6, g6, _, t6 = kur_kopya(os.path.join(t, 'K16' + no), degistir={'istila_s5_lam1_bellekli': f}); k, o = kosk('C4', s6, g6, '--t2_klasor', t6)
            sina(f'K16{no} {ad} (kilitli olmayan tek hucrede) -> kilitli hucreler de acilmaz', k == 2 and bek in o and 'Delta_ort' not in o, o[-200:])
        for n, kapa in ((23, True), (24, False)):
            s6, g6, _, t6 = kur_kopya(os.path.join(t, f'K16i{n}'), degistir={'istila_s5_lam4_belleksiz': lambda ob, n=n: az(ob, n)}); A.REF_T2 = ref_kur(t6)
            try:
                k, o = kosk('C4', s6, g6, '--t2_klasor', t6); k5, o5 = kosk('C5', s6, g6, '--t2_klasor', t6)
            finally:
                A.REF_T2 = eski_ref
            sina(f'K16i {n} denge: ' + ('o hucre okunmaz, obur kilitli hucre okunur' if kapa else 'okunur'), k == k5 == 0 and ('denetlenemedi -> okunmaz' in o) == kapa and o.count('K1 satir') == 2 - kapa
                 and ('denetlenemedi, girmez' in o5) == kapa, o[-300:])
    finally:
        shutil.rmtree(t)
    gecen = sum(s for _, s in SONUC)
    print(f'{gecen}/{len(SONUC)}')
    return 0 if gecen == len(SONUC) else 1


if __name__ == '__main__':
    sys.exit(main())
