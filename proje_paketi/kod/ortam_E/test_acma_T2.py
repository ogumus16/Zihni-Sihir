"""acma_T2.py sinamalari: sahte kucuk dosyalarla (sonuc verisi degildir). python3 test_acma_T2.py"""
import io, json, math, os, shutil, subprocess, sys, tempfile, contextlib
import numpy as np

BURA = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BURA)
import acma_T2 as A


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
            k = dict(halka='A0B0', tani='T2', surum=2, motor_surumu=10, kod=dict(A.KOD), girdi={gad: A.sha16(os.path.join(gk, gad))},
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


def kos(basamak, sk, gk):
    tampon = io.StringIO()
    with contextlib.redirect_stdout(tampon):
        kod = A.main(['--basamak', basamak, '--klasor', sk, '--girdi', gk])
    return kod, tampon.getvalue()


SONUC = []


def sina(ad, kosul):
    SONUC.append((ad, bool(kosul)))
    print(('GECTI ' if kosul else 'KALDI ') + ad)


def main():
    t = tempfile.mkdtemp()
    try:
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
    finally:
        shutil.rmtree(t)
    gecen = sum(s for _, s in SONUC)
    print(f'{gecen}/{len(SONUC)}')
    return 0 if gecen == len(SONUC) else 1


if __name__ == '__main__':
    sys.exit(main())
