"""o6_onkosul.py sınamaları (sentetik seriler; gerçek rekabet verisi kullanılmaz). Çalıştırma: python test_o6_onkosul.py
Sürüm 2 (3 Aralık 2026; §24.40 E): 11 sınamaya 7 sınama eklendi (Gemini 7 Mesaj 3 bulguları ve mutasyon denetimi).
surum1_ile_birebir için aynı klasörde o6_onkosul_v1.py (`e1a44d6fb09a7e41`) gerekir."""
import math, copy
import numpy as np
import o6_onkosul as ok

N0, ADIM = 100, 20000


def takvim(adim=ADIM, gozlem=1000, ince=100, ince_sure=2000):
    """o6_degerC._gozlem_takvimi'nin kopyası; birikimli gözlem anları."""
    t, out = 0, []
    while t < adim:
        d = ince if t < min(ince_sure, adim) else gozlem
        d = min(d, adim - t); t += d; out.append(t)
    return out


def _r_degerC(nA, nB, n0, t):   # o6_degerC.py sürüm 6'daki tanımın birebir kopyası (np ile)
    return (np.log(max(nA, 0.5) / n0) - np.log(max(nB, 0.5) / n0)) / (t / 1000)


def kayit(tohum, nA, nB):
    """asama_rekabet'in bir tohum için yazdığı sözlük (aynı hesapla)."""
    zs = takvim(); seri = [(z, int(a), int(b)) for z, a, b in zip(zs, nA, nB)]
    _, a, b = seri[-1]
    okk = [i for i, (_, x, y) in enumerate(seri) if x >= 10 and y >= 10]
    r_on = _r_degerC(seri[okk[-1]][1], seri[okk[-1]][2], N0, seri[okk[-1]][0]) if okk else float('nan')
    return dict(tohum=tohum, r_1000adim=float(_r_degerC(a, b, N0, ADIM)), r_tukenme_oncesi=float(r_on),
                tukenme=bool(min(a, b) == 0), seri=[list(x) for x in seri])


def seri_sabit(a, b):
    n = len(takvim()); return [a] * n, [b] * n


def seri_tukenme(t_son, yuksek=300, kalan=12):
    """B grubu t_son anına kadar `kalan` canlıda, sonra 0."""
    zs = takvim(); return [yuksek] * len(zs), [kalan if z <= t_son else 0 for z in zs]


def rek(bb, kendi):
    return dict(bellekli_belleksiz=dict(tohumlar=bb), denetim_kendisiyle=dict(tohumlar=kendi))


SINAMALAR = []


def sinama(f): SINAMALAR.append(f); return f


@sinama
def r_ayni():
    for a, b, t in [(300, 12, 300), (0, 250, 20000), (5, 0, 1000), (100, 100, 700)]:
        assert abs(ok._r(a, b, N0, t) - float(_r_degerC(a, b, N0, t))) < 1e-12


@sinama
def takvim_bilinen():
    z = takvim(); assert z[:3] == [100, 200, 300] and z[19] == 2000 and z[20] == 3000 and z[-1] == 20000 and len(z) == 38


@sinama
def tukenmesiz_iki_kural_ayni():
    bb = [kayit(t, *seri_sabit(260, 240)) for t in (777, 778, 779)]
    kd = [kayit(t, *seri_sabit(250 + d, 250)) for t, d in zip((777, 778, 779), (3, -5, 1))]
    r = ok.analiz(rek(bb, kd))
    e_eski = r['eski']['esik']
    for b, y in r['yeni'].items():
        for g in y['goletler']:
            assert g['t_yildiz'] == ADIM and abs(g['esik'] - e_eski) < 1e-12, b
    assert r['iki_kural_ayni']


@sinama
def tukenmede_t_yildiz_ve_esik():
    # bellekli–belleksiz: B grubu 300. adımdan sonra tükeniyor; t* = 300
    bb = [kayit(t, *seri_tukenme(300)) for t in (777, 778, 779)]
    # kendisiyle: 300. adımda büyük sapma, 20 000'de küçük (kısa pencerede sürüklenme büyük)
    zs = takvim()
    def kend(sap):
        return [250 + (sap if z <= 300 else 2) for z in zs], [250 - (sap if z <= 300 else 2) for z in zs]
    kd = [kayit(t, *kend(s)) for t, s in zip((777, 778, 779), (40, 10, 25))]
    r = ok.analiz(rek(bb, kd))
    y = r['yeni']['metin/metin']
    for g in y['goletler']:
        assert g['t_yildiz'] == 300 and g['kaynak'] == 'r_tukenme_oncesi'
    beklenen = abs(ok._r(290, 210, N0, 300))
    assert abs(y['goletler'][0]['esik'] - beklenen) < 1e-12
    assert r['eski']['esik'] < beklenen / 10          # eski eşik 20 000 adımlık pencerede küçük


@sinama
def eski_ve_yeni_ayrisabilir():
    # bellekli 300. adımda kazanıyor ama küçük farkla: eski kuralda geçer, yenide geçmez
    zs = takvim()
    bbA = [260 for _ in zs]; bbB = [200 if z <= 300 else 0 for z in zs]
    bb = [kayit(t, bbA, bbB) for t in (777, 778, 779)]
    kd = [kayit(t, [250 + (60 if z <= 300 else 1) for z in zs], [250 - (60 if z <= 300 else 1) for z in zs])
          for t in (777, 778, 779)]
    r = ok.analiz(rek(bb, kd))
    assert r['karar_eski'] and not r['karar_birincil'] and not r['iki_kural_ayni']
    assert not r['yeni']['metin/metin']['gecti']


@sinama
def r_tukenme_oncesi_tanimsiz():
    zs = takvim(); a = [300] * len(zs); b = [5] * len(zs); b[-1] = 0     # ilk gözlemden beri < 10
    bb = [kayit(t, a, b) for t in (777, 778, 779)]
    assert math.isnan(bb[0]['r_tukenme_oncesi'])
    kd = [kayit(t, *seri_sabit(250, 250)) for t in (777, 778, 779)]
    r = ok.analiz(rek(bb, kd))
    for y in r['yeni'].values():
        for g in y['goletler']:
            assert g['t_yildiz'] == ADIM and g['kaynak'].startswith('r_1000adim')
    assert r['eski']['goletler'][0]['kaynak'].startswith('r_1000adim')


@sinama
def metin_ilke_farki():
    # tükenme yok ama dönem sonunda B grubu 4 canlı: 'metin' r_1000adim (t* = 20 000), 'ilke' son ≥10 gözlem
    zs = takvim(); a = [300] * len(zs); b = [12 if z <= 5000 else 4 for z in zs]
    bb = [kayit(t, a, b) for t in (777, 778, 779)]
    assert not bb[0]['tukenme']
    kd = [kayit(t, *seri_sabit(252, 248)) for t in (777, 778, 779)]
    r = ok.analiz(rek(bb, kd))
    assert r['yeni']['metin/metin']['goletler'][0]['t_yildiz'] == ADIM
    assert r['yeni']['ilke/metin']['goletler'][0]['t_yildiz'] == 5000
    assert r['eski']['goletler'][0]['kaynak'] == 'r_tukenme_oncesi'    # R16-3 tükenme bayrağına bakmaz


@sinama
def esik_metin_golet_farki():
    # t*'lar göletten gölete farklı; 'golet' eşiği her t*'da üç kendi yarışının en büyüğü
    zs = takvim()
    bb = [kayit(777, *seri_tukenme(200)), kayit(778, *seri_tukenme(1500)), kayit(779, *seri_tukenme(200))]
    def kend(t_sap, sap):
        return [250 + (sap if z == t_sap else 0) for z in zs], [250 - (sap if z == t_sap else 0) for z in zs]
    kd = [kayit(777, *kend(1500, 50)), kayit(778, *seri_sabit(250, 250)), kayit(779, *seri_sabit(250, 250))]
    r = ok.analiz(rek(bb, kd))
    m = r['yeni']['metin/metin']['goletler']; g = r['yeni']['metin/golet']['goletler']
    assert m[1]['esik'] == 0.0                                   # r_kendi_i(t*_i) hepsi 0
    assert abs(g[1]['esik'] - abs(ok._r(300, 200, N0, 1500))) < 1e-12   # 777'nin 1500'deki sapması


@sinama
def kayit_uyusmazligi_yakalanir():
    bb = [kayit(t, *seri_tukenme(300)) for t in (777, 778, 779)]
    kd = [kayit(t, *seri_sabit(250, 250)) for t in (777, 778, 779)]
    bozuk = copy.deepcopy(bb); bozuk[1]['r_tukenme_oncesi'] += 0.01
    try:
        ok.analiz(rek(bozuk, kd)); raise AssertionError('yakalanmadı')
    except ValueError:
        pass
    bozuk = copy.deepcopy(kd); bozuk[2]['seri'][5][0] += 1
    try:
        ok.analiz(rek(bb, bozuk)); raise AssertionError('yakalanmadı')
    except ValueError:
        pass
    bozuk = copy.deepcopy(kd); bozuk[0]['tohum'] = 780
    try:
        ok.analiz(rek(bb, bozuk)); raise AssertionError('yakalanmadı')
    except ValueError:
        pass


@sinama
def kesin_buyukluk():
    # eşitlikte geçmez (">" kuralı)
    bb = [kayit(t, *seri_sabit(260, 240)) for t in (777, 778, 779)]
    kd = [kayit(t, *seri_sabit(260, 240)) for t in (777, 778, 779)]
    r = ok.analiz(rek(bb, kd))
    assert not r['karar_eski'] and not r['karar_birincil']


@sinama
def json_gidip_donus():
    import json, tempfile, os, subprocess, sys
    bb = [kayit(t, *seri_tukenme(300)) for t in (777, 778, 779)]
    kd = [kayit(t, *seri_sabit(251, 249)) for t in (777, 778, 779)]
    d = tempfile.mkdtemp(); f = os.path.join(d, 'rekabet_sentetik.json'); o = os.path.join(d, 'out.json')
    json.dump(dict(rek(bb, kd), bellekli_kaynak='sentetik'), open(f, 'w'))
    subprocess.run([sys.executable, '-I', os.path.join(os.path.dirname(os.path.abspath(ok.__file__)), 'o6_onkosul.py'),
                    f, '--cikti', o], check=True, capture_output=True)
    assert json.load(open(o))['birincil'] == 'ilke/golet'


# ------------------------------------------------------------------ sürüm 2 sınamaları (§24.40 E)
def _rk(seri, t):
    for z, a, b in seri:
        if z == t:
            return ok._r(a, b, N0, t)


@sinama
def kismi_gecis():
    # iki gölet açıkça geçer, üçüncüsü eşiğin altında kalır: karar GEÇMEDİ (all, any değil)
    bb = [kayit(777, *seri_tukenme(300)), kayit(778, *seri_tukenme(300)), kayit(779, *seri_sabit(251, 249))]
    kd = [kayit(t, *seri_sabit(252, 248)) for t in (777, 778, 779)]
    r = ok.analiz(rek(bb, kd))
    assert [g['gecti'] for g in r['yeni']['ilke/golet']['goletler']] == [True, True, False]
    assert [g['gecti'] for g in r['eski']['goletler']] == [True, True, False]
    assert not r['karar_birincil'] and not r['karar_eski']
    for y in r['yeni'].values():
        assert not y['gecti']


@sinama
def negatif_v():
    # belleksiz açıkça kazanır (|v| eşikten çok büyük ama v < 0): hiçbir biçimde geçmez
    zs = takvim(); a = [12 if z <= 300 else 0 for z in zs]; b = [300] * len(zs)
    bb = [kayit(t, a, b) for t in (777, 778, 779)]
    kd = [kayit(t, *seri_sabit(251, 249)) for t in (777, 778, 779)]
    r = ok.analiz(rek(bb, kd))
    assert all(g['deger'] < 0 and abs(g['deger']) > g['esik'] for g in r['yeni']['ilke/golet']['goletler'])
    assert not r['karar_birincil'] and not r['karar_eski']
    for y in r['yeni'].values():
        assert not any(g['gecti'] for g in y['goletler'])


@sinama
def kendi_kayit_bozuk():
    bb = [kayit(t, *seri_tukenme(300)) for t in (777, 778, 779)]
    kd = [kayit(t, *seri_sabit(252, 248)) for t in (777, 778, 779)]
    for alan, bozma in (('r_1000adim', lambda x: x + 5.0), ('r_tukenme_oncesi', lambda x: x + 0.01),
                        ('tukenme', lambda x: not x)):
        bozuk = copy.deepcopy(kd); bozuk[0][alan] = bozma(bozuk[0][alan])
        try:
            ok.analiz(rek(bb, bozuk)); raise AssertionError(f'kendisiyle yarışta bozuk {alan} yakalanmadı')
        except ValueError:
            pass


@sinama
def ilke_golet_farkli_tstar():
    # birincil biçim: üç farklı t* (tükenme 200; tükenmesiz ama son < 10, son ≥ 10 gözlem 5000; tükenmesiz 20 000)
    zs = takvim()
    b2 = [12 if z <= 5000 else 4 for z in zs]
    bb = [kayit(777, *seri_tukenme(200)), kayit(778, [300] * len(zs), b2), kayit(779, *seri_sabit(262, 238))]
    kd = [kayit(777, [250 + (20 if z <= 1000 else 3) for z in zs], [250 - (20 if z <= 1000 else 3) for z in zs]),
          kayit(778, [250 + (5 if z <= 6000 else 1) for z in zs], [250 - (5 if z <= 6000 else 1) for z in zs]),
          kayit(779, *seri_sabit(251, 249))]
    r = ok.analiz(rek(bb, kd))
    g = r['yeni']['ilke/golet']['goletler']
    assert [x['t_yildiz'] for x in g] == [200, 5000, ADIM]
    for i, x in enumerate(g):
        beklenen = max(abs(_rk(k['seri'], x['t_yildiz'])) for k in kd)
        assert abs(x['esik'] - beklenen) < 1e-12 and x['gecti'] == (x['deger'] > beklenen)
    assert r['yeni']['metin/golet']['goletler'][1]['t_yildiz'] == ADIM     # 'metin' tükenmesizde dönem sonu


@sinama
def denetimde_tukenme():
    # kendisiyle yarışta bir grup t* anında 0 canlıda: 0,5 düzeltmesiyle büyük eşik; geçmez
    zs = takvim()
    bb = [kayit(t, *seri_tukenme(300)) for t in (777, 778, 779)]
    kd = [kayit(777, *seri_sabit(250, 250)), kayit(778, [250] * len(zs), [0 if z >= 300 else 250 for z in zs]),
          kayit(779, *seri_sabit(250, 250))]
    assert kd[1]['tukenme']
    r = ok.analiz(rek(bb, kd))
    beklenen = abs(ok._r(250, 0, N0, 300))
    for x in r['yeni']['ilke/golet']['goletler']:
        assert x['t_yildiz'] == 300 and abs(x['esik'] - beklenen) < 1e-12 and not x['gecti']
    assert not r['karar_birincil']


@sinama
def surum1_ile_birebir():
    # geçerli (o6_degerC'nin yazacağı türden) rastgele girdilerde sürüm 2 = sürüm 1
    import json, importlib.util, os
    yol = os.path.join(os.path.dirname(os.path.abspath(ok.__file__)), 'o6_onkosul_v1.py')
    sp = importlib.util.spec_from_file_location('o6_onkosul_v1', yol); v1 = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(v1)
    rng = np.random.default_rng(2026); zs = takvim()
    kararlar = set()
    for _ in range(300):
        kay = rng.uniform(0, 12)                    # bellekli–belleksiz yarışında A'ya adım başına üstünlük (çeşitli kararlar için)
        def seri(d=0.0):
            a = np.maximum(0, 100 + np.cumsum(rng.integers(-15, 16, len(zs)) + d)).astype(int)
            b = np.maximum(0, 100 + np.cumsum(rng.integers(-15, 16, len(zs)) - d)).astype(int)
            for x in (a, b):                       # tükenen grup geri dönmez
                k = np.argmax(x == 0) if (x == 0).any() else None
                if k is not None: x[k:] = 0
            return list(a), list(b)
        bb = [kayit(t, *seri(kay)) for t in (777, 778, 779)]; kd = [kayit(t, *seri()) for t in (777, 778, 779)]
        r1 = v1.analiz(rek(bb, kd))
        assert json.dumps(r1, sort_keys=True) == json.dumps(ok.analiz(rek(bb, kd)), sort_keys=True)
        kararlar.add((r1['karar_birincil'], r1['karar_eski']))
    assert len(kararlar) >= 3, kararlar           # geçen, kalan ve iki kuralın ayrıştığı durumlar örneklendi


@sinama
def mutasyonlar_yakalanir():
    # §24.40 E: 11 sınamanın kaçırdığı üç hata ve sürüm 1'in doğrulama açığı artık yakalanıyor
    global ok
    import os, types
    kaynak = open(os.path.join(os.path.dirname(os.path.abspath(ok.__file__)), 'o6_onkosul.py'), encoding='utf-8').read()
    mutantlar = {
        'yeni_any': ("gecti=all(g['gecti'] for g in gol)", "gecti=any(g['gecti'] for g in gol)"),
        'eski_any': ("gecti=all(v > e for v, _, _ in vs)", "gecti=any(v > e for v, _, _ in vs)"),
        'abs_v': ("gecti=bool(vs[i][0] > es[i])", "gecti=bool(abs(vs[i][0]) > es[i])"),
        'kendi_dogrulamasiz': ("        bb_degeri(k, n0, adim)\n", "        pass\n"),
    }
    asil = ok
    try:
        for ad, (a, b) in mutantlar.items():
            assert kaynak.count(a) == 1, ad
            m = types.ModuleType('mutant_' + ad); exec(compile(kaynak.replace(a, b), ad, 'exec'), m.__dict__)
            ok = m; yakalandi = False
            for f in (kismi_gecis, negatif_v, kendi_kayit_bozuk):
                try:
                    f()
                except AssertionError:
                    yakalandi = True
            assert yakalandi, f'mutant yakalanmadı: {ad}'
    finally:
        ok = asil


if __name__ == '__main__':
    n = 0
    for f in SINAMALAR:
        f(); n += 1; print('geçti:', f.__name__)
    print(f'{n}/{len(SINAMALAR)}')
