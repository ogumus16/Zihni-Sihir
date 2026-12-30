"""Ekim sınamasının tasarım hesapları (§24.141). Sürüm 1, 30 Aralık 2026. Yardımcı; proje verisi okumaz, karar vermez.

  guc     : "≥ 9 korundu, ≤ 3 kayboldu" ölçütünün olasılıkları (12 koşu)
  soy     : soy boyunca mutasyon sayısı: gerçek soy ↔ genomu rastgele canlıdan alan kol (motorun 'S' kipi);
            yaşa bağlı üremeli oyuncak nüfus, genom ve gölet yok
  yuruyus : nötr yürüyüş. El yazımı bellekli genoma K kuşaklık mutasyon eklenir (seçilim yok), standart sınamada
            G_tam ve G_zaman ölçülür. --genler hepsi: 122 genin hepsi; bellek: yalnızca bellek yolu (bellekli ailede
            serbest, belleksizde sıfır olan genler), geri kalan genom sabit. G_tam ≤ 0 ise G_zaman ölçülmez. A0B0 ayarı (sürüm 11 bayrakları kapalı): birincil biçime (A1B1) dokunmaz.
            Gölet 64 × 64 × 8 (ölçek için; veri değil); --parca i/n ile bölünür, satırlar json olarak yazılır.
  ozet    : yuruyus satırlarının özeti
"""
import argparse, glob, json, os, sys
import numpy as np

BURASI = os.path.dirname(os.path.abspath(__file__))
KUSAK = (0, 30, 100, 300, 1000); YURUYUS = 12; ESIK = 0.10


def guc():
    from scipy.stats import binom
    print('gerçek korunma oranı | "korundu" (≥9) | ayırt edilemedi | "kayboldu" (≤3)')
    for q in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95):
        a, b = 1 - binom.cdf(8, 12, q), binom.cdf(3, 12, q); print(f'{q:5.2f} | {a:.4f} | {1 - a - b:.4f} | {b:.4f}')


def _nufus(rng, bekle, olum, rastgele_verici, N=300, adim=40000):
    """Ölen her canlının yerine bir yavru. bekle: ilk üremeden önceki yaş; olum: adım başına ölüm olasılığı (yaştan bağımsız)
    ya da 'yasli' (sabit ömür). Döner: soy boyunca mutasyon sayısı / adım, doğum / (N · adım), ebeveynin ortalama yaşı."""
    yas = rng.integers(0, 1000, N).astype(float); mut = np.zeros(N); dogum = 0; eb = []
    for t in range(adim):
        yas += 1
        ol = np.flatnonzero(yas > 1000) if olum == 'yasli' else np.flatnonzero(rng.random(N) < olum)
        ureyen = np.flatnonzero(yas >= bekle)
        if len(ol) == 0 or len(ureyen) == 0: continue
        ebeveyn = rng.choice(ureyen, len(ol)); verici = rng.integers(0, N, len(ol)) if rastgele_verici else ebeveyn
        eb += list(yas[ebeveyn]); ym = mut[verici] + 1; mut[ol] = ym; yas[ol] = 0; dogum += len(ol)
        if rastgele_verici and t % 10 == 0: mut = mut[rng.permutation(N)]
    return mut.mean() / adim, dogum / (N * adim), float(np.mean(eb))


def soy():
    print('nüfus tipi | gerçek soy: kuşak (adım) | rastgele verici: kuşak | nüfus devri | ebeveyn yaşı | gen başına sd oranı')
    for ad, bekle, olum in (('sabit ölüm, hemen ürer', 1, 1 / 500), ('sabit ölüm, 500 adım bekler', 500, 1 / 500),
                            ('sabit ömür 1000, hemen ürer', 1, 'yasli')):
        g = np.array([_nufus(np.random.default_rng(i), bekle, olum, False) for i in range(4)]).mean(0)
        s = np.array([_nufus(np.random.default_rng(100 + i), bekle, olum, True) for i in range(4)]).mean(0)
        print(f'{ad} | {1 / g[0]:.0f} | {1 / s[0]:.0f} | {1 / g[1]:.0f} | {g[2]:.0f} | {np.sqrt(s[0] / g[0]):.2f}')


def yuruyus(parca, cikti, genler):
    sys.path.insert(0, os.path.join(BURASI, '..', 'ortam_E'))
    import o6_jax_e as oe, o6_degerC as dc
    t = oe.params_1b('E0', c_decay=0.002, src_R=6.0, shape=(64, 64, 8))   # küçük gölet: yalnızca hız için
    p = dict(t, uptake_kappa=oe.kappa_ref(t), perc_scale=1 / 16); q = dict(p, nmax=dc.NMAX_TEST); D = dc.duzen(p)
    G0 = dc.ema(p, D, 0.5, 0.05, 8, -1, 6, 1.0)        # |ağırlık| ≤ 8,59 olan bir bellekli filtre
    maske = np.zeros(D['GL'])
    maske[np.setdiff1d(D['serbest']['bellekli'], D['serbest']['belleksiz']) if genler == 'bellek' else slice(None)] = 1
    i, n = map(int, parca.split('/'))
    for y in range(YURUYUS):
        if y % n != i: continue
        rng = np.random.default_rng(9000 + y); G = G0.astype(np.float64).copy(); k0 = 0
        for K in KUSAK:
            if K == 0 and y > 0: continue
            G = G + rng.normal(0, p['mut_sd'] * np.sqrt(K - k0), len(G)) * maske if K > k0 else G; k0 = K
            X = G.astype(np.float32)[None].repeat(dc.N_KLON, 0)
            def g(**kw): return float(oe.standard_pond_test(q, X, steps=3000, seed=777, **kw)['G'])
            r = dict(genler=genler, y=y, K=K, tam=g()); r['zaman'] = g(ablate='zaman') if r['tam'] > 0 else None
            open(cikti, 'a').write(json.dumps(r) + '\n'); print(r, flush=True)


def ozet(kalip):
    r = [json.loads(s) for f in sorted(glob.glob(kalip)) for s in open(f)]
    g0 = next(x for x in r if x['K'] == 0)['tam']
    print('genler | K | n | yaşayan (G_tam > 0) | bellekli (yaşayan ve M > 0,10) | ortanca G_tam / başlangıç')
    for genler in ('hepsi', 'bellek'):
        for K in KUSAK:
            x = [a for a in r if a['K'] == K and a['genler'] == genler]
            if not x: continue
            m = [(a['tam'] - max(a['zaman'], 0)) / a['tam'] > ESIK for a in x if a['tam'] > 0]
            print(f"{genler} | {K} | {len(x)} | {len(m)} | {sum(m)} | {np.median([a['tam'] for a in x]) / g0:.2f}")


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('is_'); a.add_argument('--parca', default='0/1'); a.add_argument('--cikti', default='yuruyus.jsonl')
    a.add_argument('--genler', choices=('hepsi', 'bellek'), default='hepsi')
    a = a.parse_args()
    dict(guc=guc, soy=soy, yuruyus=lambda: yuruyus(a.parca, a.cikti, a.genler), ozet=lambda: ozet(a.cikti))[a.is_]()
