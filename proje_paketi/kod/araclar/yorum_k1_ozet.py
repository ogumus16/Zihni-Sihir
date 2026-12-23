"""Kademe 1 ana testinin betimsel özeti, bağımsız yorum paketi (P1) için (§24.112; D-023 m. 6.2). Sürüm 2, 23 Aralık 2026.
Yardımcı; yeni karar ya da ölçüt üretmez. Bütün ölçüler üç koşul için aynı biçimde; bütün p değerleri iki yönlü; koşullar
yalnızca X1–X3 adıyla yazılır (sıra --sira ile). Girdi: sonuclar3b (90 json, 90 npz). Tohum değerleri çıktıya yazılmaz.
Sürüm 2 (D-024 m. 3 S2, S3 ve Ek m. 4): iliski, K'nin P_iç ve P_ağırlık dışındaki bütün ölçülerle Spearman ilişkisi (yalnızca uyku
değil); pay05, son kayıtta nüfus ortalaması payı 0,5'i aşan koşu sayısı, dört beslenme yolu için. Öbür çıktılar sürüm 1 ile aynı.
python3 yorum_k1_ozet.py --klasor <sonuclar3b> --sira S,0,I --cikti ozet.json"""
import argparse, itertools, json, os
import numpy as np
from scipy import stats

TOHUM = range(1, 31)
ADIMLAR = (1000, 50_000, 200_000, 500_000, 1_000_000)


def oku(k, c):
    out = []
    for s in TOHUM:
        with open(os.path.join(k, f'{c}_{s}.json')) as f:
            r = json.load(f)
        assert r['condition'] == c and r['seed'] == s and r['log'][-1]['step'] == 1_000_000, (c, s)
        pos = np.load(os.path.join(k, f'{c}_{s}.npz'))['pos']
        t, L = r['tests'], r['log']; g = t['ctrl']['gain']; son = L[-1]
        o = lambda a: float(np.mean([x[a] for x in L[-100:]]))
        N = np.mean([x['N'] for x in L])
        out.append(dict(
            kazanc=g, hayatta=t['ctrl']['survival'], kazanc_ic=t['ablate']['gain'], kazanc_agirlik=t['freeze']['gain'],
            M_ic=(g - t['ablate']['gain']) / g, M_agirlik=(g - t['freeze']['gain']) / g,
            d_oran=son['eta'] - son['neutral'], uyku=son['asleep'], isik=son['photo'], kimyasal=son['chem'], les=son['het'],
            av=son['pred'], dip=float((pos[:, 2] >= 30).mean()), N=o('N'), E=o('E'),
            dogum=(L[-1]['births'] - L[-101]['births']) / o('N') / 100, oldurme=(L[-1]['kills'] - L[-101]['kills']) / o('N') / 100,
            kusak=L[-1]['births'] / N, tukenen=bool(r['extinct']), tavan=max(x['N'] for x in L) >= 0.98 * 3000,
            seyir={a: [next(x[b] for x in L if x['step'] >= a) for b in ('eta', 'neutral')] for a in ADIMLAR}))
    return out


def ga(f, *xs, n=10000):
    """%90 yüzdelik bootstrap (tohumlar yeniden örneklenir, tohum 0)."""
    rng = np.random.default_rng(0)
    d = [f(*(x[rng.integers(0, len(x), len(x))] for x in xs)) for _ in range(n)]
    return [float(v) for v in np.percentile(d, [5, 95])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--klasor', required=True); ap.add_argument('--sira', required=True); ap.add_argument('--cikti', required=True)
    a = ap.parse_args(); sira = a.sira.split(','); assert sorted(sira) == ['0', 'I', 'S']
    D = {f'X{i + 1}': oku(a.klasor, c) for i, c in enumerate(sira)}
    olc = [k for k in D['X1'][0] if k not in ('seyir', 'tukenen', 'tavan')]
    v = {x: {k: np.array([r[k] for r in D[x]]) for k in olc} for x in D}
    R = dict(n={x: len(D[x]) for x in D}, tukenen={x: sum(r['tukenen'] for r in D[x]) for x in D},
             tavan={x: sum(bool(r['tavan']) for r in D[x]) for x in D}, betim={}, sifir={}, fark={}, seyir={}, iliski={},
             pay05={x: {k: int((v[x][k] > 0.5).sum()) for k in ('kimyasal', 'isik', 'les', 'av')} for x in D})
    for k in olc:
        R['betim'][k] = {x: [float(q) for q in np.percentile(v[x][k], [50, 25, 75, 0, 100])] for x in D}
    for k in ('M_ic', 'M_agirlik', 'd_oran'):
        R['sifir'][k] = {x: dict(p=float(stats.wilcoxon(v[x][k]).pvalue), medyan_ga=ga(np.median, v[x][k])) for x in D}
    for k in ('kazanc', 'hayatta', 'M_ic', 'M_agirlik', 'd_oran', 'uyku', 'dip', 'N', 'E'):
        R['fark'][k] = {f'{x} - {y}': dict(ortalama_farki=float(v[x][k].mean() - v[y][k].mean()),
                                         ga=ga(lambda p, q: p.mean() - q.mean(), v[x][k], v[y][k]),
                                         p=float(stats.mannwhitneyu(v[x][k], v[y][k]).pvalue)) for x, y in itertools.combinations(D, 2)}
    for x in D:
        R['seyir'][x] = {s: [float(np.median([r['seyir'][s][j] for r in D[x]])) for j in (0, 1)] for s in ADIMLAR}
        R['iliski'][x] = {}
        for k in olc:                                                # paydasında K olan iki oran dışarıda (ilişki kısmen aritmetik)
            if k not in ('kazanc', 'kazanc_ic', 'kazanc_agirlik', 'M_ic', 'M_agirlik'):
                rho, p = stats.spearmanr(v[x]['kazanc'], v[x][k]); R['iliski'][x][k] = dict(rho=float(rho), p=float(p))
    with open(a.cikti, 'w', encoding='utf-8') as f:
        json.dump(R, f, ensure_ascii=False, indent=1)
    b = R['betim']
    for k in olc:
        print(f'{k:15s}', '  '.join(f"{x} " + ' '.join(f'{q:.4g}' for q in b[k][x]) for x in D))
    for ad in ('sifir', 'fark', 'seyir', 'iliski', 'pay05', 'tukenen', 'tavan'):
        print(ad, json.dumps(R[ad], ensure_ascii=False, default=float))


if __name__ == '__main__':
    main()
