"""Kademe 1: iç birimlerin katkısı, plastisite iki tarafta da kapalıyken (§24.118 C; D-024 Ek m. 6). Sürüm 1, 24 Aralık 2026.
Yardımcı, betimsel, veri sonrası; karar ya da ölçüt üretmez. Koşu başına Q = (K_donuk - K_iç sıfır) / K_donuk.
Önce eldeki özet yeniden üretilir (kazanc_ic, kazanc_agirlik, M_ic medyanları); tutmazsa DUR. Tohum değerleri yazılmaz.
python3 pic_donuk.py --klasor <sonuclar3b> --ozet ozet_K1_s2.json --cikti pic_donuk.json   |   python3 pic_donuk.py --sina"""
import argparse, itertools, json
import numpy as np
from scipy import stats
from yorum_k1_ozet import oku, ga

SIRA = ('0', 'I', 'S')                                               # X1, X2, X3 (§24.112 A)


def denetle(v, ozet):
    for k in ('kazanc_ic', 'kazanc_agirlik', 'M_ic'):
        for x in v:
            a, b = float(np.median(v[x][k])), ozet['betim'][k][x][0]
            if abs(a - b) > 1e-12: raise SystemExit(f'DUR: {k} {x} {a} != {b}')


def hesap(v):
    q = {x: (v[x]['kazanc_agirlik'] - v[x]['kazanc_ic']) / v[x]['kazanc_agirlik'] for x in v}
    for x in q:
        if len(q[x]) != 30 or not np.isfinite(q[x]).all(): raise SystemExit(f'DUR: {x} eksik ya da sonlu değil')
    R = dict(kosul={}, fark={})
    for x, a in q.items():
        R['kosul'][x] = dict(betim=[float(t) for t in np.percentile(a, [50, 25, 75, 0, 100])], pozitif=int((a > 0).sum()),
                             medyan_ga=ga(np.median, a), p=float(stats.wilcoxon(a).pvalue))
    for x, y in itertools.combinations(q, 2):
        R['fark'][f'{x} - {y}'] = dict(ortalama_farki=float(q[x].mean() - q[y].mean()), ga=ga(lambda s, t: s.mean() - t.mean(), q[x], q[y]),
                                      p=float(stats.mannwhitneyu(q[x], q[y]).pvalue))
    return R


def sina():
    rng = np.random.default_rng(1); v = {}
    for i, x in enumerate(('X1', 'X2', 'X3')):
        d = rng.uniform(.09, .11, 30); s = d * (1 - (0.2, 0.0, -0.2)[i]) * rng.uniform(.99, 1.01, 30)
        v[x] = dict(kazanc_agirlik=d, kazanc_ic=s, M_ic=(d - s) / d)
    oz = dict(betim={k: {x: [float(np.median(v[x][k]))] for x in v} for k in ('kazanc_ic', 'kazanc_agirlik', 'M_ic')})
    denetle(v, oz); R = hesap(v); m = [R['kosul'][x]['betim'][0] for x in v]
    assert abs(m[0] - .2) < .01 and abs(m[1]) < .01 and abs(m[2] + .2) < .01 and R['kosul']['X1']['p'] < 1e-6; n = 2
    for boz in ('ozet', 'nan', 'eksik'):
        w = {x: {k: a.copy() for k, a in v[x].items()} for x in v}; o2 = json.loads(json.dumps(oz))
        if boz == 'ozet': o2['betim']['kazanc_ic']['X2'][0] += 1e-6
        if boz == 'nan': w['X3']['kazanc_ic'][3] = np.nan
        if boz == 'eksik': w['X1'] = {k: a[:-1] for k, a in w['X1'].items()}
        try:
            if boz == 'ozet': denetle(w, o2)
            hesap(w)
        except SystemExit: n += 1
        else: raise AssertionError(boz)
    print(f'{n}/5')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--klasor'); ap.add_argument('--ozet'); ap.add_argument('--cikti'); ap.add_argument('--sina', action='store_true')
    a = ap.parse_args()
    if a.sina: sina(); raise SystemExit
    v = {}
    for i, c in enumerate(SIRA):
        d = oku(a.klasor, c); v[f'X{i + 1}'] = {k: np.array([r[k] for r in d]) for k in ('kazanc_ic', 'kazanc_agirlik', 'M_ic')}
    denetle(v, json.load(open(a.ozet))); R = hesap(v); R['kunye'] = dict(numpy=np.__version__)
    json.dump(R, open(a.cikti, 'w'), indent=1); print(json.dumps(R, indent=1))
