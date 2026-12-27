"""
Dolu gölette iki duvarlı istila sınamasının (A; §24.130) güç hesabı, sürüm 1, 27 Aralık 2026. Yardımcı; veri üretmez, simülasyon koşmaz.
Girdi: T2'nin açık sonuçları (istila_lam<λ>_belleksiz.json; §24.54): 48 dengenin havuzlanmış istilacı sayıları. Bu sayılardan iki "duvar"ın
dengeleri yinelemeli çekilir, öbür duvarınkine bilinen bir D₀ eklenir ve §24.130'un okuma kuralı uygulanır. Öbür duvar hakkında bilgi içermez.

Ölçü: D = (1000/W)·[ln(ΣS'/ΣK') − ln(ΣS/ΣK)]; Σ dengeler ve kopyalar üzerinde; S sınanan, K kontrol kolu; ' öbür duvar; ΣS = 0 ise 0,5.
D₀ < 0: S' binomla seyreltilir; D₀ > 0: S'·e^(D₀W/1000), rastgele yuvarlanır. python3 guc_duvar.py <T2 klasörü>
"""
import json, os, sys
import numpy as np

LAM = ('0.000976562', '0.00390625', '0.015625', '0.0625', '0.25', '1', '4')
DELTA, N_LAM = 0.5, 7
D0 = (0.0, -0.5, 0.5, -1.0, 1.0)


def yukle(klasor, W):
    out = {}
    for l in LAM:
        d = json.load(open(os.path.join(klasor, f'istila_lam{l}_belleksiz.json')))['dengeler']
        i = d[0]['kontrol']['seri']['adim'].index(W)
        out[l] = np.array([[sum(k[0] for k in e[kol]['seri']['n'][i]) for kol in ('kontrol', 'sinanan')] for e in d], float)
    return out


def lh(S, K):
    return np.log(np.maximum(S, .5) / K)


def araliklar(a, b, W, rng, nb):
    i = rng.integers(0, len(a), (nb, len(a)))
    D = (lh(b[i, 1].sum(1), b[i, 0].sum(1)) - lh(a[i, 1].sum(1), a[i, 0].sum(1))) * 1000 / W
    nokta = float((lh(b[:, 1].sum(), b[:, 0].sum()) - lh(a[:, 1].sum(), a[:, 0].sum())) * 1000 / W)
    return nokta, np.quantile(D, [.05, .95]), np.quantile(D, [.05 / N_LAM, 1 - .05 / N_LAM])


def sinif(ga, gb, delta=DELTA):
    if -delta <= ga[0] and ga[1] <= delta:
        return 'yok'
    return 'var' if gb[0] > 0 or gb[1] < 0 else 'ayirt'


def main(klasor, ns=400, nb=600):
    for W, E in ((1000, 48), (500, 48), (1000, 96)):
        print(f'\nW = {W}, E = {E}, δ = {DELTA}\n{"λ":>12} {"r_hav":>6} {"SE_D":>5} {"taban":>5} | ' + ' | '.join(f'D₀ {x:+.1f}: yok / var / kapsam' for x in D0))
        for l, P in yukle(klasor, W).items():
            rng = np.random.default_rng(24130); cek = lambda: P[rng.integers(0, len(P), E)]
            se = np.std([(lh(x[:, 1].sum(), x[:, 0].sum()) - lh(y[:, 1].sum(), y[:, 0].sum())) * 1000 / W for x, y in ((cek(), cek()) for _ in range(3000))]); s = []
            for d0 in D0:
                m = np.exp(d0 * W / 1000); y = v = k = 0
                for _ in range(ns):
                    a, b = cek(), cek()
                    b[:, 1] = rng.binomial(b[:, 1].astype(int), m) if m <= 1 else np.floor(b[:, 1] * m + rng.random(E))
                    _, ga, gb = araliklar(a, b, W, rng, nb); c = sinif(ga, gb); y += c == 'yok'; v += c == 'var'; k += ga[0] <= d0 <= ga[1]
                s.append(f'{y / ns:.2f} / {v / ns:.2f} / {k / ns:.2f}')
            print(f'{l:>12} {lh(P[:, 1].sum(), P[:, 0].sum()) * 1000 / W:6.2f} {se:5.2f} {int((P[:, 1] == 0).sum()):5d} | ' + ' | '.join(s), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
