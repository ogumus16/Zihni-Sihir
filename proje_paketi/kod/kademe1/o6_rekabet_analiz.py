"""
Ö6 alt deneyi 13.3: rekabet testi analizi (önceden kilitlenecek).

Birim: bir eşleşme (tohum çifti). Her eşleşmenin seçilim hızı test göletleri üzerinden ortalanır.
Seçilim hızı r = [ln(nA_son/nA_0) - ln(nB_son/nB_0)] / (adım/1000); A grubu üstünse r > 0
(Lenski'nin "selection rate" ölçüsü; tükenen gruba 0,5 süreklilik düzeltmesi).

Birincil aile (Holm):   Y1  0 > S (kural 0)        Y2  İ > S (kural İ)
İkincil aile (Holm):    Y1b 0 > S (kural İ)        Y2b İ > S (kural 0)
                        Y5  ev sahibi üstünlüğü: r(0 vs İ | kural 0) - r(0 vs İ | kural İ) > 0 (tohuma göre eşleştirilmiş)
Eşdeğerlik:             Y3  0 ile İ, iki kuralda da %90 bootstrap GA ±DELTA içinde

Kullanım:
    python o6_rekabet_analiz.py --cikti rekabet --pilot     # gürültü pilotu: gereken test göleti sayısı
    python o6_rekabet_analiz.py --cikti rekabet             # ana analiz
"""
import argparse, json, os, math
import numpy as np
from scipy import stats

DELTA = 0.02    # eşdeğerlik sınırı (r, 1000 adım başına); 20 000 adımda payın 0,50'den en çok ~0,60'a kayması
N_PAIRS = 30    # Y3'teki eşleşme sayısı
K_MIN, K_MAX = 3, 10   # test göleti sayısı sınırları


def load(cikti, esles, kural):
    f = os.path.join(cikti, f"rekabet_{esles}_kural{kural}.json")
    return json.load(open(f)) if os.path.exists(f) else None


def by_pair(d):
    by, allp = {}, set()
    for x in d['results']:
        allp.add(tuple(x['pair']))
        if not x['excluded']: by.setdefault(tuple(x['pair']), []).append(x['sel_rate'])
    return by, len(allp) - len(by)


def boot_ci(x, n=10_000, seed=0, alpha=0.10):
    rng = np.random.default_rng(seed)
    m = [rng.choice(x, len(x), replace=True).mean() for _ in range(n)]
    return float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [None] * len(ps); run = 0
    for k, i in enumerate(idx):
        run = max(run, min(1.0, (len(ps) - k) * ps[i])); adj[i] = run
    return adj


def pilot(cikti):
    d = load(cikti, '0-0self', '0')
    if d is None: print('pilot dosyası yok'); return
    by, exc = by_pair(d)
    sds = [np.std(v, ddof=1) for v in by.values() if len(v) > 1]
    means = [np.mean(v) for v in by.values()]
    s_pond = float(np.sqrt(np.mean(np.square(sds))))
    k_req = math.ceil((1.645 * s_pond / DELTA) ** 2 / N_PAIRS)
    k = max(K_MIN, min(K_MAX, k_req))
    print(f"Gürültü pilotu: {len(by)} tohum (dışarıda {exc}); eşleşme ortalamaları {np.round(means, 4).tolist()}")
    print(f"  gölet içi gürültü (havuzlanmış SS) = {s_pond:.4f}")
    print(f"  ±{DELTA} için gereken test göleti sayısı ≈ {k_req} -> kullanılacak k = {k}"
          + ("  [k = 10'da bile yetmiyor: Y3 bu tasarımla sınanamaz diye raporlanır]" if k_req > K_MAX else ""))
    print("  Not: bu yalnızca rastlantı gürültüsünün alt sınırı; tohumlar arası gerçek farklar eklenince aralık genişler.")


def main_analysis(cikti):
    R = {}
    for e, k in [('0-S', '0'), ('0-S', 'I'), ('I-S', 'I'), ('I-S', '0'), ('0-I', '0'), ('0-I', 'I'),
                 ('0-0', '0'), ('I-I', 'I')]:
        d = load(cikti, e, k)
        if d is None: print(f"eksik: {e} kural {k}"); continue
        R[(e, k)], exc = by_pair(d)
        print(f"{e} kural {k}: {len(R[(e, k)])} eşleşme, dışarıda {exc}, test göleti {len(d['test_seeds'])}")
    M = {key: np.array([np.mean(v) for v in by.values()]) for key, by in R.items()}

    print("\n== Kontrol (aynı koşulun iki tohumu; beklenen r ≈ 0) ==")
    for key in [('0-0', '0'), ('I-I', 'I')]:
        if key not in M: continue
        x = M[key]; p = stats.wilcoxon(x).pvalue if len(x) >= 6 else float('nan')
        print(f"  {key[0]} kural {key[1]}: medyan r = {np.median(x):+.3f}, iki yönlü Wilcoxon p = {p:.3g}"
              + ("  [UYARI: kontrolde sistematik fark; etiket ya da konum yanlılığı olabilir]" if p < 0.05 else ""))

    def family(title, items):
        print(f"\n== {title} (Holm, α = 0,05) ==")
        names, ps = [], []
        for name, x in items:
            if x is None or len(x) < 6: print(f"  {name}: yetersiz veri"); continue
            names.append((name, x)); ps.append(stats.wilcoxon(x, alternative='greater').pvalue)
        for (name, x), p, pa in zip(names, ps, holm(ps) if ps else []):
            print(f"  {name}: n = {len(x)}, medyan = {np.median(x):+.3f}, tek yönlü Wilcoxon p = {p:.3g}, "
                  f"Holm p = {pa:.3g} -> {'DESTEKLENDİ' if pa < 0.05 else 'desteklenmedi'}")

    family('Birincil', [('Y1: 0 > S (kural 0)', M.get(('0-S', '0'))), ('Y2: İ > S (kural İ)', M.get(('I-S', 'I')))])
    y5 = None
    if ('0-I', '0') in R and ('0-I', 'I') in R:
        common = sorted(set(R[('0-I', '0')]) & set(R[('0-I', 'I')]))
        y5 = np.array([np.mean(R[('0-I', '0')][c]) - np.mean(R[('0-I', 'I')][c]) for c in common])
    family('İkincil doğrulayıcı', [('Y1b: 0 > S (kural İ)', M.get(('0-S', 'I'))),
                                   ('Y2b: İ > S (kural 0)', M.get(('I-S', '0'))),
                                   ('Y5: ev sahibi üstünlüğü, r(0vİ|0) - r(0vİ|İ) > 0', y5)])

    print(f"\n== Y3: 0 ile İ eşdeğer mi (her iki kuralda, Δ = {DELTA}) ==")
    verdicts = []
    for k in ['0', 'I']:
        if ('0-I', k) not in M: print(f"  kural {k}: eksik"); verdicts.append('eksik'); continue
        x = M[('0-I', k)]; lo, hi = boot_ci(x)
        v = 'eşdeğer' if (lo > -DELTA and hi < DELTA) else ('farklı' if (lo > DELTA or hi < -DELTA) else 'belirsiz')
        verdicts.append(v)
        print(f"  kural {k}: ortalama r = {x.mean():+.4f}, %90 bootstrap GA [{lo:+.4f}, {hi:+.4f}] -> {v}")
    print(f"  Y3 kararı: {'DESTEKLENDİ (iki kuralda da eşdeğer)' if verdicts == ['eşdeğer', 'eşdeğer'] else 'desteklenmedi ya da belirsiz'}")

    print("\n== Keşif (düzeltmesiz) ==")
    d = load(cikti, '0-S', '0')
    if d:
        tr = [np.array(x['traj']) for x in d['results'] if not x['excluded']]
        if tr:
            share_S = np.array([t[:, 1] / np.maximum(t.sum(1), 1) for t in tr])
            q = np.median(share_S, 0)
            print(f"  0-S (kural 0) S payının medyanı: başta {q[0]:.2f}, ortada {q[len(q)//2]:.2f}, sonda {q[-1]:.2f}; "
                  f"S payının düştüğü koşu oranı {np.mean(share_S[:, -1] < share_S[:, 0]):.2f}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--cikti', required=True); ap.add_argument('--pilot', action='store_true')
    a = ap.parse_args()
    pilot(a.cikti) if a.pilot else main_analysis(a.cikti)
