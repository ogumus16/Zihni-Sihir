"""
Ö6 Kademe 1 – birinci testin önceden kilitlenmiş analizi (o6_deney_tasarimi.md, 11. bölüm).
Kullanım: python o6_analiz.py [--klasor sonuclar]
"""
import argparse, glob, json, os
import numpy as np
from scipy import stats

ap = argparse.ArgumentParser(); ap.add_argument('--klasor', default='sonuclar'); a = ap.parse_args()
R = {}
for f in glob.glob(os.path.join(a.klasor, '*.json')):
    if f.endswith('calistirma_bilgisi.json'): continue
    r = json.load(open(f)); R.setdefault(r['condition'], []).append(r)


def per_seed(cond):
    rows = []
    for r in R.get(cond, []):
        if r['extinct'] or 'tests' not in r: continue
        t = r['tests']; g = t['ctrl']['gain']
        last = r['log'][-1]
        rows.append(dict(seed=r['seed'], G=g,
                         M_bellek=(g - t['ablate']['gain']) / g if g > 0 else np.nan,
                         M_plast=(g - t['freeze']['gain']) / g if g > 0 else np.nan,
                         d_eta=last['eta'] - last['neutral'], photo=last['photo'], asleep=last['asleep']))
    return rows


def ext(cond):
    rs = R.get(cond, []); return sum(r['extinct'] for r in rs), len(rs)


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for k, i in enumerate(order):
        run = max(run, (m - k) * ps[i]); adj[i] = min(1.0, run)
    return adj


def boot_diff_ci(x, y, n=10000, level=0.90, seed=0):
    rng = np.random.default_rng(seed); x = np.asarray(x); y = np.asarray(y)
    d = [rng.choice(x, len(x)).mean() - rng.choice(y, len(y)).mean() for _ in range(n)]
    lo, hi = np.percentile(d, [(1 - level) / 2 * 100, (1 + level) / 2 * 100]); return lo, hi


NMAX = 3000
print("== Nüfus tavanı (tavana %98 yaklaşan tohumlar; bir koşulda %30'dan fazlaysa M sonuçları 'tavan etkili') ==")
for c in ['0', 'I', 'S']:
    rs = R.get(c, []); hit = sum(max([x.get('N', 0) for x in r['log']] or [0]) >= 0.98 * NMAX for r in rs)
    print(f"  Koşul {c}: {hit}/{len(rs)}" + ("  -> TAVAN ETKİLİ" if rs and hit / len(rs) > 0.3 else ""))

print("\n== Tükenme ==")
for c in ['0', 'I', 'S']:
    e, n = ext(c); print(f"  Koşul {c}: {e}/{n} tükendi" + ("  -> %30'dan fazla: M ölçümleri güvenilmez" if n and e / n > 0.3 else ""))

S0, SI, SS = per_seed('0'), per_seed('I'), per_seed('S')
print("\n== Ölçüme girmeyen tohumlar (tükenen, <20 birey ya da kontrol kazancı <= 0) ==")
for c, rows in [('0', S0), ('I', SI), ('S', SS)]:
    n = len(R.get(c, [])); bad = sum(1 for r in rows if not np.isfinite(r['M_bellek']))
    print(f"  Koşul {c}: {n - len(rows) + bad}/{n} dışarıda")
col = lambda rows, k: np.array([r[k] for r in rows if np.isfinite(r[k])])

print("\n== Birincil aile (Holm, α = 0,05) ==")
p1 = stats.wilcoxon(col(S0, 'M_bellek'), alternative='greater').pvalue if len(S0) >= 6 else np.nan
e0, n0 = ext('0'); eS, nS = ext('S')
p3a = stats.fisher_exact([[eS, nS - eS], [e0, n0 - e0]], alternative='greater')[1] if nS and n0 else np.nan
p3b = (stats.mannwhitneyu(col(SS, 'G'), col(S0, 'G'), alternative='less').pvalue
       if len(SS) >= 3 and len(S0) >= 3 else np.nan)
ps = np.array([p1, p3a, p3b]); ok = np.isfinite(ps)
adj = np.full(3, np.nan); adj[ok] = holm(ps[ok])
names = ['H1  K1-a: 0 koşulunda bellek sıfırlama kazancı düşürür (M_bellek > 0)',
         'H3a K1-c: S koşulunda tükenme 0 koşulundan fazla',
         'H3b K1-c: hayatta kalan S tohumlarında standart kazanç 0 koşulundan düşük']
for nm, p, pa in zip(names, ps, adj):
    print(f"  {nm}\n      ham p = {p:.4g}, Holm p = {pa:.4g}  -> {'DESTEKLENDİ' if pa < 0.05 else 'desteklenmedi'}")
print(f"  M_bellek medyanı: 0 = {np.median(col(S0,'M_bellek')) if len(S0) else np.nan:.3f}, "
      f"İ = {np.median(col(SI,'M_bellek')) if len(SI) else np.nan:.3f}")
k1c = (np.nan_to_num(adj[1], nan=1) < 0.05) or (np.nan_to_num(adj[2], nan=1) < 0.05)
print(f"  K1-c: {'DESTEKLENDİ' if k1c else 'desteklenmedi'} (H3a ya da H3b)")

print("\n== H2  K1-a: B'den bağımsızlık (eşdeğerlik sınırı ±0,05; %90 bootstrap güven aralığı) ==")
if len(SI) >= 6 and len(S0) >= 6:
    lo, hi = boot_diff_ci(col(SI, 'M_bellek'), col(S0, 'M_bellek'))
    if lo >= -0.05 and hi <= 0.05: verdict = 'EŞDEĞER: bellek kullanımı B\'den bağımsız (K1-a desteklendi)'
    elif lo > 0.05 and not (adj[0] < 0.05): verdict = 'K1-a ÇÜRÜTÜLDÜ: bellek kullanımı yalnızca B ile ortaya çıkıyor'
    else: verdict = 'BELİRSİZ'
    print(f"  Fark (İ − 0): [{lo:.3f}, {hi:.3f}]  -> {verdict}")
else:
    print("  Yetersiz tohum")

print("\n== İkincil (keşif amaçlı, düzeltmesiz) ==")
for c, rows in [('0', S0), ('I', SI)]:
    if len(rows) >= 6:
        pm = stats.wilcoxon(col(rows, 'M_plast'), alternative='greater').pvalue
        pe = stats.wilcoxon(col(rows, 'd_eta')).pvalue
        print(f"  Koşul {c}: M_plast medyanı {np.median(col(rows,'M_plast')):.3f} (p = {pm:.3g}, İ3: plastisite kazanca katkı yapıyor mu)")
        print(f"            |η| − |nötr| medyanı {np.median(col(rows,'d_eta')):.3f} (p = {pe:.3g}, plastisitede seçilim)")
for c, rows in [('0', S0), ('I', SI), ('S', SS)]:
    if rows:
        print(f"  Koşul {c}: ışıkla üretime geçen tohum {sum(r['photo'] > 0.5 for r in rows)}/{len(rows)}, "
              f"uyku oranı medyanı {np.median([r['asleep'] for r in rows]):.2f}")
