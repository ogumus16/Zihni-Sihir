"""Ö6 Kademe 1, sonradan keşif 2 (hipotez testi değil): kuşak sayısı ve 0 ile İ arasındaki farklar.
Kullanım: python o6_kesif2.py
"""
import json, glob
import numpy as np
from scipy.stats import mannwhitneyu

D = {c: [json.load(open(f)) for f in sorted(glob.glob(f'analiz_girdi/{c}_*.json'))] for c in ['0', 'I', 'S']}

print("1) Kuşak sayısı = toplam doğum / ortalama nüfus (medyan, aralık)")
for c, R in D.items():
    g = []
    for r in R:
        L = r['log']; births = L[-1]['births']; meanN = np.mean([l['N'] for l in L])
        g.append(births / meanN)
    print(f"   {c}: medyan {np.median(g):.0f} kuşak (aralık {np.min(g):.0f}–{np.max(g):.0f}); "
          f"kuşak süresi ≈ {1e6 / np.median(g):.0f} adım")

print("\n2) 0 ile İ: son 100 bin adımın ortalamaları (medyan; Mann–Whitney iki yönlü p, düzeltmesiz)")


def last(r, key, n=100):
    v = [l[key] for l in r['log'][-n:] if key in l]
    return float(np.mean(v)) if v else np.nan


def per_cap_births(r, n=100):
    L = r['log'][-n - 1:]
    return (L[-1]['births'] - L[0]['births']) / np.mean([l['N'] for l in L[1:]]) / (len(L) - 1)


def per_cap_kills(r, n=100):
    L = r['log'][-n - 1:]
    return (L[-1]['kills'] - L[0]['kills']) / np.mean([l['N'] for l in L[1:]]) / (len(L) - 1)


rows = [('Nüfus', lambda r: last(r, 'N')), ('Birey başına enerji', lambda r: last(r, 'E')),
        ('Uyku oranı', lambda r: last(r, 'asleep')), ('Kimyasal pay', lambda r: last(r, 'chem')),
        ('Leş payı', lambda r: last(r, 'het')), ('Avcılık payı', lambda r: last(r, 'pred')),
        ('|η|', lambda r: last(r, 'eta')), ('η (işaretli)', lambda r: last(r, 'eta_mean')),
        ('Birey başına doğum / 1000 adım', per_cap_births), ('Birey başına öldürme / 1000 adım', per_cap_kills),
        ('Standart test kazancı', lambda r: r['tests']['ctrl']['gain']),
        ('Standart test hayatta kalma', lambda r: r['tests']['ctrl']['survival'])]
for name, fn in rows:
    a = np.array([fn(r) for r in D['0']]); b = np.array([fn(r) for r in D['I']])
    p = mannwhitneyu(a, b).pvalue
    print(f"   {name:34s} 0: {np.median(a):9.4f}   İ: {np.median(b):9.4f}   p = {p:.3g}")
