"""Ö6 Kademe 1 sonradan keşif analizleri (hipotez testi değil). Kullanım: python o6_kesif.py"""
import json, glob
import numpy as np
from scipy.stats import spearmanr


def sm(x):
    return np.convolve(np.asarray(x, float), np.ones(3) / 3, mode='valid')


D = {c: [json.load(open(f)) for f in sorted(glob.glob(f'analiz_girdi/{c}_*.json'))] for c in ['0', 'I', 'S']}

print("1) Kuşak süresi ve kuşak sayısı (medyan)")
for c, R in D.items():
    g = [r['log'][-1]['gen'] for r in R]
    print(f"   {c}: kuşak süresi {np.median(g):.0f} adım -> ~{1e6 / np.median(g):.0f} kuşak")

print("2) Standart test (medyan): kazanç, bellek sıfırlanınca, plastisite donukken, hayatta kalma, son uyku oranı")
for c, R in D.items():
    G = [r['tests']['ctrl']['gain'] for r in R]
    A = [r['tests']['ablate']['gain'] for r in R]
    F = [r['tests']['freeze']['gain'] for r in R]
    sv = [r['tests']['ctrl']['survival'] for r in R]
    sl = [r['log'][-1]['asleep'] for r in R]
    print(f"   {c}: kazanç {np.median(G):.4f}  bellek sıfır {np.median(A):.4f}  plast. donuk {np.median(F):.4f}  "
          f"hayatta kalma {np.median(sv):.2f}  uyku {np.median(sl):.2f}")
GS = [r['tests']['ctrl']['gain'] for r in D['S']]
SL = [r['log'][-1]['asleep'] for r in D['S']]
rho, p = spearmanr(GS, SL)
print(f"   S içinde kazanç–uyku sıra korelasyonu: {rho:.2f} (p = {p:.3f})")

print("3) |η| ve |nötr| zaman içinde (medyan)")
steps = [1000, 50000, 200000, 500000, 1000000]
for c in ['0', 'I']:
    for key in ['eta', 'neutral']:
        row = []
        for st in steps:
            vals = []
            for r in D[c]:
                for l in r['log']:
                    if l['step'] >= st:
                        vals.append(l[key])
                        break
            row.append(np.median(vals))
        print(f"   {c} {key:7s}: " + "  ".join(f"{s // 1000}k:{v:.3f}" for s, v in zip(steps, row)))

print("4) S dinamiği")
pc = []
lag = {L: [] for L in [-6, -3, 0, 3, 6]}
for r in D['S']:
    L = r['log']
    N = sm([l['N'] for l in L])
    b = sm(np.diff([l['births'] for l in L]))
    s = sm([l['asleep'] for l in L])
    pc.append(spearmanr(N[1:], b / N[1:])[0])
    dN = np.diff(N)
    ds = np.diff(s)
    for k in lag:
        if k >= 0:
            x, y = ds[:len(ds) - k], dN[k:]
        else:
            x, y = ds[-k:], dN[:len(dN) + k]
        lag[k].append(spearmanr(x, y)[0])
print(f"   nüfus – birey başına doğum korelasyonu (medyan): {np.median(pc):.2f}")
print("   uyku değişimi -> nüfus değişimi, gecikmeli korelasyon (gecikme x1000 adım; + = uyku önce): "
      + str({k: round(float(np.median(v)), 2) for k, v in lag.items()}))
