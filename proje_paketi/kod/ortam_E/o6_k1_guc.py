"""
Kademe 1 ham bellek ölçüleri ve 1b için güç hesabı (o6_deney_tasarimi.md §24.15, §24.16 F-4, F-5).
Yalnızca YAYIMLANMIŞ Kademe 1 verisini kullanır; yeni deney verisine bakmaz.

1) Kademe 1 sonuç dosyalarından koşu başına M_bellek ve M_plast'ı çıkarır (o6_analiz.py ile aynı tanım).
2) 0 koşulunun M_bellek dağılımını (ortalamadan arındırılmış) yeniden örnekleyerek Jonckheere–Terpstra
   testinin gücünü hesaplar: 5 grup, iki etki biçimi (doğrusal, basamak), n = 10/15/20/30.

Kullanım: python o6_k1_guc.py --klasor analiz_girdi
Çıktı: k1_ham_M.csv, k1_guc.json
"""
import argparse, csv, glob, json, os
import numpy as np


def jt_z(groups):
    k = len(groups); S = 0.0
    for i in range(k):
        for j in range(i + 1, k):
            a = groups[i][:, None]; b = groups[j][None, :]
            S += (b > a).sum() + 0.5 * (b == a).sum()
    n = np.array([len(g) for g in groups]); N = n.sum()
    mu = (N ** 2 - (n ** 2).sum()) / 4
    var = (N ** 2 * (2 * N + 3) - (n ** 2 * (2 * n + 3)).sum()) / 72
    return (S - mu) / np.sqrt(var)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--klasor', default='analiz_girdi')
    ap.add_argument('--tekrar', type=int, default=4000); a = ap.parse_args()
    rows = []
    for f in sorted(glob.glob(os.path.join(a.klasor, '*.json'))):
        if 'calistirma_bilgisi' in os.path.basename(f): continue
        r = json.load(open(f))
        if r.get('extinct') or 'tests' not in r: continue
        t = r['tests']; g = t['ctrl']['gain']
        if g <= 0: continue
        rows.append(dict(kosul=r['condition'], tohum=r['seed'], G=g,
                         M_bellek=(g - t['ablate']['gain']) / g, M_plast=(g - t['freeze']['gain']) / g))
    if not rows:
        print('kayıt bulunamadı'); return
    with open('k1_ham_M.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"k1_ham_M.csv: {len(rows)} koşu")
    ozet = {}
    for c in sorted({r['kosul'] for r in rows}):
        m = np.array([r['M_bellek'] for r in rows if r['kosul'] == c])
        ozet[c] = dict(n=len(m), ortanca=float(np.median(m)), ortalama=float(m.mean()), sd=float(m.std(ddof=1)),
                       ceyrekler=[float(x) for x in np.percentile(m, [25, 75])])
        print(f"  koşul {c}: n={len(m)}  ortanca {np.median(m):.4f}  ortalama {m.mean():.4f}  sd {m.std(ddof=1):.4f}")
    base = np.array([r['M_bellek'] for r in rows if r['kosul'] == '0'])
    resid = base - base.mean()
    rng = np.random.default_rng(1)
    deltas = [0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.10, 0.15]
    guc = {}
    for pat, w_ in [('dogrusal', np.arange(5)), ('basamak', np.array([0, 0, 1, 1, 1]))]:
        for n in [10, 15, 20, 30]:
            for d in deltas:
                hit = 0
                for _ in range(a.tekrar):
                    g = [rng.choice(resid, n, replace=True) + w_[k] * d for k in range(5)]
                    hit += jt_z(g) > 1.6449
                guc[f"{pat}_n{n}_d{d}"] = hit / a.tekrar
            print(f"  {pat:9s} n={n:2d}: " + "  ".join(f"{d}:{guc[f'{pat}_n{n}_d{d}']:.2f}" for d in deltas))
    json.dump(dict(ozet=ozet, guc=guc, yontem='0 koşulu M_bellek artıkları yeniden örneklendi; JT tek yönlü, normal yaklaşım, alfa 0,05'),
              open('k1_guc.json', 'w'), indent=1)
    print('k1_guc.json yazıldı')


if __name__ == '__main__':
    main()
