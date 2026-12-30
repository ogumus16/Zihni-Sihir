"""
Gemini 9 A0B0'lı paketine gelen yanıtların sayısal iddialarının denetimi, sürüm 1 (§24.139). Yardımcı; sahte sayılar, proje dosyası okumaz.
4. ve 5. bölüm A0B0'ın yayımlanmış ΔF tablosunu (§24.44) büyüklük için kullanır.

Kullanım: python gemini9_A0B0_denetim.py [--tekrar 20000]
"""
import argparse
import numpy as np
from scipy import stats

SURUM = 1
DF = np.array([.105, .367, .423, .332, .252, .261, .238])   # §24.44, λ = 1/1024 … 4


def jt(gruplar, alfa=.05):
    """Tek yönlü Jonckheere–Terpstra, normal yaklaşım. gruplar: sıradaki gruplar, her biri (R, n_i)."""
    n = np.array([g.shape[1] for g in gruplar]); N = n.sum(); J = 0
    for i in range(len(gruplar)):
        for j in range(i + 1, len(gruplar)):
            f = gruplar[j][:, None, :] - gruplar[i][:, :, None]; J = J + (f > 0).sum((1, 2)) + .5 * (f == 0).sum((1, 2))
    ort = (N ** 2 - (n ** 2).sum()) / 4; var = (N ** 2 * (2 * N + 3) - (n ** 2 * (2 * n + 3)).sum()) / 72
    return (J - ort) / np.sqrt(var) > stats.norm.ppf(1 - alfa)


def tost(x, s=.10):
    n = x.shape[1]; h = stats.t.ppf(.95, n - 1) * x.std(1, ddof=1) / n ** .5; m = x.mean(1)
    return (m + h < s) & (m - h > -s)


def karisim(rng, R, n, p, M=.8, sd=.05):
    return M * (rng.random((R, n)) < p) + rng.normal(0, sd, (R, n))


def aralik(rng, x, B=1000):
    """%90 aralık: jackknife-t (ortalama için t aralığıyla aynı) ve yüzdelik bootstrap."""
    R, n = x.shape; m = x.mean(1); h = stats.t.ppf(.95, n - 1) * x.std(1, ddof=1) / n ** .5
    b = np.stack([x[:, rng.integers(0, n, n)].mean(1) for _ in range(B)]); a, u = np.quantile(b, [.05, .95], axis=0)
    return (m - h, m + h), (a, u)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tekrar', type=int, default=20000); R = ap.parse_args().tekrar
    rng = np.random.default_rng(139)
    n = R * 50; Gm = rng.uniform(.1, 1, n); Gn = Gm * rng.uniform(.01, .99, n); Pm, Pn = rng.lognormal(0, 1, (2, n))
    d = Pm - Pn; km, kn = Gm / Pm, Gn / Pn; k = 1e-6; f0 = 1 - Gn / Gm; f1 = 1 - (Gn - k * Pn) / (Gm - k * Pm); art = f1 > f0
    print('1. κ* dalları (G_m > G_n > 0, rastgele): "azaltmaz" (d ≤ 0 ve κ_n0 ≥ κ_m0) sıklığı %.6f' % np.mean((d <= 0) & (kn >= km)))
    print('   ΔF bedelle artıyor ⇔ κ_m0 > κ_n0: uyum %.4f | d > 0 iken ΔF\'nin artma payı %.3f' % (np.mean(art == (km > kn)), np.mean(art[d > 0])))
    lin = (Gm - Gn) / np.where(d > 0, d, np.nan); sif = (d > 0) & (lin < np.minimum(kn, km))
    print('   "sıfırlar" ⇔ κ_m0 < κ_n0: uyum %.4f' % np.mean(sif == (km < kn)))
    print('   örnek: G_m=1, G_n=0,5, P_m=1,2, P_n=1, κ=0,2: ΔF %.2f → %.2f; mutlak fark %.2f → %.2f' % (.5, 1 - .3 / .76, .5, .76 - .3))
    print('2. eğilim testi (etki 0,10; ss 0,17; N ve E3 aynı sırada):')
    for m in (20, 24, 30):
        g = lambda e, k=1: rng.normal(e, .17, (R // 4, m * k))
        print(f'   {m} koşu: beş koşul %.2f | E3 yok, dört koşul %.2f | L2 de yok, üç koşul %.2f' % (jt([g(0, 2), g(.1), g(.1), g(.1)]).mean(), jt([g(0), g(.1), g(.1), g(.1)]).mean(), jt([g(0), g(.1), g(.1)]).mean()))
    print('3. iki tepeli dağılım (koşuların p\'si M = 0,8, öbürleri 0; ss 0,05), 24 koşu:')
    r = R // 4; K = lambda p, k=1: karisim(rng, r, 24 * k, p)
    print('   JT yanlış alarmı, bütün koşullarda p = 0: %.3f, p = .05: %.3f, p = .25: %.3f' % tuple(jt([K(p, 2), K(p), K(p), K(p)]).mean() for p in (0, .05, .25)))
    for p in (.125, .25):
        e = .8 * p; s = (.64 * p * (1 - p) + .0025) ** .5; g = lambda e, k=1: rng.normal(e, s, (r, 24 * k))
        print(f'   JT gücü, L\'lerde p = {p} (ortalama {e:.2f}): iki tepeli %.2f | aynı ortalama ve ss, normal %.2f' % (jt([K(0, 2), K(p), K(p), K(p)]).mean(), jt([rng.normal(0, .05, (r, 48)), g(e), g(e), g(e)]).mean()))
    print('   TOST "eşdeğer": p = 0: %.2f, .05: %.2f, .10: %.2f | gerçek ortalama sınırda (p = .125): %.3f' % tuple(tost(K(p)).mean() for p in (0, .05, .10, .125)))
    print('4. 12 tohum, E3 kurulur mu (en yüksek ΔF 0,423, eşik 0,0423; tohum ss\'si standart hata 0,017 verecek kadar):')
    x = rng.normal(0, .017 * 12 ** .5, (r, 12)); (a, u), (ba, bu) = aralik(rng, x)
    print('   üst yarı genişlik: jackknife-t %.4f, bootstrap %.4f' % ((u - x.mean(1)).mean(), (bu - x.mean(1)).mean()))
    print('   ' + '  '.join('gerçek ΔF %.2f: %.2f / %.2f' % (e, np.mean(u + e < .0423), np.mean(bu + e < .0423)) for e in (0, .01, .02, .04)) + '  (jackknife-t / bootstrap)')
    for ad, y, mu in (('normal', rng.normal(0, 1, (r, 12)), 0), ('lognormal (ss 0,5)', rng.lognormal(0, .5, (r, 12)), np.exp(.125)), ('lognormal (ss 1)', rng.lognormal(0, 1, (r, 12)), np.exp(.5)), ('11 + 1 uç değer (10 ss)', rng.normal(0, 1, (r, 12)) + 10 * (rng.random((r, 12)) < 1 / 12), 10 / 12)):
        (a, u), (ba, bu) = aralik(rng, y); print(f'   %%90 aralığın kapsamı, {ad}: jackknife-t %.3f, bootstrap %.3f' % (np.mean((a < mu) & (mu < u)), np.mean((ba < mu) & (mu < bu))))
    print('5. en yüksek ölçümün şişmesi (seçilen ölçüm − seçilen λ\'nın gerçeği) ve E3 eşiğine etkisi:')
    for ad, prof in (('A0B0 profili', DF), ('düz profil (0,30)', np.full(7, .30))):
        for s in (.018, .05):
            y = prof + rng.normal(0, s, (R, 7)); i = y.argmax(1); q = y.max(1)
            print(f'   {ad}, ölçüm ss\'si {s}: şişme %.3f; E3 eşiği gerçek en yüksekle %.4f, ölçülenle %.4f; tepe doğru λ\'da %.2f' % ((q - prof[i]).mean(), .1 * prof.max(), .1 * q.mean(), np.mean(i == prof.argmax()) if ad[0] == 'A' else np.nan))
    print('6. evrim koşusu sayısı, 20 tohum × 5 koşul = 100\'e göre: 24 × 5 = %d, 24 × 6 (λ = 4 betimsel) = %d, 20 × 6 = %d, 30 × 5 = %d' % (120, 144, 120, 150))


if __name__ == '__main__':
    main()
