"""
Ölçüt tartışmasının hazırlığı için davranış hesapları, sürüm 1 (§24.134, §24.135). Yardımcı; veri üretmez, proje verisi okumaz.
Bütün girdiler sahte (normal) sayılardır; ölçek serbesttir (ES gürültüsü sd = 1 birim ya da M ölçeğinde verilen sd).

  h1  §24.40 C'nin T kuralı "en az bir çift ayırt edildi" diye (c) ölçütü yapılırsa yanlış "değişiyor" oranı
  h2  Aynı sorunun ES yinelemeli biçimi (koşul başına k ES; tek yönlü varyans çözümlemesi)
  h3  Üç göletli oybirliği kuralının gücü (sürüklenme sd'si cinsinden)
  h4  Eşdeğerlik sınamasının (TOST) gücü, sınır 0,10
  h5  Okunabilir koşu sayısı >= 20 olma olasılığı
  h6  Eğilim testinin (Jonckheere–Terpstra) gücü: tepe koşulun dışarıda kalması
  h7  Aynı sınamanın beş koşullu basamak biçiminde gücü

Kullanım: python olcut_hazirlik.py [--tekrar 20000]
"""
import argparse
import numpy as np
from scipy import stats

SURUM = 1


def h1(rng, R, k, se):
    """k koşul, her birinde tek ES (sd 1) + sınama gürültüsü (sd se). T = iki taban koşulunda üç ES'in açıklığının büyüğü.
    Kural: |fark| > T ve %90 aralıklar ayrık (yarı genişlik 1,796·se), en az bir çift."""
    x = rng.normal(size=(R, k)) + se * rng.normal(size=(R, k))
    b = rng.normal(size=(R, 2, 3)) + se * rng.normal(size=(R, 2, 3))
    b[:, 0, 0] = x[:, 0]; b[:, 1, 0] = x[:, -1]              # tabanın birinci ES'i halkanın kendisi
    T = np.ptp(b, axis=2).max(1)
    a = np.ptp(x, axis=1)                                     # en uzak çift ayırt edilmezse hiçbiri edilmez
    return float(np.mean((a > T) & (a > 2 * 1.796 * se)))


def h1_bag(rng, R, k, se):
    """§24.26 m. 5'in bağ kuralı: %90 aralıkları (yarı genişlik 1,796·se) çakışanlar aynı sırada (zincirleme).
    Gerçek fark yokken en az iki sıra kalma oranı."""
    x = np.sort(rng.normal(size=(R, k)) + se * rng.normal(size=(R, k)), 1)
    return float(np.mean((np.diff(x, axis=1) > 2 * 1.796 * se).any(1)))


def h1_guc(rng, R, k, se, d):
    """Gerçek değerler eşit aralıklı, uçlar arası d (ES sd'si cinsinden)."""
    mu = np.linspace(0, d, k)
    x = mu + rng.normal(size=(R, k)) + se * rng.normal(size=(R, k))
    b = rng.normal(size=(R, 2, 3)) + se * rng.normal(size=(R, 2, 3))
    b[:, 0, 0] = x[:, 0] - mu[0]; b[:, 1, 0] = x[:, -1] - mu[-1]
    T = np.ptp(b, axis=2).max(1); a = np.ptp(x, axis=1)
    return float(np.mean((a > T) & (a > 2 * 1.796 * se)))


def h2(rng, R, k, n, se, d, alfa=0.05):
    mu = np.linspace(0, d, k)[None, :, None]
    x = mu + rng.normal(size=(R, k, n)) + se * rng.normal(size=(R, k, n))
    m = x.mean(2); ic = ((x - m[..., None]) ** 2).sum((1, 2)) / (k * (n - 1))
    ar = n * ((m - m.mean(1, keepdims=True)) ** 2).sum(1) / (k - 1)
    return float(np.mean(ar / ic > stats.f.ppf(1 - alfa, k - 1, k * (n - 1))))


def h2_secim(rng, R, se=0.3, alfa=0.05):
    """Gerçek fark yok, 7 λ. Koşullar ilk ES'in ΔF'sine göre seçilir (en düşük, en yüksek, iki ara).
    Döner: (üç ES'in hepsiyle, yalnızca seçimden sonra koşulan iki taze ES ile) yanlış "değişiyor" oranı."""
    x = rng.normal(size=(R, 7, 3)) + se * rng.normal(size=(R, 7, 3))
    s = np.argsort(x[:, :, 0], 1)[:, [0, 2, 4, 6]]
    y = np.take_along_axis(x, s[..., None], 1)
    def p(z):
        k, n = z.shape[1:]; m = z.mean(2)
        ic = ((z - m[..., None]) ** 2).sum((1, 2)) / (k * (n - 1))
        ar = n * ((m - m.mean(1, keepdims=True)) ** 2).sum(1) / (k - 1)
        return float(np.mean(ar / ic > stats.f.ppf(1 - alfa, k - 1, k * (n - 1))))
    return p(y), p(y[:, :, 1:])


def h3(rng, R, d, s=1.0):
    """v_i ~ N(d, s); eşik: üç kendisiyle yarışın en büyük |r|'si. Üç göletin eşiği ortak (aynı t*)."""
    v = d + s * rng.normal(size=(R, 3)); e = np.abs(s * rng.normal(size=(R, 3))).max(1)
    return float(np.mean((v > e[:, None]).all(1)))


def h4(rng, R, n, sd, sinir=0.10, mu=0.0):
    x = mu + sd * rng.normal(size=(R, n)); m = x.mean(1); se = x.std(1, ddof=1) / np.sqrt(n)
    t = stats.t.ppf(0.95, n - 1)
    return float(np.mean((m - t * se > -sinir) & (m + t * se < sinir)))


def h4_iki(rng, R, n, pay, yuksek=0.8, sd=0.07, sinir=0.10):
    """İki tepeli: koşuların 'pay' kadarı M = yuksek, öbürleri 0. Dönen: TOST 'eşdeğer' oranı."""
    x = np.where(rng.random((R, n)) < pay, yuksek, 0.0) + sd * rng.normal(size=(R, n))
    m = x.mean(1); se = x.std(1, ddof=1) / np.sqrt(n); t = stats.t.ppf(0.95, n - 1)
    return float(np.mean((m - t * se > -sinir) & (m + t * se < sinir)))


def h5(n, p, en_az=20):
    return float(stats.binom.sf(en_az - 1, n, 1 - p))


def jt_p(g):
    k = len(g); S = np.zeros(g[0].shape[0])
    for i in range(k):
        for j in range(i + 1, k):
            S += (g[j][:, None, :] > g[i][:, :, None]).sum((1, 2))
    n = np.array([x.shape[1] for x in g]); N = n.sum()
    mu = (N ** 2 - (n ** 2).sum()) / 4; var = (N ** 2 * (2 * N + 3) - (n ** 2 * (2 * n + 3)).sum()) / 72
    return stats.norm.sf((S - mu) / np.sqrt(var))


def h6(rng, R, mu, n, sd):
    return float(np.mean(jt_p([m + sd * rng.normal(size=(R, n)) for m in mu]) < 0.05))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tekrar', type=int, default=20000); a = ap.parse_args()
    R = a.tekrar; rng = np.random.default_rng(20261229)
    print('h1 yanlış "değişiyor" (gerçek fark yok); satır: sınama se / ES sd')
    for se in (0.1, 0.3, 1.0):
        print(f'  se={se}: ' + '  '.join(f'k={k}: {h1(rng, R, k, se):.3f}' for k in (2, 3, 4, 7)))
    r2 = np.random.default_rng(1)
    print('h1 bağ kuralı, yanlış "değişiyor", k=4: ' + '  '.join(f'se={se}: {h1_bag(r2, R, 4, se):.3f}' for se in (0.1, 0.3, 1.0)))
    print('h1 güç, k=4, se=0,3: ' + '  '.join(f'd={d}: {h1_guc(rng, R, 4, .3, d):.3f}' for d in (0, 1, 2, 3, 4, 6)))
    print('h2 (varyans çözümlemesi, alfa 0,05), k=4, se=0,3')
    for n in (2, 3, 4):
        print(f'  ES={n}: ' + '  '.join(f'd={d}: {h2(rng, R, 4, n, .3, d):.3f}' for d in (0, 1, 2, 3, 4, 6)))
    print('h2 seçimden sonra, k=4: üç ES hepsi %.3f; yalnızca iki taze ES %.3f' % h2_secim(rng, R))
    print('h3 oybirliği: ' + '  '.join(f'd={d}s: {h3(rng, R, d):.3f}' for d in (0, 1, 2, 3, 4, 5)))
    print('h4 TOST gücü, sınır 0,10')
    for sd in (0.07, 0.12, 0.17, 0.25):
        print(f'  sd={sd}: ' + '  '.join(f'n={n}: {h4(rng, R, n, sd):.3f}' for n in (20, 24, 30)) +
              f'  | gerçek 0,10 iken (yanlış eşdeğer) n=20: {h4(rng, R, 20, sd, mu=.1):.3f}')
    print('h4 iki tepeli (sd 0,07; yüksek M 0,8), "eşdeğer" oranı')
    for pay in (0.0, 0.02, 0.05, 0.10):
        print(f'  bellekli koşu payı {pay} (ortalama M {0.8*pay:.3f}): ' + '  '.join(f'n={n}: {h4_iki(rng, R, n, pay):.3f}' for n in (20, 24, 30)))
    print('h5 okunabilir koşu >= 20')
    for p in (0.02, 0.05, 0.10):
        print(f'  kayıp={p}: ' + '  '.join(f'n={n}: {h5(n, p):.3f} (beş koşul {h5(n, p)**5:.3f})' for n in (20, 22, 24, 26, 30)))
    print('h6 JT gücü, n=20, sd 0,17; M = u·etki, u koşulların sıralama değişkeni')
    for etki in (0.10, 0.15, 0.20):
        print(f'  etki={etki}: tepe içeride (0, 1/3, 2/3, 1): {h6(rng, R // 10, np.array([0, 1/3, 2/3, 1]) * etki, 20, .17):.3f}'
              f'  tepe dışarıda (0, 1/3, 0,6, 2/3): {h6(rng, R // 10, np.array([0, 1/3, 0.6, 2/3]) * etki, 20, .17):.3f}')
    print('h7 JT gücü, beş koşul (N, E3 = 0; öbür üçü delta), sd 0,17')
    for dl in (0.08, 0.10, 0.15):
        print(f'  delta={dl}: ' + '  '.join(f'n={n}: {h6(rng, R // 10, np.array([0, 0, dl, dl, dl]), n, .17):.3f}' for n in (20, 24, 30)))


if __name__ == '__main__':
    main()
