"""
Gemini 9 kör paketinin benzetim sayıları, sürüm 1 (§24.137). Yardımcı; sahte (normal) sayılar, proje verisi okumaz.
olcut_hazirlik.py'de olmayan sayılar: seçilmiş üç koşulda yanlış "değişiyor", c0'ın eşiği, c1 ve c2'nin sıklığı, alfa 0,10, iki taze ES.
Birim: ES'ler arası sd = 1; sınama gürültüsü se = 0,3. %90 aralığın yarı genişliği 1,796·se (t, 11 sd).

Kullanım: python paket9_dogrula.py [--tekrar 60000]
"""
import argparse
import numpy as np
from scipy import stats

SURUM = 1
SE = 0.3
H = 1.796 * SE


def veri(rng, *b):
    return rng.normal(size=b) + SE * rng.normal(size=b)


def F_testi(z, alfa=0.05):
    """z: (R, koşul, ES). Döner: (reddedildi mi, koşul ortalamaları, grup içi varyans)."""
    k, n = z.shape[1:]; c = z.mean(2)
    ic = ((z - c[..., None]) ** 2).sum((1, 2)) / (k * (n - 1))
    ar = n * ((c - c.mean(1, keepdims=True)) ** 2).sum(1) / (k - 1)
    return ar / ic > stats.f.ppf(1 - alfa, k - 1, k * (n - 1)), c, ic


def secilmis(rng, R, ortak, sabit_ust):
    """Yedi λ, gerçek fark yok, ortak gerçek değer 'ortak'. Üst koşul: sabit son λ ya da en yüksek; L1 1/3'e, sonra L2 2/3'e en yakın.
    Döner: (kayıtlı kural, üç ES, yalnızca iki taze ES) yanlış "değişiyor" oranları."""
    g = veri(rng, R, 7, 3); y = g[:, :, 0] + ortak; r = np.arange(R)
    b = veri(rng, R, 2, 3); b[:, 0, 0] = g[:, 1, 0]; b[:, 1, 0] = g[:, 6, 0]; T = np.ptp(b, axis=2).max(1)
    ust = np.full(R, 6) if sabit_ust else y.argmax(1); mx = y.max(1)[:, None]
    d1, d2 = abs(y - mx / 3), abs(y - 2 * mx / 3); d1[r, ust] = d2[r, ust] = np.inf
    l1 = d1.argmin(1); d2[r, l1] = np.inf; s = np.stack([ust, l1, d2.argmin(1)], 1)
    a = np.ptp(np.take_along_axis(y, s, 1), axis=1); z = np.take_along_axis(g, s[..., None], 1)
    return np.mean((a > T) & (a > 2 * H)), F_testi(z)[0].mean(), F_testi(z[:, :, 1:])[0].mean()


def c0(rng, R, k):
    """Bellek değersizken en az bir koşulda 'ΔF > 0 gösterildi': (yalnızca sınama tohumları, üç ES'in t aralığı)."""
    z = veri(rng, R, k, 3); t = z.mean(2) - stats.t.ppf(.95, 2) * z.std(2, ddof=1) / 3 ** .5
    return np.mean((z[:, :, 0] > H).any(1)), np.mean((t > 0).any(1))


def c1c2(rng, R, k):
    """3. seçenek, gerçek fark yok: (fark, c1, c2). T: ilk ve son koşulun üç ES'inin açıklığının büyüğü."""
    z = veri(rng, R, k, 3); f, c, ic = F_testi(z); T = np.ptp(z[:, [0, -1]], axis=2).max(1)
    e = np.ptp(c, axis=1) + stats.t.ppf(.95, 2 * k) * np.sqrt(2 * ic / 3) < T
    return f.mean(), (~f & e).mean(), (~f & ~e).mean()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tekrar', type=int, default=60000); R = ap.parse_args().tekrar
    rng = np.random.default_rng(9)
    for o in (2, 3, 5, 10, 20):
        print(f'ortak={o}: ' + ' | '.join(ad + ' kural %.3f, 3 ES %.3f, iki taze %.3f' % secilmis(rng, R, o, s) for ad, s in (('sabit üst', True), ('en yüksek', False))))
    for k in (3, 4):
        print(f'k={k}: c0 tohum %.3f, ES %.3f' % c0(rng, R, k), '| fark %.3f, c1 %.3f, c2 %.3f' % c1c2(rng, R, k))
    for alfa in (.05, .10):
        for n in (2, 3, 4):
            print(f'alfa={alfa}, ES={n}: ' + '  '.join('d=%g: %.3f' % (d, F_testi(veri(rng, R, 4, n) + np.linspace(0, d, 4)[None, :, None], alfa)[0].mean()) for d in (0, 1, 2, 3, 4, 6)))
    tek = np.array([0, 0, 0, 3.])[None, :, None]
    print('üç kat, tek koşuldan, 3 ES: %.3f' % F_testi(veri(rng, R, 4, 3) + tek)[0].mean())
    for sd in (.12, .17):
        x = sd * rng.normal(size=(R, 24)); m = x.mean(1); q = stats.t.ppf(.95, 23) * x.std(1, ddof=1) / 24 ** .5
        print(f'TOST ±0,10, 24 koşu, sd={sd}: üç koşul birden %.3f' % np.mean((m - q > -.1) & (m + q < .1)) ** 3)


if __name__ == '__main__':
    main()
