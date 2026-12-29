"""
Gemini 9 kör paketine gelen yanıtların sayısal iddialarının denetimi, sürüm 1 (§24.138). Yardımcı; sahte sayılar, proje verisi okumaz.
paket9_dogrula.py ile aynı birim: ES'ler arası sd = 1; sınama gürültüsü se = 0,3. Aynı klasörden içe aktarır.

Kullanım: python gemini9_kor_denetim.py [--tekrar 40000]
"""
import argparse
import numpy as np
from scipy import stats
from paket9_dogrula import SE, H, F_testi, veri

SURUM = 1


def sec(rng, R, n, ortak, sabit_ust):
    """paket9_dogrula.secilmis ile aynı seçim, n ES'le. Döner: seçilen üç koşulun verisi (R, 3, n); 0. sıra üst uç. Gerçek fark yok."""
    g = veri(rng, R, 7, n); y = g[:, :, 0] + ortak; r = np.arange(R)
    ust = np.full(R, 6) if sabit_ust else y.argmax(1); mx = y.max(1)[:, None]
    d1, d2 = abs(y - mx / 3), abs(y - 2 * mx / 3); d1[r, ust] = d2[r, ust] = np.inf
    l1 = d1.argmin(1); d2[r, l1] = np.inf; s = np.stack([ust, l1, d2.argmin(1)], 1)
    return np.take_along_axis(g, s[..., None], 1)


def t_p(z):
    """Koşul başına tek yönlü t sınaması (ortalama > 0), p."""
    n = z.shape[2]
    return stats.t.sf(z.mean(2) / (z.std(2, ddof=1) / n ** .5), n - 1)


def holm_en_az_bir(p, alfa=0.05):
    return np.mean(p.min(1) < alfa / p.shape[1])


def welch(z, alfa=0.05):
    k, n = z.shape[1:]; m = z.mean(2); w = n / z.var(2, ddof=1); W = w.sum(1); g = (w * m).sum(1) / W
    L = ((1 - w / W[:, None]) ** 2 / (n - 1)).sum(1)
    F = (w * (m - g[:, None]) ** 2).sum(1) / (k - 1) / (1 + 2 * (k - 2) / (k * k - 1) * L)
    return F > stats.f.ppf(1 - alfa, k - 1, (k * k - 1) / (3 * L))


def permutasyon(rng, z, alfa=0.05, B=400):
    """F ile aynı sıralamayı veren gruplar arası kareler toplamı; B rastgele karıştırma, gözlem dahil."""
    R, k, n = z.shape; d = z.reshape(R, -1); s0 = (z.mean(2) ** 2).sum(1); sayi = np.ones(R)
    for _ in range(B):
        sayi += (d[:, rng.permutation(k * n)].reshape(R, k, n).mean(2) ** 2).sum(1) >= s0 - 1e-12
    return sayi / (B + 1) <= alfa


def takilma(rng, R, k, n, p, dusus):
    """İki tepeli: her ES p olasılıkla 'dusus' kadar düşük bir yerel çözümde kalır."""
    return veri(rng, R, k, n) - dusus * (rng.random((R, k, n)) < p)


def esdeger(z, T):
    k, n = z.shape[1:]; f, c, ic = F_testi(z)
    e = np.ptp(c, axis=1) + stats.t.ppf(.95, k * (n - 1)) * np.sqrt(2 * ic / n) < T
    return f.mean(), (~f & e).mean(), (~f & ~e).mean(), (f & e).mean()


def acik(x):
    return np.ptp(x, axis=2).max(1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tekrar', type=int, default=40000); R = ap.parse_args().tekrar
    rng = np.random.default_rng(138)
    a = np.ptp(rng.normal(size=(R * 5, 3)), axis=1); b = np.ptp(rng.normal(size=(R * 5, 2, 3)), axis=2).max(1)
    print('1. üç gözlemin açıklığı: ort %.2f, sd %.2f, %%5 %.2f, %%95 %.2f | iki λ\'nın büyüğü %%5 %.2f, %%95 %.2f' % (a.mean(), a.std(), *np.quantile(a, [.05, .95]), *np.quantile(b, [.05, .95])))
    p = np.mean(veri(rng, R * 5) > H); print('2. A eşiği, ES başına %.3f; 12 ES\'ten herhangi biri %.3f' % (p, 1 - (1 - p) ** 12))
    print('3. seçilmiş üç koşul, fark yok (ortak düzey 5):')
    for ad, s in (('üst uç (i)', True), ('üst uç (ii)', False)):
        for n in (3, 4):
            z = sec(rng, R, n, 5, s); q = sec(rng, R, n, 0, s)
            print(f'   {ad}, {n} ES: F α=.05 %.3f, α=.10 %.3f | c0 (bellek değersiz): C %.3f, C + Holm %.3f, C yalnızca taze %.3f, Holm + taze %.3f' % (
                F_testi(z)[0].mean(), F_testi(z, .1)[0].mean(), np.mean(t_p(q).min(1) < .05), holm_en_az_bir(t_p(q)),
                np.mean(t_p(q[:, :, 1:]).min(1) < .05), holm_en_az_bir(t_p(q[:, :, 1:]))))
    print('4. c0, dört koşul, düzeltmesiz C ve Holm; bütün koşullarda gerçek ΔF = d (ES sd):')
    for n in (3, 4):
        print(f'   {n} ES: ' + '  '.join('d=%g: %.2f / %.2f' % (d, np.mean(t_p(x := veri(rng, R, 4, n) + d).min(1) < .05), holm_en_az_bir(t_p(x))) for d in (0, 1, 2, 3, 5)))
    print('5. c1 ve c2, dört koşul, fark yok (fark, c1, c2; dördüncü sayı: fark anlamlı ama aralık [−T; T] içinde):')
    for n in (3, 4):
        z = veri(rng, R, 4, n); print(f'   {n} ES: T seçilen koşullardan %.3f %.3f %.3f %.3f' % esdeger(z, acik(z[:, [0, -1], :3])), '| T bağımsız %.3f %.3f %.3f %.3f' % esdeger(z, acik(veri(rng, R, 2, 3))))
    for n in (3,):
        z = veri(rng, R, 4, n) + np.linspace(0, 2, 4)[None, :, None]; print('   gerçek fark 2 sd, 3 ES: %.3f %.3f %.3f %.3f' % esdeger(z, acik(z[:, [0, -1]])))
        z = veri(rng, R, 4, n); T = acik(takilma(rng, R, 2, 3, .33, 8)); print('   T\'nin λ\'larında takılma (p=.33, 8 sd), fark yok: %.3f %.3f %.3f %.3f' % esdeger(z, T))
        z = z + np.linspace(0, 2, 4)[None, :, None]; print('   aynısı, gerçek fark 2 sd: %.3f %.3f %.3f %.3f' % esdeger(z, T))
    print('6. sınamanın dayanıklılığı, dört koşul (F / Welch / permütasyon):')
    r = min(R, 8000)
    for ad, p_, dus in (('normal', 0, 0), ('takılma p=.1, 5 sd', .1, 5), ('takılma p=.33, 5 sd', .33, 5)):
        for n in (3, 4):
            s = []
            for d in (0, 3, 6):
                z = takilma(rng, r, 4, n, p_, dus) + np.linspace(0, d, 4)[None, :, None]
                s.append('d=%g: %.2f / %.2f / %.2f' % (d, F_testi(z)[0].mean(), welch(z).mean(), permutasyon(rng, z).mean()))
            print(f'   {ad}, {n} ES: ' + '  '.join(s))
    sd = np.array([.2, .2, .2, 2.])[None, :, None]; z = rng.normal(size=(r, 4, 3)) * sd
    print('   eşit olmayan varyans (0,2; 0,2; 0,2; 2), fark yok, 3 ES: %.2f / %.2f / %.2f' % (F_testi(z)[0].mean(), welch(z).mean(), permutasyon(rng, z).mean()))
    for ad, z in (('t, 2 sd', rng.standard_t(2, size=(R, 7, 3))), ('ender sıçrama p=.05, +5 sd', veri(rng, R, 7, 3) + 5 * (rng.random((R, 7, 3)) < .05)),
                  ('lognormal', rng.lognormal(0, 1, size=(R, 7, 3)))):
        u = z[:, :, 0].argmax(1); i = np.arange(R); s = np.stack([z[i, (u + j) % 7] for j in range(3)], 1)
        print(f'7. normal olmayan ES dağılımı ({ad}), üst uç (ii), öbür iki koşul rastgele, 3 ES: F %.3f, permütasyon %.3f' % (F_testi(s)[0].mean(), permutasyon(rng, s[:r]).mean()))
    print('8. örnek 0,70 0,68 0,05 | 0,1 0,1 0,12 | 0,3 0,32 0,28 | 0,5 0,52 0,48: p = %.3f' % stats.f_oneway([.70, .68, .05], [.1, .1, .12], [.3, .32, .28], [.5, .52, .48]).pvalue)
    print('9. alt uç: gerçek ΔF = x (ES sd) olan tek λ\'nın ilk ES\'te "alt uç" sayılması; en yüksek ΔF = M:')
    for M in (5, 10, 20):
        print(f'   M={M}: ' + '  '.join('x=%.2f M: %.3f' % (o, np.mean(veri(rng, R) + o * M + H < .1 * M)) for o in (0, .1, .2, .3)))
    z = veri(rng, R, 4, 3); f3 = F_testi(z)[0]; z6 = np.concatenate([z, veri(rng, R, 4, 3)], 2)
    print('10. c2\'den sonra aynı veriye 3 ES eklenip yeniden sınanırsa toplam yanlış alarm: %.3f' % np.mean(f3 | F_testi(z6)[0]))


if __name__ == '__main__':
    main()
