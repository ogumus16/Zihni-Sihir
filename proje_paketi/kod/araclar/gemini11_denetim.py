"""Gemini 11 yanıtlarının sayısal iddiaları, sürüm 1 (yardımcı; §24.149 C).
Sahte M_zaman; proje verisi okumaz. paket11_dogrula.py'nin tanımlarını kullanır."""
import numpy as np
from scipy import stats
import paket11_dogrula as P

ALT = ['1/1024', '1', '1/64']


def ms(k):
    return [k * P.DF[c] / P.DF['1/64'] for c in ALT]


def iki_kol(k, n, tur, yin=20000):
    """İki özdeş kol: (havuz ortalaması, uç farkı) kestirimleri ve sh'leri."""
    dh = dv = 0.0
    kos = []
    for m in ms(k):
        a, b = P.cek(m, n, yin, tur), P.cek(m, n, yin, tur)
        kos.append((b.mean(1) - a.mean(1), (a.var(1, ddof=1) + b.var(1, ddof=1)) / n))
    h = np.mean([x[0] for x in kos], 0), np.sqrt(np.sum([x[1] for x in kos], 0)) / 3
    e = kos[2][0] - kos[0][0], np.sqrt(kos[2][1] + kos[0][1])
    return h, e


def esd(x, sd, delta, v):
    q = stats.t.ppf(0.95, v) * sd
    return (x - q > -delta) & (x + q < delta)


def main():
    print('1. özdeş iki kolda eşdeğerlik gösterme olasılığı')
    print('   dağılım k n | havuz ±.10 ±.15 | uç farkı ±.10 ±.15 | ikisi ±.10 | havuz .10 ve uç .15')
    for tur, k in (('normal', .2), ('tepe', .2), ('tepe', .4)):
        for n in (32, 50, 64, 100, 128):
            h, e = iki_kol(k, n, tur)
            v1, v2 = 6 * (n - 1), 4 * (n - 1)
            H = {d: esd(*h, d, v1) for d in (.10, .15)}
            U = {d: esd(*e, d, v2) for d in (.10, .15)}
            print(f'   {tur:6s} {k} {n:3d} | {H[.1].mean():.2f} {H[.15].mean():.2f} | '
                  f'{U[.1].mean():.2f} {U[.15].mean():.2f} | {(H[.1] & U[.1]).mean():.2f} | '
                  f'{(H[.1] & U[.15]).mean():.2f}')
    z = stats.norm.ppf
    print('2. tek koşul, ±.10, güç .80 için n: sd .17 → %.0f, sd .30 → %.0f, sd .35 → %.0f'
          % tuple(2 * s * s * (z(.95) + z(.9)) ** 2 / .01 for s in (.17, .30, .35)))
    print('   uç farkı, ±.10, güç .80 için n: sd .17 → %.0f' % (4 * .17 ** 2 * (z(.95) + z(.9)) ** 2 / .01))
    print('   0,10 farkı üç koşul düzeltmeli yakalama, güç .80: n %.0f'
          % (2 * .17 ** 2 * (z(1 - .05 / 6) + z(.8)) ** 2 / .01))
    print('3. ana sınama, altı λ, tam hüküm / şartsız: koşu sayısıyla (N = 3n/4)')
    for tur, k in (('normal', .1), ('normal', .2), ('tepe', .1), ('tepe', .2), ('tepe', .3), ('tepe', .4)):
        s = []
        for n in (32, 64, 128):
            m = ms(k)
            g = [P.cek(0., 3 * n // 4, 4000, tur)] + [P.cek(x, n, 4000, tur) for x in m]
            a, b = P.jt_p(g) < .05, P.jt_p(g[1:]) < .05
            s.append(f'{(a & b).mean():.2f}/{a.mean():.2f}')
        print(f'   {tur:6s} k={k}: n=32 {s[0]}  64 {s[1]}  128 {s[2]}')
    print('4. ES takımı sayısı ve bedel (3,25 birim)')
    for ad, t in (('E: 3 λ × 5', 15), ('E+: 7 λ tarama + 3 × 4', 19), ('E+: ek bir λ', 23)):
        print(f'   {ad}: {t} takım, {t * 3.25:.0f} birim')
    print('5. 32 → 64 koşu, üç λ, kol başına: %d–%d birim' % (4 * 2, 4 * 8))


if __name__ == '__main__':
    main()
