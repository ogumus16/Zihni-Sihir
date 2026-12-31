"""E yolunun karşılaştırma ölçütü ve tarama cümlesi, sürüm 1 (yardımcı; §24.134 Ek 6).

Sahte M_zaman; proje verisi okumaz. Girdiler paket11_dogrula.py'nin A0B0 ΔF'leri.
Eğim: yeni kol eksi eski kol, (en yüksek ΔF'li koşul - en düşük ΔF'li koşul).
Havuz: yeni kol eksi eski kol, λ koşullarının eşit ağırlıklı ortalaması.
İkisi de Welch t (Satterthwaite), iki yönlü; iki sınamada Holm, α = 0,05.
"""
import numpy as np
from scipy import stats
import paket11_dogrula as P

ALT = ['1/1024', '1', '1/64']          # ΔF'ye göre artan (altı λ'lı küme)
PAY = {'1/1024': 0.000, '1': 0.200, '1/64': 0.090}
DF4 = 0.238                            # λ = 4, §24.44 (yalnızca tepe hesabı için)


def welch(kat, a, b):
    """kat: koşul katsayıları; a, b: koşul başına (yineleme, n) dizileri."""
    f, v, p = 0.0, 0.0, 0.0
    for c, x, y in zip(kat, a, b):
        f = f + c * (y.mean(1) - x.mean(1))
        for g in (x, y):
            q = c * c * g.var(1, ddof=1) / g.shape[1]
            v, p = v + q, p + q * q / (g.shape[1] - 1)
    return 2 * stats.t.sf(np.abs(f) / np.sqrt(v), v * v / p)


def sina(m1, m2, n, tur, yin=20000):
    a = [P.cek(m, n, yin, tur) for m in m1]
    b = [P.cek(m, n, yin, tur) for m in m2]
    k = len(m1)
    pe = welch([-1] + [0] * (k - 2) + [1], a, b)
    ph = welch([1 / k] * k, a, b)
    kos = np.array([welch([1], [x], [y]) for x, y in zip(a, b)])
    holm = np.minimum(pe, ph) < .025
    e = np.where(pe <= ph, pe < .025, holm & (pe < .05))
    h = np.where(ph < pe, ph < .025, holm & (ph < .05))
    return e.mean(), h.mean(), holm.mean(), (kos.min(0) < .05 / k).mean(), (pe < .05).mean(), (ph < .05).mean()


def main():
    s = np.array([P.DF[c] / P.DF['1/64'] for c in ALT])
    pay = np.array([PAY[c] for c in ALT])
    o = .2 * s
    sen = [('özdeş', o, o),
           ('eğilim yok, ortalama aynı', o, np.full(3, o.mean())),
           ('yeni kolda bellek yok', o, 0 * o),
           ('yeni kolda yarıya iniyor', o, o / 2),
           ('yalnızca tepede -0,10', o, o - [0, 0, .1]),
           ('eski kol: yalnızca λ = 1; yeni: yok', np.array([0, .2, 0]), 0 * o),
           ('eski kol: takılı payla; yeni: yok', pay, 0 * o),
           ('iki koşul, özdeş', o[[0, 2]], o[[0, 2]]),
           ('iki koşul, yeni kolda bellek yok', o[[0, 2]], 0 * o[:2])]
    print('1. fark deme olasılığı: eğim / havuz / en az biri (Holm) | koşul başına Holm | düzeltmesiz eğim, havuz')
    for tur in ('normal', 'tepe'):
        for n in (24, 32, 64):
            for ad, a, b in sen:
                print(f'   {tur:6s} {n} {ad:38s} ' + '%.2f / %.2f / %.2f | %.2f | %.2f, %.2f' % sina(a, b, n, tur))
    print('2. özdeş kollarda cümle satırları (k = 0,20): eski tam; eski tam ve yeni tam değil;')
    print('   aynı koşulda doğrudan fark da yok (hüküm ayrışması farksız)')
    for tur in ('normal', 'tepe'):
        for n in (32, 64):
            y = 4000
            g = []
            for _ in range(2):
                x = [P.cek(0., 3 * n // 4, y, tur)] + [P.cek(m, n, y, tur) for m in o]
                g.append((x, (P.jt_p(x) < .05) & (P.jt_p(x[1:]) < .05)))
            pe = welch([-1, 0, 1], g[0][0][1:], g[1][0][1:])
            ph = welch([1 / 3] * 3, g[0][0][1:], g[1][0][1:])
            fark = np.minimum(pe, ph) < .025
            ay = g[0][1] != g[1][1]
            print(f'   {tur:6s} {n}: {g[0][1].mean():.2f}  {(g[0][1] & ~g[1][1]).mean():.2f}'
                  f'  ayrışma ve fark yok {(ay & ~fark).mean():.2f}')
    print('3. tarama: iki kolun gerçek ΔF\'si aynıyken tek ES\'li tepenin ayrı λ\'da çıkması')
    alti = np.array(list(P.DF.values()))
    for ad, d in (('altı λ', alti), ('yedi λ', np.append(alti, DF4))):
        r = [(np.argmax(d + P.R.normal(0, sd, (200000, d.size)), 1)
              != np.argmax(d + P.R.normal(0, sd, (200000, d.size)), 1)).mean()
             for sd in (.03, .05, .08)]
        print(f'   {ad}: ES sd 0,03 / 0,05 / 0,08: ' + ' / '.join(f'{x:.2f}' for x in r))
    print('4. yeni kolun ES takımları (3,25 birim): üç koşul %.0f + tarama %.0f; dört koşul %.0f + %.0f'
          % (15 * 3.25, 4 * 3.25, 20 * 3.25, 3 * 3.25))
    print('5. aktarım ölçümü: (kol 2) x (3L x n + N) x 2 kip x 3 tohum, 252 sınama 0,21 birim')
    for n in (32, 64):
        t = 2 * (3 * n + 3 * n // 4) * 2 * 3 * .21 / 252
        print(f'   n = {n}: {t * 1.45:.1f}–{t * 3.45:.1f} birim')


if __name__ == '__main__':
    main()
