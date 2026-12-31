"""Gemini 11 paketinin benzetim sayıları, sürüm 1 (yardımcı; §24.148 A).

D-039 m. 2, 4, 5 ve Ek m. 3'ün sayılarını yalnızca belgelerdeki tanımlardan
yeniden hesaplar. Denetmenin betikleri görülmedi. Evrim verisi okumaz: girdiler
A0B0'ın ΔF'leri ile §24.147'nin D ve GA90 değerleri, M_zaman'lar sahtedir.
"""
import numpy as np
from scipy import stats
from scipy.special import ndtr

R = np.random.default_rng(20261231)
ALFA = 0.05
SD = 0.17
DF = {'1/1024': 0.105, '1/256': 0.367, '1/64': 0.423, '1/16': 0.332,
      '1/4': 0.252, '1': 0.261}
# λ: (D, GA90 alt, GA90 üst), §24.147 B
D90 = {'1/1024': (-0.199, -0.351, -0.050), '1/256': (-0.402, -0.553, -0.250),
       '1/64': (-0.584, -0.782, -0.381), '1/16': (-0.374, -0.520, -0.228),
       '1/4': (0.055, -0.090, 0.197), '1': (-0.243, -0.352, -0.134)}
DELTA = np.log(1.5)


def sec(kume):
    """Tepe, sonra 1/3'e, sonra 2/3'e en yakın kalan λ (§24.134 Ek 2 m. 1)."""
    tepe = max(kume, key=DF.get)
    kalan = [k for k in kume if k != tepe]
    out = [tepe]
    for h in (1 / 3, 2 / 3):
        s = min(kalan, key=lambda k: abs(DF[k] - h * DF[tepe]))
        kalan.remove(s)
        out.append(s)
    return sorted(out, key=DF.get)


def jt_p(gruplar):
    """Tek yönlü Jonckheere-Terpstra, normal yaklaşım, bağ düzeltmeli.
    gruplar: her biri (yineleme, n). Çıktı: yineleme başına p."""
    ns = np.array([g.shape[1] for g in gruplar])
    N = ns.sum()
    J = 0.0
    for a in range(len(gruplar)):
        for b in range(a + 1, len(gruplar)):
            fark = gruplar[b][:, None, :] - gruplar[a][:, :, None]
            J = J + (fark > 0).sum((1, 2)) + 0.5 * (fark == 0).sum((1, 2))
    ort = (N ** 2 - (ns ** 2).sum()) / 4
    var = (N ** 2 * (2 * N + 3) - (ns ** 2 * (2 * ns + 3)).sum()) / 72
    return 1 - ndtr((J - ort) / np.sqrt(var))


def cek(m, n, yin, tur, gur=0.05):
    """'normal': N(m, SD). 'tepe': 0 ya da 0,8 (olasılık m/0,8) + küçük gürültü."""
    if tur == 'normal':
        return R.normal(m, SD, (yin, n))
    return 0.8 * (R.random((yin, n)) < m / 0.8) + R.normal(0, gur, (yin, n))


def guc(kos, k, tur, yin=8000, gur=0.05):
    ms = [k * DF[c] / DF['1/64'] for c in kos]
    g = [cek(0.0, 24, yin, tur, gur)] + [cek(m, 32, yin, tur, gur) for m in ms]
    hep = jt_p(g) < ALFA
    ls = jt_p(g[1:]) < ALFA
    return (hep & ls).mean(), hep.mean()


def kollar(m, fark, tur, yin=40000, n=32, kosul=3, gur=0.05):
    """İki kolun farkı: ±0,10 eşdeğerlik (%90 aralık) ve farkı yakalama
    (iki yönlü, Bonferroni, koşul sayısı kadar)."""
    a, b = cek(m, n, yin, tur, gur), cek(m + fark, n, yin, tur, gur)
    d = b.mean(1) - a.mean(1)
    s = np.sqrt((a.var(1, ddof=1) + b.var(1, ddof=1)) / n)
    v = 2 * n - 2
    q = stats.t.ppf(0.95, v) * s
    es = (d - q > -0.10) & (d + q < 0.10)
    f = np.abs(d) > stats.t.ppf(1 - ALFA / (2 * kosul), v) * s
    return es.mean(), f.mean()


def poibin2(p):
    a, b, c = p
    uc = a * b * c
    return uc, uc + a * b * (1 - c) + a * (1 - b) * c + (1 - a) * b * c


def main():
    alti, yok = sec(list(DF)), sec(['1/1024', '1/4', '1'])
    print('1. koşullar:', alti, '|', yok)
    print('2. eğilim gücü (tam / L şartsız)')
    tamlar = {}
    for tur, ks in (('normal', (0.10, 0.15, 0.20, 0.30)),
                    ('tepe', (0.10, 0.15, 0.20, 0.30))):
        for k in ks:
            a, b = guc(alti, k, tur), guc(yok, k, tur)
            tamlar[tur, k] = a[0]
            print(f'   {tur:6s} k={k:.2f}  altı {a[0]:.2f}/{a[1]:.2f}'
                  f'  yok {b[0]:.2f}/{b[1]:.2f}')
    print('3. iki kol aynıyken hüküm ayrışması 2p(1-p)')
    for (tur, k), p in tamlar.items():
        print(f'   {tur:6s} k={k:.2f}  {2 * p * (1 - p):.2f}')
    print('4. iki kolun farkı (n = 32): eşdeğerlik | yakalama')
    e = kollar(0.1, 0, 'normal')[0]
    print(f'   normal fark 0: eşd {e:.2f};  ' + '  '.join(
        f'fark {f}: {kollar(0.1, f, "normal")[1]:.2f}' for f in (0.10, 0.20)))
    for m in (0.0, 0.025, 0.05, 0.10, 0.123, 0.20, 0.30, 0.40):
        print(f'   tepe m={m:.3f}: eşd {kollar(m, 0, "tepe")[0]:.2f}  '
              f'fark .10 {kollar(m, 0.10, "tepe")[1]:.2f}  '
              f'fark .20 {kollar(m, 0.20, "tepe")[1]:.2f}')
    print('5. "yok" sınıfının taşınması')
    z = stats.norm.ppf(0.95)
    lam = ['1/1024', '1/4', '1']
    h = {k: (v[2] - v[1]) / 2 for k, v in D90.items()}
    p1 = [ndtr((DELTA - h[k] - D90[k][0]) / (h[k] / z))
          - ndtr((-DELTA + h[k] - D90[k][0]) / (h[k] / z)) for k in lam]
    print('   genom aynı: tek tek', np.round(p1, 2), 'üçü %.2f, en az ikisi %.2f' % poibin2(p1))
    d = np.array([v[0] for v in D90.values()])
    se = np.array([h[k] / z for k in D90])
    v_ham, v_net = d.var(ddof=1), max(d.var(ddof=1) - (se ** 2).mean(), 0)
    for ad, v in (('ham yayılım + ölçüm', v_ham), ('net yayılım + ölçüm', v_net)):
        n = 400000
        gec = []
        for k in lam:
            x = R.normal(d.mean(), np.sqrt(v), n) + R.normal(0, h[k] / z, n)
            gec.append((np.abs(x) + h[k] < DELTA).mean())
        # altı λ yeniden ölçülürse ikiden az "yok" kalması
        top = np.zeros(n)
        for k in D90:
            x = R.normal(d.mean(), np.sqrt(v), n) + R.normal(0, h[k] / z, n)
            top += np.abs(x) + h[k] < DELTA
        print(f'   {ad} (ort {d.mean():.3f}, sd {np.sqrt(v):.3f}): üçü %.2f, en az ikisi %.2f'
              % poibin2(gec), f'; altı λ ölçülürse <2: {(top < 2).mean():.2f}')
    print('6. pilotun üst sınırı: 3 gölet %.2f, 6 gölet %.2f' % (1 - .05 ** (1 / 3), 1 - .05 ** (1 / 6)))
    pay = np.array([0.000, 0.064, 0.090, 0.173, 0.157, 0.200])
    r = np.corrcoef(pay, d)[0, 1]
    zr, b = np.arctanh(r), 1.959964 / np.sqrt(3)
    print(f'7. pay ↔ D: r {r:+.2f} [{np.tanh(zr - b):+.2f}; {np.tanh(zr + b):+.2f}]')
    i, j = 3, 4
    print(f'8. 1/16 ↔ 1/4: {abs(d[i] - d[j]) / np.hypot(se[i], se[j]):.1f} standart hata')
    den = {'1/1024': 48, '1/256': 72, '1/64': 528, '1/16': 192, '1/4': 72, '1': 240}
    b1 = {k: 2 * n * 24.5 / 2723 for k, n in den.items()}
    print('9. iki duvarlı istila, birim: eski biçim', {k: round(v, 1) for k, v in b1.items()},
          'altı λ %.1f, üç λ %.1f' % (sum(b1.values()), sum(b1[k] for k in lam)))
    for c in (1.45, 3.45):
        print(f'   yeni biçim × {c}: altı λ {c * sum(b1.values()):.0f}, '
              f'üç λ {c * sum(b1[k] for k in lam):.0f}, zincirde sayılmış eski duvar kolu {c * 0.64 * 7:.0f}')


if __name__ == '__main__':
    main()
