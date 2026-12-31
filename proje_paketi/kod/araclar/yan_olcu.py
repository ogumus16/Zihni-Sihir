"""Yan ölçünün ve ana sınamanın davranışı, sürüm 1 (yardımcı; §24.134 Ek 11, §24.120 Ek 2).

D-041 m. 2.2, m. 3.1, m. 3.4 ve Ek 3'ün sayılarını yalnızca kayıttaki tanımlardan
yeniden hesaplar; denetmenin betikleri görülmedi. Bölüm 4 ve 5 bu oturumun sorusudur:
eşik hangi genomun gürültüsünden alınmalı? Sahte M_zaman; proje verisi okumaz
(girdi: paket11_dogrula.py'deki A0B0 ΔF'leri).

Yan ölçü: M < eşik ise 0, değilse M; aynı sıra sınaması (N + L'ler) ve L şartı.
Eşik çok sayıda bağ (0) üretir: sıra sınamasının varyansı bağ düzeltmeli olmalı.
paket11_dogrula.jt_p'nin belgesi "bağ düzeltmeli" der, ama varyansı düzeltmiyor;
bağsız veride fark yok. Burada `jt` düzeltir, bölüm 2 ikisini yan yana yazar.
"""
import numpy as np
from scipy.special import ndtr
import e_yolu as E
import paket11_dogrula as P

ALT = ['1/1024', '1', '1/64']                      # ΔF'ye göre artan L koşulları
S = np.array([P.DF[c] / P.DF['1/64'] for c in ALT])
YIN = 8000


def jt(gr):
    """Tek yönlü Jonckheere-Terpstra, normal yaklaşım, bağ düzeltmeli varyans (Hollander ve Wolfe).
    Bağ yalnızca 0 ve 1 değerlerinde aranır; öbür değerler sürekli."""
    ns = np.array([g.shape[1] for g in gr], float)
    N = ns.sum()
    h = np.concatenate(gr, 1)
    t = np.stack([(h == 0).sum(1), (h == 1).sum(1)], 1).astype(float)
    J = 0.
    for a in range(len(gr)):
        for b in range(a + 1, len(gr)):
            f = gr[b][:, None, :] - gr[a][:, :, None]
            J = J + (f > 0).sum((1, 2)) + .5 * (f == 0).sum((1, 2))
    f1, f2, f3 = (lambda x: x * (x - 1) * (2 * x + 5)), (lambda x: x * (x - 1) * (x - 2)), (lambda x: x * (x - 1))
    v = ((f1(N) - f1(ns).sum() - f1(t).sum(1)) / 72
         + f2(ns).sum() * f2(t).sum(1) / (36 * f2(N)) + f3(ns).sum() * f3(t).sum(1) / (8 * f3(N)))
    return 1 - ndtr((J - (N ** 2 - (ns ** 2).sum()) / 4) / np.sqrt(np.maximum(v, 1e-12)))


def huk(g, e3=None, sinama=jt):
    """(tam, hep): bütün koşullarda ve ayrıca yalnızca L'lerde eğilim, α = 0,05."""
    alt = g[0] if e3 is None else np.concatenate([g[0], e3], 1)
    hep = sinama([alt] + g[1:]) < P.ALFA
    return hep & (sinama(g[1:]) < P.ALFA), hep


def esik(g, e):
    return [np.where(x < t, 0., x) for x, t in zip(g, np.broadcast_to(e, len(g)))]


def veri(m, n, nn, tur, gur, yin=YIN):
    return [P.cek(0., nn, yin, tur, gur)] + [P.cek(x, n, yin, tur, gur) for x in m]


def bellek(m, n, nn, gur, bagli, yin=YIN):
    """İki tepeli; koşul başına gürültü. bagli: M = 1 - G_z/G_t olduğu için gürültü (1 - M) ile küçülür."""
    out = []
    for x, k, s in zip([0., *m], [nn, n, n, n], gur):
        v = .8 * (P.R.random((yin, k)) < x / .8)
        out.append(v + P.R.normal(0, 1, v.shape) * s * ((1 - v) if bagli else 1))
    return out


def main():
    print('1. ana sınama: tam / kısmi / desteklenmedi (E3 yok; N, L\'lerin 3/4\'ü)')
    for k in (.1, .2, .3):
        for n in (32, 64):
            for tur in ('normal', 'tepe'):
                t, h = huk(veri(k * S, n, 3 * n // 4, tur, .05))
                print(f'   M {k:.2f} n {n} {tur:6s} {t.mean():.2f} / {(h & ~t).mean():.2f} / {(~h).mean():.2f}')
    print('   E3 var, her koşul 48, M 0,20:')
    for tur in ('normal', 'tepe'):
        t, _ = huk(veri(.2 * S, 48, 48, tur, .05), P.cek(0., 48, YIN, tur, .05))
        print(f'   {tur:6s} tam {t.mean():.2f}')
    print('2. yan ölçü (eşik 2 sd), M 0,20, 64 koşu, iki tepeli: ham / eşikli / 0-1 | eşikli, bağ düzeltmesiz')
    for s in (.03, .05, .10, .15):
        g = veri(.2 * S, 64, 48, 'tepe', s)
        e = esik(g, 2 * s)
        b = [(x > 0) * 1. for x in e]
        print(f'   gürültü {s:.2f}: ' + ' / '.join(f'{huk(x)[0].mean():.2f}' for x in (g, e, b))
              + f' | {huk(e, sinama=P.jt_p)[0].mean():.2f}')
    g = veri(.1 * S, 64, 48, 'normal', .05)
    print('   tek tepeli, M 0,10, 64 koşu: ham %.2f, eşikli (0,10) %.2f'
          % (huk(g)[0].mean(), huk(esik(g, .1))[0].mean()))
    gur = np.array([.05, .05, .07, .10])           # N, en düşük, orta, en yüksek ΔF
    print('3. bellek hiç yok, gürültü ΔF ile artıyor (0,05 / 0,05 / 0,07 / 0,10): yanlış "tam"')
    b0 = bellek(0 * S, 64, 48, gur, False)
    for ad, e in (('eşiksiz', None), ('ortalama gürültüden tek eşik', 2 * gur.mean()),
                  ('en gürültülü koşuldan tek eşik', .2), ('koşul başına', 2 * gur)):
        print(f'   {ad:32s} {huk(b0 if e is None else esik(b0, e))[0].mean():.2f}')
    print('   güç, koşul başına eşik: %.2f' % huk(esik(bellek(.2 * S, 64, 48, gur, False), 2 * gur))[0].mean())
    print('4. gürültü (1 - M) ile küçülüyor; eşik ES genomunda ölçülüyor (M_es). Yanlış "tam" | güç')
    b0, b1 = bellek(0 * S, 64, 48, gur, True), bellek(.2 * S, 64, 48, gur, True)
    for mes in (.95, .9, .8, .5, 0.):
        e = 2 * gur * (1 - mes)
        print(f'   M_es {mes:.2f}: {huk(esik(b0, e))[0].mean():.2f} | {huk(esik(b1, e))[0].mean():.2f}'
              f'   sıfır M\'nin eşiği aşma payı {(b0[3] > e[3]).mean():.2f}')
    print('5. eşik, koşul başına az sayıda yinelemeden kestirilirse (M = 0\'da ölçülmüş): yanlış "tam" (yineleme başına yeni kestirim)')
    for r in (4, 8, 12, 24, 48):
        k = 2 * gur[:, None] * np.sqrt(P.R.chisquare(r - 1, (4, YIN)) / (r - 1))
        c = [np.where(x < t[:, None], 0., x) for x, t in zip(b0, k)]
        print(f'   {r:2d} yineleme: {huk(c)[0].mean():.3f}')
    print('6. özdeş kollarda üç hüküm (tam, kısmi, desteklenmedi) ayrılıyor, iki tepeli, M 0,20: hepsi | doğrudan fark yokken')
    for n in (32, 64):
        h, g = [], []
        for _ in range(2):
            x = veri(.2 * S, n, 3 * n // 4, 'tepe', .05)
            t, a = huk(x)
            h.append(np.where(t, 2, a * 1))
            g.append(x[1:])
        fark = np.minimum(E.welch([-1, 0, 1], *g), E.welch([1 / 3] * 3, *g)) < .025
        ay, o = h[0] != h[1], (h[0] == 0) != (h[1] == 0)
        print(f'   n {n}: ayrı {ay.mean():.2f} | {(ay & ~fark).mean():.2f}; '
              f'biri olumlu, öbürü desteklenmedi {o.mean():.2f} | {(o & ~fark).mean():.2f}')


if __name__ == '__main__':
    main()
