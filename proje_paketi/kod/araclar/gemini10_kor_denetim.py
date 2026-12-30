"""Gemini 10 kör paketinin yanıtlarındaki sayısal iddiaların denetimi (§24.144 C). Sürüm 1, 30 Aralık 2026. Yardımcı; sahte sayılar, proje verisi
okumaz, karar vermez. paket10_dogrula.py'nin işlevlerini kullanır (birim: ES'ler arası sd = 1; sınama gürültüsü 0,3, aksi yazılmadıkça)."""
import numpy as np
from scipy import stats
from paket10_dogrula import R, SINAMA, F, al, c0, es, sec

np.seterr(divide="ignore", invalid="ignore")
rng = np.random.default_rng(20261232)


def kontrast(y, sira, alfa=0.05):
    """Tek yönlü 1 sd'li doğrusal kontrast; sira: koşulların ağırlık sırası (R, k); ortak varyans."""
    k, n = y.shape[1:]; w = np.argsort(np.argsort(sira, 1), 1) - (k - 1) / 2
    t = (w * y.mean(2)).sum(1) / np.sqrt(y.var(2, ddof=1).mean(1) / n * (w ** 2).sum(1)); return float((t > stats.t.ppf(1 - alfa, k * (n - 1))).mean())


def main():
    print('1. "değişiyor", dört koşul eşit aralıklı, uçlar arası d sd: d | F 4 ES | F 3 taze | kontrast 3 taze, doğru sıra | ilk ES\'in sırası | F 4 taze | kontrast 4 taze, ilk ES\'in sırası')
    for d in (0, 1, 2, 3):
        x = es(rng, np.linspace(0, d, 4), n=5); dogru = np.broadcast_to(np.arange(4.), (R, 4)); ilk = x[:, :, 0]
        print(f'  {d} | {F(x[:, :, :4]):.2f} | {F(x[:, :, 1:4]):.2f} | {kontrast(x[:, :, 1:4], dogru):.2f} | {kontrast(x[:, :, 1:4], ilk):.2f} | {F(x[:, :, 1:]):.2f} | {kontrast(x[:, :, 1:], ilk):.2f}')
    print('   fark tek koşuldan (0, 0, 0, 3) ve (0, 3, 3, 3): F 3 taze | kontrast 3 taze, ilk ES\'in sırası')
    for mu in ([0, 0, 0, 3], [0, 3, 3, 3]):
        x = es(rng, mu); print(f'  {mu} | {F(x[:, :, 1:]):.2f} | {kontrast(x[:, :, 1:], x[:, :, 0]):.2f}')
    print('2. bütün λ\'larda aynı artı ΔF (düzey 20), seçilmiş üç koşul, yanlış "değişiyor": 4 ES | 3 taze')
    x = es(rng, [20] * 7); y = al(x, sec(x[:, :, 0])[0]); print(f'  {F(y):.3f} | {F(y[:, :, 1:]):.3f}')
    print('3. c0, tek λ\'da gerçek ΔF d sd, seçilmiş üç koşul: ES | varyans | yanlış alarm | güç 2 sd | güç 3 sd')
    x0, x2, x3 = (es(rng, [d] + [0] * 6, n=6) for d in (0, 2, 3))
    for ad, dil in (('4 ES (ilk dahil)', slice(0, 4)), ('3 taze', slice(1, 4)), ('4 taze', slice(1, 5)), ('5 taze', slice(1, 6))):
        for ortak in (True, False):
            o = [c0(al(x, sec(x[:, :, 0])[0])[:, :, dil], ortak=ortak) for x in (x0, x2, x3)]
            print(f"  {ad} | {'ortak' if ortak else 'kendi'} | " + ' | '.join(f'{v:.2f}' for v in o))
    print('4. sınırlı ölçü: bir ES takılır (ölçü −1), öbür iki koşulda gerçek ΔF 0,3 ve 0,6: ES sd\'si (ΔF biriminde) | takılma yok | takılma var; 3 taze ES, ortak varyans | aynı, kendi varyansı')
    for s in (.05, .1, .2, .3):
        o = []
        for tak, ortak in ((0, True), (1, True), (1, False)):
            y = np.minimum(np.array([.1, .3, .6])[None, :, None] + s * rng.normal(size=(R, 3, 3)), 1)
            if tak: y[:, 0, 2] = -1
            o.append(c0(y, ortak=ortak))
        print(f'  {s} | ' + ' | '.join(f'{v:.2f}' for v in o))
    print('5. ΔF_özgün ≤ −1 olan koşul varyanstan çıkarılınca c0\'ın yanlış alarmı (gerçek ΔF 0, seçimsiz üç koşul): sd\'ler | çıkarmadan | çıkararak')
    for sd in ((.5, .5, .5), (1, 1, 1), (1, .3, .3), (2, .3, .3)):
        y = np.array(sd)[None, :, None] * rng.normal(size=(R, 3, 4)); at = (y <= -1).any(2); v = y.var(2, ddof=1)
        kal = (~at).sum(1); s2 = np.where(at, 0, v).sum(1) / np.maximum(kal, 1); t = y.mean(2) / np.sqrt(np.maximum(s2, 1e-12) / 4)[:, None]
        p = np.where(at, 1, stats.t.sf(t, np.maximum(3 * kal, 1)[:, None])); print(f'  {sd} | {c0(y):.3f} | {(p.min(1) < .05 / np.maximum(kal, 1)).mean():.3f}')
    print('6. kırpma ve eşit olmayan gürültü: gerçek ΔF 0, dört koşul, birinin sd\'si kat kat: kat | F ham | F 0\'da kırpılmış; dört ES')
    for kat in (1, 3, 10):
        y = es(rng, [0] * 4) * np.array([kat, 1, 1, 1])[None, :, None]; print(f'  {kat} | {F(y):.3f} | {F(np.maximum(y, 0)):.3f}')
    print('7. E3 "alt uç" sayılır (dört koşul, ortak varyans; tepe h sd): h | gerçek E3 / h | ortalama, ham / kırpılmış | %95 üst sınır, ham / kırpılmış | tepenin belirsizliğiyle (kontrast), ham; dört ES')
    for n in (4, 3):
        print(f'   {n} ES')
        for h in (3, 5, 10):
            for g in (0, .25):
                y = es(rng, [g * h, h / 3, 2 * h / 3, h], n=n, se=0); o = []
                for z in (y, np.maximum(y, 0)):
                    m = z.mean(2); s = np.sqrt(z.var(2, ddof=1).mean(1) / n); q = stats.t.ppf(.95, 4 * (n - 1))
                    o.append((m[:, 0] < .1 * m[:, 3], m[:, 0] + q * s < .1 * m[:, 3], m[:, 0] - .1 * m[:, 3] + q * s * np.sqrt(1.01) < 0))
                a, b = o; print(f'  {h} | {g} | {a[0].mean():.2f} / {b[0].mean():.2f} | {a[1].mean():.2f} / {b[1].mean():.2f} | {a[2].mean():.2f}')
    print('8. seçimden sonra E3\'ün yanlış tutulması (gerçek ΔF, h cinsinden: 0,25 0,25 0,25 0,5 0,75 1 1; E3 ilk ES\'le kuralla seçilmiş): h | E3 bulunur | ortalama kuralı 4 ES / 3 taze | %95 üst sınır 4 ES / 3 taze')
    for h in (3, 5):
        x = es(rng, h * np.array([.25, .25, .25, .5, .75, 1, 1])); s, var = sec(x[:, :, 0], 'kural'); y = al(x, s)[var]; o = []
        for z in (y, y[:, :, 1:]):
            n = z.shape[2]; m = z.mean(2); q = stats.t.ppf(.95, 4 * (n - 1)) * np.sqrt(z.var(2, ddof=1).mean(1) / n); o.append(((m[:, 1] < .1 * m[:, 0]).mean(), (m[:, 1] + q < .1 * m[:, 0]).mean()))
        print(f'  {h} | {var.mean():.2f} | {o[0][0]:.2f} / {o[1][0]:.2f} | {o[0][1]:.2f} / {o[1][1]:.2f}')
    print('9. tohum blokları (etki 0,3 / 0,6 sd; 4 ES, dört koşul): düzen | F yanlış alarm | F güç 2 sd | c0 yanlış alarm (seçimsiz)')
    for o_ in (.3, .6):
        for ad, bicim in (('blok koşullar arasında ortak', (R, 1, 4)), ('her çift ayrı', (R, 4, 4))):
            a, b = (es(rng, np.linspace(0, d, 4), se=0) + o_ * rng.normal(size=bicim) for d in (0, 2)); print(f'  {o_} | {ad} | {F(a):.3f} | {F(b):.2f} | {c0(a):.3f}')
    print('10. sohbet 1\'in örneği: L3 0,58 0,60 0,62; L1 0,20 0,22 −1,00; üçüncü koşul ~0 yayılım')
    v = (np.var([.58, .6, .62], ddof=1) + np.var([.2, .22, -1], ddof=1) + .0004) / 3; print(f'  ortak sd {np.sqrt(v):.2f}; t {.6 / np.sqrt(v / 3):.2f}; Holm eşiği {stats.t.ppf(1 - .05 / 3, 6):.2f}; kendi varyansı, 2 sd, eşik {stats.t.ppf(1 - .05 / 3, 2):.2f} (üç koşul), {stats.t.ppf(1 - .05 / 4, 2):.2f} (dört)')


if __name__ == '__main__': main()
