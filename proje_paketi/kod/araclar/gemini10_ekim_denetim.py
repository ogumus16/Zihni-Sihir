"""Gemini 10 ekim paketinin yanıtlarındaki sayısal iddiaların denetimi (§24.145 C). Sürüm 1, 30 Aralık 2026. Yardımcı; proje verisi okumaz,
karar vermez. 1–6 sahte sayılar ya da sayım; 7, paket10_dogrula.py'nin nötr yürüyüş dosyalarını okur (el yazımı genomlar; --yuruyus KLASOR)."""
import argparse, glob, itertools, json, os
import numpy as np
from scipy.stats import binom, chi2, f as Fd

rng = np.random.default_rng(20261233); R = 400000


def kosu(q, ic, n=R):
    """Dört genom × üç tohum, beta-binom: genom başına "var" sayısı."""
    p = rng.beta(q * (1 - ic) / ic, (1 - q) * (1 - ic) / ic, (n, 4)) if ic else np.full((n, 4), q)
    return rng.binomial(3, p)


KURAL = {'toplam ≥ 9': lambda x: x.sum(1) >= 9,
         '+ en az 3 genomda ≥ 2/3': lambda x: (x.sum(1) >= 9) & ((x >= 2).sum(1) >= 3),
         '+ dört genomda ≥ 2/3': lambda x: (x.sum(1) >= 9) & (x >= 2).all(1),
         'toplam ≥ 11': lambda x: x.sum(1) >= 11}


def wf(N, q_son, Klar, n=4000):
    """Seçilimsiz Wright–Fisher; tek soyun korunma oranı Klar[-1]'de q_son. Döner: K → sağlam payların dizisi."""
    f = np.ones(n); a = q_son[0] ** (1 / q_son[1]); out = {}
    for k in range(1, max(Klar) + 1):
        f = rng.binomial(N, f * a) / N
        if k in Klar: out[k] = f.copy()
    return out


def main(klasor):
    x = np.array(list(itertools.product(range(4), repeat=4)))
    v = x[x.sum(1) >= 9]; print(f'1. küme kuralı, sayım: toplam ≥ 9 olan {len(v)} dağılımın kaçında en az 3 genomda ≥ 2/3: {((v >= 2).sum(1) >= 3).sum()}; en az 3 genomda ≥ 1: {((v >= 1).sum(1) >= 3).sum()}')
    print('   gerçek oran | kural | ICC 0 / 0,2 / 0,5 / 0,9 iken "korundu"')
    for q in (.25, .5, .9):
        y = [kosu(q, ic) for ic in (0, .2, .5, .9)]
        for ad, k in KURAL.items(): print(f'   {q} | {ad} | ' + ' / '.join(f'{k(a).mean():.3f}' for a in y))
    print('2. K yanlış kestirilirse, seçilim yokken: K_kullanılan / K_gerçek | K denetimi geçer | oran < 0,5 | ikisi birden (nötr gen ile 67 gen bağımsız)')
    for k in (1, 1.22, 1.5, 2, 2.1, 2.5, 3):
        g = chi2.cdf(36 * k, 12) - chi2.cdf(4 * k, 12); o = chi2.cdf(.5 * k * 804, 804); print(f'   {k} | {g:.2f} | {o:.2f} | {g * o:.2f}')
    print('   paydaya K yerine nötr genin kendi birikimi (12 koşu): seçilim yok, oran < 0,5 | yarısı korunuyor (0,55) | dörtte üçü korunuyor (0,325)')
    print('   ' + ' | '.join(f'{Fd.cdf(.5 / m, 804, 12):.2f}' for m in (1, .55, .325)))
    print('3. gen oranı örnekleri (ortalama): ', {k: round(float(np.dot(*zip(*[(n, r) for n, r in v]))) / 67, 2) for k, v in {
        '30 tam korunan + 37 serbest': [(30, 0), (37, 1)], '30 × 0,1 + 37 × 1': [(30, .1), (37, 1)], '55 × 0,1 + 12 × 6': [(55, .1), (12, 6)],
        '60 × 0,1 + 7 × 10': [(60, .1), (7, 10)], '30 × 0,1 + 33 × 1 + 4 × 4': [(30, .1), (33, 1), (4, 4)]}.items()})
    print('4. karışık gölet, seçilimsiz: N | tek soyda 0,25\'e inilen K | o anda P(sağlam pay > 0,11) | P(> 0,25) | P(> 0,11) ≤ 0,25 olan ilk K / o K | P(> 0,25) ≤ 0,25 olan')
    for N in (50, 200, 500):
        for K in (300, 1000):
            kl = [round(K * c) for c in np.arange(1, 5.01, .25)]; o = wf(N, (.25, K), kl)
            ilk = lambda e: next((f'{k / K:.2f}' for k in kl if (o[k] > e).mean() <= .25), '> 5')
            print(f'   {N} | {K} | {(o[K] > .11).mean():.2f} | {(o[K] > .25).mean():.2f} | {ilk(.11)} | {ilk(.25)}')
    print(f'   12\'de ≥ 9, koşular bağımsız, "var" olasılığı 0,72 / 0,48 / 0,40 / 0,25: ' + ' / '.join(f'{binom.sf(8, 12, p):.4f}' for p in (.72, .48, .40, .25)))
    print(f'5. 12 yürüyüşlük oranın standart hatası, 0,75: {np.sqrt(.75 * .25 / 12):.3f}; 3/4 kesiminin gerçek oran 0,60 / 0,90 iken aşılması / kaçırılması: {binom.sf(8, 12, .6):.2f} / {binom.cdf(8, 12, .9):.2f}')
    print(f'6. soy etiketi: 55 kuşakta sd {.05 * np.sqrt(55):.2f}; komşu etiket aralığı 100, karışma için gereken sapma 50 = {50 / (.05 * np.sqrt(55)):.0f} sd')
    if not klasor: return
    print('7. nötr yürüyüş: genom | K | yaşayan / 16 | M > 0,10 | C/C0 > 0,10 | > 0,25 | > 0,50 | M > 0,10 ve C/C0 > 0,25')
    for ad in ('256a', '16a', '16b'):
        b = json.load(open(os.path.join(klasor, f'baslangic_{ad}.json'))); gz = max(np.mean(b['zaman']), 0); c0 = np.mean(b['tam']) - gz
        t = (np.array(b['tam']) - np.maximum(b['zaman'], 0)) / c0; print(f'   {ad} başlangıç: G_zaman {np.mean(b["zaman"]):.5f}; aynı genomda tek tohumlu C/C0: ' + ' / '.join(f'{a:.2f}' for a in t))
        s = [json.loads(l) for d in sorted(glob.glob(os.path.join(klasor, f'yuruyus_{ad}_*.jsonl'))) for l in open(d)]; s = [a for a in s if a['y'] < 16]
        for K in (300, 1000):
            g = np.array([[np.mean(a['tam']), np.mean(a['zaman']) if a['zaman'] else 0] for a in s if a['K'] == K]); c = np.where(g[:, 0] > 0, (g[:, 0] - np.maximum(g[:, 1], 0)) / c0, 0)
            m = np.where(g[:, 0] > 0, 1 - np.maximum(g[:, 1], 0) / np.where(g[:, 0] > 0, g[:, 0], 1), 0)
            print(f'   {ad} | {K} | {(g[:, 0] > 0).sum()} / {len(g)} | {(m > .1).sum()} | {(c > .1).sum()} | {(c > .25).sum()} | {(c > .5).sum()} | {((m > .1) & (c > .25)).sum()}')


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--yuruyus'); main(a.parse_args().yuruyus)
