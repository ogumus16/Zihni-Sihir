"""Gemini 10 paketlerindeki sayıların yinelenmesi (D-035 Ek m. 2). Sürüm 1, 30 Aralık 2026. Yardımcı; proje verisi okumaz, karar vermez.
D-035'in betikleri görülmedi: tanımlar yalnızca D-034, D-035, §24.140 ve §24.141'in metninden alındı. Birim: ES'ler arası sd = 1.

  kor      : c0 (ortak varyanslı t + Holm), seçim, taze ES, ortak sınama tohumu, sapan ES, varyans çözümlemesi, E3, eğilim (sahte sayılar)
  ekim     : gen uzaklığı oranı, ICC, karışık nüfus, K penceresi, orana dayalı sınama (sahte sayılar)
  baslangic: yürüyüşün başlangıç genomu (λ başına); a: 1/16 el yazımı filtre, 1/256 el yazımından rastgele arama; b: §24.141'in filtresi
  yuruyus  : nötr yürüyüş, yalnızca bellek yolu; küçük gölet (64 × 64 × 8), A0B0 ayarı, üç sınama tohumu
  ozet     : yürüyüşün tablosu (M_zaman ↔ G_tam / başlangıç)
"""
import argparse, glob, json, os, sys
import numpy as np

BURASI = os.path.dirname(os.path.abspath(__file__))
R = 40000; SINAMA = 0.3                                   # SINAMA: sınama gürültüsü / ES gürültüsü (varsayım; Gemini 9 ile aynı)
KUSAK = (300, 1000); TOHUM = (901, 902, 903); YURUYUS = 16


# ------------------------------------------------------------------ kör paket
def es(rng, mu, n=4, se=SINAMA, R=R):
    mu = np.broadcast_to(np.asarray(mu, float), (R, len(mu)))
    return mu[..., None] + rng.normal(size=mu.shape + (n,)) + se * rng.normal(size=mu.shape + (n,))


def c0(y, alfa=0.05, ortak=True):
    from scipy import stats
    k, n = y.shape[1:]; v = y.var(2, ddof=1); s2 = v.mean(1, keepdims=True) if ortak else v
    p = stats.t.sf(y.mean(2) / np.sqrt(s2 / n), k * (n - 1) if ortak else n - 1)
    return float((p.min(1) < alfa / k).mean())            # Holm: en az bir geçiş = en küçük p < α/k


def F(y, alfa=0.05):
    from scipy import stats
    k, n = y.shape[1:]
    with np.errstate(all='ignore'):
        f = n * y.mean(2).var(1, ddof=1) / y.var(2, ddof=1).mean(1)
    return float((f > stats.f.ppf(1 - alfa, k - 1, k * (n - 1))).mean())


def sec(x1, e3=None, se=SINAMA):
    """İlk ES'e göre: tepe, sonra tepenin 1/3'üne ve 2/3'üne en yakın iki λ. e3: None; 'en düşük' (en küçük ilk ES);
    'kural' (sınama üst sınırı tepenin %10'unun altında kalan en yüksek λ; yoksa satır atılır)."""
    r = np.arange(len(x1)); tepe = x1.argmax(1); mx = x1.max(1); kul = np.zeros(x1.shape, bool); kul[r, tepe] = True
    out = [tepe]; var = np.ones(len(x1), bool)
    if e3:
        aday = (x1 + 1.796 * se < 0.1 * mx[:, None]) & ~kul if e3 == 'kural' else x1 == x1.min(1, keepdims=True)
        var = aday.any(1); i = x1.shape[1] - 1 - aday[:, ::-1].argmax(1); kul[r, i] = True; out.append(i)
    for h in (1 / 3, 2 / 3):
        d = np.abs(x1 - h * mx[:, None]); d[kul] = np.inf; i = d.argmin(1); kul[r, i] = True; out.append(i)
    return np.stack(out, 1)[..., None], var


def al(x, s): return np.take_along_axis(x, s, 1)


def egilim(g):
    from scipy import stats
    S = sum((g[j][:, None, :] > g[i][:, :, None]).sum((1, 2)) for i in range(len(g)) for j in range(i + 1, len(g)))
    n = np.array([x.shape[1] for x in g]); N = n.sum()
    return stats.norm.sf((S - (N ** 2 - (n ** 2).sum()) / 4) / np.sqrt((N ** 2 * (2 * N + 3) - (n ** 2 * (2 * n + 3)).sum()) / 72))


def kor():
    from scipy import stats
    rng = np.random.default_rng(20261230)
    print('c0 yanlış alarmı (gerçek ΔF 0) | α 0,05 | α 0,03 | yalnızca üç taze ES, 0,05 | koşul başına varyans, 0,05')
    for se in (0, SINAMA):
        x = es(rng, [0] * 7, se=se)
        print(f'  sınama {se}: seçimsiz üç koşul | {c0(x[:, :3]):.3f} | {c0(x[:, :3], .03):.3f} | {c0(x[:, :3, 1:]):.3f} | {c0(x[:, :3], ortak=False):.3f}')
        for ad, e3, duz in (('üç koşul', None, 0), ('üç koşul, seçim düzey 20\'de', None, 20), ('dört, E3 en düşük', 'en düşük', 0), ('dört, E3 kuralla', 'kural', 0)):
            s, var = sec(x[:, :, 0] + duz, e3, se); y = al(x, s)[var]
            print(f'  sınama {se}: seçilmiş {ad} | {c0(y):.3f} | {c0(y, .03):.3f} | {c0(y[:, :, 1:]):.3f} | {c0(y, ortak=False):.3f}')
        for d in (2, 3):
            x = es(rng, [d] + [0] * 6, se=se); y = al(x, sec(x[:, :, 0])[0])
            print(f'  sınama {se}: güç, tek λ {d} sd, seçilmiş | {c0(y):.3f} | {c0(y, .03):.3f} | {c0(y[:, :, 1:]):.3f} | {c0(y, ortak=False):.3f}')
    print('ortak sınama tohumu (etki koşulun dört ES\'inde aynı, koşullar arasında bağımsız): pay | 0,05 | 0,03')
    for o in (.3, .6):
        x = es(rng, [0] * 7, se=0) + o * rng.normal(size=(R, 7, 1)); y = al(x, sec(x[:, :, 0])[0]); print(f'  {o} | {c0(y):.2f} | {c0(y, .03):.2f}')
    print('bir koşulun sd\'si farklı, seçimsiz üç koşul: kat | c0 | "değişiyor"')
    for kat in (1, 3, 10):
        x = es(rng, [0] * 3) * np.array([kat, 1, 1])[None, :, None]; print(f'  {kat} | {c0(x):.3f} | {F(x):.3f}')
    print('bir ES sapıyor: gerçek ΔF | sapan koşul | sapma 0 / 10 / 20 sd iken c0\'ın geçme olasılığı')
    for mu, h in (([3, 0, 0], 2), ([3, 3, 3], 2), ([4, 0, 0], 2), ([3, 0, 0, 0], 3), ([3, 3, 3, 0], 3), ([0, 1, 2, 3], 0), ([0, 1, 2, 3], 3)):
        o = []
        for sap in (0, 10, 20):
            x = es(rng, mu, se=0); x[:, h, 3] -= sap; o.append(f'{c0(x):.2f}')
        print(f'  {mu} | {h + 1}. | ' + ' / '.join(o))
    print('"değişiyor" (F): ortak düzey ya da uçlar arası fark | ham | 0\'da kırpılmış')
    for duz in (0, 1, 3, 20):
        x = es(rng, [0] * 7) + duz; y = al(x, sec(x[:, :, 0])[0]); print(f'  yanlış, düzey {duz} | {F(y):.3f} | {F(np.maximum(y, 0)):.3f}')
    for se in (0, SINAMA):
        for d in (2, 3): y = es(rng, np.linspace(0, d, 4), se=se); print(f'  güç, {d} sd, sınama {se} | {F(y):.3f} | {F(np.maximum(y, 0)):.3f}')
    print('E3 alt uç sayılır: tepe | gerçek E3 / tepe | (a) ortalama < %10 | (b) %95 üst sınır < %10 (ortak varyans, 4 koşul)')
    for tepe in (3, 5, 10):
        for ger in (0, .25):
            y = es(rng, [ger * tepe, tepe, tepe / 3, 2 * tepe / 3], se=0); m = y.mean(2); s = np.sqrt(y.var(2, ddof=1).mean(1))
            print(f'  {tepe} | {ger} | {(m[:, 0] < .1 * m[:, 1]).mean():.2f} | {(m[:, 0] + stats.t.ppf(.95, 12) * s / 2 < .1 * m[:, 1]).mean():.2f}')
    print('eğilim (N = 0; sd 0,17): L\'lerde gerçek M | N / L koşu sayısı | bütün sınama | yalnızca L\'ler | ikisi birden')
    for L in ((.1, .1, .1), (.15, .1, .05), (.05, .1, .15)):
        for nN, nL in ((24, 24), (48, 24), (24, 32)):
            l = [m + .17 * rng.normal(size=(R // 4, nL)) for m in L]
            a = egilim([.17 * rng.normal(size=(R // 4, nN))] + l) < .05; b = egilim(l) < .05
            print(f'  {L} | {nN} / {nL} | {a.mean():.2f} | {b.mean():.2f} | {(a & b).mean():.2f}')
    print('sıralama; M, ΔF ile doğrusal; N ile en alt koşul aynı sırada; 24 koşu: gerçek ΔF (sd) | tepede M | doğru sıra | ES ortalamasıyla | komşu %90 aralıkları çakışanlar zincirleme bağlı')
    for df, tepe in (([0, 1, 2, 3], .10), ([0, 1, 2, 3], .15), ([0, 5, 5, 5], .10)):
        r = R // 10; y = es(rng, df, se=0, R=r); m = y.mean(2); yg = stats.t.ppf(.95, 12) * np.sqrt(y.var(2, ddof=1).mean(1)) / 2
        M = tepe * np.array(df)[None, :, None] / max(df) + .17 * rng.normal(size=(r, 4, 24)); N = .17 * rng.normal(size=(r, 24)); o = np.zeros((r, 3))
        for i in range(r):
            sira = np.argsort(m[i]); gr = [[sira[0]]]
            for a, b in zip(sira[:-1], sira[1:]):
                if m[i, b] - m[i, a] > 2 * yg[i]: gr.append([b])
                else: gr[-1].append(b)
            def p(gruplar):
                g = [np.concatenate([M[i, j] for j in q] + ([N[i]] if j0 in q else []))[None] for q in gruplar]
                return len(g) > 1 and egilim(g)[0] < .05
            j0 = 0; dogru = p([[0], [1], [2], [3]]); j0 = sira[0]; o[i] = dogru, p([[j] for j in sira]), p(gr)
        print(f'  {df} | {tepe:.2f} | ' + ' | '.join(f'{v:.2f}' for v in o.mean(0)))


# ------------------------------------------------------------------ ekim paketi
def ekim():
    from scipy.stats import binom, chi2, fisher_exact
    rng = np.random.default_rng(20261231)
    print('gen uzaklığı oranı, 67 gen × 12 bağımsız koşu, %5 / ortanca / %95 (korunan gende birikim nötrün onda biri)')
    for q in (0, .5, .75):
        for ad, kon in (('pay sabit', np.arange(67)[None] < round(67 * q)), ('gen gen rastgele', rng.random((R, 67)) < q)):
            z = (np.where(kon, .1, 1.) * rng.chisquare(12, (R, 67))).sum(1) / (67 * 12); print(f'  korunan pay {q}, {ad}: ' + ' / '.join(f'{v:.2f}' for v in np.percentile(z, [5, 50, 95])))
    print('aynı oran, K yanlış kestirilirse (gerçek K / kullanılan K): seçilim yokken oran < 0,5 olasılığı')
    z = rng.chisquare(804, R) / 804
    print('  ' + ' | '.join(f'{k}: {(z * k < .5).mean():.2f}' for k in (.78, .6, .5, .45, 1 / 3)))
    print('12 koşuda ≥ 9 (dört genom × üç tohum, beta-binom): gerçek oran | ICC 0 / 0,2 / 0,5 / 0,9')
    for q in (.5, .9):
        o = []
        for ic in (0, .2, .5, .9):
            pg = rng.beta(q * (1 - ic) / ic, (1 - q) * (1 - ic) / ic, (10 * R, 4)) if ic else np.full((10 * R, 4), q)
            o.append(f'{(rng.binomial(3, pg).sum(1) >= 9).mean():.2f}')
        print(f'  {q} | ' + ' / '.join(o))
    print('nötr nüfusta bellekli pay > 0,11 olasılığı, tek soyun korunma oranı 0,25 iken (Wright–Fisher): N | K 300 / 1000 / 2000')
    for N in (200, 500):
        o = []
        for K in (300, 1000, 2000):
            f = np.ones(4000)
            for _ in range(K): f = rng.binomial(N, f * .25 ** (1 / K)) / N
            o.append((f > .11).mean())
        print(f'  {N} | ' + ' / '.join(f'{v:.2f}' for v in o) + f'; K 300\'de 12\'de ≥ 9: {binom.sf(8, 12, o[0]):.2f}')
    d = lambda k: 1 - (chi2.cdf(36 / k, 12) - chi2.cdf(4 / k, 12))
    print(f'K penceresi (üçte bir – üç kat): yanlış alarm {d(1):.3f}; 3,25 kat hata yakalanır {d(3.25):.2f} / {d(1 / 3.25):.2f}')
    P = np.array([[fisher_exact([[a, 12 - a], [b, 48 - b]], alternative='less')[1] < .05 for b in range(49)] for a in range(13)])
    print(f'Fisher, ekim 12 (korunma 0,1) ↔ yürüyüş 48 (0,6), tek yönlü 0,05: güç {(binom.pmf(np.arange(13), 12, .1)[:, None] * binom.pmf(np.arange(49), 48, .6) * P).sum():.2f}')


# ------------------------------------------------------------------ nötr yürüyüş
def _kur(payda):
    sys.path.insert(0, os.path.join(BURASI, '..', 'ortam_E'))
    import o6_jax_e as oe, o6_degerC as dc
    t = oe.params_1b('E0', c_decay=0.002, src_R=6.0, shape=(64, 64, 8)); p = dict(t, uptake_kappa=oe.kappa_ref(t), perc_scale=1 / payda)
    D = dc.duzen(p); q = dict(p, nmax=128)
    def olc(G, tohum=TOHUM, **kw):
        X = np.asarray(G, np.float32)[None].repeat(100, 0); return [float(oe.standard_pond_test(q, X, steps=3000, seed=s, **kw)['G']) for s in tohum]
    return p, D, dc, olc


def baslangic(payda, genom, deneme=60):
    p, D, dc, olc = _kur(payda); ad = f'{payda}{genom}'; idx = D['serbest']['bellekli']; rng = np.random.default_rng(4242)
    aday = [dc.ema(p, D, .5, .05, 8, -1, 1, 1.0), dc.ema(p, D, .5, .1, 7, -1.5, 6, 1.0), dc.ema(p, D, .5, .3, 6, -1, 6, 1.0)]
    if genom == 'b': aday = [dc.ema(p, D, .5, .05, 8, -1, 6, 1.0)]    # ekim_tasarim.py'nin genomu (§24.141 C3)
    g = [olc(G, TOHUM[:1])[0] for G in aday]; en = (max(g), aday[int(np.argmax(g))])
    for _ in range(deneme if payda > 16 and genom == 'a' else 0):
        G = en[1].astype(float).copy(); G[idx] = np.clip(G[idx] + rng.normal(0, .5, len(idx)), -8.59, 8.59); v = olc(G, TOHUM[:1])[0]
        if v > en[0]: en = (v, G)
    G = np.round(np.asarray(en[1], float), 4); r = dict(payda=payda, G=G.tolist(), tam=olc(G), zaman=olc(G, ablate='zaman'))
    json.dump(r, open(f'baslangic_{ad}.json', 'w')); print(ad, r['tam'], r['zaman'])


def yuruyus(payda, genom, parca):
    p, D, dc, olc = _kur(payda); b = json.load(open(f'baslangic_{payda}{genom}.json')); i, n = map(int, parca.split('/'))
    yol = np.setdiff1d(D['serbest']['bellekli'], D['serbest']['belleksiz'])
    for y in range(i, YURUYUS, n):
        rng = np.random.default_rng([payda, 50000 + y]); G = np.array(b['G']); k0 = 0
        for K in KUSAK:
            G[yol] += rng.normal(0, p['mut_sd'] * np.sqrt(K - k0), len(yol)); k0 = K; tam = olc(G)
            r = dict(payda=payda, y=y, K=K, tam=tam, zaman=olc(G, ablate='zaman') if np.mean(tam) > 0 else None)
            open(f'yuruyus_{payda}{genom}_{i}.jsonl', 'a').write(json.dumps(r) + '\n'); print(r, flush=True)


def ozet():
    print('λ | K | yürüyüş | yaşayan | M > 0,10 | M > 0,80 | G_tam / başlangıç, ortanca: hepsi; yaşayanlar | G < onda bir ama M > 0,10 | yaşayan, M ≤ 0,10')
    for payda in ('256a', '16a', '16b'):
        b = json.load(open(f'baslangic_{payda}.json')); g0 = np.mean(b['tam'])
        print(f"1/{payda} başlangıç: G {g0:.5f}, G_zaman {np.mean(b['zaman']):.5f}, M {1 - max(np.mean(b['zaman']), 0) / g0:.3f}")
        v = [json.loads(s) for f in glob.glob(f'yuruyus_{payda}_*.jsonl') for s in open(f)]; v = [a for a in v if a['y'] < YURUYUS]
        for K in KUSAK:
            x = [(np.mean(a['tam']) / g0, 1 - max(np.mean(a['zaman']), 0) / np.mean(a['tam']) if a['zaman'] else np.nan) for a in v if a['K'] == K]
            g, m = np.array(x).T; c = g > 0
            print(f'1/{payda} | {K} | {len(g)} | {c.sum()} | {(m > .1).sum()} | {(m > .8).sum()} | {np.median(g):.2f}; {np.median(g[c]):.2f} | {((g < .1) & (m > .1)).sum()} | {(c & (m <= .1)).sum()}')


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('is_', choices=('kor', 'ekim', 'baslangic', 'yuruyus', 'ozet'))
    a.add_argument('--payda', type=int, choices=(16, 256), default=16); a.add_argument('--genom', choices=('a', 'b'), default='a'); a.add_argument('--parca', default='0/1'); a = a.parse_args()
    dict(kor=kor, ekim=ekim, ozet=ozet, baslangic=lambda: baslangic(a.payda, a.genom), yuruyus=lambda: yuruyus(a.payda, a.genom, a.parca))[a.is_]()
