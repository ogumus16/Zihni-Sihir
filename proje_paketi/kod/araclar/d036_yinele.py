"""D-036 m. 2 ve m. 3.3'ün sayılarının ayrı kodla yinelenmesi (D-036 KARAR 4). Sürüm 2, 30 Aralık 2026. Yardımcı; sahte sayılar,
proje verisi okumaz. Sürüm 1 (fbeb4a2) koşuldu; sürüm 2 yalnızca --tani'yi ekler (tutmayan dört sayının nedeni; sonuç görüldükten sonra, hüküm vermez). Denetmenin betikleri görülmedi; tanımlar yalnızca D-036, D-035, §24.140, §24.143–§24.145 ve §24.26'nın metninden.
paket10_dogrula.py ve gemini10_*_denetim.py içe aktarılmaz; sınama işlevleri burada yeniden yazıldı.

OKUMA KURALI (ilk koşudan önce yazıldı):
  A. Senaryosu metinden belli olan sayı: |fark| ≤ 0,02 ise tuttu. Metin aralık veriyorsa sayı aralığın 0,02 yakınında olmalı.
  B. Gerçek ΔF örüntüsü metinde yazılı olmayan sayı (E3 satırları): dört örüntünün verdiği en küçük–en büyük aralığın 0,03 yakınında ise tuttu.
  C. Kritik değer: |fark| ≤ 0,001.
  Tutmayan sayı ⚠ ile yazılır ve kilidi durdurur (D-036 Ek). Kural sonuç görüldükten sonra değişmez.
Birim: m. 2.1, 2.2, 2.4'te ES'ler arası sd = 1, sınama gürültüsü 0,3 (2.2'de blok etkisi onun yerine); m. 2.3'te ΔF birimi."""
import argparse
import numpy as np
from scipy import stats

R = 40000
rng = np.random.default_rng(36036)
SAY = {'tuttu': 0, 'tutmadi': 0}


def yaz(ad, bulunan, d036, tur='A'):
    b = np.atleast_1d(np.asarray(bulunan, float)); h = np.atleast_1d(np.asarray(d036, float))
    if tur == 'B': ok = b.min() - .03 <= h[0] <= b.max() + .03
    elif tur == 'aralik': ok = bool(((b >= h[0] - .02) & (b <= h[1] + .02)).all())
    else: ok = bool((np.round(np.abs(b - h), 6) <= (.001 if tur == 'C' else .02)).all())
    SAY['tuttu' if ok else 'tutmadi'] += 1
    print(f"{'  ' if ok else '⚠ '}{ad} | bu kod {' / '.join(f'{v:.3f}' for v in b)} | D-036 {' / '.join(f'{v:g}' for v in h)} | {'tuttu' if ok else 'TUTMADI'}")


# ---------------------------------------------------------------- sınamalar
def holm(p, m, alfa=.05):
    """Adım adım Holm; m: bölen (R,) ya da sayı. Döner: (R, k) ret matrisi."""
    k = p.shape[1]; sira = np.argsort(p, 1); ps = np.take_along_axis(p, sira, 1)
    bol = np.maximum(np.broadcast_to(np.asarray(m).reshape(-1, 1), (len(p), 1)) - np.arange(k)[None], 1)
    ret = np.logical_and.accumulate(ps <= alfa / bol, 1); out = np.zeros(p.shape, bool); np.put_along_axis(out, sira, ret, 1); return out


def c0(y, alfa=.05, disla=None, bolen='ilk'):
    """Ortak varyanslı tek yönlü t. disla (R, k): 'geçmedi' sayılan ve s²'ye girmeyen koşullar."""
    k, n = y.shape[1:]; d = np.zeros(y.shape[:2], bool) if disla is None else disla; kal = (~d).sum(1)
    kt = np.where(d, 0, ((y - y.mean(2, keepdims=True)) ** 2).sum(2)).sum(1); sd = np.maximum(kal * (n - 1), 1)
    t = y.mean(2) * np.sqrt(n) / np.sqrt(np.maximum(kt / sd, 1e-300))[:, None]
    p = np.where(d, 1., stats.t.sf(t, sd[:, None])); return holm(p, k if bolen == 'ilk' else np.maximum(kal, 1), alfa).any(1).mean()


def degisiyor(y, alfa=.05):
    k, n = y.shape[1:]; gk = y.mean(2); a = n * ((gk - gk.mean(1, keepdims=True)) ** 2).sum(1) / (k - 1)
    i = ((y - gk[..., None]) ** 2).sum((1, 2)) / (k * (n - 1)); return (stats.f.sf(a / i, k - 1, k * (n - 1)) <= alfa).mean()


def jt(gruplar):
    """Jonckheere–Terpstra, tek yönlü, normal yaklaşım (bağ yok). gruplar: sıralı (R, n_i) dizileri. Döner: p."""
    J = 0.
    for j in range(1, len(gruplar)):
        alt = np.concatenate(gruplar[:j], 1); u = gruplar[j]; bir = np.concatenate([alt, u], 1)
        s = bir.argsort(1).argsort(1)[:, alt.shape[1]:].sum(1) + u.shape[1]; J = J + s - u.shape[1] * (u.shape[1] + 1) / 2   # Mann–Whitney U
    n = np.array([g.shape[1] for g in gruplar], float); N = n.sum()
    return stats.norm.sf((J - (N * N - (n * n).sum()) / 4) / np.sqrt((N * N * (2 * N + 3) - (n * n * (2 * n + 3)).sum()) / 72))


# ---------------------------------------------------------------- seçim
def olc(mu, n, sd=1., sinama=.3):
    mu = np.asarray(mu, float)
    return mu[None, :, None] + rng.normal(0, np.hypot(sd, sinama), (R, len(mu), n))


def sec(ilk, e3=False, sinama=.3):
    """İlk ES'e göre: tepe; istenirse E3 (sınama tohumu %90 aralığının üst ucu < tepenin %10'u olan en yüksek λ; 12 tohum, t11);
    sonra tepenin 1/3'ü ve 2/3'üne en yakın iki λ. Döner: [tepe, (E3), L1, L2] dizinleri ve geçerli satırlar."""
    r, k = ilk.shape; i = np.arange(r); bos = np.ones((r, k), bool); tepe = ilk.argmax(1); mx = ilk[i, tepe]; bos[i, tepe] = False; out = [tepe]; gec = np.ones(r, bool)
    if e3:
        ad = bos & (ilk + stats.t.ppf(.95, 11) * sinama < .1 * mx[:, None]); gec = ad.any(1)
        e = np.where(ad, np.arange(k), -1).max(1); e = np.where(gec, e, 0); bos[i, e] = False; out.append(e)
    for h in (1 / 3, 2 / 3):
        d = np.where(bos, np.abs(ilk - h * mx[:, None]), np.inf); s = d.argmin(1); bos[i, s] = False; out.append(s)
    return np.stack(out, 1), gec


def al(x, s): return np.take_along_axis(x, s[..., None], 1)


ORUNTU = {.25: ([.25, .25, .25, .5, .75, 1, 1], [.25, .25, .5, .5, .75, .75, 1], [.25, .25, .25, .25, .5, .75, 1], [.25, .25, .75, 1, .75, .5, .5]),
          0.: ([0, 0, 0, .5, .75, 1, 1], [0, 0, .5, .5, .75, .75, 1], [0, 0, 0, 0, .5, .75, 1], [0, 0, .75, 1, .75, .5, .5])}


def e3_tut(oran, h, dil, kural):
    """Seçimden sonra E3'ün 'alt uç' sayılması; yalnızca seçilen E3'ün gerçek değeri oran·h olan satırlar."""
    o = []
    for p in ORUNTU[oran]:
        x = olc(np.array(p) * h, 5); s, g = sec(x[:, :, 0], True); g &= np.asarray(p)[s[:, 1]] == oran; y = al(x, s)[g][:, :, dil]; n = y.shape[2]
        m = y.mean(2); u = 0. if kural == 'ort' else stats.t.ppf(.95, 4 * (n - 1)) * np.sqrt(y.var(2, ddof=1).mean(1) / n); o.append((m[:, 1] + u < .1 * m[:, 0]).mean())
    return o


def m2():
    print('== m. 2.1 (seçilmiş üç koşul, yedi λ)')
    X = {d: olc([d] + [0] * 6, 5) for d in (0, 2, 3)}; E = olc([20] * 7, 5)
    for ad, dil, a, h in (('ilk + üç taze, 0,05', slice(0, 4), .05, (.083, .82, .97, .064)), ('ilk + üç taze, 0,03', slice(0, 4), .03, (.051, .76, .97, None)),
                          ('üç taze', slice(1, 4), .05, (.045, .65, .94, .050)), ('dört taze', slice(1, 5), .05, (.047, .80, .97, .050))):
        y = [al(X[d], sec(X[d][:, :, 0])[0])[:, :, dil] for d in X]; yaz(f'{ad}: c0 yanlış alarm, güç 2 sd, 3 sd', [c0(v, a) for v in y], h[:3])
        if h[3]: yaz(f'{ad}: "değişiyor", hepsi eşit', degisiyor(al(E, sec(E[:, :, 0])[0])[:, :, dil]), h[3])
    for ad, dil, h in (('ilk + üç taze', slice(0, 4), (.39, .41)), ('dört taze', slice(1, 5), (.17, .19))):
        b = e3_tut(.25, 3, dil, 'ort')
        for v in h: yaz(f'{ad}: E3 yanlış tutulur (ortalama, 3 sd; dört örüntü)', b, v, 'B')
    print('== m. 2.2 (dört taze ES, gerçek etki yok; blok etkisi 0,3 ve 0,6 sd)')
    for ad, bicim, islev, h in (('aynı blok (koşul başına), c0', (R, 3, 1), c0, (.09, .22)), ('ES başına blok, "değişiyor"', (R, 1, 4), degisiyor, (.040, .024))):
        yaz(ad, [islev(rng.normal(size=(R, bicim[1] if bicim[1] > 1 else (3 if islev is c0 else 4), 4)) + o * rng.normal(size=bicim)) for o in (.3, .6)], h)
    yaz('çift başına ayrı blok, c0 ve "değişiyor"', [f(rng.normal(size=(R, k, 4)) + o * rng.normal(size=(R, k, 4))) for o in (.3, .6) for f, k in ((c0, 3), (degisiyor, 4))], (.048, .051), 'aralik')
    print('== m. 2.3 (dört taze ES, üç koşul; ES başına %10 takılma, takılan değer −5; ΔF ≤ 1)')
    YOL = {'hiçbir şey': lambda y: c0(y), "Q3′": lambda y: c0(y, disla=(y <= -1).any(2)), 'D-035 böleni': lambda y: c0(y, disla=(y <= -1).any(2), bolen='kalan'), 'kırpma −1': lambda y: c0(np.maximum(y, -1))}
    def uret(mu, sd, q):
        y = np.minimum(np.asarray(mu, float)[None, :, None] + sd * rng.normal(size=(R, 3, 4)), 1); return np.where(rng.random(y.shape) < q, -5., y)
    G = [uret([0, 0, .6], s, .1) for s in (.1, .2)]; U = [uret([.1, .3, .6], s, .1) for s in (.1, .2)]; Y = [uret([0, 0, 0], s, 0) for s in (.1, .2, .3, .5, 1)]
    for ad, h in (('hiçbir şey', (.28, .28, .05, .047, .049)), ("Q3′", (.66, .65, .05, .053, .070)), ('D-035 böleni', (.67, .67, .05, .058, .112)), ('kırpma −1', (.65, .61, .05, .048, .068))):
        yaz(f'{ad}: geçme (sd 0,1 / 0,2)', [YOL[ad](y) for y in G], h[:2]); v = [YOL[ad](y) for y in Y]; yaz(f'{ad}: yanlış alarm sd 0,1 / 0,2 / 0,3', v[:3], [h[2]] * 3); yaz(f'{ad}: yanlış alarm sd 0,5 / 1', v[3:], h[3:])
    for ad, h in (("Q3′", (.89, .78)), ('kırpma −1', (.59, .54))): yaz(f'{ad}: üç koşulda değer (0,1 / 0,3 / 0,6), geçme', [YOL[ad](y) for y in U], h)
    print('== m. 2.4 (seçimden sonra, dört taze ES; dört örüntü)')
    for oran, kural, H in ((.25, 'ort', (.17, .08, .01)), (.25, 'ust', (.01, 0, 0)), (0., 'ort', (.58, .76, .92)), (0., 'ust', (.10, .20, .39))):
        for tepe, h in zip((3, 5, 8), H): yaz(f"E3 = tepenin {oran}'i, {kural}, tepe {tepe} sd", e3_tut(oran, tepe, slice(1, 5), kural), h, 'B')
    print("== m. 2.5 (M'nin sd'si 0,17; N ve E3'te 0)")
    for L, h1, h2 in (((.1, .1, .1), (.85, .05), (.54, .05)), ((.15, .1, .05), (.54, 0), (.06, 0)), ((.05, .1, .15), (.98, .63), (.96, .73))):
        for ad, alt, nL, h in (('E3 var', 48, 24, h1), ('E3 yok, L 32', 24, 32, h2)):
            l = [m + .17 * rng.normal(size=(R // 4, nL)) for m in L]; yaz(f"{ad}, L {L}: bütün / yalnızca L'ler", [(jt([.17 * rng.normal(size=(R // 4, alt))] + l) <= .05).mean(), (jt(l) <= .05).mean()], h)
    print("== m. 2.6 ((d)'de iki sınama, N ve E3; gerçek M sınırda, 24 koşu)")
    p = np.stack([stats.t.sf(z.mean(1) * np.sqrt(24) / z.std(1, ddof=1), 23) for z in rng.normal(size=(2, R, 24))], 1); yaz('düzeltmesiz / Holm', [(p <= .05).any(1).mean(), holm(p, 2).any(1).mean()], (.096, .051))


# ---------------------------------------------------------------- m. 3.3
def agac(N, K, gen):
    """Wright–Fisher soy ağacı geriye doğru, mutasyon ileri doğru; başlangıç klon (0). Döner: gen başına bireylerin kareli uzaklık ortalaması / K."""
    idx = np.arange(N); say = []
    for _ in range(K):                                                          # idx: kuşaktaki farklı soylar
        a, ters = np.unique(rng.integers(0, N, len(idx)), return_inverse=True); say.append(ters); idx = a
    x = np.zeros((len(idx), gen))
    for ters in reversed(say): x = x[ters] + rng.normal(size=(len(ters), gen))
    return (x ** 2).mean(0) / K


def m33():
    print('== m. 3.3 (67 bellek yolu geni / nötr gen, 12 koşu)')
    kr = stats.f.ppf(.05, 804, 12); yaz('kritik değer, F(804, 12)', kr, .567, 'C')
    z = rng.chisquare(1, (R // 2, 12, 68)); yaz('tek soy: yanlış "koruyor"', (z[..., :67].sum((1, 2)) / 67 / z[..., 67].sum(1) < .567).mean(), .05)
    for q, h in ((.5, .48), (.75, .86)):
        kor = np.where(rng.random((R, 67)) < q, .1, 1.); pay = (kor * rng.chisquare(12, (R, 67))).sum(1) / 804; yaz(f'güç, korunan pay {q} (korunan gende birikim onda bir)', (pay / (rng.chisquare(12, R) / 12) < .567).mean(), h)
    v = []
    for N, K in ((100, 2000), (500, 1000), (500, 300)):
        a = np.stack([agac(N, K, 68 * 10).reshape(10, 68) for _ in range(400)])      # (ağaç, çekiliş, gen)
        t = rng.integers(0, 400, (R, 12)); c = rng.integers(0, 10, (R, 12)); s = a[t, c]; v.append((s[..., :67].mean(2).sum(1) / s[..., 67].sum(1) < .567).mean())
        print(f'   N {N}, K {K}: ortalama birikim / K = {a.mean():.3f}; yanlış "koruyor" {v[-1]:.3f}')
    yaz('soy ağaçlı benzetim, üç düzen: yanlış "koruyor"', v, (0, .02), 'aralik')
    print('-- D-036\'da olmayan iki duyarlılık (hüküm vermez)')
    for n in (12, 11, 10, 9): print(f'   okunan koşu {n}: %5 kritik değer {stats.f.ppf(.05, 67 * n, n):.3f}; 0,567 ile yanlış "koruyor" {stats.f.cdf(.567, 67 * n, n):.3f}')
    for cv in (.2, .5, 1.):
        s = np.sqrt(np.log1p(cv ** 2)); k = np.exp(s * rng.normal(size=(R // 2, 12))); y = (k * rng.chisquare(67, k.shape)).sum(1) / 67 / (k * rng.chisquare(1, k.shape)).sum(1); print(f'   K koşular arasında değişiyor, CV {cv}: yanlış "koruyor" {(y < .567).mean():.3f}')



def tani():
    global rng
    rng = np.random.default_rng(77); print('== tanı (hüküm vermez): 1. aynı blok, c0, etki 0,3 / 0,6')
    for k in (3, 4): print(f'   {k} koşul: ' + ' / '.join(f'{c0(rng.normal(size=(R, k, 4)) + o * rng.normal(size=(R, k, 1))):.3f}' for o in (.3, .6)))
    print('   2. gerçek sıfır E3; tepe 3 / 5 / 8 sd; ortalama ve (%95 üst sınır): bütün seçimler | yalnızca seçilen E3 gerçekten sıfırsa')
    for p in ORUNTU[0.] + ([0, 0, .25, .5, .75, 1, 1],):
        o = [[], []]
        for h in (3, 5, 8):
            x = olc(np.array(p) * h, 5); s, g = sec(x[:, :, 0], True); y = al(x, s)[:, :, 1:]; m = y.mean(2); u = stats.t.ppf(.95, 12) * np.sqrt(y.var(2, ddof=1).mean(1) / 4)
            for i, q in enumerate((g, g & (np.array(p)[s[:, 1]] == 0))): o[i].append(f'{(m[:, 1] < .1 * m[:, 0])[q].mean():.2f} ({(m[:, 1] + u < .1 * m[:, 0])[q].mean():.2f})')
        print(f'   {p} | ' + ' | '.join(' / '.join(v) for v in o))


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--R', type=int, default=R); a.add_argument('--tani', action='store_true'); a = a.parse_args(); R = a.R; m2(); m33(); print(f"tuttu {SAY['tuttu']}, tutmadı {SAY['tutmadi']}")
    if a.tani: tani()
