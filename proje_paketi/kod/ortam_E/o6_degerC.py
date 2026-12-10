"""
Ö6 – 1b-bellek, aşama C: belleğin uyum değeri ΔF(λ) (o6_deney_tasarimi.md §24.26–§24.27). Sürüm 6, 29 Kasım 2026 (red team 10 §24.29; 11 §24.30; 12 §24.31; 14 §24.32; 15 §24.33).
Evrim (nüfus, üreme, seçilim) yok; genomlar doğrudan standart testteki kazanca göre aranır.

  ΔF(λ) = (G_bellekli − G_belleksiz) / G_bellekli       (goreli_kayip; §24.16 F-6)

Aileler
  bellekli : bütün davranış parametreleri serbest (W_in, W_h, tau, b_h, W_out, b_out).
  belleksiz: YAPISAL olarak belleksiz: iç durumun çıkışa etkisi (W_out'un h sütunları), enerji değişimi girdisinin
             çıkışa ağırlığı (W_out[:, 6]), W_in ve W_h sıfır. Şu anki girdilerle kinezis yapabilir. Her motorda
             (ablasyonsuz) belleksiz davranır; bu yüzden bellekli genomla aynı motorda yarıştırılabilir (§24.27).
  İki ailede de plastisite (eta) 0, beslenme özellikleri başlangıç değerinde, nötr gen 0.

Adımlar (--asama)
  el      : elle yazılmış stratejiler (belleksiz kinezis ızgarası; bellekli iki zaman sabitli EMA filtresi ızgarası)
  es      : evrim stratejisi, her aile × her λ × 3 yeniden başlatma
  df      : en iyi genomlarla bağımsız tohumlarda (780–791) ΔF, ΔF_özgün ve bootstrap güven aralıkları; M_zaman, M_zamanE
  rekabet : her λ'da özgün bellekli ve belleksiz en iyi genomların yarışı + kendisiyle denetim (§13.3 düzeni; Lenski r)
  hepsi   : sırayla hepsi
Her iş bitince sonucu --cikti klasörüne yazar; yeniden çalıştırıldığında biten işleri atlar (Colab kopmalarına karşı).
--kucuk: küçük gölette hızlı uçtan uca deneme (sonuçlar veri değildir).
"""
import argparse, json, os, time, hashlib
import numpy as np
import jax, jax.numpy as jnp
import o6_jax_e as oe

LAMBDALAR = (1 / 1024, 1 / 256, 1 / 64, 1 / 16, 1 / 4, 1.0, 4.0)
SEC_TOHUM = 777                       # ES'te kısa testin tohumu
TAM_TOHUM = (777, 778, 779)           # tam test (seçim)
BAG_TOHUM = tuple(range(780, 792))    # bağımsız ΔF ölçümü (12 tohum; R10-6)
KISA, TAM = 1000, 3000
N_KLON, NMAX_TEST = 100, 128
ES = dict(pop=64, sigma=(0.25, 0.05), lr=0.05, kusak=100, tam_aralik=10, b1=0.9, b2=0.999)   # Adam (R10-4); σ doğrusal azalır (R12-6)
TOPLU = 8                             # aynı anda değerlendirilen aday sayısı (--hiz en hızlısını gösterir)
CIKTI = 'sonuc_C'


# ------------------------------------------------------------------ genom düzeni ve maskeler
def duzen(p):
    lay, GL = oe.layout(p['H']); H, I, O = p['H'], oe.I_IN, oe.N_OUT
    def blok(k): a, b = lay[k]; return np.arange(a, b)
    serbest = np.concatenate([blok(k) for k in ('W_in', 'W_h', 'tau', 'b_h', 'W_out', 'b_out')])
    Wout = blok('W_out').reshape(O, I + H)
    Win = blok('W_in').reshape(H, I); bout = blok('b_out')
    # iki ailede de aranmayanlar (R10-3): değer çıkışı (eta = 0 iken etkisiz) ve mağarada bilgisiz ışık girdileri (3, 7)
    olu = np.concatenate([Wout[2], bout[2:3], Win[:, [3, 7]].ravel(), Wout[:, [3, 7]].ravel()])
    bellekli = np.setdiff1d(serbest, olu)
    # belleksiz: iç durum ve dEin yolu yapısal olarak kapalı; tau ve b_h de etkisiz
    sifir = np.concatenate([blok('W_in'), blok('W_h'), blok('tau'), blok('b_h'), Wout[:, I:].ravel(), Wout[:, 6]])
    belleksiz = np.setdiff1d(bellekli, sifir)
    return dict(lay=lay, GL=GL, H=H, I=I, O=O, serbest={'bellekli': bellekli, 'belleksiz': belleksiz}, Wout=Wout,
                tau=blok('tau'))


def taban_genom(p, D):
    G = np.zeros(D['GL'], np.float32)
    for k, v in oe.INIT_TRAITS[p['start']].items():
        a, b = D['lay'][k]; G[a:b] = v
    a, b = D['lay']['b_out']; G[a + 1] = -10.0      # uyku isteği çok düşük
    return G


def tam_genom(p, D, aile, theta):
    G = taban_genom(p, D); G[D['serbest'][aile]] = theta; return G


def logit(x): return float(np.log(x / (1 - x)))


def kinezis(p, D, w, b, kanal=1):
    """Belleksiz kinezis: yuvarlanma = b + w · (şu anki girdi); kanal 1 kimyasal, 2 sıcaklık, 4 enerji düzeyi."""
    G = taban_genom(p, D); a, _ = D['lay']['b_out']; G[D['Wout'][0, kanal]] = w; G[a] += b; return G


def ema(p, D, tf, ts, w, b, kanal, g=1.0):
    """Bellekli filtre. g: giriş kazancı (tanh doğrusal bölgede kalsın; R10-5); çıkış ağırlığı w/g.
    kanal 1 (kimyasal): yuvarlanma = b − (w/g)·(h_hızlı − h_yavaş)  (iki zaman sabitli fark; Strong ve ark. 1998)
    kanal 6 (dEin, zaten bir değişim sinyali): yuvarlanma = b − (w/g)·h_yavaş  (tek yavaş ortalama; R10-5)"""
    G = taban_genom(p, D); H, I = D['H'], D['I']
    a, _ = D['lay']['W_in']; Win = np.arange(a, a + H * I).reshape(H, I)
    a, _ = D['lay']['tau']; G[a] = logit(tf); G[a + 1] = logit(ts)
    if kanal == 6:
        G[Win[1, kanal]] = g; G[D['Wout'][0, I + 1]] = -w / g
    else:
        G[Win[0, kanal]] = g; G[Win[1, kanal]] = g
        G[D['Wout'][0, I + 0]] = -w / g; G[D['Wout'][0, I + 1]] = w / g
    a, _ = D['lay']['b_out']; G[a] += b
    return G


# ------------------------------------------------------------------ değerlendirme (ortak rastgele sayılarla)
_FN = {}


def _fn(q, adim):
    k = oe._key(q, adim)
    if k not in _FN:
        eng = oe.cached_engine(q, no_repro=True)
        def tek(s):
            s2, o = eng['chunk'](s, adim)
            return o, s2['E'], s2['alive'], s2['shed']    # yalnızca ölçü için gerekenler (aktarım küçük kalsın)
        _FN[k] = jax.jit(jax.vmap(tek))
    return _FN[k]


def kazanclar(p, Gs, adim, tohum):
    """Her aday genom için standart test değeri G (100 klon, üreme yok; p['test_olcusu']: 1b'de net üretim;
    başlangıç p['test_baslangic']: 1b'de karışık). oe.standard_pond_test ile birebir aynı (sınanır).
    tohum: tek tohum (bütün adaylar aynı göletle; ortak rastgele sayılar) ya da adaylarla aynı uzunlukta liste."""
    q = dict(p, nmax=NMAX_TEST, condition='0'); f = _fn(q, adim)
    src = oe.test_src(q) if q['source'] == 'nokta' else None
    tl = list(tohum) if np.ndim(tohum) else [tohum] * len(Gs)
    b = min(TOPLU, len(Gs)); out = []
    for i in range(0, len(Gs), b):
        parca = list(zip(Gs[i:i + b], tl[i:i + b])); n = len(parca)
        parca += [parca[-1]] * (b - n)
        def pos(t):
            return oe.test_pos(q, t, N_KLON, src) if q.get('test_baslangic') == 'karisik' else None
        st = oe.stack_states([oe.init_state(q, t, G_init=np.repeat(np.asarray(G)[None], N_KLON, 0), pos_init=pos(t),
                                            src_init=src) for G, t in parca])
        o, E, al, sh = (np.asarray(x) for x in f(st))
        out += [oe.test_degeri(q, o[j], E[j], al[j], float(sh[j]), N_KLON, adim)['G'] for j in range(n)]
    return np.array(out)


def tam_kazanc(p, G, tohumlar=TAM_TOHUM):
    return kazanclar(p, [G] * len(tohumlar), TAM, list(tohumlar))


# ------------------------------------------------------------------ elle yazılmış stratejiler
def el_izgarasi(p, D):
    kin = [('kinezis', dict(w=w, b=b, kanal=k), kinezis(p, D, w, b, k))
           for k in (1, 2, 4) for w in (-8, -4, -2, 0, 2, 4, 8) for b in (-3, -2, -1, 0, 1)]
    em = [('ema', dict(tf=tf, ts=ts, w=w, b=b, kanal=1, g=g), ema(p, D, tf, ts, w, b, 1, g))
          for tf in (0.5, 0.2) for ts in (0.05, 0.02, 0.01, 0.005) for w in (5, 20, 80) for b in (-2, -1, 0)
          for g in (1.0, 0.2, 0.04, 0.01)]   # 0,01: en gürültülü uçta tek molekül okuması ~10 (R14-4)
    em += [('ema', dict(tf=0.5, ts=ts, w=w, b=b, kanal=6, g=g), ema(p, D, 0.5, ts, w, b, 6, g))
           for ts in (0.5, 0.2, 0.05, 0.02, 0.01, 0.005) for w in (5, 20, 80) for b in (-2, -1, 0) for g in (1.0, 0.2)]
    return kin, em


def asama_el(p, D):
    kin, em = el_izgarasi(p, D); sonuc = {}
    for ad, liste, aile in (('kinezis', kin, 'belleksiz'), ('ema', em, 'bellekli')):
        g = kazanclar(p, [x[2] for x in liste], KISA, SEC_TOHUM)
        sira = np.argsort(-g)[:5]
        tam = [(int(i), float(tam_kazanc(p, liste[i][2]).mean())) for i in sira]
        en = max(tam, key=lambda t: t[1])
        # ikinci başlangıç (R12-6): en iyisinden farklı kanaldaki en iyi strateji
        k_en = liste[en[0]][1]['kanal']
        obur = [i for i in np.argsort(-g) if liste[i][1]['kanal'] != k_en][:3]
        tam2 = [(int(i), float(tam_kazanc(p, liste[i][2]).mean())) for i in obur]
        en2 = max(tam2, key=lambda t: t[1])
        sonuc[aile] = dict(strateji=ad, ayar=liste[en[0]][1], G=liste[en[0]][2].tolist(), tam_kazanc=en[1],
                           ayar2=liste[en2[0]][1], G2=liste[en2[0]][2].tolist(), tam_kazanc2=en2[1],
                           kisa_ilk5=[(liste[i][1], float(g[i])) for i in sira])
    return sonuc


# ------------------------------------------------------------------ evrim stratejisi
def es_kos(p, D, aile, theta0, tohum, kayit=None):
    """OpenAI-ES (ters işaretli örnekleme, sıra dönüşümü) + Adam (R10-4). Kısa test tohumu kuşaktan kuşağa
    seçim tohumları arasında döner (R10-4; tek tohuma aşırı uyumu azaltır); kuşak içinde ortak rastgele sayılar."""
    rng = np.random.default_rng(tohum); th = np.array(theta0, np.float64); P = ES['pop'] // 2
    mA = np.zeros_like(th); vA = np.zeros_like(th)
    en_iyi = (-np.inf, th.copy()); gecmis = []
    for k in range(ES['kusak']):
        eps = rng.standard_normal((P, len(th)))
        s0, s1 = ES['sigma']; sg = s0 + (s1 - s0) * k / max(ES['kusak'] - 1, 1)
        adaylar = np.concatenate([th + sg * eps, th - sg * eps])
        g = kazanclar(p, [tam_genom(p, D, aile, a) for a in adaylar], KISA, TAM_TOHUM[k % len(TAM_TOHUM)])
        r = np.empty_like(g); r[np.argsort(g)] = np.arange(len(g)); r = r / (len(g) - 1) - 0.5
        grad = ((r[:P] - r[P:])[:, None] * eps).sum(0) / (2 * P * sg)
        mA = ES['b1'] * mA + (1 - ES['b1']) * grad; vA = ES['b2'] * vA + (1 - ES['b2']) * grad ** 2
        mh = mA / (1 - ES['b1'] ** (k + 1)); vh = vA / (1 - ES['b2'] ** (k + 1))
        th = th + ES['lr'] * mh / (np.sqrt(vh) + 1e-8)
        if (k + 1) % ES['tam_aralik'] == 0 or k == ES['kusak'] - 1:
            gt = float(tam_kazanc(p, tam_genom(p, D, aile, th)).mean()); gecmis.append((k + 1, gt, float(g.mean())))
            if gt > en_iyi[0]: en_iyi = (gt, th.copy())
            if kayit: print(f'    [{kayit}] kuşak {k + 1}: tam {gt:.5f}, nüfus ort. kısa {g.mean():.5f}', flush=True)
    return dict(tam_kazanc=en_iyi[0], theta=en_iyi[1].tolist(), gecmis=gecmis)


def baslangiclar(p, D, aile, el_sonuc, tohum):
    """Üç başlangıç (R12-6): geniş rastgele (taban genomun üstüne; uyku isteği −10 korunur; zaman sabitleri
    log-düzgün [0,003; 0,5]), en iyi elle yazılmış strateji, öbür kanaldaki en iyi elle yazılmış strateji.
    Kademe 1 dağılımı başlangıcı çıkarıldı: ilk koşuda rastgele başlangıçla aynı yerel çözüme düştü (§24.30 R11-3)."""
    idx = D['serbest'][aile]; rng = np.random.default_rng(tohum); T = taban_genom(p, D).astype(np.float64)
    genis = T.copy(); genis[idx] += rng.normal(0, 1.0, len(idx))
    tau = np.intersect1d(D['tau'], idx)
    genis[tau] = [logit(x) for x in 10 ** rng.uniform(-2.5, np.log10(0.5), len(tau))]
    return {'rastgele_genis': genis[idx],
            'el_yazimi': np.asarray(el_sonuc[aile]['G'], np.float64)[idx],
            'el_yazimi_2': np.asarray(el_sonuc[aile].get('G2', el_sonuc[aile]['G']), np.float64)[idx]}


BASLANGICLAR = ('rastgele_genis', 'el_yazimi', 'el_yazimi_2')


# ------------------------------------------------------------------ ΔF, bellek ölçüleri, rekabet
def en_iyi_genom(p, D, aile, el_s, es_s):
    """Ailenin en iyi genomu (tam teste göre). Bellekli aile belleksiz aileyi kapsar (maske kaldırılmış hâli);
    bu yüzden belleksiz adaylar bellekli ailenin de adayıdır (R9-1): ΔF eniyileyici başarısızlığını değil
    belleğin değerini ölçer; bellekli bir çözüm belleksizden iyi değilse ΔF ≈ 0 çıkar."""
    aileler = ('bellekli', 'belleksiz') if aile == 'bellekli' else ('belleksiz',)
    adaylar = []
    for af in aileler:
        on = '' if af == aile else 'belleksiz:'
        adaylar.append((on + 'el_yazimi', el_s[af]['tam_kazanc'], np.asarray(el_s[af]['G'], np.float32)))
        for b, r in es_s[af].items():
            adaylar.append((on + f'es_{b}', r['tam_kazanc'], tam_genom(p, D, af, np.asarray(r['theta']))))
    kaynak, g, G = max(adaylar, key=lambda t: t[1])
    return kaynak, G, dict((a[0], a[1]) for a in adaylar)


def _yalniz_bellekli(p, D, el_s, es_s):
    """Yalnızca bellekli ailenin kendi adayları arasında en iyisi (rekabet doğrulaması için; R9-2)."""
    ad = [('el_yazimi', el_s['bellekli']['tam_kazanc'], np.asarray(el_s['bellekli']['G'], np.float32))]
    ad += [(f'es_{b}', r['tam_kazanc'], tam_genom(p, D, 'bellekli', np.asarray(r['theta']))) for b, r in es_s['bellekli'].items()]
    k, g, G = max(ad, key=lambda t: t[1]); return k, G, g


def _df(a, b):
    """ΔF tanımı (R15-1): a > 0 ise goreli_kayip(a, b); a ≤ 0 ve b > 0 ise −∞ (bulunan bellekli strateji yaşayamıyor,
    belleksiz yaşıyor: belleğin değeri yok); ikisi de ≤ 0 ise tanımsız (nan; yaşanamaz)."""
    if a > 0: return oe.goreli_kayip(a, b)
    return float('-inf') if b > 0 else float('nan')


def _df_ga(gm, gn, rng_tohum=0, n=10000):
    """Eşleştirilmiş tohum bootstrap'ı ile ΔF'nin %90 güven aralığı (_df tanımıyla; −∞ değerler sıralamaya girer)."""
    rng = np.random.default_rng(rng_tohum); bs = []
    for _ in range(n):
        i = rng.integers(0, len(gm), len(gm)); bs.append(_df(gm[i].mean(), gn[i].mean()))
    bs = np.array(bs, float)
    bs = bs[~np.isnan(bs)]
    if len(bs) == 0: return [float('nan'), float('nan')]
    lo, hi = np.percentile(bs, [5, 95], method='nearest')   # 'nearest': −∞ ile ara değer hesabı nan üretmesin
    return [float(lo), float(hi)]


def asama_df(p, D, el_s, es_s):
    """ΔF: bellekli ailenin (belleksizi kapsayan) en iyisi ile belleksiz en iyisi, bağımsız tohumlarda (R9-1).
    ΔF_özgün: yalnızca bellekli ailenin kendi adaylarının en iyisi ile; güven aralığı hiçbir zaman yozlaşmaz.
    E3 kuralı ΔF_özgün'ün üst sınırını kullanır (R10-2). Bellek ölçüleri de bağımsız tohumlarda (R10-6)."""
    km, Gm, tm = en_iyi_genom(p, D, 'bellekli', el_s, es_s)
    kn, Gn, tn = en_iyi_genom(p, D, 'belleksiz', el_s, es_s)
    ko, Go, _ = _yalniz_bellekli(p, D, el_s, es_s)
    gm = tam_kazanc(p, Gm, BAG_TOHUM); gn = tam_kazanc(p, Gn, BAG_TOHUM); go = tam_kazanc(p, Go, BAG_TOHUM)
    q = dict(p, nmax=NMAX_TEST)
    def bo(G): return oe.bellek_olculeri(q, np.asarray(G)[None].repeat(N_KLON, 0), steps=TAM, seeds=BAG_TOHUM,
                                         kipler=['M_zaman', 'M_zamanE'])
    mo = bo(Gm); mg = bo(Go) if ko != km else mo
    # R13-1 (kodda; R14-3): en iyi strateji (bellekli aile belleksizi kapsar) net üretemiyorsa bu λ standart testte
    # yaşanamaz; koşul olamaz. Yalnızca belleksiz ≤ 0 ise yaşanabilir (ΔF = 1: bellek zorunlu).
    yasanabilir = bool(gm.mean() > 0)
    return dict(yasanabilir=yasanabilir, ozgun_yasanabilir=bool(go.mean() > 0),
                dF=float(_df(gm.mean(), gn.mean())), dF_GA90=_df_ga(gm, gn),
                dF_ozgun=float(_df(go.mean(), gn.mean())), dF_ozgun_GA90=_df_ga(go, gn),
                bellekli_belleksizden=km.startswith('belleksiz:'),
                G_bellekli=gm.tolist(), G_belleksiz=gn.tolist(), G_ozgun=go.tolist(),
                kaynak_bellekli=km, kaynak_belleksiz=kn, kaynak_ozgun_bellekli=ko,
                adaylar_bellekli=tm, adaylar_belleksiz=tn,
                M_zaman=mo['M_zaman'], M_zamanE=mo['M_zamanE'], ozgun_bellekli=mg,
                G_bellekli_genom=Gm.tolist(), G_belleksiz_genom=Gn.tolist(), G_ozgun_bellekli_genom=Go.tolist())


def _r(nA, nB, n0, t):
    return (np.log(max(nA, 0.5) / n0) - np.log(max(nB, 0.5) / n0)) / (t / 1000)


def _gozlem_takvimi(adim, gozlem, ince=100, ince_sure=2000):
    """İlk ince_sure adım ince aralıkla, sonrası gozlem aralığıyla (R11-2: hızlı tükenmede de tükenme öncesi r)."""
    t, out = 0, []
    while t < adim:
        d = ince if t < min(ince_sure, adim) else gozlem
        d = min(d, adim - t); t += d; out.append(d)
    return out


def asama_rekabet(p, GA, GB, adim=20000, gozlem=1000, tohumlar=TAM_TOHUM, esik=10):
    """§13.3 düzeni: 100 + 100 klon, üreme açık, mutasyon kapalı; köken etiketi nötr gen (+1 / −1).
    r: dönem sonu Lenski seçilim hızı (1000 adım başına; tükenen gruba 0,5 düzeltmesi).
    r_tukenme_oncesi: iki grubun da en az `esik` canlısı olduğu son gözlemde (tavan etkisine karşı; R10-7).
    Gözlemler ilk 2000 adımda 100 adımda bir, sonra `gozlem` adımda bir (R11-2); seri öğeleri (adım, nA, nB)."""
    q = dict(p, condition='0', mut_sd=0.0); D = duzen(q); a, _ = D['lay']['neutral']
    A = np.repeat(np.asarray(GA, np.float32)[None], N_KLON, 0); A[:, a] = 1.0
    B = np.repeat(np.asarray(GB, np.float32)[None], N_KLON, 0); B[:, a] = -1.0
    eng = oe.cached_engine(q); fn = {}
    takvim = _gozlem_takvimi(adim, gozlem)
    for d in set(takvim):
        fn[d] = jax.jit(lambda s, d=d: eng['chunk'](s, d))
    sonuc = []
    for t in tohumlar:
        pos = oe.test_pos(q, t, 2 * N_KLON) if q.get('test_baslangic') == 'karisik' else None
        if pos is not None:    # iki grup aynı konum dağılımından: konumları karıştır
            pos = pos[np.random.default_rng(t).permutation(2 * N_KLON)]
        s = oe.init_state(q, t, G_init=np.concatenate([A, B]), pos_init=pos, src_init=oe.test_src(q)); seri = []; zaman = 0
        for d in takvim:
            s, _o = fn[d](s); zaman += d; al = np.asarray(s['alive']); lab = np.asarray(s['G'])[:, a]
            seri.append((zaman, int((al & (lab > 0)).sum()), int((al & (lab < 0)).sum())))
        _, nA, nB = seri[-1]
        ok = [i for i, (_, x, y) in enumerate(seri) if x >= esik and y >= esik]
        r_on = _r(seri[ok[-1]][1], seri[ok[-1]][2], N_KLON, seri[ok[-1]][0]) if ok else float('nan')
        sonuc.append(dict(tohum=t, r_1000adim=float(_r(nA, nB, N_KLON, adim)), r_tukenme_oncesi=float(r_on),
                          tukenme=bool(min(nA, nB) == 0), seri=seri))
    ron = [x['r_tukenme_oncesi'] for x in sonuc if np.isfinite(x['r_tukenme_oncesi'])]
    return dict(tohumlar=sonuc, r_ortalama=float(np.mean([x['r_1000adim'] for x in sonuc])),
                r_tukenme_oncesi_ortalama=float(np.mean(ron)) if ron else float('nan'))


# ------------------------------------------------------------------ çalıştırıcı (kayıt noktalı)
def params(lam, kucuk=False):
    taban = oe.params_1b('E0', c_decay=0.002, src_R=6.0)    # bolunme_benzetimi=True (R11-1)
    p = dict(taban, uptake_kappa=oe.kappa_ref(taban), perc_scale=float(lam))
    if kucuk:
        p.update(shape=(32, 32, 8), src_R=4.0)
    return p


def yol(ad): return os.path.join(CIKTI, ad + '.json')


def var(ad): return os.path.exists(yol(ad))


def yaz(ad, obj):
    os.makedirs(CIKTI, exist_ok=True); tmp = yol(ad) + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, ensure_ascii=False, default=float)
    os.replace(tmp, yol(ad))


def oku(ad):
    with open(yol(ad)) as f:
        return json.load(f)


def kod_ozeti():
    return {f: hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16]
            for f in ('o6_degerC.py', 'o6_jax_e.py', 'o6_kademe1.py') if os.path.exists(f)}


def main():
    global CIKTI, KISA, TAM, N_KLON, TOPLU
    ap = argparse.ArgumentParser()
    ap.add_argument('--asama', choices=['el', 'es', 'df', 'rekabet', 'hepsi'], default='hepsi')
    ap.add_argument('--cikti', default=CIKTI)
    ap.add_argument('--lambdalar', default=','.join(str(x) for x in LAMBDALAR))
    ap.add_argument('--kucuk', action='store_true')
    ap.add_argument('--toplu', type=int, default=TOPLU)
    ap.add_argument('--hiz', action='store_true', help='yalnızca hız ölçümü ve toplam süre tahmini')
    a = ap.parse_args(); CIKTI = a.cikti; TOPLU = a.toplu
    lams = [float(x) for x in a.lambdalar.split(',')]
    if a.kucuk:
        KISA, TAM, N_KLON = 60, 120, 30; ES.update(pop=8, kusak=4, tam_aralik=2); lams = lams[-2:]
    print(f'jax {jax.__version__}, aygıt {jax.devices()[0].platform}, kod {kod_ozeti()}', flush=True)
    if a.hiz:
        p = params(lams[-1], a.kucuk); D = duzen(p); en = None
        for tb in (4, 8, 16, 32):
            TOPLU = tb; Gs = [taban_genom(p, D)] * tb
            kazanclar(p, Gs, KISA, SEC_TOHUM); t = time.time(); kazanclar(p, Gs, KISA, SEC_TOHUM); dt = (time.time() - t) / tb
            print(f'toplu {tb}: aday başına {dt:.3f} s ({KISA} adım)', flush=True)
            if en is None or dt < en[1]: en = (tb, dt)
        tb, dt = en
        kosu = ES['kusak'] * ES['pop'] * dt + (ES['kusak'] / ES['tam_aralik']) * len(TAM_TOHUM) * (TAM / KISA) * dt
        print(f'en hızlı toplu {tb}: ES koşusu başına ~{kosu / 60:.0f} dk; {len(lams)} λ × 2 aile × 3 başlatma ≈ '
              f'{kosu * 6 * len(lams) / 3600:.1f} saat (+ el yazımı, ΔF ve rekabet ~%10). Ana koşuda --toplu {tb} kullanın.', flush=True)
        return
    yaz('calistirma_bilgisi', dict(kod=kod_ozeti(), ES=ES, KISA=KISA, TAM=TAM, N_KLON=N_KLON, lambdalar=lams, kucuk=a.kucuk))
    t0 = time.time()
    for lam in lams:
        p = params(lam, a.kucuk); D = duzen(p); et = f'lam{lam:g}'
        if a.asama in ('el', 'es', 'df', 'hepsi') and not var(f'el_{et}'):
            yaz(f'el_{et}', asama_el(p, D)); print(f'[{et}] el yazımı bitti ({(time.time()-t0)/60:.1f} dk)', flush=True)
        if a.asama in ('es', 'df', 'hepsi'):
            el_s = oku(f'el_{et}')
            for j, aile in enumerate(('bellekli', 'belleksiz')):
                for i, (b, th0) in enumerate(baslangiclar(p, D, aile, el_s, 1000 + j).items()):
                    ad = f'es_{et}_{aile}_{b}'
                    if not var(ad):
                        yaz(ad, es_kos(p, D, aile, th0, 2000 + 10 * j + i, kayit=f'{et} {aile} {b}'))
                        print(f'[{et}] {ad} bitti ({(time.time()-t0)/60:.1f} dk)', flush=True)
        if a.asama in ('df', 'hepsi') and not var(f'df_{et}'):
            el_s = oku(f'el_{et}')
            es_s = {aile: {b: oku(f'es_{et}_{aile}_{b}') for b in BASLANGICLAR}
                    for aile in ('bellekli', 'belleksiz')}
            r = asama_df(p, D, el_s, es_s); yaz(f'df_{et}', r)
            print(f'[{et}] yaşanabilir {r["yasanabilir"]}  ΔF = {r["dF"]:.4f} {r["dF_GA90"]}  ΔF_özgün = {r["dF_ozgun"]:.4f} {r["dF_ozgun_GA90"]}  '
                  f'M_zaman {r["M_zaman"]:.4f}  M_zamanE {r["M_zamanE"]:.4f}  (bellekli kaynak: {r["kaynak_bellekli"]})', flush=True)
        # rekabet doğrulaması her λ'da (R10-7): özgün bellekli – belleksiz ve sürüklenme denetimi (özgün bellekli kendisiyle)
        if a.asama in ('rekabet', 'hepsi') and var(f'df_{et}') and not var(f'rekabet_{et}'):
            d = oku(f'df_{et}')
            adim = 400 if a.kucuk else 20000; goz = 100 if a.kucuk else 1000
            r = dict(bellekli_belleksiz=asama_rekabet(p, d['G_ozgun_bellekli_genom'], d['G_belleksiz_genom'], adim, goz),
                     denetim_kendisiyle=asama_rekabet(p, d['G_ozgun_bellekli_genom'], d['G_ozgun_bellekli_genom'], adim, goz),
                     bellekli_kaynak=d['kaynak_ozgun_bellekli'])
            yaz(f'rekabet_{et}', r)
            print(f'[{et}] rekabet r = {r["bellekli_belleksiz"]["r_ortalama"]:.4f} (tükenme öncesi '
                  f'{r["bellekli_belleksiz"]["r_tukenme_oncesi_ortalama"]:.4f}); kendisiyle {r["denetim_kendisiyle"]["r_ortalama"]:.4f}', flush=True)
    print(f'bitti ({(time.time()-t0)/60:.1f} dk)', flush=True)


if __name__ == '__main__':
    main()
