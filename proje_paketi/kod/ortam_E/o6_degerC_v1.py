"""
Ö6 – 1b-bellek, aşama C: belleğin uyum değeri ΔF(λ) (o6_deney_tasarimi.md §24.26–§24.27). Sürüm 1, 28 Kasım 2026.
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
  df      : en iyi genomlarla bağımsız tohumlarda (780–785) ΔF ve bootstrap güven aralığı; bellekli için M_zaman, M_zamanE
  rekabet : λ = 4'te bellekli ve belleksiz en iyi genomların yarışı (§13.3 düzeni; Lenski r)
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
BAG_TOHUM = (780, 781, 782, 783, 784, 785)   # bağımsız ΔF ölçümü
KISA, TAM = 1000, 3000
N_KLON, NMAX_TEST = 100, 128
ES = dict(pop=64, sigma=0.1, lr=0.05, kusak=100, tam_aralik=10)
TOPLU = 32                            # aynı anda değerlendirilen aday sayısı (L4 için; bellek yetmezse küçült)
CIKTI = 'sonuc_C'


# ------------------------------------------------------------------ genom düzeni ve maskeler
def duzen(p):
    lay, GL = oe.layout(p['H']); H, I, O = p['H'], oe.I_IN, oe.N_OUT
    def blok(k): a, b = lay[k]; return np.arange(a, b)
    serbest = np.concatenate([blok(k) for k in ('W_in', 'W_h', 'tau', 'b_h', 'W_out', 'b_out')])
    Wout = blok('W_out').reshape(O, I + H)
    sifir = np.concatenate([blok('W_in'), blok('W_h'), Wout[:, I:].ravel(), Wout[:, 6]])
    belleksiz = np.setdiff1d(serbest, sifir)
    return dict(lay=lay, GL=GL, H=H, I=I, O=O, serbest={'bellekli': serbest, 'belleksiz': belleksiz}, Wout=Wout)


def taban_genom(p, D):
    G = np.zeros(D['GL'], np.float32)
    for k, v in oe.INIT_TRAITS[p['start']].items():
        a, b = D['lay'][k]; G[a:b] = v
    a, b = D['lay']['b_out']; G[a + 1] = -10.0      # uyku isteği çok düşük
    return G


def tam_genom(p, D, aile, theta):
    G = taban_genom(p, D); G[D['serbest'][aile]] = theta; return G


def logit(x): return float(np.log(x / (1 - x)))


def kinezis(p, D, w, b):
    G = taban_genom(p, D); a, _ = D['lay']['b_out']; G[D['Wout'][0, 1]] = w; G[a] += b; return G


def ema(p, D, tf, ts, w, b, kanal):
    G = taban_genom(p, D); H, I = D['H'], D['I']
    a, _ = D['lay']['W_in']; Win = np.arange(a, a + H * I).reshape(H, I)
    G[Win[0, kanal]] = 1.0; G[Win[1, kanal]] = 1.0
    a, _ = D['lay']['tau']; G[a] = logit(tf); G[a + 1] = logit(ts)
    G[D['Wout'][0, I + 0]] = -w; G[D['Wout'][0, I + 1]] = w
    a, _ = D['lay']['b_out']; G[a] += b
    return G


# ------------------------------------------------------------------ değerlendirme (ortak rastgele sayılarla)
_FN = {}


def _fn(q, adim):
    k = oe._key(q, adim)
    if k not in _FN:
        eng = oe.cached_engine(q, no_repro=True)
        _FN[k] = jax.jit(jax.vmap(lambda s: eng['chunk'](s, adim)[1]))
    return _FN[k]


def kazanclar(p, Gs, adim, tohum):
    """Her aday genom için standart testte birey-adım başına kazanç (100 klon, üreme yok).
    tohum: tek tohum (bütün adaylar aynı göletle; ortak rastgele sayılar) ya da adaylarla aynı uzunlukta liste."""
    q = dict(p, nmax=NMAX_TEST, condition='0'); f = _fn(q, adim)
    src = oe.test_src(q) if q['source'] == 'nokta' else None
    tl = list(tohum) if np.ndim(tohum) else [tohum] * len(Gs)
    b = min(TOPLU, len(Gs)); out = []
    for i in range(0, len(Gs), b):
        parca = list(zip(Gs[i:i + b], tl[i:i + b])); n = len(parca)
        parca += [parca[-1]] * (b - n)
        st = oe.stack_states([oe.init_state(q, t, G_init=np.repeat(np.asarray(G)[None], N_KLON, 0), src_init=src)
                              for G, t in parca])
        o = np.asarray(f(st))
        g = o[:, :, 4].sum(1) / np.maximum(o[:, :, 5].sum(1), 1)
        out += list(g[:n])
    return np.array(out)


def tam_kazanc(p, G, tohumlar=TAM_TOHUM):
    return kazanclar(p, [G] * len(tohumlar), TAM, list(tohumlar))


# ------------------------------------------------------------------ elle yazılmış stratejiler
def el_izgarasi(p, D):
    kin = [('kinezis', dict(w=w, b=b), kinezis(p, D, w, b)) for w in (-8, -4, -2, 0, 2, 4, 8) for b in (-3, -2, -1, 0, 1)]
    em = [('ema', dict(tf=tf, ts=ts, w=w, b=b, kanal=k), ema(p, D, tf, ts, w, b, k))
          for tf in (0.5, 0.2) for ts in (0.05, 0.02, 0.01, 0.005) for w in (5, 20, 80) for b in (-2, -1, 0) for k in (1, 6)]
    return kin, em


def asama_el(p, D):
    kin, em = el_izgarasi(p, D); sonuc = {}
    for ad, liste, aile in (('kinezis', kin, 'belleksiz'), ('ema', em, 'bellekli')):
        g = kazanclar(p, [x[2] for x in liste], KISA, SEC_TOHUM)
        sira = np.argsort(-g)[:5]
        tam = [(int(i), float(tam_kazanc(p, liste[i][2]).mean())) for i in sira]
        en = max(tam, key=lambda t: t[1])
        sonuc[aile] = dict(strateji=ad, ayar=liste[en[0]][1], G=liste[en[0]][2].tolist(), tam_kazanc=en[1],
                           kisa_ilk5=[(liste[i][1], float(g[i])) for i in sira])
    return sonuc


# ------------------------------------------------------------------ evrim stratejisi
def es_kos(p, D, aile, theta0, tohum, kayit=None):
    rng = np.random.default_rng(tohum); th = np.array(theta0, np.float64); P = ES['pop'] // 2
    en_iyi = (-np.inf, th.copy()); gecmis = []
    for k in range(ES['kusak']):
        eps = rng.standard_normal((P, len(th)))
        adaylar = np.concatenate([th + ES['sigma'] * eps, th - ES['sigma'] * eps])
        g = kazanclar(p, [tam_genom(p, D, aile, a) for a in adaylar], KISA, SEC_TOHUM)
        r = np.empty_like(g); r[np.argsort(g)] = np.arange(len(g)); r = r / (len(g) - 1) - 0.5
        grad = ((r[:P] - r[P:])[:, None] * eps).sum(0) / (2 * P * ES['sigma'])
        th = th + ES['lr'] * grad
        if (k + 1) % ES['tam_aralik'] == 0 or k == ES['kusak'] - 1:
            gt = float(tam_kazanc(p, tam_genom(p, D, aile, th)).mean()); gecmis.append((k + 1, gt, float(g.mean())))
            if gt > en_iyi[0]: en_iyi = (gt, th.copy())
            if kayit: print(f'    [{kayit}] kuşak {k + 1}: tam {gt:.5f}, nüfus ort. kısa {g.mean():.5f}', flush=True)
    return dict(tam_kazanc=en_iyi[0], theta=en_iyi[1].tolist(), gecmis=gecmis)


def baslangiclar(p, D, aile, el_sonuc, tohum):
    idx = D['serbest'][aile]; rng = np.random.default_rng(tohum)
    return {'rastgele_genis': rng.normal(0, 1.0, len(idx)),
            'el_yazimi': np.asarray(el_sonuc[aile]['G'], np.float64)[idx],
            'kademe1_dagilimi': rng.normal(0, p['init_sd'], len(idx))}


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


def asama_df(p, D, el_s, es_s, rng_tohum=0):
    km, Gm, tm = en_iyi_genom(p, D, 'bellekli', el_s, es_s)
    kn, Gn, tn = en_iyi_genom(p, D, 'belleksiz', el_s, es_s)
    gm = tam_kazanc(p, Gm, BAG_TOHUM); gn = tam_kazanc(p, Gn, BAG_TOHUM)
    dF = oe.goreli_kayip(gm.mean(), gn.mean())
    rng = np.random.default_rng(rng_tohum); bs = []
    for _ in range(10000):
        i = rng.integers(0, len(gm), len(gm)); bs.append(oe.goreli_kayip(gm[i].mean(), gn[i].mean()))
    lo, hi = np.nanpercentile(bs, [5, 95])
    ko, Go, _ = _yalniz_bellekli(p, D, el_s, es_s)
    mo = oe.bellek_olculeri(dict(p, nmax=NMAX_TEST), Gm[None].repeat(N_KLON, 0), kipler=['M_zaman', 'M_zamanE'])
    return dict(dF=float(dF), dF_GA90=[float(lo), float(hi)], G_bellekli=gm.tolist(), G_belleksiz=gn.tolist(),
                kaynak_bellekli=km, kaynak_belleksiz=kn, adaylar_bellekli=tm, adaylar_belleksiz=tn,
                M_zaman=mo['M_zaman'], M_zamanE=mo['M_zamanE'], G_bellekli_genom=Gm.tolist(), G_belleksiz_genom=Gn.tolist(),
                kaynak_ozgun_bellekli=ko, G_ozgun_bellekli_genom=Go.tolist(),
                ozgun_bellekli=oe.bellek_olculeri(dict(p, nmax=NMAX_TEST), Go[None].repeat(N_KLON, 0), kipler=['M_zaman', 'M_zamanE']))


def asama_rekabet(p, Gm, Gn, adim=20000, gozlem=1000, tohumlar=TAM_TOHUM):
    """§13.3 düzeni: 100 + 100 klon, üreme açık, mutasyon kapalı; köken etiketi nötr gen (+1 / −1)."""
    q = dict(p, condition='0', mut_sd=0.0); D = duzen(q); a, _ = D['lay']['neutral']
    A = np.repeat(np.asarray(Gm, np.float32)[None], N_KLON, 0); A[:, a] = 1.0
    B = np.repeat(np.asarray(Gn, np.float32)[None], N_KLON, 0); B[:, a] = -1.0
    eng = oe.cached_engine(q); f = jax.jit(lambda s: eng['chunk'](s, gozlem))
    sonuc = []
    for t in tohumlar:
        s = oe.init_state(q, t, G_init=np.concatenate([A, B]), src_init=oe.test_src(q)); seri = []
        for _ in range(adim // gozlem):
            s, _o = f(s); al = np.asarray(s['alive']); lab = np.asarray(s['G'])[:, a]
            seri.append((int((al & (lab > 0)).sum()), int((al & (lab < 0)).sum())))
        nA, nB = seri[-1]
        r = (np.log(max(nA, 0.5) / N_KLON) - np.log(max(nB, 0.5) / N_KLON)) / (adim / 1000)
        sonuc.append(dict(tohum=t, r_1000adim=float(r), seri=seri))
    return dict(tohumlar=sonuc, r_ortalama=float(np.mean([x['r_1000adim'] for x in sonuc])))


# ------------------------------------------------------------------ çalıştırıcı (kayıt noktalı)
def params(lam, kucuk=False):
    taban = oe.params_1b('E0', c_decay=0.002, src_R=6.0)
    p = dict(taban, uptake_kappa=oe.kappa_ref(taban), perc_scale=float(lam))
    if kucuk:
        p.update(shape=(32, 32, 8), src_R=4.0)
    return p


def yol(ad): return os.path.join(CIKTI, ad + '.json')


def var(ad): return os.path.exists(yol(ad))


def yaz(ad, obj):
    os.makedirs(CIKTI, exist_ok=True); tmp = yol(ad) + '.tmp'
    json.dump(obj, open(tmp, 'w'), ensure_ascii=False, default=float); os.replace(tmp, yol(ad))


def oku(ad): return json.load(open(yol(ad)))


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
        p = params(lams[-1], a.kucuk); D = duzen(p); Gs = [taban_genom(p, D)] * TOPLU
        kazanclar(p, Gs, KISA, SEC_TOHUM); t = time.time(); kazanclar(p, Gs, KISA, SEC_TOHUM); dt = (time.time() - t) / TOPLU
        kosu = ES['kusak'] * ES['pop'] * dt + (ES['kusak'] / ES['tam_aralik']) * len(TAM_TOHUM) * (TAM / KISA) * dt
        print(f'aday başına {dt:.3f} s ({KISA} adım); ES koşusu başına ~{kosu / 60:.0f} dk; '
              f'{len(lams)} λ × 2 aile × 3 başlatma ≈ {kosu * 6 * len(lams) / 3600:.1f} saat', flush=True)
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
            es_s = {aile: {b: oku(f'es_{et}_{aile}_{b}') for b in ('rastgele_genis', 'el_yazimi', 'kademe1_dagilimi')}
                    for aile in ('bellekli', 'belleksiz')}
            r = asama_df(p, D, el_s, es_s); yaz(f'df_{et}', r)
            print(f'[{et}] ΔF = {r["dF"]:.4f} [{r["dF_GA90"][0]:.4f}; {r["dF_GA90"][1]:.4f}]  '
                  f'M_zaman {r["M_zaman"]:.4f}  M_zamanE {r["M_zamanE"]:.4f}', flush=True)
    lam_r = max(lams)
    if a.asama in ('rekabet', 'hepsi') and var(f'df_lam{lam_r:g}') and not var('rekabet'):
        d = oku(f'df_lam{lam_r:g}'); p = params(lam_r, a.kucuk)
        adim = 400 if a.kucuk else 20000; goz = 100 if a.kucuk else 1000
        r = asama_rekabet(p, d['G_ozgun_bellekli_genom'], d['G_belleksiz_genom'], adim, goz)
        r['bellekli_kaynak'] = d['kaynak_ozgun_bellekli']
        yaz('rekabet', r); print(f'rekabet (λ={lam_r:g}): r = {r["r_ortalama"]:.4f} / 1000 adım', flush=True)
    print(f'bitti ({(time.time()-t0)/60:.1f} dk)', flush=True)


if __name__ == '__main__':
    main()
