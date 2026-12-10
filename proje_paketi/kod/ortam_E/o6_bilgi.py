"""
Ö6 – 1b-bellek, aşama A ve B: ortamdaki geçmişin bilgi değeri (ΔI), evrimsiz.
(o6_deney_tasarimi.md §24.7, §24.10, §24.13, §24.15, §24.18, §24.24). Sürüm 2, 28 Kasım 2026.
Sürüm 2: izleyiciler o6_jax_e sürüm 6'nın Poisson alımını (uptake_kappa) ve algısal sayım ölçeğini (perc_scale)
aynı kurallarla taşır; iki parametre None iken kayıtlar sürüm 1 ile birebir aynıdır.

Ne ölçer
  Öğrenmeyen, evrimleşmeyen, kaynak tüketmeyen izleyici yüzücüler (sabit yuvarlanma olasılığı) mağara
  ortamında gezdirilir. Her örnek anında soru: "şu anki yönümde k adım daha gidersem kimyasal artacak mı?"
      y_t = 1  ⇔  C_{t+k}(p_t + k·yön_t) > C_t(p_t)        (gerçek, gürültüsüz alan; kaynak hareketi dahil)
  Bu soru iki girdi kümesinden lojistik bağlanımla tahmin edilir:
      (a) şu anki girdiler, 'zaman' sıfırlamasının bıraktığı kadar: gürültülü kimyasal ve sıcaklık
      (b) son T adımın gürültülü kimyasal ve sıcaklık girdileri + son T adımın enerji değişimi girdisi (dEin)
  ΔI(T) = CE(a) − CE(b,T), ayrılmış (eğitimde kullanılmamış) izleyicilerde, bit/örnek.
  Bu, ortamın sunduğu bilginin doğrusal bir sınıflandırıcıyla erişilebilen alt sınırıdır; belleğin uyum değeri
  değildir (Bergstrom ve Lachmann; birincil sıralama değişkeni aşama C'deki ΔF).

Canlının gördüğüyle eşleşme (o6_jax_e.perceive / step ile aynı)
  * kimyasal girdisi = C(p) + N(0, sensor_sd); sıcaklık = t_vent·V(p)/V_ref + N(0, 2·sensor_sd)
  * dEin_t = tanh(dE_scale · dE_{t-1});  dE = kazanç − bedel. Kazanç, tek başına uyanık bir kimyasal
    üreticininki: chem_rate · C(p) · ch_c (ch_c = başlangıç özelliklerinden; tuz sınırı yok sayılır).
    Bedel: cost_base + temp_cost·sıcaklık² + özellik bedelleri + cost_move·(hareket etti mi) + cost_B.
    Atık, saldırı ve kaldırma bedelleri sıfır (izleyiciler atık üretmez, saldırmaz, kaldırma kuvveti 0).
  * Organik madde, atık, ışık, ışık yönü girdileri mağarada izleyiciler için sabit ya da saf gürültü; alınmaz.
    Enerji düzeyi girdisi alınmaz (izleyicinin deposu yok; yavaş fizyolojik kanal, §24.2 Ö-5).
  * Kaynağın hareketi motorla birebir aynı rastgele sayı zinciriyle üretilir (sınamada doğrulanır).
  * Alan güncellemesi motorun chem_update / vent_update işlevleriyle yapılır; izleyiciler tüketmez.

Önceden sabitlenen ayarlar (§24.18): k = 5, yuvarlanma olasılığı 0,1, T ∈ {1, 2, 4, 8, 16, 32},
birincil T = 32, eşitlik (|ΔC| < 1e-6) örnekleri dışarıda (oranı raporlanır), 600 izleyici, 3000 adım,
her 6 adımda bir örnek, izleyicilerin yarısı eğitim yarısı sınama, tohum başına bir ΔI, 6 tohum.

Kullanım
  python o6_bilgi.py --asama A                         # 8 aday ayar, E0; seçim kuralı §24.10
  python o6_bilgi.py --asama B --c_decay 0.002 --src_R 6   # seçilen ayarda hız taraması
  python o6_bilgi.py --asama B ... --sicrama           # yedek: sıçrama oranı taraması
  --kucuk : hızlı uçtan uca deneme (küçük gölet; sonuçlar veri değildir)
Çıktı: bilgi_A.json / bilgi_B.json ve ekran tablosu. Bu betik evrim çalıştırmaz; bellek ya da uyum ölçüsü
üretmez; körlük kuralını etkilemez.
"""
import argparse, json, time, hashlib, os
import numpy as np
import jax, jax.numpy as jnp
import o6_jax_e as E
from o6_kademe1 import make_dirs

# ------------------------------------------------------------------ önceden sabitlenen ayarlar (§24.18)
K_ILERI = 5
P_YUVARLAN = 0.1
T_LISTE = (1, 2, 4, 8, 16, 32)
T_BIRINCIL = 32
ESIT_EPS = 1e-6
N_IZ = 600
L_ADIM = 3000
ADIM_ARA = 6
TOHUMLAR = (101, 102, 103, 104, 105, 106)
RIDGE = 1.0
UZAK_BOLME = (0, 10, 20, 40, 1e9)

# §24.10: seçim sırası (c_decay, src_R); ölçütü karşılayan ilk ayar seçilir
ADAYLAR = ((0.002, 6), (0.001, 6), (0.0005, 6), (0.00025, 6),
           (0.002, 10), (0.001, 10), (0.0005, 10), (0.00025, 10))
# aşama B ızgaraları (§24.18): hız (hücre/adım) ve yedek sıçrama oranı (adım başına)
HIZLAR = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
SICRAMALAR = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03)
E3_ESIK = 0.10          # §24.7: en yüksek ölçülen değerin %10'u
E1_HEDEF, E2_HEDEF = 0.7, 0.4    # §24.18 önerisi: en yüksek değerin oranı


def _vlap(A):
    Ap = jnp.pad(A, [(0, 0), (0, 0), (1, 1)], mode='edge')
    return Ap[..., :-2] + Ap[..., 2:] - 2.0 * A


def ch_c_of(p, traits=None):
    """Başlangıç özelliklerinden (ya da verilen özelliklerden) kimyasal ve toplam özellik bedeli."""
    tr = dict(E.INIT_TRAITS[p['start']]) if traits is None else dict(traits)
    z = np.array([tr['photo'], tr['chem'], tr['het'], tr['pred']], float)
    ez = np.exp(np.clip(z, -20, 20)); al = ez / (1 + ez.sum())
    ch_c = al[1] ** p['alloc_exp']
    tcost = p['trait_cost'] * (al[0] + al[1] + al[2]) + p['pred_cost'] * al[3]
    return float(ch_c), float(tcost)


def make_tracer(p, n, k=K_ILERI, p_tumble=P_YUVARLAN, traits=None):
    """İzleyici simülasyonu. Döner: (yak, olc) — yak alanı ve kaynağı ilerletir (çıktısız),
    olc her adımda izleyici kaydı üretir."""
    eng = E.cached_engine(dict(p, condition='0'))
    shape = tuple(p['shape']); D = 3
    dirs = jnp.asarray(make_dirs(D), jnp.int32); shp = jnp.asarray(shape, jnp.int32)
    ch_c, tcost = ch_c_of(p, traits)
    kmix = float(p['mix_cave'])
    moving = p['source'] == 'nokta'
    upk = p.get('uptake_kappa'); lam = p.get('perc_scale')
    if lam is not None:
        kap_c = float(lam) / p['sensor_sd'] ** 2
        kap_E = float(lam) / (p['sensor_sd'] ** 2 * E.take_ref(p))
        temp_sd = 2.0 * p['sensor_sd'] / np.sqrt(float(lam))

    # motorla aynı kaynak hareketi (o6_jax_e.make_engine.move_source)
    def move_source(src, ang, key):
        k1, k2, k3, k4 = jax.random.split(key, 4)
        ang = ang + jax.random.normal(k1) * p['src_turn_sd']
        nx = src[0] + p['src_speed'] * jnp.cos(ang); ny = src[1] + p['src_speed'] * jnp.sin(ang)
        ang = jnp.where((nx < 0) | (nx > shape[0] - 1), jnp.pi - ang, ang)
        ang = jnp.where((ny < 0) | (ny > shape[1] - 1), -ang, ang)
        nx = jnp.clip(nx, 0, shape[0] - 1); ny = jnp.clip(ny, 0, shape[1] - 1)
        jump = jax.random.uniform(k2) < p['src_jump_rate']
        jx = jax.random.uniform(k3) * (shape[0] - 1); jy = jax.random.uniform(k4) * (shape[1] - 1)
        return jnp.stack([jnp.where(jump, jx, nx), jnp.where(jump, jy, ny)]), ang

    def field_step(c):
        ks = jax.random.split(c['key'], 16)
        src, ang = c['src'], c['ang']
        if moving:
            src, ang = move_source(src, ang, ks[15])
        rock = eng['rock_of'](src)
        C = eng['chem_update'](c['C'], rock); C = C + kmix * _vlap(C)
        V = eng['vent_update'](c['V'], rock)
        return dict(c, key=ks[0], src=src, ang=ang, C=C, V=V)

    def flat(pos):
        return (pos[:, 0] * shape[1] + pos[:, 1]) * shape[2] + pos[:, 2]

    def yak(c, nstep):
        return jax.lax.fori_loop(0, nstep, lambda i, cc: field_step(cc), c)

    def step(c, _):
        tk = jax.random.split(c['tkey'], 5)
        pos, head = c['pos'], c['head']
        fi = flat(pos)
        Cf = c['C'].reshape(-1); Vf = c['V'].reshape(-1)
        chem = Cf[fi]; temp = p['t_vent'] * Vf[fi] / c['vref']
        z2 = jax.random.normal(tk[1], (n, 2))
        if lam is None:
            nz = z2 * p['sensor_sd']; chem_o = chem + nz[:, 0]; temp_o = temp + 2 * nz[:, 1]; dEp = c['dE']
        else:
            chem_o = chem + z2[:, 0] * jnp.sqrt(jnp.maximum(chem, 0.0) / kap_c)
            temp_o = temp + z2[:, 1] * temp_sd
            dEp = c['dE'] + jax.random.normal(jax.random.fold_in(tk[1], 1), (n,)) * jnp.sqrt(jnp.maximum(c['gp'], 0.0) / kap_E)
        dEin = jnp.tanh(p['dE_scale'] * dEp)
        # etiket: k adım önce kaydedilen hedef hücrenin şimdiki değeri
        slot = c['t'] % k
        c_fut_eski = Cf[c['qring'][slot]]
        q = flat(jnp.clip(pos + k * dirs[head], 0, shp - 1))
        qring = c['qring'].at[slot].set(q)
        uz = jnp.sqrt((pos[:, 0] - c['src'][0]) ** 2 + (pos[:, 1] - c['src'][1]) ** 2)
        f32 = lambda a: a.astype(jnp.float32)
        rec = jnp.stack([chem_o, temp_o, dEin, chem, c_fut_eski, uz, f32(pos[:, 2]), f32(pos[:, 0]), f32(pos[:, 1]),
                         f32(head)], 1)
        # eylem (motordaki sıra: algı -> yuvarlanma -> hareket)
        tumble = jax.random.uniform(tk[2], (n,)) < p_tumble
        head = jnp.where(tumble, jax.random.randint(tk[3], (n,), 0, 2 * D), head)
        mv = ~tumble
        pos = jnp.where(mv[:, None], jnp.clip(pos + dirs[head], 0, shp - 1), pos)
        gain = p['chem_rate'] * chem * ch_c
        if upk is not None:   # Poisson alım (o6_jax_e sürüm 6); izleyici alanı tüketmez
            gain = jnp.minimum(jax.random.poisson(jax.random.fold_in(tk[4], 2), upk * gain).astype(jnp.float32) / upk, chem)
        cost = p['cost_base'] + p['temp_cost'] * temp ** 2 + tcost + p['cost_move'] * mv + p['cost_B']
        new = field_step(c)
        new.update(tkey=tk[0], pos=pos, head=head, dE=gain - cost, gp=gain, qring=qring, t=c['t'] + 1)
        return new, rec

    def olc(c, nstep):
        return jax.lax.scan(step, c, None, length=nstep)

    return dict(yak=jax.jit(yak, static_argnums=1), olc=jax.jit(olc, static_argnums=1),
                field_step=field_step, ch_c=ch_c, tcost=tcost)


def init_tracer(p, seed, n, k=K_ILERI, src_init=None):
    shape = tuple(p['shape']); rng = np.random.default_rng(seed)
    if src_init is None:
        src_init = (rng.uniform(0, shape[0] - 1), rng.uniform(0, shape[1] - 1)) if p['source'] == 'nokta' else (0.0, 0.0)
    src = np.asarray(src_init, np.float32)
    C = E.warm_chem(p, src); V, vref = E.warm_vent(p, src)
    pos = np.stack([rng.integers(0, s, n) for s in shape], 1).astype(np.int32)
    c = dict(key=jax.random.PRNGKey(seed), tkey=jax.random.PRNGKey(seed + 1_000_003),
             src=src, ang=np.float32(rng.uniform(0, 2 * np.pi)), C=np.asarray(C, np.float32),
             V=np.asarray(V, np.float32), vref=np.float32(vref), pos=pos,
             head=rng.integers(0, 6, n).astype(np.int32), dE=np.zeros(n, np.float32), gp=np.zeros(n, np.float32),
             qring=np.zeros((k, n), np.int32), t=np.int32(0))
    return jax.tree_util.tree_map(jnp.asarray, c)


def burn_steps(p):
    """Hareket eden kaynakta, alanın kaynağın hareketine göre oturması için ön koşu (§24.18)."""
    hareket = p['source'] == 'nokta' and (p['src_speed'] > 0 or p['src_jump_rate'] > 0)
    return E.n_warm(p) if hareket else 0


def kayit(p, seed, n=None, L=None, k=K_ILERI, p_tumble=P_YUVARLAN):
    n = n or N_IZ; L = L or L_ADIM
    tr = make_tracer(p, n, k, p_tumble)
    c = init_tracer(p, seed, n, k)
    nb = burn_steps(p)
    if nb: c = tr['yak'](c, nb)
    c, rec = tr['olc'](c, L)
    return np.asarray(rec)          # (L, n, 10)


# ------------------------------------------------------------------ örnekler ve sınıflandırıcı
def ornekler(rec, k=K_ILERI, Tmax=T_BIRINCIL, ara=ADIM_ARA, eps=ESIT_EPS, shape=None):
    """Kayıttan örnek zamanları, öznitelik dizileri ve etiketler.
    rec[t] alanları: 0 kimyasal girdi, 1 sıcaklık girdi, 2 dEin, 3 C_t(p_t), 4 C_t(q_{t-k}), 5 uzaklık, 6 derinlik,
    7 x, 8 y, 9 yön (yön ve konum adımın başındaki, yani algı anındaki değerler)."""
    L, n, _ = rec.shape
    ts = np.arange(Tmax - 1, L - k, ara)
    dC = rec[ts + k, :, 4] - rec[ts, :, 3]            # (S, n)
    y = (dC > 0).astype(np.float64)
    gecerli = (np.abs(dC) >= eps) & ~duvara_donuk(rec[ts], shape)
    return ts, y, gecerli


def duvara_donuk(r, shape):
    """Yönü doğrudan duvara bakan örnekler (ilk adım bile atılamaz): soru tanımsız, dışarıda (§24.18 RT-4)."""
    x, y, z, hd = r[..., 7], r[..., 8], r[..., 6], r[..., 9].astype(int)
    eks = np.stack([x, x, y, y, z, z], -1); sinir = np.array([shape[0] - 1, 0, shape[1] - 1, 0, shape[2] - 1, 0])
    return np.take_along_axis(eks, hd[..., None], -1)[..., 0] == sinir[hd]


def oznitelik(rec, ts, T, gecmis=True):
    """(a) gecmis=False: şu anki kimyasal ve sıcaklık. (b): son T adımın kimyasal, sıcaklık ve dEin girdileri."""
    if not gecmis:
        return rec[ts][:, :, 0:2]                      # (S, n, 2)
    lag = [rec[ts - l][:, :, 0:3] for l in range(T)]
    return np.concatenate(lag, axis=2)                 # (S, n, 3T)


def lojistik(X, y, ridge=RIDGE, iters=30):
    """Ridge cezalı lojistik bağlanım (Newton). X standartlaştırılmış olmalı; sabit terim cezasız."""
    Xb = np.concatenate([np.ones((len(X), 1)), X], 1)
    w = np.zeros(Xb.shape[1]); R = np.full(Xb.shape[1], ridge); R[0] = 0.0
    for _ in range(iters):
        z = Xb @ w; pz = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        g = Xb.T @ (pz - y) + R * w
        Wd = pz * (1 - pz) + 1e-9
        Hs = (Xb * Wd[:, None]).T @ Xb + np.diag(R)
        dw = np.linalg.solve(Hs, g); w -= dw
        if np.max(np.abs(dw)) < 1e-8: break
    return w


def ce_bit(w, X, y):
    z = np.concatenate([np.ones((len(X), 1)), X], 1) @ w
    pz = np.clip(1 / (1 + np.exp(-np.clip(z, -30, 30))), 1e-12, 1 - 1e-12)
    ce = -(y * np.log2(pz) + (1 - y) * np.log2(1 - pz))
    return ce, (pz > 0.5) == (y > 0.5)


def bilgi_degeri(rec, shape=None, T_list=T_LISTE, k=K_ILERI, ara=ADIM_ARA, eps=ESIT_EPS, uzak=UZAK_BOLME):
    """Bir kaydın (tek tohum) bilgi değerleri. İzleyicilerin çift sıralıları eğitim, tek sıralıları sınama."""
    Tmax = max(T_list)
    if shape is None:                                   # konum sütunlarından en büyük değer + 1 (sınamalar için)
        shape = tuple(int(rec[..., c].max()) + 1 for c in (7, 8, 6))
    ts, y, gec = ornekler(rec, k, Tmax, ara, eps, shape)
    n = rec.shape[1]
    egit = np.zeros(n, bool); egit[0::2] = True
    esit = np.abs(rec[ts + k, :, 4] - rec[ts, :, 3]) < eps
    out = dict(n_ornek=int(gec.size), esit_orani=float(esit.mean()),
               duvar_orani=float(duvara_donuk(rec[ts], shape).mean()), gecerli_orani=float(gec.mean()))
    if gec[:, egit].sum() < 200 or gec[:, ~egit].sum() < 200 or y[gec].min() == y[gec].max():
        out.update(tanimsiz=True)
        return out
    def duz(A, m):
        return A[:, m][gec[:, m]]                       # (örnek, öznitelik)
    ye, ys = duz(y[:, :, None], egit)[:, 0], duz(y[:, :, None], ~egit)[:, 0]
    uz_s = duz(rec[ts][:, :, 5:6], ~egit)[:, 0]
    p1 = ye.mean()
    H = float(-(ys * np.log2(p1) + (1 - ys) * np.log2(1 - p1)).mean())
    def uydur(F):
        Fe, Fs = duz(F, egit), duz(F, ~egit)
        mu, sd = Fe.mean(0), Fe.std(0) + 1e-12
        w = lojistik((Fe - mu) / sd, ye)
        return ce_bit(w, (Fs - mu) / sd, ys)
    ce_a, ok_a = uydur(oznitelik(rec, ts, 1, gecmis=False))
    out.update(H=H, CE_a=float(ce_a.mean()), dogruluk_a=float(ok_a.mean()), p_artis=float(ys.mean()),
               dI={}, dogruluk_b={}, CE_b={})
    for T in T_list:
        ce_b, ok_b = uydur(oznitelik(rec, ts, T))
        out['dI'][T] = float(ce_a.mean() - ce_b.mean())
        out['CE_b'][T] = float(ce_b.mean()); out['dogruluk_b'][T] = float(ok_b.mean())
        if T == max(T_list):
            kat = {}
            for lo, hi in zip(uzak[:-1], uzak[1:]):
                m = (uz_s >= lo) & (uz_s < hi)
                if m.sum() >= 100:
                    kat[f'{lo:g}-{hi:g}'] = dict(n=int(m.sum()), dI=float(ce_a[m].mean() - ce_b[m].mean()),
                                                 p_artis=float(ys[m].mean()))
            out['uzaklik_katmanlari'] = kat
    return out


def ozet(sonuclar, T=T_BIRINCIL):
    """Tohumlar üzerinden ortalama ve %95 güven aralığı (t dağılımı)."""
    v = np.array([r['dI'][T] for r in sonuclar if not r.get('tanimsiz')])
    if len(v) == 0:
        return dict(n=0, ort=0.0, alt=0.0, ust=0.0, tanimsiz=True)
    if len(v) == 1:
        return dict(n=1, ort=float(v[0]), alt=float('nan'), ust=float('nan'))
    from math import sqrt
    tq = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}.get(len(v), 2.0)
    m, s = v.mean(), v.std(ddof=1) / sqrt(len(v))
    return dict(n=int(len(v)), ort=float(m), alt=float(m - tq * s), ust=float(m + tq * s))


P_KULLAN = P_YUVARLAN      # --p_yuvarlan ile yalnızca ikincil duyarlılık için değiştirilir


def kosu(p, tohumlar, etiket, **kw):
    kw.setdefault('p_tumble', P_KULLAN)
    res = []
    for sd in tohumlar:
        t0 = time.time()
        r = bilgi_degeri(kayit(p, sd, **kw), shape=tuple(p['shape']))
        r['tohum'] = sd; r['sure_s'] = round(time.time() - t0, 1); res.append(r)
        dI = r.get('dI', {}).get(T_BIRINCIL, float('nan'))
        print(f'  [{etiket}] tohum {sd}: ΔI(T={T_BIRINCIL}) = {dI:.4f} bit, eşitlik oranı {r["esit_orani"]:.3f} '
              f'duvar {r["duvar_orani"]:.3f} ({r["sure_s"]} s)', flush=True)
    return res


def alan_profili(p):
    """Canlısız alan (dipte, kaynaktan uzaklığa göre); yalnızca fizik (§24.10 tablosunun 8 katmanlı hâli)."""
    sh = tuple(p['shape']); src = ((sh[0] - 1) / 2.0, (sh[1] - 1) / 2.0)
    C = E.warm_chem(p, src); eng = E.cached_engine(dict(p, condition='0'))
    rock = eng['rock_of'](jnp.asarray(src, jnp.float32))
    giris = float(np.asarray(eng['chem_input'](jnp.asarray(C), rock)).sum())
    dip = C[:, :, -1]; xs = np.arange(sh[0])
    r = np.sqrt((xs[:, None] - src[0]) ** 2 + (xs[None, :] - src[1]) ** 2)
    def at(d):
        m = np.abs(r - d) < 0.75
        return float(dip[m].mean()) if m.any() else float('nan')
    prof = [(d, at(d)) for d in range(0, int(r.max()))]
    sinir = next((d for d, v in prof if v < 0.01), None)
    return dict(C0=at(0), C10=at(10), C20=at(20), C40=at(40), C_001_uzaklik=sinir,
                toplam_C=float(C.sum()), gercek_giris=giris, isinma=E.n_warm(p))


def kod_ozeti():
    h = {}
    for f in ('o6_bilgi.py', 'o6_jax_e.py'):
        if os.path.exists(f):
            h[f] = hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16]
    return h


# ------------------------------------------------------------------ aşamalar
def asama_A(tohumlar, kucuk=False):
    print('Aşama A: E0 (durağan kaynak), 8 aday ayar; seçim kuralı §24.10', flush=True)
    rapor = dict(asama='A', kod=kod_ozeti(), sabitler=sabitler(), adaylar=[])
    secilen = None
    for cd, R in ADAYLAR:
        p = params_kucuk(E.params_1b('E0', c_decay=cd, src_R=float(R)), kucuk)
        prof = alan_profili(p)
        res = kosu(p, tohumlar, f'c_decay={cd} R={R}')
        oz = ozet(res); gecti = (oz['n'] >= 2) and (oz['alt'] > 0)
        rapor['adaylar'].append(dict(c_decay=cd, src_R=R, alan=prof, ozet=oz, gecti=bool(gecti), tohumlar=res))
        print(f'  -> ΔI = {oz["ort"]:.4f} [%95 GA {oz["alt"]:.4f}; {oz["ust"]:.4f}]  ölçüt: {"GEÇTİ" if gecti else "geçmedi"}'
              f'   (C<0,01 uzaklığı {prof["C_001_uzaklik"]}, gerçek giriş {prof["gercek_giris"]:.2f})', flush=True)
        if gecti and secilen is None:
            secilen = dict(c_decay=cd, src_R=R)
    rapor['secilen'] = secilen
    print(f'Seçilen ayar (sıradaki ilk geçen): {secilen}', flush=True)
    return rapor


def secim_B(olcum):
    """Aşama B seçim kuralı (§24.18; onaydan sonra kilitlenir). olcum: [(etiket, değer, ΔI_ort)] artan sırada."""
    if not olcum: return None
    mx = max(d for _, _, d in olcum)
    e3 = next(((e, v) for e, v, d in olcum if d <= E3_ESIK * mx), None)
    if e3 is None:
        return dict(maks=mx, E3=None)
    onu = [(e, v, d) for e, v, d in olcum if v < e3[1]]
    def yakin(h, haric=()):
        aday = [(abs(d - h * mx), v) for e, v, d in onu if v not in haric]
        return min(aday)[1] if aday else None
    e2 = yakin(E2_HEDEF); e1 = yakin(E1_HEDEF, haric=(e2,))
    if e1 is not None and e2 is not None and e1 > e2:
        e1, e2 = e2, e1
    return dict(maks=mx, E1=e1, E2=e2, E3=e3[1])


def asama_B(c_decay, src_R, tohumlar, sicrama=False, kucuk=False):
    tur = 'sıçrama oranı' if sicrama else 'hız'
    print(f'Aşama B: c_decay={c_decay}, src_R={src_R}; {tur} taraması', flush=True)
    rapor = dict(asama='B', kod=kod_ozeti(), sabitler=sabitler(), c_decay=c_decay, src_R=src_R, tur=tur, olcumler=[])
    pN = params_kucuk(E.params_1b('N', c_decay=c_decay, src_R=float(src_R)), kucuk)
    rN = kosu(pN, tohumlar[:2], 'N')
    rapor['N'] = dict(ozet=ozet(rN), tohumlar=rN)
    p0 = params_kucuk(E.params_1b('E0', c_decay=c_decay, src_R=float(src_R)), kucuk)
    r0 = kosu(p0, tohumlar, 'E0'); oz0 = ozet(r0)
    rapor['E0'] = dict(ozet=oz0, tohumlar=r0)
    olcum = [('E0', 0.0, oz0['ort'])]
    for v in (SICRAMALAR if sicrama else HIZLAR):
        kw = dict(jump_rate=v) if sicrama else dict(speed=v)
        p = params_kucuk(E.params_1b('E1', c_decay=c_decay, src_R=float(src_R), **kw), kucuk)
        res = kosu(p, tohumlar, f'{tur}={v}'); oz = ozet(res)
        rapor['olcumler'].append(dict(deger=v, ozet=oz, tohumlar=res))
        olcum.append((f'{v}', v, oz['ort']))
        print(f'  -> {tur} {v}: ΔI = {oz["ort"]:.4f} [{oz["alt"]:.4f}; {oz["ust"]:.4f}]', flush=True)
    rapor['secim'] = secim_B(olcum)
    print(f'Seçim (kural §24.18, onay bekliyor): {rapor["secim"]}', flush=True)
    return rapor


def sabitler():
    return dict(k=K_ILERI, p_yuvarlan=P_YUVARLAN, T=list(T_LISTE), T_birincil=T_BIRINCIL, esit_eps=ESIT_EPS,
                n_iz=N_IZ, L=L_ADIM, ara=ADIM_ARA, ridge=RIDGE, E3_esik=E3_ESIK, E1_hedef=E1_HEDEF, E2_hedef=E2_HEDEF)


def params_kucuk(p, kucuk):
    """--kucuk: yalnızca kod denemesi için küçük gölet (sonuçları veri değildir)."""
    return dict(p, shape=(48, 48, 4)) if kucuk else p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--asama', choices=['A', 'B'], required=True)
    ap.add_argument('--c_decay', type=float); ap.add_argument('--src_R', type=float)
    ap.add_argument('--sicrama', action='store_true')
    ap.add_argument('--tohum', type=int, default=len(TOHUMLAR))
    ap.add_argument('--kucuk', action='store_true')
    ap.add_argument('--p_yuvarlan', type=float, default=P_YUVARLAN,
                    help='yalnızca ikincil duyarlılık (birincil 0,1; §24.18)')
    a = ap.parse_args()
    global N_IZ, L_ADIM, P_KULLAN
    P_KULLAN = a.p_yuvarlan
    tohumlar = TOHUMLAR[:a.tohum]
    if a.kucuk:
        N_IZ, L_ADIM = 200, 600; tohumlar = tohumlar[:2]
    print(f'jax {jax.__version__}, aygıt {jax.devices()[0].platform}', flush=True)
    t0 = time.time()
    if a.asama == 'A':
        rap = asama_A(tohumlar, a.kucuk)
    else:
        assert a.c_decay and a.src_R, 'aşama B için --c_decay ve --src_R gerekli'
        rap = asama_B(a.c_decay, a.src_R, tohumlar, a.sicrama, a.kucuk)
    rap['kucuk'] = a.kucuk; rap['sure_dk'] = round((time.time() - t0) / 60, 1)
    rap['p_yuvarlan'] = P_KULLAN
    ek = '' if P_KULLAN == P_YUVARLAN else f'_p{P_KULLAN:g}'
    ad = f'bilgi_{a.asama}{"_sicrama" if a.sicrama else ""}{ek}{"_kucuk" if a.kucuk else ""}.json'
    json.dump(rap, open(ad, 'w'), indent=1, ensure_ascii=False, default=float)
    print(f'yazıldı: {ad}  ({rap["sure_dk"]} dk)', flush=True)


if __name__ == '__main__':
    main()
