"""
Ö6 – 1b-bellek, tanı T2: taşıma kapasitesinde istila uygunluğu (§24.35 T2; tasarım §24.46 C; kararlar §24.47, §24.49).
Sürüm 2, 7 Aralık 2026. Birincil veri üretmez (tanı; betimsel). o6_jax_e.py sürüm 10'u ve o6_degerC.py sürüm 6'yı
DEĞİŞTİRMEDEN kullanır; motor değişikliği yoktur (istila analiz katmanında, nötr gen etiketiyle).

Sürüm 2'de değişenler (§24.49 B):
  * E = 48 sabit (D3); güç pilotu kaldırıldı (--asama pilot, pilot_ozeti, E kuralı). --E yalnızca --kucuk ile değişir.
  * R = 8 kilitli (D5); --R yalnızca --kucuk ile değişir.
  * --hiz: pilot satırı yok; E = 48'de 7, 4 ve 2 λ'nın toplam süresi ve D1/D2'ye göre λ kümesi önerisi.
  * Denge düzeyinde kayıt noktası: her dengeden sonra <ad>.parca.json; yeniden başlatmada kalınan dengeden sürer.
    --en_cok_denge N: bir çağrı en çok N yeni denge koşar (D2'nin parça parça koşusu). Sürdürme kod özeti, R, E,
    kollar ya da ayar farklıysa durur. Sürdürmeler kosul['surdurme']'ye yazılır.

Düzenek (§24.46 C3)
  ayar      : o6_degerC.params(λ), condition '0', mut_sd 0, üreme açık, kaynak merkezde (test_src), nmax 3000.
  denge     : yerleşik genomun 200 klonu, karışık başlangıç (test_pos), 5000 adım; 3000. adımda reset_window;
              N serisi 100 adımda bir. Denge tohumları 801–848 (seçim 777–779 ve bağımsız 780–791 ile örtüşmez).
  çatal     : denge durumundan R kopya. Kopya k'da yaşayan yerleşiklerden m tanesi default_rng(100·tohum + k) ile,
              yerine koymadan seçilir; genomları istilacınınkiyle değişir (nötr gen +1; yerleşikler −1). Seçilenlerin
              durumu sürüm 10'un yenidoğan kuralıyla kurulur (Wl = W_in(G); h, wp, pred_prev, pe_f, pe_s, z_prev, dE_prev,
              gp = 0; uyanık; yaş 0); E, konum, yön, bst yerleşikten kalır. Kopyanın anahtarı fold_in(anahtar, 1000 + k).
  kollar    : kontrol (istilacı = yerleşik genom) ve sınanan (istilacı = öbür aile); aynı denge, aynı seçilen bireyler,
              aynı anahtar (ortak rastgele sayılar).
  süre      : 3000 adım, gözlem 100 adımda bir; ölçü W = 1000 (2000 ve 3000 betimsel).
Ölçü (§24.46 C4)
  r̂ = (1000 / W) · ln(Σ_k n_k(W) / (R·m)), Σ = 0 ise 0,5;  Δ_e = r̂_sınanan,e − r̂_kontrol,e;
  dengeler üzerinde 10 000 bootstrap, %90 yüzdelik aralık. Yerleşik tükenmiş ya da m'den az canlısı kalmış denge
  dışarıda kalır ve raporlanır (R19-14).
Adımlar
  --asama kos : ana koşu; E = 48. Çıktı istila_<λ>_<yerlesik>.json.
  --hiz       : adım hızını ölçer, §24.47 m. 3 / §24.49 D1–D2 için süre kestirimi (yalnızca L4'te kural için geçerli).
  --kucuk     : küçük gölette uçtan uca deneme (sonuçlar veri değildir).
Ekrana yalnızca ilerleme satırı yazılır; sonuç sayısı yazılmaz (AS-43). Her JSON'da `kosul` künyesi vardır (AS-42).
"""
import argparse, datetime, hashlib, json, math, os, time
import numpy as np
import jax, jax.numpy as jnp
import o6_jax_e as oe
import o6_degerC as dc

SURUM = 2
MOTOR_SURUMU = 10
BEKLENEN_OZET = {'o6_jax_e.py': 'feddeaec49eec69c', 'o6_degerC.py': '3e72c2be3898b961',
                 'o6_kademe1.py': '1cbec5d3da7f0aa3'}            # KOD_LISTESI.md (3 Aralık 2026)
LAMBDALAR = dc.LAMBDALAR                                         # yedi λ (§24.47 m. 3)
KILITLI_LAMBDALAR = (1 / 256, 4.0)                               # kilitli öngörü yalnızca bunlarda okunur
GERI_CEKILME = (1 / 1024, 1 / 256, 1 / 16, 4.0)                  # 12 saat kuralı (§24.47 m. 3)
SAAT_BUTCESI = 12 * 3600
E_SABIT, R_SABIT = 48, 8                                         # §24.49 D3, D5
YERLESIKLER = ('belleksiz', 'bellekli')                          # (a) §24.35'in yerleşiği; (b) damgalı ek
GENOM = {'belleksiz': 'G_belleksiz_genom', 'bellekli': 'G_ozgun_bellekli_genom'}
OBUR = {'belleksiz': 'bellekli', 'bellekli': 'belleksiz'}

AYAR = dict(n0=200, denge_adim=5000, pencere=3000, goz=100, istila_adim=3000, W=1000, W_betimsel=(2000, 3000),
            R=R_SABIT, m=10, ilk_tohum=801, E=E_SABIT, bootstrap=10000, bootstrap_tohum=0)
KUCUK = dict(n0=40, denge_adim=600, pencere=300, goz=50, istila_adim=300, W=100, W_betimsel=(200, 300),
             R=2, m=3, E=2)
DURUM_SIFIR = ('h', 'wp', 'pred_prev', 'pe_f', 'pe_s', 'z_prev', 'dE_prev', 'gp')   # sürüm 10 yenidoğan kuralı
KOSUL_ANAHTARLARI = ('halka', 'tani', 'surum', 'motor_surumu', 'kod', 'girdi', 'aygit', 'platform', 'jax_surumu',
                     'numpy_surumu', 'asama', 'lam', 'yerlesik', 'tohumlar', 'R', 'm', 'W', 'E', 'ayar', 'kucuk',
                     'baslama_utc', 'surdurme')


# ------------------------------------------------------------------ ayarlar ve künye
def params(lam, kucuk=False):
    p = dict(dc.params(lam, kucuk), condition='0', mut_sd=0.0)
    if kucuk:
        p['nmax'] = 300
    return p


def sha16(yol):
    with open(yol, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def kod_ozeti():
    d = os.path.dirname(os.path.abspath(__file__))
    return {f: sha16(os.path.join(d, f)) for f in ('o6_istila.py', 'o6_jax_e.py', 'o6_degerC.py', 'o6_kademe1.py')
            if os.path.exists(os.path.join(d, f))}


def simdi():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def kosul(asama, lam, yerlesik, tohumlar, R, m, W, E, girdi, a, kucuk):
    dv = jax.devices()[0]
    return dict(halka='A0B0', tani='T2', surum=SURUM, motor_surumu=MOTOR_SURUMU, kod=kod_ozeti(), girdi=girdi,
                aygit=getattr(dv, 'device_kind', str(dv)), platform=dv.platform, jax_surumu=jax.__version__,
                numpy_surumu=np.__version__, asama=asama, lam=lam, yerlesik=yerlesik, tohumlar=list(tohumlar),
                R=R, m=m, W=W, E=E, ayar=dict(a), kucuk=bool(kucuk), baslama_utc=simdi(), surdurme=[])


def genomlar(girdi, lam):
    """A0B0'ın df_lam<λ>.json dosyasından özgün bellekli ve belleksiz genomlar (§24.46 C2)."""
    yol = os.path.join(girdi, f'df_lam{lam:g}.json')
    with open(yol) as f:
        d = json.load(f)
    return {k: np.asarray(d[v], np.float32) for k, v in GENOM.items()}, {os.path.basename(yol): sha16(yol)}


# ------------------------------------------------------------------ derlenmiş işlevler
_F = {}


def _notr(q):
    return oe.layout(q['H'])[0]['neutral'][0]


def fonksiyonlar(q, goz):
    """tek: tek durumda goz adım; coklu: R kopyada (vmap) goz adım + gözlem. Önbellekli."""
    k = oe._key(q, goz)
    if k in _F:
        return _F[k]
    eng = oe.cached_engine(q); a = _notr(q); zmax = q['shape'][2] - 1
    sx, sy = oe.test_src(q); R0 = float(q['src_R'])
    rock = eng['rock_of'](jnp.asarray((sx, sy), jnp.float32)) > 0

    def gozlem(s):
        al = s['alive']; lab = s['G'][:, a]; maske = (al & (lab > 0), al & (lab < 0))
        pos = s['pos'].astype(jnp.float32)
        dxy = jnp.sqrt((pos[:, 0] - sx) ** 2 + (pos[:, 1] - sy) ** 2)
        uz = jnp.sqrt(jnp.maximum(dxy - R0, 0.0) ** 2 + (zmax - pos[:, 2]) ** 2)   # kaynak diskine uzaklık (sürekli disk)
        n = jnp.stack([mk.sum() for mk in maske]).astype(jnp.float32)
        E = jnp.stack([jnp.where(mk, s['E'], 0.0).sum() for mk in maske]) / jnp.maximum(n, 1.0)
        u = jnp.stack([jnp.nanmedian(jnp.where(mk, uz, jnp.nan)) for mk in maske])
        Cd = jnp.where(rock, s['C'], 0.0).sum() / rock.sum()
        return dict(n=n, E=E, uzaklik=u, C_toplam=s['C'].sum(), C_disk=Cd)

    def tek(s):
        s2, o = eng['chunk'](s, goz)
        return s2, o[-1, 0]

    def coklu(s):
        s2, _ = eng['chunk'](s, goz)
        return s2, gozlem(s2)

    _F[k] = dict(tek=jax.jit(tek), coklu=jax.jit(jax.vmap(coklu)), rock=np.asarray(rock))
    return _F[k]


# ------------------------------------------------------------------ denge evresi
def denge(q, Gy, tohum, a):
    """Yerleşik tek kültür dengesi. Döner: son durum ve C5 kayıtları (ortam ve demografi)."""
    n0 = a['n0']; nt = _notr(q); F = fonksiyonlar(q, a['goz'])
    G = np.repeat(np.asarray(Gy, np.float32)[None], n0, 0); G[:, nt] = -1.0
    pos = oe.test_pos(q, tohum, n0) if q.get('test_baslangic') == 'karisik' else None
    s = oe.init_state(q, tohum, G_init=G, pos_init=pos, src_init=oe.test_src(q))
    seri, t, b0 = [], 0, None
    while t < a['denge_adim']:
        if t == a['pencere']:
            s = oe.reset_window(s); b0 = int(s['births'])
        s, n = F['tek'](s); t += a['goz']; seri.append((t, int(n)))
    son = [n for (tt, n) in seri if tt > a['pencere']]
    Nort = float(np.mean(son)); dogum = int(s['births']) - b0; sure = a['denge_adim'] - a['pencere']
    C = np.asarray(s['C'])
    kayit = dict(tohum=tohum, N_seri=seri, N_ort=Nort, dogum=dogum,
                 devir_suresi=Nort * sure / dogum if dogum > 0 else float('nan'),
                 demografik_kusak=float(s['rep_age_w']) / max(float(s['rep_n_w']), 1.0),
                 kimyasal_giris=float(s['chem_in_w']) / max(float(s['win_t']), 1.0),
                 C_toplam=float(C.sum()), C_disk=float(C[F['rock']].mean()), N_son=int(np.asarray(s['alive']).sum()))
    return s, kayit


# ------------------------------------------------------------------ çatal ve istila
def secim(s, tohum, k, m):
    rng = np.random.default_rng(100 * tohum + k)
    return np.sort(rng.choice(np.flatnonzero(np.asarray(s['alive'])), m, replace=False))


def catal(q, s, Gi, tohum, k, m, sifirla=True, anahtar=True):
    """Kopya k: m yerleşiğin genomu Gi (nötr +1) olur; sifirla: yenidoğan durumu; anahtar: fold_in(1000 + k).
    sifirla=False ve anahtar=False yalnızca sınama (1) içindir."""
    lay, _ = oe.layout(q['H']); nt = lay['neutral'][0]; a_, b_ = lay['W_in']
    idx = secim(s, tohum, k, m)
    c = {kk: np.array(v) for kk, v in s.items()}
    g = np.asarray(Gi, np.float32).copy(); g[nt] = 1.0
    c['G'][idx] = g
    if sifirla:
        c['Wl'][idx] = g[a_:b_].reshape(q['H'], oe.I_IN)
        for kk in DURUM_SIFIR:
            c[kk][idx] = 0.0
        c['asleep'][idx] = False; c['wake_t'][idx] = 0; c['age'][idx] = 0
    if anahtar:
        c['key'] = np.asarray(jax.random.fold_in(jnp.asarray(s['key']), 1000 + k))
    return jax.tree_util.tree_map(jnp.asarray, c), idx


def istila(q, s, Gi, tohum, R, a, sifirla=True, anahtar=True):
    """R kopyada istila; 100 (goz) adımda bir gözlem. Döner: dizi sözlüğü, her öğe (gözlem, R, ...)."""
    F = fonksiyonlar(q, a['goz'])
    st = oe.stack_states([catal(q, s, Gi, tohum, k, a['m'], sifirla, anahtar)[0] for k in range(R)])
    seri = {k: [] for k in ('n', 'E', 'uzaklik', 'C_toplam', 'C_disk')}; zaman = []
    t = 0
    while t < a['istila_adim']:
        st, o = F['coklu'](st); t += a['goz']; zaman.append(t)
        for kk in seri:
            seri[kk].append(np.asarray(o[kk]))
    return dict(adim=zaman, **{kk: np.stack(v) for kk, v in seri.items()})


# ------------------------------------------------------------------ kestirici
def r_hat(n_toplam, R, m, W):
    """Havuzlanmış soy büyüme hızı, 1000 adım başına (§24.46 C4); Σ = 0 ise 0,5 düzeltmesi."""
    return (1000.0 / W) * math.log(max(float(n_toplam), 0.5) / (R * m))


def r_istila(sonuc, R, m, W):
    i = sonuc['adim'].index(W)
    return r_hat(sonuc['n'][i, :, 0].sum(), R, m, W)


def bootstrap_ga(x, n=10000, tohum=0):
    """Dengeler üzerinde ortalamanın %90 yüzdelik aralığı."""
    x = np.asarray(x, float)
    if len(x) == 0:
        return [float('nan'), float('nan')]
    rng = np.random.default_rng(tohum)
    bs = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    lo, hi = np.percentile(bs, [5, 95])
    return [float(lo), float(hi)]


# ------------------------------------------------------------------ dosya
def yaz(cikti, ad, obj):
    os.makedirs(cikti, exist_ok=True); yol = os.path.join(cikti, ad + '.json'); tmp = yol + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, ensure_ascii=False, default=float)
    os.replace(tmp, yol)


def oku(cikti, ad):
    with open(os.path.join(cikti, ad + '.json')) as f:
        return json.load(f)


def var(cikti, ad):
    return os.path.exists(os.path.join(cikti, ad + '.json'))


def _json(o):
    return json.loads(json.dumps(o, ensure_ascii=False, default=float))


# ------------------------------------------------------------------ bir (λ, yerleşik) hücresi
def _seri_json(r):
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()}


SURDURME_ALANLARI = ('kod', 'girdi', 'lam', 'yerlesik', 'tohumlar', 'R', 'm', 'W', 'E', 'ayar', 'kucuk', 'surum')


def hucre(lam, yerlesik, gen, ks, a, kollar, kucuk, cikti, ad, butce=None, ilerleme=''):
    """Bir hücre, denge düzeyinde kayıt noktasıyla. ks: bu çağrının künyesi. butce: bu çağrıda en çok kaç yeni denge
    (None = sınırsız). Döner: (dengeler, bitti mi, koşulan denge sayısı)."""
    q = params(lam, kucuk); Gy = gen[yerlesik]; Gi = {'kontrol': Gy, 'sinanan': gen[OBUR[yerlesik]]}
    parca = ad + '.parca'; dengeler = []
    if var(cikti, parca):
        p = oku(cikti, parca); eski = p['kosul']; yeni = _json(ks)
        fark = [k for k in SURDURME_ALANLARI if eski.get(k) != yeni.get(k)] + ([] if p['kollar'] == list(kollar) else ['kollar'])
        if fark:
            raise SystemExit(f'{ilerleme} kayıt noktası bu koşuyla uyuşmuyor ({fark}); {parca}.json elle incelenmeli')
        ks = eski; dengeler = p['dengeler']
        ks['surdurme'] = list(ks.get('surdurme', [])) + [dict(utc=simdi(), ilk_denge=len(dengeler))]
    E = ks['E']; R = ks['R']; kosulan = 0; t0 = time.time()
    for e in range(len(dengeler), E):
        if butce is not None and kosulan >= butce:
            return ks, dengeler, False, kosulan
        tohum = a['ilk_tohum'] + e
        s, kay = denge(q, Gy, tohum, a)
        if kay['N_son'] < a['m']:
            kay['disarida'] = 'yerlesik tukendi ya da m altinda (R19-14)'
        else:
            kay['disarida'] = None
            for kol in kollar:
                r = istila(q, s, Gi[kol], tohum, R, a)
                kay[kol] = dict(seri=_seri_json(r), r_hat={str(W): r_istila(r, R, a['m'], W)
                                                          for W in (a['W'],) + tuple(a['W_betimsel'])})
        dengeler.append(_json(kay)); kosulan += 1
        yaz(cikti, parca, dict(kosul=ks, kollar=list(kollar), dengeler=dengeler))
        print(f'{ilerleme} denge {e + 1}/{E} bitti ({(time.time() - t0) / 60:.1f} dk)', flush=True)
    return ks, dengeler, True, kosulan


def ozet(dengeler, a, kollar):
    ic = [d for d in dengeler if d['disarida'] is None]
    out = dict(denge_sayisi=len(dengeler), disarida=len(dengeler) - len(ic))
    for W in (a['W'],) + tuple(a['W_betimsel']):
        w = str(W); o = {}
        for kol in kollar:
            x = [d[kol]['r_hat'][w] for d in ic]
            o[f'r_{kol}_ort'] = float(np.mean(x)) if x else float('nan')
            o[f'r_{kol}_sd'] = float(np.std(x, ddof=1)) if len(x) > 1 else float('nan')
        if 'sinanan' in kollar:
            dl = [d['sinanan']['r_hat'][w] - d['kontrol']['r_hat'][w] for d in ic]
            ga = bootstrap_ga(dl, a['bootstrap'], a['bootstrap_tohum'])
            o.update(Delta_ort=float(np.mean(dl)) if dl else float('nan'), Delta_GA90=ga,
                     GA90_genislik=float(ga[1] - ga[0]),
                     ayirt_edildi=bool(np.isfinite(ga[0]) and (ga[0] > 0 or ga[1] < 0)))
        out[f'W{w}'] = o
    return out


def ozet_denetimi(kucuk, izin):
    oz = kod_ozeti(); fark = {f: oz.get(f) for f, h in BEKLENEN_OZET.items() if oz.get(f) != h}
    if fark and not (kucuk or izin):
        raise SystemExit(f'kod özeti KOD_LISTESI.md ile aynı değil: {fark} (--izin_farkli_ozet ile geçilebilir)')
    return oz


# ------------------------------------------------------------------ hız ve süre kestirimi
def lambda_kumesi(T7, T4):
    """§24.49 D1 (E = 48 ile kestirim) ve D2: 7 λ → 4 λ → {1/256, 4} (gerekirse parça parça)."""
    if T7 <= SAAT_BUTCESI:
        return list(LAMBDALAR), False
    if T4 <= SAAT_BUTCESI:
        return list(GERI_CEKILME), False
    return list(KILITLI_LAMBDALAR), True


def hiz(a, girdi, kucuk, lam=4.0, tekrar=3):
    """Adım hızı ölçümü ve toplam T2 süresi kestirimi, E = 48 (§24.49 D1–D2). Sonuç sayısı değildir; ortam hızı."""
    q = params(lam, kucuk)
    if girdi:
        gen, _ = genomlar(girdi, lam)
    else:
        D = dc.duzen(q); T = dc.taban_genom(q, D); gen = {'belleksiz': T, 'bellekli': T}
    F = fonksiyonlar(q, a['goz'])
    s = oe.init_state(q, a['ilk_tohum'], G_init=np.repeat(gen['belleksiz'][None], a['n0'], 0),
                      pos_init=oe.test_pos(q, a['ilk_tohum'], a['n0']), src_init=oe.test_src(q))
    s, _ = F['tek'](s); jax.block_until_ready(s)
    t = time.time()
    for _ in range(tekrar):
        s, _ = F['tek'](s)
    jax.block_until_ready(s); td = (time.time() - t) / tekrar
    istila(q, s, gen['bellekli'], a['ilk_tohum'], a['R'], dict(a, istila_adim=a['goz']))   # derleme
    t = time.time(); istila(q, s, gen['bellekli'], a['ilk_tohum'], a['R'], dict(a, istila_adim=a['goz'] * tekrar))
    tf = (time.time() - t) / tekrar
    dn = a['denge_adim'] / a['goz'] * td; kol = a['istila_adim'] / a['goz'] * tf
    E = a['E']

    def ana(nl): return nl * len(YERLESIKLER) * E * (dn + 2 * kol)
    T7, T4, T2 = ana(len(LAMBDALAR)), ana(len(GERI_CEKILME)), ana(len(KILITLI_LAMBDALAR))
    kume, parca = lambda_kumesi(T7, T4)
    dv = jax.devices()[0]
    print(f'jax {jax.__version__}, aygıt {getattr(dv, "device_kind", dv)} ({dv.platform}), kod {kod_ozeti()}', flush=True)
    print(f'denge: {a["goz"]} adım {td:.3f} s -> denge başına {dn / 60:.1f} dk; istila (R = {a["R"]}, vmap): '
          f'{a["goz"]} adım {tf:.3f} s -> kol başına {kol / 60:.1f} dk', flush=True)
    print(f'E = {E}: 7 λ {T7 / 3600:.2f} saat; 4 λ {T4 / 3600:.2f} saat; 2 λ {T2 / 3600:.2f} saat', flush=True)
    print(f'§24.49 D1–D2 önerisi: λ = {[f"{x:g}" for x in kume]}' + (' (12 saati aşıyor: --en_cok_denge ile parça parça)'
          if parca else '') + '. Kural yalnızca L4 ölçümüyle geçerlidir; karar koşudan önce yeni bölüme yazılır.', flush=True)
    return dict(denge_s=dn, kol_s=kol, T7_s=T7, T4_s=T4, T2_s=T2, kume=kume, parca=parca)


# ------------------------------------------------------------------ çalıştırıcı
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--asama', choices=['kos'])
    ap.add_argument('--girdi', help="A0B0 klasörü (df_lam<λ>.json)")
    ap.add_argument('--cikti', default='sonuc_T2')
    ap.add_argument('--lambdalar', default=None, help='virgüllü; varsayılan yedi λ (--hiz önerisine göre verilir)')
    ap.add_argument('--yerlesikler', default=','.join(YERLESIKLER))
    ap.add_argument('--E', type=int, default=None, help='yalnızca --kucuk ile; ana koşuda 48 sabit (§24.49 D3)')
    ap.add_argument('--R', type=int, default=None, help='yalnızca --kucuk ile; ana koşuda 8 sabit (§24.49 D5)')
    ap.add_argument('--en_cok_denge', type=int, default=None, help='bu çağrıda en çok kaç yeni denge (parça parça)')
    ap.add_argument('--kucuk', action='store_true')
    ap.add_argument('--hiz', action='store_true')
    ap.add_argument('--izin_farkli_ozet', action='store_true')
    g = ap.parse_args(argv)
    a = dict(AYAR)
    if g.kucuk:
        a.update(KUCUK)
    for ad, deger, sabit in (('E', g.E, E_SABIT), ('R', g.R, R_SABIT)):
        if deger is not None:
            if not g.kucuk and deger != sabit:
                ap.error(f'--{ad} {deger}: ana koşuda {ad} = {sabit} kilitli (§24.49); yalnızca --kucuk ile değişir')
            a[ad] = deger
    oz = ozet_denetimi(g.kucuk, g.izin_farkli_ozet)
    if g.hiz:
        return hiz(a, g.girdi, g.kucuk)
    if not g.asama or not g.girdi:
        ap.error('--asama kos ve --girdi gerekli (ya da --hiz)')
    yerl = g.yerlesikler.split(',')
    lams = [float(x) for x in g.lambdalar.split(',')] if g.lambdalar else list(LAMBDALAR)
    E, R, kollar = a['E'], a['R'], ('kontrol', 'sinanan')
    butce = g.en_cok_denge
    print(f'jax {jax.__version__}, aygıt {jax.devices()[0].platform}, kod {oz}', flush=True)
    for lam in lams:
        gen, gir = genomlar(g.girdi, lam)
        for y in yerl:
            ad = f'istila_lam{lam:g}_{y}'
            if var(g.cikti, ad):
                continue
            if butce is not None and butce <= 0:
                print('denge bütçesi doldu; kayıt noktasından sürdürülecek', flush=True); return
            ks = kosul(g.asama, lam, y, [a['ilk_tohum'] + e for e in range(E)], R, a['m'], a['W'], E, gir, a, g.kucuk)
            ks, dl, bitti, n = hucre(lam, y, gen, ks, a, kollar, g.kucuk, g.cikti, ad, butce, ilerleme=f'[λ {lam:g} {y}]')
            if butce is not None:
                butce -= n
            if not bitti:
                print(f'[λ {lam:g} {y}] denge bütçesi doldu; kayıt noktası: {ad}.parca.json', flush=True); return
            yaz(g.cikti, ad, dict(kosul=ks, kollar=list(kollar), dengeler=dl, ozet=ozet(dl, a, kollar)))
            os.remove(os.path.join(g.cikti, ad + '.parca.json'))
            print(f'[λ {lam:g} {y}] yazıldı: {ad}.json', flush=True)
    print('bitti', flush=True)


if __name__ == '__main__':
    main()
