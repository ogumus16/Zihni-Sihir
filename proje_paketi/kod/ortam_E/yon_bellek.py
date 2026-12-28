"""
Ö6 – 1b-bellek, yön ↔ bellek sınaması (§24.126, Ek ve Ek 2; kod kaydı §24.129). Sürüm 2, 28 Aralık 2026. Betimsel tanı; birincil veri üretmez.
Sürüm 2 (§24.126 Ek 2; D-029 m. 2.3 ve Ek m. 2): tipik h altı seçim tohumuyla; Hg'ye iki okunma şartı (`hg_sartlari`). Sürüm 1 (`0751c1a14a0062c7`) koşulmadı.
Soru: T1'de bölünen hücrenin iç durumu, tek adımlık geçmişi ve yönü birlikte silinmişti; düşüşün ne kadarı hangisinden?
o6_jax_e.py sürüm 12'yi ve o6_degerC.py sürüm 6'yı DEĞİŞTİRMEDEN kullanır: betik motorun `step`'ini çağırır, bölüneni adımın çıktısından
bulur (canlı ve eski E + dE_prev > e_rep), sonra kipi uygular.

Kipler (bölünmede kalan hücreye; 'yok' dışında hepsi uyuyanı uyandırır):
  yok : müdahale yok (motorun 'yok'u; denetim 1 ve 4)      U : yalnızca uyandırma        Y : + yön rastgele (motorun T1 anahtarı)
  H   : + h = 0        G : + gp, dE_prev = 0                T : H + G + Y (motorun 'hep'i)
  Hs  : + h = H* (genomun uyanıkken tipik h'si)             Hg: + h = genomun "git" durumundaki tipik h'si
Kip derleme sabiti değil veridir: bütün kipler aynı derlenmiş işlevde koşar.

Adımlar
  --asama kos : λ başına önce tipik h (seçim tohumları 777–779 ve 9401–9403, U kipi, 500.–3000. adım; tipik_lam<λ>.json), sonra 8 kol × 2 genom × 12 BAG
                tohumu (yb_lam<λ>.json) ve denetim 2–4. Ekrana sonuç sayısı yazılmaz. Biten λ atlanır. En çok 2 parça, 3 birim.
  --asama oku : denetim 1 (T1 kayıtlarına karşı) ve 2–4, sonra §24.126 D, Ek ve Ek 2'nin okuma tablosu.
  --kucuk     : küçük gölet, kısa koşu (sınama; veri değildir).
Çıkış kodu: 0 bitti; 2 DUR (bütünlük; hiçbir pay okunmaz); 3 bütçe sınırı (eksik λ "bütçe sınırı" diye yazılır).
"""
import argparse, glob, json, os, sys, time
from fractions import Fraction
import numpy as np
import kapi_J4 as KJ
import kapi_okuma as KO
import olcum_A0B0_T4 as OL                                                # yalnızca okuma kuralı (§24.64 F): lam_oku, karar
from kapi_J4 import Dur, ozet, simdi, yukle, zorunlu

SURUM = 2
BEKLENEN = {'o6_jax_e.py': '4181744559f3414d', 'o6_degerC.py': '3e72c2be3898b961', 'o6_kademe1.py': '1cbec5d3da7f0aa3',
            'kunye_ortak.py': '5772753bcb2cde50', 'kapi_J4.py': '2901e4bf64862a26', 'kapi_okuma.py': 'ff03e6e1bcba366e',
            'olcum_A0B0_T4.py': 'ce610a4905b0f14e'}                       # KOD_LISTESI.md
LAMBDALAR = (1 / 1024, 1 / 256, 1 / 64, 1 / 16, 1 / 4, 1.0, 4.0)
KILITLI = (1 / 256, 4.0)                                                  # yalnızca ayrıca anılır
GENOM = {'bellekli': 'G_bellekli_genom', 'belleksiz': 'G_belleksiz_genom'}
OLCU = {'bellekli': 'G_bellekli', 'belleksiz': 'G_belleksiz'}
#        uyandır, h değişir, geçmiş silinir, yön yenilenir
KIPLER = {'yok': (0, 0, 0, 0), 'U': (1, 0, 0, 0), 'Y': (1, 0, 0, 1), 'H': (1, 1, 0, 0), 'G': (1, 0, 1, 0), 'T': (1, 1, 1, 1),
          'Hs': (1, 1, 0, 0), 'Hg': (1, 1, 0, 0)}
PAYLAR = ('Y', 'H', 'G', 'Hs', 'Hg')
KUCUK_ESIK, COGU_ESIK = 0.25, 0.5                                         # §24.126 D
KARAR_UYUM, EN_AZ_GIT = 0.90, 1000                                        # §24.126 Ek
HG_U_FARK, HG_H_PAY = Fraction(10, 100), Fraction(5, 100)                    # §24.126 Ek 2: Hg okunur ⇔ U − Hg ≥ 0,10; 2b ⇔ Hg − H ≤ 0,05 (ilk adımdaki "kal" payları)
SECIM_TOHUM = (777, 778, 779, 9401, 9402, 9403)                           # tipik h (§24.126 Ek 2); BAG tohumlarıyla (780–791) kesişmez
PENCERE = (500, 3000)                                                     # tipik h'nin adımları (ikisi dahil; ilk adım 1)
T90 = OL.T90                                                              # t(0,95; 11)
KART, DET_BAYRAK = 'Tesla T4', '--xla_gpu_deterministic_ops=true'
BIRIM_SAAT, BIRIM_SINIRI, EN_COK_PARCA = 1.32, 3.0, 2                     # §24.126 F
ORTAM_ESIT = ('kart', 'platform', 'jax', 'jaxlib', 'cuda_eklentisi', 'xla_flags', 'matmul_hassasiyeti')   # iki parçada aynı olmalı; NumPy, Python kayda geçer
ZORUNLU_YB = ('kollar', 'tipik', 'denetim', 'kunye', 'lam', 'lam_dizge', 'girdi_ozet')
ZORUNLU_KOL = ('G', 'bolunme', 'sayac', 'uyuyan', 'sonraki_uyanik', 'sonraki_kal')
ZORUNLU_T1 = ('yok', 'hep', 'kunye', 'lam', 'lam_dizge', 'girdi_ozet')
_BURA = os.path.dirname(os.path.abspath(__file__))


def et(lam):
    return f'lam{lam:g}'


def satir(m):
    print(m, flush=True)


def eslem(x):
    es = [L for L in LAMBDALAR if abs(x - L) / L <= 1e-5]
    if len(es) != 1:
        raise Dur(f'λ {x!r}: {len(es)} kanonik eşleşme')
    return es[0]


def ayni_ortam(x, y):
    return all(x.get(k) == y.get(k) for k in ORTAM_ESIT)


def yaz(yol, d):
    with open(yol + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(d, f, ensure_ascii=False)
    os.replace(yol + '.tmp', yol)


def df_dosyalari(girdi):
    out = {eslem(float(os.path.basename(f)[6:-5])): f for f in sorted(glob.glob(os.path.join(girdi or '', 'df_lam*.json')))}
    if not out:
        raise Dur(f'girdi klasöründe df_lam*.json yok: {girdi!r}')
    return out


# ------------------------------------------------------------------ ölçüm işlevi
def islev(oe, q, adim, iz=False):
    """Derlenmiş işlev f(durumlar, kipler). Kip: dict(uyandir, hdeg, h, gec, yon), hepsi veri. iz=True: adım başına (z, yuvarlanma çıkışı,
    uyanık) döner (yalnızca tipik h). z = (girdiler, güncellenmiş h): motorun o adımda karar verdiği vektör (`z_prev`)."""
    import jax, jax.numpy as jnp
    eng = oe.cached_engine(q, no_repro=True); lay, _ = oe.layout(q['H']); M = q['nmax']
    wa = lay['W_out'][0]; nz = oe.I_IN + q['H']; ba = lay['b_out'][0]

    def tek(s0, k):
        def bir(c, _):
            s, onceki = c
            y, o = eng['step'](s, None)
            uy = s['alive'] & ~y['asleep']                                  # bu adımda karar veren (uyanık) birey
            out0 = jnp.einsum('nj,nj->n', y['G'][:, wa:wa + nz], y['z_prev']) + y['G'][:, ba]   # > 0: "kal"
            bol = y['alive'] & (s['E'] + y['dE_prev'] > q['e_rep'])
            sayi = jnp.stack([bol.sum(), (bol & y['asleep']).sum(), (onceki & uy).sum(), (onceki & uy & (out0 > 0)).sum()])
            m = lambda ad: bol & k[ad]
            yon = jax.random.randint(jax.random.fold_in(jax.random.split(s['key'], 16)[12], 202), (M,), 0, 6)
            y2 = dict(y, asleep=y['asleep'] & ~m('uyandir'), wake_t=jnp.where(m('uyandir'), 0, y['wake_t']),
                      h=jnp.where(m('hdeg')[:, None], k['h'][None], y['h']), gp=jnp.where(m('gec'), 0.0, y['gp']),
                      dE_prev=jnp.where(m('gec'), 0.0, y['dE_prev']), head=jnp.where(m('yon'), yon, y['head']))
            return (y2, bol), ((o, sayi) if not iz else (y['z_prev'], out0, uy))
        (s, _), cik = jax.lax.scan(bir, (s0, jnp.zeros(M, bool)), None, length=adim)
        if iz:
            return cik
        return cik[0], s['E'], s['alive'], s['shed'], s['births'], cik[1].sum(0)
    return jax.jit(jax.vmap(tek, in_axes=(0, None)))


def kip_verisi(H, ad, h=None):
    import jax.numpy as jnp
    u, hd, g, y = (bool(x) for x in KIPLER[ad])
    return dict(uyandir=jnp.asarray(u), hdeg=jnp.asarray(hd), gec=jnp.asarray(g), yon=jnp.asarray(y),
                h=jnp.zeros(H, jnp.float32) if h is None else jnp.asarray(h, jnp.float32))


def durumlar(oe, dc, q, G, tohumlar):
    """dc.kazanclar'ın başlangıcı: karışık konum, kaynak göletin ortasında."""
    return oe.stack_states([oe.init_state(q, t, G_init=np.repeat(np.asarray(G, np.float32)[None], dc.N_KLON, 0),
                                          pos_init=oe.test_pos(q, t, dc.N_KLON), src_init=oe.test_src(q)) for t in tohumlar])


def olc_kol(oe, dc, q, f, G, kip):
    """12 BAG tohumu, dc.kazanclar'ın düzeniyle (TOPLU'luk gruplar, son grup son tohumla doldurulur). Döner: ZORUNLU_KOL."""
    tl = list(dc.BAG_TOHUM); b = min(dc.TOPLU, len(tl)); out = {k: [] for k in ZORUNLU_KOL}
    for i in range(0, len(tl), b):
        p = tl[i:i + b]; n = len(p)
        o, E, al, sh, br, sy = (np.asarray(x) for x in f(durumlar(oe, dc, q, G, p + [p[-1]] * (b - n)), kip))
        for j in range(n):
            out['G'].append(float(oe.test_degeri(q, o[j], E[j], al[j], float(sh[j]), dc.N_KLON, dc.TAM)['G']))
            for ad, v in zip(('bolunme', 'uyuyan', 'sonraki_uyanik', 'sonraki_kal'), sy[j]):
                out[ad].append(int(v))
            out['sayac'].append(int(br[j]))
    return out


# ------------------------------------------------------------------ tipik h (§24.126 A ve Ek)
def tipik_hesap(z, out0, uy, G, H, I, lay, en_az=EN_AZ_GIT):
    """z (…, I + H), out0, uy: bütün birey-adımlar. Döner: H* ve Hg ile okunma şartları. "Kal": yuvarlanma çıkışı > 0.
    H* şartı: h yerine H* konunca karar uyanık birey-adımların ≥ %90'ında aynı. Hg şartı: ≥ 1000 "git" birey-adımı ve ortancanın kararı
    "git"; ortanca durum = "git" birey-adımlarının girdi ve h ortancası, birim birim. Hg'nin bütün uyanık birey-adımlardaki "git" payı betimsel."""
    z = np.asarray(z).reshape(-1, I + H); m = np.asarray(uy).reshape(-1); o = np.asarray(out0).reshape(-1)[m]; z = z[m]; G = np.asarray(G, np.float64)
    a = lay['W_out'][0]; W = G[a:a + I + H]; b = G[lay['b_out'][0]]; dis = z[:, :I].astype(np.float64) @ W[:I] + b
    git = o <= 0; n = int(m.sum())
    if n == 0:
        raise Dur('tipik h: uyanık birey-adım yok')
    hs = np.median(z[:, I:], 0).astype(np.float32); uyum = float(((dis + hs.astype(np.float64) @ W[I:] > 0) == ~git).mean())
    r = dict(uyanik=n, kal_payi=float((~git).mean()), Hs=hs.tolist(), Hs_uyum=uyum, Hs_okunur=bool(uyum >= KARAR_UYUM),
             git_sayisi=int(git.sum()), Hg=None, Hg_karar=None, Hg_git_payi=None, Hg_okunur=False)
    if git.any():
        zg = np.median(z[git], 0); hg = zg[I:].astype(np.float32); k = float(zg[:I].astype(np.float64) @ W[:I] + b + hg.astype(np.float64) @ W[I:])
        r.update(Hg=hg.tolist(), Hg_karar=k, Hg_git_payi=float((dis + hg.astype(np.float64) @ W[I:] <= 0).mean()),
                 Hg_okunur=bool(r['git_sayisi'] >= en_az and k <= 0))
    return r


def tipik_olc(oe, dc, q, genom, pencere):
    f = islev(oe, q, dc.TAM, iz=True); H = q['H']; lay, _ = oe.layout(H); r = {}
    for aile, G in genom.items():
        z, o, uy = (np.asarray(x)[:, pencere[0] - 1:pencere[1]] for x in f(durumlar(oe, dc, q, G, SECIM_TOHUM), kip_verisi(H, 'U')))
        if aile == 'belleksiz':                                           # tanım: h hep 0, iki vektör de 0 (§24.126 Ek)
            if np.any(z[..., oe.I_IN:] != 0):
                raise Dur('belleksiz genomda h ≠ 0')
            r[aile] = dict(Hs=[0.0] * H, Hg=[0.0] * H)
        else:
            r[aile] = tipik_hesap(z, o, uy, G, H, oe.I_IN, lay)
    return r


# ------------------------------------------------------------------ denetimler 2–4 (§24.126 C, Ek)
def denetim_ic(kollar):
    """Döner: hata listesi. 2: belleksizde U = H = G = Hs = Hg ve T = Y (G, bölünme); 3: bulunan bölünme = motorun sayacı; 4: 'U'da bölünürken
    uyuyan 0 olan tohumda U = 'yok'."""
    h = []; bz = kollar['belleksiz']
    esit = lambda a, b: a['G'] == b['G'] and a['bolunme'] == b['bolunme']
    for k in ('H', 'G', 'Hs', 'Hg'):
        if not esit(bz[k], bz['U']):
            h.append(f'denetim 2: belleksiz {k} ≠ U')
    if not esit(bz['T'], bz['Y']):
        h.append('denetim 2: belleksiz T ≠ Y')
    for aile, kl in kollar.items():
        for k, v in kl.items():
            if v is not None and v['bolunme'] != v['sayac']:
                h.append(f'denetim 3: {aile} {k} bölünme sayısı motorun sayacından farklı')
        for i, n in enumerate(kl['U']['uyuyan']):
            if n == 0 and (kl['U']['G'][i] != kl['yok']['G'][i] or kl['U']['bolunme'][i] != kl['yok']['bolunme'][i]):
                h.append(f"denetim 4: {aile} tohum {i}: uyuyan 0 ama U ≠ 'yok'")
    return h


# ------------------------------------------------------------------ oturum ve bütçe
def oturum_denetimi(j0_yolu, jkok, eklenti, jax_simdi, oturum, kucuk=False):
    """Bu oturumda J0'la geçmiş bir J1 ve eklenti kaydı (§24.126 F; ayrı J izi gerekmez). Döner: künyeye girecek kayıt."""
    for x, ad in ((j0_yolu, '--j0'), (jkok, '--jkok'), (eklenti, '--eklenti')):
        if not x:
            raise Dur(f'{ad} gerekli')
    j0 = KJ.j0_oku(j0_yolu)
    if j0['X'] != jax_simdi:
        raise Dur(f"J0'ın X'i {j0['X']!r}, bu oturumun jax'ı {jax_simdi!r}")
    if not oturum:
        raise Dur('oturum kimliği okunamadı')
    j1 = []
    for f in sorted(glob.glob(os.path.join(jkok, j0['klasor'], 'j1_*.json'))):
        d = yukle(f)
        if d.get('oturum') == oturum:
            j1.append((f, d))
    if not j1 or j1[-1][1].get('gecti') is not True or j1[-1][1].get('j0_kimligi') != j0['kimlik']:
        raise Dur(f'bu oturumda ({oturum}) bu J0 ile geçmiş J1 kaydı yok (son kayıt sayılır)')
    try:
        ek = KO.eklenti_kaydi(eklenti, oturum, simdi(), j0, kucuk)
    except KO.Dur as e:
        raise Dur(str(e))
    return dict(oturum=oturum, j0=j0, j1=dict(dosya=os.path.basename(j1[-1][0]), ozet=ozet(j1[-1][0])), eklenti=ek)


def birim(liste):
    return sum(float(x['sure_s']) for x in liste) / 3600 * BIRIM_SAAT


class Parca:
    """parcalar_yb.json: her başlatma bir parça; süre her λ'dan ve tipik hesaptan sonra yazılır."""

    def __init__(self, cikti):
        self.yol = os.path.join(cikti, 'parcalar_yb.json'); self.liste = yukle(self.yol) if os.path.exists(self.yol) else []
        if len(self.liste) >= EN_COK_PARCA or birim(self.liste) >= BIRIM_SINIRI:
            raise Butce(f'{len(self.liste)} parça, ~{birim(self.liste):.2f} birim')
        self.t0 = time.time(); self.liste.append(dict(baslama_utc=simdi(), son_utc=simdi(), sure_s=0.0)); yaz(self.yol, self.liste)

    def isle(self):
        self.liste[-1].update(son_utc=simdi(), sure_s=time.time() - self.t0); yaz(self.yol, self.liste)
        return birim(self.liste)


class Butce(Exception):
    pass


# ------------------------------------------------------------------ kos
def motor(kucuk):
    fark = {f: ozet(os.path.join(_BURA, f)) for f, h in BEKLENEN.items() if ozet(os.path.join(_BURA, f)) != h}
    if fark:
        raise Dur(f'kod özeti KOD_LISTESI.md ile aynı değil: {fark}')
    import o6_jax_e as oe, o6_degerC as dc
    if dc.LAMBDALAR != LAMBDALAR:
        raise Dur('o6_degerC.LAMBDALAR beklenen yedi λ değil')
    if kucuk:
        dc.KISA, dc.TAM, dc.N_KLON = 60, 120, 30                          # tani_T1 --kucuk ile aynı
    return oe, dc


def ayar(dc, lam, kucuk):
    """tani_T1.ayar'ın 'yok' kipi; ölçüm düzeni dc.kazanclar'ınki."""
    return dict(dc.params(lam, kucuk), ic_gurultu=None, yavru_durum=None, say_duzelt=False, benzetim_sifirla=None, nmax=dc.NMAX_TEST, condition='0')


def kos(a, argv):
    oe, dc = motor(a.kucuk)
    import kunye_ortak as ko
    o = ko.ortam(); h = []
    if not a.kucuk:
        if o['platform'] != 'gpu' or o['kart'] != KART:
            h.append(f"kart {o['kart']!r} / {o['platform']!r}")
        if DET_BAYRAK not in str(o['xla_flags']).split():
            h.append(f"XLA_FLAGS {o['xla_flags']!r}")
    if h:
        raise Dur('ortam: ' + '; '.join(h))
    ot = None if a.kucuk and not a.jkok else oturum_denetimi(a.j0, a.jkok, a.eklenti, o['jax'], KJ.oturum_kimligi(), a.kucuk)
    dosya = df_dosyalari(a.girdi)
    if not a.kucuk and sorted(dosya) != sorted(LAMBDALAR):
        raise Dur(f'girdide yedi λ yok: {[et(x) for x in sorted(dosya)]}')
    kunye = dict(tani='yon_bellek', surum=SURUM, ortam=o, kod={f: ozet(os.path.join(_BURA, f)) for f in BEKLENEN} | {'yon_bellek.py': ozet(os.path.abspath(__file__))},
                 oturum=ot, argv=list(argv), kucuk=bool(a.kucuk), TAM=dc.TAM, N_KLON=dc.N_KLON, TOPLU=dc.TOPLU, tohumlar=list(dc.BAG_TOHUM),
                 secim_tohumlari=list(SECIM_TOHUM), baslama_utc=simdi())
    os.makedirs(a.cikti, exist_ok=True)
    hedef = lambda L, on='yb': os.path.join(a.cikti, f'{on}_{et(L)}.json')
    for L in sorted(dosya):                                               # biten λ'nın denetimi de geçmiş olmalı (yinelemede atlanmaz)
        if os.path.exists(hedef(L)):
            d = yukle(hedef(L)); zorunlu(d, ZORUNLU_YB, os.path.basename(hedef(L)))
            if d['denetim']:
                raise Dur(f"{et(L)} önceki çağrıda denetimden geçmedi: {d['denetim']}; yineleme yeni klasörde, en çok bir kez")
            if d['kunye']['kod'] != kunye['kod'] or not ayni_ortam(d['kunye']['ortam'], o) or d['kunye']['kucuk'] != kunye['kucuk']:
                raise Dur(f'{et(L)} başka kod ya da ortamla ölçülmüş; aynı klasörde sürdürülmez')
    kalan = [L for L in sorted(dosya) if not os.path.exists(hedef(L))]
    if not kalan:
        satir('bütün λ var; bitti'); return 0
    satir(f"jax {o['jax']}, kart {o['kart']} ({o['platform']}), XLA_FLAGS '{o['xla_flags']}', kod {kunye['kod']}")
    parca = Parca(a.cikti); pencere = PENCERE if not a.kucuk else (20, 120)
    for L in kalan:
        if birim(parca.liste) >= BIRIM_SINIRI:
            raise Butce(f'~{birim(parca.liste):.2f} birim; kalan {[et(x) for x in kalan if not os.path.exists(hedef(x))]}')
        dizge = os.path.basename(dosya[L])[6:-5]; q = ayar(dc, float(dizge), a.kucuk); d = yukle(dosya[L])   # λ değeri T1 ile aynı (dosya adı)
        zorunlu(d, tuple(GENOM.values()), os.path.basename(dosya[L])); gen = {k: np.asarray(d[v], np.float32) for k, v in GENOM.items()}; del d
        go = ozet(dosya[L]); tp = hedef(L, 'tipik')
        if os.path.exists(tp):
            t = yukle(tp)
            if t['kod'] != kunye['kod'] or t['girdi_ozet'] != go or not ayni_ortam(t['ortam'], o):
                raise Dur(f'{os.path.basename(tp)} başka kod, girdi ya da ortamla yazılmış')
        else:
            t = dict(tipik=tipik_olc(oe, dc, q, gen, pencere), pencere=list(pencere), kod=kunye['kod'], ortam=o, girdi_ozet=go, utc=simdi())
            yaz(tp, t); parca.isle()
        satir(f'[{et(L)}] tipik h yazıldı')
        f = islev(oe, q, dc.TAM); kollar = {}
        for aile, G in gen.items():
            kollar[aile] = {}
            for kip in KIPLER:
                hv = t['tipik'][aile].get(kip) if kip in ('Hs', 'Hg') else None
                kollar[aile][kip] = None if kip == 'Hg' and hv is None else olc_kol(oe, dc, q, f, G, kip_verisi(q['H'], kip, hv))
        hata = denetim_ic(kollar)
        yaz(hedef(L), dict(kollar=kollar, tipik=t['tipik'], tipik_ozet=ozet(tp), denetim=hata, kunye=kunye, lam=L, lam_dizge=dizge, girdi_ozet=go, bitis_utc=simdi()))
        b = parca.isle()
        if hata:
            raise Dur(f'[{et(L)}] ' + '; '.join(hata))
        satir(f'[{et(L)}] bitti, denetim 2–4 geçti (toplam ~{b:.2f} birim)')
    satir('bitti')
    return 0


# ------------------------------------------------------------------ okuma (§24.126 B, D ve Ek)
def jack(stat, diziler):
    """Eşleşmiş jackknife-t, %90 (tani_T1._jack ile aynı; sınanır)."""
    X = {k: np.asarray(v, float) for k, v in diziler.items()}; n = len(next(iter(X.values())))
    D = stat({k: v.mean() for k, v in X.items()})
    Dj = np.array([stat({k: v[r].mean() for k, v in X.items()}) for r in ~np.eye(n, dtype=bool)])
    if not np.isfinite(D) or not np.all(np.isfinite(Dj)):
        return dict(d=float(D), GA90=[float('nan')] * 2)
    se = float(np.sqrt((n - 1) / n * ((Dj - Dj.mean()) ** 2).sum()))
    return dict(d=float(D), GA90=[float(D - T90 * se), float(D + T90 * se)])


def buyukluk(ga):
    """'cogu' (alt uç > 0,5), 'kucuk' (üst uç < 0,25), 'ara'."""
    return 'ara' if not np.all(np.isfinite(ga)) else 'cogu' if ga[0] > COGU_ESIK else 'kucuk' if ga[1] < KUCUK_ESIK else 'ara'


CUMLE = {'1': "T1'in düşüşü belleğe yazılamaz; çoğu yönün yenilenmesinden",
         '2a': 'Düşüş "kal" kararının silinmesinden. Tipik bir "kal" değeri yeterli, bireye özgü ayrıntı gerekmiyor. T1 bir bellek içeriğinin kaybını gösterir',
         '2b': "Düşüşün çoğu h = 0'ın alışılmadık olmasından. T1 bellek içeriğinin kaybını göstermez",
         '2c': 'Sabit bir "kal" değeri yeterli; içerik kaybı ile alışılmadık durum ayrılamadı',
         '3': "Tipik değer de kurtarmıyor: düşüşün çoğu, o bireyin o andaki h'sinin yitirilmesinden",
         '4': "Düşüşün çoğu h'den; bilgi ile alışılmadık durum ayrılamadı",
         '5': 'Düşüşün çoğu tek adımlık geçmişten',
         '6': 'Karışık; paylar yazılır, neden adlandırılmaz'}


def kal_payi(v):
    """Bölünmeden sonraki ilk adımda "kal" payı, tohumlar toplanarak; tam kesir (sınır değerinde yuvarlama olmasın). Uyanık yoksa None."""
    n = 0 if v is None else sum(v['sonraki_uyanik'])
    return Fraction(sum(v['sonraki_kal']), n) if n else None


def hg_sartlari(bl, tipik_okunur):
    """§24.126 Ek 2 (D-029 m. 2.3). bl: bellekli genomun kolları. okunur: tipik h'nin iki şartı (Ek) ve ilk adımda "kal" payı U'nunkinden en az
    0,10 düşük; tutmazsa Hg okunmaz (2c). iki_b: ayrıca Hg'nin "kal" payı H'ninkini en çok 0,05 aşıyor; tutmazsa 2b yerine 2c.
    Payı hesaplanamayan kip şartı sağlamaz."""
    u, h, g = (kal_payi(bl.get(k)) for k in ('U', 'H', 'Hg'))
    mudahale = None not in (u, g) and u - g >= HG_U_FARK; silme = None not in (h, g) and g - h <= HG_H_PAY
    return dict(kal={k: None if x is None else float(x) for k, x in (('U', u), ('H', h), ('Hg', g))}, tipik_okunur=bool(tipik_okunur),
                mudahale=bool(mudahale), silme=bool(silme), okunur=bool(tipik_okunur and mudahale), iki_b=bool(tipik_okunur and mudahale and silme))


def satirlar(b, hs_okunur, hg_okunur, iki_b):
    """b: {kip: büyüklük}; hg_okunur, iki_b: hg_sartlari. Döner: uyan satırlar, sırayla (ilki geçerli)."""
    out = []; hs = b.get('Hs') if hs_okunur else None; hg = b.get('Hg') if hg_okunur else None
    if b['Y'] == 'cogu':
        out.append('1')
    if b['H'] == 'cogu':
        out.append({'cogu': '2a', 'kucuk': '2b' if iki_b else '2c'}.get(hg, '2c') if hs == 'kucuk' else '3' if hs == 'cogu' else '4')
    if b['G'] == 'cogu':
        out.append('5')
    return out or ['6']


def lam_oku(d):
    bl, bz, t = d['kollar']['bellekli'], d['kollar']['belleksiz'], d['tipik']['bellekli']
    dz = {k: v['G'] for k, v in bl.items() if v is not None}
    dusus = jack(lambda s: s['U'] - s['T'], dz); sart = hg_sartlari(bl, t['Hg_okunur'])
    r = dict(dusus=dusus, hg_sartlari=sart, tipik={k: v for k, v in t.items() if k not in ('Hs', 'Hg')})
    df = {k: dict(bellekli=jack(lambda s: OL.df_tanim(s['a'], s['b']), dict(a=dz[k], b=bz['U']['G'])),
                  ikisi=jack(lambda s: OL.df_tanim(s['a'], s['b']), dict(a=dz[k], b=bz[k]['G']))) for k in dz}
    top = lambda v, ad: int(sum(v[ad]))
    r.update(dF=df, sayilar={ai: {k: dict(G=float(np.mean(v['G'])), bolunme=top(v, 'bolunme'), uyuyan=top(v, 'uyuyan'),
                                         sonraki_kal=top(v, 'sonraki_kal') / max(top(v, 'sonraki_uyanik'), 1)) for k, v in kl.items() if v is not None}
                                for ai, kl in d['kollar'].items()})
    if not dusus['GA90'][0] > 0:                                          # 0'ı içeriyor (ya da düşüş yok)
        return dict(r, pay=None, satir=['tanımsız'])
    pay = {k: jack(lambda s, k=k: (s['U'] - s[k]) / (s['U'] - s['T']), dz) for k in PAYLAR if k in dz}
    for v in pay.values():
        v['buyukluk'] = buyukluk(v['GA90'])
    etk = jack(lambda s: 1 - (3 * s['U'] - s['Y'] - s['H'] - s['G']) / (s['U'] - s['T']), dz)
    return dict(r, pay=pay, etkilesim=etk, satir=satirlar({k: v['buyukluk'] for k, v in pay.items()}, t['Hs_okunur'], sart['okunur'], sart['iki_b']))


def denetim_1(dl, t1):
    """Kendi 'yok'u ↔ T1'in 'yok'u; T ↔ T1'in 'hep'i. Bayt aynı → 'birebir'; değilse §24.64 F: iki karşılaştırma da fark_yok → 'yuvarlama
    düzeyinde'; değilse Dur."""
    sinif = {'yok': [], 'hep': []}; ayni = True
    for L, d in dl.items():
        for bizim, onun in (('yok', 'yok'), ('T', 'hep')):
            A = {OLCU[k]: t1[L][onun][OLCU[k]] for k in OLCU}; B = {OLCU[k]: d['kollar'][k][bizim]['G'] for k in OLCU}
            ayni &= A == B; sinif[onun].append(OL.lam_oku(dict(A, G_ozgun=A['G_bellekli']), dict(B, G_ozgun=B['G_bellekli']))['sinif'])
    if ayni:
        return 'birebir'
    k = {ad: OL.karar(s) for ad, s in sinif.items()}
    if set(k.values()) != {'fark_yok'}:
        raise Dur(f'denetim 1: T1 kayıtlarıyla bayt aynı değil ve §24.64 F kararı {k}; hiçbir pay okunmaz')
    return 'yuvarlama düzeyinde (bayt aynı değil, §24.64 F fark_yok)'


def oku(a):
    dl = {}; t1 = {}
    for f in sorted(glob.glob(os.path.join(a.cikti, 'yb_lam*.json'))):
        d = yukle(f); zorunlu(d, ZORUNLU_YB, os.path.basename(f)); dl[eslem(d['lam'])] = d
    if not dl:
        raise Dur(f'yb_lam*.json yok: {a.cikti}')
    ilk = next(iter(dl.values()))['kunye']
    for L, d in sorted(dl.items()):
        ku = d['kunye']
        if ku['kucuk'] != bool(a.kucuk):
            raise Dur(f"{et(L)}: kucuk={ku['kucuk']}")
        if ku['kod'] != ilk['kod'] or ku['kod'].get('yon_bellek.py') != ozet(os.path.abspath(__file__)) or not ayni_ortam(ku['ortam'], ilk['ortam']):
            raise Dur(f'{et(L)}: kod ya da ortam künyesi farklı')
        for ai in GENOM:
            for k in KIPLER:
                v = d['kollar'][ai].get(k)
                if v is None and (ai, k) == ('bellekli', 'Hg') and d['tipik'][ai]['git_sayisi'] == 0:
                    continue
                if v is None or any(len(v.get(x, ())) != len(ku['tohumlar']) for x in ZORUNLU_KOL) or not np.all(np.isfinite(v['G'])):
                    raise Dur(f'{et(L)} {ai} {k}: kol eksik ya da alanı bozuk')
        h = denetim_ic(d['kollar'])
        if h or d['denetim']:
            raise Dur(f"{et(L)}: {h or d['denetim']}")
        y = os.path.join(a.t1 or '', f't1_{et(L)}.json')
        if not os.path.exists(y):
            raise Dur(f'T1 kaydı yok: {y}')
        t1[L] = yukle(y); zorunlu(t1[L], ZORUNLU_T1, os.path.basename(y))
        if t1[L]['girdi_ozet'] != d['girdi_ozet'] or t1[L]['lam_dizge'] != d['lam_dizge'] or list(t1[L]['kunye']['tohumlar']) != ku['tohumlar']:
            raise Dur(f'{et(L)}: T1 kaydının girdisi, λ dizgesi ya da tohumları farklı')
    d1 = denetim_1(dl, t1); tablo = {et(L): lam_oku(d) for L, d in sorted(dl.items())}
    eksik = [et(L) for L in LAMBDALAR if L not in dl]; sayim = {}
    for v in tablo.values():
        sayim[v['satir'][0]] = sayim.get(v['satir'][0], 0) + 1
    yaz(os.path.join(a.cikti, 'yb_okuma.json'), dict(kural='§24.126 D, Ek ve Ek 2', denetim_1=d1, tablo=tablo, eksik=eksik, sayim=sayim, cumle=CUMLE, utc=simdi(), surum=SURUM))
    satir(f"denetim 1: {d1}; denetim 2–4 geçti" + (f'; eksik λ (bütçe sınırı): {eksik}' if eksik else ''))
    g = lambda v: f"{v['d']:+.3f} [{v['GA90'][0]:+.3f}; {v['GA90'][1]:+.3f}]"
    for e, v in tablo.items():
        yildiz = '*' if e in [et(L) for L in KILITLI] else ''
        satir(f"{e}{yildiz}: satır {' (+ '.join(v['satir']) + ')' * (len(v['satir']) - 1)}: {CUMLE.get(v['satir'][0], 'düşüşün GA90 aralığı 0ı dışlamıyor; pay tanımsız')}")
        if v['pay']:
            ok = {'Hs': v['tipik']['Hs_okunur'], 'Hg': v['hg_sartlari']['okunur']}
            satir('   ' + ' | '.join(f"{k} {g(x)} {x['buyukluk']}{'' if ok.get(k, True) else ' (OKUNMAZ)'}" for k, x in v['pay'].items()) + f" | etkileşim {g(v['etkilesim'])}")
        s = v['hg_sartlari']; e_h = lambda x: 'evet' if x else 'hayır'
        satir(f"   Hg şartları: tipik h {e_h(s['tipik_okunur'])}, U − Hg ≥ 0,10 {e_h(s['mudahale'])}, Hg − H ≤ 0,05 {e_h(s['silme'])} → okunur {e_h(s['okunur'])}, 2b yazılabilir {e_h(s['iki_b'])}")
        satir('   bölünmeden sonraki adımda "kal" payı: ' + ', '.join(f"{k} {x['sonraki_kal']:.3f}" for k, x in v['sayilar']['bellekli'].items()))
    satir(f'satır başına λ sayısı: {sayim}; λ\'lar arasında ortak karar türetilmez')
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--asama', required=True, choices=['kos', 'oku'])
    ap.add_argument('--cikti', required=True)
    ap.add_argument('--girdi', help='kos: A0B0 klasörü (df_lam*.json)')
    ap.add_argument('--t1', help='oku: T1 klasörü (t1_lam*.json)')
    ap.add_argument('--j0'); ap.add_argument('--jkok'); ap.add_argument('--eklenti', help='eklenti_*.json klasörü')
    ap.add_argument('--kucuk', action='store_true')
    a = ap.parse_args(argv)
    try:
        return kos(a, sys.argv if argv is None else argv) if a.asama == 'kos' else oku(a)
    except Dur as e:
        satir(f'DUR: {e}'); return 2
    except Butce as e:
        satir(f'BÜTÇE SINIRI (§24.126 F: {BIRIM_SINIRI:g} birim, {EN_COK_PARCA} parça): {e}'); return 3


if __name__ == '__main__':
    sys.exit(main())
