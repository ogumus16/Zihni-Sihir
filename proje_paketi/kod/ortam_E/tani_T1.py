"""
Ö6 – 1b-bellek, tanı T1: bölünme benzetiminde kalan hücrenin sıfırlanması (§24.35 T1; tasarım §24.46 D; denetim §24.69 B1;
kayıt §24.79). Sürüm 1, 14 Aralık 2026. Birincil veri üretmez (tanı; betimsel). o6_jax_e.py sürüm 11'i ve o6_degerC.py
sürüm 6'yı DEĞİŞTİRMEDEN kullanır.

Ölçüm (--asama olc)
  * Her λ'da df_lam<λ>.json'dan yalnızca üç genom (G_bellekli_genom, G_belleksiz_genom, G_ozgun_bellekli_genom) okunur.
  * Standart sınama: o6_degerC.tam_kazanc (BAG_TOHUM 780–791, TAM = 3000 adım, N_KLON = 100, üreme yok, bölünme benzetimi
    açık; params_1b). Motor bayrakları: ic_gurultu None, yavru_durum None, say_duzelt kapalı; benzetim_sifirla üç kipte:
      'yok'  (None; sürüm 10 ile birebir olmalı: A0B0 T4 ölçümüyle denetim, --referans),
      'hep'  (§24.35'in T1'i), 'yari' (½ olasılıkla; R19-6).
  * Her λ ayrı dosyaya yazılır (t1_lam<λ>.json); var olan λ atlanır (kayıt noktası). Ekrana sonuç sayısı yazılmaz.
Denetim (§24.69 B1; ölçümden önce, her λ ve her kipte)
  * Ayar: p['bolunme_benzetimi'] açık, yavru_durum None (aksi hâlde benzetim_sifirla sessizce etkisiz ya da hatalı).
  * Etkinlik: ölçümün derlenmiş işleviyle (o6_degerC._fn: cached_engine(no_repro=True)) bellekli genom, ilk tohum, TAM adım:
    (a) 'yok' kipinde ayrılan enerji (shed) > 0 (bölünme benzetimi çalıştı; yalnızca no_repro ve bolunme_benzetimi ile olur);
    (b) canlı sayısı hiçbir zaman N_KLON'u aşmaz (üreme yok);
    (c) 'hep' ve 'yari' kiplerinde son enerji dizisi 'yok'unkinden farklı (bayrak etkili).
    Biri tutmazsa durur.
Ortam (§24.79 A): --kucuk olmadan yalnızca ekran kartında, 'Tesla T4' ve XLA_FLAGS deterministik ise koşar.
Künye: kod özetleri, girdi özeti, kart (device_kind), platform, jax/jaxlib, XLA_FLAGS, matmul hassasiyeti, Python, argv,
λ ham dizgesi ve kanonik değeri, TOPLU, TAM, N_KLON, tohumlar, başlama ve bitiş zamanı (UTC).
--referans KLASOR: 'yok' kipinin G'lerini A0B0 T4 ölçümünün (olcum_lam<λ>.json) G'leriyle karşılaştırır; t1_referans.json'a
yazar; ekrana yalnızca birebir mi ve künyelerin aynı olup olmadığı yazılır (§24.79 B3).
"""
import argparse, datetime, hashlib, json, os, platform as _platform, sys, time
import numpy as np

SURUM = 1
BEKLENEN = {'o6_jax_e.py': 'b9907bbd15b17ebc', 'o6_degerC.py': '3e72c2be3898b961', 'o6_kademe1.py': '1cbec5d3da7f0aa3'}
GENOMLAR = ('G_bellekli_genom', 'G_belleksiz_genom', 'G_ozgun_bellekli_genom')
OLCU = {'G_bellekli_genom': 'G_bellekli', 'G_belleksiz_genom': 'G_belleksiz', 'G_ozgun_bellekli_genom': 'G_ozgun'}
KIPLER = {'yok': None, 'hep': 'hep', 'yari': 'yari'}
LAMBDALAR = (1 / 1024, 1 / 256, 1 / 64, 1 / 16, 1 / 4, 1.0, 4.0)      # o6_degerC.LAMBDALAR (sınanır)
LAM_TOLERANS = 1e-5
KART = 'Tesla T4'
DET_BAYRAK = '--xla_gpu_deterministic_ops=true'
KUNYE_KARSILASTIR = ('jax', 'device_kind', 'xla_flags')                 # referansla birebirlik için aynı olmalı (§24.79 B3)
_GUNLUK = None


def ozet(yol):
    with open(yol, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def simdi():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def et(lam):
    return f'lam{lam:g}'


def satir(m):
    print(m, flush=True)
    if _GUNLUK:
        with open(_GUNLUK, 'a', encoding='utf-8') as f:
            f.write(m + '\n')


def eslem(x):
    es = [L for L in LAMBDALAR if abs(x - L) / L <= LAM_TOLERANS]
    if len(es) != 1:
        raise ValueError(f'λ {x!r}: {len(es)} kanonik eşleşme')
    return es[0]


def ortam_denetimi(k, kucuk):
    if kucuk:
        return []
    h = []
    if k['aygit'] != 'gpu':
        h.append(f"platform {k['aygit']!r}")
    if k['device_kind'] != KART:
        h.append(f"kart {k['device_kind']!r} (beklenen {KART!r})")
    if DET_BAYRAK not in k['xla_flags'].split():
        h.append(f"XLA_FLAGS {k['xla_flags']!r} ({DET_BAYRAK} yok)")
    return h


def ayar(dc, lam, kucuk, kip):
    """Ölçüm ayarı: dc.params(λ) + sürüm 11 bayrakları (yalnızca benzetim_sifirla değişir)."""
    return dict(dc.params(lam, kucuk), ic_gurultu=None, yavru_durum=None, say_duzelt=False, benzetim_sifirla=KIPLER[kip])


def ayar_denetimi(p):
    """§24.69 B1, statik yarı: benzetim_sifirla yalnızca bölünme benzetimi açıkken ve yavru_durum None iken etkili."""
    h = []
    if not p.get('bolunme_benzetimi', False):
        h.append('bolunme_benzetimi kapalı (benzetim_sifirla sessizce etkisiz kalır)')
    if p.get('yavru_durum') is not None:
        h.append(f"yavru_durum {p.get('yavru_durum')!r} (T1'de None olmalı)")
    return h


def etkinlik(dc, oe, p, G, tohum):
    """Ölçümün derlenmiş işleviyle (dc._fn → cached_engine(no_repro=True)) tek tohum, TAM adım. Döner: (shed, en çok canlı,
    son E). TOPLU'ya doldurulur (ölçümle aynı derleme)."""
    q = dict(p, nmax=dc.NMAX_TEST, condition='0'); f = dc._fn(q, dc.TAM)
    pos = oe.test_pos(q, tohum, dc.N_KLON) if q.get('test_baslangic') == 'karisik' else None
    s = oe.init_state(q, tohum, G_init=np.repeat(np.asarray(G, np.float32)[None], dc.N_KLON, 0), pos_init=pos)
    st = oe.stack_states([s] * dc.TOPLU)
    o, E, al, sh = (np.asarray(x) for x in f(st))
    return float(sh[0]), float(o[0][:, 0].max()), E[0]


def etkinlik_denetimi(dc, oe, lam, kucuk, G, tohum):
    """§24.69 B1, dinamik yarı. Döner: hata listesi."""
    h = []
    sh0, nmax0, E0 = etkinlik(dc, oe, ayar(dc, lam, kucuk, 'yok'), G, tohum)
    if not sh0 > 0:
        h.append("'yok' kipinde shed = 0: bölünme benzetimi çalışmadı (no_repro ya da bolunme_benzetimi)")
    if nmax0 > dc.N_KLON:
        h.append(f'canlı sayısı {nmax0} > N_KLON: üreme açık (no_repro değil)')
    for kip in ('hep', 'yari'):
        sh, nm, E = etkinlik(dc, oe, ayar(dc, lam, kucuk, kip), G, tohum)
        if np.array_equal(E, E0):
            h.append(f"'{kip}' kipinde son enerji 'yok' ile aynı: benzetim_sifirla etkisiz")
        if nm > dc.N_KLON:
            h.append(f"'{kip}' kipinde canlı sayısı > N_KLON")
    return h


def df_dosyalari(girdi):
    out = {}
    for f in sorted(os.listdir(girdi)):
        if f.startswith('df_lam') and f.endswith('.json'):
            out[eslem(float(f[len('df_lam'):-len('.json')]))] = os.path.join(girdi, f)
    return out


def kunye_kur(dc, a, argv):
    import jax, jaxlib
    dev = jax.devices()[0]
    d = os.path.dirname(os.path.abspath(__file__))
    return dict(tani='T1', surum=SURUM, motor_surumu=11, jax=jax.__version__,
                jaxlib=getattr(jaxlib, '__version__', None), numpy=np.__version__, python=_platform.python_version(),
                aygit=dev.platform, device_kind=getattr(dev, 'device_kind', '?'), xla_flags=os.environ.get('XLA_FLAGS', ''),
                matmul_hassasiyeti=str(jax.config.jax_default_matmul_precision),
                kod={f: ozet(os.path.join(d, f)) for f in BEKLENEN} | {'tani_T1.py': ozet(os.path.abspath(__file__))},
                argv=list(argv), TAM=dc.TAM, N_KLON=dc.N_KLON, TOPLU=dc.TOPLU, tohumlar=list(dc.BAG_TOHUM),
                kipler=dict(KIPLER), kucuk=bool(a.kucuk), baslama_utc=simdi())


# ------------------------------------------------------------------ ölçüm
def olc(a, argv):
    d = os.path.dirname(os.path.abspath(__file__))
    for f, h in BEKLENEN.items():
        if ozet(os.path.join(d, f)) != h:
            sys.exit(f'DUR: {f} özeti {ozet(os.path.join(d, f))}, beklenen {h}')
    import o6_jax_e as oe
    import o6_degerC as dc
    if dc.LAMBDALAR != LAMBDALAR:
        sys.exit('DUR: o6_degerC.LAMBDALAR beklenen yedi λ değil')
    if a.kucuk:
        dc.KISA, dc.TAM, dc.N_KLON = 60, 120, 30
    kunye = kunye_kur(dc, a, argv)
    h = ortam_denetimi(kunye, a.kucuk)
    if h:
        sys.exit('DUR: ortam denetimi geçmedi (§24.79 A): ' + '; '.join(h))
    satir(f"jax {kunye['jax']}, jaxlib {kunye['jaxlib']}, kart {kunye['device_kind']} ({kunye['aygit']}), "
          f"XLA_FLAGS '{kunye['xla_flags']}', kod {kunye['kod']}")
    os.makedirs(a.cikti, exist_ok=True)
    dosyalar = df_dosyalari(a.girdi)
    lams = [(eslem(float(x)), x) for x in a.lambdalar.split(',')] if a.lambdalar else [(L, None) for L in sorted(dosyalar)]
    t0 = time.time()
    for lam, dizge in lams:
        hedef = os.path.join(a.cikti, f't1_{et(lam)}.json')
        if os.path.exists(hedef):
            satir(f'[{et(lam)}] var, atlandı'); continue
        with open(dosyalar[lam]) as f:
            dd = json.load(f)
        genom = {k: np.asarray(dd[k], np.float32) for k in GENOMLAR}   # yalnızca genomlar okunur
        del dd
        hatalar = [x for kip in KIPLER for x in ayar_denetimi(ayar(dc, lam, a.kucuk, kip)) if kip != 'yok']
        hatalar += etkinlik_denetimi(dc, oe, lam, a.kucuk, genom['G_bellekli_genom'], dc.BAG_TOHUM[0])
        if hatalar:
            sys.exit(f'DUR [{et(lam)}]: T1 denetimi (§24.69 B1): ' + '; '.join(hatalar))
        satir(f'[{et(lam)}] denetim geçti (bölünme benzetimi çalışıyor, üreme yok, benzetim_sifirla etkili)')
        sonuc = {kip: {OLCU[k]: dc.tam_kazanc(ayar(dc, lam, a.kucuk, kip), genom[k], dc.BAG_TOHUM).tolist()
                       for k in GENOMLAR} for kip in KIPLER}
        sonuc.update(kunye=kunye, lam=lam, lam_dizge=dizge, girdi=os.path.basename(dosyalar[lam]),
                     girdi_ozet=ozet(dosyalar[lam]), denetim='gecti', bitis_utc=simdi())
        tmp = hedef + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(sonuc, f, ensure_ascii=False)
        os.replace(tmp, hedef)
        satir(f'[{et(lam)}] bitti ({(time.time() - t0) / 60:.1f} dk)')   # sayı yazılmaz (körlük)
    satir('bitti')


# ------------------------------------------------------------------ referansla birebirlik ('yok' kipi; §24.79 B3)
def referans(a):
    sonuc, kunyeler = {}, set()
    for f in sorted(os.listdir(a.cikti)):
        if not (f.startswith('t1_lam') and f.endswith('.json')):
            continue
        with open(os.path.join(a.cikti, f)) as fh:
            t1 = json.load(fh)
        lam = t1['lam']; yr = os.path.join(a.referans, f'olcum_{et(lam)}.json')
        if not os.path.exists(yr):
            sonuc[et(lam)] = dict(referans='yok'); continue
        with open(yr) as fh:
            r = json.load(fh)
        if r['girdi_ozet'] != t1['girdi_ozet']:
            sys.exit(f'DUR: {et(lam)} girdi özeti referanstan farklı')
        ayni_kunye = all(t1['kunye'].get(k) == r['kunye'].get(k) for k in KUNYE_KARSILASTIR)
        bir = {k: bool(np.array_equal(np.asarray(t1['yok'][k], np.float64), np.asarray(r[k], np.float64)))
               for k in OLCU.values()}
        fark = {k: float(np.max(np.abs(np.asarray(t1['yok'][k], float) - np.asarray(r[k], float)))) for k in OLCU.values()}
        sonuc[et(lam)] = dict(birebir=bir, en_buyuk_mutlak_fark=fark, kunye_ayni=ayni_kunye,
                              kunye_t1={k: t1['kunye'].get(k) for k in KUNYE_KARSILASTIR},
                              kunye_referans={k: r['kunye'].get(k) for k in KUNYE_KARSILASTIR})
        kunyeler.add(ayni_kunye)
        satir(f"[{et(lam)}] 'yok' kipi referansla birebir: {all(bir.values())}; künye (jax, kart, XLA_FLAGS) aynı: {ayni_kunye}")
    with open(os.path.join(a.cikti, 't1_referans.json'), 'w') as f:
        json.dump(sonuc, f, ensure_ascii=False, indent=1)
    durum = [v for v in sonuc.values() if 'birebir' in v]
    bozuk = [k for k, v in sonuc.items() if 'birebir' in v and v['kunye_ayni'] and not all(v['birebir'].values())]
    if bozuk:
        satir(f'DUR (§24.79 B3): künyesi aynı olduğu hâlde birebir olmayan λ: {bozuk}; T1 okunmaz, neden aranır')
        return 2
    satir(f'referans karşılaştırması: {len(durum)} λ; karar §24.79 B3 kuralıyla')
    return 0


def main(argv=None):
    global _GUNLUK
    _GUNLUK = None
    argv_kayit = list(sys.argv if argv is None else ['tani_T1.py'] + list(argv))
    ap = argparse.ArgumentParser()
    ap.add_argument('--asama', required=True, choices=['olc', 'referans'])
    ap.add_argument('--girdi', help='A0B0 klasörü (df_lam*.json)')
    ap.add_argument('--cikti', required=True)
    ap.add_argument('--referans', help='A0B0 T4 ölçümünün klasörü (olcum_lam*.json)')
    ap.add_argument('--lambdalar', default=None)
    ap.add_argument('--gunluk', default=None, help='ilerleme günlüğünün klasörü (sonuç klasörünün dışında)')
    ap.add_argument('--kucuk', action='store_true')
    a = ap.parse_args(argv)
    if a.gunluk:
        os.makedirs(a.gunluk, exist_ok=True)
        _GUNLUK = os.path.join(a.gunluk, f"t1_{a.asama}_{simdi().replace(':', '').replace('+0000', 'Z')}.log")
    if a.asama == 'olc':
        if not a.girdi:
            ap.error('--girdi gerekli')
        return olc(a, argv_kayit)
    if not a.referans:
        ap.error('--referans gerekli')
    return referans(a)


if __name__ == '__main__':
    sys.exit(main())
