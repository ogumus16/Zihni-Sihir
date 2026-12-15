"""
Ö6 – 1b-bellek, tanı T3: yavrunun ebeveyn belleğini kopyaladığı rekabet (§24.35 T3; tasarım §24.46 E; 'yok' kolu §24.81 D;
kod §24.84 E). Sürüm 1, 14 Aralık 2026. Birincil veri üretmez (tanı; betimsel). o6_jax_e.py sürüm 11'i ve o6_degerC.py
sürüm 6'yı DEĞİŞTİRMEDEN kullanır (o6_degerC.asama_rekabet; seri biçimi A0B0 rekabetiyle aynı, seri_A0B0.py okuyabilir).

Ölçüm (--asama olc)
  * Her λ'da df_lam<λ>.json'dan yalnızca iki genom (G_ozgun_bellekli_genom, G_belleksiz_genom) okunur.
  * İki kol, aynı tohumlar (TAM_TOHUM 777–779), aynı genomlar, aynı gözlem takvimi (tür (1)):
      'kopya': yavru_durum 'kopya' (kilitli öngörü bu kolda; §24.35, §24.46 E);
      'yok'  : bayraklar kapalı (sürüm 10 yavru kuralı; betimsel, §24.81 D).
    Öbür bayraklar iki kolda da kapalı (ic_gurultu None, say_duzelt kapalı, benzetim_sifirla None; §24.46 E).
  * Her kolda iki rekabet (o6_degerC main'in düzeni): bellekli_belleksiz (özgün bellekli – belleksiz) ve denetim_kendisiyle
    (özgün bellekli kendisiyle). 20 000 adım, gözlem 1000 (ilk 2000 adım 100'de bir).
  * Her λ ayrı dosya (t3_lam<λ>.json); var olan λ atlanır. Ekrana sonuç sayısı yazılmaz.
Denetim (A1–A2; ölçümden önce, her λ'da): ayar (kolların bayrakları); etkinlik: ilk tohum, DENETIM_ADIM adım, bellekli –
  belleksiz düzeni: (a) 'yok' kolunda başlangıçta boş bir yuvada canlı var (doğum; üreme açık; 'kopya' ancak doğumda etkili), (b) 'kopya' kolunun son iç
  durumu (h) 'yok'unkinden farklı (bayrak etkili), (c) iki kolda başlangıç durumu birebir (ortak rastgele sayılar).
Ortam (§24.79 A1–A2): --kucuk olmadan yalnızca 'gpu', 'Tesla T4' ve XLA_FLAGS deterministik.
--hiz: adım hızı ve süre kestirimi (birim; §24.81 A3).
--asama ayir: t3 dosyalarını kol başına A0B0 rekabet biçimine böler (<cikti>/ayrik/<kol>/rekabet_lam<λ>.json), böylece
  seri_A0B0.py (`2e4ec385bd776204`, §24.46 E) değiştirilmeden okur. Yalnızca biçim; sayı yazmaz.
Çıkış kodu: 0 bitti; 2 DUR. Okuma kuralı bu betikte yok (veriden önce ayrı bölümde yazılacak).
"""
import argparse, datetime, hashlib, json, os, sys, time
import numpy as np

SURUM = 1
BEKLENEN = {'o6_jax_e.py': 'b9907bbd15b17ebc', 'o6_degerC.py': '3e72c2be3898b961', 'o6_kademe1.py': '1cbec5d3da7f0aa3',
            'kunye_ortak.py': '5772753bcb2cde50'}
GENOMLAR = ('G_ozgun_bellekli_genom', 'G_belleksiz_genom')
KOLLAR = {'kopya': 'kopya', 'yok': None}                                # §24.81 D
YARISLAR = ('bellekli_belleksiz', 'denetim_kendisiyle')
LAMBDALAR = (1 / 1024, 1 / 256, 1 / 64, 1 / 16, 1 / 4, 1.0, 4.0)
LAM_TOLERANS = 1e-5
ADIM, GOZLEM = 20000, 1000                                              # o6_degerC main (A0B0 rekabeti)
ADIM_K, GOZLEM_K = 400, 100                                             # --kucuk
DENETIM_ADIM = 1000
KART = 'Tesla T4'
DET_BAYRAK = '--xla_gpu_deterministic_ops=true'
BIRIM_SAAT, BIRIM_SINIRI = 1.32, 20.0                                   # §24.76 E, §24.81 A3
ZORUNLU = ('kollar', 'kunye', 'lam', 'girdi_ozet', 'denetim')
_GUNLUK = None


class Dur(Exception):
    pass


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


def ortam_denetimi(o, kucuk):
    if kucuk:
        return []
    h = []
    if o.get('platform') != 'gpu':
        h.append(f"platform {o.get('platform')!r}")
    if o.get('kart') != KART:
        h.append(f"kart {o.get('kart')!r} (beklenen {KART!r})")
    if DET_BAYRAK not in str(o.get('xla_flags', '')).split():
        h.append(f"XLA_FLAGS {o.get('xla_flags')!r} ({DET_BAYRAK} yok)")
    return h


def ayar(dc, lam, kucuk, kol):
    return dict(dc.params(lam, kucuk), ic_gurultu=None, yavru_durum=KOLLAR[kol], say_duzelt=False, benzetim_sifirla=None)


def ayar_denetimi(p, kol):
    h = []
    if p.get('yavru_durum') != KOLLAR[kol]:
        h.append(f"{kol}: yavru_durum {p.get('yavru_durum')!r} (beklenen {KOLLAR[kol]!r})")
    for k in ('ic_gurultu', 'benzetim_sifirla'):
        if p.get(k) is not None:
            h.append(f'{kol}: {k} {p.get(k)!r} (kapalı olmalı)')
    if p.get('say_duzelt'):
        h.append(f'{kol}: say_duzelt açık')
    return h


def kisa(dc, oe, p, GA, GB, tohum, adim):
    """asama_rekabet ile aynı başlangıç (100 + 100 klon, karışık konum), adim adım. Döner: (başlangıç, son durum)."""
    q = dict(p, condition='0', mut_sd=0.0); D = dc.duzen(q); a, _ = D['lay']['neutral']
    A = np.repeat(np.asarray(GA, np.float32)[None], dc.N_KLON, 0); A[:, a] = 1.0
    B = np.repeat(np.asarray(GB, np.float32)[None], dc.N_KLON, 0); B[:, a] = -1.0
    pos = oe.test_pos(q, tohum, 2 * dc.N_KLON) if q.get('test_baslangic') == 'karisik' else None
    if pos is not None:
        pos = pos[np.random.default_rng(tohum).permutation(2 * dc.N_KLON)]
    s0 = oe.init_state(q, tohum, G_init=np.concatenate([A, B]), pos_init=pos, src_init=oe.test_src(q))
    s, _ = oe.cached_engine(q)['chunk'](s0, adim)
    return s0, s


def etkinlik_denetimi(dc, oe, lam, kucuk, gen, tohum, adim=DENETIM_ADIM):
    h = []
    b = {kol: kisa(dc, oe, ayar(dc, lam, kucuk, kol), gen['G_ozgun_bellekli_genom'], gen['G_belleksiz_genom'], tohum, adim)
         for kol in KOLLAR}
    yeni = np.asarray(b['yok'][1]['alive']) & ~np.asarray(b['yok'][0]['alive'])   # başlangıçta boş yuvada canlı = doğum
    if not yeni.any():                       # ('births' sayacı bölünme benzetimini de sayar; yuva ölçüsü onu saymaz)
        h.append(f"'yok' kolunda {adim} adımda doğum yok: üreme kapalı ya da süre kısa ('kopya' etkisiz kalır)")
    if np.array_equal(np.asarray(b['kopya'][1]['h']), np.asarray(b['yok'][1]['h'])):
        h.append("'kopya' kolunun son iç durumu 'yok' ile aynı: yavru_durum etkisiz")
    if not all(np.array_equal(np.asarray(b['kopya'][0][k]), np.asarray(b['yok'][0][k])) for k in b['yok'][0]):
        h.append('kolların başlangıç durumu farklı (ortak rastgele sayılar bozuk)')
    return h


def df_dosyalari(girdi):
    if not girdi or not os.path.isdir(girdi):
        raise Dur(f'girdi klasörü yok: {girdi!r}')
    out = {}
    for f in sorted(os.listdir(girdi)):
        if f.startswith('df_lam') and f.endswith('.json'):
            out[eslem(float(f[len('df_lam'):-len('.json')]))] = os.path.join(girdi, f)
    if not out:
        raise Dur(f'girdi klasöründe df_lam*.json yok: {girdi}')
    return out


def _yukle(a):
    d = os.path.dirname(os.path.abspath(__file__))
    for f, h in BEKLENEN.items():
        yol = os.path.join(d, f)
        if not os.path.exists(yol) or ozet(yol) != h:
            raise Dur(f'{f} özeti {ozet(yol) if os.path.exists(yol) else "YOK"}, beklenen {h}')
    import o6_jax_e as oe
    import o6_degerC as dc
    import kunye_ortak as ko
    if dc.LAMBDALAR != LAMBDALAR:
        raise Dur('o6_degerC.LAMBDALAR beklenen yedi λ değil')
    o = ko.ortam()
    h = ortam_denetimi(o, a.kucuk)
    if h:
        raise Dur('ortam denetimi geçmedi (§24.79 A): ' + '; '.join(h))
    return d, oe, dc, o


def kunye_kur(d, dc, o, a, argv, adim, gozlem):
    return dict(tani='T3', surum=SURUM, motor_surumu=11, ortam=o,
                kod={f: ozet(os.path.join(d, f)) for f in BEKLENEN} | {'tani_T3.py': ozet(os.path.abspath(__file__))},
                argv=list(argv), kollar={k: v for k, v in KOLLAR.items()}, yarislar=list(YARISLAR), adim=adim, gozlem=gozlem,
                N_KLON=dc.N_KLON, tohumlar=list(dc.TAM_TOHUM), kucuk=bool(a.kucuk), baslama_utc=simdi())


def olc(a, argv):
    d, oe, dc, o = _yukle(a)
    adim, gozlem = (ADIM_K, GOZLEM_K) if a.kucuk else (ADIM, GOZLEM)
    kunye = kunye_kur(d, dc, o, a, argv, adim, gozlem)
    satir(f"jax {o['jax']}, jaxlib {o['jaxlib']}, kart {o['kart']} ({o['platform']}), XLA_FLAGS '{o['xla_flags']}', "
          f"kod {kunye['kod']}")
    dosyalar = df_dosyalari(a.girdi)
    if a.lambdalar:
        lams = [(eslem(float(x)), x) for x in a.lambdalar.split(',')]
    else:
        if not a.kucuk and sorted(dosyalar) != sorted(LAMBDALAR):
            raise Dur(f'girdide yedi λ yok: {[et(x) for x in sorted(dosyalar)]}')
        lams = [(L, None) for L in sorted(dosyalar)]
    eksik = [et(L) for L, _ in lams if L not in dosyalar]
    if eksik:
        raise Dur(f'df_lam dosyası yok: {eksik}')
    os.makedirs(a.cikti, exist_ok=True)
    t0 = time.time()
    for lam, dizge in lams:
        hedef = os.path.join(a.cikti, f't3_{et(lam)}.json')
        if os.path.exists(hedef):
            satir(f'[{et(lam)}] var, atlandı'); continue
        dd = json.load(open(dosyalar[lam]))
        eks = [k for k in GENOMLAR if k not in dd]
        if eks:
            raise Dur(f'{os.path.basename(dosyalar[lam])}: zorunlu alan eksik {eks}')
        gen = {k: np.asarray(dd[k], np.float32) for k in GENOMLAR}; del dd   # yalnızca genomlar okunur
        h = [x for kol in KOLLAR for x in ayar_denetimi(ayar(dc, lam, a.kucuk, kol), kol)]
        h += etkinlik_denetimi(dc, oe, lam, a.kucuk, gen, dc.TAM_TOHUM[0], min(DENETIM_ADIM, adim))
        if h:
            raise Dur(f'[{et(lam)}] T3 denetimi: ' + '; '.join(h))
        satir(f'[{et(lam)}] denetim geçti (üreme açık, yavru_durum etkili, kollar aynı başlangıçta)')
        GA, GB = gen['G_ozgun_bellekli_genom'], gen['G_belleksiz_genom']
        sonuc = {}
        for kol in KOLLAR:
            p = ayar(dc, lam, a.kucuk, kol)
            sonuc[kol] = dict(bellekli_belleksiz=dc.asama_rekabet(p, GA, GB, adim, gozlem),
                              denetim_kendisiyle=dc.asama_rekabet(p, GA, GA, adim, gozlem))
            satir(f'[{et(lam)}] kol {kol} bitti ({(time.time() - t0) / 60:.1f} dk)')
        cikti = dict(kollar=sonuc, kunye=kunye, lam=lam, lam_dizge=dizge, girdi=os.path.basename(dosyalar[lam]),
                     girdi_ozet=ozet(dosyalar[lam]), denetim='gecti', bitis_utc=simdi())
        tmp = hedef + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(cikti, f, ensure_ascii=False, default=float)
        os.replace(tmp, hedef)
        satir(f'[{et(lam)}] bitti ({(time.time() - t0) / 60:.1f} dk)')    # sayı yazılmaz (körlük)
    satir('bitti')
    return 0


def hiz(a):
    """Adım hızı (sonuç değil): ilk λ dosyasının genomlarıyla 'kopya' kolunda DENETIM_ADIM adım, derlemeden sonra."""
    d, oe, dc, o = _yukle(a)
    dosyalar = df_dosyalari(a.girdi); lam = 4.0 if 4.0 in dosyalar else sorted(dosyalar)[0]
    dd = json.load(open(dosyalar[lam])); gen = {k: np.asarray(dd[k], np.float32) for k in GENOMLAR}; del dd
    adim = ADIM_K if a.kucuk else ADIM
    n = min(DENETIM_ADIM, adim)
    kisa(dc, oe, ayar(dc, lam, a.kucuk, 'kopya'), gen['G_ozgun_bellekli_genom'], gen['G_belleksiz_genom'], 777, n)
    t = time.time()
    _, s = kisa(dc, oe, ayar(dc, lam, a.kucuk, 'kopya'), gen['G_ozgun_bellekli_genom'], gen['G_belleksiz_genom'], 777, n)
    import jax; jax.block_until_ready(s['E'])
    sn = (time.time() - t) / n
    tek = sn * adim * len(dc.TAM_TOHUM) * len(YARISLAR) * len(KOLLAR)       # bir λ, iki kol
    T7 = tek * len(LAMBDALAR)
    satir(f"jax {o['jax']}, kart {o['kart']} ({o['platform']}), XLA_FLAGS '{o['xla_flags']}'")
    satir(f'adım {sn * 1000:.3f} ms (λ = {lam:g}, gözlem takvimi ve derleme hariç); λ başına {tek / 60:.1f} dk; '
          f'7 λ {T7 / 3600:.2f} saat (~{T7 / 3600 * BIRIM_SAAT:.1f} birim; sınır {BIRIM_SINIRI:g}, §24.81 A3)')
    return dict(adim_s=sn, lam_s=tek, T7_s=T7)


def ayir(a):
    if not os.path.isdir(a.cikti):
        raise Dur(f't3 klasörü yok: {a.cikti}')
    dosyalar = sorted(f for f in os.listdir(a.cikti) if f.startswith('t3_lam') and f.endswith('.json'))
    if not dosyalar:
        raise Dur(f't3 klasöründe t3_lam*.json yok: {a.cikti}')
    n = 0
    for f in dosyalar:
        d = json.load(open(os.path.join(a.cikti, f)))
        eks = [k for k in ZORUNLU if k not in d]
        if eks:
            raise Dur(f'{f}: zorunlu alan eksik {eks}')
        if d['denetim'] != 'gecti' or sorted(d['kollar']) != sorted(KOLLAR):
            raise Dur(f'{f}: denetim ya da kollar beklenen değil')
        for kol, v in d['kollar'].items():
            if sorted(v) != sorted(YARISLAR):
                raise Dur(f'{f} {kol}: yarışlar {sorted(v)}')
            k = os.path.join(a.cikti, 'ayrik', kol); os.makedirs(k, exist_ok=True)
            with open(os.path.join(k, f'rekabet_lam{float(d["lam"]):g}.json'), 'w') as g:
                json.dump(dict(v, kunye=d['kunye'], kol=kol), g, ensure_ascii=False)
            n += 1
    satir(f'ayrıldı: {n} dosya ({len(dosyalar)} λ × kol); seri_A0B0.py <cikti>/ayrik/<kol> ile okunur')
    return 0


def main(argv=None):
    global _GUNLUK
    _GUNLUK = None
    argv_kayit = list(sys.argv if argv is None else ['tani_T3.py'] + list(argv))
    ap = argparse.ArgumentParser()
    ap.add_argument('--asama', choices=['olc', 'ayir'])
    ap.add_argument('--hiz', action='store_true')
    ap.add_argument('--girdi', help='A0B0 klasörü (df_lam*.json)')
    ap.add_argument('--cikti', default='sonuc_T3')
    ap.add_argument('--lambdalar', default=None)
    ap.add_argument('--gunluk', default=None, help='ilerleme günlüğünün klasörü (sonuç klasörünün dışında)')
    ap.add_argument('--kucuk', action='store_true')
    a = ap.parse_args(argv)
    if not a.hiz and a.asama not in ('olc', 'ayir'):
        ap.error('--asama olc|ayir ya da --hiz gerekli')
    if a.asama != 'ayir' and not a.girdi:
        ap.error('--girdi gerekli')
    if a.gunluk:
        os.makedirs(a.gunluk, exist_ok=True)
        _GUNLUK = os.path.join(a.gunluk, f"t3_{'hiz' if a.hiz else a.asama}_{simdi().replace(':', '').replace('+0000', 'Z')}.log")
    try:
        return hiz(a) if a.hiz else ayir(a) if a.asama == 'ayir' else olc(a, argv_kayit)
    except Dur as e:
        satir(f'DUR: {e}')
        return 2


if __name__ == '__main__':
    r = main()
    sys.exit(r if isinstance(r, int) else 0)
