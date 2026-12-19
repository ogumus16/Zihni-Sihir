"""
Ö6 – 1b-bellek: T3'ün okuma kuralı (§24.85 A; veriden önce). Sürüm 2, 20 Aralık 2026 (sürüm 1 `ee71a047dab213fd`, 15 Aralık;
hiç koşulmadı). Yardımcı; birincil veri üretmez.
tani_T3.py sürüm 1'in yazdığı t3_lam<λ>.json dosyalarını okur; motoru çalıştırmaz, jax gerektirmez.

Sürüm 2'de değişenler (§24.95 B, D-020 Ek m. 2, D-021 Ek m. 1; §24.100; okuma kuralı ve ölçü değişmedi, yalnızca bütünlük
ön koşulu eklendi, veriden önce):
  * Kapı kaydı şartı: <cikti>/j4_kapi.json (kapi_J4.py önden kapı) ve kapi_okuma.py sürüm 1'in kuralı: her çağrının
    başlaması (künyedeki baslama_utc; aynı utc'li dosyalar bir çağrı) bir kapı kaydının penceresinde, bire bir; başlaması olan
    son kayıttan sonra bitişli kayıt; çıkış kodu 0 (kopan kayıtta sonraki bitişli kaydınki); kapı kaydının kucuk'u ve J0'ın
    X'i künyeninkiyle aynı; her kapı kaydının oturumunda kayıttan önceki son eklenti_<UTC>.json `gecti` (--eklenti, Hücre K
    ve B'nin yazdığı GUN/J). Tutmazsa DUR (bütünlük; §24.81 E).
  * Künyede baslama_utc zorunlu (tani_T3.py sürüm 1 yazıyor). okuma_T3.json'a `kapi` özeti.

Ölçü: kilitli L3 ön koşulunun ölçüsü (KAR-06; o6_onkosul.py sürüm 2, kilitli, DEĞİŞTİRİLMEDEN; özet denetlenir).
  Her kol k ∈ {kopya, yok} ve gölet i için v_i^k = R16-3 değeri (r_tukenme_oncesi; tanımsızsa r_1000adim), e_i^k = aynı kolun
  kendisiyle yarışından birincil eşik (t* 'ilke', eşik 'golet'; §24.38).
  Kol sınıfı: 'lehine' ⇔ her gölette v_i > e_i (o6_onkosul birincil kararı); 'aleyhine' ⇔ her gölette v_i < −e_i (ayna);
  öbür durum 'ayirt_edilmedi'.
Kilitli öngörü (§24.35; §24.81 D): 'kopya' kolunda, λ = 1/256 ve 4. Taban koşulu: 'yok' kolu aynı λ'da 'aleyhine'
  (aynı ortamda, aynı tohumlarla kayıp var; tür (1)). Değilse dönme sorusu o λ'da tanımsız: 'sinanamaz'.
  Okuma: yok aleyhine ve kopya lehine → 'dondu' (A2 öngörüsüyle uyumlu); kopya aleyhine → 'donmedi' (uyumsuz);
  kopya ayirt_edilmedi → 'donmedi_ayirt_edilemez' (uyumsuz: dönme yok; kayıp ayırt edilemez düzeye inmiş, betimsel ayrıca).
  İki kilitli λ aynı okumadaysa ortak okuma; değilse 'karisik'. Bir kilitli λ eksikse 'eksik' (karar kullanıcının; §24.81 A5).
Betimsel (karar yok): öbür λ'lar; gölet başına eşleşmiş fark v_i^kopya − v_i^yok (aynı tohum); iki kolun eski kuralı
  (R16-3); --a0b0 verilirse A0B0 rekabetinin aynı sınıfı (tür (2), "çalıştırma ortamı farkı"; karar yok).
Ön koşullar (bütünlük; tutmazsa DUR, §24.81 E): o6_onkosul.py özeti; dosya alanları; denetim 'gecti'; kollar ve yarışlar;
  künyede kod özetleri (tani_T3.py sürüm 1 ve bağımlılıkları), adım 20 000, gözlem 1000, tohumlar 777–779, N_KLON 100,
  kucuk değil, kart T4, XLA deterministik (--kucuk dışında); girdi özeti diskteki df_lam ile aynı; iki kolun gözlem
  takvimi aynı; o6_onkosul.analiz'in kayıt–seri denetimleri.
Künye birliği (λ'lar arası; kod, jax, kart, XLA): farklıysa kol karşılaştırması yine okunur (dosya içi, tür (1)); λ'lar
  arası tablo 'çalıştırma ortamı farkı' notuyla betimsel.
Kullanım: python okuma_T3.py --cikti <sonuclar/T3> --girdi <es_v3> --eklenti <gunluk/J> [--a0b0 <es_v3>].
Çıktı: <cikti>/okuma_T3.json ve ekranda tablo.
Çıkış kodu: 0 okundu; 2 DUR.
"""
import argparse, datetime, hashlib, json, os, sys

SURUM = 2
BEKLENEN = {'o6_onkosul.py': '15c9961d3ddf5dd1', 'kapi_okuma.py': '024f9bc3c24a8b99'}
KOD_T3 = {'o6_jax_e.py': 'b9907bbd15b17ebc', 'o6_degerC.py': '3e72c2be3898b961', 'o6_kademe1.py': '1cbec5d3da7f0aa3',
          'kunye_ortak.py': '5772753bcb2cde50', 'tani_T3.py': '540743421e7a15a1'}
KOLLAR = ('kopya', 'yok')
YARISLAR = ('bellekli_belleksiz', 'denetim_kendisiyle')
ZORUNLU = ('kollar', 'kunye', 'lam', 'girdi_ozet', 'denetim')
ZORUNLU_KUNYE = ('tani', 'surum', 'kod', 'ortam', 'kollar', 'adim', 'gozlem', 'N_KLON', 'tohumlar', 'kucuk', 'baslama_utc')
LAMBDALAR = (1 / 1024, 1 / 256, 1 / 64, 1 / 16, 1 / 4, 1.0, 4.0)
KILITLI = (1 / 256, 4.0)
LAM_TOLERANS = 1e-5
ADIM, GOZLEM, N_KLON, TOHUMLAR = 20000, 1000, 100, [777, 778, 779]
KART = 'Tesla T4'
DET_BAYRAK = '--xla_gpu_deterministic_ops=true'
OKUMA = {'dondu': "işaret bellek lehine döndü: A2'nin öngörüsüyle uyumlu",
         'donmedi': "işaret dönmedi ('kopya' kolunda kayıp sürüyor): A2'nin öngörüsüyle uyumsuz",
         'donmedi_ayirt_edilemez': "işaret dönmedi; kayıp kendisiyle yarıştan ayırt edilemez düzeye indi: A2'nin öngörüsüyle "
                                   "uyumsuz (betimsel: yavru aktarımı kaybı azaltmış olabilir, eşleşmiş farka bakınız)",
         'sinanamaz': "'yok' kolunda kayıp ayırt edilmedi: dönme sorusu bu λ'da tanımsız",
         'eksik': 'λ dosyası yok (bütçe sınırı ya da eksik koşu): okunmadı; karar kullanıcının (§24.81 A5)'}


class Dur(Exception):
    pass


def ozet(yol):
    with open(yol, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def et(lam):
    return f'lam{lam:g}'


def eslem(x):
    es = [L for L in LAMBDALAR if abs(x - L) / L <= LAM_TOLERANS]
    if len(es) != 1:
        raise Dur(f'λ {x!r}: {len(es)} kanonik eşleşme')
    return es[0]


def onkosul_yukle():
    """o6_onkosul.py ve kapi_okuma.py, özetleri denetlenerek. Döner: (OK, KO)."""
    d = os.path.dirname(os.path.abspath(__file__))
    for f, h in BEKLENEN.items():
        yol = os.path.join(d, f)
        if not os.path.exists(yol) or ozet(yol) != h:
            raise Dur(f'{f} özeti {ozet(yol) if os.path.exists(yol) else "YOK"}, beklenen {h}')
    sys.path.insert(0, d)
    import o6_onkosul as OK
    import kapi_okuma as KO
    return OK, KO


def dosya_denetle(d, f, girdi, kucuk):
    eks = [k for k in ZORUNLU if k not in d]
    if eks:
        raise Dur(f'{f}: zorunlu alan eksik {eks}')
    ku = d['kunye']
    eks = [k for k in ZORUNLU_KUNYE if k not in ku]
    if eks:
        raise Dur(f'{f}: künye alanı eksik {eks}')
    if d['denetim'] != 'gecti':
        raise Dur(f"{f}: denetim {d['denetim']!r}")
    if ku['tani'] != 'T3' or ku['surum'] != 1:
        raise Dur(f"{f}: tanı/sürüm {ku['tani']!r}/{ku['surum']!r} (beklenen T3/1)")
    if sorted(d['kollar']) != sorted(KOLLAR) or ku['kollar'] != {'kopya': 'kopya', 'yok': None}:
        raise Dur(f"{f}: kollar {sorted(d['kollar'])} / {ku['kollar']}")
    for kol in KOLLAR:
        if sorted(d['kollar'][kol]) != sorted(YARISLAR):
            raise Dur(f"{f} {kol}: yarışlar {sorted(d['kollar'][kol])}")
    if bool(ku['kucuk']) != bool(kucuk):
        raise Dur(f"{f}: künye kucuk={ku['kucuk']} (--kucuk ölçüm yalnızca sınamada okunur)")
    if not kucuk:
        if ku['kod'] != KOD_T3:
            raise Dur(f"{f}: kod özetleri {ku['kod']} (beklenen {KOD_T3})")
        if (ku['adim'], ku['gozlem'], ku['N_KLON'], ku['tohumlar']) != (ADIM, GOZLEM, N_KLON, TOHUMLAR):
            raise Dur(f"{f}: adım/gözlem/N_KLON/tohumlar {ku['adim']}/{ku['gozlem']}/{ku['N_KLON']}/{ku['tohumlar']}")
        o = ku['ortam']
        if o.get('kart') != KART or o.get('platform') != 'gpu' or DET_BAYRAK not in str(o.get('xla_flags', '')).split():
            raise Dur(f"{f}: ortam kart {o.get('kart')!r}, platform {o.get('platform')!r}, XLA {o.get('xla_flags')!r}")
    df = os.path.join(girdi, f"df_{et(eslem(float(d['lam'])))}.json")
    if not os.path.exists(df):
        raise Dur(f'{df} yok (girdi özeti denetlenemez)')
    if d['girdi_ozet'] != ozet(df):
        raise Dur(f"{f}: girdi özeti {d['girdi_ozet']}, diskte {ozet(df)}")
    takvim = {kol: [[x[0] for x in t['seri']] for y in YARISLAR for t in d['kollar'][kol][y]['tohumlar']] for kol in KOLLAR}
    if takvim['kopya'] != takvim['yok']:
        raise Dur(f'{f}: iki kolun gözlem takvimi farklı')
    tk = {kol: [t['tohum'] for y in YARISLAR for t in d['kollar'][kol][y]['tohumlar']] for kol in KOLLAR}
    if tk['kopya'] != tk['yok'] or tk['yok'] != list(ku['tohumlar']) * len(YARISLAR):
        raise Dur(f'{f}: tohumlar {tk}')


def kol_sinifi(OK, rekabet, n0, adim):
    """o6_onkosul.analiz (birincil 'ilke'/'golet') ve ayna kural. Döner: (sınıf, gölet listesi, eski kural kararı)."""
    try:
        a = OK.analiz(rekabet, n0=n0, adim=adim)
    except (ValueError, KeyError) as e:
        raise Dur(f'o6_onkosul.analiz: {e}')
    g = a['yeni'][a['birincil']]['goletler']
    lehine = a['karar_birincil']
    aleyhine = all(x['deger'] < -x['esik'] for x in g)
    if lehine and aleyhine:     # e ≥ 0 olduğundan olanaksız; olursa bütünlük hatası
        raise Dur('lehine ve aleyhine birlikte')
    sinif = 'lehine' if lehine else 'aleyhine' if aleyhine else 'ayirt_edilmedi'
    golet = [dict(tohum=x['tohum'], v=x['deger'], esik=x['esik'], kaynak=x['kaynak']) for x in g]
    return sinif, golet, dict(gecti=a['karar_eski'], esik=a['eski']['esik'])


def okuma_sinifi(yok, kopya):
    if yok != 'aleyhine':
        return 'sinanamaz'
    return {'lehine': 'dondu', 'aleyhine': 'donmedi', 'ayirt_edilmedi': 'donmedi_ayirt_edilemez'}[kopya]


def lam_oku(OK, d):
    ku = d['kunye']; out = {}
    for kol in KOLLAR:
        s, g, eski = kol_sinifi(OK, d['kollar'][kol], ku['N_KLON'], ku['adim'])
        out[kol] = dict(sinif=s, goletler=g, eski_kural_betimsel=eski)
    out['eslesmis_fark_betimsel'] = [dict(tohum=a['tohum'], fark=a['v'] - b['v'])
                                     for a, b in zip(out['kopya']['goletler'], out['yok']['goletler'])]
    out['okuma'] = okuma_sinifi(out['yok']['sinif'], out['kopya']['sinif'])
    return out


def oku(a):
    OK, KO = onkosul_yukle()
    if not a.cikti or not os.path.isdir(a.cikti):
        raise Dur(f't3 klasörü yok: {a.cikti!r}')
    if not a.girdi or not os.path.isdir(a.girdi):
        raise Dur(f'girdi klasörü yok: {a.girdi!r}')
    dosyalar = sorted(f for f in os.listdir(a.cikti) if f.startswith('t3_lam') and f.endswith('.json'))
    if not dosyalar:
        raise Dur(f't3 klasöründe t3_lam*.json yok: {a.cikti}')
    veri, adlar = {}, {}
    for f in dosyalar:
        with open(os.path.join(a.cikti, f)) as h:
            d = json.load(h)
        dosya_denetle(d, f, a.girdi, a.kucuk)
        lam = eslem(float(d['lam']))
        if lam in veri:
            raise Dur(f'{et(lam)} iki kez')
        veri[lam] = d
        adlar[lam] = f
    try:                # §24.95 B, D-020 Ek m. 2, D-021 Ek m. 1: kapı kaydı ve eklenti kaydı (bütünlük)
        kapi = KO.denetim(a.cikti, [dict(utc=veri[l]['kunye']['baslama_utc'], kucuk=bool(veri[l]['kunye']['kucuk']),
                                         jax=veri[l]['kunye']['ortam'].get('jax'), kaynak=adlar[l]) for l in sorted(veri)],
                          'tani_T3.py', a.eklenti)
    except KO.Dur as e:
        raise Dur(f'kapı kaydı: {e}')
    kunyeler = {json.dumps({k: veri[l]['kunye']['ortam'].get(k) for k in ('jax', 'kart', 'xla_flags')}
                           | {'kod': veri[l]['kunye']['kod']}, sort_keys=True) for l in veri}
    tablo = {lam: lam_oku(OK, veri[lam]) for lam in sorted(veri)}
    a0b0 = {}
    if a.a0b0:      # betimsel, tür (2): A0B0 rekabetinin (sürüm 10, deterministik olmayan ayar) aynı sınıfı
        if not os.path.isdir(a.a0b0):
            raise Dur(f'A0B0 klasörü yok: {a.a0b0!r}')
        for lam in sorted(veri):
            yol = os.path.join(a.a0b0, f'rekabet_{et(lam)}.json')
            if not os.path.exists(yol):
                a0b0[et(lam)] = 'dosya_yok'; continue
            with open(yol) as h:
                r = json.load(h)
            a0b0[et(lam)] = kol_sinifi(OK, r, veri[lam]['kunye']['N_KLON'], veri[lam]['kunye']['adim'])[0]
            tablo[lam]['a0b0_betimsel'] = a0b0[et(lam)]
    kilitli = {et(l): (tablo[l]['okuma'] if l in tablo else 'eksik') for l in KILITLI}
    k = set(kilitli.values())
    ortak = 'eksik' if 'eksik' in k else k.pop() if len(k) == 1 else 'karisik'
    s = dict(kural='§24.85 A', surum=SURUM, olcu="R16-3 değeri ve kendisiyle yarış eşiği (o6_onkosul.py birincil 'ilke'/'golet')",
             kilitli_lambdalar=[et(l) for l in KILITLI], kilitli=kilitli, ortak_okuma=ortak,
             ortak_okuma_metni=OKUMA.get(ortak, "iki kilitli λ farklı okumada: ortak karar türetilmez"),
             kunye_birligi=len(kunyeler) == 1,
             kunye_notu=None if len(kunyeler) == 1 else "λ'lar farklı ortamlarda: λ'lar arası tablo çalıştırma ortamı farkıyla betimsel",
             a0b0_betimsel=a0b0 or None, tablo={et(l): v for l, v in tablo.items()}, eksik_lambdalar=[et(l) for l in LAMBDALAR if l not in veri],
             kapi=kapi, kod={'okuma_T3.py': ozet(os.path.abspath(__file__)), **BEKLENEN},
             zaman_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
    with open(os.path.join(a.cikti, 'okuma_T3.json'), 'w') as h:
        json.dump(s, h, ensure_ascii=False, indent=1)
    print(f"{'λ':>9} | {'A0B0 (tür 2)':>14} | {'yok':>14} | {'kopya':>14} | {'eşleşmiş fark (kopya − yok)':>30} | okuma")
    for l, v in tablo.items():
        fk = ', '.join(f"{x['fark']:+.3f}" for x in v['eslesmis_fark_betimsel'])
        isaret = '*' if l in KILITLI else ' '
        print(f"{l:9.6g}{isaret}| {v.get('a0b0_betimsel', '-'):>14} | {v['yok']['sinif']:>14} | {v['kopya']['sinif']:>14} | "
              f"{fk:>30} | {v['okuma']}")
    print(f"kapı: {kapi['kayit_sayisi']} kayıt, {len(kapi['eslesme'])} çağrı bire bir; eklenti kayıtları "
          f"{[x['dosya'] for x in kapi['eklenti']]} geçti")
    print(f"* kilitli λ. Ortak okuma: {ortak} — {s['ortak_okuma_metni']}")
    if s['kunye_notu']:
        print(f"NOT: {s['kunye_notu']}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--cikti', required=True, help="tani_T3.py'nin sonuç klasörü (t3_lam*.json)")
    ap.add_argument('--girdi', required=True, help='A0B0 df_lam*.json klasörü (girdi özeti denetimi)')
    ap.add_argument('--eklenti', required=True, help='eklenti_<UTC>.json kayıtlarının klasörü (gunluk/J; D-021 Ek m. 1)')
    ap.add_argument('--a0b0', default=None, help='A0B0 rekabet_lam*.json klasörü (betimsel, tür (2); isteğe bağlı)')
    ap.add_argument('--kucuk', action='store_true', help='yalnızca sınama: --kucuk ölçümler')
    a = ap.parse_args(argv)
    try:
        return oku(a)
    except Dur as e:
        print(f'DUR: {e}', flush=True)
        return 2


if __name__ == '__main__':
    sys.exit(main())
