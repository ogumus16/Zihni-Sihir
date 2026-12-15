"""
Ö6 – 1b-bellek: A1 okuması (§24.78 A2; hücre §24.85 B). Sürüm 1, 15 Aralık 2026. Yardımcı; birincil veri üretmez.
A0B0 genomlarının zincir ortamındaki (jax X) T4 ölçümünü 13 Aralık T4 ölçümüyle (jax 0.11.1; sonuclar/A0B0_T4) karşılaştırır.

Kural (§24.78 A2; değiştirilmez): §24.64 F aynen (ε = 0,05, eşleşmiş jackknife-t %90 ve Bonferroni, sınıflama, karar).
olcum_A0B0_T4.py'nin lam_oku() ve karar() işlevleri DEĞİŞTİRİLMEDEN kullanılır (özet denetlenir); onun 'L4' / 'T4' adları
burada 'taban' (13 Aralık) ve 'yeni' (jax X) diye yeniden adlandırılır, sayılar aynı.
Taban her durumda yeni ölçümdür; karar yalnızca raporlanır. 'fark_var' ise §24.65 B'nin karşılığı (ileti; uygulama
kullanıcının hücresinde). Bayt düzeyinde karşılaştırma karsilastir_kart.py ile (betimsel; kart sınaması değildir, §24.76 C2).

Ön koşullar (bütünlük; tutmazsa DUR, §24.81 E): iki klasörde yedi λ (--kucuk dışında); her dosyada 12 tohum ve üç ölçü;
girdi özeti diskteki df_lam ile aynı; kod özetleri iki tarafta aynı ve beklenen; her klasörde künye tek (jax, kart, XLA);
iki tarafta kart 'Tesla T4' ve XLA_FLAGS deterministik; yeni ölçümün jax'ı --jax ile verilen X. İki tarafın jax'ı aynıysa
karşılaştırma anlamsızdır (§24.78 A2): yalnızca not edilir, çıkış 0.
Kullanım: python okuma_A1.py --taban <sonuclar/A0B0_T4> --yeni <sonuclar/A0B0_T4_jaxX> --girdi <es_v3> --jax X
Çıktı: <yeni>/okuma_A1.json ve ekranda tablo. Çıkış kodu: 0 okundu (ya da anlamsız); 2 DUR.
"""
import argparse, datetime, hashlib, json, os, sys

SURUM = 1
BEKLENEN = {'olcum_A0B0_T4.py': 'ce610a4905b0f14e', 'karsilastir_kart.py': '1418c40ad8896e96'}
KOD_OLCUM = {'o6_jax_e_v10.py': 'feddeaec49eec69c', 'o6_degerC.py': '3e72c2be3898b961', 'o6_kademe1.py': '1cbec5d3da7f0aa3',
             'olcum_A0B0_T4.py': 'ce610a4905b0f14e'}          # ölçüm künyesindeki kod (olcum_A0B0_T4.olc)
OLCULER = ('G_bellekli', 'G_belleksiz', 'G_ozgun')
LAMBDALAR = (1 / 1024, 1 / 256, 1 / 64, 1 / 16, 1 / 4, 1.0, 4.0)
LAM_TOLERANS = 1e-5
KART = 'Tesla T4'
DET_BAYRAK = '--xla_gpu_deterministic_ops=true'
SONUC_ILETISI = {
    'fark_yok': 'Taban yeni ölçüm (her durumda; §24.78 A2).',
    'esdegerlik_gosterilemedi': 'Taban yeni ölçüm (her durumda; §24.78 A2). Eşdeğerlik gösterilemedi; yalnızca raporlanır.',
    'fark_var': ("§24.65 B'nin karşılığı (§24.78 A2): A0B0 zincirin ortamında ES dahil yeniden koşulur ve zincir tabanı olur. "
                 "Tanılar (T1, T3, T2 × 'kopya') eski genomlarla kalır (D-015 m. 4; N-036 m. 2). T1'in referansı yine bu "
                 "ölçümdür (§24.80 B)."),
}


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


def kod_yukle():
    d = os.path.dirname(os.path.abspath(__file__))
    for f, h in BEKLENEN.items():
        yol = os.path.join(d, f)
        if not os.path.exists(yol) or ozet(yol) != h:
            raise Dur(f'{f} özeti {ozet(yol) if os.path.exists(yol) else "YOK"}, beklenen {h}')
    sys.path.insert(0, d)
    import olcum_A0B0_T4 as OL
    import karsilastir_kart as KK
    return OL, KK


def klasor_yukle(klasor, ad, kucuk):
    if not klasor or not os.path.isdir(klasor):
        raise Dur(f'{ad} klasörü yok: {klasor!r}')
    out = {}
    for f in sorted(os.listdir(klasor)):
        if f.startswith('olcum_lam') and f.endswith('.json'):
            with open(os.path.join(klasor, f)) as h:
                d = json.load(h)
            eks = [k for k in OLCULER + ('kunye', 'lam', 'girdi_ozet', 'bitis_utc') if k not in d]
            if eks:
                raise Dur(f'{ad} {f}: zorunlu alan eksik {eks}')
            eksk = [k for k in ('jax', 'device_kind', 'xla_flags', 'kod', 'kucuk', 'baslama_utc') if k not in d['kunye']]
            if eksk:
                raise Dur(f'{ad} {f}: künye alanı eksik {eksk}')
            out[eslem(float(d['lam']))] = d
    if not out:
        raise Dur(f'{ad} klasöründe olcum_lam*.json yok: {klasor}')
    if not kucuk and sorted(out) != sorted(LAMBDALAR):
        raise Dur(f'{ad}: yedi λ yok ({[et(x) for x in sorted(out)]})')
    return out


def denetle(T, Y, girdi, jax_x, kucuk):
    """Bütünlük denetimleri; döner: (kunye_taban, kunye_yeni). Tutmazsa Dur."""
    if sorted(T) != sorted(Y):
        raise Dur(f'λ kümeleri farklı: {[et(x) for x in sorted(T)]} / {[et(x) for x in sorted(Y)]}')
    if not girdi or not os.path.isdir(girdi):
        raise Dur(f'girdi klasörü yok: {girdi!r}')
    for lam in T:
        df = os.path.join(girdi, f'df_{et(lam)}.json')
        if not os.path.exists(df):
            raise Dur(f'{df} yok')
        oz = ozet(df)
        for ad, X in (('taban', T), ('yeni', Y)):
            d = X[lam]
            if d['girdi_ozet'] != oz:
                raise Dur(f'{ad} {et(lam)}: girdi özeti {d["girdi_ozet"]}, diskte {oz}')
            if bool(d['kunye']['kucuk']) != bool(kucuk):
                raise Dur(f'{ad} {et(lam)}: --kucuk ölçüm (künye kucuk={d["kunye"]["kucuk"]})')
            for k in OLCULER:
                if len(d[k]) != 12:
                    raise Dur(f'{ad} {et(lam)} {k}: {len(d[k])} tohum (12 olmalı)')
    kunyeler = {}
    for ad, X in (('taban', T), ('yeni', Y)):
        k = {json.dumps({a: d['kunye'][a] for a in ('jax', 'device_kind', 'xla_flags', 'kod')}, sort_keys=True)
             for d in X.values()}
        if len(k) != 1:
            raise Dur(f"{ad}: λ'lar farklı künyelerle ölçülmüş ({len(k)} künye)")
        kunyeler[ad] = json.loads(k.pop())
    kt, ky = kunyeler['taban'], kunyeler['yeni']
    if kt['kod'] != ky['kod']:
        raise Dur(f"kod özetleri farklı: taban {kt['kod']} / yeni {ky['kod']}")
    if not kucuk and ky['kod'] != KOD_OLCUM:
        raise Dur(f"ölçüm kodu beklenen değil: {ky['kod']} (beklenen {KOD_OLCUM})")
    if not kucuk:
        for ad, k in (('taban', kt), ('yeni', ky)):
            if k['device_kind'] != KART:
                raise Dur(f"{ad}: kart {k['device_kind']!r} (beklenen {KART!r}; tür (1) karşılaştırma)")
            if DET_BAYRAK not in str(k['xla_flags']).split():
                raise Dur(f"{ad}: XLA_FLAGS {k['xla_flags']!r} ({DET_BAYRAK} yok)")
    if jax_x is not None and ky['jax'] != jax_x:
        raise Dur(f"yeni ölçümün jax'ı {ky['jax']!r}, J0'ın X'i {jax_x!r} (KAR-07 koşulu 1)")
    return kt, ky


def oku(a):
    OL, KK = kod_yukle()
    T = klasor_yukle(a.taban, 'taban', a.kucuk)
    Y = klasor_yukle(a.yeni, 'yeni', a.kucuk)
    kt, ky = denetle(T, Y, a.girdi, a.jax, a.kucuk)
    zaman = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    kod = {f: ozet(os.path.join(os.path.dirname(os.path.abspath(__file__)), f)) for f in BEKLENEN} | \
          {'okuma_A1.py': ozet(os.path.abspath(__file__))}
    hedef = os.path.join(a.yeni, 'okuma_A1.json')
    if kt['jax'] == ky['jax']:
        s = dict(kural='§24.78 A2', surum=SURUM, karar='anlamsiz_ayni_jax', kunye_taban=kt, kunye_yeni=ky, kod=kod,
                 zaman_utc=zaman, ileti="İki ölçümün jax sürümü aynı: karşılaştırma anlamsız (§24.78 A2); yalnızca not "
                                     "edilir. Taban yeni ölçüm.")
        with open(hedef, 'w') as f:
            json.dump(s, f, ensure_ascii=False, indent=1)
        print(f"NOT: jax aynı ({ky['jax']}); karşılaştırma anlamsız (§24.78 A2). Taban yeni ölçüm.")
        return 0
    tablo = {}
    for lam in sorted(T):
        v = OL.lam_oku(T[lam], Y[lam])
        for ad in ('dF', 'dF_ozgun'):
            v[ad]['taban'] = v[ad].pop('L4'); v[ad]['yeni'] = v[ad].pop('T4')
        tablo[lam] = v
    karar = OL.karar([v['sinif'] for v in tablo.values()])
    def kk(X):   # karsilastir_kart --kucuk ölçümü reddeder; sınamada (yalnızca --kucuk) künye bayrağı kopyada kaldırılır
        return {l: dict(X[l], lam=l, kunye=dict(X[l]['kunye'], kucuk=False) if a.kucuk else X[l]['kunye']) for l in X}
    bayt = KK.karsilastir(kk(T), kk(Y))
    s = dict(kural='§24.78 A2 (§24.64 F aynen)', surum=SURUM, EPS=OL.EPS, kunye_taban=kt, kunye_yeni=ky, kod=kod,
             tablo={et(l): v for l, v in tablo.items()}, karar=karar, ileti=SONUC_ILETISI[karar],
             bayt_betimsel=dict(hepsi_birebir=bayt['hepsi_birebir'], en_buyuk_mutlak=bayt['en_buyuk_mutlak'],
                                tablo=bayt['tablo']),
             bayt_notu=(f"jax {kt['jax']} → {ky['jax']} arasında bu kodda bayt birebirliği (kart sınaması değildir, §24.76 C2)"
                        if bayt['hepsi_birebir'] else 'bayt düzeyinde birebir değil (betimsel)'),
             zaman_utc=zaman)
    with open(hedef, 'w') as f:
        json.dump(s, f, ensure_ascii=False, indent=1)
    print(f"taban: jax {kt['jax']}, {kt['device_kind']}, XLA '{kt['xla_flags']}'")
    print(f"yeni:  jax {ky['jax']}, {ky['device_kind']}, XLA '{ky['xla_flags']}'")
    print(f"{'λ':>9} | {'ΔF taban':>8} {'ΔF yeni':>8} {'D':>8} {'GA90 (jk-t)':>18} {'GA Bonf.':>18} | sınıf (ΔF / özgün)")
    for l, v in tablo.items():
        x = v['dF']
        print(f"{l:9.6g} | {x['taban']:8.4f} {x['yeni']:8.4f} {x['D']:+8.4f} [{x['GA90'][0]:+.4f}; {x['GA90'][1]:+.4f}] "
              f"[{x['GA_bonferroni'][0]:+.4f}; {x['GA_bonferroni'][1]:+.4f}] | {x['sinif']} / {v['dF_ozgun']['sinif']}")
    print(f"karar (§24.64 F4): {karar}\n{SONUC_ILETISI[karar]}")
    print(f"bayt (betimsel): {s['bayt_notu']}; en büyük mutlak fark {bayt['en_buyuk_mutlak']:.3e}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--taban', required=True, help='13 Aralık T4 ölçümü (sonuclar/A0B0_T4)')
    ap.add_argument('--yeni', required=True, help='jax X ile A1 ölçümü (sonuclar/A0B0_T4_jaxX)')
    ap.add_argument('--girdi', required=True, help='A0B0 df_lam*.json klasörü (es_v3)')
    ap.add_argument('--jax', default=None, help="J0'ın X'i; verilirse yeni ölçümün jax'ı bununla aynı olmalı")
    ap.add_argument('--kucuk', action='store_true', help='yalnızca sınama: --kucuk ölçümler, λ kümesi serbest')
    a = ap.parse_args(argv)
    try:
        return oku(a)
    except Dur as e:
        print(f'DUR: {e}', flush=True)
        return 2


if __name__ == '__main__':
    sys.exit(main())
