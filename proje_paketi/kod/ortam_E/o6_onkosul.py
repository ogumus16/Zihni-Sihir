"""
Ö6 – 1b-bellek: rekabet ön koşulu (KAR-06) analizi. Sürüm 2, 3 Aralık 2026 (sürüm 1: 1 Aralık 2026, `e1a44d6fb09a7e41`).
Sürüm 2 (§24.40 E, F5; Gemini 7 Mesaj 3): kendisiyle yarışın kayıtları da seriden doğrulanır; eski kuralın eşiği
kayıtlı r_1000adim yerine seriden hesaplanır. Karar mantığı değişmedi: geçerli girdide çıktı sürüm 1 ile birebir (sınanır).
Sürüm 1 ve sürüm 2 L3 rekabet çıktısı açılmadan yazılıp kilitlendi (sürüm 2: red team 18, §24.41).
Kayıt: o6_deney_tasarimi.md §24.37 D (AS-28, Sınıf 2) ve G karar 4; açıklamalar §24.38; sürüm 2 gunluk/24_40.md E, 24_41.md.
Yalnızca o6_degerC.py'nin yazdığı rekabet_<λ>.json dosyasını okur;
motoru çalıştırmaz, yeni koşu gerektirmez, jax gerektirmez.

İki kural birlikte hesaplanır (G karar 4: yeni kural birincil, eski kural da raporlanır):

  ESKİ (R16-3, §24.34):
    bellekli–belleksiz değeri  v_i = r_tukenme_oncesi_i  (tanımsızsa r_1000adim_i)
    eşik                       e   = max_j |r_1000adim(kendisiyle)_j|
    geçer                      ⇔  her gölette v_i > e

  YENİ (AS-28, §24.37 D):
    v_i aynı (R16-3'ün bellekli–belleksiz değeri); t*_i bu değerin ölçüldüğü gözlem anı
    r_kendi_j(t)               = _r(nA, nB, n0, t)   kendisiyle yarışın j. göletinde, t anındaki gözlemden
    eşik                       e   = max_i |r_kendi_i(t*_i)|          (ESIK_BICIMI = 'metin'; §24.37 D'nin yazımı)
                               e_i = max_j |r_kendi_j(t*_i)|          (ESIK_BICIMI = 'golet'; §24.38 açıklaması)
    geçer                      ⇔  her gölette v_i > eşik

  t*_i'nin tanımı (TSTAR_BICIMI):
    'metin': tükenme yoksa iki taraf r_1000adim (t* = adim); varsa t* = r_tukenme_oncesi'nin anı
             (o da tanımsızsa r_1000adim, t* = adim).  §24.37 D'nin yazımı.
    'ilke' : t* her zaman v_i'nin ölçüldüğü an. 'metin' ile tek farkı: tükenme yok ama dönem sonunda bir grup
             1–9 canlıdaysa (r_tukenme_oncesi daha erken bir gözlemde). §24.38 açıklaması.

Birincil biçim (§24.38, kullanıcı kararı, L3 çıktısı açılmadan): t* 'ilke', eşik 'golet'. §24.37 D'nin yazımı ('metin'/'metin')
ve öbür iki karışım da her zaman raporlanır; eski kural (R16-3) da.
"""
import argparse, json, math

ESIK_CANLI = 10          # o6_degerC.asama_rekabet: esik
BIRINCIL = dict(tstar='ilke', esik='golet')     # §24.38: kullanıcı kararı, 1 Aralık 2026, L3 çıktısı açılmadan
BICIMLER = [dict(tstar=t, esik=e) for t in ('metin', 'ilke') for e in ('metin', 'golet')]


def _r(nA, nB, n0, t):
    """o6_degerC._r ile birebir aynı (sürüm 6, 3e72c2be3898b961): 1000 adım başına Lenski hızı, 0,5 düzeltmesi."""
    return (math.log(max(nA, 0.5) / n0) - math.log(max(nB, 0.5) / n0)) / (t / 1000)


def _gozlem(seri, t):
    for z, a, b in seri:
        if z == t:
            return a, b
    raise KeyError(f'{t} adımında gözlem yok')


def _son_iki_grup(seri, esik=ESIK_CANLI):
    """asama_rekabet'teki seçimin aynısı: iki grubun da ≥ esik olduğu SON gözlem; yoksa None."""
    ok = [i for i, (_, x, y) in enumerate(seri) if x >= esik and y >= esik]
    return seri[ok[-1]] if ok else None


def _yakin(a, b):
    if isinstance(a, float) and math.isnan(a):
        return isinstance(b, float) and math.isnan(b)
    return abs(a - b) <= 1e-9 * max(1.0, abs(a))


def bb_degeri(k, n0, adim, tstar='metin'):
    """Bir göletin bellekli–belleksiz değeri ve t*. k: rekabet JSON'undaki bir 'tohumlar' öğesi.
    Döner: (v, t*, kaynak). Kayıtlı r değerleri seriden yeniden hesaplanır ve karşılaştırılır."""
    seri = [tuple(x) for x in k['seri']]
    zs, nA, nB = seri[-1]
    if zs != adim:
        raise ValueError(f'tohum {k["tohum"]}: serinin son gözlemi {zs}, beklenen {adim}')
    r_son = _r(nA, nB, n0, adim)
    if not _yakin(r_son, k['r_1000adim']):
        raise ValueError(f'tohum {k["tohum"]}: r_1000adim kayıtla uyuşmuyor ({r_son} / {k["r_1000adim"]})')
    g = _son_iki_grup(seri)
    r_on = _r(g[1], g[2], n0, g[0]) if g else float('nan')
    if not _yakin(r_on, k['r_tukenme_oncesi']):
        raise ValueError(f'tohum {k["tohum"]}: r_tukenme_oncesi kayıtla uyuşmuyor ({r_on} / {k["r_tukenme_oncesi"]})')
    tukenme = min(nA, nB) == 0
    if bool(tukenme) != bool(k['tukenme']):
        raise ValueError(f'tohum {k["tohum"]}: tükenme bayrağı kayıtla uyuşmuyor')
    # R16-3'ün değeri (eski ve yeni kuralda aynı, 'metin' biçiminin tükenmesiz durumu hariç)
    if g is None:
        v, t, kaynak = r_son, adim, 'r_1000adim (r_tukenme_oncesi tanımsız)'
    else:
        v, t, kaynak = r_on, g[0], 'r_tukenme_oncesi'
    if tstar == 'metin' and not tukenme:
        v, t, kaynak = r_son, adim, 'r_1000adim (tükenme yok)'
    elif tstar not in ('metin', 'ilke'):
        raise ValueError(tstar)
    return v, t, kaynak


def eski_kural(bb, kendi):
    n0, adim = bb['n0'], bb['adim']
    vs = [bb_degeri(k, n0, adim, tstar='ilke') for k in bb['tohumlar']]     # R16-3: tükenme bayrağına bakmaz
    e = max(abs(_r(*k['seri'][-1][1:], n0, adim)) for k in kendi['tohumlar'])     # sürüm 2: seriden (kayıt analiz'de doğrulandı)
    return dict(kural='eski (R16-3)', esik=e,
                goletler=[dict(tohum=k['tohum'], deger=v, kaynak=s, gecti=bool(v > e))
                          for k, (v, _, s) in zip(bb['tohumlar'], vs)],
                gecti=all(v > e for v, _, _ in vs))


def yeni_kural(bb, kendi, tstar='metin', esik='metin'):
    n0, adim = bb['n0'], bb['adim']
    tb = [k['tohum'] for k in bb['tohumlar']]; tk = [k['tohum'] for k in kendi['tohumlar']]
    if tb != tk:
        raise ValueError(f'tohumlar eşleşmiyor: {tb} / {tk}')
    for a, b in zip(bb['tohumlar'], kendi['tohumlar']):
        if [x[0] for x in a['seri']] != [x[0] for x in b['seri']]:
            raise ValueError(f'tohum {a["tohum"]}: gözlem takvimleri farklı')
    vs = [bb_degeri(k, n0, adim, tstar) for k in bb['tohumlar']]
    ts = [t for _, t, _ in vs]

    def rk(j, t):
        a, b = _gozlem([tuple(x) for x in kendi['tohumlar'][j]['seri']], t); return _r(a, b, n0, t)
    n = len(vs)
    kendi_t = [[rk(j, ts[i]) for j in range(n)] for i in range(n)]       # kendi_t[i][j] = r_kendi_j(t*_i)
    if esik == 'metin':
        e = max(abs(kendi_t[i][i]) for i in range(n)); es = [e] * n
    elif esik == 'golet':
        es = [max(abs(x) for x in kendi_t[i]) for i in range(n)]
    else:
        raise ValueError(esik)
    gol = [dict(tohum=tb[i], deger=vs[i][0], t_yildiz=ts[i], kaynak=vs[i][2], r_kendi_ayni_tohum=kendi_t[i][i],
                r_kendi_uc_tohum=kendi_t[i], esik=es[i], gecti=bool(vs[i][0] > es[i])) for i in range(n)]
    return dict(kural=f'yeni (AS-28; t*: {tstar}, eşik: {esik})', goletler=gol, gecti=all(g['gecti'] for g in gol))


def analiz(rekabet, n0=100, adim=None):
    """rekabet: o6_degerC.py'nin rekabet_<λ>.json içeriği. n0: grup başına başlangıç klonu (N_KLON)."""
    bb = dict(rekabet['bellekli_belleksiz']); kendi = dict(rekabet['denetim_kendisiyle'])
    if adim is None:
        adim = bb['tohumlar'][0]['seri'][-1][0]
    for d in (bb, kendi):
        d['n0'], d['adim'] = n0, adim
        for k in d['tohumlar']:
            if k['seri'][-1][0] != adim:
                raise ValueError('dönem uzunlukları farklı')
    for k in kendi['tohumlar']:     # sürüm 2: kendisiyle yarışın kayıtları da seriden doğrulanır (r_1000adim, r_tukenme_oncesi, tükenme)
        bb_degeri(k, n0, adim)
    out = dict(eski=eski_kural(bb, kendi),
               yeni={f'{b["tstar"]}/{b["esik"]}': yeni_kural(bb, kendi, **b) for b in BICIMLER},
               birincil=f'{BIRINCIL["tstar"]}/{BIRINCIL["esik"]}', n0=n0, adim=adim)
    out['karar_birincil'] = out['yeni'][out['birincil']]['gecti']
    out['karar_eski'] = out['eski']['gecti']
    out['iki_kural_ayni'] = out['karar_birincil'] == out['karar_eski']
    return out


def main():
    ap = argparse.ArgumentParser(description='Rekabet ön koşulu (KAR-06): eski (R16-3) ve yeni (AS-28) kural')
    ap.add_argument('dosya', help='rekabet_<λ>.json (o6_degerC.py çıktısı)')
    ap.add_argument('--n0', type=int, default=100)
    ap.add_argument('--cikti', default=None, help='sonucu JSON olarak yaz')
    a = ap.parse_args()
    with open(a.dosya) as f:
        r = analiz(json.load(f), a.n0)
    print(f'birincil ({r["birincil"]}): {"GEÇTİ" if r["karar_birincil"] else "GEÇMEDİ"};  '
          f'eski (R16-3): {"GEÇTİ" if r["karar_eski"] else "GEÇMEDİ"}')
    for ad, k in [('eski', r['eski'])] + [(f'yeni {b}', v) for b, v in r['yeni'].items()]:
        print(f'  {ad}:', '; '.join(f'{g["tohum"]}: {g["deger"]:+.4f} > {g.get("esik", k.get("esik")):.4f}'
                                     f'{" (t*=" + str(g["t_yildiz"]) + ")" if "t_yildiz" in g else ""}'
                                     for g in k['goletler']))
    if a.cikti:
        with open(a.cikti, 'w') as f:
            json.dump(r, f, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
