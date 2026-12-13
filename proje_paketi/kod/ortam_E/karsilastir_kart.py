"""
İki kartta yapılmış A0B0 ölçümünün doğrudan karşılaştırması (§24.73; betimsel, karar vermez; birincil veri üretmez).
olcum_A0B0_T4.py --asama olc'nin yazdığı olcum_lam<λ>.json dosyalarını iki klasörden okur (A: taban, B: aday kart).

Kullanım: python karsilastir_kart.py --taban <A0B0_T4 klasörü> --aday <A0B0_A100 klasörü> [--cikti <json>]

Her λ ve her ölçü (G_bellekli, G_belleksiz, G_ozgun; 12 tohum) için:
  * bayt düzeyinde aynı mı (float değerler birebir eşit),
  * en büyük mutlak fark ve en büyük göreli fark (|Δ| / max(|taban|, 1e-12)),
  * λ başına süre (dakika; künyedeki başlama ve bitiş zamanlarından, ardışık bitişler arası).
Önce iki tarafın künyesindeki kod özetlerinin ve girdi özetlerinin aynı olduğunu denetler; değilse durur.
Sonuç verisi (ΔF) hesaplamaz; ΔF okuması olcum_A0B0_T4.py --asama oku ile (§24.64 F kuralı).
"""
import argparse, datetime, json, os, sys
import numpy as np

OLCULER = ('G_bellekli', 'G_belleksiz', 'G_ozgun')


def yukle(klasor):
    out = {}
    for f in sorted(os.listdir(klasor)):
        if f.startswith('olcum_lam') and f.endswith('.json'):
            with open(os.path.join(klasor, f)) as h:
                d = json.load(h)
            out[float(d['lam'])] = d
    return out


def zaman(s):
    return datetime.datetime.fromisoformat(s)


def sureler(d):
    """λ → dakika. Ölçüm λ'ları sırayla yaptığı için her λ'nın süresi önceki bitişten (ilki başlamadan) kendi bitişine.
    Kayıt noktasından devam edilmişse (başlama farklı) o λ'nın süresi kendi oturumunun başlamasından ölçülür."""
    out = {}
    for lam, x in sorted(d.items(), key=lambda kv: kv[1]['bitis_utc']):
        bas = zaman(x['kunye']['baslama_utc'])
        onceki = [zaman(y['bitis_utc']) for y in d.values()
                  if y['kunye']['baslama_utc'] == x['kunye']['baslama_utc'] and y['bitis_utc'] < x['bitis_utc']]
        t0 = max(onceki) if onceki else bas
        out[lam] = (zaman(x['bitis_utc']) - t0).total_seconds() / 60
    return out


def karsilastir(A, B):
    if sorted(A) != sorted(B):
        sys.exit(f'DUR: λ kümeleri farklı: {sorted(A)} / {sorted(B)}')
    for lam in A:
        if A[lam]['girdi_ozet'] != B[lam]['girdi_ozet']:
            sys.exit(f'DUR: λ={lam:g} girdi özeti farklı')
        if A[lam]['kunye']['kod'] != B[lam]['kunye']['kod']:
            sys.exit(f'DUR: λ={lam:g} kod özetleri farklı')
        if A[lam]['kunye']['kucuk'] or B[lam]['kunye']['kucuk']:
            sys.exit('DUR: --kucuk ölçüm karşılaştırılmaz')
    sA, sB = sureler(A), sureler(B)
    tablo = {}
    for lam in sorted(A):
        satir = {}
        for k in OLCULER:
            a = np.asarray(A[lam][k], np.float64); b = np.asarray(B[lam][k], np.float64)
            if a.shape != b.shape:
                sys.exit(f'DUR: λ={lam:g} {k} boyları farklı')
            fark = np.abs(b - a)
            satir[k] = dict(birebir=bool(np.array_equal(a, b)), en_buyuk_mutlak=float(fark.max()),
                            en_buyuk_goreli=float((fark / np.maximum(np.abs(a), 1e-12)).max()))
        satir['sure_dk'] = dict(taban=sA[lam], aday=sB[lam])
        tablo[f'lam{lam:g}'] = satir
    kA = {k: A[min(A)]['kunye'].get(k) for k in ('jax', 'device_kind', 'xla_flags')}
    kB = {k: B[min(B)]['kunye'].get(k) for k in ('jax', 'device_kind', 'xla_flags')}
    hepsi = all(v[k]['birebir'] for v in tablo.values() for k in OLCULER)
    return dict(kunye_taban=kA, kunye_aday=kB, tablo=tablo, hepsi_birebir=hepsi,
                en_buyuk_mutlak=max(v[k]['en_buyuk_mutlak'] for v in tablo.values() for k in OLCULER),
                toplam_sure_dk=dict(taban=sum(sA.values()), aday=sum(sB.values())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--taban', required=True); ap.add_argument('--aday', required=True); ap.add_argument('--cikti', default='')
    a = ap.parse_args()
    s = karsilastir(yukle(a.taban), yukle(a.aday))
    if a.cikti:
        with open(a.cikti, 'w') as f:
            json.dump(s, f, ensure_ascii=False, indent=1)
    print(f"taban: {s['kunye_taban']}\naday:  {s['kunye_aday']}")
    print(f"{'λ':>12} | " + ' | '.join(f'{k:>24}' for k in OLCULER) + ' | süre dk (taban / aday)')
    for l, v in s['tablo'].items():
        print(f'{l:>12} | ' + ' | '.join(f"{'birebir' if v[k]['birebir'] else 'FARKLI'} {v[k]['en_buyuk_mutlak']:9.2e}  {v[k]['en_buyuk_goreli']:8.1e}"
                                          for k in OLCULER) + f" | {v['sure_dk']['taban']:.1f} / {v['sure_dk']['aday']:.1f}")
    print(f"hepsi birebir: {s['hepsi_birebir']}; en büyük mutlak fark {s['en_buyuk_mutlak']:.3e}; "
          f"toplam süre {s['toplam_sure_dk']['taban']:.1f} / {s['toplam_sure_dk']['aday']:.1f} dk")


if __name__ == '__main__':
    main()
