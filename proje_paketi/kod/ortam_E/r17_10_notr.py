"""
Ö6 – 1b-bellek: R17-10 denetimi (c kuralının nüfus düzeyinde ampirik denetimi). 3 Aralık 2026.
Belirtim veriden önce yazıldı: belgeler/gunluk/24_42.md A1. Kural §24.40 B (kilitli):
  Kademe 1 nötr geninin 1 M adımdaki ortalama |nötr| değeri m;  0,85 <= m <= 3,4  ->  c = 8,59 kilitli;
  değilse c kuralı geçersiz (yeni kayıt).
Girdi: Kademe 1 ana testi, koşul 0, tohum 1–30 (sonuclar3b/0_<s>.json). İ ve S yalnızca betimsel.
Motoru çalıştırmaz; jax gerektirmez (NumPy yalnızca npz birebirlik denetimi için).

Kullanım:  python r17_10_notr.py --klasor <sonuclar3b> [--cikti r17_10_sonuc.json]
"""
import argparse, glob, hashlib, json, math, os, statistics

ADIM = 1_000_000
ALT, UST = 0.85, 3.4
MIN_TOHUM = 27
MUT_SD = 0.05
OZETLER = {'o6_jax.py': '3003edfee6bbb0a0', 'o6_kademe1.py': '1cbec5d3da7f0aa3', 'o6_colab.py': '4f4348e66e249c8b'}


def notr_sutunu(H=4, I_IN=8, N_OUT=3):
    """o6_kademe1.layout ile aynı sıra; nötr gen son sütun."""
    sizes = [H * I_IN, H * H, H, H, N_OUT * (I_IN + H), N_OUT, 1, 1, 1, 1, 1, 1]
    return sum(sizes) - 1


def denetle_ozetler(klasor, kosul):
    dosyalar = sorted(glob.glob(os.path.join(klasor, f'calistirma_bilgisi_{kosul}_*.json')))
    if not dosyalar:
        raise SystemExit(f'{kosul}: çalıştırma bilgisi yok')
    for f in dosyalar:
        h = json.load(open(f, encoding='utf-8'))['hashes']
        for ad, ozet in OZETLER.items():
            if h[ad][:16] != ozet:
                raise SystemExit(f'{os.path.basename(f)}: {ad} özeti {h[ad][:16]}, beklenen {ozet}')
    return [os.path.basename(f) for f in dosyalar]


def kosul_degerleri(klasor, kosul, npz_denetim=True):
    satirlar, disarida = [], []
    for s in range(1, 31):
        f = os.path.join(klasor, f'{kosul}_{s}.json')
        if not os.path.exists(f):
            disarida.append(dict(tohum=s, neden='dosya yok')); continue
        r = json.load(open(f, encoding='utf-8'))
        if r.get('condition') != kosul or r.get('seed') != s:
            raise SystemExit(f'{f}: koşul/tohum alanı uyuşmuyor')
        kay = [x for x in r['log'] if x.get('step') == ADIM]
        if r.get('extinct') or len(kay) != 1:
            disarida.append(dict(tohum=s, neden='tükendi' if r.get('extinct') else f'{ADIM} kaydı {len(kay)} adet')); continue
        k = kay[0]
        sat = dict(tohum=s, notr=float(k['neutral']), gen=float(k.get('gen', float('nan'))), N=int(k['N']))
        sat['beklenen'] = MUT_SD * math.sqrt(ADIM / sat['gen']) * math.sqrt(2 / math.pi) if sat['gen'] > 0 else float('nan')
        if npz_denetim:
            import numpy as np
            fz = os.path.join(klasor, f'{kosul}_{s}.npz')
            G = np.load(fz)['G']
            if G.shape[1] != notr_sutunu() + 1:
                raise SystemExit(f'{fz}: genom uzunluğu {G.shape[1]}, beklenen {notr_sutunu() + 1}')
            sat['notr_npz'] = float(np.abs(G[:, notr_sutunu()]).mean())
            sat['npz_N'] = int(G.shape[0])
            # npz son durumdan yazılır; son log kaydı da 1 M adımda olmalı
            sat['son_log_adim'] = int(r['log'][-1]['step'])
        satirlar.append(sat)
    return satirlar, disarida


def ozet(satirlar):
    v = [x['notr'] for x in satirlar]
    b = [x['beklenen'] for x in satirlar if math.isfinite(x['beklenen'])]
    g = [x['gen'] for x in satirlar if math.isfinite(x['gen'])]
    return dict(n=len(v), ortalama=statistics.fmean(v), sd=statistics.stdev(v) if len(v) > 1 else float('nan'),
                en_kucuk=min(v), ortanca=statistics.median(v), en_buyuk=max(v),
                beklenen_ort=statistics.fmean(b) if b else float('nan'),
                gen_ort=statistics.fmean(g) if g else float('nan'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--klasor', required=True)
    ap.add_argument('--cikti', default=None)
    a = ap.parse_args()
    out = dict(kural='§24.40 B; belirtim 24_42.md A1', aralik=[ALT, UST], adim=ADIM)
    out['calistirma_bilgisi'] = denetle_ozetler(a.klasor, '0')
    # karar: koşul 0
    sat0, dis0 = kosul_degerleri(a.klasor, '0')
    oz0 = ozet(sat0)
    out['kosul_0'] = dict(ozet=oz0, tohumlar=sat0, disarida=dis0)
    if oz0['n'] < MIN_TOHUM:
        out['karar'] = f'DENETİM YAPILAMADI (geçerli tohum {oz0["n"]} < {MIN_TOHUM}); yeni kayıt'
    else:
        out['karar'] = ('GEÇTİ: c = 8,59 kilitli' if ALT <= oz0['ortalama'] <= UST
                        else 'GEÇMEDİ: c kuralı geçersiz; yeni kayıt')
    # birebirlik (betimsel denetim)
    farklar = [abs(x['notr'] - x['notr_npz']) for x in sat0 if 'notr_npz' in x and x['son_log_adim'] == ADIM]
    out['npz_birebirlik_en_buyuk_fark'] = max(farklar) if farklar else None
    # betimsel: İ ve S
    for k in ('I', 'S'):
        try:
            denetle_ozetler(a.klasor, k)
            s, d = kosul_degerleri(a.klasor, k, npz_denetim=False)
            out[f'kosul_{k}_betimsel'] = dict(ozet=ozet(s) if s else None, disarida=d)
        except SystemExit as e:
            out[f'kosul_{k}_betimsel'] = dict(hata=str(e))
    print(f"Koşul 0: n = {oz0['n']}, ortalama |nötr| = {oz0['ortalama']:.4f} (sd {oz0['sd']:.4f}; "
          f"en küçük {oz0['en_kucuk']:.3f}, ortanca {oz0['ortanca']:.3f}, en büyük {oz0['en_buyuk']:.3f})")
    print(f"  aralık [{ALT}; {UST}] -> {out['karar']}")
    print(f"  betimsel: ortalama gen {oz0['gen_ort']:.1f}, kendi gen'iyle beklenen ort. {oz0['beklenen_ort']:.4f}; "
          f"npz birebirlik en büyük fark {out['npz_birebirlik_en_buyuk_fark']}")
    if dis0: print('  dışarıda:', dis0)
    for k in ('I', 'S'):
        b = out[f'kosul_{k}_betimsel']
        if b.get('ozet'):
            o = b['ozet']; print(f"  betimsel {k}: n = {o['n']}, ortalama |nötr| = {o['ortalama']:.4f}, ortalama gen {o['gen_ort']:.1f}")
        else:
            print(f"  betimsel {k}:", b)
    if a.cikti:
        with open(a.cikti, 'w', encoding='utf-8') as f:
            json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
