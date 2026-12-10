"""
Uzun süre devamının analizi (keşif; o6_deney_tasarimi.md §21.1). Ön kayıtlı bir test DEĞİLDİR.
Önceden yazılan beklenti (20 Kasım 2026): 10 tohumdan en çok 1'inde ışıkla üretime geçiş (ışık payı > 0,5).

Örnekleme kayması düzeltmesi (§21.1 notu): kayıt aralığı (10 bin adım) gün uzunluğunun (300) katı değil.
Karşılaştırmalar yalnızca aynı gün evresine düşen kayıtlarla yapılır (adım mod 300 == 0, yani her 30 bin adımda bir).

Kullanım: python o6_uzun_analiz.py --klasor uzun [--kosul 0]
Çıktı: ekrana özet; uzun_analiz.json
"""
import argparse, glob, json, os
import numpy as np

T_DAY = 300


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--klasor', default='uzun'); ap.add_argument('--kosul', default='0')
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.klasor, f"uzun_{a.kosul}_*.json")))
    if not files:
        print('dosya yok:', os.path.join(a.klasor, f"uzun_{a.kosul}_*.json")); return
    out = {}
    print(f"{'tohum':>5} {'son N':>6} {'ışık payı (son)':>15} {'ışık payı (en yüksek)':>21} {'uyku':>6} {'|eta|-|nötr|':>12}")
    for f in files:
        r = json.load(open(f)); s = r['seed']
        log = [l for l in r['log'] if 'photo' in l]
        same = [l for l in log if l['step'] % T_DAY == 0]          # aynı gün evresi
        ph = np.array([l['photo'] for l in log]); last = log[-1]
        out[s] = dict(final_N=r['final_N'], photo_son=float(last['photo']), photo_max=float(ph.max()),
                      gecis=bool(last['photo'] > 0.5), uyku_son=float(last.get('asleep', np.nan)),
                      eta_eksi_notr=float(last['eta'] - last['neutral']),
                      N_ayni_evre=[(l['step'], l['N']) for l in same],
                      photo_ayni_evre=[(l['step'], round(l['photo'], 4)) for l in same])
        print(f"{s:>5} {r['final_N']:>6} {last['photo']:>15.3f} {ph.max():>21.3f} {out[s]['uyku_son']:>6.3f} {out[s]['eta_eksi_notr']:>12.3f}")
    n_gecis = sum(v['gecis'] for v in out.values())
    print(f"\nIşıkla üretime geçen tohum: {n_gecis}/{len(out)}  (önceden yazılan beklenti: en çok 1)")
    print("Beklenti " + ("TUTTU" if n_gecis <= 1 else "TUTMADI") + " (keşif; ön kayıtlı test değil)")
    # aynı gün evresinde nüfus eğilimi: ilk ve son çeyrek ortalamaları
    for s, v in out.items():
        n = np.array([x[1] for x in v['N_ayni_evre']], float)
        if len(n) >= 8:
            q = len(n) // 4
            v['N_ilk_ceyrek'] = float(n[:q].mean()); v['N_son_ceyrek'] = float(n[-q:].mean())
    json.dump(dict(kosul=a.kosul, gecis_sayisi=n_gecis, beklenti_en_cok=1, tohumlar=out),
              open('uzun_analiz.json', 'w'), indent=1, default=float)
    print('uzun_analiz.json yazıldı')


if __name__ == '__main__':
    main()
