"""Algısal sayım ölçeği ekseninde ΔI (§24.24 madde 6; ızgara veriden önce sabit). Evrim yok."""
import json, time, numpy as np, o6_jax_e as E, o6_bilgi as B
IZGARA = (1 / 256, 1 / 64, 1 / 16, 1 / 4, 1.0, 4.0)
taban = E.params_1b('E0', c_decay=0.002, src_R=6.0); KU = E.kappa_ref(taban)
rap = dict(eksen='perc_scale', kappa_u=KU, kod=B.kod_ozeti(), sabitler=B.sabitler(), olcumler=[])
t0 = time.time()
for ad, kw in [('başvuru (sürüm 5)', {})] + [(f'λ={l:g}', dict(uptake_kappa=KU, perc_scale=l)) for l in IZGARA]:
    p = dict(taban, **kw)
    res = B.kosu(p, B.TOHUMLAR, ad); oz = B.ozet(res)
    T4 = float(np.mean([r['dI'][4] for r in res])); T8 = float(np.mean([r['dI'][8] for r in res]))
    yakin = [sum(v['dI'] * v['n'] for k, v in r['uzaklik_katmanlari'].items() if k in ('0-10', '10-20')) /
             max(sum(v['n'] for k, v in r['uzaklik_katmanlari'].items() if k in ('0-10', '10-20')), 1) for r in res]
    rap['olcumler'].append(dict(ad=ad, ayar=kw, ozet=oz, T4=T4, T8=T8, yakin_0_20=float(np.mean(yakin)), tohumlar=res))
    print(f'  -> {ad}: ΔI(32) {oz["ort"]:.4f} [{oz["alt"]:.4f}; {oz["ust"]:.4f}]  T4 {T4:.4f}  T8 {T8:.4f}  0–20 hücre {np.mean(yakin):.3f}', flush=True)
rap['sure_dk'] = round((time.time() - t0) / 60, 1)
json.dump(rap, open('bilgi_lambda.json', 'w'), indent=1, ensure_ascii=False, default=float)
print('yazıldı: bilgi_lambda.json', rap['sure_dk'], 'dk')
