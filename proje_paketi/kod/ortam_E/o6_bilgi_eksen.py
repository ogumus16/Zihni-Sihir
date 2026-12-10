"""Aday eksen ölçümü (§24.21): duyu gürültüsü ızgarasında ΔI. o6_bilgi.py ile aynı ölçüm; evrim yok."""
import json, time, o6_jax_e as E, o6_bilgi as B
IZGARA = (0.025, 0.05, 0.1, 0.2, 0.4)
rap = dict(eksen='sensor_sd', c_decay=0.002, src_R=6, kod=B.kod_ozeti(), sabitler=B.sabitler(), olcumler=[])
t0 = time.time()
for sd in IZGARA:
    p = E.params_1b('E0', c_decay=0.002, src_R=6.0, sensor_sd=sd)
    res = B.kosu(p, B.TOHUMLAR, f'sensor_sd={sd}'); oz = B.ozet(res)
    rap['olcumler'].append(dict(sensor_sd=sd, ozet=oz, tohumlar=res))
    print(f'  -> sensor_sd {sd}: ΔI = {oz["ort"]:.4f} [{oz["alt"]:.4f}; {oz["ust"]:.4f}]', flush=True)
rap['sure_dk'] = round((time.time() - t0) / 60, 1)
json.dump(rap, open('bilgi_eksen_gurultu.json', 'w'), indent=1, ensure_ascii=False, default=float)
print('yazıldı: bilgi_eksen_gurultu.json', rap['sure_dk'], 'dk')
