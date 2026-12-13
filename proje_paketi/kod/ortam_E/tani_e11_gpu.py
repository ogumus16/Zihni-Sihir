"""
Sürüm 11 ↔ sürüm 10 birebirliğinin ekran kartında bozulduğu yerin tanısı (test_o6_e11.py (1) ekoloji, T4'te KALDI).
Yardımcı; sonuç verisi okumaz, rastgele sınama genomu kullanır (sınama (1) ile aynı kurulum).

Kullanım:  python tani_e11_gpu.py            # varsayılan XLA ayarları
           python tani_e11_gpu.py --det      # XLA_FLAGS=--xla_gpu_deterministic_ops=true ile
Soru: (a) sürüm 10 kendisiyle (iki ayrı derleme) birebir mi? (b) sürüm 11 (bayraklar kapalı) ile sürüm 10 ilk hangi
adımda ve hangi durum anahtarında ayrılıyor, o adımda doğum var mı, fark ne büyüklükte?
"""
import os, sys
if '--det' in sys.argv:
    os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') + ' --xla_gpu_deterministic_ops=true').strip()
import numpy as np
import jax
import o6_jax_e as oe, o6_jax_e_v10 as o10, o6_degerC as dc

ADIM, PARCA = 2000, 50


def genom(p, tohum=1, olcek=0.5):   # test_o6_e11.genom ile aynı
    D = dc.duzen(p); rng = np.random.default_rng(tohum)
    th = rng.normal(0, olcek, len(D['serbest']['bellekli'])).astype(np.float32)
    return dc.tam_genom(p, D, 'bellekli', th)


def fonk(mod, q, n):
    eng = mod.make_engine(q)
    return jax.jit(lambda s: eng['chunk'](s, n))


def fark(a, b):
    ks = sorted(set(a) & set(b)); out = {}
    for k in ks:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        if not np.array_equal(x, y):
            out[k] = float(np.max(np.abs(x.astype(np.float64) - y.astype(np.float64)))) if x.dtype.kind in 'fiu' else -1.0
    return out


dev = jax.devices()[0]
print(f"jax {jax.__version__}, kart {getattr(dev, 'device_kind', '?')}, XLA_FLAGS='{os.environ.get('XLA_FLAGS', '')}'", flush=True)
for lam in (1 / 256, 4.0):
    p = dc.params(lam, kucuk=True); q = dict(p, nmax=600, n0=150, condition='0')
    # (a) sürüm 10 kendisiyle: iki ayrı derleme, 2000 adım
    s0 = o10.init_state(q, 5)
    a1, _ = fonk(o10, q, ADIM)(s0); a2, _ = fonk(o10, q, ADIM)(s0)
    f = fark(a1, a2)
    print(f'[λ={lam:g}] (a) sürüm 10 ↔ sürüm 10 (iki derleme, {ADIM} adım): ' + ('birebir' if not f else f'FARKLI {sorted(f)}'), flush=True)
    # (b) sürüm 11 ↔ sürüm 10: {PARCA} adımlık parçalarla ilk farklı parça, sonra adım adım
    f10, f11 = fonk(o10, q, PARCA), fonk(oe, q, PARCA)
    g10, g11 = fonk(o10, q, 1), fonk(oe, q, 1)
    s10, s11 = o10.init_state(q, 5), oe.init_state(q, 5)
    t = 0; bulundu = False
    while t < ADIM:
        n10, _ = f10(s10); n11, _ = f11(s11)
        if fark(n10, n11):
            u10, u11 = s10, s11
            for i in range(PARCA):
                v10, _ = g10(u10); v11, _ = g11(u11); ff = fark(v10, v11)
                if ff:
                    dogum = int(v10['births']) - int(u10['births'])
                    print(f'[λ={lam:g}] (b) ilk fark adım {t + i + 1}: anahtarlar (en büyük |fark|) '
                          + ', '.join(f'{k} {v:.2e}' for k, v in sorted(ff.items(), key=lambda z: -z[1])[:8])
                          + f'; bu adımda doğum {dogum}, canlı {int(np.asarray(u10["alive"]).sum())}', flush=True)
                    bulundu = True; break
                u10, u11 = v10, v11
            if not bulundu:
                print(f'[λ={lam:g}] (b) {t}–{t + PARCA} parçasında fark var, tek adımlık derlemede yok (derleme farkı)', flush=True)
                bulundu = True
            break
        s10, s11, t = n10, n11, t + PARCA
    if not bulundu:
        print(f'[λ={lam:g}] (b) {PARCA} adımlık parçalarla {ADIM} adımda fark yok', flush=True)
    # (c) tek parça 2000 adım (sınama (1)'in kendisi)
    b10, _ = fonk(o10, q, ADIM)(o10.init_state(q, 5)); b11, _ = fonk(oe, q, ADIM)(oe.init_state(q, 5))
    f = fark(b10, b11)
    print(f'[λ={lam:g}] (c) sürüm 11 ↔ sürüm 10, tek parça {ADIM} adım: ' + ('birebir' if not f else f'FARKLI ({len(f)} anahtar)'), flush=True)
