"""
Ortam modülü E için hız ölçümü (o6_deney_tasarimi.md §24.16 F-3, F-4). Sonuç verisi üretmez.

1) Evrimli koşu hızı: 1b ayarında (mağara, 128x128x8) toplu çalıştırma, farklı toplu boyutlarında.
2) Değerlendirme hızı (ES için): 100 klonluk, üremesiz göletlerin toplu çalıştırılması.
3) Kademe 1-R karşılaştırması: gölet, 128x128x32.

Kullanım: XLA_PYTHON_CLIENT_PREALLOCATE=false python o6_hiz_e.py
Çıktı: ekrana tablo; hiz_e.json
"""
import json, time
import numpy as np
import jax
import o6_jax_e as oe


def olc(p, batch, steps=200, no_repro=False, n_clone=None):
    eng = oe.cached_engine(p, no_repro=no_repro)
    states = []
    for i in range(batch):
        if n_clone:
            lay, GL = oe.layout(p['H']); G = np.random.default_rng(i).normal(0, p['init_sd'], (n_clone, GL))
            states.append(oe.init_state(p, 100 + i, G_init=G))
        else:
            states.append(oe.init_state(p, 100 + i))
    st = oe.stack_states(states)
    f = jax.jit(jax.vmap(lambda s: eng['chunk'](s, steps)))
    st2, _ = f(st); jax.block_until_ready(st2['E'])          # derleme
    t = time.time(); st2, _ = f(st); jax.block_until_ready(st2['E']); dt = time.time() - t
    return dt / steps * 1000, dt / steps / batch * 1000      # ms/adım (toplu), ms/adım/koşu


def main():
    print('aygıt:', jax.devices())
    res = {}
    p1b = oe.params_1b('E1', speed=0.05)
    print('\n1) Evrimli koşu (1b, 128x128x8)')
    for b in [1, 4, 8, 16, 32]:
        try:
            ms, per = olc(p1b, b); res[f'1b_evrim_b{b}'] = per
            print(f"  toplu {b:3d}: {ms:7.2f} ms/adım, koşu başına {per:6.3f} ms/adım"
                  f"  -> 1 milyon adım x 50 koşu ≈ {per * 1e6 * 50 / 3.6e6:.1f} saat")
        except Exception as e:
            print(f"  toplu {b}: hata ({type(e).__name__}: {str(e)[:80]})"); break
    print('\n2) Değerlendirme (100 klon, üreme yok; ES adayı başına)')
    pe = dict(p1b, nmax=128)
    for b in [8, 16, 32, 64]:
        try:
            ms, per = olc(pe, b, no_repro=True, n_clone=100); res[f'1b_degerlendirme_b{b}'] = per
            print(f"  toplu {b:3d}: koşu başına {per:6.3f} ms/adım  -> 3000 adımlık bir aday ≈ {per * 3:.2f} s;"
                  f" 64 aday x 100 kuşak ≈ {per * 3 * 64 * 100 / 3600:.1f} saat (bir ortam, bir aile)")
        except Exception as e:
            print(f"  toplu {b}: hata ({type(e).__name__}: {str(e)[:80]})"); break
    print('\n3) Kademe 1-R gölet (128x128x32)')
    pg = dict(oe.DEFAULT_E, source='dip')
    for b in [1, 10]:
        try:
            ms, per = olc(pg, b); res[f'k1r_evrim_b{b}'] = per
            print(f"  toplu {b:3d}: koşu başına {per:6.3f} ms/adım")
        except Exception as e:
            print(f"  toplu {b}: hata ({type(e).__name__}: {str(e)[:80]})"); break
    json.dump(dict(aygit=str(jax.devices()), sonuc=res), open('hiz_e.json', 'w'), indent=1)
    print('\nhiz_e.json yazıldı')


if __name__ == '__main__':
    main()
