"""
Ö6 uzun süre devamı (keşif, §21.1). Ana motor (o6_jax.py) değiştirilmez.

Ana testin son popülasyonları (genom, konum) yeni bir göletle başlatılır ve aynı koşulda N adım daha evrimleşir.
Ortam alanları (kimyasal, tuz, leş, atık) yeniden kurulur; bu nedenle kesintisiz bir devam değil, evrimleşmiş
genomlarla yeni bir başlangıçtır (geçiş etkisi ilk birkaç bin adımla sınırlı).

Kullanım:
    python o6_uzun.py --kosul 0 --tohum 1-10 --kaynak sonuclar3b --klasor uzun --adim 9000000
"""
import argparse, json, os, pickle, time
import numpy as np
import jax, jax.numpy as jnp
from o6_jax import DEFAULT3, cached_engine, init_state, stack_states, unstack, summary

CHUNK = 1000
LOG_EVERY = 10_000
CKPT_EVERY = 100_000


def parse_range(s):
    out = []
    for part in s.split(','):
        if '-' in part: a, b = part.split('-'); out += list(range(int(a), int(b) + 1))
        else: out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kosul', required=True); ap.add_argument('--tohum', required=True)
    ap.add_argument('--kaynak', required=True); ap.add_argument('--klasor', required=True)
    ap.add_argument('--adim', type=int, default=9_000_000)
    a = ap.parse_args(); os.makedirs(a.klasor, exist_ok=True)
    p = dict(DEFAULT3, condition=a.kosul); eng = cached_engine(p)
    seeds = [s for s in parse_range(a.tohum) if not os.path.exists(os.path.join(a.klasor, f"uzun_{a.kosul}_{s}.json"))]
    if not seeds: print('zaten bitmiş'); return
    tag = f"{a.kosul}_{seeds[0]}-{seeds[-1]}"; fc = os.path.join(a.klasor, f"ckpt_uzun_{tag}.pkl")
    if os.path.exists(fc):
        ck = pickle.load(open(fc, 'rb')); st = jax.tree_util.tree_map(jnp.asarray, ck['state']); logs = ck['logs']
        print(tag, 'kayıt noktasından devam:', int(np.asarray(st['t'])[0]), flush=True)
    else:
        states = []
        for s in seeds:
            z = np.load(os.path.join(a.kaynak, f"{a.kosul}_{s}.npz"))
            states.append(init_state(p, 10_000 + s, G_init=z['G'], pos_init=z['pos']))
        st = stack_states(states); logs = {s: [] for s in seeds}
    f = jax.jit(jax.vmap(lambda s: eng['chunk'](s, CHUNK))); t0 = time.time()
    while int(np.asarray(st['t'])[0]) < a.adim:
        st, o = f(st); tnow = int(np.asarray(st['t'])[0])
        if tnow % LOG_EVERY == 0:
            for i, s in enumerate(seeds): logs[s].append(dict(step=tnow, **summary(p, unstack(st, i), eng)))
        if tnow % CKPT_EVERY == 0 or tnow >= a.adim:
            ck = dict(state=jax.tree_util.tree_map(np.asarray, st), logs=logs)
            with open(fc + '.tmp', 'wb') as fh: pickle.dump(ck, fh)
            os.replace(fc + '.tmp', fc)
            print(f"  [uzun {tag}] adım {tnow}  nüfuslar {[l[-1].get('N', 0) for l in logs.values()]}  "
                  f"ışık payı {[round(l[-1].get('photo', 0), 3) for l in logs.values()]}  "
                  f"({(time.time() - t0) / 60:.0f} dk)", flush=True)
    for i, s in enumerate(seeds):
        w = jax.tree_util.tree_map(np.asarray, unstack(st, i)); al = w['alive']
        if al.sum() > 0:
            np.savez_compressed(os.path.join(a.klasor, f"uzun_{a.kosul}_{s}.npz"), G=w['G'][al], pos=w['pos'][al], E=w['E'][al])
        json.dump(dict(condition=a.kosul, seed=s, steps=a.adim, final_N=int(al.sum()), log=logs[s]),
                  open(os.path.join(a.klasor, f"uzun_{a.kosul}_{s}.json"), 'w'), default=float)
    os.remove(fc); print('bitti', tag)


if __name__ == '__main__':
    main()
