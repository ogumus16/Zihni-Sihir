"""
Ö6 alt deneyi 13.3: rekabet testi (Lenski tipi). Ana motor (o6_jax.py) değiştirilmez.

Farklı koşullarda evrimleşmiş genomlar aynı standart gölette, üreme açık ve mutasyon kapalıyken yarışır.
Köken etiketi: genomun nötr geni +1 (A grubu) / -1 (B grubu) yapılır. Nötr gen dinamikte hiçbir yerde
kullanılmaz (yalnızca özet kaydında okunur) ve mutasyon kapalı olduğu için yavrulara aynen geçer.
Genom karıştırma (S kuralı) testte uygulanmaz; kural '0' ya da 'I' olarak seçilir.

Kullanım:
    python o6_rekabet.py --klasor sonuclar3b --cikti rekabet --esles 0-S --kural 0
    python o6_rekabet.py --klasor sonuclar3b --cikti rekabet --esles 0-0 --kural 0     # kontrol
Eşleşmeler: 0-S, I-S, 0-I (aynı tohum numarası), 0-0 ve I-I (kontrol: tohum i ile i+15, i = 1..15),
0-0self (gürültü pilotu: aynı tohumun genomları rastgele ikiye bölünür, tohum 1..5).
    python o6_rekabet.py --klasor sonuclar3b --cikti rekabet --esles 0-0self --kural 0       # pilot
    python o6_rekabet.py ... --test-sayisi 5      # test göleti sayısı (777'den başlar; varsayılan 3)
"""
import argparse, json, os, time, hashlib
import numpy as np
import jax, jax.numpy as jnp
from o6_jax import DEFAULT3, cached_engine, init_state, stack_states
from o6_kademe1 import layout

TEST_SEEDS = [777, 778, 779]
N_EACH = 100
STEPS = 20_000
REC = 100          # kayıt aralığı (adım)
BATCH = 10


def pairs_for(esles):
    if esles.endswith('self'):
        c = esles.split('-')[0]
        return [(c, i, c, i) for i in range(1, 6)]
    a, b = esles.split('-')
    if a == b:
        return [(a, i, b, i + 15) for i in range(1, 16)]
    return [(a, i, b, i) for i in range(1, 31)]


def load_sample(klasor, cond, seed, n, rng_seed):
    f = os.path.join(klasor, f"{cond}_{seed}.npz")
    if not os.path.exists(f): return None
    z = np.load(f); G, pos = z['G'], z['pos']
    if len(G) < n: return None
    sel = np.random.default_rng(rng_seed).choice(len(G), n, replace=False)
    return G[sel].copy(), pos[sel].copy()


def build(p, klasor, pr, ts, lay):
    a, sa, b, sb = pr
    if (a, sa) == (b, sb):                                   # gürültü pilotu: aynı tohum, ikiye bölünmüş
        AB = load_sample(klasor, a, sa, 2 * N_EACH, 1)
        if AB is None: return None
        A = (AB[0][:N_EACH], AB[1][:N_EACH]); B = (AB[0][N_EACH:], AB[1][N_EACH:])
    else:
        A = load_sample(klasor, a, sa, N_EACH, 1); B = load_sample(klasor, b, sb, N_EACH, 2)
    if A is None or B is None: return None
    i0, i1 = lay['neutral']
    GA, PA = A; GB, PB = B
    GA[:, i0:i1] = 1.0; GB[:, i0:i1] = -1.0
    G = np.concatenate([GA, GB]); pos = np.concatenate([PA, PB])
    perm = np.random.default_rng(3).permutation(len(G))          # dizin sırası etkisini kaldır
    return init_state(p, ts, G_init=G[perm], pos_init=pos[perm])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--klasor', required=True); ap.add_argument('--cikti', required=True)
    ap.add_argument('--esles', required=True); ap.add_argument('--kural', choices=['0', 'I'], required=True)
    ap.add_argument('--adim', type=int, default=STEPS)
    ap.add_argument('--test-sayisi', type=int, default=len(TEST_SEEDS))
    a = ap.parse_args()
    test_seeds = list(range(777, 777 + a.test_sayisi))
    os.makedirs(a.cikti, exist_ok=True)
    out_f = os.path.join(a.cikti, f"rekabet_{a.esles}_kural{a.kural}.json")
    if os.path.exists(out_f): print(out_f, 'zaten var'); return
    p = dict(DEFAULT3, condition=a.kural, mut_sd=0.0)
    lay, _ = layout(p['H']); i0, _ = lay['neutral']
    eng = cached_engine(p)
    f = jax.jit(jax.vmap(lambda s: eng['chunk'](s, REC)))
    count = jax.jit(jax.vmap(lambda s: jnp.stack([(s['alive'] & (s['G'][:, i0] > 0)).sum(),
                                                  (s['alive'] & (s['G'][:, i0] < 0)).sum()])))
    jobs = [(pr, ts) for pr in pairs_for(a.esles) for ts in test_seeds]
    results = []; t0 = time.time()
    for k in range(0, len(jobs), BATCH):
        part = jobs[k:k + BATCH]; states = []; keep = []
        for pr, ts in part:
            s = build(p, a.klasor, pr, ts, lay)
            if s is None:
                results.append(dict(pair=pr, test_seed=ts, excluded=True)); continue
            states.append(s); keep.append((pr, ts))
        if not states: continue
        st = stack_states(states); traj = [np.asarray(count(st))]
        for _ in range(a.adim // REC):
            st, _o = f(st); traj.append(np.asarray(count(st)))
        traj = np.stack(traj, 1)                                   # (B, T, 2)
        for i, (pr, ts) in enumerate(keep):
            nA0, nB0 = traj[i, 0]; nAT, nBT = traj[i, -1]
            r = (np.log((nAT + 0.5) / nA0) - np.log((nBT + 0.5) / nB0)) / (a.adim / 1000)
            results.append(dict(pair=pr, test_seed=ts, excluded=False, sel_rate=float(r),
                                share_A_end=float(nAT / max(nAT + nBT, 1)),
                                traj=traj[i].astype(int).tolist()))
        print(f"  {a.esles} kural {a.kural}: {min(k + BATCH, len(jobs))}/{len(jobs)} "
              f"({(time.time() - t0) / 60:.1f} dk)", flush=True)
    here = os.path.dirname(os.path.abspath(__file__))
    hashes = {fn: hashlib.sha256(open(os.path.join(here, fn), 'rb').read()).hexdigest()
              for fn in ['o6_jax.py', 'o6_kademe1.py', 'o6_rekabet.py']}
    with open(out_f, 'w') as fh:
        json.dump(dict(esles=a.esles, kural=a.kural, steps=a.adim, n_each=N_EACH, rec=REC,
                       test_seeds=test_seeds, hashes=hashes, results=results), fh, default=int)
    print('yazıldı:', out_f)


if __name__ == '__main__':
    main()
