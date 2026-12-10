"""
Ö6 Kademe 1 – birinci test, üç boyutlu dilim, JAX/GPU çalıştırıcısı (Colab ya da GPU'lu bir bilgisayar).

Bir koşulun birden çok tohumu aynı anda (toplu) çalıştırılır. Her 50 000 adımda bir kayıt noktası
bırakılır; kesilirse aynı komut kaldığı yerden devam eder. Çıktılar o6_analiz.py ile aynı biçimdedir.

Kullanım:
    python o6_colab.py --kosul 0 --tohum 1-10 --klasor /content/drive/MyDrive/o6_sonuclar
    python o6_colab.py --hiz-olc                 # yalnızca hız ölçümü (1000 adım, toplu boyutlarını dener)
"""
import argparse, json, os, pickle, time, hashlib, sys
import numpy as np
import jax, jax.numpy as jnp
from o6_jax import DEFAULT3, make_engine, cached_engine, init_state, stack_states, unstack, summary, standard_pond_test
from o6_kademe1 import layout

CHUNK = 1000
CKPT_EVERY = 50_000
TEST_SEEDS = [777, 778, 779]
N_SAMPLE = 200
TEST_STEPS = 3000


def parse_range(s):
    out = []
    for part in s.split(','):
        if '-' in part: a, b = part.split('-'); out += list(range(int(a), int(b) + 1))
        else: out.append(int(part))
    return out


def hiz_olc():
    print('Aygıt:', jax.devices())
    for B in [1, 4, 8, 16]:
        p = dict(DEFAULT3, condition='0'); eng = make_engine(p)
        st = stack_states([init_state(p, s) for s in range(1, B + 1)])
        f = jax.jit(jax.vmap(lambda s: eng['chunk'](s, CHUNK)))
        st, o = f(st); o.block_until_ready()
        t = time.time(); st, o = f(st); o.block_until_ready(); dt = time.time() - t
        per = dt / CHUNK * 1e3
        print(f"  toplu boyut {B:2d}: {per:.2f} ms/adım (hepsi birlikte) -> 1 000 000 adım ≈ {per*1e3/3600:.1f} saat, "
              f"tohum başına {per*1e3/3600/B:.2f} saat", flush=True)


def run_batch(cond, seeds, steps, outdir):
    os.makedirs(outdir, exist_ok=True)
    p = dict(DEFAULT3, condition=cond); eng = cached_engine(p)
    tag = f"{cond}_{seeds[0]}-{seeds[-1]}"
    fc = os.path.join(outdir, f"ckpt_{tag}.pkl")
    todo = [s for s in seeds if not os.path.exists(os.path.join(outdir, f"{cond}_{s}.json"))]
    if not todo: print(tag, 'zaten bitmiş'); return
    seeds = todo; tag = f"{cond}_{seeds[0]}-{seeds[-1]}"; fc = os.path.join(outdir, f"ckpt_{tag}.pkl")
    if os.path.exists(fc):
        with open(fc, 'rb') as f: ck = pickle.load(f)
        st = jax.tree_util.tree_map(jnp.asarray, ck['state']); logs = ck['logs']; series = ck['series']
        ext = ck['ext']; print(tag, 'kayıt noktasından devam:', int(np.asarray(st['t'])[0]), flush=True)
    else:
        st = stack_states([init_state(p, s) for s in seeds])
        logs = {s: [] for s in seeds}; series = {s: [] for s in seeds}; ext = {s: None for s in seeds}
    f = jax.jit(jax.vmap(lambda s: eng['chunk'](s, CHUNK)))
    t0 = time.time()
    while int(np.asarray(st['t'])[0]) < steps:
        st, o = f(st); o = np.asarray(o)          # o: (B, CHUNK, 6)
        tnow = int(np.asarray(st['t'])[0])
        for i, s in enumerate(seeds):
            series[s].append(o[i, ::10, :4].astype(np.float32))
            if ext[s] is None and o[i, -1, 0] == 0:
                ext[s] = tnow - CHUNK + int(np.argmax(o[i, :, 0] == 0))
            if ext[s] is None:
                logs[s].append(dict(step=tnow, **summary(p, unstack(st, i), eng)))
        if tnow % CKPT_EVERY == 0 or tnow >= steps:
            ck = dict(state=jax.tree_util.tree_map(np.asarray, st), logs=logs, series=series, ext=ext)
            with open(fc + '.tmp', 'wb') as fh: pickle.dump(ck, fh)
            os.replace(fc + '.tmp', fc)
            el = (time.time() - t0) / 60
            print(f"  [{tag}] adım {tnow}  nüfuslar {[int(o[i,-1,0]) for i in range(len(seeds))]}  ({el:.0f} dk)", flush=True)
        if all(ext[s] is not None for s in seeds): break
    lay, _ = layout(p['H'])
    for i, s in enumerate(seeds):
        w = jax.tree_util.tree_map(np.asarray, unstack(st, i)); al = w['alive']
        res = dict(condition=cond, seed=s, steps=steps, dims=3, last_step=ext[s] if ext[s] is not None else steps,
                   final_N=int(al.sum()), extinct=ext[s] is not None, log=logs[s],
                   births=int(w['births']), kills=int(w['kills']))
        if al.sum() > 0:
            np.savez_compressed(os.path.join(outdir, f"{cond}_{s}.npz"), G=w['G'][al], pos=w['pos'][al], E=w['E'][al],
                                age=w['age'][al], Wl=w['Wl'][al], series=np.concatenate(series[s]))
        if al.sum() >= 20:
            rng = np.random.default_rng(0)
            sel = rng.choice(int(al.sum()), min(N_SAMPLE, int(al.sum())), replace=False)
            G = w['G'][al][sel]; pos = w['pos'][al][sel]
            tests = {}
            for mode, kw in [('ctrl', {}), ('ablate', dict(ablate=True)), ('freeze', dict(freeze=True))]:
                vals = [standard_pond_test(p, G, pos=pos, steps=TEST_STEPS, seed=ts, **kw) for ts in TEST_SEEDS]
                tests[mode] = dict(gain=float(np.mean([v['gain'] for v in vals])),
                                   survival=float(np.mean([v['survival'] for v in vals])))
            res['tests'] = tests
        with open(os.path.join(outdir, f"{cond}_{s}.json"), 'w') as fh: json.dump(res, fh, default=float)
        print(f"  [{tag}] tohum {s} bitti: N={res['final_N']}, tükendi={res['extinct']}", flush=True)
    if os.path.exists(fc): os.remove(fc)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--kosul', default='0')
    ap.add_argument('--tohum', default='1-10')
    ap.add_argument('--adim', type=int, default=DEFAULT3['steps'])
    ap.add_argument('--klasor', default='sonuclar3b')
    ap.add_argument('--hiz-olc', action='store_true')
    a = ap.parse_args()
    if a.hiz_olc: hiz_olc(); sys.exit()
    os.makedirs(a.klasor, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    hashes = {f: hashlib.sha256(open(os.path.join(here, f), 'rb').read()).hexdigest()
              for f in ['o6_jax.py', 'o6_kademe1.py', 'o6_colab.py']}
    with open(os.path.join(a.klasor, f'calistirma_bilgisi_{a.kosul}_{a.tohum}.json'), 'w') as fh:
        json.dump(dict(hashes=hashes, jax=jax.__version__, devices=str(jax.devices()), params=DEFAULT3,
                       test_seeds=TEST_SEEDS, n_sample=N_SAMPLE, test_steps=TEST_STEPS), fh, default=str, indent=1)
    run_batch(a.kosul, parse_range(a.tohum), a.adim, a.klasor)
