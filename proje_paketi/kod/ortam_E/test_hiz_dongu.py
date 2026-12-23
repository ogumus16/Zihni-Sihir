"""hiz_dongu.py sınamaları (CPU, küçük boy). python3 test_hiz_dongu.py"""
import glob, json, os, shutil, tempfile
import numpy as np, jax, jax.numpy as jnp
import hiz_dongu as H, o6_jax_e as oe

N = [0, 0]


def ok(ad, k):
    N[0] += bool(k); N[1] += 1; print(('GEÇTİ ' if k else 'KALDI ') + ad, flush=True)


kod = os.path.dirname(os.path.abspath(__file__)); say, binom = H.acik_islevler(oe)
key = jax.random.PRNGKey(3); r = np.random.default_rng(0)
m = jnp.asarray(np.concatenate([[0, 1e-6, 29.99, 30, 30.01, 500], r.uniform(0, 60, 4000)]), jnp.float32)
n = jnp.asarray(np.concatenate([[0, 1, 100, 400], r.integers(0, 300, 4000)]), jnp.float32)
q = jnp.asarray(np.concatenate([[0, 1, .5, .999], r.uniform(0, 1, 4000)]), jnp.float32)
ayni = lambda a, b: np.asarray(a).tobytes() == np.asarray(b).tobytes()
for d in (False, True):
    ok(f'1 say(duzelt={d}) özgünle bayt aynı', ayni(jax.jit(lambda k, x: say(k, x, d))(key, m), jax.jit(lambda k, x: oe.say(k, x, d))(key, m)))
ok('2 binom özgünle bayt aynı', ayni(jax.jit(binom)(key, n, q), jax.jit(oe.binom)(key, n, q)))
d1 = tempfile.mkdtemp()
ok('3 ana kip CPU’da DUR', H.main(['--kod', kod, '--cikti', d1, '--jax', '0.11.1']) == 2
   and json.load(open(glob.glob(d1 + '/*.json')[0]))['durum'] == 'DUR')
d2 = tempfile.mkdtemp()
for f in H.OZETLER:
    shutil.copy(os.path.join(kod, f), d2)
open(d2 + '/o6_degerC.py', 'a').write('\n')
ok('4 değişmiş kod özeti DUR', H.main(['--kod', d2, '--cikti', d2, '--kucuk']) == 2)
d3 = tempfile.mkdtemp(); H.ISLER = [(a, b, t) for t in (8, 32) for a in H.AYARLAR for b in ('ozgun', 'acik')]
ok('5 küçük boyda uçtan uca geçer, dört karşılaştırma bayt aynı', H.main(['--kod', kod, '--cikti', d3, '--kucuk']) == 0
   and all(json.load(open(glob.glob(d3 + '/*.json')[0]))['okuma'][f'{y}|{t}']['bayt_ayni'] for y in H.AYARLAR for t in (8, 32)))
m3 = json.load(open(glob.glob(d3 + '/*.json')[0]))['olcum']
ok('6 özet farkı görüyor: A0B0 ↔ A1B1 aynı değil', m3['A0B0|ozgun|8']['durum_ozeti'] != m3['A1B1|ozgun|8']['durum_ozeti'])
print(f'\n{N[0]}/{N[1]}'); raise SystemExit(N[0] != N[1])
