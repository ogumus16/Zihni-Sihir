"""hiz_aday.py sınamaları (CPU, küçük boy). python3 test_hiz_aday.py"""
import glob, json, os, shutil, sys, tempfile
import numpy as np, jax, jax.numpy as jnp
import hiz_aday as A

N = [0, 0]


def ok(ad, k):
    N[0] += bool(k); N[1] += 1; print(('GEÇTİ ' if k else 'KALDI ') + ad, flush=True)


def durur(f, *a):
    try:
        f(*a)
    except SystemExit as e:
        return 'DUR' in str(e)
    return False


kod = os.path.dirname(os.path.abspath(__file__)); K = {'jax': jax, 'jnp': jnp}; exec(A.BIRLESIK, K); duz = K['_duz']
r = np.random.default_rng(0); n, M, R = 50, 400, 8
i = jnp.asarray(r.integers(0, n + 30, (R, M)), jnp.int32); v = jnp.asarray(r.normal(size=(R, M)) * 10.0 ** r.integers(-6, 6, (R, M)), jnp.float32)
ayni = lambda a, b: np.asarray(a).tobytes() == np.asarray(b).tobytes()
dogru = lambda ad, dol, tur, v: jnp.stack([getattr(jnp.full(n, dol, tur).at[i[k]], ad)(v[k], mode='drop') for k in range(R)])
ok('1 toplama: vmap = kopya kopya, dizi dışı dizin komşu kopyaya sızmaz', ayni(jax.jit(jax.vmap(duz('add', 0.0, jnp.float32)(n)))(i, v), dogru('add', 0.0, jnp.float32, v)))
w = jnp.asarray(r.integers(0, 999, (R, M)), jnp.int32)
ok('2 en küçük aynı', ayni(jax.vmap(duz('min', 999, jnp.int32)(n))(i, w), dogru('min', 999, jnp.int32, w)))
e = jnp.ones(M, bool)
ok('3 ortak değer (batch ekseni yok) aynı', ayni(jax.vmap(duz('set', False, bool)(n), in_axes=(0, None))(i, e), dogru('set', False, bool, jnp.ones((R, M), bool))))
ok('4 beklenen metin kaynakta yoksa ya da birden çoksa DUR', durur(A.degistir, 'aa', 'b', 'c') and durur(A.degistir, 'aa', 'a', 'c') and A.degistir('ab', 'a', 'c') == 'cb')
o = {'x': '1', 'y': '2'}; S = lambda s, oz=o: dict(sure_s=s, ozet=oz)
m = {f'uremeli|A0B0|{b}|8': S(s) for b, s in dict(ozgun=6, d=5, ds=2.5, dt=5, dst=2).items()}
m['uremeli|A0B0|ds|8'] = S(2.5, dict(o, y='3'))
m.update({f'uremesiz|{a}|{b}|{t}': S(s) for a in A.AYARLAR for b, t, s in (('ozgun', 32, 7), ('d', 32, 6.4), ('dst', 32, 6.4), ('d', 64, 10.24), ('dst', 64, 12.8))})
q = A.okuma(m)
ok('5 okuma: farklı dizi adıyla yazılır, d üstüne kazanç, TOPLU 64 oranı', q['uremeli|A0B0|ds|8']['farkli'] == ['y'] and q['uremeli|A0B0|dst|8']['farkli'] == []
   and abs(q['uremeli|A0B0|dst|8']['d_ustune'] - 2.5) < 1e-9 and abs(q['toplu64']['A0B0']['d'] - 1.25) < 1e-9 and abs(q['toplu64']['A1B1']['dst'] - 1.0) < 1e-9)
d1 = tempfile.mkdtemp(); d2 = tempfile.mkdtemp(); d3 = tempfile.mkdtemp()
ok('6 ana kip CPU’da DUR', A.main(['--kod', kod, '--cikti', d1, '--jax', '0.11.1']) == 2 and json.load(open(glob.glob(d1 + '/*.json')[0]))['durum'] == 'DUR')
for f in A.OZETLER:
    shutil.copy(os.path.join(kod, f), d2)
open(d2 + '/o6_istila.py', 'a').write('\n')
ok('7 değişmiş kod özeti DUR', A.main(['--kod', d2, '--cikti', d2, '--kucuk']) == 2)
ok('8 küçük boyda uçtan uca: bütün adaylar iki yolda bayt aynı', A.main(['--kod', kod, '--cikti', d3, '--kucuk']) == 0)
j = json.load(open(glob.glob(d3 + '/*.json')[0]))
ok('9 bayt aynı ve doğum var', all(not x['farkli'] for a, x in j['okuma'].items() if a != 'toplu64') and all(x['dogum'] > 0 for x in j['olcum'].values()))
ok('10 özet farkı görüyor: A0B0 ↔ A1B1 aynı değil', j['olcum']['uremeli|A0B0|d|8']['ozet'] != {**j['olcum']['uremeli|A1B1|dst|8']['ozet']})
src = open(os.path.join(kod, 'o6_jax_e.py'), encoding='utf-8').read()
ok('11 aday motor kaynağı gerçekten değişiyor, diskteki değişmiyor', all(A.motor(kod, b) is sys.modules['o6_jax_e'] for b in ('s', 't', 'st'))
   and open(os.path.join(kod, 'o6_jax_e.py'), encoding='utf-8').read() == src)
print(f'\n{N[0]}/{N[1]}'); raise SystemExit(N[0] != N[1])
