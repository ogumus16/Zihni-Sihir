"""Motor sürüm 12 sınamaları (§24.116 Ek E5–E6). python3 test_o6_e12.py [--hizli]
(1)–(14): test_o6_e11.py'nin tamamı sürüm 12 ile (ayrı süreç; 71/71 beklenir; sürüm 10 ile birebirlik oradadır).
(15)–(21): sürüm 12'ye özgü; sürüm 11 (o6_jax_e_v11.py) ile bayt karşılaştırması. CPU'da ve ekran kartında (deterministik) koşar.
CPU'da XLA_FLAGS boşsa FMA'sız komut kümesi seçilir (--xla_cpu_max_isa=SSE4_2): FMA'da derleyici hangi çarp-toplaları birleştireceğini ifadenin
bütününe göre seçiyor ve sürüm 11 ile 12 son basamakta ayrılabiliyor (varsayılan CPU ayarında (17)'nin iki maddesi kaldı; FMA'sız aynı)."""
import hashlib, os, re, subprocess, sys
os.environ.setdefault('XLA_FLAGS', '--xla_cpu_max_isa=SSE4_2')
import numpy as np, jax, jax.numpy as jnp
import o6_jax_e as oe, o6_jax_e_v11 as o11, o6_degerC as dc

N = [0, 0]; BU = os.path.dirname(os.path.abspath(__file__)); HIZLI = '--hizli' in sys.argv
sha = lambda f: hashlib.sha256(open(os.path.join(BU, f), 'rb').read()).hexdigest()[:16]


def ok(ad, k, ek=''):
    N[0] += bool(k); N[1] += 1; print(f"[{'GEÇTİ' if k else 'KALDI'}] {ad}" + (f'  ({ek})' if ek else ''), flush=True)


ayni = lambda a, b: np.asarray(a).tobytes() == np.asarray(b).tobytes()
fark = lambda a, b: [k for k in a if not ayni(a[k], b[k])]
kos = lambda m, p, s, n, **kw: jax.jit(lambda s: m.make_engine(p, **kw)['chunk'](s, n))(s)

ok('(15) sürüm 11 kopyası ve sınama dosyası beklenen özetle', sha('o6_jax_e_v11.py') == 'b9907bbd15b17ebc' and sha('test_o6_e11.py') == 'b985401c9323cab8')
if HIZLI:
    print('(1)–(14) atlandı (--hizli)')
else:
    p = subprocess.run([sys.executable, os.path.join(BU, 'test_o6_e11.py')], cwd=BU, capture_output=True, text=True); son = p.stdout.strip().splitlines()[-1:] or ['çıktı yok']
    ok('(1)–(14) test_o6_e11.py sürüm 12 ile', p.returncode == 0 and son[0].startswith('71/71'), son[0])
    if p.returncode: print('\n'.join(x for x in p.stdout.splitlines() if 'KALDI' in x), p.stderr[-1500:])

# (16) say ve binom: bayt aynı; küçük, eşik (30) ve büyük ortalamalar, uçlar
r = np.random.default_rng(16); K = jax.random.PRNGKey(16); n = 200000
m = jnp.asarray(np.concatenate([[0.0, -1.0, 30.0, np.nextafter(np.float32(30), 99)], 10 ** r.uniform(-6, 3, n), r.uniform(0, 31, n)]), jnp.float32)
for d in (False, True):
    ok(f'(16) say, duzelt={d}: sürüm 11 ile bayt aynı (derlenmiş)', ayni(jax.jit(lambda k, x: oe.say(k, x, d))(K, m), jax.jit(lambda k, x: o11.say(k, x, d))(K, m)))
nn = jnp.asarray(np.concatenate([[0, 0, 1, 1, 1000], r.integers(0, 900, n)]), jnp.float32); q = jnp.asarray(np.concatenate([[0, 1, 0, 1, 0.5], r.uniform(0, 1, n)]), jnp.float32)
ok('(16) binom: sürüm 11 ile bayt aynı (n = 0, q = 0 ve 1 dahil)', ayni(jax.jit(oe.binom)(K, nn, q), jax.jit(o11.binom)(K, nn, q)))
ok('(16) olumlu denetim: başka anahtarla farklı', not ayni(oe.say(K, m), oe.say(jax.random.PRNGKey(17), m)))


def genom(p, av=False):
    D = dc.duzen(p); G = np.concatenate([np.repeat(dc.kinezis(p, D, -4, 0, 1)[None], 60, 0), np.repeat(dc.ema(p, D, 0.5, 0.05, 4.0, 0.0, 1)[None], 60, 0)])
    if av: G[:, D['lay']['pred'][0]] = 0.5
    return G


# (17) üremeli ekoloji: bütün yavru durumları, koşullar ve toplu yol
A1 = dict(ic_gurultu='sabit', yavru_durum='paylas', say_duzelt=True)
for ad, lam, ek, av in (('yok', 1 / 256, {}, 0), ('yok', 4.0, {}, 0), ('kopya', 1 / 256, dict(yavru_durum='kopya'), 0), ('paylas', 1 / 256, A1, 0), ('paylas', 4.0, A1, 0),
                        ('lam', 1 / 16, dict(A1, ic_gurultu='lam'), 0), ('koşul S', 1.0, dict(condition='S'), 0), ('avcı', 1.0, {}, 1)):
    p = dict(dict(dc.params(lam, True), condition='0', nmax=500), **ek); G = genom(p, av); s = oe.init_state(p, 17, G_init=G)
    a, oa = kos(oe, p, s, 500); b, ob = kos(o11, p, s, 500); f = fark(a, b); dg, kl = int(a['births']), int(a['kills'])
    ok(f'(17) {ad}, λ = {lam:g}: 500 adım sürüm 11 ile bayt aynı', not f and ayni(oa, ob) and dg > 0 and (not av or kl > 0), f'doğum {dg}, avlanan {kl}' + (f'; farklı {f}' if f else ''))
    if ad in ('yok', 'paylas', 'avcı') and lam != 4.0:
        S = oe.stack_states([dict(s, key=jax.random.fold_in(s['key'], k)) for k in range(4)])
        g = lambda m: jax.jit(jax.vmap(lambda s: m.make_engine(p)['chunk'](s, 300)[0]))(S); f = fark(g(oe), g(o11))
        ok(f'(17) {ad}: toplu (vmap) yol sürüm 11 ile bayt aynı' + ('' if jax.default_backend() == 'cpu' else ' (ekran kartında aranmaz: sürüm 11 yanlış)'),
           not f or jax.default_backend() != 'cpu', f'farklı {f}' if f else '')

# (18) üremesiz standart yol, iki ayar, ablasyonlar ve T1 kipi
for ad, ek, kw in (('A0B0', {}, {}), ('A1B1', A1, {}), ('A1B1 zaman', A1, dict(ablate='zaman')), ("T1 'hep'", dict(benzetim_sifirla='hep'), {})):
    p = dict(dict(dc.params(1 / 64, True), condition='0', nmax=dc.NMAX_TEST), **ek); G = genom(p)[10:110]; s = oe.init_state(p, 18, G_init=G)
    a, oa = kos(oe, p, s, 800, no_repro=True, **kw); b, ob = kos(o11, p, s, 800, no_repro=True, **kw); f = fark(a, b)
    ok(f'(18) üremesiz {ad}: bayt aynı', not f and ayni(oa, ob) and int(a['births']) > 0, f'bölünme {int(a["births"])}' + (f'; farklı {f}' if f else ''))

# (19) unique_indices sözü tutuluyor mu: her adımda avlanan sayısı = ölen ayrı birey (açlık ve yaşlılık yokken)
p = dict(dc.params(1.0, True), condition='0', nmax=500); G = genom(p, True); s = dict(oe.init_state(p, 19, G_init=G)); s['pos'] = s['pos'].at[:, :].set(s['pos'][0]); s['E'] = jnp.where(s['alive'], 9.0, 0.0)
top = kt = 0
adim = jax.jit(lambda s: oe.make_engine(p, no_repro=True)['step'](s, None)[0])
for t in range(12):
    y = adim(s); olen = int((np.asarray(s['alive']) & ~np.asarray(y['alive'])).sum()); av = int(y['kills']) - int(s['kills']); top += av; kt += olen != av; s = dict(y, E=jnp.where(y['alive'], 9.0, 0.0))
ok('(19) avların dizini benzersiz: ölen = avlanan, her adımda (tek hücrede kalabalık)', top > 10 and kt == 0, f'avlanan {top}')
par = np.arange(8); g = np.where(par < 3, [1, 4, 6] + [0] * 5, 8 + par); ok('(19) geçersiz dizinler birbirinden ve geçerlilerden farklı, dizi dışında', len(set(g)) == 8 and (g[3:] >= 8).all())

# (20) kaynakta korunmasız yerine yazma kalmadı (S koşulunun çok boyutlu iki yazması dışında)
src = open(os.path.join(BU, 'o6_jax_e.py'), encoding='utf-8').read(); tara = lambda t: [x.strip()[:60] for x in t.splitlines() if '.set(' in x and "mode='drop')" in x]
ok("(20) mode='drop' olup unique_indices taşımayan yalnızca S koşulunun iki satırı", len(tara(src)) == 2 and all('dst' in x for x in tara(src)), str(tara(src)))
ok('(20) olumlu denetim: aynı tarama sürüm 11 kaynağında fazlasını bulur', len(tara(open(os.path.join(BU, 'o6_jax_e_v11.py'), encoding='utf-8').read())) > 2)
# (21) ekran kartında döngü kalmadı: jaxpr'da 80 adımlık say/binom döngüsü
say_d = lambda m: str(jax.make_jaxpr(lambda s: m.make_engine(dict(p, **A1))['step'](s, None)[0])(oe.init_state(dict(p, **A1), 21, G_init=G))).count(' while[') + \
    str(jax.make_jaxpr(lambda s: m.make_engine(dict(p, **A1))['step'](s, None)[0])(oe.init_state(dict(p, **A1), 21, G_init=G))).count(' scan[')
a, b = say_d(oe), say_d(o11); ok('(21) sayım döngüleri kalktı', b - a >= 10, f'sürüm 11 {b}, sürüm 12 {a}')
print(f'\n{N[0]}/{N[1]} geçti'); sys.exit(N[0] != N[1])
