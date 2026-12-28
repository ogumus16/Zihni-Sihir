"""o6_jax_e_duvar.py sınamaları (§24.127 B'nin yedisi, §24.130 Ek 4 (a) ve (d); kayıt §24.133). python3 test_o6_e_duvar.py
CPU'da FMA'sız koşar (bayt eşitliği için; test_o6_e12.py ile aynı). El yazımı genomlar; sonuçlar veri değildir."""
import os, sys
os.environ.setdefault('XLA_FLAGS', '--xla_cpu_max_isa=SSE4_2')
import numpy as np, jax, jax.numpy as jnp
import o6_jax_e as o12, o6_jax_e_duvar as od, o6_degerC as dc, o6_duvar as A

N = [0, 0]; BU = os.path.dirname(os.path.abspath(__file__)); metin = lambda f: open(os.path.join(BU, f), encoding='utf-8').read()


def ok(ad, k, ek=''):
    N[0] += bool(k); N[1] += 1; print(f"[{'GEÇTİ' if k else 'KALDI'}] {ad}" + (f'  ({ek})' if ek else ''), flush=True)


ayni = lambda a, b: np.asarray(a).tobytes() == np.asarray(b).tobytes()
fark = lambda a, b: [k for k in a if not ayni(a[k], b[k])]
kos = lambda m, p, s, n, **kw: jax.jit(lambda s: m.make_engine(p, **kw)['chunk'](s, n))(s)
PAR = dict(duvar='paralel')


def ayar(lam=4.0, **ek): return dict(dict(dc.params(lam, True), condition='0', nmax=500, mut_sd=0.0), **ek)


def durum(p, tohum=17, n=60, yurur=None, uyur=None):
    """Kinezis + ema. yurur: yuvarlanma çıkışının sabiti (−30 hep yürür, +30 hep yuvarlanır); uyur: uyku isteğininki."""
    D = dc.duzen(p); G = np.concatenate([np.repeat(dc.kinezis(p, D, -4, 0, 1)[None], n, 0), np.repeat(dc.ema(p, D, 0.5, 0.05, 4.0, 0.0, 1)[None], n, 0)])
    lay = o12.layout(p['H'])[0]; G[:n, lay['neutral'][0]] = 1.0; G[n:, lay['neutral'][0]] = -1.0
    for i, v in ((0, yurur), (1, uyur)):
        if v is not None:
            a, b = lay['W_out']; w = G[:, a:b].reshape(2 * n, o12.N_OUT, -1); w[:, i] = 0.0; G[:, a:b] = w.reshape(2 * n, -1); G[:, lay['b_out'][0] + i] = v
    return o12.init_state(p, tohum, G_init=G)


# ---- 0 dosya = yama(sürüm 12); yama tam bir kez
m12 = metin('o6_jax_e.py'); ok('0a dosya, sürüm 12 metnine YAMA_DOSYA uygulanmış hâliyle bayt aynı; iki özet KOD_LISTESI’ndeki', A.yamala(m12, A.YAMA_DOSYA) == metin(A.MOTOR)
   and A.ozet(os.path.join(BU, A.MOTOR)) == A.BEKLENEN[A.MOTOR] and A.ozet(os.path.join(BU, 'o6_jax_e.py')) == A.T2_MOTOR)
r = []
for m in (m12.replace('pos = jnp.where(mv[:, None], jnp.clip(pos + dirs[head]', 'pos = jnp.where(mv[:, None], jnp.clip(dirs[head] + pos'), m12 + '\n' + A.YAMA_MOTOR[2][0], A.yamala(m12, A.YAMA_MOTOR)):
    try: A.yamala(m, A.YAMA_MOTOR); r.append(0)
    except A.Dur as e: r.append('tam bir kez' in str(e))
ok('0b yama: satır yoksa, iki kez geçiyorsa ya da yama zaten uygulanmışsa DUR', r == [True] * 3, str(r))
for p_, h in ((dict(duvar='yanlis'), "duvar: 'yanlis'"), (dict(duvar='paralel', shape=(32, 32, 1)), 'en az 2')):
    try: od.make_engine(ayar(**p_)); x = ''
    except ValueError as e: x = str(e)
    ok(f'0c geçersiz ayar reddedilir: {p_}', h in x)

# ---- 1 None = sürüm 12
A1 = dict(ic_gurultu='sabit', yavru_durum='paylas', say_duzelt=True)
for ad, lam, ek, kw in (('kopya', 4.0, dict(yavru_durum='kopya'), {}), ('kopya', 1 / 256, dict(yavru_durum='kopya'), {}), ('yok', 4.0, {}, {}), ('paylas', 1 / 256, A1, {}), ('üremesiz', 1 / 16, {}, dict(no_repro=True))):
    p = ayar(lam, **ek); s = durum(p); a, oa = kos(o12, p, s, 500, **kw); b, ob = kos(od, dict(p, duvar=None), s, 500, **kw); c, oc = kos(od, dict(p, duvar=None), s, 500, tani_duvar=True, **kw)
    d, _ = kos(od, dict(p, **PAR), s, 500, **kw)
    ok(f'1a None ({ad}, λ {lam:g}): 500 adım sürüm 12 ile bayt aynı; gözlem sütunları durumu değiştirmez; paralel farklı', not fark(a, b) and ayni(oa, ob) and not fark(a, c) and ayni(oa, np.asarray(oc)[:, :6])
       and int(a['births']) > 0 and 'pos' in fark(a, d), f"doğum {int(a['births'])}")
p = ayar(yavru_durum='kopya'); s = durum(p); S = o12.stack_states([dict(s, key=jax.random.fold_in(s['key'], k)) for k in range(4)])
tpl = lambda m, p, n=300, **kw: jax.jit(jax.vmap(lambda s: m.make_engine(p, **kw)['chunk'](s, n)[0]))(S)
ok('1b None: toplu yol sürüm 12 ile bayt aynı', not fark(tpl(o12, p), tpl(od, p)))

# ---- 2 yürüyen her canlı tam bir hücre yer değiştirir (kaldırma kapalı; bütün canlılar yürür)
p = ayar(buoy_rate=0.0); s0 = durum(p, yurur=-30.0, uyur=-30.0); r = {}
for w, q in (('None', p), ('paralel', dict(p, **PAR))):
    f = jax.jit(lambda s, e=od.make_engine(q, no_repro=True, tani_duvar=True): e['step'](s, None)); s = s0; sab = say_t = say_c = say_u = yer = bozuk = 0
    for _ in range(300):
        y, o = f(s); al = np.asarray(s['alive']); u = np.abs(np.asarray(y['pos']) - np.asarray(s['pos'])).sum(1)[al]; o = np.asarray(o)[6:].reshape(3, 2)
        ic = np.asarray(y['pos'])[al]; bozuk += int((u > 1).sum() + (ic < 0).sum() + (ic >= np.array(q['shape'])).sum()); sab += int((u == 0).sum()); yer += int(al.sum())
        say_t += o[0].sum(); say_c += o[1].sum(); say_u += o[2].sum(); s = y
    r[w] = (sab, int(say_t), int(say_c), int(say_u), yer, bozuk)
ok('2a paralel: yerinde kalan yok, hiçbir canlı bir hücreden çok gitmez ya da göletten çıkmaz; çarpan var', r['paralel'][0] == r['paralel'][1] == 0 and r['paralel'][5] == 0 and r['paralel'][2] > 50, str(r['paralel']))
ok('2b None: aynı denetim durur; motorun takılı, çarpan ve uyanık sayıları konumdan bağımsız sayımla aynı', r['None'][0] > 50 and r['None'][0] == r['None'][1] == r['None'][2] and r['None'][3] == r['None'][4], str(r['None']))
f = jax.jit(lambda s, e=od.make_engine(p, no_repro=True, tani_duvar=True): e['step'](s, None)); s = s0; k = np.zeros(2)
top = np.zeros(2)
for _ in range(100):
    y, o = f(s); al = np.asarray(s['alive']); dur = al & (np.asarray(y['pos']) == np.asarray(s['pos'])).all(1); e = np.asarray(s['G'])[:, o12.layout(p['H'])[0]['neutral'][0]]
    k += [(dur & (e > 0)).sum(), (dur & (e < 0)).sum()]; top += np.asarray(o)[6:8]; s = y
ok('2c takılı sayısı etikete göre doğru sütunda (istilacı > 0, yerleşik < 0)', (k == top).all() and (k > 0).all(), f'{k} {top}')

# ---- 3 yüz, kenar, köşe
dirs = jnp.asarray(o12.make_dirs(3), jnp.int32); shp = jnp.asarray((32, 32, 8), jnp.int32); n = 60000; r = {}
for ad, pos, head in (('yüz', (0, 9, 4), 1), ('taban', (9, 9, 7), 4), ('kenar', (31, 0, 4), 0), ('köşe', (0, 0, 0), 5), ('iç', (9, 9, 4), 2), ('yüzde ama paralel giden', (0, 9, 4), 2)):
    P = jnp.tile(jnp.asarray([pos], jnp.int32), (n, 1)); H = jnp.full(n, head, jnp.int32); y, c = od.duvar_don(jax.random.PRNGKey(3), P, H, jnp.ones(n, bool), shp, dirs); y = np.bincount(np.asarray(y), minlength=6)
    d0 = np.asarray(dirs)[head]; izin = [i for i, d in enumerate(np.asarray(dirs)) if d @ d0 == 0 and ((np.array(pos) + d >= 0) & (np.array(pos) + d < np.asarray(shp))).all()]
    if ad in ('iç', 'yüzde ama paralel giden'): r[ad] = y[head] == n and not np.asarray(c).any()
    else: b = n / len(izin); r[ad] = (len(izin) == dict(yüz=4, taban=4, kenar=3, köşe=2)[ad] and set(np.flatnonzero(y)) == set(izin) and ((y[izin] - b) ** 2 / b).sum() < 20 and np.asarray(c).all())
ok('3a aday yön sayısı 4 / 3 / 2, yalnızca izinliler, eşit olasılıkla (ki-kare < 20); içeride ve duvar boyunca giden dönmez', all(r.values()), str(r))
y, c = od.duvar_don(jax.random.PRNGKey(3), jnp.zeros((9, 3), jnp.int32), jnp.full(9, 1, jnp.int32), jnp.zeros(9, bool), shp, dirs); ok('3b yürümeyen dönmez', (np.asarray(y) == 1).all() and not np.asarray(c).any())
sira = lambda t: np.asarray(od.duvar_don(jax.random.PRNGKey(t), jnp.zeros((400, 3), jnp.int32) + jnp.asarray([0, 9, 4]), jnp.full(400, 1, jnp.int32), jnp.ones(400, bool), shp, dirs)[0])
ok('3c bireyler ve anahtarlar arasında bağımsız çekiliş', (sira(1) != sira(2)).any() and len(set(sira(1))) == 4)

# ---- 4 o adımda çarpmayan canlı None ile aynı; çarpanda yalnızca konum ve yön farklı
p = ayar(yavru_durum='kopya', buoy_rate=0.0); s = durum(p, yurur=-30.0); s, _ = kos(od, p, s, 200); a, b = (kos(od, q, s, 1)[0] for q in (p, dict(p, **PAR)))
hv = np.asarray(s['alive']) & (np.asarray(a['pos']) == np.asarray(s['pos'])).all(1) & ~np.asarray(a['asleep']); obur = ~hv
kons = [k for k in a if k in ('pos', 'head') and not ayni(np.asarray(a[k])[obur], np.asarray(b[k])[obur])]; baska = [k for k in fark(a, b) if k not in ('pos', 'head')]
ok('4 bir adım: çarpmayanların konumu ve yönü bayt aynı; konum ve yön dışında hiçbir dizi farklı değil; çarpanlar ayrıldı', not kons and not baska and hv.sum() > 3 and (np.asarray(a['pos'])[hv] != np.asarray(b['pos'])[hv]).any(1).all(), f'çarpan {hv.sum()}; {kons} {baska}')

# ---- 5 tuz korunumu
tuz = lambda s, p: float(np.asarray(s['N'], np.float64).sum() + np.asarray(s['S'], np.float64).sum() + p['q_salt'] * (np.asarray(s['F'], np.float64).sum() + np.asarray(s['E'], np.float64)[np.asarray(s['alive'])].sum() + p['body'] * np.asarray(s['alive']).sum()))
p = ayar(yavru_durum='kopya', **PAR); s = durum(p); y, _ = kos(od, p, s, 1500); t0, t1 = tuz(s, p), tuz(y, p)
ok('5 paralel: 1500 üremeli adımda tuz korunur (göreli < 1e-4)', abs(t1 / t0 - 1) < 1e-4 and int(y['births']) > 0 and int(y['starved']) > 0, f'{t1 / t0 - 1:.1e}, doğum {int(y["births"])}')

# ---- 6 toplu = tek
T = tpl(od, p, 10); tam = True; uz = 0.0
for k in range(4):
    y = kos(od, p, {a: v[k] for a, v in S.items()}, 10)[0]
    for a in y:
        u, v = np.asarray(T[a][k]), np.asarray(y[a])
        if u.dtype.kind == 'f': uz = max(uz, float(np.max(np.abs(u - v) / np.maximum(1, np.abs(v)))))
        else: tam &= np.array_equal(u, v)
ok('6 paralel: toplu ↔ tek, 10 adım: tam sayılar aynı, ondalıklılar ≤ 1e-5 (tam ölçüsü kapıda)', tam and uz <= 1e-5, f'{uz:.1e}')

# ---- 7 yuvarlanan ve uyuyan etkilenmez
for ad, kw, sart in (('hep yuvarlanan', dict(yurur=30.0, uyur=-30.0), lambda y: not np.asarray(y['asleep'])[np.asarray(y['alive'])].any()), ('uyuyan', dict(yurur=-30.0, uyur=30.0), lambda y: np.asarray(y['asleep'])[np.asarray(y['alive'])].all())):
    p = ayar(yavru_durum='kopya', switch_rate=1.0) if ad == 'uyuyan' else ayar(yavru_durum='kopya'); s = durum(p, **kw)
    if ad == 'uyuyan': s = dict(s, asleep=s['alive'])
    a, b = (kos(od, q, s, 200)[0] for q in (p, dict(p, **PAR))); ok(f'7 {ad}: 200 adım None ile bayt aynı', not fark(a, b) and sart(a) and np.asarray(a['alive']).any(), str(fark(a, b)))

# ---- 8 sürüm 11'e bellekte eklenen yama (Ek 4 (a))
W = A.v11_dunyasi('paralel'); p = ayar(yavru_durum='kopya', **PAR); s = durum(p); a, b = kos(od, p, s, 400)[0], kos(W.oe, p, s, 400)[0]
ok('8a yamalı sürüm 11, tek kopyada, paralel duvarla o6_jax_e_duvar.py ile bayt aynı', not fark(a, b), str(fark(a, b)))
V = A.v11_dunyasi('eski'); a, b = kos(V.oe, p, s, 100)[0], kos(V.oe, dict(p, duvar=None), s, 100)[0]; ok('8b yamasız sürüm 11 `duvar`ı sessizce yok sayar (Ek 4 (a)’nın gerekçesi); yamalı olan geçersiz değeri reddeder', not fark(a, b))
try: W.oe.make_engine(dict(p, duvar='x')); x = False
except ValueError: x = True
ok('8c yamalı sürüm 11 duvar değerini okuyor', x and W.params(4.0, True)['duvar'] == 'paralel' and V.params(4.0, True)['duvar'] is None)
print(f'\n{N[0]}/{N[1]} geçti'); sys.exit(N[0] != N[1])
