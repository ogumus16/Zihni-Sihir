"""o6_jax_e.py modül sınamaları (küçük gölet). Kullanım: python test_o6_e.py"""
import numpy as np
import jax, jax.numpy as jnp
import o6_jax_e as oe

SMALL = dict(oe.DEFAULT_E, shape=(32, 32, 16), nmax=600, n0=150, rock_R=4, rock_edge_len=16,
             ramp_x_bottom=10, ramp_y_len=16, src_R=4.0)
results = []


def check(name, cond, info=''):
    results.append((name, bool(cond))); print(f"[{'GEÇTİ' if cond else 'KALDI'}] {name} {info}")


def P(**kw):
    q = dict(SMALL); q.update(kw); return q


def blank_genome(p, n):
    lay, GL = oe.layout(p['H']); G = np.zeros((n, GL))
    for k, v in oe.INIT_TRAITS['kimyasal'].items():
        a, b = lay[k]; G[:, a:b] = v
    return G, lay


# 1) Toplam kimyasal akış her geometride aynı
tot = {}
for src in ['dip', 'rampa', 'nokta']:
    p = P(source=src); eng = oe.make_engine(p)
    tot[src] = float(eng['rock_of'](jnp.asarray([10.0, 10.0])).sum())
check('En yüksek (adlandırılan) akış eşit (dip, rampa, nokta)', np.allclose(list(tot.values()), tot['dip'], rtol=1e-4), tot)

# 2) Rampa yüzeyden dibe uzanıyor
p = P(source='rampa'); r = np.asarray(oe.make_engine(p)['rock_of'](jnp.zeros(2))) > 0
zs = np.unique(np.argwhere(r)[:, 2])
check('Rampa her derinlikte kaynak hücresi içeriyor', len(zs) == p['shape'][2], f"katman sayısı {len(zs)}")

# 3) Tuz korunumu ve sınırlı kimyasal (300 adım, üreme açık)
for src in ['dip', 'nokta']:
    p = P(source=src, src_speed=0.2 if src == 'nokta' else 0.0); eng = oe.make_engine(p)
    s = oe.init_state(p, 1); s0 = oe.summary(p, s, eng)
    s, out = jax.jit(lambda s: eng['chunk'](s, 300))(s); s1 = oe.summary(p, s, eng)
    drift = abs(s1['salt'] - s0['salt']) / s0['salt']
    check(f'Tuz korunumu ({src})', drift < 1e-3, f"kayma {drift:.2e}, N {s0['N']}->{s1['N']}")
    Cmax = float(np.asarray(s['C']).max())
    check(f'Kimyasal derişimi sınırlı ({src})', Cmax <= p['C_max'] + 1e-3, f"en yüksek {Cmax:.3f}")

# 4) Tüketim derişimi düşürüyor (tükenme bölgesi)
p = P(source='dip'); eng = oe.make_engine(p)
G, lay = blank_genome(p, 100)
rock = np.argwhere(np.asarray(eng['rock_of'](jnp.zeros(2))) > 0)
pos = rock[np.arange(100) % len(rock)]
s_with = oe.init_state(p, 2, G_init=G, pos_init=pos)
s_none = oe.init_state(p, 2, G_init=G[:1], pos_init=np.array([[31, 31, 0]]))
e_nr = oe.cached_engine(p, no_repro=True); f = jax.jit(lambda s: e_nr['chunk'](s, 100))
Cw = float(np.asarray(f(s_with)[0]['C'])[rock[:, 0], rock[:, 1], rock[:, 2]].mean())
Cn = float(np.asarray(f(s_none)[0]['C'])[rock[:, 0], rock[:, 1], rock[:, 2]].mean())
print(f"[BİLGİ] Kaynak hücrelerinde derişim: 100 canlıyla {Cw:.3f}, canlısız {Cn:.3f} "
      f"(düşüş %{100 * (1 - Cw / Cn):.1f}; kaynak her adım neredeyse doyuyor, tükenme bölgesi zayıf -> tasarım kararı)")

# 4b) Kaynak alanı büyütülünce toplam akış aynı, yerel tükenme güçlü
for sc in [1.0, 2.5]:
    p = P(source='dip', dip_scale=sc); eng = oe.make_engine(p)
    rk = np.asarray(eng['rock_of'](jnp.zeros(2)))
    print(f"[BİLGİ] dip_scale {sc}: kaynak hücresi {int((rk > 0).sum())}, hücre başına akış {rk[rk > 0].mean():.3f}, toplam {rk.sum():.1f}")
p1 = P(source='dip'); p2 = P(source='dip', dip_scale=2.5)
check('dip_scale toplam akışı korumuyor değil', abs(float(oe.make_engine(p2)['rock_of'](jnp.zeros(2)).sum()) - 40.0) < 1e-3)
def depletion(p):
    eng = oe.make_engine(p); G, lay = blank_genome(p, 300)
    rock = np.argwhere(np.asarray(eng['rock_of'](jnp.zeros(2))) > 0)
    pos = rock[np.arange(300) % len(rock)]
    e_nr = oe.cached_engine(p, no_repro=True); f = jax.jit(lambda s: e_nr['chunk'](s, 100))
    Cw = np.asarray(f(oe.init_state(p, 2, G_init=G, pos_init=pos))[0]['C'])[rock[:, 0], rock[:, 1], rock[:, 2]].mean()
    Cn = np.asarray(f(oe.init_state(p, 2, G_init=G[:1], pos_init=np.array([[31, 31, 0]])))[0]['C'])[rock[:, 0], rock[:, 1], rock[:, 2]].mean()
    return 1 - Cw / Cn
d1, d2 = depletion(p1), depletion(p2)
check('Hücre başına akış düşünce yerel tükenme güçleniyor', d2 > 2 * d1, f"tükenme %{100*d1:.1f} -> %{100*d2:.1f} (300 canlı)")

# 5) Kendini gölgeleme
p = P(source='dip'); eng = oe.make_engine(p)
lay, GL = oe.layout(p['H'])
def photo_genomes(n):
    G = np.zeros((n, GL)); a, b = lay['photo']; G[:, a:b] = 5.0
    for k in ['chem', 'het', 'pred']:
        a, b = lay[k]; G[:, a:b] = -5.0
    return G
top = 40
G = photo_genomes(top + 1); pos = np.array([[16, 16, 0]] * top + [[16, 16, 5]])
s = oe.init_state(p, 3, G_init=G, pos_init=pos)
L_sh = float(np.asarray(eng['light_field'](s, 1.0))[16, 16, 5])
s2 = oe.init_state(p, 3, G_init=G[-1:], pos_init=pos[-1:])
L_free = float(np.asarray(eng['light_field'](s2, 1.0))[16, 16, 5])
check('Üstteki fotosentetikler alttakinin ışığını azaltıyor', L_sh < 0.5 * L_free, f"gölgeli {L_sh:.3f}, açık {L_free:.3f}")
Gc, _ = blank_genome(p, top + 1)
s3 = oe.init_state(p, 3, G_init=Gc, pos_init=pos)
L_ch = float(np.asarray(eng['light_field'](s3, 1.0))[16, 16, 5])
check('Fotosentetik olmayanlar daha az gölgeliyor', L_sh < L_ch < L_free, f"kimyasal üreticilerin altında {L_ch:.3f}")
check('Gölgeleme yalnızca o sütunda', abs(float(np.asarray(eng['light_field'](s, 1.0))[5, 5, 5]) - L_free) < 1e-6)

# 6) Işık yönü girdisi: yukarı bakan pozitif, aşağı bakan negatif, yatay ~0 (gürültüsüz)
p = P(source='dip', sensor_sd=0.0); eng = oe.make_engine(p)
G, _ = blank_genome(p, 3); pos = np.array([[16, 16, 8]] * 3)
s = oe.init_state(p, 4, G_init=G, pos_init=pos)
s = dict(s); s['head'] = s['head'].at[:3].set(jnp.asarray([5, 4, 0]))   # yukarı, aşağı, +x
x = np.asarray(eng['perceive'](s, 1.0, 0.0, jax.random.PRNGKey(0))['x'])[:3, 7]
check('Işık yönü girdisi doğru işaretli', x[0] > 0.2 and x[1] < -0.2 and abs(x[2]) < 1e-6, np.round(x, 3))
xn = np.asarray(eng['perceive'](s, 0.0, 0.0, jax.random.PRNGKey(0))['x'])[:3, 7]
check('Gece ışık yönü girdisi sıfıra yakın', np.all(np.abs(xn) < 1e-6), np.round(xn, 4))

# 7) Kaldırma kuvveti: yukarı eğilimli genomlar yükseliyor, aşağı eğilimliler alçalıyor
p = P(source='dip'); eng = oe.make_engine(p, no_repro=True)
G, lay = blank_genome(p, 100); a, b = lay['b_out']
Gu = G.copy(); Gu[:, a + 3] = 5.0; Gd = G.copy(); Gd[:, a + 3] = -5.0
pos = np.array([[16, 16, 8]] * 100)
f = jax.jit(lambda s: eng['chunk'](s, 150))
zu = np.asarray(f(oe.init_state(p, 5, G_init=Gu, pos_init=pos))[0]['pos'])[:100, 2].mean()
zd = np.asarray(f(oe.init_state(p, 5, G_init=Gd, pos_init=pos))[0]['pos'])[:100, 2].mean()
check('Kaldırma kuvveti dikey konumu yönlendiriyor', zu < 4 and zd > 12, f"yukarı {zu:.1f}, aşağı {zd:.1f} (başlangıç 8, 150 adım)")

# 8) Uyanma süresi ve bedeli
p = P(source='dip', switch_rate=1.0, wake_steps=20, temp_amp=0.0, weather_sd=0.0); eng = oe.make_engine(p, no_repro=True)
G, lay = blank_genome(p, 50); a, b = lay['b_out']; G[:, a + 1] = -30.0      # uyku isteği ~0 -> uyanmak ister
sep50 = np.array([[2 + 3 * (i % 10), 2 + 6 * (i // 10), 8] for i in range(50)])
s = oe.init_state(p, 6, G_init=G, pos_init=sep50); s = dict(s)
s['asleep'] = s['asleep'].at[:50].set(True)
traj = []
st = s
for i in range(30):
    st, _ = eng['step'](st, None); traj.append(float(np.asarray(st['asleep'])[:50].mean()))
first_awake = next((i + 1 for i, v in enumerate(traj) if v < 0.5), None)
check('Uyanma wake_steps kadar sürüyor', first_awake is not None and 20 <= first_awake <= 22, f"uyanma adımı {first_awake}")
p0 = dict(p, wake_cost=0.0); eng0 = oe.make_engine(p0, no_repro=True)
st0, _ = eng0['step'](s, None); st1, _ = eng['step'](s, None)
dcost = float(np.asarray(st0['E'])[:50].mean() - np.asarray(st1['E'])[:50].mean())
check('Uyanma bedeli uyanışın başladığı adımda alınıyor', abs(dcost - p['wake_cost']) < 1e-4, f"fark {dcost:.4f}")
st0, _ = eng0['step'](st0, None); st1, _ = eng['step'](st1, None)
d2 = float(np.asarray(st0['E'])[:50].mean() - np.asarray(st1['E'])[:50].mean()) - dcost
check('Uyanma bedeli sonraki adımda yeniden alınmıyor', d2 < 0.02, f"ek fark {d2:.4f} (ayrı hücreler; yalnızca bedelin ürettiği atıktan)")
# uyku kapalı
engoff = oe.make_engine(p, no_repro=True, sleep_off=True); st, _ = engoff['step'](s, None)
check('Uyku kapalı kipinde kimse uyumuyor', not bool(np.asarray(st['asleep']).any()))

# 9) Uyurken gürültü artıyor
p = P(source='dip'); eng = oe.make_engine(p)
G, _ = blank_genome(p, 200); s = oe.init_state(p, 7, G_init=G, pos_init=np.array([[16, 16, 8]] * 200)); s = dict(s)
xa = np.asarray(eng['perceive'](s, 1.0, 0.0, jax.random.PRNGKey(1))['x'])[:200, 1]
s['asleep'] = s['asleep'].at[:200].set(True)
xs = np.asarray(eng['perceive'](s, 1.0, 0.0, jax.random.PRNGKey(1))['x'])[:200, 1]
check('Uyurken duyu gürültüsü sleep_noise_mult kat', abs(xs.std() / xa.std() - p['sleep_noise_mult']) < 0.5,
      f"oran {xs.std() / xa.std():.2f}")

# 10) Bellek sıfırlama düzeyleri
for mode in ['h', 'zaman']:
    p = P(source='dip'); eng = oe.make_engine(p, ablate=mode, no_repro=True)
    s = oe.init_state(p, 8); s = dict(s); s['dE_prev'] = s['dE_prev'] + 0.5
    st, _ = eng['step'](s, None)
    x = np.asarray(eng['perceive'](s, 1.0, 0.0, jax.random.PRNGKey(0))['x'])[:5, 6]
    check(f"Sıfırlama '{mode}': iç durum sıfır", np.abs(np.asarray(st['h'])).max() == 0)
    check(f"Sıfırlama '{mode}': zaman girdisi {'sıfır' if mode == 'zaman' else 'korunuyor'}",
          (np.abs(x).max() == 0) if mode == 'zaman' else (np.abs(x).min() > 0.5))

# 11) Kaynak hareketi: sürüklenme hızı ve sıçrama oranı
p = P(source='nokta', src_speed=0.1, src_turn_sd=0.0, src_jump_rate=0.0); eng = oe.make_engine(p, no_repro=True)
s = oe.init_state(p, 9, src_init=(8.0, 16.0)); s = dict(s); s['src_ang'] = jnp.float32(0.0)
st, _ = jax.jit(lambda s: eng['chunk'](s, 100))(s)
dx = float(np.asarray(st['src'])[0] - 8.0)
check('Sürüklenme hızı doğru', abs(dx - 10.0) < 0.05, f"100 adımda {dx:.2f} hücre")
p = P(source='nokta', src_speed=0.0, src_jump_rate=0.01); eng = oe.make_engine(p, no_repro=True)
s = oe.init_state(p, 10, src_init=(16.0, 16.0)); jumps = 0; prev = np.asarray(s['src'])
f = jax.jit(lambda s: eng['chunk'](s, 1))
st = s
for i in range(1000):
    st, _ = f(st); cur = np.asarray(st['src'])
    jumps += int(np.abs(cur - prev).sum() > 1e-6); prev = cur
check('Sıçrama oranı doğru', 4 <= jumps <= 18, f"1000 adımda {jumps} sıçrama (beklenen ~10)")

# 12) Kuşak penceresi, ölüm sayaçları, tarafsız başlangıç, toplu çalışma, S ve İ koşulları
p = P(source='dip'); eng = oe.cached_engine(p)
s = oe.init_state(p, 11); f = jax.jit(lambda s: eng['chunk'](s, 400)); s, _ = f(s)
sm = oe.summary(p, s, eng)
check('Kuşak penceresi ölçülüyor', sm['gen_window'] > 0, f"{sm['gen_window']:.0f} adım; açlık {sm['starved']}, yaşlılık {sm['old_deaths']}")
s = oe.reset_window(s)
check('Pencere sıfırlanıyor', float(np.asarray(s['rep_n_w'])) == 0.0)
pt = P(source='nokta', start='tarafsiz'); st = oe.init_state(pt, 12)
z = np.asarray(st['pos'])[:pt['n0'], 2]
check('Tarafsız başlangıç: konumlar bütün derinliklere yayılıyor', z.min() == 0 and z.max() == pt['shape'][2] - 1)
for c in ['I', 'S']:
    pc = P(source='nokta', condition=c, src_speed=0.05); e = oe.make_engine(pc)
    ss = oe.stack_states([oe.init_state(pc, 20), oe.init_state(pc, 21)])
    ss, o = jax.jit(jax.vmap(lambda s: e['chunk'](s, 100)))(ss)
    check(f'Toplu çalışma ve koşul {c}', np.asarray(o).shape == (2, 100, 6) and np.isfinite(np.asarray(o)).all(),
          f"N {np.asarray(o)[:, -1, 0]}")

# 13) Standart test kipleri ve 'nokta' kaydırması
p = P(source='nokta', src_speed=0.05); eng = oe.make_engine(p)
s = oe.init_state(p, 13); s, _ = jax.jit(lambda s: eng['chunk'](s, 200))(s)
w = jax.tree_util.tree_map(np.asarray, s); al = w['alive']
G, pos = w['G'][al][:50], w['pos'][al][:50]
res = {m: oe.standard_pond_test(p, G, pos, src_final=w['src'], steps=200, **kw)
       for m, kw in [('denetim', {}), ('h', dict(ablate='h')), ('zaman', dict(ablate='zaman')),
                     ('donuk', dict(freeze=True)), ('uykusuz', dict(sleep_off=True))]}
check('Standart test beş kipte çalışıyor', all(np.isfinite(v['gain']) for v in res.values()),
      {k: round(v['gain'], 4) for k, v in res.items()})
check('Uykusuz kipte uyku oranı sıfır', res['uykusuz']['asleep'] == 0.0)

# 14) Sürüm 2: karanlık gölet
p = P(source='dip', light_scale=0.0); eng = oe.make_engine(p, no_repro=True)
G = photo_genomes(100); pos = np.array([[16, 16, 0]] * 100)
s = oe.init_state(p, 30, G_init=G, pos_init=pos)
_, out_d = jax.jit(lambda s: eng['chunk'](s, 300))(s)
pl = P(source='dip', light_scale=1.0); eng_l = oe.make_engine(pl, no_repro=True)
_, out_l = jax.jit(lambda s: eng_l['chunk'](s, 300))(oe.init_state(pl, 30, G_init=G, pos_init=pos))
gd, gl = float(np.asarray(out_d)[:, 4].sum()), float(np.asarray(out_l)[:, 4].sum())
check('Karanlık gölette ışık sıfır', float(np.asarray(out_d)[:, 3].max()) == 0.0)
check('Karanlıkta fotosentetiklerin kazancı yalnızca kalıntı (kimyasal pay)', gd < 0.01 * gl,
      f"karanlık {gd:.4f}, aydınlık {gl:.2f}")
sd_ = dict(s); xd = np.asarray(eng['perceive'](sd_, 0.0, 0.0, jax.random.PRNGKey(0))['x'])[:100, 7]
check('Karanlıkta ışık yönü girdisi yalnızca gürültü', abs(xd.mean()) < 0.05, f"ortalama {xd.mean():.4f}")

# 15) Kaldırma kuvveti durumu: zaman sabiti, uykuda korunma, kalıtım
p = P(source='dip'); lay, GL = oe.layout(p['H'])
G, _ = blank_genome(p, 50); a, _ = lay['b_out']; G[:, a + 3] = 5.0; G[:, a + 1] = -30.0
s = oe.init_state(p, 31, G_init=G, pos_init=np.array([[16, 16, 8]] * 50))
st, _ = oe.make_engine(p, no_repro=True, sleep_off=True)['step'](s, None)
exp1 = np.tanh(5.0) / p['buoy_tau']
check('Kaldırma durumu buoy_tau ile yaklaşıyor', np.allclose(np.asarray(st['bst'])[:50], exp1, atol=1e-3),
      f"bir adımda {float(np.asarray(st['bst'])[:50].mean()):.4f} (beklenen {exp1:.4f})")
sa = dict(s); sa['asleep'] = sa['asleep'].at[:50].set(True); sa['bst'] = sa['bst'].at[:50].set(-0.6)
G2 = G.copy(); G2[:, a + 1] = 30.0       # uyumak istiyor
sa['G'] = sa['G'].at[:50].set(jnp.asarray(G2, jnp.float32))
st, _ = oe.make_engine(p, no_repro=True)['step'](sa, None)
check('Uyurken kaldırma durumu değişmiyor', np.allclose(np.asarray(st['bst'])[:50], -0.6))
sr = dict(s); sr['E'] = sr['E'].at[:50].set(30.0); sr['bst'] = sr['bst'].at[:50].set(0.7)
st, _ = oe.make_engine(p, sleep_off=True)['step'](sr, None)
born = np.asarray(st['alive']) & (np.asarray(st['age']) == 0)
par_val = 0.7 + (np.tanh(5.0) - 0.7) / p['buoy_tau']
check('Yavru kaldırma durumunu annesinden devralıyor', born.sum() > 0 and np.allclose(np.asarray(st['bst'])[born], par_val, atol=1e-3),
      f"{int(born.sum())} yavru, değer {float(np.asarray(st['bst'])[born].mean()):.4f}")

# 16) Uyanma süresince bedel uyanık düzeyinde
p = P(source='dip', switch_rate=1.0, wake_steps=20, wake_cost=0.0, temp_amp=0.0, weather_sd=0.0, sensor_sd=0.0)
eng = oe.make_engine(p, no_repro=True)
G, lay = blank_genome(p, 100); a, _ = lay['b_out']
G[:50, a + 1] = -30.0; G[50:, a + 1] = 30.0       # ilk 50 uyanmak, son 50 uyumaya devam etmek istiyor
sep100 = np.array([[1 + 3 * (i % 10), 1 + 3 * (i // 10), 8] for i in range(100)])
s = dict(oe.init_state(p, 32, G_init=G, pos_init=sep100))
s['asleep'] = s['asleep'].at[:100].set(True)
st1, _ = eng['step'](s, None); st2, _ = eng['step'](st1, None)
dE = np.asarray(st1['E'])[:100] - np.asarray(st2['E'])[:100]
ratio = (dE[:50].mean() - p['cost_B']) / (dE[50:].mean() - p['cost_B'])   # cost_B her durumda sabit
check('Uyanan canlının metabolik bedeli uyuyanın 1/sleep_factor katı', abs(ratio - 1 / p['sleep_factor']) < 0.25,
      f"oran {ratio:.2f} (beklenen {1 / p['sleep_factor']:.1f}; cost_B çıkarıldı)")

# 17) Sürüm 3: mağara kipi – dönemsel sinyal yok, sıcaklık kaynaktan
pc = P(source='nokta', ortam='magara', src_speed=0.0, sensor_sd=0.0)
eng = oe.make_engine(pc)
s = oe.init_state(pc, 40, src_init=(16.0, 16.0))
s2, out = jax.jit(lambda s: eng['chunk'](s, 600))(s)
o = np.asarray(out)
check('Mağara: ışık ve genel sıcaklık her adımda sıfır (günlük döngü yok)', np.all(o[:, 2] == 0) and np.all(o[:, 3] == 0))
V = np.asarray(s['V']); C = np.asarray(s['C']); bot = pc['shape'][2] - 1
check('Mağara: en sıcak nokta kaynakta, sıcaklık uzaklıkla düşüyor',
      np.unravel_index(V.argmax(), V.shape)[:2] in [(15, 16), (16, 15), (16, 16), (15, 15), (16, 17), (17, 16)] and V[16, 16, bot] > 5 * V[2, 2, bot],
      f"kaynakta {pc['t_vent'] * V[16, 16, bot] / float(s['vref']):.3f}, köşede {pc['t_vent'] * V[2, 2, bot] / float(s['vref']):.4f}")
r = np.corrcoef(V[:, :, bot].ravel(), C[:, :, bot].ravel())[0, 1]
check('Mağara: canlısız dengede sıcaklık ve kimyasal aynı karışım doğrusunda', r > 0.98, f"r = {r:.4f}")
G, lay = blank_genome(pc, 300)
rock = np.argwhere(np.asarray(eng['rock_of'](jnp.asarray([16.0, 16.0]))) > 0)
posr = rock[np.arange(300) % len(rock)]
e_nr = oe.make_engine(pc, no_repro=True); f = jax.jit(lambda s: e_nr['chunk'](s, 100))
sw = f(oe.init_state(pc, 41, G_init=G, pos_init=posr, src_init=(16.0, 16.0)))[0]
sn = f(oe.init_state(pc, 41, G_init=G[:1], pos_init=np.array([[2, 2, bot]]), src_init=(16.0, 16.0)))[0]
dC = 1 - np.asarray(sw['C'])[16, 16, bot] / np.asarray(sn['C'])[16, 16, bot]
dV = abs(1 - np.asarray(sw['V'])[16, 16, bot] / np.asarray(sn['V'])[16, 16, bot])
check('Mağara: canlılar kimyasalı tüketiyor, ısıyı tüketmiyor', dC > 0.03 and dV < 1e-4, f"kimyasal düşüşü %{100 * dC:.1f}, sıcaklık farkı {dV:.1e}")
xin = np.asarray(eng['perceive'](s, 0.0, 0.0, jax.random.PRNGKey(0))['x'])[:pc['n0'], 2]
pos = np.asarray(s['pos'])[:pc['n0']]
expv = pc['t_vent'] * V[pos[:, 0], pos[:, 1], pos[:, 2]] / float(s['vref'])
check('Mağara: sıcaklık girdisi kaynak sıvısından geliyor', np.allclose(xin, expv, atol=1e-5))
salt0 = oe.summary(pc, s, eng)['salt']; salt1 = oe.summary(pc, s2, eng)['salt']
check('Mağara: tuz korunuyor (sabit karışma)', abs(salt1 - salt0) / salt0 < 1e-3, f"kayma {abs(salt1 - salt0) / salt0:.1e}")
check('Isınma süresi bozunmaya göre', oe.n_warm(pc) == int(5 / pc['c_decay']) and oe.n_warm(dict(pc, c_decay=0.0005)) == 10000)

# 18) Dış bellek sıfırlaması
for mode, z_waste, z_dE in [('atik', True, False), ('hepsi', True, True)]:
    p = P(source='dip'); eng = oe.make_engine(p, ablate=mode, no_repro=True)
    s = dict(oe.init_state(p, 42)); s['dE_prev'] = s['dE_prev'] + 0.5; s['W'] = s['W'] + 0.3
    x = np.asarray(eng['perceive'](s, 1.0, 0.0, jax.random.PRNGKey(0))['x'])[:5]
    ok = ((np.abs(x[:, 5]).max() == 0) == z_waste) and ((np.abs(x[:, 6]).max() == 0) == z_dE)
    st, _ = eng['step'](s, None)
    ok = ok and (np.abs(np.asarray(st['h'])).max() == 0) == (mode == 'hepsi')
    check(f"Sıfırlama '{mode}' doğru girdileri kapatıyor", ok)

# 19) Sürüm 4: gerçek giriş sayacı, kör pilot özeti, 1b ayar kalıbı, mağarada ışık hesabı yok
pc = oe.params_1b('E0', shape=(32, 32, 16), nmax=600, n0=150, src_R=4.0)
eng = oe.make_engine(pc, no_repro=True)
s = oe.init_state(pc, 50, src_init=(16.0, 16.0))
rock = eng['rock_of'](jnp.asarray([16.0, 16.0]))
st, _ = eng['step'](s, None)
# beklenen giriş: adımın sonundaki tüketim sonrası C'ye göre; tek adımda bağımsız yeniden hesap
check('Gerçek giriş sayacı artıyor ve adlandırılan akıştan küçük',
      0 < float(st['chem_in_w']) < float(rock.sum()) and float(st['win_t']) == 1.0,
      f"giriş {float(st['chem_in_w']):.2f}, adlandırılan {float(rock.sum()):.1f}")
st2, _ = jax.jit(lambda s: eng['chunk'](s, 200))(st)
ps = oe.pilot_summary(pc, st2)
check('Kör pilot özeti yalnızca izinli alanları içeriyor', tuple(ps) == oe.PILOT_KEYS and
      not any(k in ps for k in ['eta', 'photo', 'chem', 'dist_src_med', 'gain', 'depth_mean']), ps)
sr = oe.reset_window(st2)
check('Pencere sıfırlama giriş sayacını da sıfırlıyor', float(sr['chem_in_w']) == 0 and float(sr['win_t']) == 0)
try:
    oe.params_1b('E2'); ok = False
except ValueError:
    ok = True
check('1b kalıbı: E1–E3 hız verilmeden çalışmıyor', ok)
pn = oe.params_1b('N')
check('1b kalıbı: N = mağara, homojen kaynak, koşul 0, kimyasal başlangıç, derinlik 8',
      pn['ortam'] == 'magara' and pn['source'] == 'homojen' and tuple(pn['shape']) == (128, 128, 8) and pn['condition'] == '0' and pn['start'] == 'kimyasal')
x = np.asarray(eng['perceive'](s, 1.0, 0.0, jax.random.PRNGKey(0))['x'])[:150]
check('Mağarada ışık ve ışık yönü girdileri yalnızca gürültü (ışık alanı hesaplanmıyor)',
      abs(x[:, 3].mean()) < 0.05 and abs(x[:, 7].mean()) < 0.05)

# 20) Homojen kaynak (negatif kontrol): eğim yok, toplam giriş ayarlanabilir, başlangıç her yere
ph_ = oe.params_1b('N', shape=(32, 32, 8), nmax=600, n0=150, homo_flux=12.0)
eng = oe.make_engine(ph_)
r = np.asarray(eng['rock_of'](jnp.zeros(2)))
check('Homojen kaynak: her hücreye eşit, toplam homo_flux', np.allclose(r, r.flat[0]) and abs(r.sum() - 12.0) < 1e-3)
st = oe.init_state(ph_, 60)
C = np.asarray(st['C']); z = np.asarray(st['pos'])[:150]
check('Homojen kaynak: canlısız dengede kimyasal her yerde eşit', C.std() / C.mean() < 1e-4, f"ortalama {C.mean():.3f}")
check('Homojen kaynak: başlangıç konumları her yere yayılıyor', len(np.unique(z[:, 0])) > 20 and len(np.unique(z[:, 2])) > 4)
V = np.asarray(st['V'])
check('Homojen kaynak: sıcaklık her yerde eşit', V.std() / V.mean() < 1e-4)

# 21) Sürüm 5: ömür sayacı
pc = oe.params_1b('E0', shape=(32, 32, 8), nmax=600, n0=150, src_R=4.0)
eng = oe.make_engine(pc, no_repro=True)
s = oe.init_state(pc, 70, src_init=(16.0, 16.0))
s2, _ = jax.jit(lambda s: eng['chunk'](s, 300))(s)
w = jax.tree_util.tree_map(np.asarray, s2)
dead_n = 150 - int(w['alive'].sum())
check('Ömür sayacı ölüm sayısıyla tutarlı', int(w['death_n_w']) == dead_n, f"ölüm {dead_n}, sayaç {int(w['death_n_w'])}")
ls = oe.pilot_summary(pc, s2)['lifespan']
check('Ortalama ömür 0 ile koşu uzunluğu arasında', (dead_n == 0) or (0 < ls <= 300), f"ortalama ölüm yaşı {ls:.1f}")

# 22) Ortak ölçü işlevi (F-6)
check('Göreli kayıp Kademe 1 tanımıyla aynı', oe.goreli_kayip(0.2, 0.15) == (0.2 - 0.15) / 0.2 and np.isnan(oe.goreli_kayip(0.0, 0.1)))
pc = oe.params_1b('E0', shape=(32, 32, 8), nmax=300, n0=60, src_R=4.0)
G, _ = blank_genome(pc, 40)
mo = oe.bellek_olculeri(pc, G, steps=100, seeds=(777,), kipler=['M_zaman', 'M_plast'])
check('Bellek ölçüleri işlevi çalışıyor', set(mo) == {'gain', 'M_zaman', 'M_plast'} and np.isfinite(mo['gain']), {k: round(v, 4) for k, v in mo.items()})

print(f"\n{sum(ok for _, ok in results)}/{len(results)} sınama geçti")
