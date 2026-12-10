"""o6_jax_e.py sürüm 8 sınamaları (§24.30, R11-1: üremesiz testte bölünme benzetimi).
Kullanım: python test_o6_e8.py (o6_jax_e_v7.py aynı klasörde olmalı)."""
import numpy as np, jax
import o6_jax_e as oe
import o6_jax_e_v7 as v7

R = []
def check(ad, kosul, bilgi=''):
    R.append(bool(kosul)); print(f"[{'GEÇTİ' if kosul else 'KALDI'}] {ad} {bilgi}", flush=True)

def kucuk(**kw):
    # sürüm 9'da sayım örnekleyicisi değişti (§24.31); sürüm 7 eşdeğerliği κ_u ve λ kapalıyken sınanır
    return oe.params_1b('E0', **dict(dict(shape=(32, 32, 8), nmax=400, n0=120, src_R=4.0), **kw))

def fark(a, b):
    return max(float(np.abs(np.asarray(a[k], float) - np.asarray(b[k], float)).max()) for k in a if k != 'key')

# 1) Bayrak kapalıyken sürüm 7 ile birebir (üreme açık ve kapalı)
p0 = kucuk(bolunme_benzetimi=False)
for nr in (False, True):
    a, oa = jax.jit(lambda s: v7.make_engine(p0, no_repro=nr)['chunk'](s, 300))(v7.init_state(p0, 11))
    b, ob = jax.jit(lambda s: oe.make_engine(p0, no_repro=nr)['chunk'](s, 300))(oe.init_state(p0, 11))
    check(f'Bayrak kapalı, üreme {"kapalı" if nr else "açık"}: sürüm 7 ile birebir', fark(a, b) == 0.0)

# 2) Bayrak açık ama üreme açık: etkisiz
p1 = kucuk()
check('params_1b bayrağı açıyor', p1['bolunme_benzetimi'] is True)
a, _ = jax.jit(lambda s: v7.make_engine(p1)['chunk'](s, 300))(v7.init_state(p1, 11))
b, _ = jax.jit(lambda s: oe.make_engine(p1)['chunk'](s, 300))(oe.init_state(p1, 11))
check('Bayrak açık, üreme açık: sürüm 7 ile birebir', fark(a, b) == 0.0)

# 3) Tek adım: E > e_rep olan canlı (E − body)/2'ye iner, sayısı değişmez, yavru yok
lay, GL = oe.layout(4); n = 3
G = np.zeros((n, GL))
for k, v in dict(photo=-1.0, chem=2.0, het=-1.0, pred=-30.0).items():
    a_, b_ = lay[k]; G[:, a_:b_] = v
q = dict(p1, src_speed=0.0)
s = oe.init_state(q, 5, G_init=G, pos_init=np.array([[16, 16, 7], [5, 5, 7], [25, 25, 7]]), src_init=(16.0, 16.0))
E0 = np.array([q['e_rep'] + 2.0, q['e_rep'] - 1.0, q['e_rep'] + 0.5])
s = dict(s); s['E'] = s['E'].at[:n].set(E0)
e = oe.make_engine(q, no_repro=True, sleep_off=True)
s1, _ = e['step'](s, None)
E1 = np.asarray(s1['E'])[:n]; al = np.asarray(s1['alive'])
s_off = dict(s); en = oe.make_engine(dict(q, bolunme_benzetimi=False), no_repro=True, sleep_off=True)
E1n = np.asarray(en['step'](s_off, None)[0]['E'])[:n]
bek = np.where(E1n > q['e_rep'], (E1n - q['body']) / 2, E1n)
check('Bölünme benzetimi: E > e_rep → (E − body)/2, ötekiler aynı', np.allclose(E1, bek, atol=1e-6), f'{np.round(E1, 3)} / {np.round(bek, 3)}')
check('Bölünme benzetimi: canlı sayısı değişmez, sayaç işler', al.sum() == n and int(s1['births']) == int((E1n > q['e_rep']).sum()))

# 4) Standart test boyunca enerji: bayraksız sınırsız birikir, bayrakla e_rep'i aşmaz
Gk = np.repeat(G[:1], 60, 0)
def emax(pp):
    ee = oe.make_engine(pp, no_repro=True)
    s = oe.init_state(pp, 777, G_init=Gk, src_init=oe.test_src(pp))
    f = jax.jit(lambda s: ee['chunk'](s, 200)); m = []
    for _ in range(10):
        s, _o = f(s); E = np.asarray(s['E'])[np.asarray(s['alive'])]; m.append(float(E.max()) if len(E) else 0.0)
    return max(m)
m_on = emax(dict(p1)); m_off = emax(dict(p1, bolunme_benzetimi=False))
check('Standart test: bayrakla enerji e_rep\'i aşmaz', m_on <= q['e_rep'] + 1e-6, f'en yüksek {m_on:.2f} (e_rep {q["e_rep"]})')
check('Standart test: bayraksız enerji e_rep\'i aşıyordu (R11-1 bulgusu)', m_off > q['e_rep'], f'en yüksek {m_off:.2f}')

print(f"\n{sum(R)}/{len(R)} sınama geçti")
