"""o6_degerC.py sınamaları (küçük gölet; sonuçlar veri değildir)."""
import numpy as np, sys
import o6_jax_e as oe, o6_degerC as C
ok = 0; bad = 0
def chk(ad, kosul, bilgi=''):
    global ok, bad
    print(('GEÇTİ ' if kosul else 'KALDI ') + ad, bilgi, flush=True); ok += bool(kosul); bad += (not kosul)

p = C.params(4.0, kucuk=True); D = C.duzen(p); q = dict(p, nmax=C.NMAX_TEST)
C.N_KLON = 30
# 1 maske: belleksiz serbest kümede h sütunu, W_in, W_h, dEin ağırlığı yok
lay = D['lay']; fb = set(D['serbest']['belleksiz'])
chk('maske: W_in/W_h yok', not any(i in fb for i in range(*lay['W_in'])) and not any(i in fb for i in range(*lay['W_h'])))
chk('maske: W_out h sütunları ve dEin yok', not any(i in fb for i in D['Wout'][:, D['I']:].ravel()) and not any(i in fb for i in D['Wout'][:, 6]))
chk('maske: W_out şu anki girdiler serbest (yuvarlanma, uyku, kaldırma satırları)', all(i in fb for i in D['Wout'][[0, 1, 3]][:, [0, 1, 2, 4, 5, 8]].ravel()))
fm = set(D['serbest']['bellekli'])
chk('R10-3: değer çıkışı ve ışık girdileri iki ailede de aranmıyor', not any(i in fm for i in D['Wout'][2]) and (lay['b_out'][0] + 2) not in fm
    and not any(i in fm for i in D['Wout'][:, [3, 7]].ravel()))
chk('R10-3: belleksiz ailede tau ve b_h yok', not any(i in fb for k in ('tau', 'b_h') for i in range(*lay[k])))
chk('bellekli ailede iç durum yolları serbest', all(i in fm for k in ('W_h', 'tau', 'b_h') for i in range(*lay[k])) and all(i in fm for i in D['Wout'][0, D['I']:]))
chk('maske: eta, nötr, beslenme serbest değil', not any(i in set(D['serbest']['bellekli']) for k in ('eta', 'neutral', 'photo', 'chem', 'het', 'pred') for i in range(*lay[k])))
# 2 belleksiz genom ablasyona duyarsız (yapısal belleksizlik)
rng = np.random.default_rng(0)
Gn = C.tam_genom(p, D, 'belleksiz', rng.normal(0, 1, len(D['serbest']['belleksiz'])))
Gs = np.repeat(Gn[None].astype(np.float32), C.N_KLON, 0)
a = oe.standard_pond_test(q, Gs, steps=200, seed=777)['gain']; b = oe.standard_pond_test(q, Gs, steps=200, seed=777, ablate='zaman')['gain']
c = oe.standard_pond_test(q, Gs, steps=200, seed=777, ablate='h')['gain']
chk('belleksiz genom: zaman/h sıfırlaması kazancı değiştirmez', a == b == c, f'{a:.6g} {b:.6g} {c:.6g}')
# 3 bellekli rastgele genom ablasyona duyarlı
Gm = C.tam_genom(p, D, 'bellekli', rng.normal(0, 1, len(D['serbest']['bellekli'])))
Gs = np.repeat(Gm[None].astype(np.float32), C.N_KLON, 0)
a = oe.standard_pond_test(q, Gs, steps=200, seed=777)['gain']; b = oe.standard_pond_test(q, Gs, steps=200, seed=777, ablate='zaman')['gain']
chk('bellekli genom: zaman sıfırlaması kazancı değiştirir', a != b, f'{a:.6g} {b:.6g}')
# 4 kazanclar() standart testle aynı (aynı tohum, aynı nmax)
g1 = C.kazanclar(p, [Gm, Gn], 200, 777)
g2 = [oe.standard_pond_test(q, np.repeat(G[None].astype(np.float32), C.N_KLON, 0), steps=200, seed=777)['G'] for G in (Gm, Gn)]
chk('kazanclar = standard_pond_test', np.allclose(g1, g2, rtol=1e-5), f'{g1} {g2}')
# 5 toplu işleme: dolgu sonucu etkilemez, sıra korunur
g3 = C.kazanclar(p, [Gn, Gm, Gn], 200, 777)
chk('toplu işleme sırası/dolgu', np.allclose(g3, [g1[1], g1[0], g1[1]], rtol=1e-5))
g4 = C.kazanclar(p, [Gm, Gm, Gn], 200, [777, 778, 777])
g5 = C.kazanclar(p, [Gm], 200, 778)
chk('tohum listesi = ayrı çağrılar', np.allclose(g4, [g1[0], g5[0], g1[1]], rtol=1e-5), f'{g4}')
C.TOPLU = 2
g6 = C.kazanclar(p, [Gn, Gm, Gn], 200, 777)
chk('küçük toplu (2) ile aynı sonuç', np.allclose(g6, g3, rtol=1e-5)); C.TOPLU = 32
# 6 EMA genomu: iki birim, kimyasal girdisi, zaman sabitleri doğru yazılmış
Ge = C.ema(p, D, 0.5, 0.01, 20, -1, 1)
tau = 1 / (1 + np.exp(-Ge[lay['tau'][0]:lay['tau'][0] + 2]))
Win = Ge[lay['W_in'][0]:lay['W_in'][1]].reshape(D['H'], D['I'])
chk('EMA: tau ve W_in', np.allclose(tau, [0.5, 0.01], atol=1e-6) and Win[0, 1] == 1 and Win[1, 1] == 1 and abs(Win).sum() == 2)
chk('EMA: çıkış h_yavaş − h_hızlı', Ge[D['Wout'][0, D['I']]] == -20 and Ge[D['Wout'][0, D['I'] + 1]] == 20)
chk('taban: uyku isteği düşük, kaldırma 0', Ge[lay['b_out'][0] + 1] == -10 and Ge[lay['b_out'][0] + 3] == 0)
Ge6 = C.ema(p, D, 0.5, 0.05, 20, -1, 6, g=0.2)
Win6 = Ge6[lay['W_in'][0]:lay['W_in'][1]].reshape(D['H'], D['I'])
chk('EMA dEin (R10-5): tek yavaş birim, kazanç g, çıkış −w/g', np.isclose(Win6[1, 6], 0.2) and abs(Win6).sum() - 0.2 < 1e-6
    and np.isclose(Ge6[D['Wout'][0, D['I'] + 1]], -100) and Ge6[D['Wout'][0, D['I']]] == 0)
Geg = C.ema(p, D, 0.5, 0.01, 20, -1, 1, g=0.04)
chk('EMA kimyasal (R10-5): giriş kazancı g ve çıkış w/g', np.isclose(Geg[lay['W_in'][0] + 1], 0.04) and np.isclose(Geg[D['Wout'][0, D['I'] + 1]], 500))
B = C.baslangiclar(p, D, 'bellekli', {'bellekli': dict(G=Ge.tolist())}, 0)
ib = D['serbest']['bellekli']; j1 = int(np.where(ib == lay['b_out'][0] + 1)[0][0])
chk('R10-4: rastgele başlangıçlarda uyku isteği ≈ −10 korunur', all(abs(B[k][j1] + 10) < 4 for k in ('rastgele_genis',)),
    f"{B['rastgele_genis'][j1]:.2f}")
jt = [int(np.where(ib == i)[0][0]) for i in range(*lay['tau'])]
tt = 1 / (1 + np.exp(-B['rastgele_genis'][jt]))
chk('R10-4: geniş başlangıçta zaman sabitleri [0,003; 0,5]', tt.min() >= 0.003 and tt.max() <= 0.5, np.round(tt, 4))
# 7 EMA genomu belleğe dayanıyor (λ=4, 600 adım)
Gs = np.repeat(Ge[None].astype(np.float32), C.N_KLON, 0)
a = oe.standard_pond_test(q, Gs, steps=600, seed=777)['gain']; b = oe.standard_pond_test(q, Gs, steps=600, seed=777, ablate='zaman')['gain']
chk('EMA genomu: zaman sıfırlaması kazancı düşürür', b < a, f'{a:.5f} → {b:.5f}')
# 8 ES küçük: çalışır, tam test geçmişi tutulur, en iyi theta boyutu doğru
C.ES.update(pop=8, kusak=2, tam_aralik=1); C.KISA, C.TAM = 60, 120
r = C.es_kos(p, D, 'belleksiz', np.zeros(len(D['serbest']['belleksiz'])), 1)
chk('ES çalışır', len(r['gecmis']) == 2 and len(r['theta']) == len(D['serbest']['belleksiz']) and np.isfinite(r['tam_kazanc']))
r2 = C.es_kos(p, D, 'belleksiz', np.zeros(len(D['serbest']['belleksiz'])), 1)
chk('ES belirlenimci (aynı tohum)', r['theta'] == r2['theta'])
# 9 R9-1: bellekli aile belleksiz adayları da kapsar
el_s = {'bellekli': dict(tam_kazanc=0.01, G=Gm.tolist()), 'belleksiz': dict(tam_kazanc=0.05, G=Gn.tolist())}
es_s = {af: {'x': dict(tam_kazanc=0.0, theta=list(np.zeros(len(D['serbest'][af]))))} for af in ('bellekli', 'belleksiz')}
k, G, _ = C.en_iyi_genom(p, D, 'bellekli', el_s, es_s)
chk('R9-1: belleksiz daha iyiyse bellekli en iyi = belleksiz genom', k == 'belleksiz:el_yazimi' and np.array_equal(G, Gn.astype(np.float32)))
k, G, _ = C.en_iyi_genom(p, D, 'belleksiz', el_s, es_s)
chk('R9-1: belleksiz aile bellekli aday almaz', k == 'el_yazimi')
# 10 asama_el, asama_df, asama_rekabet uçtan uca (küçük; R10-9)
el = C.asama_el(p, D)
chk('R12-6: asama_el ikinci başlangıç öbür kanaldan', el['bellekli']['ayar2']['kanal'] != el['bellekli']['ayar']['kanal']
    and el['belleksiz']['ayar2']['kanal'] != el['belleksiz']['ayar']['kanal'])
chk('R12-6: üç başlangıç', set(C.baslangiclar(p, D, 'belleksiz', el, 0)) == set(C.BASLANGICLAR))
chk('R12-1, R12-4: aşama C ayarında net ölçü ve karışık başlangıç', p['test_olcusu'] == 'net' and p['test_baslangic'] == 'karisik')
chk('asama_el: iki aile, genom boyu doğru', set(el) == {'bellekli', 'belleksiz'} and len(el['bellekli']['G']) == D['GL'], el['belleksiz']['ayar'])
es_s = {af: {b: dict(tam_kazanc=-1.0, theta=list(np.zeros(len(D['serbest'][af])))) for b in ('a', 'b')} for af in ('bellekli', 'belleksiz')}
el2 = {'bellekli': dict(tam_kazanc=0.0, G=el['bellekli']['G']), 'belleksiz': dict(tam_kazanc=1.0, G=el['belleksiz']['G'])}
d = C.asama_df(p, D, el2, es_s)
chk('R14-3: asama_df yaşanabilirlik bayrağı', isinstance(d['yasanabilir'], bool))
chk('R14-2: goreli_kayip kısıtlı değeri 0\'da kırpar', oe.goreli_kayip(0.001, -0.01) == 1.0 and oe.goreli_kayip(0.1, 0.05) == 0.5 and np.isnan(oe.goreli_kayip(-0.1, 0.0)))
chk('R15-1: ΔF tanımı (_df)', C._df(0.1, 0.05) == 0.5 and C._df(-0.1, 0.05) == float('-inf') and np.isnan(C._df(-0.1, -0.05)) and C._df(0.1, -0.2) == 1.0)
ga = C._df_ga(np.array([-0.1, -0.2, 0.05]), np.array([0.1, 0.1, 0.1]))
chk('R15-1: bootstrap −∞ değerleri sıralamaya katıyor (nan üretmiyor)', ga[0] == float('-inf') and not np.isnan(ga[1]), ga)
chk('R15-1: sonlu durumda bootstrap eskisiyle uyumlu', np.all(np.isfinite(C._df_ga(np.array([0.1, 0.12, 0.11]), np.array([0.05, 0.06, 0.05])))))
chk('asama_df: 12 bağımsız tohum', len(d['G_bellekli']) == 12 == len(d['G_ozgun']))
chk('asama_df: belleksiz seçilince ΔF = 0 ve işaretli; ΔF_özgün aralığı yozlaşmamış', d['dF'] == 0 and d['bellekli_belleksizden']
    and d['dF_ozgun_GA90'][1] > d['dF_ozgun_GA90'][0], f"ΔF_özgün {d['dF_ozgun']:.3f} {np.round(d['dF_ozgun_GA90'], 3)}")
chk('asama_df: bellek ölçüleri bağımsız tohumlarda (R10-6)', np.isclose(d['ozgun_bellekli']['gain'], np.mean(d['G_ozgun']), rtol=1e-4),
    f"{d['ozgun_bellekli']['gain']:.5f} / {np.mean(d['G_ozgun']):.5f}")
rk = C.asama_rekabet(p, d['G_ozgun_bellekli_genom'], d['G_belleksiz_genom'], adim=300, gozlem=100, tohumlar=(777,))
chk('asama_rekabet: r ve tükenme öncesi r', np.isfinite(rk['r_ortalama']) and 'r_tukenme_oncesi_ortalama' in rk and len(rk['tohumlar'][0]['seri']) == 3,
    f"r {rk['r_ortalama']:.3f}, seri {rk['tohumlar'][0]['seri']}")
# 11 R11-1, R11-2
chk('R11-1: aşama C ayarında bölünme benzetimi açık', p['bolunme_benzetimi'] is True and C.params(1/1024)['bolunme_benzetimi'] is True)
tk = C._gozlem_takvimi(20000, 1000)
chk('R11-2: gözlem takvimi (ilk 2000 adım 100\'er, sonra 1000\'er)', sum(tk) == 20000 and tk[:20] == [100] * 20 and set(tk[20:]) == {1000} and len(tk) == 38)
chk('R11-2: rekabet serisi (adım, nA, nB)', [x[0] for x in rk['tohumlar'][0]['seri']] == [100, 200, 300])
print(f'\n{ok}/{ok + bad} geçti'); sys.exit(bad > 0)
