"""o6_bilgi.py sınamaları (27 Kasım 2026). Çalıştır: python test_o6_bilgi.py
Küçük göletlerde; sonuçlar veri değildir."""
import numpy as np, jax, jax.numpy as jnp
import o6_jax_e as E
import o6_bilgi as B

GECTI, TOPLAM = 0, 0


def sina(ad, kosul, ayrinti=''):
    global GECTI, TOPLAM
    TOPLAM += 1; GECTI += bool(kosul)
    print(f'{"GEÇTİ" if kosul else "KALDI"}  {ad}  {ayrinti}', flush=True)


def kucuk(kosul='E0', **kw):
    return dict(E.params_1b(kosul, **kw), shape=(32, 32, 4), nmax=8)


# 1. Kaynak hareketi ve alanlar motorla birebir aynı (canlısız motor)
def s1():
    for ad, kw in [('sürüklenme', dict(speed=0.3)), ('sıçrama', dict(speed=0.05, jump_rate=0.05))]:
        p = kucuk('E1', **kw); sd = 7
        lay, GL = E.layout(p['H'])
        s = E.init_state(p, sd, G_init=np.zeros((0, GL)))
        f = E.cached_chunk(p, 1)
        c = B.init_tracer(p, sd, 4)
        c = dict(c, src=s['src'], ang=s['src_ang'], key=s['key'], C=s['C'], V=s['V'], vref=s['vref'])
        tr = B.make_tracer(p, 4); fs = jax.jit(tr['field_step'])
        dsrc = dC = dV = 0.0
        for _ in range(150):
            s, _o = f(s); c = fs(c)
            dsrc = max(dsrc, float(jnp.abs(s['src'] - c['src']).max()))
            dC = max(dC, float(jnp.abs(s['C'] - c['C']).max())); dV = max(dV, float(jnp.abs(s['V'] - c['V']).max()))
        sina(f'kaynak ve alanlar motorla aynı ({ad})', dsrc < 1e-5 and dC < 1e-6 and dV < 1e-5,
             f'kaynak farkı {dsrc:.2e}, C farkı {dC:.2e}, V farkı {dV:.2e}')


# 2. Enerji değişimi girdisi motordaki tek başına kimyasal üreticiyle aynı
def s2():
    p = kucuk('E0'); lay, GL = E.layout(p['H'])
    tr_ = dict(photo=-1.0, chem=2.0, het=-1.0, pred=-30.0)
    ch_c, tcost = B.ch_c_of(p, tr_)
    eng = E.cached_engine(dict(p, condition='0'), sleep_off=True)
    stp = jax.jit(lambda s: eng['step'](s, None)[0])
    mx = 0.0; hareket = 0
    for sd in range(20):
        G = np.zeros((1, GL))
        for k, v in tr_.items():
            a, b = lay[k]; G[:, a:b] = v
        s = E.init_state(p, sd, G_init=G, pos_init=np.array([[16, 16, 2]]))
        C0 = float(s['C'][16, 16, 2]); temp = p['t_vent'] * float(s['V'][16, 16, 2]) / float(s['vref'])
        s1_ = stp(s)
        mv = bool((np.asarray(s1_['pos'][0]) != np.array([16, 16, 2])).any()); hareket += mv
        beklenen = (p['chem_rate'] * C0 * ch_c - (p['cost_base'] + p['temp_cost'] * temp ** 2 + tcost
                                                  + p['cost_move'] * mv + p['cost_B']))
        mx = max(mx, abs(float(s1_['dE_prev'][0]) - beklenen))
    sina('dE formülü motorla aynı', mx < 1e-6 and 0 < hareket < 20, f'en büyük fark {mx:.2e}, {hareket}/20 hareket')


# 3. Etiket: C_{t+k}(p_t + k·yön_t) ve C_t(p_t), hareket eden kaynakla, alan geçmişinden yeniden hesap
def s3():
    p = kucuk('E1', speed=0.5); n = 30; k = B.K_ILERI
    tr = B.make_tracer(p, n); c = B.init_tracer(p, 3, n)
    Cs, recs = [], []
    for _ in range(40):
        Cs.append(np.asarray(c['C'])); c, r = tr['olc'](c, 1); recs.append(np.asarray(r)[0])
    rec = np.stack(recs); sh = np.array(p['shape']); dirs = B.make_dirs(3)
    h1 = h2 = 0.0
    for t in range(40):
        pos = rec[t, :, 7:10][:, [0, 1]].astype(int); z = rec[t, :, 6].astype(int); hd = rec[t, :, 9].astype(int)
        P = np.stack([pos[:, 0], pos[:, 1], z], 1)
        h1 = max(h1, np.abs(Cs[t][P[:, 0], P[:, 1], P[:, 2]] - rec[t, :, 3]).max())
        if t + k < 40:
            q = np.clip(P + k * dirs[hd], 0, sh - 1)
            h2 = max(h2, np.abs(Cs[t + k][q[:, 0], q[:, 1], q[:, 2]] - rec[t + k, :, 4]).max())
    sina('etiket alan geçmişiyle aynı', h1 < 1e-7 and h2 < 1e-7, f'C_t(p) farkı {h1:.1e}, C_t+k(q) farkı {h2:.1e}')


# 4. Yuvarlanma oranı ve gürültü
def s4():
    p = kucuk('E0'); n = 400
    rec = B.kayit(p, 5, n=n, L=300)
    degisim = (np.diff(rec[:, :, 9], axis=0) != 0).mean()
    beklenen = B.P_YUVARLAN * 5 / 6
    nz = (rec[:, :, 0] - rec[:, :, 3]).std()
    sina('yön değişim oranı = p_yuvarlan · 5/6', abs(degisim - beklenen) < 0.006, f'{degisim:.4f} (beklenen {beklenen:.4f})')
    sina('kimyasal gürültüsü sensor_sd', abs(nz - p['sensor_sd']) < 0.005, f'{nz:.4f}')


# 5. Sınıflandırıcı: yapay veride bilinen bilgi
def s5():
    rng = np.random.default_rng(0); L, n, k = 1500, 600, B.K_ILERI
    rec = np.zeros((L, n, 10)); rec[:, :, 0:3] = rng.normal(size=(L, n, 3)); rec[:, :, 6:9] = 5; sh = (10, 10, 10)
    s = np.zeros((L, n)); s[3:] = rec[:-3, :, 2]                    # 3 adım önceki dEin
    rec[k:, :, 4] = s[:-k] + 0.3 * rng.normal(size=(L - k, n)); rec[:, :, 3] = 0.0
    r = B.bilgi_degeri(rec, shape=sh)
    sina('gecikmeli bilgi T ≥ 4 ile görülür', r['dI'][4] > 0.3 and abs(r['dI'][2]) < 0.01,
         f'ΔI(2) = {r["dI"][2]:.4f}, ΔI(4) = {r["dI"][4]:.3f}')
    rec[k:, :, 4] = rng.normal(size=(L - k, n))
    r = B.bilgi_degeri(rec, shape=sh)
    sina('bilgisiz veride ΔI ≈ 0', max(abs(v) for v in r['dI'].values()) < 0.005,
         f'en büyük |ΔI| {max(abs(v) for v in r["dI"].values()):.4f}')
    rec[k:, :, 4] = rec[:-k, :, 0] + 0.0                               # şu anki kimyasal girdisi yeter
    r = B.bilgi_degeri(rec, shape=sh)
    sina('şu anki girdide olan bilgi ΔI saymaz', abs(r['dI'][32]) < 0.01 and r['CE_a'] < 0.2,
         f'CE_a {r["CE_a"]:.3f}, ΔI(32) {r["dI"][32]:.4f}')


# 6. Homojen kaynak: eğim yok, bütün örnekler eşitlik
def s6():
    p = kucuk('N'); rec = B.kayit(p, 1, n=100, L=200)
    r = B.bilgi_degeri(rec, shape=p['shape'])
    sina('N: eğim yok, ΔI tanımsız', r.get('tanimsiz', False) and r['esit_orani'] > 0.999, f'eşitlik {r["esit_orani"]:.4f}')


# 6b. Duvara dönük örnekler dışarıda
def s6b():
    r = np.zeros((1, 4, 10)); sh = (10, 10, 4)
    r[0, :, 7:9] = 5; r[0, :, 6] = 2
    r[0, 0, 7] = 9; r[0, 0, 9] = 0        # x sınırda, +x yönü: duvar
    r[0, 1, 7] = 9; r[0, 1, 9] = 1        # x sınırda, -x yönü: serbest
    r[0, 2, 6] = 3; r[0, 2, 9] = 4        # dipte, +z (aşağı): duvar
    r[0, 3, 6] = 0; r[0, 3, 9] = 4        # yüzeyde, +z: serbest
    d = B.duvara_donuk(r, sh)[0]
    sina('duvara dönük örnek tespiti', list(d) == [True, False, True, False], str(list(d)))


# 7. Seçim kuralı B
def s7():
    o = [('E0', 0.0, 0.10), ('a', 0.01, 0.09), ('b', 0.02, 0.07), ('c', 0.05, 0.04), ('d', 0.1, 0.02), ('e', 0.2, 0.005)]
    s = B.secim_B(o)
    sina('B seçim kuralı', s == dict(maks=0.10, E1=0.02, E2=0.05, E3=0.2), str(s))
    s = B.secim_B([('E0', 0.0, 0.1), ('a', 0.01, 0.08)])
    sina('B: eşiğe inilmezse E3 yok (yedek: sıçrama)', s['E3'] is None, str(s))


# 8. Sürüm 2: parametreler kapalıyken kayıt sürüm 1 ile aynı; açıkken gürültü kuralları
def s8():
    import o6_bilgi_v1 as B1
    p = kucuk('E1', speed=0.3)
    r1 = B1.kayit(p, 4, n=50, L=120); r2 = B.kayit(p, 4, n=50, L=120)
    sina('Sürüm 2, parametreler kapalıyken sürüm 1 ile birebir', np.array_equal(r1, r2))
    pl = dict(kucuk('E0'), perc_scale=4.0, uptake_kappa=E.kappa_ref(kucuk('E0')))
    rec = B.kayit(pl, 4, n=400, L=200)
    C = rec[:, :, 3]; m = C > 0.05
    r = ((rec[:, :, 0] - C)[m] / np.sqrt(C[m] / (4.0 / pl['sensor_sd'] ** 2))).std()
    sina('İzleyici kimyasal algısı √(C/κ_c)', abs(r - 1) < 0.05, f'oran {r:.3f}')
    sina('İzleyici kaydı sonlu (iki parametre açık)', np.isfinite(rec).all())


if __name__ == '__main__':
    for f in (s1, s2, s3, s4, s5, s6, s6b, s7, s8):
        f()
    print(f'\n{GECTI}/{TOPLAM} sınama geçti')
