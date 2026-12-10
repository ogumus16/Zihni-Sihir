"""
A0B0 genom incelemesi (§24.57 planı; §24.58 sonuçları). VERİ SONRASI, BETİMSEL. Yardımcı betik: birincil veri üretmez.
o6_jax_e.py sürüm 10, o6_degerC.py sürüm 6 ve o6_istila.py sürüm 2'yi DEĞİŞTİRMEDEN kullanır.

Adımlar (--adim):
  yapi    : B1 (genom yapısı, zaman sabitleri, ağırlık büyüklüğü, ES yer değiştirmesi). Motor gerekmez.
  ekoloji : B4 (seyrek, kalabalık, istilacı kayıtları; λ başına). Motorla.
  durtu   : B2 (dürtü yanıtı; taban girdisi ekoloji çıktısının seyrek koşusundan). Motor gerekmez.
  ozet    : B3 ve B4 ölçüleri, metin tablosu.
Girdi: --veri (df_lam*.json, el_lam*.json); çıktı: --cikti (JSON ve metin).
"""
import argparse, json, os, sys, hashlib, time
import numpy as np

H, I, O = 4, 9, 4
L_ETIKET = ('0.000976562', '0.00390625', '0.015625', '0.0625', '0.25', '1', '4')
L_DEGER = (1 / 1024, 1 / 256, 1 / 64, 1 / 16, 1 / 4, 1.0, 4.0)
GIRDI = ('org', 'kim', 'sic', 'isik', 'Eduz', 'atik', 'dE', 'iyon', 'sabit')
C_SINIR = 8.59
BEKLENEN_DF = {'0.000976562': '67dfe9901bbd99d6', '0.00390625': '5d91ec46269f245b', '0.015625': '2729b2ba74284d44',
               '0.0625': 'ec8e9bf370176208', '0.25': '93afe8e2f4ed9cb0', '1': '798790ef80d8adf4', '4': 'a2e48e1de338a326'}


def duzen():
    sizes = [('W_in', H * I), ('W_h', H * H), ('tau', H), ('b_h', H), ('W_out', O * (I + H)), ('b_out', O), ('eta', 1),
             ('photo', 1), ('chem', 1), ('het', 1), ('pred', 1), ('neutral', 1)]
    lay, o = {}, 0
    for k, n in sizes:
        lay[k] = (o, o + n); o += n
    return lay, o


LAY, GL = duzen()


def parca(G, k):
    a, b = LAY[k]; return np.asarray(G[a:b], np.float64)


def ag(G):
    return dict(Win=parca(G, 'W_in').reshape(H, I), Wh=parca(G, 'W_h').reshape(H, H),
                tau=1 / (1 + np.exp(-parca(G, 'tau'))), bh=parca(G, 'b_h'),
                Wo=parca(G, 'W_out').reshape(O, I + H), bo=parca(G, 'b_out'))


def sha16(y):
    return hashlib.sha256(open(y, 'rb').read()).hexdigest()[:16]


def genomlar(veri, l):
    y = os.path.join(veri, f'df_lam{l}.json')
    oz = sha16(y)
    if oz != BEKLENEN_DF[l]:
        raise SystemExit(f'{y}: özet {oz} beklenen {BEKLENEN_DF[l]} (§24.54 C0) değil')
    d = json.load(open(y)); e = json.load(open(os.path.join(veri, f'el_lam{l}.json')))
    return d, e


# ------------------------------------------------------------------ denetleyici (motor dışı; o6_jax_e.step ile aynı denklemler)
def adim(A, h, x):
    """Wl = W_in (eta = 0). Döner: yeni h ve out."""
    h2 = (1 - A['tau']) * h + A['tau'] * np.tanh(A['Win'] @ x + A['Wh'] @ h + A['bh'])
    out = A['Wo'] @ np.concatenate([x, h2]) + A['bo']
    return h2, out


def sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


# ------------------------------------------------------------------ B1
def yapi(veri):
    sonuc = {}
    for l in L_ETIKET:
        d, e = genomlar(veri, l)
        Go = np.array(d['G_ozgun_bellekli_genom']); Gm = np.array(d['G_bellekli_genom']); Gn = np.array(d['G_belleksiz_genom'])
        r = dict(ozgun_esit_bellekli=bool(np.array_equal(Go, Gm)), kaynak_ozgun=d['kaynak_ozgun_bellekli'],
                 kaynak_belleksiz=d['kaynak_belleksiz'])
        for ad, G, aile in (('bellekli', Go, 'bellekli'), ('belleksiz', Gn, 'belleksiz')):
            A = ag(G)
            kaynak = d['kaynak_ozgun_bellekli'] if aile == 'bellekli' else d['kaynak_belleksiz']
            bas = None
            if kaynak.endswith('el_yazimi'):
                bas = np.array(e[aile]['G']); bas_ayar = e[aile]['ayar']
            elif kaynak.endswith('el_yazimi_2'):
                bas = np.array(e[aile]['G2']); bas_ayar = e[aile]['ayar2']
            else:
                bas_ayar = 'rastgele_genis (başlangıç genomu kayıtlı değil)'
            x = dict(tau=A['tau'].tolist(), zaman_sabiti=(1 / A['tau']).tolist(), b_h=A['bh'].tolist(),
                     W_in=A['Win'].tolist(), W_h=A['Wh'].tolist(),
                     yuv_x=A['Wo'][0, :I].tolist(), yuv_h=A['Wo'][0, I:].tolist(), yuv_b=float(A['bo'][0]),
                     uyku_x=A['Wo'][1, :I].tolist(), uyku_h=A['Wo'][1, I:].tolist(), uyku_b=float(A['bo'][1]),
                     kal_x=A['Wo'][3, :I].tolist(), kal_h=A['Wo'][3, I:].tolist(), kal_b=float(A['bo'][3]),
                     en_buyuk=float(np.abs(G).max()), sayi_5=int((np.abs(G) > 5).sum()), sayi_c=int((np.abs(G) > C_SINIR).sum()),
                     baslangic=bas_ayar)
            if bas is not None:
                dG = G - bas; sira = np.argsort(-np.abs(dG))[:5]
                ters = {i: k for k, (a, b) in LAY.items() for i in range(a, b)}
                x.update(yer_degistirme=float(np.linalg.norm(dG)),
                         en_cok_degisen=[(ters[int(i)], int(i - LAY[ters[int(i)]][0]), float(dG[i])) for i in sira])
            r[ad] = x
        sonuc[l] = r
    return sonuc


# ------------------------------------------------------------------ B4 (motorla)
def ekoloji(veri, cikti, lams, kucuk=False):
    import jax
    jax.config.update('jax_platform_name', 'cpu')
    import jax.numpy as jnp
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import o6_jax_e as oe, o6_degerC as dc, o6_istila as oi

    def kaydedici(q, no_repro):
        eng = oe.cached_engine(q, no_repro=no_repro)
        a_nt = oe.layout(q['H'])[0]['neutral'][0]
        sx, sy = oe.test_src(q); R0 = float(q['src_R']); zmax = q['shape'][2] - 1
        rock = eng['rock_of'](jnp.asarray((sx, sy), jnp.float32)) > 0
        a_wo, b_wo = oe.layout(q['H'])[0]['W_out']; a_bo, _ = oe.layout(q['H'])[0]['b_out']

        def kayit(s):
            ks = jax.random.split(s['key'], 16)
            P = eng['perceive'](s, jnp.float32(0.0), jnp.float32(0.0), ks[2])
            h0 = s['h']; awake0 = s['alive'] & ~s['asleep']
            s2, _ = eng['step'](s, None)
            Wo = s2['G'][:, a_wo:b_wo].reshape(-1, oe.N_OUT, oe.I_IN + q['H'])
            z = jnp.concatenate([P['x'], s2['h']], 1)
            dogrudan = jnp.einsum('nj,nj->n', Wo[:, 0, :oe.I_IN], P['x'])
            bellek = jnp.einsum('nj,nj->n', Wo[:, 0, oe.I_IN:], s2['h'])
            out0 = dogrudan + bellek + s2['G'][:, a_bo]
            pos = s['pos'].astype(jnp.float32)
            dxy = jnp.sqrt((pos[:, 0] - sx) ** 2 + (pos[:, 1] - sy) ** 2)
            uz = jnp.sqrt(jnp.maximum(dxy - R0, 0.0) ** 2 + (zmax - pos[:, 2]) ** 2)
            Cgercek = s['C'].reshape(-1)[P['fi']]
            Cd = jnp.where(rock, s['C'], 0.0).sum() / rock.sum()
            return s2, dict(x=P['x'], h0=h0, h=s2['h'], dogrudan=dogrudan, bellek=bellek, out0=out0, uz=uz, C=Cgercek,
                            kazanc=s2['gp'], E=s2['E'], yas=s2['age'], uyanik=awake0, canli=s['alive'],
                            etiket=s['G'][:, a_nt], uyku=s['asleep'], C_disk=Cd)
        return jax.jit(kayit), jax.jit(lambda s: eng['chunk'](s, 9)[0]), jax.jit(lambda s: eng['chunk'](s, 10)[0])

    def kos(q, s, no_repro, adimlar, bas, aralik=10, sadece_etiket=None):
        kay, dokuz, on = kaydedici(q, no_repro)
        kayitlar = []; t = 0
        while t < adimlar:
            if t >= bas:
                s, r = kay(s); t += 1
                r = {k: np.asarray(v) for k, v in r.items()}
                m = r['canli'] & r['uyanik']
                if sadece_etiket is not None:
                    m &= (r['etiket'] > 0)
                idx = np.flatnonzero(m)
                kayitlar.append(dict(t=t, idx=idx, **{k: (v[idx] if np.ndim(v) and len(v) == len(m) else v) for k, v in r.items()
                                                      if k not in ('canli', 'uyanik')}))
                s = dokuz(s); t += 9
            else:
                s = on(s); t += 10
        return s, kayitlar

    def paketle(kayitlar):
        """Kayıtları düz dizilere çevirir; ΔC: aynı yuvadaki bireyin 10 adım önceki C'si (yaş ≥ 10 ise)."""
        onceki = {}; out = {k: [] for k in ('t', 'x', 'h0', 'h', 'dogrudan', 'bellek', 'out0', 'uz', 'C', 'kazanc', 'E', 'dC', 'uyku')}
        for r in kayitlar:
            for j, i in enumerate(r['idx']):
                dC = np.nan
                if i in onceki and r['yas'][j] >= 10 and onceki[i][0] == r['t'] - 10:
                    dC = r['C'][j] - onceki[i][1]
                onceki[i] = (r['t'], r['C'][j])
                out['t'].append(r['t']); out['dC'].append(dC)
                for k in ('x', 'h0', 'h', 'dogrudan', 'bellek', 'out0', 'uz', 'C', 'kazanc', 'E', 'uyku'):
                    out[k].append(r[k][j])
        return {k: np.asarray(v) for k, v in out.items()}, [float(r['C_disk']) for r in kayitlar]

    os.makedirs(cikti, exist_ok=True)
    for l in lams:
        lam = L_DEGER[L_ETIKET.index(l)]
        d, _ = genomlar(veri, l)
        gen = {'bellekli': np.asarray(d['G_ozgun_bellekli_genom'], np.float32), 'belleksiz': np.asarray(d['G_belleksiz_genom'], np.float32)}
        for aile, G in gen.items():
            yol = os.path.join(cikti, f'eko_{l}_{aile}.npz')
            if os.path.exists(yol):
                continue
            t0 = time.time()
            # seyrek: standart sınama düzeni (100 klon, üreme yok, bölünme benzetimi), tohum 777, 1000 adım
            qs = dict(dc.params(lam, kucuk), nmax=dc.NMAX_TEST, condition='0')
            src = oe.test_src(qs); n = 100 if not kucuk else 30
            s = oe.init_state(qs, 777, G_init=np.repeat(G[None], n, 0), pos_init=oe.test_pos(qs, 777, n, src), src_init=src)
            _, ks = kos(qs, s, True, 1000 if not kucuk else 100, 0)
            seyrek, Cs = paketle(ks)
            # kalabalık: T2 denge evresi (tohum 801), son 1000 adımda kayıt
            q = oi.params(lam, kucuk); a = dict(oi.AYAR) if not kucuk else dict(oi.AYAR, **oi.KUCUK)
            nt = oi._notr(q); n0 = a['n0']
            Gk = np.repeat(G[None], n0, 0); Gk[:, nt] = -1.0
            s = oe.init_state(q, 801, G_init=Gk, pos_init=oe.test_pos(q, 801, n0), src_init=oe.test_src(q))
            s, kk = kos(q, s, False, a['denge_adim'], a['denge_adim'] - 1000 if not kucuk else 0)
            kalabalik, Ck = paketle(kk)
            kay = dict(seyrek=seyrek, kalabalik=kalabalik)
            Ci = []
            if aile == 'belleksiz':
                # istilacı: belleksiz yerleşik dengesinde 10 bellekli (T2 sürüm 2 çatalı, sıfırlamalı, k = 0), 1000 adım
                c, _ = oi.catal(q, s, gen['bellekli'], 801, 0, a['m'])
                _, ki = kos(q, c, False, 1000 if not kucuk else 100, 0, sadece_etiket=True)
                kay['istilaci'], Ci = paketle(ki)
            np.savez_compressed(yol, **{f'{g}__{k}': v for g, dd in kay.items() for k, v in dd.items()},
                                C_disk_seyrek=np.array(Cs), C_disk_kalabalik=np.array(Ck), C_disk_istilaci=np.array(Ci))
            print(f'[{l} {aile}] ekoloji bitti ({(time.time() - t0) / 60:.1f} dk)', flush=True)


# ------------------------------------------------------------------ B2
def durtu(veri, cikti, lams, adimlar=300, isinma=2000):
    UYARAN = {'kim': (1, 0.1), 'dE': (6, 0.2), 'Eduz': (4, 0.1), 'sic': (2, 0.05)}
    sonuc = {}
    for l in lams:
        d, _ = genomlar(veri, l); r = {}
        for aile, anahtar in (('bellekli', 'G_ozgun_bellekli_genom'), ('belleksiz', 'G_belleksiz_genom')):
            A = ag(np.array(d[anahtar]))
            z = np.load(os.path.join(cikti, f'eko_{l}_{aile}.npz'))
            xs = z['seyrek__x']; ts = z['seyrek__t']; uzs = z['seyrek__uz']
            r[aile] = {}
            for taban_ad, mask in (('ortalama', ts >= 200), ('uzak', (ts >= 200) & (uzs >= 10))):
                if mask.sum() < 20:
                    r[aile][taban_ad] = None; continue
                r[aile][taban_ad] = _durtu_tek(A, xs[mask].mean(0), UYARAN, adimlar, isinma)
        sonuc[l] = r
    return sonuc


def _durtu_tek(A, x0, UYARAN, adimlar, isinma):
    h = np.zeros(H)
    for _ in range(isinma):
        h, out = adim(A, h, x0)
    p0 = sig(out[0]); z0 = float(out[0]); h_taban = h.copy()
    rr = dict(x0=x0.tolist(), p0=float(p0), z0=z0, h_taban=h_taban.tolist(),
              bellek0=float(A['Wo'][0, I:] @ h_taban), dogrudan0=float(A['Wo'][0, :I] @ x0))
    for ad, (k, b) in UYARAN.items():
        for isaret in (1, -1):
            for tur in ('basamak', 'durtu'):
                h = h_taban.copy(); P = []; Z = []
                for t in range(adimlar):
                    x = x0.copy()
                    if tur == 'basamak' or t == 0:
                        x[k] += isaret * b
                    h, out = adim(A, h, x); P.append(sig(out[0])); Z.append(out[0])
                # §24.58 plan sapması (veri sonrası): P tabanda doyuyor; yanıt out₀ (logit) biriminde okunur
                dP = np.array(Z) - z0
                dPp = np.array(P) - p0
                ip = int(np.argmax(np.abs(dP))); tepe = float(dP[ip]); kalici = float(dP[-1])
                yari = None
                if abs(tepe) > 1e-4:
                    sonra = np.flatnonzero(np.abs(dP[ip:]) <= abs(tepe) / 2)
                    yari = int(sonra[0]) if len(sonra) else None
                A_ind = (1 - abs(kalici) / abs(tepe)) if (tur == 'basamak' and abs(tepe) > 1e-4) else None
                tepeP = float(dPp[int(np.argmax(np.abs(dPp)))])
                rr[f'{ad}{"+" if isaret > 0 else "-"}_{tur}'] = dict(tepe=tepe, kalici=kalici, gecikme=ip, yarilanma=yari, tepe_P=tepeP,
                                                                 uyum=A_ind, seri=[float(v) for v in dP[:60]])
    return rr


def denetim_birebir(cikti, veri, l, aile, n=2000):
    """Motordan kaydedilen (x, h_önceki) ile NumPy denetleyicisinin out₀'ı aynı mı (B2 birebirliği)."""
    d, _ = genomlar(veri, l)
    A = ag(np.array(d['G_ozgun_bellekli_genom' if aile == 'bellekli' else 'G_belleksiz_genom']))
    z = np.load(os.path.join(cikti, f'eko_{l}_{aile}.npz'))
    x = z['seyrek__x'][:n]; h0 = z['seyrek__h0'][:n]; o = z['seyrek__out0'][:n]
    hata = []
    for i in range(len(x)):
        _, out = adim(A, h0[i].astype(np.float64), x[i].astype(np.float64))
        hata.append(abs(out[0] - o[i]) / max(1.0, abs(o[i])))
    return float(np.max(hata))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--adim', choices=['yapi', 'ekoloji', 'durtu', 'birebir', 'ozet'], required=True)
    ap.add_argument('--veri', required=True); ap.add_argument('--cikti', required=True)
    ap.add_argument('--lambdalar', default=','.join(L_ETIKET)); ap.add_argument('--kucuk', action='store_true')
    g = ap.parse_args(); lams = g.lambdalar.split(','); os.makedirs(g.cikti, exist_ok=True)
    if g.adim == 'yapi':
        json.dump(yapi(g.veri), open(os.path.join(g.cikti, 'yapi.json'), 'w'), ensure_ascii=False, indent=1)
    elif g.adim == 'ekoloji':
        ekoloji(g.veri, g.cikti, lams, g.kucuk)
    elif g.adim == 'durtu':
        json.dump(durtu(g.veri, g.cikti, lams), open(os.path.join(g.cikti, 'durtu.json'), 'w'), ensure_ascii=False)
    elif g.adim == 'ozet':
        json.dump(ozet(g.cikti, lams), open(os.path.join(g.cikti, 'ozet.json'), 'w'), ensure_ascii=False, indent=1)
    elif g.adim == 'birebir':
        for l in lams:
            for aile in ('bellekli', 'belleksiz'):
                print(l, aile, denetim_birebir(g.cikti, g.veri, l, aile), flush=True)



# ------------------------------------------------------------------ B3–B4 özetleri
def _sira(a):
    r = np.empty(len(a)); r[np.argsort(a, kind='stable')] = np.arange(len(a)); return r


def spearman(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 20 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return float('nan')
    return float(np.corrcoef(_sira(a[m]), _sira(b[m]))[0, 1])


KUSAK = (0, 5, 10, 15, 20, 30, 200)


def ozet_kosu(z, on):
    P = sig(z[f'{on}__out0']); uz = z[f'{on}__uz']; bel = z[f'{on}__bellek']; dog = z[f'{on}__dogrudan']
    out0 = z[f'{on}__out0']; dC = z[f'{on}__dC']
    r = dict(n=int(len(P)), P_ort=float(P.mean()), P_uc=float(((P < 0.05) | (P > 0.95)).mean()),
             bellek_payi=float(np.var(bel) / np.var(out0)) if np.var(out0) > 0 else float('nan'),
             rho_bellek_dC=spearman(bel, dC), rho_dogrudan_dC=spearman(dog, dC), rho_out_dC=spearman(out0, dC),
             rho_kazanc_uz=spearman(z[f'{on}__kazanc'], uz), E_ort=float(z[f'{on}__E'].mean()),
             uz_ortanca=float(np.median(uz)), kazanc_ort=float(z[f'{on}__kazanc'].mean()),
             dC_sd=float(np.nanstd(dC)))
    kus = []
    for a, b in zip(KUSAK[:-1], KUSAK[1:]):
        m = (uz >= a) & (uz < b)
        kus.append([a, b, int(m.sum()), float(P[m].mean()) if m.any() else float('nan'),
                    float(z[f'{on}__kazanc'][m].mean()) if m.any() else float('nan')])
    r['kusaklar'] = kus
    # dC'nin işaretine göre P(yuvarlanma): yukarı (dC > 0) ve aşağı (dC < 0) giderken
    for ad, m in (('P_dC_arti', dC > 0), ('P_dC_eksi', dC < 0)):
        r[ad] = float(P[m].mean()) if m.any() else float('nan')
    return r


def ozet(cikti, lams):
    out = {}
    for l in lams:
        r = {}
        for aile in ('bellekli', 'belleksiz'):
            y = os.path.join(cikti, f'eko_{l}_{aile}.npz')
            if not os.path.exists(y):
                continue
            z = np.load(y); rr = {}
            for on in ('seyrek', 'kalabalik', 'istilaci'):
                if f'{on}__out0' in z.files and len(z[f'{on}__out0']):
                    rr[on] = ozet_kosu(z, on); rr[on]['C_disk'] = float(np.mean(z[f'C_disk_{on}']))
            r[aile] = rr
        out[l] = r
    return out


if __name__ == '__main__':
    main()
