"""Motor sürüm 12'nin bayt sınaması (§24.116 Ek E6), sürüm 1, 23 Aralık 2026. Yardımcı; veri üretmez: el yazımı genomlarla yalnızca
"aynı / farklı", fark büyüklüğü ve süre yazar. Karar kuralı kod yazılmadan önce §24.116 Ek E6'da kayda geçti; `karar()` onun kendisidir.

Karşılaştırma: son durumun bütün dizileri, kopya başına, bayt düzeyinde.
  sentetik : 0. yuva hedefken eski ve yeni yerine yazma biçimi, NumPy yanıtına karşı
  uremeli  : 8 kopya; sürüm 12 toplu ↔ sürüm 12 tek tek ↔ sürüm 11 tek tek; bir işte ayrıca sürüm 11 toplu (olumlu denetim: FARKLI çıkmalı)
  istila   : o6_istila.py'nin catal ve fonksiyonlar'ıyla, aynı karşılaştırmalar
  uremesiz : sürüm 12 ↔ sürüm 11, toplu; ayrıca sürüm 11 toplu ↔ tek (betimsel; §24.116 E4)
  rekabet  : tek kopya, tam boy; sürüm 12 ↔ sürüm 11
  kısa ufuk: (üremeli işlerde, ek ölçüm; bayt kapısını değiştirmez) toplu ↔ tek ('12') ve sürüm 12 ↔ 11 tek ('12_11') farkı yuvarlama mı, hata mı? 30 tur × 8 kopya:
             ortak durumdan, 0. yuva boşaltılarak, 10 adım toplu ve tek. Bir tur–kopya çifti "uyumsuz"dur: tam sayı ya da mantıksal bir
             dizi farklı, ya da ondalıklı bir dizide fark > 1e-3 · max(1, |değer|). Eşikler (T4'ten önce; CPU'da doğru motorda en çok %5,0 (avcı
             işi; öbürlerinde ≤ %2,1), taklit kusurda %85 ölçüldü): sürüm 12'de ≤ %10 → yuvarlama;
             olumlu denetim: sürüm 11 toplu ≥ %20 olmalı, değilse sınamanın gücü yok.
python3 surum12_sinama.py --kod <sürüm 12 klasörü> --cikti <günlük klasörü> --jax 0.11.1
--kucuk: CPU'da küçük boy, FMA'sız (yalnızca betiğin sınaması; FMA'da derleyicinin birleştirme seçimi son basamağı değiştiriyor). --taklit: XLA'nın kusuru bellekte taklit edilir (yalnızca --kucuk ile).
"""
import argparse, datetime, glob, hashlib, json, os, re, subprocess, sys, time

SURUM = 1
DET = '--xla_gpu_deterministic_ops=true'
OZETLER = {'o6_jax_e.py': '4181744559f3414d', 'o6_jax_e_v11.py': 'b9907bbd15b17ebc', 'o6_degerC.py': '3e72c2be3898b961',
           'o6_kademe1.py': '1cbec5d3da7f0aa3', 'o6_istila.py': 'e6c9e420e9b48b05', 'kunye_ortak.py': '5772753bcb2cde50'}
ESIK_YUV, ESIK_GUC = 0.10, 0.20                          # kısa ufuk (yukarıda)
EN_COK_DENEME = 2                                       # ilk + bir yineleme
EN_COK_SURDURME = 3                                     # kopan (DUR değil) koşu kaldığı işten sürer
MOD = {'yok': {}, 'kopya': dict(yavru_durum='kopya'), 'paylas': dict(ic_gurultu='sabit', yavru_durum='paylas', say_duzelt=True),
       'lam': dict(ic_gurultu='lam', yavru_durum='paylas', say_duzelt=True)}
L1, L2 = '0.00390625', '4'
OLUMLU = f'uremeli|yok|{L2}'                            # sürüm 11 toplu burada da koşar
ISLER = ['sentetik'] + [f'uremeli|{m}|{l}' for m in ('yok', 'kopya', 'paylas') for l in (L2, L1)] + [f'uremeli|lam|{L2}', f'uremeli|av|{L2}'] + \
        [f'istila|{n}|{l}' for n in ('kopya', 'sifir') for l in (L2, L1)] + \
        [f'uremesiz|{a}|{l}|{t}' for a in ('A0B0', 'A1B1') for l in (L2, L1) for t in (8, 32)] + [f'rekabet|{l}' for l in (L2, L1)]

# XLA'nın dönüşümünün taklidi (§24.116 E3): (kopya, dizin) düzleştirilir; aynı sayılanların sonuncusu, ilkinin değeriyle yazılır
TAKLIT = '''
@jax.custom_batching.custom_vmap
def _kusurlu(arr, i, v): return arr.at[i].set(v, mode='drop')

@_kusurlu.def_vmap
def _kusurlu_kural(R, eks, arr, i, v):
    arr, i, v = (x if e else jnp.broadcast_to(x, (R,) + x.shape) for x, e in zip((arr, i, v), eks))
    M = arr.shape[1]; duz = (i + jnp.arange(R, dtype=i.dtype)[:, None] * M).reshape(-1); sira = jnp.argsort(duz, stable=True)
    d = duz[sira]; deger = v.reshape(-1)[sira][jnp.searchsorted(d, d, side='left')]
    yaz = jnp.append(d[1:] != d[:-1], True) & (i.reshape(-1)[sira] < M)
    return arr.reshape(-1).at[jnp.where(yaz, d, R * M)].set(deger, mode='drop').reshape(R, M), True

def _yaz(arr, i, v):
    return _kusurlu(arr, i, jnp.broadcast_to(jnp.asarray(v, arr.dtype), i.shape)) if arr.ndim == 1 else arr.at[i].set(v, mode='drop')

'''


def dunya(kod, dosya, taklit=False):
    """Bir motor sürümü ve onu gören o6_degerC, o6_istila (ayrı kopyalar, ayrı önbellek)."""
    import types
    s = open(os.path.join(kod, dosya), encoding='utf-8').read()
    if taklit:
        s = re.sub(r"(\bE|\barr|jnp\.zeros\(M, bool\))\.at\[(par|slot|jnp\.where\(ok, prey, M\))\]\.set\((\w+), mode='drop'\)", r"_yaz(\1, \2, \3)", s)
        s = s.replace('def make_engine(', TAKLIT + '\ndef make_engine(', 1)
    r = {}
    for ad in ('o6_jax_e', 'o6_degerC', 'o6_istila'):
        sys.modules.pop(ad, None)
        k = s if ad == 'o6_jax_e' else open(os.path.join(kod, ad + '.py'), encoding='utf-8').read()
        m = types.ModuleType(ad); m.__file__ = os.path.join(kod, dosya if ad == 'o6_jax_e' else ad + '.py'); sys.modules[ad] = m
        exec(compile(k, m.__file__, 'exec'), m.__dict__); r[ad] = m
    return types.SimpleNamespace(oe=r['o6_jax_e'], dc=r['o6_degerC'], oi=r['o6_istila'])


def fark(a, b):
    """İki durum sözlüğü (kopya eksenli liste): {} ise bayt aynı; değilse dizi adı → kopyalar, en büyük fark, kaç öğe."""
    import numpy as np
    r = {}
    for k, (x, y) in enumerate(zip(a, b)):
        if set(x) != set(y):
            return {'_anahtar': sorted(set(x) ^ set(y))}
        for ad in x:
            u, v = np.asarray(x[ad]), np.asarray(y[ad])
            if u.dtype != v.dtype or u.shape != v.shape or u.tobytes() != v.tobytes():
                f = r.setdefault(ad, dict(kopya=[], en_buyuk=0.0, oge=0))
                f['kopya'].append(k); f['oge'] += int((u != v).sum())
                f['en_buyuk'] = max(f['en_buyuk'], float(np.nanmax(np.abs(u.astype(np.float64) - v.astype(np.float64)))) if u.size else 0.0)
    return r


def uyumsuz(a, b):
    """Kısa ufuk: tek kopyanın iki durumu aynı mı (yuvarlama dışında)?"""
    import numpy as np
    for ad in a:
        u, v = np.asarray(a[ad]), np.asarray(b[ad])
        if u.dtype.kind != 'f':
            if not np.array_equal(u, v): return ad
        elif not np.all(np.abs(u.astype(np.float64) - v) <= 1e-3 * np.maximum(1.0, np.abs(v))): return ad     # nan da uyumsuz
    return None


def cocuk(kod, isim, kucuk, taklit):
    sys.path[:0] = [kod]
    import numpy as np, jax, jax.numpy as jnp, kunye_ortak as ko
    x = isim.split('|'); t0 = time.time(); r = {}
    host = lambda s: {k: np.asarray(v) for k, v in s.items()}
    ayir = lambda s, R: [{k: np.asarray(v)[i] for k, v in s.items()} for i in range(R)]
    say = lambda L: dict(canli=[int(s['alive'].sum()) for s in L], dogum=[int(s['births']) for s in L], avlanan=[int(s['kills']) for s in L])
    if x[0] == 'sentetik':
        R, M = 8, 3000; rg = np.random.default_rng(0); n = rg.integers(2, 40, R)
        g = {}; exec('import jax, jax.numpy as jnp\n' + TAKLIT, g)
        for ad, av in (('slot', False), ('av', True)):      # 'av': dead_pred düzeni (hedefler dağınık, değer True)
            hedef = np.full((R, M), -1)
            for k in range(R):
                h = np.concatenate([[0], np.sort(rg.choice(np.arange(1, M), n[k] - 1, replace=False))])
                hedef[k, np.sort(rg.choice(M, n[k], replace=False)) if av else np.arange(n[k])] = rg.permutation(h) if av else h
            tur = bool if av else np.float32
            v = np.ones((R, M), bool) if av else np.broadcast_to(1 + np.arange(R * M, dtype=np.float32).reshape(R, M), (R, M))
            dogru = np.zeros((R, M), tur)
            for k in range(R):
                i = hedef[k] >= 0; dogru[k, hedef[k][i]] = v[k][i]
            eski = np.where(hedef < 0, M, hedef).astype(np.int32); yeni = np.where(hedef < 0, M + np.arange(M), hedef).astype(np.int32)
            f0 = (lambda a, i, u: g['_kusurlu'](a, i, u)) if taklit else (lambda a, i, u: a.at[i].set(u, mode='drop'))
            f1 = lambda a, i, u: a.at[i].set(u, mode='drop', unique_indices=True)
            for b, f, i in (('eski', f0, eski), ('yeni', f1, yeni)):
                d = np.asarray(jax.jit(jax.vmap(f))(jnp.zeros((R, M), tur), i, v)); kotu = np.argwhere(d != dogru)
                r[f'{ad}_{b}'] = dict(yanlis=len(kotu), sira0=int((kotu[:, 1] == 0).sum()) if len(kotu) else 0)
        r['yeni_dogru'] = all(r[a + '_yeni']['yanlis'] == 0 for a in ('slot', 'av'))
        r['kusur_gorundu'] = any(r[a + '_eski']['yanlis'] > 0 for a in ('slot', 'av'))
    else:
        d12, d11 = dunya(kod, 'o6_jax_e.py', taklit), dunya(kod, 'o6_jax_e_v11.py', taklit); lam = float(x[-1] if x[0] != 'uremesiz' else x[2])

        def genomlar(p):                                    # anlık kinezis ve belleği (h) kullanan ema
            D = d11.dc.duzen(p); return d11.dc.kinezis(p, D, -4, 0, 1), d11.dc.ema(p, D, 0.5, 0.05, 4.0, 0.0, 1)

        def ureme_baslat(p, ilerlet, tohum=801):                     # kalabalık başlangıç; 0. yuva boş (kusurun koşulu)
            oe = d11.oe; n0 = 60 if kucuk else 200; A, B = genomlar(p); G = np.concatenate([np.repeat(A[None], n0 // 2, 0), np.repeat(B[None], n0 // 2, 0)])
            if x[1] == 'av':
                G[:, oe.layout(p['H'])[0]['pred'][0]] = 0.5
            s = oe.init_state(p, tohum, G_init=G, pos_init=oe.test_pos(p, tohum, n0), src_init=oe.test_src(p)); s = dict(ilerlet(s)); s['alive'] = s['alive'].at[0].set(False); s['E'] = s['E'].at[0].set(0.0)
            return s
    if x[0] == 'uremeli':
        p = dict(d11.dc.params(lam, kucuk), condition='0', ic_gurultu=None, yavru_durum=None, say_duzelt=False, benzetim_sifirla=None)
        p.update(MOD.get(x[1], {})); adim = 150 if kucuk else 300
        if kucuk: p['nmax'] = 400
        KISA, TUR = 10, 30
        def tekrar(f, s, n):
            for _ in range(n): s = f(s)
            return s
        Ft = {ad: jax.jit(lambda s, e=w.oe.cached_engine(p): e['chunk'](s, KISA)[0]) for ad, w in (('12', d12), ('11', d11))}
        Fv = {ad: jax.jit(jax.vmap(lambda s, e=w.oe.cached_engine(p): e['chunk'](s, KISA)[0])) for ad, w in (('12', d12), ('11', d11)) if ad == '12' or isim == OLUMLU}
        s = ureme_baslat(p, lambda s: tekrar(Ft['11'], s, 10 if kucuk else 100)); L = [dict(s, key=jax.random.fold_in(s['key'], 1000 + k)) for k in range(8)]
        b0 = int(s['births']); k0 = int(s['kills']); kos = {'tek' + ad: [host(tekrar(f, q, adim // KISA)) for q in L] for ad, f in Ft.items()}
        kos.update({'toplu' + ad: ayir(host(tekrar(f, d12.oe.stack_states(L), adim // KISA)), 8) for ad, f in Fv.items()})
        r['sayim'] = {k: say(v) for k, v in kos.items()}; S = L; sy = {}; dizi = {}
        for _ in range(TUR):
            S = [dict(q, alive=jnp.asarray(q['alive']).at[0].set(False)) for q in S]; T = [Ft['12'](q) for q in S]; Th = [host(q) for q in T]
            obur = {ad: ayir(host(f(d12.oe.stack_states(S))), 8) for ad, f in Fv.items()}; obur['12_11'] = [host(Ft['11'](q)) for q in S]
            for ad, U in obur.items():
                for u, v in zip(U, Th):
                    n = uyumsuz(u, v); sy[ad] = sy.get(ad, 0) + (n is not None); dizi.setdefault(ad, set()).add(n)
            S = T
        r['kisa_ufuk'] = {ad: dict(pay=n / (TUR * 8), dizi=sorted(q for q in dizi[ad] if q)) for ad, n in sy.items()}
        r['iz'] = hashlib.sha256(b''.join(s['pos'].tobytes() for s in kos['tek12'])).hexdigest()[:16]
        r['kapsam'] = dict(dogum=min(int(s['births']) for s in kos['tek12']) - b0, avlanan=sum(int(s['kills']) - k0 for s in kos['tek12']))
    elif x[0] == 'istila':
        q = d11.oi.params(lam, kucuk, x[1]); Gy, Gi = genomlar(q); goz = 50 if kucuk else 100; tur = 3 if kucuk else 10; F = d11.oi.fonksiyonlar(q, goz)['tek']
        def isit(s):
            for _ in range(2 if kucuk else 10): s, _n = F(s)
            return s
        s = ureme_baslat(q, isit); m = 3 if kucuk else 10
        kos = {}
        for ad, w in (('12', d12), ('11', d11)):
            L = [w.oi.catal(q, s, Gi, 801, k, m, x[1])[0] for k in range(8)]; F = w.oi.fonksiyonlar(q, goz); T = []
            for u in L:
                for _ in range(tur): u, _n = F['tek'](u)
                T.append(host(u))
            kos['tek' + ad] = T
            if ad == '12':
                u = w.oe.stack_states(L)
                for _ in range(tur): u, _o = F['coklu'](u)
                kos['toplu12'] = ayir(host(u), 8)
        r['sayim'] = {k: say(v) for k, v in kos.items()}; r['kapsam'] = dict(dogum=min(int(v['births']) for v in kos['tek12']) - int(s['births']))
    elif x[0] == 'uremesiz':
        p = dict(d11.dc.params(lam, kucuk), condition='0', ic_gurultu=None, yavru_durum=None, say_duzelt=False, benzetim_sifirla=None)
        p.update(MOD['paylas'] if x[1] == 'A1B1' else {}); dc, oe = d11.dc, d11.oe; q = dict(p, nmax=dc.NMAX_TEST); D = dc.duzen(q); R = int(x[3]); src = oe.test_src(q)
        n = 30 if kucuk else dc.N_KLON; adim = 100 if kucuk else 1000
        Gs = [dc.kinezis(q, D, w, b, 1) for w in (-8, -4, 4, 8) for b in (-1, 1)] + [dc.ema(q, D, a, 0.05, w, 0.0, 1) for a in (0.3, 0.6) for w in (-4, 4, 8, 12)]
        L = [oe.init_state(q, 777, G_init=np.repeat(Gs[i % len(Gs)][None], n, 0), src_init=src, pos_init=oe.test_pos(q, 777, n, src)) for i in range(R)]
        L = [dict(s, key=jax.random.fold_in(s['key'], i)) for i, s in enumerate(L)]; kos = {}
        for ad, w in (('12', d12), ('11', d11)):
            e = w.oe.cached_engine(q, no_repro=True); f = lambda s, e=e: e['chunk'](s, adim)[0]; kos['toplu' + ad] = ayir(host(jax.jit(jax.vmap(f))(oe.stack_states(L))), R)
        if R == 8:
            g = jax.jit(f); r['betimsel_toplu11_tek11'] = fark(kos['toplu11'], [host(g(s)) for s in L])
        r['kapsam'] = dict(bolunme=sum(int(s['births']) for s in kos['toplu12']))
    elif x[0] == 'rekabet':
        p = dict(d11.dc.params(lam, kucuk), condition='0', mut_sd=0.0, ic_gurultu=None, yavru_durum=None, say_duzelt=False, benzetim_sifirla=None)
        if kucuk: p['nmax'] = 400
        A, B = genomlar(p); n = 30 if kucuk else d11.dc.N_KLON; oe = d11.oe; parca, tur = (100, 3) if kucuk else (1000, 20)
        s0 = oe.init_state(p, 777, G_init=np.concatenate([np.repeat(A[None], n, 0), np.repeat(B[None], n, 0)]), pos_init=oe.test_pos(p, 777, 2 * n), src_init=oe.test_src(p)); kos = {}
        for ad, w in (('12', d12), ('11', d11)):
            e = w.oe.cached_engine(p); g = jax.jit(lambda s, e=e: e['chunk'](s, parca)[0]); s = s0
            for _ in range(tur): s = g(s)
            kos['tek' + ad] = [host(s)]
        r['sayim'] = {k: say(v) for k, v in kos.items()}; r['kapsam'] = dict(dogum=int(kos['tek12'][0]['births']))
    if x[0] != 'sentetik':
        for a, b in (('toplu12', 'tek12'), ('tek12', 'tek11'), ('toplu12', 'toplu11'), ('toplu11', 'tek11')):
            if a in kos and b in kos: r[f'{a}={b}'] = fark(kos[a], kos[b])
    print('SONUC ' + json.dumps(dict(r, sure_s=round(time.time() - t0, 1), ortam=ko.ortam())), flush=True)


def karar(m):
    """§24.116 Ek E6'nın tablosu. m: iş → sonuç. Döner: (karar, nedenler)."""
    eksik = [i for i in ISLER if i not in m]
    if eksik: return 'DUR', ['eksik iş: ' + ', '.join(eksik)]
    bos = [i for i in ISLER for k, v in m[i].get('kapsam', {'': 1}).items() if (k != 'avlanan' or '|av|' in i) and not v > 0]
    if bos: return 'DUR', ['kapsam boş (doğum, bölünme ya da avlanma yok): ' + ', '.join(sorted(set(bos)))]
    if len({m[f'uremeli|{a}|{L2}']['iz'] for a in ('yok', 'paylas', 'lam')}) < 3:
        return 'DUR', ['iç gürültü davranışı değiştirmiyor: genom belleği kullanmıyor, A1B1 sınaması boş']
    if not m[OLUMLU]['toplu11=tek11'] or m[OLUMLU]['kisa_ufuk']['11']['pay'] < ESIK_GUC:
        return 'DUR', ['olumlu denetim: sürüm 11 toplu yolunun hatası görünmedi; sınamanın gücü yok']
    motor = [] if m['sentetik']['yeni_dogru'] else ['sentetik: yeni yazma biçimi yanlış']
    motor += [f'{i}: {k}' for i in ISLER if i != 'sentetik' for k in ('tek12=tek11', 'toplu12=toplu11') if m[i].get(k) and not (i == OLUMLU and k == 'toplu12=toplu11')]
    pay = lambda ad: max(m[i]['kisa_ufuk'][ad]['pay'] for i in ISLER if i.startswith('uremeli')); ek = lambda ad: [
        f"kısa ufuk (ek ölçüm; kararı değiştirmez): en çok %{100 * pay(ad):.1f} uyumsuz, " + ('yuvarlama düzeyinde' if pay(ad) <= ESIK_YUV else 'yuvarlamadan BÜYÜK')]
    if motor: return 'SÜRÜM 12 KULLANILMAZ (en çok bir düzeltme)', motor + ek('12_11')
    toplu = [i for i in ISLER if m[i].get('toplu12=tek12')]
    if toplu: return 'SÜRÜM 12 TEK KOPYADA GEÇERLİ; ÜREMELİ YOL TEK TEK', toplu + ek('12')
    return 'GEÇTİ: üremeli yol toplu koşulabilir', []


sha16 = lambda y: hashlib.sha256(open(y, 'rb').read()).hexdigest()[:16]


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--kod', required=True); ap.add_argument('--cikti'); ap.add_argument('--jax'); ap.add_argument('--cocuk')
    ap.add_argument('--kucuk', action='store_true'); ap.add_argument('--taklit', action='store_true'); ap.add_argument('--isler', help='yalnızca --kucuk ile; virgüllü')
    a = ap.parse_args(argv); a.kod = os.path.abspath(a.kod)
    if (a.taklit or a.isler) and not a.kucuk: ap.error('--taklit ve --isler yalnızca --kucuk ile')
    if a.cocuk: cocuk(a.kod, a.cocuk, a.kucuk, a.taklit); return 0
    kotu = {f: h for f, h in OZETLER.items() if not os.path.exists(os.path.join(a.kod, f)) or sha16(os.path.join(a.kod, f)) != h}
    if kotu: print('DUR: kod özeti farklı ya da dosya yok (beklenen)', kotu); return 2
    a.cikti = os.path.abspath(a.cikti); os.makedirs(a.cikti, exist_ok=True); onceki = glob.glob(os.path.join(a.cikti, 'surum12_*.json'))
    acik = None
    for y in sorted(onceki)[-1:]:                        # yalnızca son kayıt; kopmuşsa ('basladi') ve kod aynıysa
        z = json.load(open(y, encoding='utf-8'))
        if z.get('durum') == 'basladi' and all(z.get(q) == v for q, v in (('kod_ozeti', sha16(os.path.abspath(__file__))), ('kod', OZETLER), ('kucuk', a.kucuk), ('taklit', a.taklit))):
            if len(z.get('surdurme', [])) >= EN_COK_SURDURME: print('DUR: koşu', EN_COK_SURDURME, 'kez sürdürüldü; karar kullanıcının'); return 2
            acik = y, z
    if not a.kucuk and acik is None and len(onceki) >= EN_COK_DENEME: print(f'DUR: {len(onceki)} kayıt var; en çok bir yineleme (§24.116 E6). Karar kullanıcının'); return 2
    yol = os.path.join(a.cikti, datetime.datetime.now(datetime.timezone.utc).strftime('surum12_%Y-%m-%dT%H%M%SZ.json'))
    k = dict(surum=SURUM, kod_ozeti=sha16(os.path.abspath(__file__)), kod=OZETLER, kucuk=a.kucuk, taklit=a.taklit, durum='basladi', olcum={}); t0 = time.time()

    if acik:
        yol, k = acik; k.setdefault('surdurme', []).append(datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')); print('kopan koşu sürüyor; biten iş', len(k['olcum']))
    gecen = 60 * k.get('sure_dk', 0)

    def yaz():
        k['sure_dk'] = round((gecen + time.time() - t0) / 60, 2)
        with open(yol + '.tmp', 'w', encoding='utf-8') as f: json.dump(k, f, ensure_ascii=False, indent=1)
        os.replace(yol + '.tmp', yol)
    yaz(); bayrak = DET + (' --xla_cpu_max_isa=SSE4_2' if a.kucuk else ''); env = dict(os.environ, XLA_FLAGS=bayrak, XLA_PYTHON_CLIENT_PREALLOCATE='false')
    for i in (a.isler.split(',') if a.isler else ISLER):
        if i in k['olcum']: continue
        p = subprocess.run([sys.executable, os.path.abspath(__file__), '--kod', a.kod, '--cocuk', i] + ['--kucuk'] * a.kucuk + ['--taklit'] * a.taklit,
                           cwd=a.kod, env=env, capture_output=True, text=True)
        s = [q for q in p.stdout.splitlines() if q.startswith('SONUC ')]; r = json.loads(s[0][6:]) if p.returncode == 0 and len(s) == 1 else None; o = r and r['ortam']
        if r is None or o['xla_flags'] != bayrak or (not a.kucuk and (o['kart'] != 'Tesla T4' or o['jax'] != a.jax or o['jaxlib'] != a.jax)):
            k.update(durum='DUR', neden=f'{i}: çıkış {p.returncode}, ortam {o}', hata=p.stderr[-3000:]); break
        k['olcum'][i] = r; yaz()
        print(f"{i:28s} {r['sure_s']:7.1f} s  " + '; '.join(f"{q}: {'aynı' if not v else 'FARKLI ' + ' '.join(v)}" for q, v in r.items() if '=' in q)
              + (f"yeni doğru {r['yeni_dogru']}, kusur görünüyor {r['kusur_gorundu']}" if i == 'sentetik' else ''), flush=True)
    else:
        k['durum'] = 'bitti'; k['karar'], k['neden'] = karar(k['olcum'])
    yaz()
    oz = {i: {q: {z: float(f"{w['en_buyuk']:.2g}") for z, w in v.items()} for q, v in r.items() if ('=' in q or 'betimsel' in q) and v} for i, r in k['olcum'].items()}
    print('\n=== ÖZET (bunu sohbete yapıştırın) ===\n' + json.dumps({**{q: k[q] for q in ('kod_ozeti', 'durum', 'karar', 'neden', 'hata', 'sure_dk') if q in k},
          'sentetik': {q: v for q, v in k['olcum'].get('sentetik', {}).items() if q not in ('ortam', 'sure_s')}, 'farklar': {i: v for i, v in oz.items() if v},
          'kisa_ufuk': {i: r['kisa_ufuk'] for i, r in k['olcum'].items() if 'kisa_ufuk' in r}, 'sayim': k['olcum'].get(OLUMLU, {}).get('sayim')}, ensure_ascii=False))
    return 0 if k['durum'] == 'bitti' and k['karar'] != 'DUR' else 2


if __name__ == '__main__':
    sys.exit(main())
