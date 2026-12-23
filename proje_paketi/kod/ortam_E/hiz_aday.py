"""
Motor sürüm 12 adaylarının hız ve bayt eşitliği ölçümü (§24.115; §24.114 B 5). Sürüm 1, 23 Aralık 2026. Yardımcı; veri üretmez:
el yazımı genomlarla yalnızca süre ve "aynı / farklı" yazar. o6_jax_e.py DEĞİŞMEZ; adaylar kaynağından bellekte türetilir.

Değişiklikler (biçim adı harfleri):
  d  say/binom'un 80 adımlık döngüsü açık (hiz_dongu.acik_islevler; §24.113)
  s  saçılımlı toplama/en küçük (`scat`, `tem`, `winner`, `dead_pred`): vmap altında kopyalar tek boyutlu tek saçılıma
     birleştirilir (custom_vmap); tek kopyada işlem aynı
  t  üremedeki yerine yazmalar: geçersiz dizinler M yerine M + k (birbirinden farklı, yine dizi dışında) ve
     unique_indices=True; yazılan değerler aynı
Yollar: 'uremeli' (o6_istila ekolojisi, nmax 3000, 8 kopya) ve 'uremesiz' (o6_degerC.kazanclar'ın yolu, nmax 128).

python3 hiz_aday.py --kod <kod klasörü> --cikti <günlük klasörü> --jax 0.11.1      (hiz_dongu.py aynı klasörde olmalı)
"""
import argparse, datetime, hashlib, json, math, os, subprocess, sys, time

SURUM = 1
DET = '--xla_gpu_deterministic_ops=true'
OZETLER = {'o6_jax_e.py': 'b9907bbd15b17ebc', 'o6_degerC.py': '3e72c2be3898b961', 'o6_kademe1.py': '1cbec5d3da7f0aa3',
           'o6_istila.py': 'e6c9e420e9b48b05', 'kunye_ortak.py': '5772753bcb2cde50'}
DONGU_OZET = '22504c99c0b02538'
AYARLAR = {'A0B0': {}, 'A1B1': dict(ic_gurultu='sabit', yavru_durum='paylas', say_duzelt=True)}   # §24.42 C
ISLER = [('uremeli', 'A0B0', b, 8) for b in ('ozgun', 'd', 'ds', 'dt', 'dst')] + \
        [('uremeli', 'A1B1', b, 8) for b in ('ozgun', 'dst')] + \
        [('uremesiz', a, b, t) for t in (32, 64) for a in AYARLAR for b in ('ozgun', 'd', 'dst') if not (t == 64 and b == 'ozgun')]

BIRLESIK = '''
def _duz(ad, dolgu, tur):
    """ad: 'add' | 'min' | 'set'. (n) -> (dizin, değer) -> n uzunlukta dizi; dizin ≥ n düşer. vmap'te tek düz saçılım."""
    def tek(n, i, v):
        return getattr(jnp.full(n, dolgu, tur).at[i], ad)(v, mode='drop')

    def yap(n):
        @jax.custom_batching.custom_vmap
        def g(i, v): return tek(n, i, v)

        @g.def_vmap
        def kural(R, eks, i, v):
            i = i if eks[0] else jnp.broadcast_to(i, (R,) + i.shape)
            v = v if eks[1] else jnp.broadcast_to(v, (R,) + v.shape)
            j = jnp.where(i < n, i + jnp.arange(R, dtype=i.dtype)[:, None] * n, R * n)
            return tek(R * n, j.reshape(-1), v.reshape(-1)).reshape(R, n), True
        return g
    return yap
'''


def degistir(s, eski, yeni, kac=1):
    if s.count(eski) != kac:
        raise SystemExit(f'DUR: kaynakta {s.count(eski)} kez (beklenen {kac}): {eski[:70]!r}')
    return s.replace(eski, yeni)


def motor(kod, bicim):
    """o6_jax_e.py'nin kaynağından aday motoru kurar ve o6_jax_e adıyla sys.modules'a koyar."""
    import types
    yol = os.path.join(kod, 'o6_jax_e.py')
    with open(yol, encoding='utf-8') as f:
        s = f.read()
    if 's' in bicim:
        s = degistir(s, 'def make_engine(', BIRLESIK + '\n\ndef make_engine(')
        s = degistir(s, "        return jnp.zeros(ncell, jnp.float32).at[fi].add(jnp.where(mask, vals, 0.0)).reshape(shape)",
                     "        return _TOPLA(fi, jnp.where(mask, vals, 0.0).astype(jnp.float32)).reshape(shape)")
        s = degistir(s, "    def scat(fi, vals, mask):", "    _TOPLA = _duz('add', 0.0, jnp.float32)(ncell); _ENKUCUK = _duz('min', M, jnp.int32)(ncell)\n"
                     "    _KAZANAN = _duz('min', M, jnp.int32)(M); _ISARET = _duz('set', False, bool)(M)\n\n    def scat(fi, vals, mask):")
        s = degistir(s, "jnp.full(ncell, M, jnp.int32).at[fi].min(jnp.where(alive, ar, M).astype(jnp.int32))",
                     "_ENKUCUK(fi, jnp.where(alive, ar, M).astype(jnp.int32))")
        s = degistir(s, "jnp.full(M, M).at[jnp.where(ok, prey, M)].min(ar, mode='drop')", "_KAZANAN(jnp.where(ok, prey, M), ar.astype(jnp.int32))")
        s = degistir(s, "jnp.zeros(M, bool).at[jnp.where(ok, prey, M)].set(True, mode='drop')",
                     "_ISARET(jnp.where(ok, prey, M), jnp.ones(M, bool))")
    if 't' in bicim:
        s = degistir(s, "par = jnp.where(valid, rep_list, M); slot = jnp.where(valid, free_list, M)",
                     "par = jnp.where(valid, rep_list, M + k); slot = jnp.where(valid, free_list, M + k)")
        s = degistir(s, "E = E.at[par].set(parE, mode='drop')", "E = E.at[par].set(parE, mode='drop', unique_indices=True)")
        s = degistir(s, "arr.at[slot].set(v, mode='drop')", "arr.at[slot].set(v, mode='drop', unique_indices=True)")
        s = degistir(s, "].at[par].set(ea, mode='drop')", "].at[par].set(ea, mode='drop', unique_indices=True)")
        s = degistir(s, "].at[par].set(eb, mode='drop')", "].at[par].set(eb, mode='drop', unique_indices=True)")
        s = degistir(s, "].at[par].set((ea - eb) / kh, mode='drop')", "].at[par].set((ea - eb) / kh, mode='drop', unique_indices=True)")
    m = types.ModuleType('o6_jax_e'); m.__file__ = yol; sys.modules['o6_jax_e'] = m
    exec(compile(s, f'o6_jax_e[{bicim}]', 'exec'), m.__dict__)
    if 'd' in bicim:
        import hiz_dongu
        m.say, m.binom = hiz_dongu.acik_islevler(m)
    return m


def cocuk(kod, yol, ayar, bicim, toplu, kucuk):
    sys.path[:0] = [kod, os.path.dirname(os.path.abspath(__file__))]
    b = '' if bicim == 'ozgun' else bicim
    import numpy as np, jax
    oe = motor(kod, b)
    import o6_degerC as dc, kunye_ortak as ko
    assert dc.oe is oe
    p = dict(dc.params(4.0, kucuk), condition='0', mut_sd=0.0, ic_gurultu=None, yavru_durum=None, say_duzelt=False, benzetim_sifirla=None)
    p.update(AYARLAR[ayar]); D = dc.duzen(p)
    kur = 0.0
    if yol == 'uremeli':
        if kucuk:
            p['nmax'] = 300
        n0 = 60 if kucuk else 200; on, adim = (100, 100) if kucuk else (1000, 300); eng = oe.cached_engine(p)
        G = np.concatenate([np.repeat(dc.kinezis(p, D, w, 0, 1)[None], n0 // 2, 0) for w in (-4, 4)])
        s = oe.init_state(p, 801, G_init=G, pos_init=oe.test_pos(p, 801, n0), src_init=oe.test_src(p))
        s = jax.jit(lambda s: eng['chunk'](s, on)[0])(s)             # kalabalık bir başlangıç
        st = oe.stack_states([dict(s, key=jax.random.fold_in(s['key'], 1000 + k)) for k in range(toplu)])
        f = jax.jit(jax.vmap(lambda s: eng['chunk'](s, adim)))
    else:
        if kucuk:
            dc.N_KLON = 30
        adim = 60 if kucuk else 1000; q = dict(p, nmax=dc.NMAX_TEST); src = oe.test_src(q)
        Gs = [dc.kinezis(q, D, w, x, 1) for w in (-8, -4, -2, 0, 2, 4, 8) for x in (-3, -2, -1, 0, 1)]
        Gs = (Gs * 2)[:toplu]; eng = oe.cached_engine(q, no_repro=True)
        for _ in range(2):                                           # ikincisi ölçülür (ilk çağrı kimyasal alanı ısıtır)
            t = time.time()
            st = jax.block_until_ready(oe.stack_states([oe.init_state(
                q, 777, G_init=np.repeat(G[None], dc.N_KLON, 0), src_init=src, pos_init=oe.test_pos(q, 777, dc.N_KLON, src)) for G in Gs]))
            kur = time.time() - t
        f = jax.jit(jax.vmap(lambda s: eng['chunk'](s, adim)))
    jax.block_until_ready(st)
    b0 = np.asarray(st['births']).copy(); sur = []
    for _ in range(3):                                               # ilki derleme dahil
        t = time.time(); r = jax.block_until_ready(f(st)); sur.append(time.time() - t)
    s2, o = r
    ozet = {k: hashlib.sha256(np.asarray(v).tobytes()).hexdigest()[:16] for k, v in sorted(dict(s2, _cikti=o).items())}
    print('SONUC ' + json.dumps(dict(sure_s=min(sur[1:]), sureler=sur[1:], derleme_s=sur[0] - sur[1], kurulum_s=kur, adim=adim,
                                     ozet=ozet, dogum=int((np.asarray(s2['births']) - b0).sum()), olum=int(np.asarray(s2['starved']).sum()),
                                     canli=int(np.asarray(s2['alive']).sum()), ortam=ko.ortam())), flush=True)


def sha16(y):
    with open(y, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def simdi():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H%M%SZ')


def okuma(m):
    """§24.115 C. m: {'yol|ayar|biçim|toplu': SONUC}."""
    r = {}
    for ad, v in m.items():
        yol, ayar, b, t = ad.split('|'); taban = m.get(f'{yol}|{ayar}|ozgun|{t}') or m.get(f'{yol}|{ayar}|d|{t}')
        if taban is v:
            continue
        x = dict(hizlanma=taban['sure_s'] / v['sure_s'], farkli=sorted(k for k in taban['ozet'] if taban['ozet'][k] != v['ozet'].get(k)))
        d = m.get(f'{yol}|{ayar}|d|{t}')
        if d is not None and b != 'd':
            x['d_ustune'] = d['sure_s'] / v['sure_s']
        r[ad] = x
    aday = lambda a, t, b: m[f'uremesiz|{a}|{b}|{t}']['sure_s'] / t
    r['toplu64'] = {a: {b: aday(a, 32, b) / aday(a, 64, b) for b in ('d', 'dst')} for a in AYARLAR}
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--kod', required=True); ap.add_argument('--cikti'); ap.add_argument('--jax')
    ap.add_argument('--kucuk', action='store_true'); ap.add_argument('--cocuk', default=None)
    a = ap.parse_args(argv); a.kod = os.path.abspath(a.kod); burasi = os.path.dirname(os.path.abspath(__file__))
    if a.cocuk:
        x = a.cocuk.split(','); return cocuk(a.kod, x[0], x[1], x[2], int(x[3]), a.kucuk)
    kotu = {f: h for f, h in OZETLER.items() if sha16(os.path.join(a.kod, f)) != h}
    if sha16(os.path.join(burasi, 'hiz_dongu.py')) != DONGU_OZET:
        kotu['hiz_dongu.py'] = DONGU_OZET
    if kotu:
        print('DUR: kod özeti farklı', kotu); return 2
    a.cikti = os.path.abspath(a.cikti); os.makedirs(a.cikti, exist_ok=True); yol = os.path.join(a.cikti, f'hiz_aday_{simdi()}.json')
    k = dict(surum=SURUM, kod_ozeti=sha16(os.path.abspath(__file__)), durum='basladi', kucuk=a.kucuk, olcum={}); t0 = time.time()
    env = dict(os.environ, XLA_FLAGS=DET, XLA_PYTHON_CLIENT_PREALLOCATE='false')
    for is_ in ISLER:
        ad = '|'.join(map(str, is_))
        p = subprocess.run([sys.executable, os.path.abspath(__file__), '--kod', a.kod, '--cocuk', ','.join(map(str, is_))] +
                           (['--kucuk'] if a.kucuk else []), cwd=a.kod, env=env, capture_output=True, text=True)
        s = [x for x in p.stdout.splitlines() if x.startswith('SONUC ')]
        r = json.loads(s[0][6:]) if p.returncode == 0 and len(s) == 1 else None; o = r and r['ortam']
        if (r is None or o['xla_flags'] != DET or not (math.isfinite(r['sure_s']) and r['sure_s'] > 0) or r['dogum'] <= 0
                or (not a.kucuk and (o['kart'] != 'Tesla T4' or o['jax'] != a.jax or o['jaxlib'] != a.jax))):
            k.update(durum='DUR', neden=f"{ad}: çıkış {p.returncode}, doğum {r and r['dogum']}, ortam {o}", hata=p.stderr[-3000:]); break
        k['olcum'][ad] = r
        print(f"{ad:28s} {r['sure_s']:8.3f} s ({r['adim']} adım; derleme {r['derleme_s']:.0f} s, kurulum {r['kurulum_s']:.2f} s), "
              f"doğum {r['dogum']}, canlı {r['canli']}", flush=True)
    else:
        k['durum'] = 'gecti'; k['okuma'] = okuma(k['olcum'])
    k['sure_dk'] = round((time.time() - t0) / 60, 2)
    with open(yol, 'w', encoding='utf-8') as f:
        json.dump(k, f, ensure_ascii=False, indent=1)
    print('\n=== ÖZET (bunu sohbete yapıştırın) ===\n' + json.dumps(
        {**{x: k[x] for x in ('durum', 'neden', 'hata', 'sure_dk', 'okuma') if x in k},
         'sure_s': {x: [round(v['sure_s'], 4), round(v['kurulum_s'], 3)] for x, v in k['olcum'].items()}}, ensure_ascii=False, indent=1))
    return 0 if k['durum'] == 'gecti' else 2


if __name__ == '__main__':
    sys.exit(main())
