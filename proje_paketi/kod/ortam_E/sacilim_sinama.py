"""Toplu (vmap) saçılım doğruluk sınaması, sürüm 1, 23 Aralık 2026. Yardımcı; veri üretmez, motoru değiştirmez.
Soru: deterministik ayarda, vmap altında, dizi dışı dizin (M; 'drop' ile atılmalı) başka bir kopyaya yazılıyor mu?
Bölüm 1: motorun yazma biçimleri sentetik tamsayılarla, NumPy ile hesaplanan doğru yanıta karşı (kesin).
Bölüm 2: motorun üremeli ekolojisi (hiz_aday 'uremeli', A0B0), 8 kopya: tek tek ↔ toplu, kopya başına doğum ve canlı.
OKUMA (ölçümden önce): 'toplu' + deterministik satırlarından biri bölüm 1'de yanlışsa HATA DOĞRULANDI; hepsi doğruysa
  bölüm 1 hatayı göstermedi. Bölüm 2'de deterministik toplu, deterministik tekten kopya toplamında > %5 ayrılıyorsa motor
  etkileniyor. Yalnızca biri çıkarsa: neden belirsiz, ek inceleme. 'tek' satırlarından biri yanlışsa tek kopyalı ölçümler de kuşkulu.
python3 sacilim_sinama.py --kod <kod/tani> --cikti <günlük klasörü> --jax 0.11.1
"""
import argparse, datetime, hashlib, json, os, subprocess, sys, time
DET = '--xla_gpu_deterministic_ops=true'
OZETLER = {'o6_jax_e.py': 'b9907bbd15b17ebc', 'o6_degerC.py': '3e72c2be3898b961', 'o6_kademe1.py': '1cbec5d3da7f0aa3'}


def bolum1(boz=None):
    import numpy as np, jax, jax.numpy as jnp
    R, M = 8, 3000; rng = np.random.default_rng(0); r = {}
    n = rng.integers(3, 40, R)
    i = np.full((R, M), M, np.int32)
    for k in range(R):
        i[k, :n[k]] = np.sort(rng.choice(np.arange(1, M), n[k], replace=False))      # 0. sıra hiç hedef değil
    for ad, ek, tur, op in (('set_float_1b', (), np.float32, 'set'), ('set_int_1b', (), np.int32, 'set'), ('set_float_2b', (108,), np.float32, 'set'),
                            ('set_float_3b', (6, 9), np.float32, 'set'), ('set_sabit_bool', (), bool, 'set'), ('set_sabit_int', (), np.int32, 'set'),
                            ('min_int', (), np.int32, 'min')):
        sabit = 'sabit' in ad
        a0 = np.zeros((R, M) + ek, tur) if op == 'set' else np.full((R, M), M, tur)
        if ad == 'set_sabit_int':
            a0 = a0 + 7
        v = np.ones((R, M) + ek, tur) if ad == 'set_sabit_bool' else (np.zeros((R, M), tur) if sabit else
            (1 + np.arange(R * M * int(np.prod(ek, dtype=int))) % 99991).reshape((R, M) + ek).astype(tur))
        d = a0.copy()
        for k in range(R):
            for j in range(n[k]):
                h = i[k, j]; d[k, h] = v[k, j] if op == 'set' else min(d[k, h], v[k, j])
        def f(a, ii, vv):
            if sabit:
                vv = True if tur is bool else 0
            return getattr(a.at[ii], op)(vv, mode='drop')
        tek = np.stack([np.asarray(jax.jit(f)(a0[k], i[k], v[k])) for k in range(R)])
        top = np.asarray((jax.jit(jax.vmap(f)) if boz is None else boz(op, sabit, f))(a0, i, v))
        for y, x in (('tek', tek), ('toplu', top)):
            kotu = np.argwhere(x != d)
            r[f'{ad}|{y}'] = dict(yanlis=int(len(kotu)), sira0=int((kotu[:, 1] == 0).sum()) if len(kotu) else 0, ornek=kotu[:3].tolist())
    return r


def bolum2(kod, adim=300, isinma=1000):
    sys.path[:0] = [kod]
    import numpy as np, jax, o6_jax_e as oe, o6_degerC as dc
    p = dict(dc.params(4.0, False), condition='0', mut_sd=0.0, ic_gurultu=None, yavru_durum=None, say_duzelt=False, benzetim_sifirla=None)
    D = dc.duzen(p); eng = oe.cached_engine(p)
    G = np.concatenate([np.repeat(dc.kinezis(p, D, w, 0, 1)[None], 100, 0) for w in (-4, 4)])
    s = oe.init_state(p, 801, G_init=G, pos_init=oe.test_pos(p, 801, 200), src_init=oe.test_src(p))
    s = jax.jit(lambda s: eng['chunk'](s, isinma)[0])(s); b0 = int(s['births'])
    L = [dict(s, key=jax.random.fold_in(s['key'], 1000 + k)) for k in range(8)]
    g = lambda s: eng['chunk'](s, adim)[0]; tek = jax.jit(g); T = [tek(x) for x in L]; V = jax.jit(jax.vmap(g))(oe.stack_states(L))
    o = lambda al, b: dict(canli=[int(x) for x in al], dogum=[int(x) - b0 for x in b])
    return dict(baslangic_canli=int(np.asarray(s['alive']).sum()), tek=o([np.asarray(x['alive']).sum() for x in T], [x['births'] for x in T]),
                toplu=o(np.asarray(V['alive']).sum(1), np.asarray(V['births'])))


def karar(m):
    d = m['deterministik']; b1 = d['b1']
    f = lambda y: sorted(k for k, v in b1.items() if k.endswith('|' + y) and v['yanlis'])
    t, v = d['b2']['tek'], d['b2']['toplu']
    ayr = {k: sum(v[k]) / max(sum(t[k]), 1) - 1 for k in ('canli', 'dogum')}
    h1, h2 = bool(f('toplu')), max(map(abs, ayr.values())) > 0.05
    return dict(bolum1_toplu_yanlis=f('toplu'), bolum1_tek_yanlis=f('tek'), bolum2_toplu_tek_farki=ayr,
                sonuc={(1, 1): 'HATA DOĞRULANDI, motor etkileniyor', (1, 0): 'belirsiz: bölüm 1 yanlış, motor farkı ≤ %5',
                       (0, 1): 'belirsiz: bölüm 1 doğru, motor farkı > %5', (0, 0): 'hata yok'}[(int(h1), int(h2))],
                tek_kopya='KUŞKULU' if f('tek') else 'doğru')


def main():
    a = argparse.ArgumentParser(); a.add_argument('--kod', required=True); a.add_argument('--cikti'); a.add_argument('--jax'); a.add_argument('--cocuk', action='store_true')
    a = a.parse_args(); a.kod = os.path.abspath(a.kod)
    if a.cocuk:
        import jax
        r = dict(b1=bolum1(), b2=bolum2(a.kod), kart=jax.devices()[0].device_kind, jax=jax.__version__, xla=os.environ.get('XLA_FLAGS', ''))
        print('SONUC ' + json.dumps(r)); return 0
    oz = lambda y: hashlib.sha256(open(y, 'rb').read()).hexdigest()[:16]
    kotu = [f for f, h in OZETLER.items() if oz(os.path.join(a.kod, f)) != h]
    if kotu:
        print('DUR: kod özeti farklı', kotu); return 2
    m = {}; t0 = time.time()
    for ad, x in (('deterministik', DET), ('varsayilan', '')):
        p = subprocess.run([sys.executable, os.path.abspath(__file__), '--kod', a.kod, '--cocuk'], cwd=a.kod, capture_output=True, text=True,
                           env=dict(os.environ, XLA_FLAGS=x, XLA_PYTHON_CLIENT_PREALLOCATE='false'))
        s = [q for q in p.stdout.splitlines() if q.startswith('SONUC ')]
        if p.returncode or len(s) != 1:
            print('DUR:', ad, p.returncode, p.stderr[-2500:]); return 2
        m[ad] = json.loads(s[0][6:])
        if a.jax and (m[ad]['kart'] != 'Tesla T4' or m[ad]['jax'] != a.jax or m[ad]['xla'] != x):
            print('DUR: ortam', {k: m[ad][k] for k in ('kart', 'jax', 'xla')}); return 2
        print(ad, 'bitti', round(time.time() - t0), 's', flush=True)
    k = dict(kod_ozeti=oz(os.path.abspath(__file__)), karar=karar(m), olcum=m)
    if a.cikti:
        os.makedirs(a.cikti, exist_ok=True)
        with open(os.path.join(a.cikti, datetime.datetime.now(datetime.timezone.utc).strftime('sacilim_%Y-%m-%dT%H%M%SZ.json')), 'w') as f:
            json.dump(k, f, ensure_ascii=False, indent=1)
    print('\n=== ÖZET (bunu sohbete yapıştırın) ===\n' + json.dumps(dict(kod_ozeti=k['kod_ozeti'], karar=k['karar'], bolum2={x: m[x]['b2'] for x in m},
          bolum1_yanlis={x: {q: v for q, v in m[x]['b1'].items() if v['yanlis']} for x in m}), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
