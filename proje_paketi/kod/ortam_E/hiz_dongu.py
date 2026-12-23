"""
Sayım döngüsünün açılması: hız ve bayt eşitliği ölçümü (§24.113). Sürüm 1, 23 Aralık 2026. Yardımcı; veri üretmez: sentetik
genomlarla yalnızca süre ve "aynı / farklı" yazar.

Varsayım: o6_jax_e.py'nin say() ve binom() işlevleri 80 adımlık lax.fori_loop kullanıyor; ekran kartında her döngü adımı ayrı
çekirdek başlatması olduğundan sürenin çoğu burada geçiyor olabilir. Bu betik aynı işlemleri aynı sırayla, Python'da açılmış
döngüyle (tek parça derlenen ifade) yapar ve o6_jax_e.py'yi DEĞİŞTİRMEDEN, bellekte iki işlevi değiştirerek ölçer. Bölen i
sabit değil veri olarak verilir (derleyici sabite bölmeyi çarpmaya çevirip yuvarlamayı değiştirmesin).

İşler (her biri ayrı süreç): ayar {A0B0, A1B1} × biçim {ozgun, acik} × TOPLU {8, 32}; standart sınama yolu, λ = 4.
python3 hiz_dongu.py --kod <kod klasörü> --cikti <günlük klasörü> --jax 0.11.1
"""
import argparse, datetime, hashlib, json, math, os, subprocess, sys, time

SURUM = 1
DET = '--xla_gpu_deterministic_ops=true'
OZETLER = {'o6_jax_e.py': 'b9907bbd15b17ebc', 'o6_degerC.py': '3e72c2be3898b961', 'o6_kademe1.py': '1cbec5d3da7f0aa3',
           'kunye_ortak.py': '5772753bcb2cde50'}
AYARLAR = {'A0B0': {}, 'A1B1': dict(ic_gurultu='sabit', yavru_durum='paylas', say_duzelt=True)}   # §24.42 C
ISLER = [(a, b, t) for t in (32, 8) for a in AYARLAR for b in ('ozgun', 'acik')]


def acik_islevler(oe):
    """say ve binom'un açılmış hâli: gövde o6_jax_e.py ile aynı işlem sırası."""
    import jax, jax.numpy as jnp
    K = oe.SAY_KMAX

    def bol(key):   # 1…K, derleme sabiti olmayan float32 dizisi (değeri anahtardan bağımsız)
        s = (jax.random.key_data(key) if jnp.issubdtype(key.dtype, jax.dtypes.prng_key) else key).ravel()[0]
        return jnp.arange(1, K + 1, dtype=jnp.float32) + jnp.minimum(s, 0).astype(jnp.float32)

    def say(key, m, duzelt=False):
        m = jnp.maximum(m, 0.0); k1, k2 = jax.random.split(key)
        u = jax.random.uniform(k1, m.shape); ms = jnp.minimum(m, oe.SAY_ESIK); I = bol(key)
        F = pk = jnp.exp(-ms); k = (u > F).astype(jnp.float32); son = jnp.zeros_like(m)
        for j in range(K):
            pk = pk * ms / I[j]; Fn = F + pk; k = k + (u > Fn)
            if duzelt:
                son = jnp.where(Fn > F, jnp.float32(j + 1), son)
            F = Fn
        if duzelt:
            k = jnp.minimum(k, son)
        g = jnp.maximum(m + jnp.sqrt(m) * jax.random.normal(k2, m.shape), 0.0)
        return jnp.where(m <= oe.SAY_ESIK, k, g)

    def binom(key, n, q):
        n = jnp.maximum(n, 0.0); q = jnp.clip(q, 0.0, 1.0); k1, k2 = jax.random.split(key); I = bol(key)
        flip = q > 0.5; qq = jnp.where(flip, 1.0 - q, q); mu = n * qq
        u = jax.random.uniform(k1, n.shape)
        F = pk = jnp.exp(n * jnp.log1p(-qq)); r = qq / (1.0 - qq); k = (u > F).astype(jnp.float32); son = jnp.zeros_like(n)
        for j in range(K):
            pk = jnp.maximum(pk * (n - (I[j] - 1)) / I[j] * r, 0.0); Fn = F + pk; k = k + (u > Fn)
            son = jnp.where(Fn > F, jnp.float32(j + 1), son); F = Fn
        k = jnp.minimum(jnp.minimum(k, son), n)
        g = jnp.clip(mu + jnp.sqrt(mu * (1.0 - qq)) * jax.random.normal(k2, n.shape), 0.0, n)
        x = jnp.where(mu <= oe.SAY_ESIK, k, g)
        return jnp.where(flip, n - x, x)
    return say, binom


def cocuk(ayar, bicim, toplu, kucuk):
    """Bir işi koşar; son satır 'SONUC {json}'."""
    sys.path.insert(0, os.getcwd())
    import numpy as np, jax, o6_jax_e as oe, o6_degerC as dc, kunye_ortak as ko
    if bicim == 'acik':
        oe.say, oe.binom = acik_islevler(oe)
    p = dict(dc.params(4.0, kucuk), ic_gurultu=None, yavru_durum=None, say_duzelt=False, benzetim_sifirla=None)
    p.update(AYARLAR[ayar]); D = dc.duzen(p); T = dc.taban_genom(p, D); rng = np.random.default_rng(5)
    Gs = []
    for _ in range(toplu):                                        # sentetik: taban + N(0, 1), serbest genler
        G = T.copy(); i = D['serbest']['bellekli']; G[i] += rng.normal(0, 1, len(i)).astype(np.float32); Gs.append(G)
    if kucuk:
        dc.N_KLON = 30
    adim = 60 if kucuk else 1000
    dc.TOPLU = toplu
    q = dict(p, nmax=dc.NMAX_TEST, condition='0'); f = dc._fn(q, adim); src = oe.test_src(q)
    st = oe.stack_states([oe.init_state(q, 777, G_init=np.repeat(G[None], dc.N_KLON, 0),
                                        pos_init=oe.test_pos(q, 777, dc.N_KLON, src), src_init=src) for G in Gs])
    t = time.time(); r = jax.block_until_ready(f(st)); t1 = time.time() - t
    t = time.time(); r = jax.block_until_ready(f(st)); t2 = time.time() - t
    h = hashlib.sha256(b''.join(np.asarray(x).tobytes() for x in jax.tree_util.tree_leaves(r))).hexdigest()[:16]
    # son durumun tamamı da (theta dışı bütün diziler): aynı adımların bayt özeti
    s2, _ = jax.jit(jax.vmap(lambda s: oe.cached_engine(q, no_repro=True)['chunk'](s, 60 if kucuk else 300)))(st)
    hd = hashlib.sha256(b''.join(np.asarray(s2[k]).tobytes() for k in sorted(s2))).hexdigest()[:16]
    canli = int(np.asarray(r[2]).sum())
    print('SONUC ' + json.dumps(dict(sure_s=t2, derleme_s=t1 - t2, aday_s=t2 / toplu, adim=adim, ozet=h, durum_ozeti=hd,
                                     canli=canli, ortam=ko.ortam())), flush=True)


def sha16(y):
    with open(y, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def simdi():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H%M%SZ')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--kod', required=True); ap.add_argument('--cikti'); ap.add_argument('--jax'); ap.add_argument('--kucuk', action='store_true')
    ap.add_argument('--cocuk', default=None)
    a = ap.parse_args(argv)
    if a.cocuk:
        x = a.cocuk.split(','); return cocuk(x[0], x[1], int(x[2]), a.kucuk)
    kotu = {f: h for f, h in OZETLER.items() if sha16(os.path.join(a.kod, f)) != h}
    if kotu:
        print('DUR: kod özeti farklı', kotu); return 2
    a.cikti = os.path.abspath(a.cikti); os.makedirs(a.cikti, exist_ok=True); yol = os.path.join(a.cikti, f'hiz_dongu_{simdi()}.json')
    k = dict(surum=SURUM, kod_ozeti=sha16(os.path.abspath(__file__)), durum='basladi', kucuk=a.kucuk, olcum={}); t0 = time.time()
    env = dict(os.environ, XLA_FLAGS=DET, XLA_PYTHON_CLIENT_PREALLOCATE='false')
    for ayar, b, t in ISLER:
        ad = f'{ayar}|{b}|{t}'
        p = subprocess.run([sys.executable, os.path.abspath(__file__), '--kod', a.kod, '--cocuk', f'{ayar},{b},{t}'] +
                           (['--kucuk'] if a.kucuk else []), cwd=a.kod, env=env, capture_output=True, text=True)
        s = [x for x in p.stdout.splitlines() if x.startswith('SONUC ')]
        r = json.loads(s[0][6:]) if p.returncode == 0 and len(s) == 1 else None
        o = r and r['ortam']
        if r is None or o['xla_flags'] != DET or not math.isfinite(r['sure_s']) or (not a.kucuk and (
                o['kart'] != 'Tesla T4' or o['jax'] != a.jax or o['jaxlib'] != a.jax)):
            k.update(durum='DUR', neden=f'{ad}: çıkış {p.returncode}, ortam {o}', hata=p.stderr[-3000:]); break
        k['olcum'][ad] = r; print(f"{ad:18s} aday başına {r['aday_s']:.4f} s (derleme {r['derleme_s']:.0f} s), özet {r['ozet']} {r['durum_ozeti']}", flush=True)
    else:
        m = k['olcum']; k['durum'] = 'gecti'
        k['okuma'] = {f'{y}|{t}': dict(hizlanma=m[f'{y}|ozgun|{t}']['aday_s'] / m[f'{y}|acik|{t}']['aday_s'],
                                      bayt_ayni=all(m[f'{y}|ozgun|{t}'][z] == m[f'{y}|acik|{t}'][z] for z in ('ozet', 'durum_ozeti')))
                      for y in AYARLAR for t in (8, 32)}
        k['okuma']['A1B1_bolu_A0B0_ozgun32'] = m['A1B1|ozgun|32']['aday_s'] / m['A0B0|ozgun|32']['aday_s']
        k['okuma']['A1B1_bolu_A0B0_acik32'] = m['A1B1|acik|32']['aday_s'] / m['A0B0|acik|32']['aday_s']
    k['sure_dk'] = round((time.time() - t0) / 60, 2)
    with open(yol, 'w', encoding='utf-8') as f:
        json.dump(k, f, ensure_ascii=False, indent=1)
    print('\n=== ÖZET (bunu sohbete yapıştırın) ===\n' + json.dumps({x: k.get(x) for x in ('durum', 'neden', 'hata', 'sure_dk', 'okuma')}, ensure_ascii=False, indent=1))
    return 0 if k['durum'] == 'gecti' else 2


if __name__ == '__main__':
    sys.exit(main())
