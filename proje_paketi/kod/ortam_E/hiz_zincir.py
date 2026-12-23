"""
Zincir kaydı bölüm 2'den önceki hız ölçümü (§24.109; D-023 m. 5). Sürüm 1, 23 Aralık 2026. Yardımcı; veri üretmez, sonuç
sayısı okumaz ya da yazmaz: yalnızca süre.

Altı iş, her biri ayrı süreçte, SIRA'daki sırayla ve bir kez:
  o6_istila.py --hiz --nakil {sifir, kopya}  ×  {deterministik XLA, varsayılan XLA}
  o6_degerC.py --hiz (toplu 4, 8, 16, 32)    ×  {deterministik XLA, varsayılan XLA}
Okuma (§24.109 C, ölçümden önce yazıldı) `okuma()` işlevindedir. Zincirin XLA ayarı sonuca göre DEĞİŞMEZ (tür (1)).
Bütünlük: her işin çıkış kodu 0, beklenen satırlar birer kez, kod özetleri, T4, jax ve jaxlib X, XLA_FLAGS istenen. Biri
tutmazsa DUR (çıkış 2): okuma yapılmaz. Sınır: geçen bir kayıt varsa yeniden koşmaz; toplam en çok 2 deneme (yarım kalan
deneme de sayılır), sonra karar kullanıcının.

python3 hiz_zincir.py --kod <kod klasörü> --girdi <A0B0 klasörü> --cikti <günlük klasörü> --jax 0.11.1
"""
import argparse, ast, datetime, glob, hashlib, json, math, os, re, subprocess, sys, time

SURUM = 1
DET = '--xla_gpu_deterministic_ops=true'
AYARLAR = {'det': DET, 'var': ''}
KART = 'Tesla T4'
BIRIM_SAAT = 1.32                                   # T4 birim/saat (§24.76 E)
EN_COK_DENEME = 2
SIRA = (('istila_sifir', 'det'), ('istila_sifir', 'var'), ('istila_kopya', 'var'), ('istila_kopya', 'det'),
        ('degerC', 'det'), ('degerC', 'var'))
OZETLER = {'o6_istila.py': 'e6c9e420e9b48b05', 'o6_jax_e.py': 'b9907bbd15b17ebc', 'o6_degerC.py': '3e72c2be3898b961',
           'o6_kademe1.py': '1cbec5d3da7f0aa3', 'kunye_ortak.py': '5772753bcb2cde50'}          # KOD_LISTESI.md
TOPLULAR = (4, 8, 16, 32)
ES_ADAY = 100 * 64 + (100 / 10) * 3 * (3000 / 1000)  # o6_degerC --hiz'in kestirimi: ES koşusu = 6490 kısa aday süresi
ES_KOSU = 7 * 2 * 3                                 # bir halka: 7 λ × 2 aile × 3 başlatma
T2_ISTILA_100 = 0.425                               # T2'nin --hiz'i: sürüm 2, motor sürüm 10, varsayılan XLA (§24.107)
ESIK_AYAR, ESIK_TOPLU, ESIK_PAY = 1.5, 1.25, 2 / 3  # §24.109 C

SAYI = r'([0-9.]+)'
RE_ISTILA = {
    'kunye': re.compile(r"^jax (\S+), jaxlib (\S+), kart (.+) \((\w+)\), XLA_FLAGS '(.*)', nakil (\w+), kod (\{.*\})$", re.M),
    'hiz': re.compile(rf'^denge: (\d+) adım {SAYI} s -> .*istila \(R = (\d+), vmap\): (\d+) adım {SAYI} s -> ', re.M)}
RE_DEGERC = {'kunye': re.compile(r'^jax (\S+), aygıt (\w+), kod (\{.*\})$', re.M)}
RE_TOPLU = re.compile(rf'^toplu (\d+): aday başına {SAYI} s \((\d+) adım\)$', re.M)
YOKLA = 'import json, kunye_ortak as k; print("ORTAM " + json.dumps(k.ortam()))'


class Dur(Exception):
    pass


def simdi():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H%M%SZ')


def tek(rx, metin, ad):
    m = rx.findall(metin)
    if len(m) != 1:
        raise Dur(f'{ad}: beklenen satır {len(m)} kez')
    return m[0]


def pozitif(x, ad):
    x = float(x)
    if not (math.isfinite(x) and x > 0):
        raise Dur(f'{ad}: süre {x!r}')
    return x


def ozet_bak(kod, ad):
    if not kod:
        raise Dur(f'{ad}: kod özeti yok')
    kotu = {f: h for f, h in kod.items() if OZETLER.get(f) != h}
    if kotu:
        raise Dur(f'{ad}: kod özeti farklı {kotu}')


def coz(is_, metin, bayrak, jax_x, kucuk=False):
    """Bir işin çıktısı → süreler. Bütünlük tutmazsa Dur."""
    if is_ == 'degerC':
        j, plat, kod = tek(RE_DEGERC['kunye'], metin, 'degerC künyesi'); ozet_bak(ast.literal_eval(kod), is_)
        if not kucuk and (j != jax_x or plat != 'gpu'):
            raise Dur(f'degerC: jax {j}, aygıt {plat}')
        t = RE_TOPLU.findall(metin)
        if tuple(int(a) for a, _, _ in t) != TOPLULAR:
            raise Dur(f'degerC: toplu satırları {[a for a, _, _ in t]}, beklenen {TOPLULAR}')
        return dict(aday_s={a: pozitif(b, f'toplu {a}') for a, b, _ in t}, adim=int(t[0][2]))
    j, jl, kart, plat, xf, nakil, kod = tek(RE_ISTILA['kunye'], metin, f'{is_} künyesi'); ozet_bak(ast.literal_eval(kod), is_)
    if nakil != is_.split('_')[1] or xf != bayrak:
        raise Dur(f'{is_}: nakil {nakil!r}, XLA_FLAGS {xf!r} (beklenen {bayrak!r})')
    if not kucuk and (j != jax_x or jl != jax_x or kart != KART or plat != 'gpu'):
        raise Dur(f'{is_}: jax {j}, jaxlib {jl}, kart {kart} ({plat})')
    g1, td, R, g2, tf = tek(RE_ISTILA['hiz'], metin, f'{is_} hız satırı')
    if g1 != g2:
        raise Dur(f'{is_}: gözlem aralıkları farklı ({g1}, {g2})')
    return dict(goz=int(g1), R=int(R), denge_s=pozitif(td, 'denge'), istila_s=pozitif(tf, 'istila'))


def ortam_bak(o, bayrak, jax_x, kucuk=False):
    eksik = [k for k in ('kart', 'platform', 'jax', 'jaxlib', 'xla_flags', 'cuda_eklentisi') if k not in o]
    if eksik:
        raise Dur(f'ortam alanı eksik: {eksik}')
    if o['xla_flags'] != bayrak:
        raise Dur(f"ortam XLA_FLAGS {o['xla_flags']!r} (beklenen {bayrak!r})")
    if not kucuk and (o['kart'] != KART or o['platform'] != 'gpu' or o['jax'] != jax_x or o['jaxlib'] != jax_x):
        raise Dur(f'ortam: {o}')


def okuma(t):
    """§24.109 C. t: {(iş, ayar): coz() çıktısı}. Yalnızca süre ve paralellik önerisi; ayarı değiştirmez."""
    dd, dv = t['degerC', 'det']['aday_s'], t['degerC', 'var']['aday_s']
    hizli = min(('16', '32'), key=lambda b: dd[b])
    o1, o2 = dd['8'] / dv['8'], dd['8'] / dd[hizli]
    saat = {b: dd[b] * ES_ADAY * ES_KOSU / 3600 for b in dd}
    ks, kd = t['istila_sifir', 'var']['istila_s'], t['istila_sifir', 'det']['istila_s']
    kk = t['istila_kopya', 'det']['istila_s']
    carpan = {'surum_ve_ortam': ks / T2_ISTILA_100, 'deterministik': kd / ks, 'kopya_nakli': kk / kd}
    lg = {k: math.log(v) for k, v in carpan.items()}; top = sum(lg.values()); en = max(lg, key=lg.get)
    neden = 'yavaslama_yok' if top <= 0 else en if lg[en] / top >= ESIK_PAY else 'birden_cok_etken'
    kazanc = {f'{i}|{a}': v['R'] * v['denge_s'] / v['istila_s'] for (i, a), v in t.items() if i != 'degerC'}
    return dict(O1_det_bolu_var_toplu8=o1, O1='plan_degismez' if o1 <= ESIK_AYAR else 'butce_olculen_degerle',
                O2_kazanc=o2, O2_toplu=hizli, O2='toplu8_kalir' if o2 < ESIK_TOPLU else 'secenek_kullaniciya',
                halka_es_saat=saat, halka_es_birim={b: s * BIRIM_SAAT for b, s in saat.items()},
                istila_carpan=carpan, istila_kopya_det_bolu_var=kk / t['istila_kopya', 'var']['istila_s'],
                istila_neden=neden, istila_toplu_kazanc=kazanc)


def kos(komut, kod, bayrak, gunluk):
    env = dict(os.environ, XLA_FLAGS=bayrak, XLA_PYTHON_CLIENT_PREALLOCATE='false', PYTHONUNBUFFERED='1')
    p = subprocess.Popen(komut, cwd=kod, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8')
    out = []
    with open(gunluk, 'a', encoding='utf-8') as f:
        f.write(f"$ XLA_FLAGS='{bayrak}' {' '.join(komut)}\n")
        for s in p.stdout:
            out.append(s); f.write(s); f.flush()
            if not s.startswith('WARNING'):
                print('   ', s, end='', flush=True)
    return p.wait(), ''.join(out)


def deneme_hakki(cikti):
    eski = sorted(glob.glob(os.path.join(cikti, 'hiz_zincir_*.json')))
    durum = []
    for y in eski:
        with open(y, encoding='utf-8') as f:
            durum.append(json.load(f).get('durum'))
    if 'gecti' in durum:
        raise Dur(f'geçen kayıt var ({eski[durum.index("gecti")]}): ölçüm bir kez (§24.109 B)')
    if len(eski) >= EN_COK_DENEME:
        raise Dur(f'{len(eski)} deneme yapıldı (sınır {EN_COK_DENEME}): karar kullanıcının (§24.109 B)')


def yaz(yol, k):
    with open(yol + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(k, f, ensure_ascii=False, indent=1)
    os.replace(yol + '.tmp', yol)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--kod', required=True); ap.add_argument('--girdi', default=None)
    ap.add_argument('--cikti', required=True); ap.add_argument('--jax', required=True)
    ap.add_argument('--kucuk', action='store_true', help='yalnızca sınama (CPU, küçük gölet)')
    a = ap.parse_args(argv)
    if not a.kucuk and not a.girdi:
        ap.error('--girdi gerekli')
    a.cikti = os.path.abspath(a.cikti); os.makedirs(a.cikti, exist_ok=True)
    try:
        deneme_hakki(a.cikti)
    except Dur as e:
        print('DUR:', e, flush=True); return 2
    bas = simdi(); t0 = time.time(); yol = os.path.join(a.cikti, f'hiz_zincir_{bas}.json'); gunluk = yol[:-5] + '.log'
    with open(os.path.abspath(__file__), 'rb') as f:
        oz = hashlib.sha256(f.read()).hexdigest()[:16]
    k = dict(surum=SURUM, kod_ozeti=oz, durum='basladi', baslama_utc=bas, kucuk=a.kucuk, jax=a.jax, ortam={}, olcum={})
    yaz(yol, k); t = {}
    try:
        for ayar, bayrak in AYARLAR.items():
            c, m = kos([sys.executable, '-c', YOKLA], a.kod, bayrak, gunluk)
            if c:
                raise Dur(f'ortam yoklaması ({ayar}) çıkış {c}')
            o = json.loads(tek(re.compile(r'^ORTAM (\{.*\})$', re.M), m, 'ortam')); ortam_bak(o, bayrak, a.jax, a.kucuk)
            k['ortam'][ayar] = o
        for is_, ayar in SIRA:
            print(f'[{is_}, {ayar}]', flush=True); t1 = time.time()
            kom = ([sys.executable, 'o6_degerC.py', '--hiz'] if is_ == 'degerC' else
                   [sys.executable, 'o6_istila.py', '--hiz', '--nakil', is_.split('_')[1]]
                   + (['--girdi', a.girdi] if a.girdi else [])) + (['--kucuk'] if a.kucuk else [])
            c, m = kos(kom, a.kod, AYARLAR[ayar], gunluk)
            if c:
                raise Dur(f'{is_} ({ayar}) çıkış {c}')
            t[is_, ayar] = coz(is_, m, AYARLAR[ayar], a.jax, a.kucuk)
            k['olcum'][f'{is_}|{ayar}'] = dict(t[is_, ayar], is_suresi_s=round(time.time() - t1, 1)); yaz(yol, k)
        k['okuma'] = okuma(t); k['durum'] = 'gecti'
    except Dur as e:
        k['durum'] = 'DUR'; k['neden'] = str(e)
    k['bitis_utc'] = simdi(); k['sure_dk'] = round((time.time() - t0) / 60, 2); yaz(yol, k)
    if k['durum'] != 'gecti':
        print('DUR:', k['neden'], flush=True); return 2
    print('\n=== ÖZET (bunu sohbete yapıştırın) ===')
    print(json.dumps(dict(kayit=os.path.basename(yol), sure_dk=k['sure_dk'], olcum=k['olcum'], okuma=k['okuma']),
                     ensure_ascii=False, indent=1), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
