"""hiz_zincir.py sınamaları (CPU). Gerçek üreticiler (o6_istila.py, o6_degerC.py --hiz --kucuk) alt süreçte koşulur; bütünlük
denetimleri o gerçek çıktının tek yeri bozularak durdurulur. python3 test_hiz_zincir.py"""
import glob, json, os, re, tempfile
import hiz_zincir as H

N = [0, 0]


def ok(ad, k):
    N[0] += bool(k); N[1] += 1; print(('GEÇTİ ' if k else 'KALDI ') + ad, flush=True)


def durur(f, *a):
    try:
        f(*a)
    except H.Dur:
        return True
    return False


d = tempfile.mkdtemp(); kod = os.path.dirname(os.path.abspath(__file__))
arg = ['--kod', kod, '--cikti', d, '--jax', '0.11.1', '--kucuk']
ok('1 uçtan uca, gerçek üreticiler: çıkış 0', H.main(arg) == 0)
yol = glob.glob(d + '/hiz_zincir_*.json')[0]; k = json.load(open(yol)); gun = open(yol[:-5] + '.log').read()
ok('2 kayıt: gecti, altı ölçüm, iki ortam, okuma', k['durum'] == 'gecti' and len(k['olcum']) == 6 and len(k['ortam']) == 2 and k['okuma'])
ok('3 XLA_FLAGS alt sürece gerçekten geçti', k['ortam']['det']['xla_flags'] == H.DET and k['ortam']['var']['xla_flags'] == '')
ok('4 geçen kayıt varken yeniden koşmaz', H.main(arg) == 2 and len(glob.glob(d + '/hiz_zincir_*.json')) == 1)

parca = re.split(r'^\$ .*\n', gun, flags=re.M)[3:]            # iki yoklamadan sonra altı işin gerçek çıktısı
met = {s: p for s, p in zip(H.SIRA, parca)}
ist, deg = met['istila_kopya', 'det'], met['degerC', 'det']


def T4(m):                                                    # gerçek satır, ana koşunun ortam değerleriyle
    m = re.sub(r'^jax \S+, jaxlib \S+, kart .+? \(\w+\)', 'jax 0.11.1, jaxlib 0.11.1, kart Tesla T4 (gpu)', m, flags=re.M)
    return re.sub(r'^jax \S+, aygıt \w+', 'jax 0.11.1, aygıt gpu', m, flags=re.M)


I, D = T4(ist), T4(deg)
ok('5 ana kip geçer (istila)', H.coz('istila_kopya', I, H.DET, '0.11.1')['istila_s'] > 0)
ok('6 ana kip geçer (degerC)', set(H.coz('degerC', D, H.DET, '0.11.1')['aday_s']) == {'4', '8', '16', '32'})
for ad, i, m, b in (('7 CPU çıktısı ana kipte', 'istila_kopya', ist, H.DET), ('8 degerC CPU ana kipte', 'degerC', deg, H.DET),
                    ('9 başka kart', 'istila_kopya', I.replace('Tesla T4', 'Tesla L4'), H.DET),
                    ('10 jaxlib farklı', 'istila_kopya', I.replace('jaxlib 0.11.1', 'jaxlib 0.11.2'), H.DET),
                    ('11 bayrak farklı', 'istila_kopya', I, ''), ('12 nakil farklı', 'istila_sifir', I, H.DET),
                    ('13 kod özeti farklı', 'istila_kopya', I.replace('e6c9e420', '00000000'), H.DET),
                    ('14 degerC özeti farklı', 'degerC', D.replace('3e72c2be', '00000000'), H.DET),
                    ('15 hız satırı yok', 'istila_kopya', re.sub(r'^denge:.*\n', '', I, flags=re.M), H.DET),
                    ('16 künye iki kez', 'istila_kopya', I + I, H.DET),
                    ('17 toplu satırı eksik', 'degerC', re.sub(r'^toplu 16:.*\n', '', D, flags=re.M), H.DET),
                    ('18 süre sıfır', 'degerC', re.sub(r'^(toplu 8: aday başına )\S+', r'\g<1>0.000', D, flags=re.M), H.DET)):
    ok(ad + ' → DUR', durur(H.coz, i, m, b, '0.11.1'))

o = dict(kart='Tesla T4', platform='gpu', jax='0.11.1', jaxlib='0.11.1', xla_flags=H.DET, cuda_eklentisi='x')
ok('19 ortam geçer', not durur(H.ortam_bak, o, H.DET, '0.11.1'))
ok('20 ortam: alan eksik, bayrak ya da jax farklı → DUR', durur(H.ortam_bak, {x: o[x] for x in o if x != 'kart'}, H.DET, '0.11.1')
   and durur(H.ortam_bak, o, '', '0.11.1') and durur(H.ortam_bak, dict(o, jax='0.12.0'), H.DET, '0.11.1'))


def tablo(d8=0.9, v8=0.6, d16=0.8, d32=0.9, sv=0.425, sd=2.6, kv=0.5, kd=2.887):
    r = lambda x: dict(goz=100, R=8, denge_s=0.5, istila_s=x)
    c = lambda a, b, e: dict(aday_s={'4': 1.0, '8': a, '16': b, '32': e}, adim=1000)
    return {('degerC', 'det'): c(d8, d16, d32), ('degerC', 'var'): c(v8, 0.5, 0.5), ('istila_sifir', 'var'): r(sv),
            ('istila_sifir', 'det'): r(sd), ('istila_kopya', 'var'): r(kv), ('istila_kopya', 'det'): r(kd)}


ok('21 O1 sınırın iki yanı', H.okuma(tablo(d8=0.75, v8=0.5))['O1'] == 'plan_degismez'
   and H.okuma(tablo(d8=0.76, v8=0.5))['O1'] == 'butce_olculen_degerle')
ok('22 O2 sınırın iki yanı', H.okuma(tablo(d8=1.24, d16=1.0, d32=1.1))['O2'] == 'toplu8_kalir'
   and (lambda x: x['O2'] == 'secenek_kullaniciya' and x['O2_toplu'] == '32')(H.okuma(tablo(d8=1.25, d16=1.1, d32=1.0))))
ok('23 istila nedeni: deterministik / kopya / sürüm / birden çok', [H.okuma(tablo(**x))['istila_neden'] for x in (
    {}, dict(sd=0.43), dict(sv=2.5), dict(sv=0.8, sd=1.5))] == ['deterministik', 'kopya_nakli', 'surum_ve_ortam', 'birden_cok_etken'])
ok('24 yavaşlama yoksa neden yazılmaz', H.okuma(tablo(sv=0.4, sd=0.4, kd=0.4))['istila_neden'] == 'yavaslama_yok')
s = H.okuma(tablo())
ok('25 halka süresi o6_degerC formülüyle', abs(s['halka_es_saat']['8'] - 0.9 * 6490 * 42 / 3600) < 1e-9)

d2 = tempfile.mkdtemp()
bozuk = ['--kod', d2, '--cikti', d2, '--jax', '0.11.1', '--kucuk']  # kod klasörü boş → DUR
ok('26 iş çöker → DUR kaydı', H.main(bozuk) == 2 and json.load(open(glob.glob(d2 + '/*.json')[0]))['durum'] == 'DUR')
y = glob.glob(d2 + '/*.json')[0]; q = json.load(open(y)); q['durum'] = 'basladi'
json.dump(q, open(d2 + '/hiz_zincir_0.json', 'w'))                # yarım kalan deneme de sayılır
ok('27 iki denemeden sonra durur', durur(H.deneme_hakki, d2))
os.rename(d2 + '/hiz_zincir_0.json', d2 + '/x.txt')
ok('28 bir denemeden sonra bir hak daha', not durur(H.deneme_hakki, d2))
print(f'\n{N[0]}/{N[1]}'); raise SystemExit(N[0] != N[1])
