"""surum12_sinama.py sınamaları. python3 test_surum12_sinama.py [küçük + taklit kaydı.json]
Kayıt verilirse yeniden koşmaz; verilmezse betiği --kucuk --taklit ile uçtan uca koşar (CPU, ~40 dk). Karar dalları gerçek kayıttan
tek alan değiştirilerek sınanır (her dal hem açılıyor hem kapanıyor)."""
import copy, glob, json, os, shutil, subprocess, sys, tempfile
import numpy as np
import surum12_sinama as S

N = [0, 0]; KOD = os.path.dirname(os.path.abspath(__file__))


def ok(ad, k, ek=''):
    N[0] += bool(k); N[1] += 1; print(('GEÇTİ ' if k else 'KALDI ') + ad + (f'  ({ek})' if ek else ''), flush=True)


if len(sys.argv) > 1:
    yol = sys.argv[1]
else:
    d = tempfile.mkdtemp(); subprocess.run([sys.executable, os.path.join(KOD, 'surum12_sinama.py'), '--kod', KOD, '--cikti', d, '--kucuk', '--taklit']); yol = glob.glob(d + '/*.json')[0]
k = json.load(open(yol, encoding='utf-8')); m = k['olcum']
ok('1 kayıt bu betiğin ve bu motorun', k['kod_ozeti'] == S.sha16(os.path.join(KOD, 'surum12_sinama.py')) and k['kod'] == S.OZETLER and k['kucuk'] and k['taklit'])
ok('2 bütün işler bitti', k['durum'] == 'bitti' and set(m) == set(S.ISLER))
ok('3 sentetik: taklit kusur eski biçimde yalnızca 0. sırada, yeni biçim doğru', m['sentetik']['slot_eski']['yanlis'] == m['sentetik']['slot_eski']['sira0'] > 0 and m['sentetik']['yeni_dogru'])
u = m[S.OLUMLU]; top = lambda a, i='canli': sum(u['sayim'][a][i])
ok('4 taklit kusur sürüm 11 toplu yolunda nüfusu düşürüyor, 0. kopya hariç; sürüm 12 doğru', top('toplu11') < 0.85 * top('tek11') and u['sayim']['toplu11']['canli'][0] == u['sayim']['tek11']['canli'][0]
   and u['sayim']['toplu12'] == u['sayim']['tek12'], f"{top('toplu11')} / {top('tek11')}")
p = [v['kisa_ufuk'] for i, v in m.items() if 'kisa_ufuk' in v]
ok('5 kısa ufuk: taklit kusur ≥ %20, sürüm 12 ≤ %10 (eşikler ikisini ayırıyor)', u['kisa_ufuk']['11']['pay'] >= S.ESIK_GUC and max(max(x['12']['pay'], x['12_11']['pay']) for x in p) <= S.ESIK_YUV,
   f"kusur {u['kisa_ufuk']['11']['pay']:.3f}; en çok {max(x['12']['pay'] for x in p):.3f}, {max(x['12_11']['pay'] for x in p):.3f}")
ok('6 kapsam: her işte doğum ya da bölünme, avcı işinde avlanma', all(v > 0 for i in S.ISLER for q, v in m[i].get('kapsam', {}).items() if q != 'avlanan' or '|av|' in i))

t = copy.deepcopy(m)                                       # karar dalları: önce hepsi aynı
for i in S.ISLER:
    for q in ('toplu12=tek12', 'tek12=tek11', 'toplu12=toplu11'):
        if q in t[i] and not (i == S.OLUMLU and q == 'toplu12=toplu11'): t[i][q] = {}
F = {'E': dict(kopya=[3], en_buyuk=1e-6, oge=1)}


def dal(f):
    x = copy.deepcopy(t); f(x); return S.karar(x)


ok('7 hepsi aynı → GEÇTİ', S.karar(t)[0].startswith('GEÇTİ'))
r = dal(lambda x: x['istila|kopya|4'].update({'toplu12=tek12': F})); ok('8 istilada toplu ≠ tek → üremeli yol tek tek; kısa ufuk ek olarak yazılır', 'TEK TEK' in r[0] and r[1][0] == 'istila|kopya|4' and 'yuvarlama düzeyinde' in r[1][-1])
r = dal(lambda x: (x['uremeli|av|4'].update({'toplu12=tek12': F}), x['uremeli|av|4']['kisa_ufuk']['12'].update(pay=0.3))); ok('9 kısa ufuk büyükse BÜYÜK yazar, karar aynı', 'TEK TEK' in r[0] and 'BÜYÜK' in r[1][-1])
ok('10 tek ≠ sürüm 11 → kullanılmaz', dal(lambda x: x['uremeli|paylas|4'].update({'tek12=tek11': F}))[0].startswith('SÜRÜM 12 KULLANILMAZ'))
ok('11 üremesiz ya da rekabet farkı → kullanılmaz', all(dal(lambda x: x[i].update({q: F}))[0].startswith('SÜRÜM 12 KULLANILMAZ') for i, q in (('uremesiz|A1B1|4|32', 'toplu12=toplu11'), ('rekabet|4', 'tek12=tek11'))))
ok('12 sentetik yeni biçim yanlış → kullanılmaz', dal(lambda x: x['sentetik'].update(yeni_dogru=False))[0].startswith('SÜRÜM 12 KULLANILMAZ'))
ok('13 olumlu denetim boş → DUR (iki yoldan)', dal(lambda x: x[S.OLUMLU].update({'toplu11=tek11': {}}))[0] == 'DUR' and dal(lambda x: x[S.OLUMLU]['kisa_ufuk']['11'].update(pay=0.01))[0] == 'DUR')
ok('14 eksik iş, boş kapsam, belleği kullanmayan genom → DUR', dal(lambda x: x.pop('rekabet|4'))[0] == 'DUR' and dal(lambda x: x['uremeli|kopya|4']['kapsam'].update(dogum=0))[0] == 'DUR'
   and dal(lambda x: x['uremeli|av|4']['kapsam'].update(avlanan=0))[0] == 'DUR' and dal(lambda x: x['uremeli|lam|4'].update(iz=x['uremeli|paylas|4']['iz']))[0] == 'DUR')
a = [dict(E=np.float32([1, 2]), n=np.int32(3))]; b = [dict(E=np.float32([1, np.nextafter(np.float32(2), 3)]), n=np.int32(3))]
ok('15 fark: son basamak görülür; uyumsuz: yuvarlama sayılır, tam sayı farkı ve nan uyumsuz', S.fark(a, a) == {} and set(S.fark(a, b)) == {'E'} and S.uyumsuz(a[0], b[0]) is None
   and S.uyumsuz(a[0], dict(b[0], n=np.int32(4))) == 'n' and S.uyumsuz(a[0], dict(b[0], E=np.float32([np.nan, 2]))) == 'E')
d = tempfile.mkdtemp()
for f in S.OZETLER: shutil.copy(os.path.join(KOD, f), d)
open(d + '/o6_jax_e.py', 'a').write('\n'); c = tempfile.mkdtemp()
ok('16 değişmiş motor özeti DUR, kayıt yazılmaz', S.main(['--kod', d, '--cikti', c, '--jax', '0.11.1']) == 2 and not glob.glob(c + '/*'))
for i in range(2): open(f'{c}/surum12_{i}.json', 'w').write('{"durum": "DUR"}')
ok('17 iki kayıt varsa üçüncü deneme DUR', S.main(['--kod', KOD, '--cikti', c, '--jax', '0.11.1']) == 2)
c = tempfile.mkdtemp(); x = S.main(['--kod', KOD, '--cikti', c, '--jax', '0.11.1']); y = json.load(open(glob.glob(c + '/*.json')[0]))
ok('18 ana kip CPU’da DUR (kart)', x == 2 and y['durum'] == 'DUR' and 'ortam' in y['neden'])
e = tempfile.mkdtemp(); g = dict(k, durum='basladi', olcum={i: v for i, v in m.items() if i != 'sentetik'}); g.pop('karar'); g.pop('neden'); yz = f'{e}/surum12_a.json'
json.dump(g, open(yz, 'w')); x = S.main(['--kod', KOD, '--cikti', e, '--kucuk', '--taklit']); y = json.load(open(yz))
ok('19 kopan koşu yalnızca eksik işi koşar, aynı dosyada biter, aynı kararı verir', x == 0 and y['durum'] == 'bitti' and y['karar'] == k['karar'] and len(y['surdurme']) == 1 and len(glob.glob(e + '/*.json')) == 1)
json.dump(dict(g, surdurme=[1, 2, 3]), open(yz, 'w')); ok('20 dördüncü sürdürme DUR', S.main(['--kod', KOD, '--cikti', e, '--kucuk', '--taklit']) == 2)
json.dump(dict(g, kod_ozeti='baska'), open(yz, 'w')); os.rename(yz, e + '/surum12_b.json'); shutil.copy(e + '/surum12_b.json', yz)
ok('21 başka kodla kopmuş kayıt sürdürülmez (iki kayıt: DUR)', S.main(['--kod', KOD, '--cikti', e, '--jax', '0.11.1']) == 2)
print(f'\n{N[0]}/{N[1]}'); sys.exit(N[0] != N[1])
