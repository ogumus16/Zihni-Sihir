"""karsilastir_kart.py sınamaları (sahte olcum_lam*.json; sonuç verisi okumaz). Kullanım: python test_karsilastir_kart.py"""
import copy, json, os, subprocess, sys, tempfile
import numpy as np
import karsilastir_kart as kk

SONUC = []
def check(ad, ok, ek=''):
    SONUC.append((ad, bool(ok))); print(f"{'geçti' if ok else 'KALDI'}  {ad}  {ek}")

def sahte(kart, bas='2026-12-13T10:00:00+00:00', lams=(1/1024, 1/64, 1.0), tohum=0):
    rng = np.random.default_rng(tohum); out = {}
    for i, lam in enumerate(lams):
        d = {k: rng.normal(5, 1, 12).astype(np.float32).astype(float).tolist() for k in kk.OLCULER}
        d.update(lam=lam, girdi=f'df_lam{lam:g}.json', girdi_ozet=f'oz{i}',
                 bitis_utc=f'2026-12-13T10:{10 * (i + 1):02d}:00+00:00',
                 kunye=dict(jax='0.4', device_kind=kart, xla_flags='--xla_gpu_deterministic_ops=true',
                            kod={'a.py': '1'}, baslama_utc=bas, kucuk=False))
        out[lam] = d
    return out

def yaz(d):
    k = tempfile.mkdtemp()
    for lam, x in d.items():
        json.dump(x, open(os.path.join(k, f'olcum_lam{lam:g}.json'), 'w'))
    return k

A = sahte('Tesla T4')
# (1) birebir aynı
B = copy.deepcopy(A)
for x in B.values(): x['kunye']['device_kind'] = 'NVIDIA A100-SXM4-40GB'
s = kk.karsilastir(A, B)
check('(1) aynı değerler: hepsi birebir, fark 0', s['hepsi_birebir'] and s['en_buyuk_mutlak'] == 0.0)
check('(1) künye kart türlerini taşıyor', s['kunye_aday']['device_kind'].startswith('NVIDIA A100') and s['kunye_taban']['device_kind'] == 'Tesla T4')
# (2) tek değerde küçük fark
C = copy.deepcopy(B); lam = sorted(C)[1]; C[lam]['G_ozgun'][3] += 1e-4
s = kk.karsilastir(A, C)
v = s['tablo'][f'lam{lam:g}']
check('(2) tek değer farkı: yalnızca o ölçü FARKLI', not s['hepsi_birebir'] and not v['G_ozgun']['birebir'] and v['G_bellekli']['birebir'])
check('(2) en büyük mutlak fark doğru', abs(s['en_buyuk_mutlak'] - 1e-4) < 1e-9, f"{s['en_buyuk_mutlak']:.2e}")
# (3) süreler: ardışık bitişler, ilk λ başlamadan
s = kk.karsilastir(A, B)
check('(3) süre: her λ 10 dk, toplam 30', all(abs(v['sure_dk']['taban'] - 10) < 1e-9 for v in s['tablo'].values())
      and abs(s['toplam_sure_dk']['taban'] - 30) < 1e-9)
# (4) kayıt noktasından devam: son λ başka oturumda (başlama 10:25, bitiş 10:30 → 5 dk)
D = copy.deepcopy(B); son = max(D); D[son]['kunye']['baslama_utc'] = '2026-12-13T10:25:00+00:00'
check('(4) devam edilen oturumda süre kendi başlamasından', abs(kk.sureler(D)[son] - 5) < 1e-9)
# (5) durma koşulları
def durur(X, Y):
    try: kk.karsilastir(X, Y); return False
    except SystemExit: return True
E = copy.deepcopy(B); E[sorted(E)[0]]['girdi_ozet'] = 'baska'
check('(5) girdi özeti farklıysa durur', durur(A, E))
E = copy.deepcopy(B); E[sorted(E)[0]]['kunye']['kod'] = {'a.py': '2'}
check('(5) kod özeti farklıysa durur', durur(A, E))
E = copy.deepcopy(B); del E[sorted(E)[0]]
check('(5) λ kümesi farklıysa durur', durur(A, E))
E = copy.deepcopy(B); E[sorted(E)[0]]['kunye']['kucuk'] = True
check('(5) --kucuk ölçüm karşılaştırılmaz', durur(A, E))
# (6) komut satırı: dosyalardan okur, json yazar, ΔF yazmaz
kA, kB = yaz(A), yaz(C); cik = os.path.join(tempfile.mkdtemp(), 'k.json')
r = subprocess.run([sys.executable, 'karsilastir_kart.py', '--taban', kA, '--aday', kB, '--cikti', cik], capture_output=True, text=True)
j = json.load(open(cik)) if os.path.exists(cik) else {}
check('(6) komut satırı çalışır ve json yazar', r.returncode == 0 and j.get('hepsi_birebir') is False, r.stderr[-200:])
check('(6) çıktıda ΔF yok', 'dF' not in r.stdout and 'ΔF' not in r.stdout and 'dF' not in json.dumps(j))

print(f'\n{sum(o for _, o in SONUC)}/{len(SONUC)} geçti')
