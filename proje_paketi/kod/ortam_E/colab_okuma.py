# T1 (§24.83, Hücre T1c) ve T3'ün (§24.85 A, Hücre T3o) okunması: Colab hücreleri (§24.124). Yardımcı; veri üretmez, ölçüt ve okuma kuralı yok.
# Okuyan kod ve komutlar colab_tani.py sürüm 10'un T1c ve T3o hücreleriyle aynı (kod/tani, özetleri denetlenir). Fark: ekran kartı, Hücre K ve B gerekmez
# (okuyucular motoru çalıştırmaz, oturum kapısı istemez); bütün çıktı günlüğe gider, ekrana önce karar satırları, ayrı hücrede betimsel tablo yazılır.
# Çalışma zamanı: CPU yeter (~2 dk). Sıra: O → T1c → T3o (kararlar) → T1d → T3d (betimsel). DUR'da durulur, çıktı sohbete getirilir; yeniden deneme yok.

# ---- Hücre O: klasörler ve özetler
from google.colab import drive; drive.mount('/content/drive')
import datetime, glob, hashlib, json, os, subprocess, sys
KOK = '/content/drive/MyDrive/YZDeney'; J0AD = 'jax_0.11.1'; os.chdir(f'{KOK}/kod/tani'); sys.path.insert(0, os.getcwd())
GIRDI = f'{KOK}/sonuclar/es_v3'; GUN = f'{KOK}/gunluk'; T1 = f'{KOK}/sonuclar/T1_{J0AD}'; T3 = f'{KOK}/sonuclar/T3'
BEKLENEN = {'tani_T1.py': '00f332e477aedb11', 'kapi_J4.py': '674425f66380fa5c', 'kapi_okuma.py': '024f9bc3c24a8b99', 'okuma_T3.py': '1059b1cae9408727',
            'o6_onkosul.py': '15c9961d3ddf5dd1', 'tani_T3.py': '540743421e7a15a1', 'seri_A0B0.py': '2e4ec385bd776204'}   # KOD_LISTESI.md
tutmayan = [f for f, h in BEKLENEN.items() if hashlib.sha256(open(f, 'rb').read()).hexdigest()[:16] != h]
assert not tutmayan, f'özet tutmuyor: {tutmayan}'
def utc(): return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H%M%SZ')
def kos(klasor, ad, komut):
    """Bütün çıktı GUN/<klasor>/<ad>_<başlama UTC>.log'da; ekrana yalnızca DUR satırları. Döner: (çıkış kodu, günlük yolu)."""
    os.makedirs(f'{GUN}/{klasor}', exist_ok=True); g = f'{GUN}/{klasor}/{ad}_{utc()}.log'
    with open(g, 'x', encoding='utf-8') as f: k = subprocess.run(komut, shell=True, stdout=f, stderr=subprocess.STDOUT).returncode
    s = open(g, encoding='utf-8').read().splitlines()
    print(f'{klasor} {ad}: çıkış {k}, günlük {g}', *([x for x in s if x.startswith('DUR')] or (s[-3:] if k else [])), sep='\n  ')
    return k, g
print('hazır:', T1, T3)

# ---- Hücre T1c: T1'in okunması, yalnızca karar satırları (§24.83 C; kullanıcı onayı 24 Aralık 2026)
import kapi_okuma as KO, tani_T1 as TT
for f_ in sorted(glob.glob(f'{T1}/t1_lam*.json')):   # D-021 Ek m. 1: her T1 ölçüm oturumunun eklenti kaydı (yalnızca künye)
    ku_ = json.load(open(f_))['kunye']
    KO.eklenti_kaydi(f'{GUN}/J', ku_['j4']['oturum'], ku_['j4']['j4']['utc'], ku_['j0'], False); del ku_   # Dur → bütünlük
k1, g1 = kos('T1', 'oku', f'python tani_T1.py --asama oku --cikti {T1} --girdi {GIRDI}')
assert k1 == 0, 'T1 okuması DUR: bütünlük, karar kullanıcının'
o1 = json.load(open(f'{T1}/t1_okuma.json'))
print('=== T1 KARAR (bunu sohbete yapıştırın) ===\nreferans:', o1['referans_notu'], '| künye birliği:', o1['kunye_birligi'])
for e, s in o1['kilitli'].items():
    d = o1['tablo'][e]['dF']['D_m']; print(f"{e}: D_m {d['D']:+.4f}, GA90 [{d['GA90'][0]:+.4f}; {d['GA90'][1]:+.4f}] -> {s}: {TT.OKUMA[s]}")
print(o1['ortak'])

# ---- Hücre T3o: T3'ün okunması, yalnızca karar satırları (§24.85 A4; kullanıcı onayı 24 Aralık 2026)
k3, g3 = kos('T3', 'oku', f'python okuma_T3.py --cikti {T3} --girdi {GIRDI} --eklenti {GUN}/J --a0b0 {GIRDI}')
assert k3 == 0, 'T3 okuması DUR: bütünlük, karar kullanıcının'
o3 = json.load(open(f'{T3}/okuma_T3.json'))
print('=== T3 KARAR (bunu sohbete yapıştırın) ===')
for e, s in o3['kilitli'].items():
    v = o3['tablo'].get(e); print(f"{e}: " + (f"yok {v['yok']['sinif']}, kopya {v['kopya']['sinif']} -> " if v else '') + s)
print('ortak okuma:', o3['ortak_okuma'], '—', o3['ortak_okuma_metni'])

# ---- Hücre T1d: T1'in betimsel tablosu (karar yok; §24.83 C4)
print('=== T1 BETİMSEL (bunu sohbete yapıştırın) ==='); print(open(g1, encoding='utf-8').read())
for e, v in o1['tablo'].items():
    x, z = v['dF'], v['dF_ozgun']; a = {k: round(w['g'], 4) for k, w in v['aile_degisimi'].items()}
    print(e, 'D_yarı^m', f"{x['D_yari_m']['D']:+.4f}", [round(q, 4) for q in x['D_yari_m']['GA90']], '| özgün D_m', f"{z['D_m']['D']:+.4f}", [round(q, 4) for q in z['D_m']['GA90']], '| aile değişimi', a)

# ---- Hücre T3d: T3'ün betimsel tablosu ve serileri (karar yok; §24.85 A5)
print('=== T3 BETİMSEL (bunu sohbete yapıştırın) ==='); print(open(g3, encoding='utf-8').read())
for e, v in o3['tablo'].items():
    print(e, {k: [(q['tohum'], round(q['v'], 3), round(q['esik'], 3)) for q in v[k]['goletler']] for k in ('yok', 'kopya')})
assert kos('T3', 'ayir', f'python tani_T3.py --asama ayir --cikti {T3}')[0] == 0
for ad, k in (('seri_kopya', f'{T3}/ayrik/kopya'), ('seri_yok', f'{T3}/ayrik/yok'), ('seri_A0B0', GIRDI)):
    print('---', ad); print(open(kos('T3', ad, f'python seri_A0B0.py {k}')[1], encoding='utf-8').read())
