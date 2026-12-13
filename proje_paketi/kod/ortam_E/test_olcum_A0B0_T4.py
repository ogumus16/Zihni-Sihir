"""
olcum_A0B0_T4.py sınamaları (§24.64 F). Sahte girdi; sonuç verisi okumaz. Kullanım: python test_olcum_A0B0_T4.py
Gerekir: olcum_A0B0_T4.py, o6_jax_e_v10.py, o6_jax_e.py, o6_degerC.py, o6_kademe1.py (aynı klasörde).
"""
import json, os, shutil, subprocess, sys, tempfile
import numpy as np
import olcum_A0B0_T4 as om

SONUC = []
def check(ad, ok, ek=''):
    SONUC.append(bool(ok)); print(f"[{'GEÇTİ' if ok else 'KALDI'}] {ad}" + (f'  ({ek})' if ek else ''), flush=True)

# (1) ΔF tanımı o6_degerC._df (sürüm 10 goreli_kayip) ile aynı
import o6_jax_e_v10 as o10, o6_degerC as dc
dc.oe = o10
rng = np.random.default_rng(1); ok = True
for a, b in rng.normal(0.5, 1.0, (2000, 2)).tolist() + [(0.0, 1.0), (0.0, 0.0), (-1, -1), (1, -1), (1, 2)]:
    x, y = om.df_tanim(a, b), dc._df(a, b)
    ok &= (np.isnan(x) and np.isnan(y)) or x == y
check('(1) df_tanim = o6_degerC._df (sürüm 10 goreli_kayip; −∞ ve nan dalları)', ok)
# esli_bs'nin dizi hâli: tek satırlık yeniden örneklemede df_tanim ile aynı
gL = (rng.normal(1, 0.3, 12), rng.normal(0.6, 0.3, 12)); gT = (rng.normal(1, 0.3, 12), rng.normal(0.6, 0.3, 12))
bs = om.esli_bs(gL, gT, rng_tohum=5, n=50); ii = np.random.default_rng(5).integers(0, 12, (50, 12))
ben = [om.df_tanim(gT[0][r].mean(), gT[1][r].mean()) - om.df_tanim(gL[0][r].mean(), gL[1][r].mean()) for r in ii]
check('(1) esli_bs: aynı indeksler dört diziye, df_tanim ile aynı değerler', np.allclose(bs, ben, rtol=0, atol=1e-12))
D, se, g90, gb = om.jack_t(gL, gT)
Dj = [om.df_tanim(gT[0][np.arange(12) != i].mean(), gT[1][np.arange(12) != i].mean())
      - om.df_tanim(gL[0][np.arange(12) != i].mean(), gL[1][np.arange(12) != i].mean()) for i in range(12)]
se2 = np.sqrt(11 / 12 * ((np.array(Dj) - np.mean(Dj)) ** 2).sum())
check('(1) jack_t: eşleşmiş jackknife SE ve D ± t·SE', np.isclose(se, se2) and np.allclose(g90, [D - om.T90 * se, D + om.T90 * se]))
try:
    from scipy import stats
    check('(1) t sabitleri = scipy t.ppf(0,95; 11), t.ppf(1 − 0,05/7; 11)',
          np.isclose(om.T90, stats.t.ppf(0.95, 11), rtol=0, atol=1e-12) and np.isclose(om.T_BONF, stats.t.ppf(1 - 0.05 / 7, 11), rtol=0, atol=1e-12))
except ImportError:
    check('(1) t sabitleri (scipy yok; denetlenmedi)', True)

# (2) sınıflama
s = om.sinifla
check('(2) eşdeğer: GA90 ⊂ [−ε, ε]', s(0.01, [-0.03, 0.04], [-0.06, 0.07], False) == 'esdeger')
check('(2) farklı: Bonferroni GA 0\'ı dışlıyor ve GA90 bandı aşıyor', s(0.08, [0.03, 0.12], [0.01, 0.14], False) == 'farkli')
check('(2) eşdeğer öncelikli: küçük ama saptanan fark bandın içindeyse eşdeğer', s(0.02, [0.01, 0.03], [0.005, 0.04], False) == 'esdeger')
check('(2) belirsiz: 0\'ı içeriyor, bandı aşıyor', s(0.0, [-0.07, 0.07], [-0.1, 0.1], False) == 'belirsiz')
check('(2) yaşanabilirlik değişti → farklı', s(0.0, [-0.01, 0.01], [-0.02, 0.02], True) == 'farkli')
check('(2) tanımsız aralık (jackknife\'ta −∞) → belirsiz', s(0.01, [float('nan')] * 2, [float('nan')] * 2, False) == 'belirsiz')

# (3) lam_oku: özdeş, kaymış, bağımsız gürültülü
def sahte(gm, gn, go=None):
    return {'G_bellekli': list(gm), 'G_belleksiz': list(gn), 'G_ozgun': list(go if go is not None else gm)}
gm = rng.normal(1.0, 0.1, 12); gn = rng.normal(0.7, 0.1, 12)
L = sahte(gm, gn)
r = om.lam_oku(L, sahte(gm, gn))
check('(3) özdeş ölçüm: D = 0, GA90 = [0, 0], eşdeğer', r['sinif'] == 'esdeger' and r['dF']['D'] == 0 and np.allclose(r['dF']['GA90'], 0))
r = om.lam_oku(L, sahte(gm, gn - 0.2))
check('(3) belleksiz G 0,2 düşük (ΔF ~+0,2): farklı', r['sinif'] == 'farkli', f"D {r['dF']['D']:+.3f}, GA90 {np.round(r['dF']['GA90'], 3)}")
r = om.lam_oku(L, sahte(rng.normal(1.0, 0.1, 12), rng.normal(0.7, 0.1, 12)))
check('(3) bağımsız gürültü (12 tohum, sd 0,1): belirsiz ya da eşdeğer, farklı değil', r['sinif'] in ('belirsiz', 'esdeger'),
      f"D {r['dF']['D']:+.3f}, GA90 {np.round(r['dF']['GA90'], 3)}, sınıf {r['sinif']}")
r = om.lam_oku(L, sahte(gm * 0, gn))
check('(3) bellekli yaşanamaz olursa: farklı', r['sinif'] == 'farkli')
# yanlış alarm ve kapsam (sahte, normal dağılımlı veri; D = 0): 7 λ'dan en az biri 'farkli' oranı ≲ 0,10;
# %90'lık aralığın kapsamı jackknife-t'de ~0,90, yüzdelik bootstrap'ta daha düşük (betimsel, §24.64 F2)
yan = 0; kj = kb = 0
for t in range(200):
    rr = np.random.default_rng(100 + t); fark = False
    for _ in range(7):
        a_ = sahte(rr.normal(1, 0.1, 12), rr.normal(0.7, 0.1, 12)); b_ = sahte(rr.normal(1, 0.1, 12), rr.normal(0.7, 0.1, 12))
        q = om.lam_oku(a_, b_); fark |= q['dF']['sinif'] == 'farkli'
        kj += q['dF']['GA90'][0] <= 0 <= q['dF']['GA90'][1]; kb += q['dF']['GA90_bootstrap_betimsel'][0] <= 0 <= q['dF']['GA90_bootstrap_betimsel'][1]
    yan += fark
check('(3) yokluk altında en az bir λ "farklı" oranı (jackknife-t, Bonferroni, 200 × 7) ≤ 0,15', yan / 200 <= 0.15, f'{yan / 200:.3f}')
check('(3) %90 aralığın kapsamı (1400 λ): jackknife-t 0,87–0,93; yüzdelik bootstrap betimsel', 0.87 <= kj / 1400 <= 0.93,
      f'jackknife-t {kj / 1400:.3f}, bootstrap {kb / 1400:.3f}')

# (4) karar
check('(4) karar: hepsi eşdeğer → fark_yok', om.karar(['esdeger'] * 7) == 'fark_yok')
check('(4) karar: bir farklı → fark_var', om.karar(['esdeger'] * 6 + ['farkli']) == 'fark_var')
check('(4) karar: belirsiz var, farklı yok → esdegerlik_gosterilemedi', om.karar(['esdeger'] * 6 + ['belirsiz']) == 'esdegerlik_gosterilemedi')

# (5) uçtan uca (CPU, --kucuk): ölçüm ekrana sayı yazmıyor, kayıt noktası, okuma, özet denetimi
burada = os.path.dirname(os.path.abspath(__file__))
with tempfile.TemporaryDirectory() as td:
    girdi = os.path.join(td, 'es_v3'); cikti = os.path.join(td, 'cikti'); os.makedirs(girdi)
    p = dc.params(4.0, kucuk=True); D = dc.duzen(p)
    for lam in (1 / 256, 4.0):
        Gm = dc.taban_genom(p, D)
        d = dict(G_bellekli_genom=Gm.tolist(), G_belleksiz_genom=Gm.tolist(), G_ozgun_bellekli_genom=Gm.tolist(),
                 G_bellekli=[1.0] * 12, G_belleksiz=[0.5] * 12, G_ozgun=[1.0] * 12)
        json.dump(d, open(os.path.join(girdi, f'df_lam{lam:g}.json'), 'w'))
    kos = lambda *x, cwd=burada: subprocess.run([sys.executable, 'olcum_A0B0_T4.py', *x], cwd=cwd, capture_output=True, text=True)
    r1 = kos('--asama', 'olc', '--girdi', girdi, '--cikti', cikti, '--kucuk')
    satirlar = [s for s in r1.stdout.splitlines() if s.strip()]
    yazim = all(s.startswith('jax ') or (s.startswith('[lam') and (' bitti (' in s or 'atlandı' in s)) for s in satirlar)
    dosya = sorted(os.listdir(cikti)) if os.path.isdir(cikti) else []
    check('(5) olc --kucuk: iki λ ölçüldü, ekranda yalnızca künye ve ilerleme', r1.returncode == 0 and yazim
          and dosya == ['olcum_lam0.00390625.json', 'olcum_lam4.json'], (r1.stderr[-300:] if r1.returncode else f'{len(satirlar)} satır'))
    o = json.load(open(os.path.join(cikti, 'olcum_lam4.json')))
    check('(5) künye: device_kind, XLA_FLAGS, kod özetleri, girdi özeti, 12 tohum', 'device_kind' in o['kunye'] and 'xla_flags' in o['kunye']
          and o['kunye']['kod']['o6_jax_e_v10.py'] == 'feddeaec49eec69c' and len(o['G_bellekli']) == 12
          and o['girdi_ozet'] == om.ozet(os.path.join(girdi, 'df_lam4.json')), o['kunye']['device_kind'])
    # sürüm 10'a bağlanma: aynı ölçüm sürüm 11'le (bayraklar kapalı) CPU'da birebir aynı olmalı
    import o6_jax_e as o11
    dc.KISA, dc.TAM, dc.N_KLON = 60, 120, 30
    dc.oe = o11; dc._FN.clear(); g11 = dc.tam_kazanc(p, np.asarray(Gm, np.float32), dc.BAG_TOHUM).tolist()
    dc.oe = o10; dc._FN.clear(); g10 = dc.tam_kazanc(p, np.asarray(Gm, np.float32), dc.BAG_TOHUM).tolist()
    check('(5) ölçüm sürüm 10 motoruyla; CPU\'da sürüm 11 (bayraklar kapalı) ile birebir, dosyadakiyle aynı',
          g10 == g11 == o['G_bellekli'])
    r2 = kos('--asama', 'olc', '--girdi', girdi, '--cikti', cikti, '--kucuk')
    check('(5) kayıt noktası: ikinci koşu ölçmeden atlar', r2.returncode == 0 and r2.stdout.count('atlandı') == 2)
    r3 = kos('--asama', 'oku', '--girdi', girdi, '--cikti', cikti)
    check('(5) oku: --kucuk ölçüm --kucuk verilmeden okunmaz', r3.returncode != 0 and 'kucuk' in (r3.stdout + r3.stderr))
    r4 = kos('--asama', 'oku', '--girdi', girdi, '--cikti', cikti, '--kucuk')
    check('(5) oku --kucuk: okuma dosyası ve karar satırı', r4.returncode == 0 and 'karar (§24.64 F4)' in r4.stdout
          and os.path.exists(os.path.join(cikti, 'okuma_A0B0_T4.json')), r4.stderr[-300:])
    # özet denetimi: değiştirilmiş o6_degerC.py ile durur
    kopya = os.path.join(td, 'kod'); shutil.copytree(burada, kopya, ignore=shutil.ignore_patterns('__pycache__'))
    open(os.path.join(kopya, 'o6_degerC.py'), 'a').write('\n# değişti\n')
    r5 = kos('--asama', 'olc', '--girdi', girdi, '--cikti', os.path.join(td, 'c2'), '--kucuk', cwd=kopya)
    check('(5) özet tutmazsa durur', r5.returncode != 0 and 'DUR' in (r5.stdout + r5.stderr))

print(f'\n{sum(SONUC)}/{len(SONUC)} geçti')
sys.exit(0 if all(SONUC) else 1)
