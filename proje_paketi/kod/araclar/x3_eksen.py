"""Kademe 1: X3'ün koşuları uykulu-kalabalık-yavaş ile uyanık-hızlı uç arasında mı yayılıyor? (§24.112 Ek 2 tablosu, §24.118 F). Sürüm 1, 24 Aralık 2026.
Yardımcı, betimsel, veri sonrası; karar ya da ölçüt üretmez. HESAPTAN ÖNCE YAZILAN TANIM VE OKUMA:
  Ölçüler (yorum_k1_ozet.oku): uyku (son kayıt), N ve dogum (son 100 kayıt; dogum = birey başına doğum hızı). Üç koşul, 30'ar koşu.
  İddia: uyku-N artı, uyku-dogum eksi, N-dogum eksi (Spearman, iki yönlü p, düzeltmesiz).
  Aritmetik uyarısı: dogum'un paydasında N var; N-dogum ilişkisi kısmen aritmetik. Yanına uyku-toplam doğum (dogum x N) yazılır.
  X3'te üçünün de işareti tutar ve p < 0,05 -> "eksen var (betimsel)"; biri tutmazsa -> "tek eksen gösterilemedi". Eksik/sonlu olmayan değer DUR.
  X3'e özgü mü: aynı üç ilişki X1 ve X2'de; orada da üçü tutarsa "X3'e özgü değil".
  Yayılım: her ölçünün çeyrekler arası farkı / medyanı, üç koşul. Eksen ile K: sıra ortalaması (uyku, N, -dogum) ile kazanç, Spearman.
python3 x3_eksen.py --klasor <sonuclar3b> --cikti x3_eksen.json"""
import argparse, json
import numpy as np
from scipy import stats
from yorum_k1_ozet import oku
def ilis(a, b):
    r, p = stats.spearmanr(a, b); return dict(rho=round(float(r), 3), p=float(p))
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--klasor'); ap.add_argument('--cikti'); a = ap.parse_args(); R = {}
    for x, c in (('X1', '0'), ('X2', 'I'), ('X3', 'S')):
        L = oku(a.klasor, c); v = {k: np.array([r[k] for r in L], float) for k in ('uyku', 'N', 'dogum', 'kazanc')}
        if any(len(q) != 30 or not np.isfinite(q).all() for q in v.values()): raise SystemExit(f'DUR: {x}')
        uc = {'uyku-N': (ilis(v['uyku'], v['N']), 1), 'uyku-dogum': (ilis(v['uyku'], v['dogum']), -1), 'N-dogum': (ilis(v['N'], v['dogum']), -1)}
        s = lambda q: stats.rankdata(q); ek = s(v['uyku']) + s(v['N']) - s(v['dogum'])
        R[x] = dict(uc={k: q for k, (q, _) in uc.items()}, eksen=all(q['rho'] * i > 0 and q['p'] < .05 for q, i in uc.values()),
                    uyku_toplam_dogum=ilis(v['uyku'], v['dogum'] * v['N']), eksen_K=ilis(ek, v['kazanc']),
                    betim={k: [float(f'{t:.4g}') for t in np.percentile(v[k], [50, 25, 75, 0, 100])] for k in v},
                    goreli_yayilim={k: round(float(np.subtract(*np.percentile(v[k], [75, 25])) / np.median(v[k])), 3) for k in v if np.median(v[k])})
    json.dump(R, open(a.cikti, 'w'), ensure_ascii=False, indent=1)
    for x in R: print(x, json.dumps(R[x], ensure_ascii=False))
