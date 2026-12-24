# 03 Adım 7A, 4. adım: df ve rekabet tablosu (betimsel; A0B0). Defterin özet hücresindeki alanlar.
import json, glob, os, sys
K = sys.argv[1]
def lam(f): return float(os.path.basename(f).split('_lam')[1][:-5])
print('λ | yaşanabilir | ΔF [GA90] | ΔF_özgün [GA90] | M_zaman | M_zamanE | bellekli kaynak | özgün kaynak | G_bellekli ort | G_belleksiz ort')
for f in sorted(glob.glob(K + '/df_*.json'), key=lam):
    d = json.load(open(f)); m = lambda x: sum(x)/len(x)
    print(f"{lam(f):g} | {d['yasanabilir']} | {d['dF']:.4f} [{d['dF_GA90'][0]:.4f}; {d['dF_GA90'][1]:.4f}] | {d['dF_ozgun']:.4f} [{d['dF_ozgun_GA90'][0]:.4f}; {d['dF_ozgun_GA90'][1]:.4f}] | "
          f"{d['M_zaman']:.4f} | {d['M_zamanE']:.4f} | {d['kaynak_bellekli']} | {d['kaynak_ozgun_bellekli']} | {m(d['G_bellekli']):.5f} | {m(d['G_belleksiz']):.5f}")
print()
print('λ | r ort | r tükenme öncesi ort | kendisiyle r ort | tohum r (777,778,779) | tükenme')
for f in sorted(glob.glob(K + '/rekabet_*.json'), key=lam):
    r = json.load(open(f)); b = r['bellekli_belleksiz']; k = r['denetim_kendisiyle']
    print(f"{lam(f):g} | {b['r_ortalama']:.4f} | {b['r_tukenme_oncesi_ortalama']:.4f} | {k['r_ortalama']:.4f} | "
          f"{[round(t['r_1000adim'],4) for t in b['tohumlar']]} | {[t['tukenme'] for t in b['tohumlar']]}")
