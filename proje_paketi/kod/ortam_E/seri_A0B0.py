# Veri sonrası, betimsel (24 Aralık değil: 4 Aralık 2026). Rekabet serilerinde bellekli (A, +1) payının zamanla seyri.
# doyum: toplam N'nin ilk kez, son yarıdaki medyanın %90'ına ulaştığı an. Eğim: ln(nA/nB) (0,5 düzeltmeli), 1000 adım başına,
# [0, doyum] ve [doyum, ilk tükenme ya da son] aralıklarında uçtan uca. Yalnızca okur.
import json, glob, os, sys, math
K = sys.argv[1]
def lam(f): return float(os.path.basename(f).split('_lam')[1][:-5])
def lr(a, b): return math.log(max(a, .5) / max(b, .5))
def ozet(s):
    t = [x[0] for x in s]; A = [x[1] for x in s]; B = [x[2] for x in s]; N = [a + b for a, b in zip(A, B)]
    son = sorted(N[len(N)//2:]); med = son[len(son)//2]
    i_d = next(i for i, n in enumerate(N) if n >= 0.9 * med)
    i_t = next((i for i in range(len(s)) if min(A[i], B[i]) == 0), len(s) - 1)
    pay = lambda i: A[i] / N[i] if N[i] else float('nan')
    i_max = max(range(i_t + 1), key=pay)
    def egim(i, j): return 1000 * (lr(A[j], B[j]) - lr(A[i], B[i])) / (t[j] - t[i]) if t[j] > t[i] else float('nan')
    on = egim(0, i_d); sonra = egim(i_d, max(i_t, i_d))
    def at(T): i = min(range(len(t)), key=lambda k: abs(t[k] - T)); return round(pay(i), 2)
    return dict(N0=N[0], Nson=med, t_doyum=t[i_d], pay_doyum=round(pay(i_d), 2), t_tukenme=t[i_t] if min(A[i_t], B[i_t]) == 0 else None,
                pay_max=round(pay(i_max), 2), t_pay_max=t[i_max], egim_once=round(on, 3), egim_sonra=round(sonra, 3),
                pay_t=[at(x) for x in (100, 300, 500, 1000, 2000, 5000)])
print('λ | tohum | N0→N_denge | t_doyum | pay@doyum | pay en yüksek (t) | eğim doyum öncesi | eğim doyum sonrası | t_tükenme | pay @100,300,500,1000,2000,5000')
for f in sorted(glob.glob(K + '/rekabet_*.json'), key=lam):
    r = json.load(open(f))
    for tur in ('bellekli_belleksiz', 'denetim_kendisiyle'):
        for x in r[tur]['tohumlar']:
            o = ozet(x['seri'])
            et = '' if tur == 'bellekli_belleksiz' else ' (kendisiyle)'
            print(f"{lam(f):g}{et} | {x['tohum']} | {o['N0']}→{o['Nson']} | {o['t_doyum']} | {o['pay_doyum']} | {o['pay_max']} ({o['t_pay_max']}) | "
                  f"{o['egim_once']} | {o['egim_sonra']} | {o['t_tukenme']} | {o['pay_t']}")
