import numpy as np
# B: c numaraları
for K,ad in [(1e6/447,'öneri'),(1.1e6/447,'1,1M'),(1000,'K=1000')]:
    c_lin=3*0.5+3*0.05*np.sqrt(K); c_q=3*np.sqrt(0.25+0.0025*K)
    print(f'{ad}: K={K:.0f} c_dogrusal={c_lin:.2f} c_karesel={c_q:.2f}')
N=500; print('yönlü, en iyi mutant/kuşak ~ mut_sd*sqrt(2lnN)=',0.05*np.sqrt(2*np.log(N)),' x K=',0.05*np.sqrt(2*np.log(N))*1e6/447)
# C: iki havuz süreci
rng=np.random.default_rng(1)
def kos(kap,tau,u,T=200000):
    a=b=0.0; hs=[]
    for t in range(T):
        a=a-rng.binomial(int(a),tau)+rng.poisson(kap*tau*max(u,0))
        b=b-rng.binomial(int(b),tau)+rng.poisson(kap*tau*max(-u,0))
        if t>2000: hs.append((a-b)/kap)
    hs=np.array(hs); return hs.mean(),hs.std()
for lam in [1/1024,1/256,1,4]:
    kap=lam/0.01
    for tau in [0.5,0.05]:
        m,s=kos(kap,tau,0.5,60000)
        print(f'lam={lam:g} kap={kap:.3g} tau={tau}: ort={m:.3f} sd={s:.3f} beklenen sd={np.sqrt(0.5/kap):.3f}; bir molekül={1/kap:.2f}; P(h=0)={np.exp(-0.5*kap):.3f}')
# (b) sabit κ_h=100 karşılaştırma: λ'dan bağımsız
print('(b) sabit kap=100: sd(|h|=0.5)=',np.sqrt(0.5/100))
# C: tam sürüşte (tanh = 1) bir adımda en az bir molekül üretilme olasılığı, (a) κ_h = λ/sd²
for lam in [1/1024,1/256,1/64,1/16,1/4,1,4]:
    kap=lam/0.01
    print(f'lam={lam:g}: tau=0.5 -> {1-np.exp(-kap*0.5):.3f}; tau=0.05 -> {1-np.exp(-kap*0.05):.4f}; P(h=0 | |tanh|=1, durağan)={np.exp(-kap):.3f}')
