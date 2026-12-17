"""Prior sensitivity of the station acceptance rule (post-hoc; Table S1i).

Compares K_A and the risks for the laboratory prior Beta(5, 46), the Jeffreys
prior Beta(0.5, 0.5), a flat prior Beta(1, 1) and a one-sided 95% Clopper-Pearson
plan, at M_ver = 30, 100, 150 and 400, with no bias and with +4 and +6 pp transfer
bias of the station-FAR mean (concentration a + b = 51). Each output row lists K_A
and, per bias, acceptance rate, R_C, R_P and the non-conforming share among
accepted stations (%). Requires numpy and scipy.
"""
import numpy as np
from scipy.stats import beta, betabinom, binom
L=0.15; d=0.05; a0,b0=5,46
def KA_post(M,a,b):
    ks=[K for K in range(M+1) if beta.sf(L,a+K,b+M-K)<=d]; return max(ks) if ks else -1
def KA_cp(M):
    # one-sided 95% Clopper-Pearson upper bound <= L
    ks=[K for K in range(M+1) if (1.0 if K==M else beta.ppf(1-d,K+1,M-K))<=L]; return max(ks) if ks else -1
def risks(M,KA,a,b):
    # stations from Beta(a,b) truth; integrate numerically
    y=np.linspace(1e-6,1-1e-6,200001); w=beta.pdf(y,a,b); w/=w.sum()
    pacc=binom.cdf(KA,M,y) if KA>=0 else np.zeros_like(y)
    RC=(w*pacc*(y>L)).sum(); RP=(w*(1-pacc)*(y<=L)).sum(); PA=(w*pacc).sum()
    return PA*100,RC*100,RP*100,RC/PA*100 if PA>0 else float('nan')
rules={'Lab Beta(5,46)':lambda M:KA_post(M,a0,b0),'Jeffreys':lambda M:KA_post(M,.5,.5),'Flat Beta(1,1)':lambda M:KA_post(M,1,1),'Clopper-Pearson':KA_cp}
for M in [30,100,150,400]:
    for name,f in rules.items():
        KA=f(M); out=[KA]
        for D in [0,0.04,0.06]:
            m=a0/(a0+b0)+D; a=m*51; b=(1-m)*51
            out+= [round(v,2) for v in risks(M,KA,a,b)]
        print(M,name,out)
