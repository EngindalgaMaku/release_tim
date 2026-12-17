"""AR(1) dependence sensitivity (post-hoc; Measurement manuscript Tables S1h(A) and S4i).

Scores are a stationary Gaussian AR(1) stream with N(0,1) marginals and lag-one
correlation rho. Part (a)+(b): calibration (N_cal = 50, q = 0.90) and verification
(M_ver = 150, K_A = 17, L = 15%) are taken from one contiguous stream; 200,000
stations per rho. Part (c): nominal D2 chart (W = 50, n_I = 500, alpha_w = 0.01,
limits not retuned) with station FAR Y ~ Beta(5, 46); ANOS0 = W / p_hat from
4,000 Phase II windows per station.

The published rows were produced in two runs: rho in {0, 0.3, 0.6, 0.9} with
1,500 stations in part (c), and rho in {0.1, 0.2} with 800 stations in part (c).
Re-running reproduces them up to Monte Carlo error, e.g.
    python ar1_sensitivity.py --rhos 0 0.3 0.6 0.9
    python ar1_sensitivity.py --rhos 0.1 0.2 --stations-c 800
Requires numpy and scipy.
"""
import argparse
import numpy as np
from scipy.signal import lfilter
from scipy.stats import norm, betabinom
rng=np.random.default_rng(20261216)
N=50; q=0.9; r=int(np.ceil((N+1)*q)); L=0.15; M=150; KA=17
W=50; nI=500; aw=0.01
_ap=argparse.ArgumentParser()
_ap.add_argument('--rhos',type=float,nargs='+',default=[0.0,0.3,0.6,0.9])
_ap.add_argument('--stations-ab',type=int,default=200000)
_ap.add_argument('--stations-c',type=int,default=1500)
_args=_ap.parse_args()
RHOS=_args.rhos
def ar1(n,rho,size):
    e=rng.standard_normal((size,n))*np.sqrt(1-rho**2)
    x=lfilter([1],[1,-rho],e,axis=1)
    x[:,0]=e[:,0]/np.sqrt(1-rho**2) if rho>0 else e[:,0]
    # restart properly: stationary start
    if rho>0:
        z0=rng.standard_normal(size)
        x=lfilter([1],[1,-rho],np.concatenate([z0[:,None]*np.sqrt(1-rho**2)/np.sqrt(1-rho**2)*0+0,e],1),axis=1)[:,1:]
        # simpler exact: x_t = rho^t z0 + filtered e
        x=x+np.outer(z0,rho**np.arange(1,n+1))
    return x
res={}
S=_args.stations_ab
for rho in RHOS:
    # (a)+(b): calibration N then verification M from same stream (contiguous)
    x=ar1(N+M,rho,S)
    cal=np.sort(x[:,:N],1); tau=cal[:,r-1]
    Y=norm.sf(tau)
    ver=x[:,N:]; K=(ver>tau[:,None]).sum(1)
    lo,hi=0.033,0.192
    acc=K<=KA
    res[rho]=dict(PexL=(Y>L).mean(), cov=((Y>=lo)&(Y<=hi)).mean(), sdY=Y.std(),
        RC=((Y>L)&acc).mean(), Pacc=acc.mean(), RCcond=((Y>L)&acc).sum()/acc.sum(),
        sdK=K.std())
# (c) D2 nominal, stations Y~Beta(5,46) (iid calibration), stream AR(1)
def limits(KI):
    a=0.5+KI; b=0.5+nI-KI; k=np.arange(W+1)
    cdf=betabinom.cdf(k,W,a,b); sf=1-cdf
    U=k[np.argmax(sf<=aw/2)]
    # P(K<l)=cdf(l-1)<=aw/2, max l
    ok=np.concatenate([[0.0],cdf[:-1]])<=aw/2
    Lc=k[ok].max()
    return Lc,U
ST=_args.stations_c; NW=4000  # windows per station for ANOS0 estimate
for rho in RHOS:
    Ys=rng.beta(5,46,ST); short=[]; anos=[]
    for y in Ys:
        t=norm.isf(y)
        x=ar1(nI+NW*W,rho,1)[0]
        al=x>t
        KI=al[:nI].sum(); Lc,U=limits(KI)
        Kt=al[nI:].reshape(NW,W).sum(1)
        sig=(Kt>U)|(Kt<Lc)
        p=max(sig.mean(),0.5/NW)
        a0=W/p; anos.append(a0); short.append(a0<2500)
    res[rho].update(short=np.mean(short), medANOS0=np.median(anos))
for rho,d in res.items():
    print(rho, {k:round(float(v),4) for k,v in d.items()})
