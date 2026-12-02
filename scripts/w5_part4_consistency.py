# w5_part4_consistency.py -- W5 part 4: predicted share of installations with FAR > 15 % (Beta prediction + binomial test-set noise, i.e. beta-binomial, no transfer bias) vs observed share at R0. Descriptive. Run: python scripts/w5_part4_consistency.py
import sys, math, numpy as np
sys.path.insert(0,'.')
import analyze_transfer_bias_e24 as e24, w5_numbers as w
from math import lgamma, exp
def lbeta(a,b): return lgamma(a)+lgamma(b)-lgamma(a+b)
def bb_sf(n,a,b,thr):  # P(X/n > thr), X~BetaBin(n,a,b)
    s=0.0
    for x in range(n+1):
        if x/n>thr: s+=exp(lgamma(n+1)-lgamma(x+1)-lgamma(n-x+1)+lbeta(x+a,n-x+b)-lbeta(a,b))
    return s
for ds in ("visa","mvtec","ksdd2"):
    cells=e24.load(ds); w.add_gate_disjoint(cells,ds); w.add_g3(cells,ds)
    for det in ("gate_dj","dinov3_hr","anomalydino","padim"):
        pred=[];obs=[]
        for C in cells.values():
            if det not in C["det"]: continue
            te,cal=C["det"][det]; n0=int((C["y"]==0).sum()); a,b=w.beta_params(len(cal))
            pred.append(bb_sf(n0,a,b,0.15)); obs.append(float((te[C["y"]==0]>e24.conformal(cal,0.9)).mean()>0.15))
        if pred: print(f"{ds:6s} {det:12s} predicted share FAR>15% (no bias, incl. test-set noise) {100*np.mean(pred):5.1f}%   observed R0 {100*np.mean(obs):5.1f}%")
