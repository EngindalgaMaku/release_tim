"""AR(1) dependence in the verification stream only (post-hoc; Table S1h(B)).

Calibration scores are i.i.d. N(0,1) (laboratory calibration); the M_ver = 150
verification scores form a stationary Gaussian AR(1) stream. 200,000 stations per
rho. Prints R_C, non-conforming share among accepted stations, acceptance rate and
R_P (%). Requires numpy and scipy.
"""
import numpy as np
from scipy.signal import lfilter
from scipy.stats import norm
rng=np.random.default_rng(7)
N=50;r=46;L=0.15;M=150;KA=17;S=200000
for rho in [0,0.1,0.2,0.3,0.6,0.9]:
    cal=np.sort(rng.standard_normal((S,N)),1); tau=cal[:,r-1]; Y=norm.sf(tau)
    e=rng.standard_normal((S,M))*np.sqrt(1-rho**2)
    x=lfilter([1],[1,-rho],e,axis=1)+np.outer(rng.standard_normal(S),rho**np.arange(1,M+1))
    K=(x>tau[:,None]).sum(1); acc=K<=KA
    print(rho,'RC',round(((Y>L)&acc).mean()*100,2),'RCcond',round(((Y>L)&acc).sum()/acc.sum()*100,2),'Pacc',round(acc.mean()*100,1),'RP',round(((Y<=L)&~acc).mean()*100,2))
