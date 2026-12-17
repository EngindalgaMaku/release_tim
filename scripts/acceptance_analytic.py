"""Analytical extensions of the station acceptance rule (post-hoc; Tables S1f and S1g).

Table S1f: operating characteristic P(accept | Y) of the rule K <= K_A (N_cal = 50, q = 0.90,
L = 15%, delta_A = 0.05) at M_ver = 30, 100, 150 and 400, and acceptance and the non-conforming
share among accepted stations when the field FAR mean is shifted by Delta = 0, +2, +4, +6 pp
(Beta law with the laboratory concentration a + b = 51; K_A is not changed).
Table S1g: the same rule at q = 0.99 and L = 2% for N_cal = 100 and 300.
No benchmark data are used. Requires numpy and scipy; reuses run_acceptance_rule.py.
"""
import os
import sys

import numpy as np
from scipy.stats import beta, binom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_acceptance_rule import beta_params, beta_ppf, rule  # noqa: E402


def table_s1f():
    L = 0.15
    a0, b0 = beta_params(50, 0.90)
    print(f"Table S1f  (lab law Beta({a0}, {b0}))")
    Ms = (30, 100, 150, 400)
    KA = {M: rule(M, a0, b0)["K_A"] for M in Ms}
    print("M_ver      " + "".join(f"{M:>16d}" for M in Ms))
    print("K_A        " + "".join(f"{KA[M]:>16d}" for M in Ms))
    print("(a) P(accept | Y) in %")
    for Y in (0.05, 0.10, 0.125, 0.15, 0.175, 0.20):
        print(f"Y = {100*Y:5.1f}%  " + "".join(f"{100*binom.cdf(KA[M], M, Y):>16.1f}" for M in Ms))
    print("(b) field mean shifted by Delta: acceptance % / non-conforming among accepted %")
    y = np.linspace(1e-6, 1 - 1e-6, 200001)
    for D in (0.0, 0.02, 0.04, 0.06):
        m = a0 / (a0 + b0) + D
        a, b = m * 51, (1 - m) * 51
        w = beta.pdf(y, a, b); w /= w.sum()
        cells = []
        for M in Ms:
            pacc = binom.cdf(KA[M], M, y)
            PA = (w * pacc).sum(); RC = (w * pacc * (y > L)).sum()
            cells.append(f"{100*PA:.1f} / {100*RC/PA:.2f}")
        print(f"Delta = +{100*D:.0f} pp ({100*beta.sf(L, a, b):.1f}% > L)  " + "".join(f"{c:>16s}" for c in cells))


def table_s1g():
    L, q = 0.02, 0.99
    print("\nTable S1g  (q = 0.99, L = 2%, delta_A = 0.05)")
    print("N_cal  M_ver  K_A  A_L%   w_pp  P(acc)%  R_C%   R_P%   post95 at K=0.01M (%)")
    for N in (100, 300):
        a, b = beta_params(N, q)
        for M in (150, 400, 1000, 2000):
            r = rule(M, a, b, L=L)
            K0 = int(round(0.01 * M))
            lo, hi = beta_ppf(0.025, a + K0, b + M - K0), beta_ppf(0.975, a + K0, b + M - K0)
            print(f"{N:5d} {M:6d} {r['K_A']:4d} {100*r['A_L']:5.2f} {r['guard_band_pp']:6.2f} {100*r['P_accept']:7.1f}"
                  f" {100*r['R_C_global']:6.2f} {100*r['R_P_global']:6.2f}   [{100*lo:.2f}, {100*hi:.2f}]")


if __name__ == "__main__":
    table_s1f()
    table_s1g()
