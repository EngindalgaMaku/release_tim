"""
analyze_e24_budget.py -- E24 step 3: does the FAR uncertainty budget close? (GPU-free)
=====================================================================================
For every simulated production line (cell x random split, as in analyze_transfer_bias_e24.py) the realised FAR on
the evaluation normals E is compared with the budget
    predicted MSE = Var_Beta(N_eff, k)  +  E[FAR(1-FAR)] / n_E  +  bias^2
      Var_Beta : finite-sample (order-statistic) term of the conformal threshold, N_eff = N (R0) or N + M (R2)
      binomial : finite number of evaluation normals n_E
      bias     : mean realised FAR - conformal expectation (the transfer bias left after the rule)
and the observed RMSE against the conformal expectation. Budget 'closes' when sqrt(predicted MSE) ~ observed RMSE.
Rules R0 (no correction) and R2 (pooled conformal); R1/R3 have no analytic finite-sample term here.

  python scripts/analyze_e24_budget.py
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_transfer_bias_e24 as e24  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def beta_far(n, q):
    k = int(math.ceil((n + 1) * q - 1e-9)); a, b = n - k + 1, k
    m = a / (a + b); v = a * b / ((a + b) ** 2 * (a + b + 1))
    return 100 * m, 100 * math.sqrt(v)


def run(ds, det, Ms, n_split=20, q=0.9, seed=2024):
    cells = e24.load(ds)
    ad2 = ds.startswith("mvtec_ad2")
    pool_sel = (lambda C: (C["y"] == 0) & (C["tags"] == "regular")) if ad2 else (lambda C: C["y"] == 0)
    rng = np.random.default_rng(seed)
    out = {}
    for M in Ms:
        rec = {"R0": [], "R2": []}
        for (cat, s), C in cells.items():
            if det not in C["det"]:
                continue
            te, cal = C["det"][det]; pool = np.where(pool_sel(C))[0]
            if len(pool) - M < e24.MIN_E:
                continue
            for _ in range(n_split if M > 0 else 1):
                perm = rng.permutation(pool); V, E = perm[:M], perm[M:]
                th = e24.thresholds(cal, te[V], q)
                for r, neff in (("R0", len(cal)), ("R2", len(cal) + M)):
                    far = float((te[E] > th[r]).mean() * 100)
                    rec[r].append((far, len(E), neff))
        out[M] = {}
        for r, L in rec.items():
            if not L:
                continue
            far = np.array([x[0] for x in L]); nE = np.array([x[1] for x in L]); neff = L[0][2]
            mu_b, sd_b = beta_far(neff, q)
            bias = far.mean() - mu_b
            binom = np.mean(far / 100 * (1 - far / 100) / nE) * 1e4
            pred = math.sqrt(sd_b ** 2 + binom + bias ** 2)
            obs = float(np.sqrt(np.mean((far - mu_b) ** 2)))
            out[M][r] = {"expected_far": mu_b, "u_typeB": sd_b, "u_binom": math.sqrt(binom), "bias": float(bias),
                         "pred_rmse": pred, "obs_rmse": obs, "ratio_obs_pred": obs / pred, "n_lines": len(L)}
    return out


if __name__ == "__main__":
    res = {}
    for ds in ["ksdd2", "visa", "mvtec", "mvtec_ad2_val"]:
        for det in ["gate", "anomalydino", "dinov3_hr"]:
            r = run(ds, det, [0, 10, 30] if ds != "mvtec" else [0, 10])
            res[f"{ds}/{det}"] = r
            for M, row in r.items():
                for rule, v in row.items():
                    if M == 0 and rule == "R2":
                        continue
                    print(f"{ds:<14}{det:<12} M={M:<3}{rule}  E[FAR] {v['expected_far']:5.2f} | uB {v['u_typeB']:4.2f}  ubin {v['u_binom']:4.2f}  "
                          f"bias {v['bias']:+5.2f} | pred {v['pred_rmse']:5.2f}  obs {v['obs_rmse']:5.2f}  ratio {v['ratio_obs_pred']:.2f}")
    out = os.path.join(HERE, "experiments", "transfer_bias_e24", "e24_budget.json")
    json.dump(res, open(out, "w"), indent=2); print("saved", os.path.relpath(out, HERE))
