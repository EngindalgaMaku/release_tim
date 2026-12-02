"""
run_acceptance_rule.py -- Station acceptance rule on the verification measurement (JCGM 106 style).
PIPELINE_SPEC 6l. Part A is analytic (no data). Part B applies the rule to the Table III installations and is run
only after the 6l registration commit:  python scripts/run_acceptance_rule.py --part A|B|AB

Model
  Measurand Y = station FAR. Prior (state of knowledge before verification, exchangeable case): Y ~ Beta(a, b),
  (a, b) = (N + 1 - r, r), r = ceil((N + 1) q), q = 0.90.
  Verification: K alarms among M verified normal parts, K | Y ~ Binomial(M, Y).
  Posterior: Y | K ~ Beta(a + K, b + M - K)  -> station-specific 95 % interval (equal-tailed).
  Specification: Y <= L (L = 0.15).
  Specific consumer's risk for result K: R*(K) = P(Y > L | K).
  Acceptance rule: accept iff K <= K_A, K_A = max{K : R*(K) <= delta}; acceptance limit A_L = K_A / M,
  guard band w = L - A_L (delta = 0.05).
  Global risks (JCGM 106 Sec. 9, prior x measurement model):
    consumer's R_C = P(Y > L, accept) = sum_{K <= K_A} BB(K) R*(K)
    producer's R_P = P(Y <= L, reject) = sum_{K > K_A} BB(K) (1 - R*(K))
  BB = Beta-Binomial(M, a, b) predictive distribution of K.
Part B (Table III installations, R0 threshold): for every (category, seed) cell, K = alarms on the cell's test normals,
  M = number of test normals, (a, b) from the cell's calibration size; record accept/reject. Compare the observed
  acceptance rate with the predicted rate mean_cells P_BB(K <= K_A); difference with 95 % CI by category-cluster
  bootstrap (KSDD2: seed), 2000 resamples. Also the median width of the posterior 95 % interval.
Output: scripts/experiments/w5/acceptance_rule.json
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "experiments", "w5", "acceptance_rule.json")
Q, L, DELTA = 0.90, 0.15, 0.05
MS = (30, 50, 100, 150, 200, 400)
NCALS = (30, 50, 100)


def beta_params(n, q=Q):
    k = min(n, int(math.ceil((n + 1) * q - 1e-9)))
    return n - k + 1, k


def beta_sf(x, a, b):
    """P(Beta(a, b) > x) for integer a, b >= 1, via P(Bin(a + b - 1, x) <= a - 1); log-space for stability."""
    n = a + b - 1
    if x <= 0:
        return 1.0
    if x >= 1:
        return 0.0
    lx, l1x = math.log(x), math.log1p(-x)
    terms = [math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * lx + (n - j) * l1x for j in range(a)]
    m = max(terms)
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms))


def beta_ppf(p, a, b):
    lo, hi = 0.0, 1.0
    for _ in range(70):
        mid = (lo + hi) / 2
        if 1 - beta_sf(mid, a, b) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def bb_pmf(M, a, b):
    lb = lambda x, y: math.lgamma(x) + math.lgamma(y) - math.lgamma(x + y)
    return np.array([math.exp(math.lgamma(M + 1) - math.lgamma(k + 1) - math.lgamma(M - k + 1)
                              + lb(k + a, M - k + b) - lb(a, b)) for k in range(M + 1)])


def rule(M, a, b, L=L, delta=DELTA):
    spec = np.array([beta_sf(L, a + k, b + M - k) for k in range(M + 1)])   # R*(K)
    ok = np.where(spec <= delta)[0]
    KA = int(ok.max()) if len(ok) else -1
    pmf = bb_pmf(M, a, b)
    acc = np.arange(M + 1) <= KA
    return {"M": M, "a": a, "b": b, "K_A": KA, "A_L": (KA / M) if KA >= 0 else None,
            "guard_band_pp": (100 * (L - KA / M)) if KA >= 0 else None,
            "P_accept": float(pmf[acc].sum()),
            "R_C_global": float((pmf * spec)[acc].sum()), "R_P_global": float((pmf * (1 - spec))[~acc].sum()),
            "prior_P_Y_gt_L": beta_sf(L, a, b), "spec_risk": spec, "pmf": pmf}


def part_a():
    rows = []
    for N in NCALS:
        a, b = beta_params(N)
        for M in MS:
            r = rule(M, a, b)
            K0 = int(round(0.10 * M))
            lo, hi = beta_ppf(0.025, a + K0, b + M - K0), beta_ppf(0.975, a + K0, b + M - K0)
            rows.append({k: v for k, v in r.items() if k not in ("spec_risk", "pmf")} |
                        {"N_cal": N, "posterior95_at_10pct_K": [100 * lo, 100 * hi]})
            print(f"N={N:3d} M={M:3d}  K_A={r['K_A']:3d}  A_L={100*(r['A_L'] or 0):5.1f}%  w={r['guard_band_pp'] or float('nan'):5.1f} pp"
                  f"  P(acc)={100*r['P_accept']:5.1f}%  R_C={100*r['R_C_global']:4.2f}%  R_P={100*r['R_P_global']:4.2f}%"
                  f"  post95(K=10%M)=[{100*lo:4.1f},{100*hi:4.1f}]%")
    return rows


def part_b():
    sys.path.insert(0, HERE)
    import analyze_transfer_bias_e24 as e24
    import w5_numbers as w5
    out = {}
    for ds in ("visa", "ksdd2", "mvtec"):
        cells = e24.load(ds)
        w5.add_gate_disjoint(cells, ds); w5.add_g3(cells, ds)
        for det in ("gate_dj", "dinov3_hr", "anomalydino", "padim", "patchcore"):
            per = {}
            widths = []
            cache = {}
            for (cat, seed), C in sorted(cells.items()):
                if det not in C["det"]:
                    continue
                te, cal = C["det"][det]
                nrm = C["y"] == 0
                M = int(nrm.sum())
                a, b = beta_params(len(cal))
                key = (M, a, b)
                if key not in cache:
                    r = rule(M, a, b)
                    cache[key] = (r["K_A"], r["P_accept"])
                KA, p_acc = cache[key]
                t0 = e24.conformal(cal, Q)
                K = int((te[nrm] > t0).sum())
                widths.append(100 * (beta_ppf(0.975, a + K, b + M - K) - beta_ppf(0.025, a + K, b + M - K)))
                unit = cat if ds != "ksdd2" else seed
                per.setdefault(unit, []).append((float(K <= KA), p_acc))
            if not per:
                continue
            obs_u = [np.mean([x[0] for x in v]) for v in per.values()]
            pred_u = [np.mean([x[1] for x in v]) for v in per.values()]
            diff_u = np.array(obs_u) - np.array(pred_u)
            rng = np.random.default_rng(5)
            boot = [diff_u[rng.integers(0, len(diff_u), len(diff_u))].mean() for _ in range(2000)]
            out[f"{ds}|{det}"] = {"n_units": len(per), "n_cells": int(sum(len(v) for v in per.values())),
                                  "accept_obs_pct": 100 * float(np.mean(obs_u)), "accept_pred_pct": 100 * float(np.mean(pred_u)),
                                  "diff_pp": 100 * float(diff_u.mean()), "diff_ci_pp": [100 * float(x) for x in np.percentile(boot, [2.5, 97.5])],
                                  "median_post95_width_pp": float(np.median(widths))}
            v = out[f"{ds}|{det}"]
            print(f"{ds:6s} {det:11s} accept obs {v['accept_obs_pct']:5.1f}%  pred {v['accept_pred_pct']:5.1f}%  "
                  f"diff {v['diff_pp']:+5.1f} [{v['diff_ci_pp'][0]:+5.1f},{v['diff_ci_pp'][1]:+5.1f}]  post95 width {v['median_post95_width_pp']:4.1f} pp")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="A", choices=["A", "B", "AB"])
    args = ap.parse_args()
    res = {"design": "PIPELINE_SPEC 6l", "L": L, "delta": DELTA, "q": Q}
    if os.path.exists(OUT):
        res.update({k: v for k, v in json.load(open(OUT)).items() if k in ("part_a", "part_b")})
    if "A" in args.part:
        res["part_a"] = part_a()
    if "B" in args.part:
        res["part_b"] = part_b()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1, default=float)
    print("->", OUT)


if __name__ == "__main__":
    main()
