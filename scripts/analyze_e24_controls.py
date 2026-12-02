"""
analyze_e24_controls.py -- W1 (non-circular budget closure) and W2 (equal-N control) for E24 (GPU-free)
=====================================================================================================
Design and acceptance criteria: raporlar/PIPELINE_SPEC.md par. 6b, "Adim 3' ve kontrol -- W1 / W2" (written
before these results were computed).

W1  Test normals of each (category, seed) cell are split at random into halves A and B (20 repetitions); rule R0.
    Bias estimated ONLY from A: b = mean FAR_A - 9.80 (dataset x detector level).
    predicted RMSE_B = sqrt(SD_Beta(5,46)^2 + mean binomial_B + b^2); observed RMSE_B on the B halves.
    ratio = observed / predicted, 95 % CI by cluster bootstrap over categories (KSDD2: over seeds), 2000 resamples.
    Accept 'closes'  <=>  CI contains 1 AND point estimate in [0.80, 1.25].
    Secondary (labelled post-hoc idea): category-level bias b_k from the A halves of category k.
W2  Equal total calibration size N=50: R0 (50 source) vs R2-equal (50-M random source + M field) vs R2 (50 + M).

  python scripts/analyze_e24_controls.py
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_transfer_bias_e24 as e24  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
Q = 0.9
A_, B_ = 5, 46
MU_B = 100 * A_ / (A_ + B_)
SD_B = 100 * math.sqrt(A_ * B_ / ((A_ + B_) ** 2 * (A_ + B_ + 1)))
DATASETS = ["ksdd2", "visa", "mvtec", "mvtec_ad2_val"]
DETECTORS = ["gate", "anomalydino", "dinov3_hr"]


def pool_sel_for(ds):
    if ds.startswith("mvtec_ad2"):
        return lambda C: (C["y"] == 0) & (C["tags"] == "regular")
    return lambda C: C["y"] == 0


def w1(ds, det, n_rep=20, n_boot=2000, seed=7):
    cells = e24.load(ds); sel = pool_sel_for(ds); rng = np.random.default_rng(seed)
    rows = []   # (cat, seed, rep, farA, farB, nB)
    for (cat, s), C in cells.items():
        if det not in C["det"]:
            continue
        te, cal = C["det"][det]; pool = np.where(sel(C))[0]
        if len(pool) < 6:
            continue
        tau = e24.conformal(cal, Q)
        for r in range(n_rep):
            perm = rng.permutation(pool); h = len(pool) // 2
            A, B = perm[:h], perm[h:]
            rows.append((cat, s, r, float((te[A] > tau).mean() * 100), float((te[B] > tau).mean() * 100), len(B)))
    cats = np.array([x[0] for x in rows]); seeds = np.array([x[1] for x in rows])
    farA = np.array([x[3] for x in rows]); farB = np.array([x[4] for x in rows]); nB = np.array([x[5] for x in rows])

    def ratios(idx):
        fa, fb, nb, ct = farA[idx], farB[idx], nB[idx], cats[idx]
        obs = math.sqrt(np.mean((fb - MU_B) ** 2))
        binom = np.mean(fb / 100 * (1 - fb / 100) / nb) * 1e4
        b = fa.mean() - MU_B
        pred_global = math.sqrt(SD_B ** 2 + binom + b ** 2)
        # secondary: category-level bias (post-hoc idea)
        mse_cat, w = 0.0, 0
        for c in np.unique(ct):
            m = ct == c
            bk = fa[m].mean() - MU_B
            mse_cat += m.sum() * (SD_B ** 2 + np.mean(fb[m] / 100 * (1 - fb[m] / 100) / nb[m]) * 1e4 + bk ** 2)
            w += m.sum()
        pred_cat = math.sqrt(mse_cat / w)
        return obs / pred_global, obs / pred_cat, obs, pred_global, pred_cat, b

    all_idx = np.arange(len(rows))
    r_g, r_c, obs, pg, pc, b = ratios(all_idx)
    unit = cats if len(np.unique(cats)) > 1 else seeds.astype(str)
    units = np.unique(unit); groups = {u: np.where(unit == u)[0] for u in units}
    bg, bc = [], []
    for _ in range(n_boot):
        pick = rng.choice(units, len(units))
        idx = np.concatenate([groups[u] for u in pick])
        x = ratios(idx); bg.append(x[0]); bc.append(x[1])
    ci_g = [float(np.percentile(bg, 2.5)), float(np.percentile(bg, 97.5))]
    ci_c = [float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))]
    closes = (ci_g[0] <= 1 <= ci_g[1]) and (0.80 <= r_g <= 1.25)
    closes_c = (ci_c[0] <= 1 <= ci_c[1]) and (0.80 <= r_c <= 1.25)
    return {"obs_rmse_B": obs, "pred_rmse_global": pg, "pred_rmse_category": pc, "bias_from_A": float(b),
            "ratio_global": r_g, "ci_global": ci_g, "closes_global": bool(closes),
            "ratio_category_posthoc": r_c, "ci_category_posthoc": ci_c, "closes_category_posthoc": bool(closes_c),
            "cluster_unit": "category" if len(np.unique(cats)) > 1 else "seed", "n_lines": len(rows)}


def w2(ds, det, Ms=(5, 10, 20, 30), n_split=20, seed=11):
    cells = e24.load(ds); sel = pool_sel_for(ds); rng = np.random.default_rng(seed)
    out = {}
    for M in Ms:
        rec = {"R0": [], "R2_equal": [], "R2": []}
        for (cat, s), C in cells.items():
            if det not in C["det"]:
                continue
            te, cal = C["det"][det]; pool = np.where(sel(C))[0]
            if len(pool) - M < e24.MIN_E or M >= len(cal):
                continue
            for _ in range(n_split):
                perm = rng.permutation(pool); V, E = perm[:M], perm[M:]
                sub = rng.choice(len(cal), len(cal) - M, replace=False)
                th = {"R0": e24.conformal(cal, Q),
                      "R2_equal": e24.conformal(np.concatenate([cal[sub], te[V]]), Q),
                      "R2": e24.conformal(np.concatenate([cal, te[V]]), Q)}
                for r, t in th.items():
                    rec[r].append(float((te[E] > t).mean() * 100))
        out[M] = {r: {"far_mean": float(np.mean(v)), "rmse": float(np.sqrt(np.mean((np.array(v) - MU_B) ** 2))), "n": len(v)}
                  for r, v in rec.items() if v}
    return out


if __name__ == "__main__":
    res = {"w1": {}, "w2": {}}
    print(f"Target {MU_B:.2f} %, SD_Beta {SD_B:.2f} pp\n== W1 (non-circular closure; accept: CI contains 1 and ratio in [0.80, 1.25])")
    for ds in DATASETS:
        for det in DETECTORS:
            r = w1(ds, det); res["w1"][f"{ds}/{det}"] = r
            print(f"  {ds:<14}{det:<12} bias(A) {r['bias_from_A']:+5.2f} | obs {r['obs_rmse_B']:5.2f} pred {r['pred_rmse_global']:5.2f} "
                  f"ratio {r['ratio_global']:.2f} [{r['ci_global'][0]:.2f}, {r['ci_global'][1]:.2f}] closes={r['closes_global']} "
                  f"| cat-level(post-hoc) {r['ratio_category_posthoc']:.2f} [{r['ci_category_posthoc'][0]:.2f}, {r['ci_category_posthoc'][1]:.2f}] closes={r['closes_category_posthoc']}")
    print("\n== W2 (equal N=50: R0 vs R2_equal; R2 = 50+M for reference) -- mean FAR / RMSE")
    for ds in DATASETS:
        for det in DETECTORS:
            r = w2(ds, det); res["w2"][f"{ds}/{det}"] = r
            line = "  ".join(f"M={M}: " + " ".join(f"{k} {v['far_mean']:.1f}/{v['rmse']:.1f}" for k, v in row.items()) for M, row in r.items())
            print(f"  {ds:<14}{det:<12} {line}")
    out = os.path.join(HERE, "experiments", "transfer_bias_e24", "e24_controls_w1_w2.json")
    json.dump(res, open(out, "w"), indent=2); print("\nsaved", os.path.relpath(out, HERE))
