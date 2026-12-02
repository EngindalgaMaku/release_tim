"""
analyze_g3_consistency.py -- pre-registered check (PIPELINE_SPEC 6g): does the Beta + test-set-noise prediction of
the share of installations with measured FAR > 15 % hold for PatchCore on VisA?
=================================================================================================================
Prediction per cell (no transfer bias): X ~ BetaBinomial(n0, a, b), a = N+1-k, b = k (N = calibration size, q = 0.9),
measured FAR = X / n0; predicted share = mean over cells of P(X / n0 > 0.15).
Observed share = mean over cells of 1[measured FAR (R0, conformal threshold) > 15 %].
Difference D = observed - predicted; 95 % CI by category-cluster bootstrap (KSDD2: seed bootstrap), 2000 resamples.
Primary (VisA): |D| <= 5 pp. Secondary (VisA): CI of D contains 0. KSDD2: descriptive only (20 installations).
MVTec: NOT part of this check (partial PatchCore MVTec numbers were seen before the pre-registration).

  python scripts/analyze_g3_consistency.py
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_transfer_bias_e24 as e24  # noqa: E402
import w5_numbers as w  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
LIMIT, MARGIN, NBOOT = 0.15, 5.0, 2000


def bb_sf(n, a, b, thr):
    lb = lambda x, y: math.lgamma(x) + math.lgamma(y) - math.lgamma(x + y)
    return sum(math.exp(math.lgamma(n + 1) - math.lgamma(x + 1) - math.lgamma(n - x + 1) + lb(x + a, n - x + b) - lb(a, b))
               for x in range(n + 1) if x / n > thr)


def check(ds, det="patchcore"):
    cells = e24.load(ds); w.add_g3(cells, ds)
    per = {}
    for (cat, seed), C in cells.items():
        if det not in C["det"]:
            continue
        te, cal = C["det"][det]
        y = C["y"]; n0 = int((y == 0).sum()); a, b = w.beta_params(len(cal))
        pred = bb_sf(n0, a, b, LIMIT)
        obs = float((te[y == 0] > e24.conformal(cal, 0.9)).mean() > LIMIT)
        per.setdefault(cat if ds != "ksdd2" else seed, []).append(obs - pred)
    units = list(per)
    if not units:
        return None
    unit_mean = np.array([np.mean(per[u]) for u in units]); n_cells = sum(len(v) for v in per.values())
    D = 100 * float(np.mean([x for v in per.values() for x in v]))
    rng = np.random.default_rng(7)
    boot = [100 * float(np.mean(np.concatenate([per[units[i]] for i in rng.integers(0, len(units), len(units))])))
            for _ in range(NBOOT)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"dataset": ds, "n_cells": n_cells, "D_pp": D, "ci95": [float(lo), float(hi)],
            "primary_abs_D_le_5pp": bool(abs(D) <= MARGIN), "secondary_ci_contains_0": bool(lo <= 0 <= hi)}


res = {ds: check(ds) for ds in ("visa", "ksdd2")}
for ds, r in res.items():
    if r:
        print(f"{ds:6s} PatchCore: D = observed - predicted = {r['D_pp']:+.2f} pp  CI [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]  "
              f"|D|<=5: {r['primary_abs_D_le_5pp']}  CI contains 0: {r['secondary_ci_contains_0']}  ({r['n_cells']} installations)")
os.makedirs(os.path.join(HERE, "experiments", "w5"), exist_ok=True)
json.dump(res, open(os.path.join(HERE, "experiments", "w5", "g3_consistency_patchcore.json"), "w"), indent=1)
