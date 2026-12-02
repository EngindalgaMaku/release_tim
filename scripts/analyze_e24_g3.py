"""
analyze_e24_g3.py -- E24 + W3 rule-S criteria for the G3 detectors (PaDiM, PatchCore); GPU-free
==============================================================================================
G3 pre-registration (PIPELINE_SPEC 6d): "E24 and budget analyses are repeated for these detectors".
Applied unchanged: E24 description/correction (analyze_transfer_bias_e24.describe/simulate, Ms 0/5/10/20/30, 20 splits)
and the pre-registered W3 criteria for rule S on the no-shift scenarios (S1: RMSE(S) <= RMSE(R0) in >= 75 % of
dataset x detector x M cells; S2: mean recall cost >= -2 pp per dataset x detector; S3a: no-shift alarm rate <= 5 %),
dmax = 1.0. S3b (strong shift, MVTec AD 2) is not applicable: G3 was not run on MVTec AD 2.

  python scripts/analyze_e24_g3.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_transfer_bias_e24 as e24  # noqa: E402
import analyze_e24_selection_rule as sel  # noqa: E402
import w5_numbers as w  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DETS = ("padim", "patchcore")
res = {"e24": {}, "w3": {}}
cells_ns = []
for ds in ("ksdd2", "visa", "mvtec"):
    cells = e24.load(ds); w.add_g3(cells, ds)
    pool = lambda C: C["y"] == 0
    dsel = lambda C: C["y"] == 1
    for det in DETS:
        D = e24.describe(cells, det, pool, 0.9)
        S = e24.simulate(cells, det, pool, dsel, [0, 5, 10, 20, 30], 20, 0.9, np.random.default_rng(2024))
        res["e24"][f"{ds}|{det}"] = {"describe": D, "correction": S}
        print(f"\n== {ds}/{det}: mean delta {D['mean_delta_sd']:+.2f} SD, mean excess {D['mean_excess_pp']:+.2f} pp, rank corr {D['rank_corr_delta_excess']:+.2f}")
        for M, row in S.items():
            print(f"   M={M:<3} " + " | ".join(f"{r} FAR {v['far_mean']:5.1f} RMSE {v['rmse']:4.1f} rec {round(v['recall_mean'], 1) if v['recall_mean'] is not None else None}"
                                         for r, v in row.items() if r in e24.RULES))
        for M in (5, 10, 20, 30):
            sm = sel.summarize(sel.run_scenario(cells, det, pool, dsel, M, sel.DMAX_PRIMARY, 20, np.random.default_rng(2024 + M)))
            if sm:
                res["w3"][f"{ds}|{det}|M{M}"] = sm
                cells_ns.append((ds, det, M, sm))
s1 = float(np.mean([v["rmse_S"] <= v["rmse_R0"] for *_, v in cells_ns]) * 100)
s2 = {f"{ds}/{det}": float(np.nanmean([v["recall_cost"] for d2, de2, M, v in cells_ns if d2 == ds and de2 == det]))
      for ds in ("ksdd2", "visa", "mvtec") for det in DETS}
s3a = float(np.mean([v["alarm_rate"] for *_, v in cells_ns]))
crit = {"S1_pct_cells_rmse_le_R0": s1, "S1_pass": s1 >= 75, "S2_mean_recall_cost": s2,
        "S2_pass": all(v >= -2 for v in s2.values() if np.isfinite(v)), "S3a_noshift_alarm_pct": s3a, "S3a_pass": s3a <= 5,
        "n_cells": len(cells_ns)}
res["w3_criteria"] = crit
print("\n== W3 criteria on G3 detectors (out-of-sample replication)")
print(json.dumps(crit, indent=1))
out = os.path.join(HERE, "experiments", "transfer_bias_e24", "e24_g3.json")
json.dump(res, open(out, "w"), indent=1, default=float); print("saved", out)
