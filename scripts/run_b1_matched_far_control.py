"""
run_b1_matched_far_control.py -- Post-hoc descriptive control (PIPELINE_SPEC 6j, registered before first run).

Question: on the MVTec AD 2 cells used for the shift recalibration analyses, is recall at a matched
10% FAR lower under a lighting shift than under regular lighting in the same (category, seed) cells?

Oracle recall at 10% FAR (same definition as run_extra_experiments.py, Exp A):
    threshold = 90th percentile of the condition's normal scores in the cell,
    recall    = share of that condition's defect scores above the threshold.
AUROC is reported alongside (Mann-Whitney, ties averaged).

Subsets per (detector, shift tag, M):
    "matched" : cells eligible for the recalibration analyses (shifted normals - M >= MIN_E and
                shifted defects present), restricted to cells that also have regular normals/defects;
    "all"     : every cell with both regular and shifted normals and defects.
Difference = shifted - regular, paired within cell; mean over cells; 95% CI by category-cluster
bootstrap (2000 resamples, seed 7). Descriptive only, no pass/fail criterion.
Output: scripts/experiments/w5/b1_matched_far_control.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_transfer_bias_e24 as e24  # noqa: E402
from run_extra_experiments import roc_auc_fast  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "experiments", "w5", "b1_matched_far_control.json")
TAGS = ("overexposed", "underexposed", "shift_1", "shift_2", "shift_3")
DETS = ("gate", "dinov3_hr", "anomalydino")
MS = (4, 6)
N_BOOT = 2000


def oracle_and_auc(te, y, tags, tag):
    n = te[(y == 0) & (tags == tag)]
    d = te[(y == 1) & (tags == tag)]
    if len(n) == 0 or len(d) == 0:
        return None
    t = float(np.quantile(n, 0.90))
    return float((d > t).mean() * 100.0), roc_auc_fast(n, d) * 100.0, len(n)


def cluster_ci(rows, key, rng):
    cats = sorted({r["cat"] for r in rows})
    by = {c: [r[key] for r in rows if r["cat"] == c] for c in cats}
    if len(cats) < 2:
        return [float("nan"), float("nan")]
    b = []
    for _ in range(N_BOOT):
        pick = rng.choice(cats, len(cats), replace=True)
        vals = [v for c in pick for v in by[c]]
        b.append(np.mean(vals))
    return [float(x) for x in np.percentile(b, [2.5, 97.5])]


def summarize(rows, rng):
    out = {"n_cells": len(rows), "n_categories": len({r["cat"] for r in rows})}
    for k in ("rec_reg", "rec_shift", "d_rec", "auc_reg", "auc_shift", "d_auc"):
        out[k] = float(np.mean([r[k] for r in rows]))
    out["d_rec_ci"] = cluster_ci(rows, "d_rec", rng)
    out["d_auc_ci"] = cluster_ci(rows, "d_auc", rng)
    return out


def main():
    cells = e24.load("mvtec_ad2_val")
    res = {"design": "PIPELINE_SPEC 6j (post-hoc, descriptive)", "results": {}}
    for det in DETS:
        for tag in TAGS:
            all_rows, by_m = [], {M: [] for M in MS}
            for (cat, seed), C in sorted(cells.items()):
                if det not in C["det"]:
                    continue
                te, _ = C["det"][det]
                y, tg = C["y"], C["tags"]
                reg = oracle_and_auc(te, y, tg, "regular")
                sh = oracle_and_auc(te, y, tg, tag)
                if reg is None or sh is None:
                    continue
                row = {"cat": cat, "seed": seed, "rec_reg": reg[0], "rec_shift": sh[0], "d_rec": sh[0] - reg[0],
                       "auc_reg": reg[1], "auc_shift": sh[1], "d_auc": sh[1] - reg[1]}
                all_rows.append(row)
                for M in MS:
                    if sh[2] - M >= e24.MIN_E:
                        by_m[M].append(row)
            rng = np.random.default_rng(7)
            if all_rows:
                res["results"][f"{det}|{tag}|all"] = summarize(all_rows, rng)
            for M in MS:
                if by_m[M]:
                    res["results"][f"{det}|{tag}|M{M}"] = summarize(by_m[M], rng)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)
    for k, v in res["results"].items():
        print(f"{k:32s} n={v['n_cells']:3d} cats={v['n_categories']}  rec reg {v['rec_reg']:5.1f} shift {v['rec_shift']:5.1f}"
              f"  d {v['d_rec']:+5.1f} [{v['d_rec_ci'][0]:+5.1f},{v['d_rec_ci'][1]:+5.1f}]"
              f"  AUROC reg {v['auc_reg']:5.1f} shift {v['auc_shift']:5.1f} d {v['d_auc']:+5.1f}")


if __name__ == "__main__":
    main()
