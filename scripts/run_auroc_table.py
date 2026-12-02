"""
run_auroc_table.py -- 6o: image-level AUROC of the five detectors in the paper's own cells (sanity check vs. published)
====================================================================================================================
Pre-registration: raporlar/PIPELINE_SPEC.md section 6o. Written with the registration, committed BEFORE it is run.

Cells exactly as in Table III (analyze_transfer_bias_e24.load + w5_numbers.add_gate_disjoint + add_g3): per (category,
seed) the test scores of each detector on the cell's test set (all test normals and defects; MVTec AD 2: regular-lighting
test images only). Image-level AUROC = Mann-Whitney statistic (ties counted 1/2). Aggregation: mean over seeds within
a category, then mean over categories (KSDD2: one category, mean over seeds). 95 % CI: category-cluster bootstrap
(KSDD2: seed bootstrap), 2000 resamples. Hybrid Gate = disjoint variant (gate_dj; z-normalization from its 30 disjoint
calibration normals). No decision criterion; reported next to reproductions of published protocols (Supplement S4e).
Output: experiments/w5/auroc_table_6o.json
  python scripts/run_auroc_table.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_transfer_bias_e24 as e24  # noqa: E402
import w5_numbers as w5                  # noqa: E402

DETS = ("gate_dj", "dinov3_hr", "anomalydino", "padim", "patchcore")
OUT = os.path.join(HERE, "experiments", "w5", "auroc_table_6o.json")


def auroc(y, s):
    y = np.asarray(y).astype(bool); s = np.asarray(s, float)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort"); ranks = np.empty(len(s)); ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def main():
    rng = np.random.default_rng(6)
    res = {"design": "PIPELINE_SPEC 6o", "results": {}}
    for ds in ("visa", "ksdd2", "mvtec", "mvtec_ad2_val"):
        cells = e24.load(ds)
        w5.add_gate_disjoint(cells, ds); w5.add_g3(cells, ds)
        ad2 = ds.startswith("mvtec_ad2")
        for det in DETS:
            per = {}
            for (cat, seed), C in cells.items():
                if det not in C["det"]:
                    continue
                sel = (C["tags"] == "regular") if ad2 else np.ones(len(C["y"]), bool)
                a = auroc(C["y"][sel], C["det"][det][0][sel])
                if np.isfinite(a):
                    unit = cat if ds != "ksdd2" else str(seed)
                    per.setdefault(unit, []).append(100 * a)
            if not per:
                continue
            u = np.array([np.mean(v) for v in per.values()])
            boot = [u[rng.integers(0, len(u), len(u))].mean() for _ in range(2000)]
            res["results"][f"{ds}|{det}"] = {"auroc": float(u.mean()), "ci95": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
                                            "min_unit": float(u.min()), "max_unit": float(u.max()), "n_units": len(u),
                                            "n_cells": int(sum(len(v) for v in per.values())),
                                            "per_unit": {k: float(np.mean(v)) for k, v in per.items()}}
            r = res["results"][f"{ds}|{det}"]
            print(f"{ds:14s} {det:12s} AUROC {r['auroc']:5.1f} [{r['ci95'][0]:5.1f}, {r['ci95'][1]:5.1f}]  "
                  f"units {r['n_units']} cells {r['n_cells']}  range {r['min_unit']:.1f}-{r['max_unit']:.1f}", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
