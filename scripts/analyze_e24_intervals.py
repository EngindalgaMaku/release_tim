"""
analyze_e24_intervals.py -- W6 + W7: full E24 tables with 95 % cluster-bootstrap intervals and the recall cost of
each FAR-correction rule (GPU-free). Reporting only; no new decision criterion.

Same simulation as analyze_transfer_bias_e24.py (rules R0-R3, random V/E splits, 20 splits per cell), but every
(cell, split) line is stored so that intervals can be computed. Cluster bootstrap: categories are resampled with
replacement (all seeds and splits of a category together); single-category KSDD2: seeds are resampled. 2000 resamples.
Reported per dataset x detector x scenario x M x rule: mean FAR [CI], RMSE vs 9.80 % [CI], mean recall [CI] and
recall cost = recall(rule) - recall(R0) on the same lines [CI]. All M values, detectors and MVTec AD 2 conditions are
reported (no selection). shift_4 exists in one category only (footnote).

  python scripts/analyze_e24_intervals.py
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_transfer_bias_e24 as e24  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
Q, T = 0.9, e24.TARGET
RULES = e24.RULES


def lines(cells, det, pool_sel, def_sel, M, n_split, rng):
    """Returns dict rule -> list of (cluster_key_cat, seed, far, rec) and the R0 recall of the same line."""
    out = {r: [] for r in RULES}
    for (cat, s), C in cells.items():
        if det not in C["det"]:
            continue
        te, cal = C["det"][det]; pool = np.where(pool_sel(C))[0]; dm = def_sel(C)
        if len(pool) - M < e24.MIN_E:
            continue
        for _ in range(n_split if M > 0 else 1):
            perm = rng.permutation(pool); V, E = perm[:M], perm[M:]
            th = e24.thresholds(cal, te[V], Q)
            rec0 = float((te[dm] > th["R0"]).mean() * 100) if dm.any() else float("nan")
            for r in RULES:
                if math.isnan(th[r]):
                    continue
                far = float((te[E] > th[r]).mean() * 100)
                rec = float((te[dm] > th[r]).mean() * 100) if dm.any() else float("nan")
                out[r].append((cat, s, far, rec, rec0))
    return out


def summarize(L, n_boot, rng):
    if not L:
        return None
    cats = np.array([x[0] for x in L]); seeds = np.array([x[1] for x in L])
    far = np.array([x[2] for x in L]); rec = np.array([x[3] for x in L]); rec0 = np.array([x[4] for x in L])
    unit = cats if len(np.unique(cats)) > 1 else seeds.astype(str)
    units = np.unique(unit); idx_of = {u: np.where(unit == u)[0] for u in units}
    okr = np.isfinite(rec)
    # per-unit sufficient statistics
    S = {u: (len(i), far[i].sum(), ((far[i] - T) ** 2).sum(), np.nansum(rec[i]), okr[i].sum(), np.nansum(rec[i] - rec0[i]))
         for u, i in idx_of.items()}

    def stats(us):
        n = sum(S[u][0] for u in us); nr = sum(S[u][4] for u in us)
        return (sum(S[u][1] for u in us) / n, math.sqrt(sum(S[u][2] for u in us) / n),
                sum(S[u][3] for u in us) / nr if nr else float("nan"), sum(S[u][5] for u in us) / nr if nr else float("nan"))

    point = stats(units)
    B = np.array([stats(rng.choice(units, len(units))) for _ in range(n_boot)])
    ci = lambda j: [float(np.nanpercentile(B[:, j], 2.5)), float(np.nanpercentile(B[:, j], 97.5))]
    return {"far_mean": point[0], "far_ci": ci(0), "rmse": point[1], "rmse_ci": ci(1),
            "recall": point[2], "recall_ci": ci(2), "recall_cost": point[3], "recall_cost_ci": ci(3),
            "n_lines": int(len(L)), "n_clusters": int(len(units)), "cluster": "category" if len(np.unique(cats)) > 1 else "seed"}


def main():
    n_split, n_boot = 20, 2000
    res = {}
    for ds in ["ksdd2", "visa", "mvtec", "mvtec_ad2_val"]:
        cells = e24.load(ds); ad2 = ds.startswith("mvtec_ad2")
        scen = {"regular" if ad2 else "all": ((lambda C: (C["y"] == 0) & (C["tags"] == "regular")) if ad2 else (lambda C: C["y"] == 0),
                                               (lambda C: (C["y"] == 1) & (C["tags"] == "regular")) if ad2 else (lambda C: C["y"] == 1),
                                               [0, 5, 10, 20, 30])}
        if ad2:
            for t in e24.LIGHT[:-1]:
                scen[f"shift:{t}"] = ((lambda C, t=t: (C["y"] == 0) & (C["tags"] == t)), (lambda C, t=t: (C["y"] == 1) & (C["tags"] == t)), [0, 2, 4, 6, 9])
        for det in ["gate", "anomalydino", "dinov3_hr"]:
            for sname, (ps, dsel, Ms) in scen.items():
                for M in Ms:
                    rng = np.random.default_rng(2024 + M)
                    L = lines(cells, det, ps, dsel, M, n_split, rng)
                    for r in RULES:
                        sm = summarize(L[r], n_boot, np.random.default_rng(99))
                        if sm:
                            res.setdefault(ds, {}).setdefault(det, {}).setdefault(sname, {}).setdefault(str(M), {})[r] = sm
        print(f"done {ds}", flush=True)
    out = os.path.join(HERE, "experiments", "transfer_bias_e24", "e24_intervals_w6_w7.json")
    json.dump(res, open(out, "w"), indent=1)
    print("saved", os.path.relpath(out, HERE))


if __name__ == "__main__":
    main()
