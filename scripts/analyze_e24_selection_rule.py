"""
analyze_e24_selection_rule.py -- W3: pre-registered field rule-selection S (GPU-free)
=====================================================================================
Pre-registration: raporlar/PIPELINE_SPEC.md, "W3 -- Sahada kural secimi: ON KAYIT" (v0.7). This script was written
together with the pre-registration and is committed BEFORE it is run.

Rule S (field inputs only: calibration scores, M verified field normals V):
  delta = (median(V) - median(cal)) / SD(cal);  one-sided Mann-Whitney U (V > cal), alpha = 0.05
  not significant                 -> R2 (pooled conformal on cal U V)
  significant and delta <  dmax   -> R1 (tau + median(V) - median(cal))
  significant and delta >= dmax   -> RE-REFERENCE alarm (interim threshold R1), dmax = 1.0 SD (primary); 0.5, 1.5 secondary
Criteria (pre-registered):
  S1  no-shift scenarios: RMSE(S) <= RMSE(R0) in >= 75 % of (dataset x detector x M) cells
  S2  no-shift scenarios: mean recall cost of S vs R0 >= -2 pp for every dataset x detector
  S3  no-shift: re-reference alarm rate <= 5 %; strong shift (shift_1..3) at M = 4: alarm rate >= 80 %   [grid/M corrected before first run: see spec]

  python scripts/analyze_e24_selection_rule.py
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_transfer_bias_e24 as e24  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
Q, T, ALPHA = 0.9, e24.TARGET, 0.05
DMAX_PRIMARY, DMAX_SECONDARY = 1.0, (0.5, 1.5)


def mwu_p_greater(x, y):
    """One-sided Mann-Whitney U p-value for H1: x stochastically greater than y (normal approx., tie & continuity corr.)."""
    x = np.asarray(x, float); y = np.asarray(y, float); n1, n2 = len(x), len(y)
    allv = np.concatenate([x, y]); order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv)); ranks[order] = np.arange(1, len(allv) + 1)
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    ranks = (np.bincount(inv, weights=ranks) / cnt)[inv]
    U = ranks[:n1].sum() - n1 * (n1 + 1) / 2
    mu = n1 * n2 / 2
    tie = (cnt ** 3 - cnt).sum()
    var = n1 * n2 / 12 * ((n1 + n2 + 1) - tie / ((n1 + n2) * (n1 + n2 - 1)))
    if var <= 0:
        return 1.0
    z = (U - mu - 0.5) / math.sqrt(var)
    return 0.5 * math.erfc(z / math.sqrt(2))


def decide(cal, V, dmax):
    d = float((np.median(V) - np.median(cal)) / max(float(np.std(cal, ddof=1)), 1e-6))
    p = mwu_p_greater(V, cal)
    th = e24.thresholds(cal, V, Q)
    if p >= ALPHA:
        return "R2", th["R2"], th
    return ("R1" if d < dmax else "ALARM"), th["R1"], th


def run_scenario(cells, det, pool_sel, def_sel, M, dmax, n_split, rng):
    L = []
    for (cat, s), C in cells.items():
        if det not in C["det"]:
            continue
        te, cal = C["det"][det]; pool = np.where(pool_sel(C))[0]; dm = def_sel(C)
        if len(pool) - M < e24.MIN_E:
            continue
        for _ in range(n_split):
            perm = rng.permutation(pool); V, E = perm[:M], perm[M:]
            choice, tS, th = decide(cal, te[V], dmax)
            far = lambda t: float((te[E] > t).mean() * 100)
            rec = lambda t: float((te[dm] > t).mean() * 100) if dm.any() else float("nan")
            L.append({"cat": cat, "seed": s, "choice": choice, "far_S": far(tS), "far_R0": far(th["R0"]),
                      "rec_S": rec(tS), "rec_R0": rec(th["R0"])})
    return L


def summarize(L, n_boot=2000, seed=5):
    if not L:
        return None
    cats = np.array([x["cat"] for x in L]); seeds = np.array([x["seed"] for x in L])
    unit = cats if len(np.unique(cats)) > 1 else seeds.astype(str)
    units = np.unique(unit); idx = {u: np.where(unit == u)[0] for u in units}
    fS = np.array([x["far_S"] for x in L]); f0 = np.array([x["far_R0"] for x in L])
    cost = np.array([x["rec_S"] - x["rec_R0"] for x in L]); alarm = np.array([x["choice"] == "ALARM" for x in L])

    def st(us):
        i = np.concatenate([idx[u] for u in us])
        return (math.sqrt(np.mean((fS[i] - T) ** 2)), math.sqrt(np.mean((f0[i] - T) ** 2)), float(fS[i].mean()),
                float(np.nanmean(cost[i])) if np.isfinite(cost[i]).any() else float("nan"), float(alarm[i].mean() * 100))

    pt = st(units); rng = np.random.default_rng(seed)
    B = np.array([st(rng.choice(units, len(units))) for _ in range(n_boot)])
    ci = lambda j: [float(np.nanpercentile(B[:, j], 2.5)), float(np.nanpercentile(B[:, j], 97.5))]
    ch = {c: float(np.mean([x["choice"] == c for x in L]) * 100) for c in ("R2", "R1", "ALARM")}
    return {"rmse_S": pt[0], "rmse_S_ci": ci(0), "rmse_R0": pt[1], "far_S": pt[2], "far_S_ci": ci(2),
            "recall_cost": pt[3], "recall_cost_ci": ci(3), "alarm_rate": pt[4], "alarm_rate_ci": ci(4),
            "choice_pct": ch, "n_lines": len(L), "n_clusters": len(units)}


def main():
    res = {"primary_dmax": DMAX_PRIMARY, "results": {}}
    for dmax in (DMAX_PRIMARY,) + DMAX_SECONDARY:
        R = {}
        for ds in ["ksdd2", "visa", "mvtec", "mvtec_ad2_val"]:
            cells = e24.load(ds); ad2 = ds.startswith("mvtec_ad2")
            scen = {"noshift": ((lambda C: (C["y"] == 0) & (C["tags"] == "regular")) if ad2 else (lambda C: C["y"] == 0),
                                (lambda C: (C["y"] == 1) & (C["tags"] == "regular")) if ad2 else (lambda C: C["y"] == 1), [5, 10, 20, 30])}
            if ad2:
                for t in ("overexposed", "underexposed", "shift_1", "shift_2", "shift_3", "shift_4"):
                    scen[f"shift:{t}"] = ((lambda C, t=t: (C["y"] == 0) & (C["tags"] == t)), (lambda C, t=t: (C["y"] == 1) & (C["tags"] == t)), [2, 4, 6])
            for det in ["gate", "anomalydino", "dinov3_hr"]:
                for sn, (ps, dsel, Ms) in scen.items():
                    for M in Ms:
                        L = run_scenario(cells, det, ps, dsel, M, dmax, 20, np.random.default_rng(2024 + M))
                        sm = summarize(L)
                        if sm:
                            R.setdefault(ds, {}).setdefault(det, {}).setdefault(sn, {})[str(M)] = sm
        # criteria
        cells_ns = [(ds, det, M, v) for ds, D in R.items() for det, Sc in D.items() for M, v in Sc.get("noshift", {}).items()]
        s1 = float(np.mean([v["rmse_S"] <= v["rmse_R0"] for *_, v in cells_ns]) * 100)
        s2 = {f"{ds}/{det}": float(np.nanmean([v["recall_cost"] for d2, de2, M, v in cells_ns if d2 == ds and de2 == det]))
              for ds in R for det in R[ds]}
        s3_ns = float(np.mean([v["alarm_rate"] for *_, v in cells_ns]))
        s3_sh = {f"{det}/{sn}": R["mvtec_ad2_val"][det][sn]["4"]["alarm_rate"]
                 for det in R["mvtec_ad2_val"] for sn in R["mvtec_ad2_val"][det]
                 if sn in ("shift:shift_1", "shift:shift_2", "shift:shift_3") and "4" in R["mvtec_ad2_val"][det][sn]}
        crit = {"S1_pct_cells_rmse_le_R0": s1, "S1_pass": s1 >= 75,
                "S2_mean_recall_cost": s2, "S2_pass": all(v >= -2 for v in s2.values() if np.isfinite(v)),
                "S3_noshift_alarm_pct": s3_ns, "S3_strongshift_alarm_pct_M4": s3_sh,
                "S3_pass": s3_ns <= 5 and (all(v >= 80 for v in s3_sh.values()) if s3_sh else False)}
        res["results"][str(dmax)] = {"criteria": crit, "tables": R}
        print(f"\n== dmax = {dmax} {'(PRIMARY)' if dmax == DMAX_PRIMARY else '(secondary)'}")
        print(json.dumps(crit, indent=1))
    out = os.path.join(HERE, "experiments", "transfer_bias_e24", "e24_selection_rule_w3.json")
    json.dump(res, open(out, "w"), indent=1); print("saved", os.path.relpath(out, HERE))


if __name__ == "__main__":
    main()
