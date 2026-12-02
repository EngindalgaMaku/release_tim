"""
analyze_g2.py -- G2 synthetic-shift family: analysis (pre-registered in PIPELINE_SPEC.md, "G2 analizi -- ON KAYIT").
Written together with the pre-registration and committed BEFORE it is run. Works on whatever jobs are finished
(incomplete cells are listed as missing); criteria are computed on completed cells only.

  python scripts/analyze_g2.py
"""
import glob
import json
import math
import os
import sys
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_transfer_bias_e24 as e24           # noqa: E402  (conformal, thresholds)
import analyze_e24_selection_rule as sel          # noqa: E402  (rule S, identical to W3)

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, "experiments")
TAG = "oc_ViT_B_16_SigLIP2_256_webli"
Q, T = 0.9, e24.TARGET
SEEDS = range(5)
CONDS = ["gain:0.6", "gain:0.8", "gain:1.25", "gain:1.5", "gamma:0.7", "gamma:1.4", "blur:1", "blur:2", "noise:5"]
REF_CONDS = ["gain:0.6", "gain:1.5", "blur:2"]
MGRID = {"visa": [4, 10, 20, 40], "ksdd2": [4, 10, 20, 50, 100], "mvtec": [4, 10, 20]}
N_BOOT = 2000


def z(s, c):
    return (np.asarray(s, float) - float(np.mean(c))) / max(float(np.std(c, ddof=1)), 1e-6)


def auc(y, s):
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True); r = (np.bincount(inv, weights=r) / cnt)[inv]
    p = y == 1; n1, n0 = p.sum(), (~p).sum()
    return float((r[p].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) * 100)


def dirs(ds, suffix):
    return (os.path.join(EXP, "cascade_final", f"{ds}_{TAG}_lr320{suffix}", "scores"),
            os.path.join(EXP, "cascade_ad_stage2", f"{ds}_{TAG}_lr320_anomalydino{suffix}", "scores"))


def load(ds, suffix):
    """(cat, seed) -> {det: (test, cal), 'y', 'names'} for the seeds 0-4 that exist."""
    gd, ad = dirs(ds, suffix); out = {}
    for f in sorted(glob.glob(os.path.join(gd, "*.npz"))):
        cat, s = os.path.basename(f)[:-4].rsplit("_seed", 1); s = int(s)
        if s not in SEEDS:
            continue
        G = np.load(f, allow_pickle=True)
        r = {"y": np.asarray(G["y"]), "names": G["names"],
             "gate": (z(G["s_vlm_te"], G["s_vlm_cal"]) + z(G["s_lr_te"], G["s_lr_cal"]),
                      z(G["s_vlm_cal"], G["s_vlm_cal"]) + z(G["s_lr_cal"], G["s_lr_cal"])),
             "dinov3_hr": (np.asarray(G["d_te"], float), np.asarray(G["d_cal"], float))}
        fa = os.path.join(ad, os.path.basename(f))
        if os.path.exists(fa):
            A = np.load(fa, allow_pickle=True)
            assert (A["names"] == G["names"]).all()
            r["anomalydino"] = (np.asarray(A["d_te_all"], float), np.asarray(A["d_cal_all"], float))
        out[(cat, s)] = r
    return out


def cluster_ci(rows, key, fn=np.mean):
    """rows: list of dicts with 'cat','seed', key. Cluster bootstrap (category; single category -> seed)."""
    vals = np.array([r[key] for r in rows], float); cats = np.array([r["cat"] for r in rows]); seeds = np.array([r["seed"] for r in rows])
    unit = cats if len(np.unique(cats)) > 1 else seeds.astype(str)
    us = np.unique(unit); idx = {u: np.where(unit == u)[0] for u in us}; rng = np.random.default_rng(13)
    pt = float(np.nanmean(vals))
    B = [np.nanmean(vals[np.concatenate([idx[u] for u in rng.choice(us, len(us))])]) for _ in range(N_BOOT)]
    return pt, [float(np.nanpercentile(B, 2.5)), float(np.nanpercentile(B, 97.5))]


def cell(ds, det, cond, ref, clean):
    pert = clean if cond == "none" else load(ds, "_pert-" + cond.replace(":", "") + ("_ref" if ref else ""))
    rows, rows_m = [], {}
    for k, P in pert.items():
        if det not in P or k not in clean or det not in clean[k]:
            continue
        te, cal = P[det]; te0, cal0 = clean[k][det]; y = P["y"]
        assert (P["names"] == clean[k]["names"]).all()
        nrm, dfc = y == 0, y == 1
        tau = e24.conformal(cal, Q); tau0 = e24.conformal(cal0, Q); sd = max(float(np.std(cal, ddof=1)), 1e-6)
        d = float((np.median(te[nrm]) - np.median(cal)) / sd)
        rec0 = float((te0[dfc] > tau0).mean() * 100)
        rows.append({"cat": k[0], "seed": k[1], "delta": d,
                     "far": float((te[nrm] > tau).mean() * 100), "far_pred": float(((cal + d * sd) > tau).mean() * 100),
                     "recall": float((te[dfc] > tau).mean() * 100), "d_recall_clean_R0": float((te[dfc] > tau).mean() * 100) - rec0,
                     "auroc": auc(y, te), "d_auroc": auc(y, te) - auc(y, te0),
                     "far_clean": float((te0[nrm] > tau0).mean() * 100)})
        if not ref:                                   # rule sweep on field samples (arm 1 only)
            rng = np.random.default_rng(zlib.crc32(f"{k[0]}|{k[1]}|{cond}|{det}".encode()))
            pool = np.where(nrm)[0]
            for M in MGRID[ds]:
                if len(pool) - M < e24.MIN_E:
                    continue
                for _ in range(20):
                    perm = rng.permutation(pool); V, E = perm[:M], perm[M:]
                    choice, tS, th = sel.decide(cal, te[V], sel.DMAX_PRIMARY)
                    for rule, t in (("R1", th["R1"]), ("R2", th["R2"]), ("S", tS)):
                        rows_m.setdefault((M, rule), []).append({"cat": k[0], "seed": k[1],
                            "far": float((te[E] > t).mean() * 100), "d_recall_clean": float((te[dfc] > t).mean() * 100) - rec0,
                            "alarm": float(choice == "ALARM") * 100})
    if not rows:
        return None
    n_expected = len([k for k in clean if det in clean[k]])
    res = {"n_rows": len(rows), "n_expected": n_expected, "complete": len(rows) >= n_expected}
    for kk in ("delta", "far", "far_pred", "recall", "d_recall_clean_R0", "auroc", "d_auroc", "far_clean"):
        res[kk], res[kk + "_ci"] = cluster_ci(rows, kk)
    res["abs_far_minus_pred"] = abs(res["far"] - res["far_pred"])
    res["sweep"] = {f"{M}|{r}": {kk: cluster_ci(v, kk) for kk in ("far", "d_recall_clean", "alarm")} for (M, r), v in rows_m.items()}
    return res


def main():
    out = {"cells": {}, "missing": [], "criteria": {}}
    for ds in ("visa", "ksdd2", "mvtec"):   # mvtec: amendment 28 Nov, criteria reported separately
        clean = load(ds, "")
        for det in ("gate", "dinov3_hr", "anomalydino"):
            for cond in CONDS + [c + "|ref" for c in REF_CONDS]:
                c, ref = (cond.split("|")[0], cond.endswith("|ref"))
                r = cell(ds, det, c, ref, clean)
                key = f"{ds}|{det}|{c}|{'ref' if ref else 'test'}"
                if r is None:
                    out["missing"].append(key); continue
                out["cells"][key] = r
            r0 = cell(ds, det, "none", False, clean)         # Q4 extra: rule S on clean data (no perturbation)
            if r0 is not None:
                out["cells"][f"{ds}|{det}|none|clean"] = r0
    cleanc = {k: v for k, v in out["cells"].items() if k.endswith("|clean")}
    # pre-registration: criteria on COMPLETED cells only (partial cells are listed but not counted)
    out["partial"] = [k for k, v in out["cells"].items() if not v.get("complete", True)]
    all_cells = out["cells"]
    out["criteria_by_group"] = {}
    for group, dss in (("primary_visa_ksdd2", ("visa", "ksdd2")), ("amendment_mvtec", ("mvtec",))):
        out["cells"] = {k: v for k, v in all_cells.items() if k.split("|")[0] in dss}
        out["criteria_by_group"][group] = criteria(out)
    out["cells"] = all_cells
    out["criteria"] = out["criteria_by_group"]["primary_visa_ksdd2"]
    os.makedirs(os.path.join(EXP, "g2_family"), exist_ok=True)
    fo = os.path.join(EXP, "g2_family", "g2_analysis.json")
    json.dump(out, open(fo, "w"), indent=1, default=float)
    for g, c in out["criteria_by_group"].items():
        print(f"== {g}"); print(json.dumps({k: v for k, v in c.items() if not k.startswith("Q4")}, indent=1, default=float))
    print(f"\ncells: {len(all_cells)} computed, partial excluded {len(out['partial'])}, missing {len(out['missing'])} -> {os.path.relpath(fo, HERE)}")
    for k, v in all_cells.items():
        print(f"  {k:<40} delta {v['delta']:+5.2f} FAR {v['far']:5.1f} (pred {v['far_pred']:5.1f}) recall {v['recall']:5.1f} "
              f"dAUROC {v['d_auroc']:+5.2f} dRecall(R0,clean) {v['d_recall_clean_R0']:+5.1f}{'' if v.get('complete', True) else '  [partial]'}")


def criteria(out):
    """Pre-registered Q1-Q4 on the completed cells in out['cells'] (unchanged rules)."""
    cleanc = {k: v for k, v in out["cells"].items() if k.endswith("|clean")}
    arm1 = {k: v for k, v in out["cells"].items() if k.endswith("|test") and v.get("complete", True)}
    arm2 = {k: v for k, v in out["cells"].items() if k.endswith("|ref") and v.get("complete", True)}
    strong = {k: v for k, v in arm1.items() if abs(v["delta"]) >= 1}
    q1 = [v["abs_far_minus_pred"] <= 5 for v in arm1.values()]
    def q2ok(v):
        s = v["sweep"].get("20|R1", {}).get("d_recall_clean")
        return v["d_auroc_ci"][1] < 0 and s is not None and s[1][1] < 0
    q2 = [q2ok(v) for v in strong.values()]
    q3 = [(6.8 <= v["far"] <= 12.8) and v["d_recall_clean_R0_ci"][0] >= -5 for v in arm2.values()]
    d = np.array([v["delta"] for v in arm1.values()]); rc = np.array([v["sweep"].get("20|R1", {}).get("d_recall_clean", (np.nan,))[0] for v in arm1.values()])
    ok = np.isfinite(rc)
    rho = float(np.corrcoef(np.argsort(np.argsort(d[ok])), np.argsort(np.argsort(rc[ok])))[0, 1]) if ok.sum() > 2 else float("nan")
    q4 = {}
    for k, v in strong.items():
        ms = sorted({int(x.split("|")[0]) for x in v["sweep"] if x.endswith("|S")})
        first = next((m for m in ms if v["sweep"][f"{m}|S"]["alarm"][0] >= 80), None)
        q4[k] = {"alarm_by_M": {m: v["sweep"][f"{m}|S"]["alarm"][0] for m in ms}, "smallest_M_alarm_ge_80": first}
    return {
        "Q1_pct_cells_within_5pp": float(np.mean(q1) * 100) if q1 else None, "Q1_pass": (np.mean(q1) >= 0.75) if q1 else None, "Q1_n": len(q1),
        "Q2_n_strong_cells": len(q2), "Q2_pct_cells_supporting": float(np.mean(q2) * 100) if q2 else None,
        "Q2_pass": (np.mean(q2) >= 0.75) if q2 else None, "Q2_spearman_delta_vs_R1_drecall": rho,
        "Q3_n": len(q3), "Q3_pct_cells_pass": float(np.mean(q3) * 100) if q3 else None, "Q3_pass": (np.mean(q3) >= 0.75) if q3 else None,
        "Q4": q4,
        "Q4_clean_alarm_pct": {k: {M.split("|")[0]: v["sweep"][M]["alarm"][0] for M in v["sweep"] if M.endswith("|S")} for k, v in cleanc.items()},
        "Q4_clean_alarm_le5_pass": all(v["sweep"][M]["alarm"][0] <= 5 for v in cleanc.values() for M in v["sweep"] if M.endswith("|S")) if cleanc else None,
        "n_cells_complete": len(arm1) + len(arm2), "n_cells_partial_excluded": len(out["partial"]), "n_cells_missing": len(out["missing"])}


if __name__ == "__main__":
    main()
