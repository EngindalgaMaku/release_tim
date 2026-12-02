"""
analyze_transfer_bias_e24.py -- E24: calibration transfer bias, description and correction (GPU-free)
====================================================================================================
Design: raporlar/PIPELINE_SPEC.md par. 6b (fixed before any result was seen).

The threshold is calibrated on training normals (LOO scores); deployment normals (test normals) come from a
slightly different distribution, so the realised FAR exceeds the conformal expectation (9.80 % for N=50, q=0.9).

Step 1 (descriptive only): per (category, seed) cell, delta = (median(test-normal scores) - median(cal scores)) / sd(cal)
        and excess = FAR_R0 - 9.80; reported per category with their rank correlation. Not used for correction.
Step 2 (correction with a deployment verification set of M labelled normals): in every repetition the test normals
        of a cell are split at random into V (M images) and E (the rest); FAR is measured on E, recall on the defects.
        R0 no correction (conformal on the calibration scores)
        R1 shift correction       tau + median(V) - median(cal)
        R2 pooled conformal       conformal order statistic on cal U V
        R3 deployment-only        conformal order statistic on V (needs M >= 9 for q = 0.9)
        Every (cell, split) is one simulated production line. Primary criterion: RMSE of FAR against 9.80 %.
Detectors: joint gate (z_vlm + z_lr), AnomalyDINO-448 (bank 'all'), DINOv3-HR.
MVTec AD 2: 'regular' scenario (V, E from regular-lighting normals) and per-condition 'shift' scenario
        (V, E from the normals of one shifted condition = recalibration in the new condition).

  python scripts/analyze_transfer_bias_e24.py --datasets ksdd2 visa mvtec mvtec_ad2_val
"""
import argparse
import glob
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = "oc_ViT_B_16_SigLIP2_256_webli_lr320"
LIGHT = ("overexposed", "underexposed", "shift_1", "shift_2", "shift_3", "shift_4", "regular")
TARGET = 100.0 * (50 - 46 + 1) / 51          # conformal expectation for N=50, q=0.9 (fixed in the design): 9.80 %
RULES = ("R0", "R1", "R2", "R3")
MIN_E = 5                                     # at least this many evaluation normals per split


def conformal(c, q):
    c = np.sort(np.asarray(c, float))
    k = int(math.ceil((len(c) + 1) * q - 1e-9))
    return float(c[k - 1]) if k <= len(c) else float("nan")


def z(s, c):
    return (np.asarray(s, float) - float(np.mean(c))) / max(float(np.std(c, ddof=1)), 1e-6)


def light_tag(name):
    s = os.path.basename(str(name))
    return next((t for t in LIGHT if t in s), "regular")


def load(ds):
    gate = os.path.join(HERE, "experiments", "cascade_final", f"{ds}_{RUN}", "scores")
    st2 = os.path.join(HERE, "experiments", "cascade_ad_stage2", f"{ds}_{RUN}_anomalydino", "scores")
    cells = {}
    for f in sorted(glob.glob(os.path.join(gate, "*.npz"))):
        k = os.path.basename(f)[:-4]; cat, seed = k.rsplit("_seed", 1)
        G = np.load(f, allow_pickle=True)
        det = {"gate": (z(G["s_vlm_te"], G["s_vlm_cal"]) + z(G["s_lr_te"], G["s_lr_cal"]),
                        z(G["s_vlm_cal"], G["s_vlm_cal"]) + z(G["s_lr_cal"], G["s_lr_cal"])),
               "dinov3_hr": (np.asarray(G["d_te"], float), np.asarray(G["d_cal"], float))}
        fa = os.path.join(st2, k + ".npz")
        if os.path.exists(fa):
            A = np.load(fa, allow_pickle=True)
            assert (A["names"] == G["names"]).all(), f"order differs {k}"
            det["anomalydino"] = (np.asarray(A["d_te_all"], float), np.asarray(A["d_cal_all"], float))
        cells[(cat, int(seed))] = {"y": np.asarray(G["y"]), "tags": np.array([light_tag(x) for x in G["names"]]), "det": det}
    return cells


def thresholds(cal, V, q):
    t0 = conformal(cal, q)
    out = {"R0": t0}
    if len(V):
        out["R1"] = t0 + float(np.median(V) - np.median(cal))
        out["R2"] = conformal(np.concatenate([cal, V]), q)
        out["R3"] = conformal(V, q)                       # nan when M < 9
    else:
        out["R1"] = out["R2"] = t0; out["R3"] = float("nan")
    return out


def simulate(cells, detector, pool_sel, def_sel, Ms, n_split, q, rng):
    """pool_sel(cell) -> bool mask of the normals forming the deployment pool; def_sel(cell) -> defect mask."""
    rows = {M: {r: {"far": [], "rec": [], "cat": []} for r in RULES} for M in Ms}
    skipped = {M: 0 for M in Ms}
    for (cat, seed), C in cells.items():
        if detector not in C["det"]:
            continue
        te, cal = C["det"][detector]
        pool = np.where(pool_sel(C))[0]; dmask = def_sel(C)
        for M in Ms:
            if len(pool) - M < MIN_E:
                skipped[M] += 1; continue
            for _ in range(n_split if M > 0 else 1):
                perm = rng.permutation(pool); V, E = perm[:M], perm[M:]
                th = thresholds(cal, te[V], q)
                for r in RULES:
                    if math.isnan(th[r]):
                        continue
                    rows[M][r]["far"].append(float((te[E] > th[r]).mean() * 100))
                    rows[M][r]["rec"].append(float((te[dmask] > th[r]).mean() * 100) if dmask.any() else float("nan"))
                    rows[M][r]["cat"].append(cat)
    summ = {}
    for M in Ms:
        summ[M] = {}
        for r in RULES:
            f = np.array(rows[M][r]["far"])
            if not len(f):
                continue
            rec = np.array(rows[M][r]["rec"])
            summ[M][r] = {"far_mean": float(f.mean()), "far_sd": float(f.std(ddof=1)) if len(f) > 1 else 0.0,
                          "rmse": float(np.sqrt(np.mean((f - TARGET) ** 2))), "p_far_gt15": float((f > 15).mean()),
                          "recall_mean": float(np.nanmean(rec)) if np.isfinite(rec).any() else None,
                          "n_lines": int(len(f))}
        summ[M]["skipped_cells"] = skipped[M]
    return summ


def rankcorr(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 else float("nan")


def describe(cells, detector, pool_sel, q):
    per = {}
    for (cat, seed), C in cells.items():
        if detector not in C["det"]:
            continue
        te, cal = C["det"][detector]
        n = pool_sel(C)
        d = float((np.median(te[n]) - np.median(cal)) / max(float(np.std(cal, ddof=1)), 1e-6))
        ex = float((te[n] > conformal(cal, q)).mean() * 100 - TARGET)
        per.setdefault(cat, []).append((d, ex))
    cats = sorted(per)
    dl = [float(np.mean([x[0] for x in per[c]])) for c in cats]
    el = [float(np.mean([x[1] for x in per[c]])) for c in cats]
    return {"per_category": {c: {"delta_sd": d, "excess_pp": e} for c, d, e in zip(cats, dl, el)},
            "mean_delta_sd": float(np.mean(dl)), "mean_excess_pp": float(np.mean(el)),
            "rank_corr_delta_excess": rankcorr(np.array(dl), np.array(el))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ksdd2", "visa", "mvtec", "mvtec_ad2_val"])
    ap.add_argument("--detectors", nargs="+", default=["gate", "anomalydino", "dinov3_hr"])
    ap.add_argument("--Ms", nargs="+", type=int, default=[0, 5, 10, 20, 30])
    ap.add_argument("--shift_Ms", nargs="+", type=int, default=[0, 2, 4, 6, 9])
    ap.add_argument("--n_split", type=int, default=20)
    ap.add_argument("--q", type=float, default=0.9)
    ap.add_argument("--out", default=os.path.join(HERE, "experiments", "transfer_bias_e24", "e24_{ds}.json"))
    args = ap.parse_args()
    for ds in args.datasets:
        cells = load(ds)
        ad2 = ds.startswith("mvtec_ad2")
        reg = (lambda C: (C["y"] == 0) & (C["tags"] == "regular")) if ad2 else (lambda C: C["y"] == 0)
        dreg = (lambda C: (C["y"] == 1) & (C["tags"] == "regular")) if ad2 else (lambda C: C["y"] == 1)
        res = {"dataset": ds, "target_far": TARGET, "q": args.q, "n_split": args.n_split, "detectors": {}}
        for det in args.detectors:
            rng = np.random.default_rng(2024)
            R = {"describe": describe(cells, det, reg, args.q),
                 "correction": simulate(cells, det, reg, dreg, args.Ms, args.n_split, args.q, rng)}
            if ad2:
                R["shift"] = {}
                for t in LIGHT[:-1]:
                    pool = lambda C, t=t: (C["y"] == 0) & (C["tags"] == t)
                    dsel = lambda C, t=t: (C["y"] == 1) & (C["tags"] == t)
                    if not any(pool(C).any() for C in cells.values()):
                        continue
                    R["shift"][t] = simulate(cells, det, pool, dsel, args.shift_Ms, args.n_split, args.q, rng)
            res["detectors"][det] = R
            D = R["describe"]
            print(f"\n== {ds} / {det}: mean delta {D['mean_delta_sd']:+.2f} SD, mean excess {D['mean_excess_pp']:+.2f} pp, "
                  f"rank corr {D['rank_corr_delta_excess']:+.2f}")
            for M, row in R["correction"].items():
                cells_txt = " | ".join(f"{r} FAR {v['far_mean']:5.1f}+-{v['far_sd']:4.1f} RMSE {v['rmse']:4.1f} rec {v['recall_mean'] if v['recall_mean'] is None else round(v['recall_mean'], 1)}"
                                       for r, v in row.items() if r in RULES)
                print(f"   M={M:<3} {cells_txt}  (skipped {row['skipped_cells']})")
        out = args.out.format(ds=ds)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump(res, open(out, "w"), indent=2)
        print(f"   saved -> {os.path.relpath(out, HERE)}")


if __name__ == "__main__":
    main()
