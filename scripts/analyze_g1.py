"""
analyze_g1.py -- G1: LOO vs disjoint split-conformal calibration (PIPELINE_SPEC 6e)
==================================================================================
G1a  AnomalyDINO: 'all' (bank 80, LOO cal, N=50)  vs  'disjoint' (bank 30, cal 50, no LOO)
G1b  joint gate : original LOO cal (N=50)  vs  disjoint cal on the 30 stage-2 normals (N=30; toothbrush 10)

Per (category, seed): FAR on clean test normals at the conformal threshold (q = 0.9),
e = FAR - E[FAR] with E[FAR] = 1 - k/(N+1), k = ceil((N+1) q).
Delta_e = e_LOO - e_disjoint; mean over categories per seed, then over seeds; 95 % CI by
category-cluster bootstrap (KSDD2: seed bootstrap), 2000 resamples.
Pre-registered equivalence margin: +-2 pp.

Usage:  python scripts/analyze_g1.py            (runs every part whose input files exist)
"""
import json
import math
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, "experiments")
TAG = "oc_ViT_B_16_SigLIP2_256_webli_lr320"
Q, MARGIN, NBOOT = 0.90, 2.0, 2000


def conf_k(n, q=Q):
    return min(n, int(math.ceil((n + 1) * q - 1e-9)))


def tau(cal):
    c = np.sort(np.asarray(cal, float))
    return float(c[conf_k(len(c)) - 1])


def expected_far(n):
    return 100.0 * (1 - conf_k(n) / (n + 1))


def zsc(s, cal):
    return (s - float(np.mean(cal))) / max(float(np.std(cal, ddof=1)), 1e-6)


def far(te_score, y, cal):
    return 100.0 * float((te_score[y == 0] > tau(cal)).mean())


def rows_g1a(ds):
    d = os.path.join(EXP, "cascade_ad_stage2", f"{ds}_{TAG}_anomalydino", "scores")
    out = []
    if not os.path.isdir(d):
        return out
    for f in sorted(os.listdir(d)):
        m = re.match(r"(.+)_seed(\d+)\.npz$", f)
        if not m:
            continue
        A = np.load(os.path.join(d, f), allow_pickle=True)
        if "d_cal_disjoint" not in A or "d_cal_all" not in A:
            continue
        y = A["y"]
        e_loo = far(A["d_te_all"], y, A["d_cal_all"]) - expected_far(len(A["d_cal_all"]))
        e_dj = far(A["d_te_disjoint"], y, A["d_cal_disjoint"]) - expected_far(len(A["d_cal_disjoint"]))
        out.append((m.group(1), int(m.group(2)), e_loo, e_dj))
    return out


def rows_g1b(ds):
    src = os.path.join(EXP, "cascade_final", f"{ds}_{TAG}", "scores")
    dj = os.path.join(EXP, "g1_gate_disjoint", f"{ds}_{TAG}")
    out = []
    if not os.path.isdir(dj):
        return out
    for f in sorted(os.listdir(dj)):
        m = re.match(r"(.+)_seed(\d+)\.npz$", f)
        if not m:
            continue
        G = np.load(os.path.join(src, f), allow_pickle=True)
        D = np.load(os.path.join(dj, f), allow_pickle=True)
        y = G["y"]
        # LOO (original): z from the 50 LOO calibration scores
        g_te = zsc(G["s_vlm_te"], G["s_vlm_cal"]) + zsc(G["s_lr_te"], G["s_lr_cal"])
        g_cal = zsc(G["s_vlm_cal"], G["s_vlm_cal"]) + zsc(G["s_lr_cal"], G["s_lr_cal"])
        e_loo = far(g_te, y, g_cal) - expected_far(len(g_cal))
        # disjoint: z and threshold from the 30 (10) disjoint calibration scores
        v, l = D["s_vlm_cal_dj"], D["s_lr_cal_dj"]
        g_te_dj = zsc(G["s_vlm_te"], v) + zsc(G["s_lr_te"], l)
        g_cal_dj = zsc(v, v) + zsc(l, l)
        e_dj = far(g_te_dj, y, g_cal_dj) - expected_far(len(g_cal_dj))
        out.append((m.group(1), int(m.group(2)), e_loo, e_dj))
    return out


def summarise(rows, ds):
    if not rows:
        return None
    cats = sorted({r[0] for r in rows}); seeds = sorted({r[1] for r in rows})
    D = {(c, s): (a, b) for c, s, a, b in rows}
    seeds = [s for s in seeds if all((c, s) in D for c in cats)]      # complete seeds only
    arr = np.array([[[D[(c, s)][0], D[(c, s)][1]] for s in seeds] for c in cats])   # cat x seed x 2
    diff = arr[..., 0] - arr[..., 1]
    point = float(diff.mean())
    rng = np.random.default_rng(0)
    if len(cats) > 1:
        boot = [diff[rng.integers(0, len(cats), len(cats))].mean() for _ in range(NBOOT)]
        unit = "category"
    else:
        boot = [diff[:, rng.integers(0, len(seeds), len(seeds))].mean() for _ in range(NBOOT)]
        unit = "seed"
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"dataset": ds, "n_categories": len(cats), "n_seeds": len(seeds), "bootstrap_unit": unit,
            "mean_e_LOO_pp": float(arr[..., 0].mean()), "mean_e_disjoint_pp": float(arr[..., 1].mean()),
            "delta_e_pp": point, "ci95": [float(lo), float(hi)],
            "equivalent_within_2pp": bool(lo >= -MARGIN and hi <= MARGIN)}


res = {}
for part, fn in (("G1a_anomalydino", rows_g1a), ("G1b_gate", rows_g1b)):
    for ds in ("mvtec", "visa", "ksdd2"):
        r = summarise(fn(ds), ds)
        if r:
            res.setdefault(part, []).append(r)
            print(f"{part:16s} {ds:6s} e_LOO={r['mean_e_LOO_pp']:+.2f} e_dj={r['mean_e_disjoint_pp']:+.2f} "
                  f"delta={r['delta_e_pp']:+.2f} CI[{r['ci95'][0]:+.2f},{r['ci95'][1]:+.2f}] "
                  f"equiv(+-2pp)={r['equivalent_within_2pp']}  ({r['n_categories']} cat x {r['n_seeds']} seeds, {r['bootstrap_unit']} bootstrap)")
os.makedirs(os.path.join(EXP, "g1"), exist_ok=True)
with open(os.path.join(EXP, "g1", "g1_analysis.json"), "w", encoding="utf-8") as fh:
    json.dump(res, fh, indent=1)
print("->", os.path.join(EXP, "g1", "g1_analysis.json"))
