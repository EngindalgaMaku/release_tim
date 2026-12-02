"""
w6_w5_intervals.py -- remaining intervals (GPU-free, descriptive)
================================================================
(a) W6 remainder: E21 threshold-method table with 95 % CIs (category-cluster bootstrap; KSDD2 seed bootstrap; 2000)
    for mean FAR and mean recall per (dataset, score, method). Methods as analyze_threshold_methods.py
    (lin_quantile, conformal, gaussian, pac[p_max 0.15, delta 0.10], max_cal; oracle omitted - not deployable).
(b) W5 part 4: observed vs predicted share of installations with measured FAR > 15 % (beta-binomial prediction,
    no transfer bias), with 95 % CI of the difference, for every dataset x detector incl. G3 and the disjoint gate.
Gate-ablation tables already carry paired bootstrap CIs (analyze_gate_ablation.py) - not recomputed.

  python scripts/w6_w5_intervals.py
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_threshold_methods as tm  # noqa: E402
import analyze_transfer_bias_e24 as e24  # noqa: E402
import w5_numbers as w  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
Q, NB = 0.9, 2000
METHODS = ("lin_quantile", "conformal", "gaussian", "pac", "max_cal")


def bb_sf(n, a, b, thr):
    lb = lambda x, y: math.lgamma(x) + math.lgamma(y) - math.lgamma(x + y)
    return sum(math.exp(math.lgamma(n + 1) - math.lgamma(x + 1) - math.lgamma(n - x + 1) + lb(x + a, n - x + b) - lb(a, b))
               for x in range(n + 1) if x / n > thr)


def cluster_ci(per_unit, rng):
    units = list(per_unit)
    vals = [np.asarray(per_unit[u], float) for u in units]
    pt = float(np.mean(np.concatenate(vals)))
    if len(units) < 2:
        return pt, [float("nan"), float("nan")]
    b = [float(np.mean(np.concatenate([vals[i] for i in rng.integers(0, len(units), len(units))]))) for _ in range(NB)]
    return pt, [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def e21_ci(ds):
    D = tm.load_from_dirs(ds); out = {}
    rows = {}
    for (cat, seed), r in D.items():
        y = r["y"]; unit = cat if ds != "ksdd2" else seed
        for sname, (cal, te) in tm.score_sets(r).items():
            c = np.sort(cal); n = len(c)
            kc = min(n, int(math.ceil((n + 1) * Q))); kp = tm.pac_rank(n, 0.15, 0.10)
            th = {"lin_quantile": float(np.quantile(cal, Q)), "conformal": float(c[kc - 1]),
                  "gaussian": float(np.mean(cal) + tm.stats.norm.ppf(Q) * np.std(cal, ddof=1)),
                  "pac": float(c[kp - 1]) if kp else float("inf"), "max_cal": float(c[-1])}
            for m, t in th.items():
                d = rows.setdefault((sname, m), {"far": {}, "rec": {}})
                d["far"].setdefault(unit, []).append(float((te[y == 0] > t).mean() * 100))
                d["rec"].setdefault(unit, []).append(float((te[y == 1] > t).mean() * 100))
    rng = np.random.default_rng(3)
    for (sname, m), d in rows.items():
        f, fci = cluster_ci(d["far"], rng); r_, rci = cluster_ci(d["rec"], rng)
        out[f"{sname}|{m}"] = {"far": f, "far_ci": fci, "recall": r_, "recall_ci": rci}
    return out


def part4_ci(ds):
    cells = e24.load(ds); w.add_gate_disjoint(cells, ds); w.add_g3(cells, ds)
    out = {}
    rng = np.random.default_rng(4)
    for det in ("gate_dj", "gate", "dinov3_hr", "anomalydino", "padim", "patchcore"):
        diff, obs, pred = {}, {}, {}
        for (cat, seed), C in cells.items():
            if det not in C["det"]:
                continue
            te, cal = C["det"][det]; y = C["y"]; n0 = int((y == 0).sum()); a, b = w.beta_params(len(cal))
            p = bb_sf(n0, a, b, 0.15); o = float((te[y == 0] > e24.conformal(cal, Q)).mean() > 0.15)
            u = cat if ds != "ksdd2" else seed
            diff.setdefault(u, []).append(o - p); obs.setdefault(u, []).append(o); pred.setdefault(u, []).append(p)
        if not diff:
            continue
        dpt, dci = cluster_ci(diff, rng); opt, oci = cluster_ci(obs, rng)
        out[det] = {"predicted_pct": 100 * float(np.mean(np.concatenate([np.array(v) for v in pred.values()]))),
                    "observed_pct": 100 * opt, "observed_ci": [100 * oci[0], 100 * oci[1]],
                    "diff_pp": 100 * dpt, "diff_ci": [100 * dci[0], 100 * dci[1]]}
    return out


def main():
    res = {"e21": {}, "w5_part4": {}}
    for ds in ("mvtec", "visa", "ksdd2"):
        res["e21"][ds] = e21_ci(ds)
        print(f"\n== E21 {ds}")
        for k, v in res["e21"][ds].items():
            print(f"  {k:32s} FAR {v['far']:5.1f} [{v['far_ci'][0]:5.1f},{v['far_ci'][1]:5.1f}]  recall {v['recall']:5.1f} [{v['recall_ci'][0]:5.1f},{v['recall_ci'][1]:5.1f}]")
        res["w5_part4"][ds] = part4_ci(ds)
        print(f"== W5 part 4 {ds}: share of installations with FAR > 15 %")
        for det, v in res["w5_part4"][ds].items():
            print(f"  {det:12s} predicted {v['predicted_pct']:5.1f}  observed {v['observed_pct']:5.1f} "
                  f"[{v['observed_ci'][0]:5.1f},{v['observed_ci'][1]:5.1f}]  diff {v['diff_pp']:+5.1f} [{v['diff_ci'][0]:+5.1f},{v['diff_ci'][1]:+5.1f}]")
    out = os.path.join(HERE, "experiments", "w5", "w6_w5_intervals.json")
    json.dump(res, open(out, "w"), indent=1); print("saved", out)


if __name__ == "__main__":
    main()
