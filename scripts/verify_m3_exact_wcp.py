"""
verify_m3_exact_wcp.py -- M3 audit: Exact 1-D WCP (Tibshirani 2019) vs fixed-threshold WCP vs S
================================================================================================
Uses the exact same splits, RNG seeds, datasets, detectors, and bootstrap as analyze_w4_baselines.py,
without modifying the pre-registered W4 script.
"""
import json
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_transfer_bias_e24 as e24
import analyze_e24_selection_rule as sel
import analyze_w4_baselines as w4
import w5_numbers as w

HERE = os.path.dirname(os.path.abspath(__file__))


def wcp_exact_alarms(cal, V, test_scores, q=w4.Q):
    """Exact 1-D Tibshirani et al. (2019) WCP: alarm iff weighted p-value <= 1 - q.
    p(s) = (sum_{i: c_i >= s} w_i + w(s)) / (sum_i w_i + w(s)) <= 1 - q
    <=> sum_{i: c_i < s} w_i >= q * (sum_i w_i + w(s))  (strictly equivalent for continuous scores;
    using <= 1 - q matches s > Quantile_q(sum p_i delta_{c_i} + p_test delta_{inf})).
    """
    cal = np.asarray(cal, float)
    V = np.asarray(V, float)
    ts = np.asarray(test_scores, float)
    if len(ts) == 0:
        return np.zeros(0, dtype=bool)
    mu, sd = cal.mean(), max(cal.std(ddof=1), 1e-6)
    x = np.concatenate([(cal - mu) / sd, (V - mu) / sd])
    y = np.concatenate([np.zeros(len(cal)), np.ones(len(V))])
    b = w4.logit_fit(x, y)

    def wr(s):
        z = np.clip(b[0] + b[1] * (s - mu) / sd, -50.0, 50.0)
        return np.exp(z) * len(cal) / len(V)

    wc = wr(cal)
    W = float(wc.sum())
    wt = wr(ts)
    # For each s in ts: sum_{i: cal_i < s} wc_i
    o = np.argsort(cal)
    cal_s = cal[o]
    cs = np.concatenate([[0.0], np.cumsum(wc[o])])
    # Number of cal_s strictly < s: searchsorted(side='left')
    idx = np.searchsorted(cal_s, ts, side="left")
    w_lt = cs[idx]
    # Alarm iff w_lt / (W + wt) >= q - 1e-12  <=> p(s) = (W - w_lt + wt)/(W + wt) <= 1 - q + 1e-12
    return (w_lt / (W + wt)) >= (q - 1e-12)


def run_cells_compare(cells, det, pool_sel, def_sel, M, rng):
    L = []
    for (cat, seed), C in cells.items():
        if det not in C["det"]:
            continue
        te, cal = C["det"][det]
        pool = np.where(pool_sel(C))[0]
        dm = def_sel(C)
        if len(pool) - M < e24.MIN_E:
            continue
        for _ in range(w4.N_SPLIT):
            p = rng.permutation(pool)
            V, E = p[:M], p[M:]
            _, tS, _ = sel.decide(cal, te[V], sel.DMAX_PRIMARY)
            tW_fix = w4.wcp_threshold(cal, te[V], w4.Q)
            al_e_ex = wcp_exact_alarms(cal, te[V], te[E], w4.Q)
            row = {
                "cat": cat, "seed": seed,
                "far_S": float((te[E] > tS).mean() * 100),
                "far_Wfix": float((te[E] > tW_fix).mean() * 100),
                "far_Wex": float(al_e_ex.mean() * 100),
            }
            if dm.any():
                al_d_ex = wcp_exact_alarms(cal, te[V], te[dm], w4.Q)
                row["rec_S"] = float((te[dm] > tS).mean() * 100)
                row["rec_Wfix"] = float((te[dm] > tW_fix).mean() * 100)
                row["rec_Wex"] = float(al_d_ex.mean() * 100)
            else:
                row["rec_S"] = row["rec_Wfix"] = row["rec_Wex"] = float("nan")
            L.append(row)
    return L


def summarise(L):
    if not L:
        return None
    unit = np.array([r["cat"] for r in L]) if len({r["cat"] for r in L}) > 1 else np.array([str(r["seed"]) for r in L])
    units = np.unique(unit)
    idx = {u: np.where(unit == u)[0] for u in units}
    ms = ("S", "Wfix", "Wex")
    F = {m: np.array([r[f"far_{m}"] for r in L]) for m in ms}
    R = {m: np.array([r[f"rec_{m}"] for r in L]) for m in ms}
    rmse = lambda f, i: math.sqrt(np.mean((f[i] - w4.T) ** 2))
    allI = np.arange(len(L))
    out = {m: {
        "far": float(F[m].mean()),
        "rmse": rmse(F[m], allI),
        "recall": float(np.nanmean(R[m])) if np.isfinite(R[m]).any() else None
    } for m in ms}
    rng = np.random.default_rng(5)
    b_fix, b_ex = [], []
    for _ in range(w4.NBOOT):
        i = np.concatenate([idx[u] for u in rng.choice(units, len(units))])
        b_fix.append(rmse(F["Wfix"], i) - rmse(F["S"], i))
        b_ex.append(rmse(F["Wex"], i) - rmse(F["S"], i))
    out["Wfix_minus_S"] = {"diff": out["Wfix"]["rmse"] - out["S"]["rmse"],
                           "ci95": [float(np.percentile(b_fix, 2.5)), float(np.percentile(b_fix, 97.5))]}
    out["Wex_minus_S"] = {"diff": out["Wex"]["rmse"] - out["S"]["rmse"],
                          "ci95": [float(np.percentile(b_ex, 2.5)), float(np.percentile(b_ex, 97.5))]}
    return out


def main():
    combos_fix, combos_ex = [], []
    res = {}
    for ds in ("visa", "mvtec", "ksdd2", "mvtec_ad2_val"):
        cells = e24.load(ds)
        w.add_g3(cells, ds)
        ad2 = ds.startswith("mvtec_ad2")
        if ad2:
            scen = {f"shift:{t}": ((lambda C, t=t: (C["y"] == 0) & (C["tags"] == t)),
                                   (lambda C, t=t: (C["y"] == 1) & (C["tags"] == t)), (4, 6, 9))
                    for t in ("shift_1", "shift_2", "shift_3", "overexposed", "underexposed")}
        else:
            scen = {"clean": ((lambda C: C["y"] == 0), (lambda C: C["y"] == 1), (10, 20))}
        for det in w4.DETS:
            if not any(det in C["det"] for C in cells.values()):
                continue
            for sn, (ps, dsel, Ms) in scen.items():
                for M in Ms:
                    sm = summarise(run_cells_compare(cells, det, ps, dsel, M, np.random.default_rng(2024 + M)))
                    if not sm:
                        continue
                    key = f"{ds}|{sn}|{det}|M{M}"
                    res[key] = sm
                    combos_fix.append(sm["Wfix_minus_S"]["ci95"])
                    combos_ex.append(sm["Wex_minus_S"]["ci95"])
                    rS = sm["S"]["recall"] if sm["S"]["recall"] is not None else -1
                    rF = sm["Wfix"]["recall"] if sm["Wfix"]["recall"] is not None else -1
                    rE = sm["Wex"]["recall"] if sm["Wex"]["recall"] is not None else -1
                    print(f"{key:44s} FAR S:{sm['S']['far']:4.1f} Wf:{sm['Wfix']['far']:4.1f} We:{sm['Wex']['far']:4.1f} | "
                          f"RMSE S:{sm['S']['rmse']:4.1f} Wf:{sm['Wfix']['rmse']:4.1f} We:{sm['Wex']['rmse']:4.1f} | "
                          f"Rec S:{rS:4.1f} Wf:{rF:4.1f} We:{rE:4.1f}", flush=True)

    for label, combos in (("FIXED_WCP", combos_fix), ("EXACT_WCP", combos_ex)):
        neg = float(np.mean([c[1] < 0 for c in combos]) * 100)
        pos = float(np.mean([c[0] > 0 for c in combos]) * 100)
        verdict = "WCP preferable" if neg >= 50 else ("S preferable" if pos >= 50 else "comparable")
        print(f"\n{label}: n={len(combos)}  WCP_better={neg:.1f}%  S_better={pos:.1f}%  verdict={verdict}")

    out_path = os.path.join(HERE, "experiments", "w4", "m3_exact_wcp_audit.json")
    json.dump({"results": res}, open(out_path, "w"), indent=1, default=float)
    print("saved", out_path)


if __name__ == "__main__":
    main()
