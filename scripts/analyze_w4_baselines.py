"""
analyze_w4_baselines.py -- W4: our field rules vs known methods (GPU-free)
=========================================================================
Pre-registration: raporlar/PIPELINE_SPEC.md par. 6h. Written with the pre-registration, committed BEFORE it is run.

Simulated installations exactly as in E24 (analyze_transfer_bias_e24): per (category, seed) cell the calibration
scores cal (N = 50 lab normals, conformal q = 0.9, target E[FAR] = 9.80 %), M verified field normals V drawn from the
test normals, FAR measured on the remaining test normals E, recall on all defects; 20 random splits per cell.
Methods
  ours     R0 (no field data), R1, R2, S (rule S, dmax = 1.0)
  PAC      Deng 2026 tolerance threshold on cal: smallest-index rank r with P(Binom(N, a) >= N - r + 1) >= 1 - d,
           a = 0.10, d = 0.05 (Deng's main setting); no field data
  WCP      score-based weighted conformal (Tibshirani et al. 2019): density ratio w(s) = P_field(s)/P_lab(s) estimated
           by 1-D logistic regression (ridge 1.0, standardised score) of V (label 1) vs cal (label 0); threshold =
           weighted q-quantile of cal with normalised weights w_i / (sum_j w_j + w_test), w_test = median w(V)
           (fixed-threshold approximation, declared)
  ACI      Gibbs & Candes 2021, separate stream scenario with operator feedback on alarms: normals arrive one by one
           (random order of E), alpha_{t+1} = alpha_t + gamma (0.10 - err_t), gamma = 0.005, threshold = conformal
           quantile of cal at level 1 - alpha_t; FAR = mean err over the stream; recall at the final threshold.
           Reported only where the stream has >= 100 normals (KSDD2; VisA cells with >= 100 normals).
Scenarios: clean VisA / MVTec / KSDD2 (M = 10, 20) and MVTec AD 2 regular-lighting vs shifted conditions (shift_1..3,
  overexposed, underexposed; M = 4, 6, 9), detectors gate (LOO, as E24), dinov3_hr, anomalydino, padim, patchcore
  (G3 detectors only where scores exist).
Outcomes per (scenario, dataset, detector, M, method): mean FAR, RMSE vs 9.80 %, share of lines with FAR > 15 %, recall.
Primary comparison (pre-registered): RMSE(WCP) - RMSE(S) per (dataset/scenario x detector x M) with cluster bootstrap
  95 % CI (category; KSDD2 seed), 2000 resamples. Decision rule: if the CI is entirely < 0 in >= 50 % of the
  combinations, "weighted conformal is preferable to S"; if entirely > 0 in >= 50 %, "S is preferable"; else
  "comparable". PAC and ACI: descriptive (FAR, share > 15 %, recall cost vs R0), no pass/fail.

  python scripts/analyze_w4_baselines.py
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_transfer_bias_e24 as e24  # noqa: E402
import analyze_e24_selection_rule as sel  # noqa: E402
import w5_numbers as w  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
Q, T, N_SPLIT, NBOOT = 0.9, e24.TARGET, 20, 2000
PAC_A, PAC_D = 0.10, 0.05
GAMMA = 0.005
DETS = ("gate", "dinov3_hr", "anomalydino", "padim", "patchcore")
METHODS = ("R0", "R1", "R2", "S", "PAC", "WCP")


# ------------------------------------------------------------------ methods
def pac_rank(n, a=PAC_A, d=PAC_D):
    """Deng 2026: least conservative rank r with P(Binom(n, a) >= n - r + 1) >= 1 - d (1-based)."""
    cdf = lambda m: sum(math.comb(n, j) * a ** j * (1 - a) ** (n - j) for j in range(m + 1))   # P(X <= m)
    for r in range(1, n + 1):
        if 1 - cdf(n - r) >= 1 - d:          # P(X >= n - r + 1)
            return r
    return None


def pac_threshold(cal):
    c = np.sort(np.asarray(cal, float)); r = pac_rank(len(c))
    return float(c[r - 1]) if r else float("nan")


def logit_fit(x, y, lam=1.0, it=50):
    X = np.column_stack([np.ones_like(x), x]); b = np.zeros(2)
    for _ in range(it):
        p = 1 / (1 + np.exp(-X @ b)); W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + lam * np.diag([0.0, 1.0]); g = X.T @ (y - p) - lam * np.array([0.0, b[1]])
        step = np.linalg.solve(H, g); b += step
        if np.abs(step).max() < 1e-8:
            break
    return b


def wcp_threshold(cal, V, q=Q):
    cal = np.asarray(cal, float); V = np.asarray(V, float)
    mu, sd = cal.mean(), max(cal.std(ddof=1), 1e-6)
    x = np.concatenate([(cal - mu) / sd, (V - mu) / sd]); y = np.concatenate([np.zeros(len(cal)), np.ones(len(V))])
    b = logit_fit(x, y)
    wr = lambda s: np.exp(b[0] + b[1] * (s - mu) / sd) * len(cal) / len(V)      # odds * n_cal / n_field
    wc = wr(cal); wt = float(np.median(wr(V)))
    o = np.argsort(cal); cs = np.cumsum(wc[o]) / (wc.sum() + wt)
    i = np.searchsorted(cs, q - 1e-12)
    return float(cal[o][i]) if i < len(cal) else float("inf")


def aci_far(cal, stream, defects_scores):
    a = 0.10; err = []
    c = np.sort(np.asarray(cal, float)); n = len(c)
    def thr(alpha):
        k = int(math.ceil((n + 1) * (1 - alpha) - 1e-9))
        return float("inf") if k > n else (float(c[max(k, 1) - 1]))
    for s in stream:
        t = thr(a); e = float(s > t); err.append(e); a = a + GAMMA * (0.10 - e)
        a = min(max(a, 0.0), 1.0)
    tf = thr(a)
    return 100 * float(np.mean(err)), 100 * float((defects_scores > tf).mean()) if len(defects_scores) else float("nan")


# ------------------------------------------------------------------ simulation
def run_cells(cells, det, pool_sel, def_sel, M, rng):
    L = []
    for (cat, seed), C in cells.items():
        if det not in C["det"]:
            continue
        te, cal = C["det"][det]
        pool = np.where(pool_sel(C))[0]; dm = def_sel(C)
        if len(pool) - M < e24.MIN_E:
            continue
        tpac = pac_threshold(cal)
        for _ in range(N_SPLIT):
            p = rng.permutation(pool); V, E = p[:M], p[M:]
            th = e24.thresholds(cal, te[V], Q)
            _, tS, _ = sel.decide(cal, te[V], sel.DMAX_PRIMARY)
            ts = {"R0": th["R0"], "R1": th["R1"], "R2": th["R2"], "S": tS, "PAC": tpac, "WCP": wcp_threshold(cal, te[V])}
            row = {"cat": cat, "seed": seed}
            for m, t in ts.items():
                row[f"far_{m}"] = float((te[E] > t).mean() * 100)
                row[f"rec_{m}"] = float((te[dm] > t).mean() * 100) if dm.any() else float("nan")
            L.append(row)
    return L


def summarise(L):
    if not L:
        return None
    unit = np.array([r["cat"] for r in L]) if len({r["cat"] for r in L}) > 1 else np.array([str(r["seed"]) for r in L])
    units = np.unique(unit); idx = {u: np.where(unit == u)[0] for u in units}
    F = {m: np.array([r[f"far_{m}"] for r in L]) for m in METHODS}
    R = {m: np.array([r[f"rec_{m}"] for r in L]) for m in METHODS}
    rmse = lambda f, i: math.sqrt(np.mean((f[i] - T) ** 2))
    allI = np.arange(len(L))
    out = {m: {"far": float(F[m].mean()), "rmse": rmse(F[m], allI), "share_gt15": float((F[m] > 15).mean()),
               "recall": float(np.nanmean(R[m])) if np.isfinite(R[m]).any() else None} for m in METHODS}
    rng = np.random.default_rng(5)
    boot = []
    for _ in range(NBOOT):
        i = np.concatenate([idx[u] for u in rng.choice(units, len(units))])
        boot.append(rmse(F["WCP"], i) - rmse(F["S"], i))
    d = out["WCP"]["rmse"] - out["S"]["rmse"]
    out["WCP_minus_S_rmse"] = {"diff": d, "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
    out["n_lines"] = len(L); out["n_clusters"] = len(units)
    return out


def aci_scenario(cells, det, rng):
    rows = []
    for (cat, seed), C in cells.items():
        if det not in C["det"]:
            continue
        te, cal = C["det"][det]; nrm = np.where(C["y"] == 0)[0]
        if len(nrm) < 100:
            continue
        stream = te[rng.permutation(nrm)]
        f, r = aci_far(cal, stream, te[C["y"] == 1])
        f0 = 100 * float((te[nrm] > e24.conformal(cal, Q)).mean())
        rows.append((f, r, f0))
    if not rows:
        return None
    a = np.array(rows)
    return {"n_streams": len(rows), "far_aci": float(a[:, 0].mean()), "rmse_aci": float(np.sqrt(np.mean((a[:, 0] - T) ** 2))),
            "far_R0": float(a[:, 2].mean()), "rmse_R0": float(np.sqrt(np.mean((a[:, 2] - T) ** 2))), "recall_aci": float(np.nanmean(a[:, 1]))}


def main():
    res = {"design": "PIPELINE_SPEC 6h", "pac_rank_N50": pac_rank(50), "results": {}, "aci": {}}
    print(f"PAC rank for N=50 (a=0.10, d=0.05): {res['pac_rank_N50']}")
    combos = []
    for ds in ("visa", "mvtec", "ksdd2", "mvtec_ad2_val"):
        cells = e24.load(ds); w.add_g3(cells, ds)
        ad2 = ds.startswith("mvtec_ad2")
        if ad2:
            scen = {f"shift:{t}": ((lambda C, t=t: (C["y"] == 0) & (C["tags"] == t)), (lambda C, t=t: (C["y"] == 1) & (C["tags"] == t)), (4, 6, 9))
                    for t in ("shift_1", "shift_2", "shift_3", "overexposed", "underexposed")}
        else:
            scen = {"clean": ((lambda C: C["y"] == 0), (lambda C: C["y"] == 1), (10, 20))}
        for det in DETS:
            if not any(det in C["det"] for C in cells.values()):
                continue
            for sn, (ps, dsel, Ms) in scen.items():
                for M in Ms:
                    sm = summarise(run_cells(cells, det, ps, dsel, M, np.random.default_rng(2024 + M)))
                    if not sm:
                        continue
                    key = f"{ds}|{sn}|{det}|M{M}"; res["results"][key] = sm
                    ci = sm["WCP_minus_S_rmse"]["ci95"]; combos.append(ci)
                    print(f"{key:44s} " + " ".join(f"{m}:{sm[m]['far']:4.1f}/{sm[m]['rmse']:4.1f}" for m in METHODS)
                          + f"  WCP-S {sm['WCP_minus_S_rmse']['diff']:+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}]", flush=True)
            if not ad2:
                a = aci_scenario(cells, det, np.random.default_rng(11))
                if a:
                    res["aci"][f"{ds}|{det}"] = a
                    print(f"   ACI {ds}/{det}: streams {a['n_streams']} FAR {a['far_aci']:.1f} (R0 {a['far_R0']:.1f}) "
                          f"RMSE {a['rmse_aci']:.1f} (R0 {a['rmse_R0']:.1f}) recall {a['recall_aci']:.1f}", flush=True)
    neg = float(np.mean([c[1] < 0 for c in combos]) * 100); pos = float(np.mean([c[0] > 0 for c in combos]) * 100)
    verdict = "weighted conformal preferable to S" if neg >= 50 else ("S preferable" if pos >= 50 else "comparable")
    res["primary"] = {"n_combinations": len(combos), "pct_WCP_better": neg, "pct_S_better": pos, "verdict": verdict}
    print("\nPRIMARY:", json.dumps(res["primary"]))
    out = os.path.join(HERE, "experiments", "w4", "w4_baselines.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1, default=float); print("saved", out)


if __name__ == "__main__":
    main()
