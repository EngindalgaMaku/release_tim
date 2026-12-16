"""
run_matched_anos0.py -- 6p: Stage 4 charts compared at matched median in-control ANOS0
=====================================================================================
Pre-registration: raporlar/PIPELINE_SPEC.md section 6p. Written with the registration, committed BEFORE it is run.

Question: is D2's lower share of short in-control run lengths only a consequence of being more conservative?
Charts (window W = 50, Phase I n1 = 500 images, pi = 0): D0 lab-only (upper limit from the calibration Beta mixture,
N = 30 for disjoint Hybrid Gate, N = 50 otherwise), Phase I 3-sigma p-chart (multiplier k), Phase I exact plug-in
Binomial (two-sided tail delta/2 each), D2 Beta-Binomial predictive (Jeffreys, two-sided delta/2 each). Each chart's
single parameter is tuned per dataset so that the median in-control ANOS0 over all stations of that dataset is the
smallest value >= 5,000 images on a fixed grid (delta: 120 log-spaced values in [1e-5, 0.3]; k: 161 values in [1.5, 6]).
Stations: every (category, seed, detector) cell of analyze_w8_monitoring.load_g2 / load_ad2 crossed with 200 Phase I
draws x ~ Binom(n1, FAR_clean) (default_rng(42) per dataset); the same draws are used by all Phase I charts (paired).
Data: VisA, KSDD2, MVTec AD with the disjoint Hybrid Gate (6m loader); MVTec AD 2 as in the paper (Gate LOO), loaded
before the 6m loader is installed.
Outcomes per dataset: tuned parameter, achieved median ANOS0, share of stations with ANOS0 < 2,500. Across shift groups
with |mean Delta f| >= 5 pp (as W8): median ANOS1 per chart and share of groups where D2 signals at least as fast.
Output: experiments/gate_dj_stage34/matched_anos0_6p_sorted.json (6p-d1; the original unsorted run is matched_anos0_6p.json)
  python scripts/run_matched_anos0.py
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_w8_monitoring as w8   # noqa: E402
import run_gate_dj_stage34 as R       # noqa: E402

W, N1, RPH, NOM = 50, 500, 200, 5000.0
DGRID = np.logspace(-5, math.log10(0.3), 120)
KGRID = np.linspace(1.5, 6.0, 161)
METHODS = ("D0", "D_3sig", "D_plug", "D2")


def cdf_table(f):
    return np.concatenate([[0.0], np.cumsum(w8.binom_pmf(W, f))])      # C[k + 1] = P(K <= k)


def p_alarm(C, lcl, ucl):
    """C: (n, W+2) cdf tables; lcl, ucl: int arrays (n,). Alarm if K > ucl or K <= lcl."""
    idx = np.arange(len(C))
    p = 1.0 - C[idx, np.minimum(ucl, W) + 1]
    p = p + np.where(lcl >= 0, C[idx, np.maximum(lcl, 0) + 1], 0.0)
    return p


def arl(p):
    with np.errstate(divide="ignore"):
        return np.where(p > 0, W / p, np.inf)


BIN = [w8.binom_pmf(W, x / N1) for x in range(N1 + 1)]
BB = [w8.betabin_pmf(W, x + 0.5, N1 - x + 0.5) for x in range(N1 + 1)]
MIX = {n: w8.calib_mixture_pmf(W, 0.0, n) for n in (30, 50)}


def table(method, par):
    """(lcl, ucl) arrays indexed by Phase I count x (Phase I charts) or by n_cal (D0)."""
    if method == "D0":
        return {n: w8.limits(MIX[n], 0.0, par) for n in MIX}
    if method == "D_plug":
        L = [w8.limits(BIN[x], par / 2, par / 2) for x in range(N1 + 1)]
    elif method == "D2":
        L = [w8.limits(BB[x], par / 2, par / 2) for x in range(N1 + 1)]
    else:
        L = []
        for x in range(N1 + 1):
            ph = x / N1; sd = math.sqrt(W * ph * (1 - ph))
            ucl = min(W, int(math.floor(W * ph + par * sd))); lv = W * ph - par * sd
            L.append((int(math.ceil(lv)) - 1 if lv > 0 else -1, ucl))
    return np.array([l for l, _ in L]), np.array([u for _, u in L])


def stations(cells, gate_n, rng):
    keys = [k for k, d in cells.items() if "clean" in d and np.isfinite(d["clean"][0])]
    f0 = np.array([cells[k]["clean"][0] for k in keys])
    ncal = np.array([gate_n if k[2] == "gate" else 50 for k in keys])
    xs = np.stack([rng.binomial(N1, f, RPH) for f in f0])               # (cells, RPH)
    return keys, f0, ncal, xs


def anos(method, par, C, ncal, xs):
    """ANOS array (cells, RPH) at alarm-rate tables C (cells, W+2)."""
    T = table(method, par)
    nc, nr = xs.shape
    if method == "D0":
        lcl = np.array([T[n][0] for n in ncal]); ucl = np.array([T[n][1] for n in ncal])
        return np.repeat(arl(p_alarm(C, lcl, ucl))[:, None], nr, axis=1)
    lo, hi = T
    out = np.empty((nc, nr))
    for j in range(nr):
        out[:, j] = arl(p_alarm(C, lo[xs[:, j]], hi[xs[:, j]]))
    return out


def tune(method, C0, ncal, xs):
    grid = KGRID if method == "D_3sig" else DGRID
    best = None
    for par in grid:
        med = float(np.median(anos(method, par, C0, ncal, xs)))
        if med >= NOM and (best is None or med < best[1]):
            best = (float(par), med)
    return best


def run_ds(name, cells, gate_n, rng):
    cells = dict(sorted(cells.items()))      # 6p-d1: fixed cell order (Phase I draws were assigned in file order)
    keys, f0, ncal, xs = stations(cells, gate_n, rng)
    C0 = np.stack([cdf_table(f) for f in f0])
    res = {"n_cells": len(keys), "charts": {}}
    tuned = {}
    for m in METHODS:
        par, med = tune(m, C0, ncal, xs)
        a = anos(m, par, C0, ncal, xs)
        tuned[m] = par
        res["charts"][m] = {"param": par, "median_ANOS0": med, "short_pct": float((a < 0.5 * NOM).mean() * 100)}
    groups = {}
    for i, k in enumerate(keys):
        for c, (fr, rc) in cells[k].items():
            if c == "clean" or not np.isfinite(fr):
                continue
            groups.setdefault((k[2], c), []).append((i, fr - f0[i], fr))
    gout = []
    for (det, c), lst in groups.items():
        if abs(np.mean([d for _, d, _ in lst])) < 0.05:
            continue
        idx = np.array([i for i, _, _ in lst]); C1 = np.stack([cdf_table(fr) for *_, fr in lst])
        g = {"det": det, "cond": c, "mean_df_pp": 100 * float(np.mean([d for _, d, _ in lst]))}
        for m in METHODS:
            a = anos(m, tuned[m], C1, ncal[idx], xs[idx])
            g[m] = float(np.median(np.median(a, axis=1)))
        gout.append(g)
    res["groups"] = gout
    print(f"{name:10s} " + " | ".join(f"{m}: par {res['charts'][m]['param']:.4g} med {res['charts'][m]['median_ANOS0']:.0f} "
                                     f"short {res['charts'][m]['short_pct']:.1f}%" for m in METHODS) + f" | groups {len(gout)}", flush=True)
    return res


def main():
    out = {"design": "PIPELINE_SPEC 6p, reproduction amendment 6p-d1 (sorted cell order)", "nominal_median_ANOS0": NOM, "datasets": {}}
    ad2 = w8.load_ad2()                                   # before the 6m loader: Gate LOO on MVTec AD 2, as in the paper
    R.install()
    for ds in ("visa", "ksdd2", "mvtec"):
        out["datasets"][ds] = run_ds(ds, w8.load_g2(ds), R.N_DJ, np.random.default_rng(42))
    out["datasets"]["mvtec_ad2"] = run_ds("mvtec_ad2", ad2, 50, np.random.default_rng(42))
    G = [g for d in out["datasets"].values() for g in d["groups"]]
    out["groups_summary"] = {"n_groups": len(G),
                             "median_ANOS1": {m: float(np.median([g[m] for g in G])) for m in METHODS},
                             "pct_D2_le": {m: float(np.mean([g["D2"] <= g[m] for g in G]) * 100) for m in METHODS if m != "D2"}}
    print(json.dumps(out["groups_summary"], indent=1))
    os.makedirs(R.OUTDIR, exist_ok=True)
    with R._open(os.path.join(R.OUTDIR, "matched_anos0_6p_sorted.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
