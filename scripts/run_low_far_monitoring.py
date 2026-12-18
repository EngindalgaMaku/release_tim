"""
run_low_far_monitoring.py -- 6r: Stage 4 monitoring at a low FAR target (q = 0.99), acceptance-weighted synthetic stations
=========================================================================================================================
Registration: raporlar/PIPELINE_SPEC.md section 6r. Written with the registration and committed BEFORE it is run.

Question: does the reduction of short in-control run lengths by Phase I estimation (6q) carry over from q = 0.90 to an
AOI-like target of q = 0.99 (nominal FAR about 1 %), where a window holds far fewer expected alarms?

No benchmark data are used. Station FARs are drawn from the calibration law of the exchangeable case:
  f ~ Beta(N + 1 - r, r), r = ceil((N + 1) q), q = 0.99, N_cal in {100, 300}       (Delta = 0, primary)
  f ~ Beta with mean shifted by Delta = +0.5 pp and the same concentration N + 1   (Delta = +0.5 pp, secondary)
Acceptance (6l rule at q = 0.99, Table S1g): L = 2 %, delta_A = 0.05, M_ver = 400 for N = 100 and 1,000 for N = 300;
  weight w = P[Binom(M_ver, f) <= K_A]; each station x Phase I draw carries weight w / RPH.
Charts (definitions as 6p/6q): D0 laboratory limits from the calibration mixture at (N, q = 0.99); Phase I k-sigma
  p-chart; Phase I exact plug-in Binomial; D2 Beta-Binomial predictive (Jeffreys). Phase I x ~ Binom(n_I, f).
Designs: primary W = 200, n_I = 2,000; secondary W = 50, n_I = 500 (the q = 0.90 design unchanged).
Tuning: per (N, Delta, design), each chart's single parameter is set to the grid value with the smallest weighted median
  ANOS0 >= 5,000 images (grids as 6p). Outcome: weighted share of ANOS0 < 2,500 images, weighted median, parameter,
  expected acceptance. Shift: every station's FAR doubled (f -> 2f); weighted median over stations of the per-station
  median ANOS1, with the tuned parameters.
Decision rule (fixed before running): K1 if, in the primary design with Delta = 0, D0 short share - D2 short share
  >= 5 pp for both N_cal values; otherwise K2. Secondary design and Delta = +0.5 pp are descriptive.
Stations: 4,000 per (N, Delta), RPH = 200 Phase I draws each; numpy default_rng(61) for every (N, Delta, design) cell.
Self-check (before any output): at q = 0.90, N = 50, W = 50, the D0 limits of this script equal those of 6p
  (run_matched_anos0.table) for the 6p grid; the run aborts otherwise.
Output: experiments/gate_dj_stage34/low_far_6r.json
  python scripts/run_low_far_monitoring.py              # registered run (only after the 6r commit)
  python scripts/run_low_far_monitoring.py --selftest   # small synthetic check, writes nothing
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_w8_monitoring as w8   # noqa: E402
import run_acceptance_rule as AR     # noqa: E402

Q, L_SPEC, DELTA_A = 0.99, 0.02, 0.05
NCALS = (100, 300)
MVER = {100: 400, 300: 1000}
DELTAS = (0.0, 0.005)
DESIGNS = {"primary": (200, 2000), "secondary": (50, 500)}
NST, RPH, NOM, SHORT = 4000, 200, 5000.0, 2500.0
DGRID = np.logspace(-5, math.log10(0.3), 120)
KGRID = np.linspace(1.5, 6.0, 161)
METHODS = ("D0", "D_3sig", "D_plug", "D2")
GAP_PP = 5.0
OUT = os.path.join(HERE, "experiments", "gate_dj_stage34", "low_far_6r.json")


def beta_ab(n, q=Q):
    return AR.beta_params(n, q)


def k_accept(n):
    a, b = beta_ab(n)
    return AR.rule(MVER[n], a, b, L=L_SPEC, delta=DELTA_A)["K_A"]


def p_accept(f, m, ka):
    k = np.arange(m + 1)
    lc = np.array([math.lgamma(m + 1) - math.lgamma(i + 1) - math.lgamma(m - i + 1) for i in k])
    fc = np.clip(f, 1e-12, 1 - 1e-12)[:, None]
    lp = lc + k * np.log(fc) + (m - k) * np.log1p(-fc)
    return (np.exp(lp) * (k <= ka)).sum(axis=1)


def cdf_tables(f, W):
    k = np.arange(W + 1)
    lc = np.array([math.lgamma(W + 1) - math.lgamma(i + 1) - math.lgamma(W - i + 1) for i in k])
    fc = np.clip(f, 1e-12, 1 - 1e-12)[:, None]
    pmf = np.exp(lc + k * np.log(fc) + (W - k) * np.log1p(-fc))
    return np.concatenate([np.zeros((len(f), 1)), np.cumsum(pmf, axis=1)], axis=1)


def p_alarm(C, lcl, ucl, W):
    idx = np.arange(len(C))
    p = 1.0 - C[idx, np.minimum(ucl, W) + 1]
    return p + np.where(lcl >= 0, C[idx, np.maximum(lcl, 0) + 1], 0.0)


def arl(p, W):
    with np.errstate(divide="ignore"):
        return np.where(p > 0, W / p, np.inf)


class Tables:
    def __init__(self, W, n1, ncal, q=Q):
        self.W, self.n1 = W, n1
        self.mix = w8.calib_mixture_pmf(W, 0.0, ncal, q)
        self.bin = [w8.binom_pmf(W, x / n1) for x in range(n1 + 1)]
        self.bb = [w8.betabin_pmf(W, x + 0.5, n1 - x + 0.5) for x in range(n1 + 1)]
        self.cache = {}

    def limits(self, method, par):
        key = (method, float(par))
        if key in self.cache:
            return self.cache[key]
        W, n1 = self.W, self.n1
        if method == "D0":
            res = w8.limits(self.mix, 0.0, par)
        elif method in ("D_plug", "D2"):
            src = self.bin if method == "D_plug" else self.bb
            L = [w8.limits(src[x], par / 2, par / 2) for x in range(n1 + 1)]
            res = (np.array([l for l, _ in L]), np.array([u for _, u in L]))
        else:
            lo, hi = [], []
            for x in range(n1 + 1):
                ph = x / n1; sd = math.sqrt(W * ph * (1 - ph))
                hi.append(min(W, int(math.floor(W * ph + par * sd)))); lv = W * ph - par * sd
                lo.append(int(math.ceil(lv)) - 1 if lv > 0 else -1)
            res = (np.array(lo), np.array(hi))
        self.cache[key] = res
        return res


def anos(T, method, par, C, xs):
    nc, nr = xs.shape
    if method == "D0":
        lcl, ucl = T.limits(method, par)
        a = arl(p_alarm(C, np.full(nc, lcl), np.full(nc, ucl), T.W), T.W)
        return np.repeat(a[:, None], nr, axis=1)
    lo, hi = T.limits(method, par)
    out = np.empty((nc, nr))
    for j in range(nr):
        out[:, j] = arl(p_alarm(C, lo[xs[:, j]], hi[xs[:, j]], T.W), T.W)
    return out


def wmedian(v, w):
    o = np.argsort(v, kind="stable"); cw = np.cumsum(w[o]) / w.sum()
    return float(v[o][np.searchsorted(cw, 0.5)])


def tune(T, method, C, xs, wt):
    grid = KGRID if method == "D_3sig" else DGRID
    best = None
    for par in grid:
        a = anos(T, method, par, C, xs)
        med = wmedian(a.ravel(), wt.ravel())
        if med >= NOM and (best is None or med < best[1]):
            best = (float(par), med)
    return best


def stations(ncal, delta, n, rng):
    a, b = beta_ab(ncal)
    if delta == 0:
        return rng.beta(a, b, n)
    m = a / (a + b) + delta; c = a + b
    return rng.beta(m * c, (1 - m) * c, n)


def run_cell(ncal, delta, design, nst=NST, rph=RPH):
    W, n1 = DESIGNS[design]
    rng = np.random.default_rng(61)
    f = stations(ncal, delta, nst, rng)
    xs = rng.binomial(n1, f[:, None], (nst, rph))
    ka = k_accept(ncal); w = p_accept(f, MVER[ncal], ka)
    wt = np.repeat((w / rph)[:, None], rph, axis=1)
    T = Tables(W, n1, ncal)
    C0, C1 = cdf_tables(f, W), cdf_tables(np.minimum(2 * f, 1.0), W)
    res = {"N_cal": ncal, "delta_pp": 100 * delta, "W": W, "n_I": n1, "K_A": ka, "M_ver": MVER[ncal],
           "expected_acceptance_pct": 100 * float(w.mean()), "charts": {}}
    for m in METHODS:
        t = tune(T, m, C0, xs, wt)
        if t is None:
            res["charts"][m] = {"param": None, "note": "no grid value reaches the target"}
            continue
        par, med = t
        a0 = anos(T, m, par, C0, xs); a1 = anos(T, m, par, C1, xs)
        res["charts"][m] = {"param": par, "w_median_ANOS0": med,
                            "w_short_pct": 100 * float((wt * (a0 < SHORT)).sum() / wt.sum()),
                            "w_median_ANOS1_doubling": wmedian(np.median(a1, axis=1), w)}
    return res


def selfcheck():
    import run_matched_anos0 as P
    T = Tables(50, 500, 50, q=0.90)
    for par in P.DGRID:
        if tuple(P.table("D0", par)[50]) != tuple(T.limits("D0", par)):
            raise SystemExit(f"self-check failed: D0 limits differ from 6p at delta = {par}")
    print("self-check passed: D0 limits equal 6p at q = 0.90, N = 50, W = 50")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true"); args = ap.parse_args()
    selfcheck()
    if args.selftest:
        r = run_cell(100, 0.0, "secondary", nst=200, rph=20)
        print(json.dumps(r, indent=1, default=float)); print("selftest only, nothing written"); return
    out = {"design": "PIPELINE_SPEC 6r", "q": Q, "L": L_SPEC, "delta_A": DELTA_A, "cells": []}
    for design in DESIGNS:
        for ncal in NCALS:
            for delta in DELTAS:
                r = run_cell(ncal, delta, design); out["cells"].append(r)
                print(design, ncal, delta, {m: (v.get("w_short_pct"), v.get("w_median_ANOS0")) for m, v in r["charts"].items()}, flush=True)
    prim = [c for c in out["cells"] if c["W"] == 200 and c["delta_pp"] == 0]
    gaps = [c["charts"]["D0"].get("w_short_pct", float("nan")) - c["charts"]["D2"].get("w_short_pct", float("nan")) for c in prim]
    out["decision"] = {"gaps_pp": gaps, "class": "K1" if all(g >= GAP_PP for g in gaps) else "K2"}
    print(out["decision"])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
