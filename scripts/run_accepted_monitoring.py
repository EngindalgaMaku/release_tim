"""
run_accepted_monitoring.py -- 6q: Stage 4 monitoring restricted to stations accepted at Stage 2 (acceptance-conditioned 6p)
==========================================================================================================================
Pre-registration: raporlar/PIPELINE_SPEC.md section 6q. Written with the registration, committed BEFORE it is run on data.

Question: does the reduction of short in-control run lengths by Phase I estimation (6p) persist when only stations that
pass the Stage 2 acceptance rule (6l: K <= K_A, M_ver = 150, L = 15 %, delta_A = 0.05) are monitored?

Unchanged from 6p (functions imported from run_matched_anos0.py): W = 50, n_I = 500, pi = 0; charts D0, Phase I k-sigma
p-chart, Phase I exact plug-in Binomial, D2 Beta-Binomial; grids; data and loaders (VisA, KSDD2, MVTec AD with disjoint
Gate N = 30; MVTec AD 2 Gate LOO); 200 paired Phase I draws per station (default_rng(42) per dataset); R0 threshold.

New: acceptance weight w_i = P[Binom(150, f_i) <= K_A(N_i, 150)], from run_acceptance_rule.rule (prior Beta(N + 1 - r, r)).
Each station x Phase I draw carries weight w_i / 200. Weighted median = smallest value whose cumulative weight >= 1/2.
  (A) primary  : f_i = measured clean FAR (as 6p); every chart re-tuned on the accepted (weighted) population to the
                 smallest grid value with weighted median ANOS0 >= 5,000; report parameter, weighted median, weighted
                 share ANOS0 < 2,500, expected acceptance rate.
  (B) secondary: 6p parameters unchanged, weighted share (already computed in the 16 Dec review; not pre-registered).
  (C) sensitivity: FAR uncertainty. Per cell k_i alarms among n_i test normals; 200 realizations per cell with
                 f* ~ Beta(k_i + 0.5, n_i - k_i + 0.5) and an independent Phase I draw x ~ Binom(500, f*) each
                 (default_rng(43) per dataset); acceptance weight recomputed from f*; (A) repeated on the pooled
                 realizations.
  Shift groups (|mean delta f| >= 5 pp, as 6p): per-cell median ANOS1 over Phase I draws, then acceptance-weighted
                 median over cells, with the (A) parameters; share of groups where D2 is at least as fast.
Decision rule (fixed before running): K1 if, in (A), D0 short share - D2 short share >= 5 pp in every dataset, else K2.
  (C) supports (A) iff it gives the same K1/K2 classification.
Amendment 6q-d1 (16 Dec 2026, before the second run): cells are processed in sorted key order (category, seed,
  detector), because 6p assigned Phase I draws in unsorted directory order, which cannot be recovered. Self-check:
  D0 (order-independent) must reproduce 6p exactly (parameter, median, short share); for the Phase I charts the tuned
  parameter must equal 6p, and median and short share are reported next to 6p without a pass/fail tolerance.
  The run aborts if the self-check fails.
Output: experiments/gate_dj_stage34/accepted_monitoring_6q.json
  python scripts/run_accepted_monitoring.py            # data run (only after the 6q commit)
  python scripts/run_accepted_monitoring.py --selftest # synthetic data only, no experiment files touched
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_matched_anos0 as P          # noqa: E402  (6p chart definitions, grids, tuning)
import run_acceptance_rule as AR       # noqa: E402  (6l acceptance rule)

M_VER, RPH, NOM, SHORT = 150, P.RPH, P.NOM, 0.5 * P.NOM
GAP_PP = 5.0
METHODS = P.METHODS


# ------------------------------------------------------------------ acceptance
_KA = {}


def k_accept(n):
    if n not in _KA:
        a, b = AR.beta_params(n)
        _KA[n] = AR.rule(M_VER, a, b)["K_A"]
    return _KA[n]


_K = np.arange(M_VER + 1)
_LC = np.array([math.lgamma(M_VER + 1) - math.lgamma(k + 1) - math.lgamma(M_VER - k + 1) for k in _K])


def p_accept(f, ka, chunk=20000):
    """P[Binom(M_VER, f) <= ka], vectorised over f (ka scalar or array of the same length)."""
    f = np.asarray(f, float).ravel(); ka = np.broadcast_to(np.asarray(ka), f.shape).ravel()
    out = np.empty(len(f))
    for s in range(0, len(f), chunk):
        fc, kc = f[s:s + chunk, None], ka[s:s + chunk, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            lp = _LC + np.where(_K == 0, 0.0, _K * np.log(fc)) + np.where(_K == M_VER, 0.0, (M_VER - _K) * np.log1p(-fc))
        out[s:s + chunk] = (np.exp(lp) * (_K <= kc)).sum(axis=1)
    return out


# ------------------------------------------------------------------ flat (per-realization) chart evaluation
def anos_flat(method, par, C, ncal, x):
    """ANOS0/1 per realization. C: (R, W+2) cdf tables; ncal, x: (R,) int arrays."""
    T = P.table(method, par)
    if method == "D0":
        lcl = np.array([T[n][0] for n in ncal]); ucl = np.array([T[n][1] for n in ncal])
    else:
        lcl, ucl = T[0][x], T[1][x]
    return P.arl(P.p_alarm(C, lcl, ucl))


def wmedian(a, w):
    o = np.argsort(a, kind="stable"); cw = np.cumsum(w[o])
    return float(a[o][np.searchsorted(cw, 0.5 * cw[-1] - 1e-12)])


def wshare(a, w):
    return float((w * (a < SHORT)).sum() / w.sum() * 100)


def tune_w(method, C, ncal, x, w):
    grid = P.KGRID if method == "D_3sig" else P.DGRID
    best = None
    for par in grid:
        med = wmedian(anos_flat(method, par, C, ncal, x), w)
        if med >= NOM and (best is None or med < best[1]):
            best = (float(par), med)
    return best


def evaluate(C, ncal, x, w, fixed=None):
    out = {}
    for m in METHODS:
        if fixed is None:
            par, med = tune_w(m, C, ncal, x, w)
        else:
            par = fixed[m]; med = wmedian(anos_flat(m, par, C, ncal, x), w)
        a = anos_flat(m, par, C, ncal, x)
        out[m] = {"param": par, "wmedian_ANOS0": med, "short_pct": wshare(a, w)}
    return out


# ------------------------------------------------------------------ per dataset
def run_ds(name, cells, gate_n, nnorm, p6):
    cells = dict(sorted(cells.items()))                     # 6q-d1: fixed cell order
    keys, f0, ncal, xs = P.stations(cells, gate_n, np.random.default_rng(42))
    C0 = np.stack([P.cdf_table(f) for f in f0])
    res = {"n_cells": len(keys)}

    # self-check (6q-d1): unweighted 6p reproduction with 6p's own tuning
    sc = {}
    for m in METHODS:
        par, med = P.tune(m, C0, ncal, xs)
        sh = float((P.anos(m, par, C0, ncal, xs) < SHORT).mean() * 100)
        ref = p6["charts"][m]
        sc[m] = {"param": par, "median_ANOS0": med, "short_pct": sh,
                 "6p_param": ref["param"], "6p_median_ANOS0": ref["median_ANOS0"], "6p_short_pct": ref["short_pct"]}
        ok = abs(par - ref["param"]) < 1e-9
        if m == "D0":
            ok = ok and abs(med - ref["median_ANOS0"]) < 1e-6 and abs(sh - ref["short_pct"]) < 1e-9
        if not ok:
            sys.exit(f"SELF-CHECK FAILED {name} {m}: {sc[m]}")
    res["selfcheck_6p"] = sc

    ka = np.array([k_accept(int(n)) for n in ncal])
    wc = p_accept(f0, ka)                                    # acceptance probability per cell
    res["K_A"] = {str(int(n)): k_accept(int(n)) for n in sorted(set(ncal.tolist()))}
    res["expected_accept_pct"] = float(wc.mean() * 100)

    # flatten cells x RPH
    R_ = len(keys) * RPH
    Cf = np.repeat(C0, RPH, axis=0); nf = np.repeat(ncal, RPH); xf = xs.reshape(-1); wf = np.repeat(wc, RPH) / RPH
    res["A"] = evaluate(Cf, nf, xf, wf)
    res["B"] = evaluate(Cf, nf, xf, wf, fixed={m: p6["charts"][m]["param"] for m in METHODS})

    # (C) FAR uncertainty
    rng = np.random.default_rng(43)
    n_i = np.array([nnorm[(k[0], k[1])] for k in keys]); k_i = np.rint(f0 * n_i).astype(int)
    assert np.all(np.abs(k_i / n_i - f0) < 1e-9), "alarm counts inconsistent with FAR"
    fs = np.stack([rng.beta(k + 0.5, n - k + 0.5, RPH) for k, n in zip(k_i, n_i)])       # (cells, RPH)
    xc = rng.binomial(P.N1, fs)
    fsf = fs.reshape(-1)
    Cc = np.stack([P.cdf_table(f) for f in fsf])
    wcc = p_accept(fsf, np.repeat(ka, RPH)) / RPH
    res["C"] = evaluate(Cc, nf, xc.reshape(-1), wcc)
    res["C_expected_accept_pct"] = float(wcc.sum() / len(keys) * 100)
    res["n_cells_f0_zero"] = int((f0 == 0).sum())

    # shift groups with (A) parameters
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
        idx = np.array([i for i, _, _ in lst])
        C1 = np.repeat(np.stack([P.cdf_table(fr) for *_, fr in lst]), RPH, axis=0)
        g = {"det": det, "cond": c, "mean_df_pp": 100 * float(np.mean([d for _, d, _ in lst]))}
        for m in METHODS:
            a = anos_flat(m, res["A"][m]["param"], C1, np.repeat(ncal[idx], RPH), xs[idx].reshape(-1)).reshape(len(idx), RPH)
            g[m] = wmedian(np.median(a, axis=1), wc[idx])
        gout.append(g)
    res["groups"] = gout
    print(f"{name:10s} acc {res['expected_accept_pct']:.1f}% | " + " | ".join(
        f"{m}: A {res['A'][m]['short_pct']:.1f}% B {res['B'][m]['short_pct']:.1f}% C {res['C'][m]['short_pct']:.1f}%"
        for m in METHODS), flush=True)
    return res


def classify(ds_res, key):
    gaps = {d: r[key]["D0"]["short_pct"] - r[key]["D2"]["short_pct"] for d, r in ds_res.items()}
    return ("K1" if all(g >= GAP_PP for g in gaps.values()) else "K2"), gaps


def normals_g2(ds):
    out = {}
    import glob
    gdir = os.path.join(P.w8.HERE, "experiments", "cascade_final", f"{ds}_{P.w8.RUN}", "scores")
    for f in glob.glob(os.path.join(gdir, "*.npz")):
        k = os.path.basename(f)[:-4]; cat, seed = k.rsplit("_seed", 1)
        out[(cat, int(seed))] = int((np.load(f, allow_pickle=True)["y"] == 0).sum())
    return out


def normals_ad2():
    return {(cat, seed): int(((C["tags"] == "regular") & (C["y"] == 0)).sum())
            for (cat, seed), C in P.w8.e24.load("mvtec_ad2_val").items()}


def main():
    p6 = json.load(open(os.path.join(P.R.OUTDIR, "matched_anos0_6p.json")))["datasets"]
    out = {"design": "PIPELINE_SPEC 6q", "M_ver": M_VER, "nominal_median_ANOS0": NOM, "gap_pp": GAP_PP, "datasets": {}}
    ad2, n_ad2 = P.w8.load_ad2(), normals_ad2()            # before the 6m loader, as 6p
    P.R.install()
    for ds in ("visa", "ksdd2", "mvtec"):
        out["datasets"][ds] = run_ds(ds, P.w8.load_g2(ds), P.R.N_DJ, normals_g2(ds), p6[ds])
    out["datasets"]["mvtec_ad2"] = run_ds("mvtec_ad2", ad2, 50, n_ad2, p6["mvtec_ad2"])
    D = out["datasets"]
    out["decision_A"], out["gaps_A_pp"] = classify(D, "A")
    out["decision_C"], out["gaps_C_pp"] = classify(D, "C")
    out["C_supports_A"] = out["decision_A"] == out["decision_C"]
    G = [g for d in D.values() for g in d["groups"]]
    out["groups_summary"] = {"n_groups": len(G),
                             "median_ANOS1": {m: float(np.median([g[m] for g in G])) for m in METHODS},
                             "pct_D2_le": {m: float(np.mean([g["D2"] <= g[m] for g in G]) * 100) for m in METHODS if m != "D2"}}
    print(json.dumps({k: out[k] for k in ("decision_A", "gaps_A_pp", "decision_C", "gaps_C_pp", "C_supports_A")}, indent=1))
    with P.R._open(os.path.join(P.R.OUTDIR, "accepted_monitoring_6q.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=float)


def selftest():
    """Synthetic stations only: checks weighting, tuning and that uniform weights give 6p-style results."""
    rng = np.random.default_rng(0)
    f0 = np.clip(rng.beta(5, 46, 60), 0, 1); ncal = np.full(60, 50)
    xs = np.stack([rng.binomial(P.N1, f, RPH) for f in f0])
    C0 = np.stack([P.cdf_table(f) for f in f0])
    Cf, nf, xf = np.repeat(C0, RPH, axis=0), np.repeat(ncal, RPH), xs.reshape(-1)
    one = np.ones(len(xf))
    a = anos_flat("D2", 0.02, Cf, nf, xf).reshape(60, RPH)
    b = P.anos("D2", 0.02, C0, ncal, xs)
    assert np.allclose(a, b), "flat ANOS differs from 6p ANOS"
    a0 = anos_flat("D0", 0.05, Cf, nf, xf).reshape(60, RPH)
    assert np.allclose(a0, P.anos("D0", 0.05, C0, ncal, xs)), "flat D0 differs"
    assert wmedian(np.array([1., 2., 3., np.inf]), np.array([1., 1., 1., 1.])) == 2.0
    assert wmedian(np.array([1., 2., 3.]), np.array([0., 0., 1.])) == 3.0
    ka = k_accept(50); assert ka == 17, ka
    assert k_accept(30) >= 0
    w = p_accept(f0, ka)
    assert np.all((w >= 0) & (w <= 1)) and w[np.argmax(f0)] <= w[np.argmin(f0)]
    pacc = float(p_accept(np.array([0.10]), ka)[0]); exact = sum(math.comb(150, k) * .1**k * .9**(150 - k) for k in range(18))
    assert abs(pacc - exact) < 1e-12
    assert abs(p_accept(np.array([0.0]), ka)[0] - 1.0) < 1e-12 and p_accept(np.array([0.5]), -1)[0] == 0.0
    r1 = evaluate(Cf, nf, xf, one)
    r2 = evaluate(Cf, nf, xf, np.repeat(w, RPH) / RPH)
    for m in METHODS:
        assert r1[m]["wmedian_ANOS0"] >= NOM and r2[m]["wmedian_ANOS0"] >= NOM
    print("selftest OK", {m: (round(r1[m]["short_pct"], 1), round(r2[m]["short_pct"], 1)) for m in METHODS})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true")
    selftest() if ap.parse_args().selftest else main()
