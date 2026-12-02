"""
analyze_threshold_methods.py -- E21: threshold calibration methods and calibration-set size (GPU-free)
=====================================================================================================
Uses the saved score files (gate: run_cascade_final.py; Stage-2: run_cascade_ad_stage2.py) and compares
how different ways of turning N normal calibration scores into a threshold behave on the held-out test
normals (realised false-alarm rate, FAR) and test anomalies (recall).

Threshold methods (target: nominal FAR 1 - q, q = 0.90)
  lin_quantile   our rule: linear-interpolation quantile of the N calibration scores (numpy default)
  conformal      split-conformal order statistic X_(ceil((N+1)q)) (finite-sample guarantee E[FAR] <= 1-q)
  gaussian       mu + z_q * sigma (parametric, normality assumption)
  max_cal        maximum calibration score ("no false alarm on the reference images")
  pac            smallest order statistic X_(k) with P(FAR > p_max) <= delta under the Beta(N-k+1, k) model
  oracle_youden  threshold chosen ON THE TEST SET (max TPR - FPR): optimistic reference, not deployable

Analytic model (exchangeable scores): the order statistic of fractional rank r has FAR ~ Beta(N-r+1, r).
Observed per-(category, seed) FAR additionally contains binomial noise from the finite number of test
normals n_t; the predicted spread therefore is Var = Var_Beta + E[FAR(1-FAR)] / n_t (reported separately).

Also:
  * calibration-set size sweep (N = 10..50, random subsets of the 50 LOO calibration scores, z-normalisation
    refitted on the subset) for the gate score -- the reference bank itself stays at 50 images (caveat)
  * MVTec AD 2: FAR on regular-lighting test normals vs each shifted lighting condition

  python scripts/analyze_threshold_methods.py --datasets mvtec visa ksdd2 mvtec_ad2_val
"""
import argparse
import glob
import json
import math
import os
import pickle

import numpy as np
try:
    from scipy import stats
except ImportError:                     # numpy/stdlib fallback for the two functions used here (identical values)
    import statistics as _st

    class _Beta:
        @staticmethod
        def sf(x, a, b):
            """P(X > x), X ~ Beta(a, b) with integer a, b: = P(Binomial(a+b-1, x) <= a-1)."""
            a, b = int(round(a)), int(round(b)); n = a + b - 1
            return float(sum(math.comb(n, j) * x ** j * (1 - x) ** (n - j) for j in range(a)))

    class _Norm:
        @staticmethod
        def ppf(q):
            return _st.NormalDist().inv_cdf(q)

    class stats:                         # noqa: N801
        beta = _Beta()
        norm = _Norm()

HERE = os.path.dirname(os.path.abspath(__file__))
LIGHT = ("overexposed", "underexposed", "shift_1", "shift_2", "shift_3", "shift_4", "regular")


def load_from_dirs(ds):
    base = os.path.join(HERE, "experiments", "cascade_final", f"{ds}_oc_ViT_B_16_SigLIP2_256_webli_lr320", "scores")
    adb = os.path.join(HERE, "experiments", "cascade_ad_stage2", f"{ds}_oc_ViT_B_16_SigLIP2_256_webli_lr320_anomalydino", "scores")
    D = {}
    for f in sorted(glob.glob(os.path.join(base, "*.npz"))):
        k = os.path.basename(f)[:-4]; cat, seed = k.rsplit("_seed", 1)
        G = np.load(f, allow_pickle=True); r = {x: G[x] for x in G.files}
        fa = os.path.join(adb, k + ".npz")
        if os.path.exists(fa):
            A = np.load(fa, allow_pickle=True)
            r.update({x: A[x] for x in A.files if x.startswith("d_")})
        D[(cat, int(seed))] = r
    return D


def zfit(c):
    return float(np.mean(c)), max(float(np.std(c, ddof=1)), 1e-6)


def gate_scores(r, idx=None):
    """Joint gate: calibration (LOO) and test scores; z-normalisation fitted on the (sub)set of calibration images."""
    sv, sl = r["s_vlm_cal"], r["s_lr_cal"]
    if idx is not None:
        sv, sl = sv[idx], sl[idx]
    (mv, dv), (ml, dl) = zfit(sv), zfit(sl)
    cal = (sv - mv) / dv + (sl - ml) / dl
    te = (r["s_vlm_te"] - mv) / dv + (r["s_lr_te"] - ml) / dl
    return cal, te


def score_sets(r):
    out = {"gate": gate_scores(r), "stage2_dinov3": (r["d_cal"], r["d_te"])}
    if "d_cal_all" in r:
        out["stage2_anomalydino"] = (r["d_cal_all"], r["d_te_all"])
    return out


def pac_rank(n, p_max, delta):
    """Smallest 1-based rank k with P(Beta(n-k+1, k) > p_max) <= delta; None if even the maximum fails."""
    for k in range(1, n + 1):
        if stats.beta.sf(p_max, n - k + 1, k) <= delta:
            return k
    return None


def thresholds(cal, te, y, q, p_max, delta):
    c = np.sort(cal); n = len(c)
    k_conf = min(n, int(math.ceil((n + 1) * q)))
    k_pac = pac_rank(n, p_max, delta)
    th = {"lin_quantile": float(np.quantile(cal, q)),
          "conformal": float(c[k_conf - 1]),
          "gaussian": float(np.mean(cal) + stats.norm.ppf(q) * np.std(cal, ddof=1)),
          "max_cal": float(c[-1]),
          "pac": float(c[k_pac - 1]) if k_pac else float("inf")}
    # oracle on the test set (not deployable): max TPR - FPR
    cand = np.unique(te)
    best, bt = -1.0, cand[0]
    pos, neg = te[y == 1], te[y == 0]
    for t in cand:
        j = (pos > t).mean() - (neg > t).mean()
        if j > best:
            best, bt = j, t
    th["oracle_youden"] = float(bt)
    return th


def beta_far(n, q, kind):
    """Mean and SD of FAR for linear quantile (fractional rank) or conformal rank."""
    r = (n - 1) * q + 1 if kind == "lin_quantile" else min(n, math.ceil((n + 1) * q))
    a, b = n - r + 1, r
    return a / (a + b), math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))


def light_tag(name):
    s = name.lower()
    return next((t for t in LIGHT if t in s), "regular")


def analyse(ds, D, q, p_max, delta, n_sweep, n_sub, rng):
    keys = sorted(D)
    rows = []
    for k in keys:
        r = D[k]; y = r["y"]
        normal = y == 0
        groups = {"all_normals": normal}
        if ds.startswith("mvtec_ad2"):
            tags = np.array([light_tag(x) for x in r["names"]])
            groups = {"regular": normal & (tags == "regular")}
            for t in LIGHT[:-1]:
                g = normal & (tags == t)
                if g.any():
                    groups[t] = g
            groups["shifted_all"] = normal & (tags != "regular")
        for sname, (cal, te) in score_sets(r).items():
            th = thresholds(cal, te, y, q, p_max, delta)
            for m, t in th.items():
                rec = {"cat": k[0], "seed": k[1], "score": sname, "method": m,
                       "recall": float((te[y == 1] > t).mean() * 100) if (y == 1).any() else float("nan")}
                for g, msk in groups.items():
                    rec[f"far_{g}"] = float((te[msk] > t).mean() * 100) if msk.any() else float("nan")
                    rec[f"n_{g}"] = int(msk.sum())
                rows.append(rec)
    # aggregate
    agg = {}
    ref_group = "regular" if ds.startswith("mvtec_ad2") else "all_normals"
    for sname in sorted({x["score"] for x in rows}):
        for m in ["lin_quantile", "conformal", "gaussian", "pac", "max_cal", "oracle_youden"]:
            R = [x for x in rows if x["score"] == sname and x["method"] == m]
            if not R:
                continue
            far = np.array([x[f"far_{ref_group}"] for x in R]); nt = np.array([x[f"n_{ref_group}"] for x in R])
            ok = ~np.isnan(far)
            e = {"far_mean": float(far[ok].mean()), "far_sd": float(far[ok].std(ddof=1)),
                 "p_far_gt_pmax": float((far[ok] > p_max * 100).mean()),
                 "recall_mean": float(np.nanmean([x["recall"] for x in R])),
                 "n_cells": int(ok.sum())}
            # category-mean FAR per seed, then over seeds (Type A view)
            seeds = sorted({x["seed"] for x in R})
            per_seed = [np.nanmean([x[f"far_{ref_group}"] for x in R if x["seed"] == s]) for s in seeds]
            e["far_catmean_seed_sd"] = float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0
            if m in ("lin_quantile", "conformal"):
                ncal = len(D[keys[0]]["s_vlm_cal"]) if sname == "gate" else len(D[keys[0]]["d_cal"])
                mu, sd = beta_far(ncal, q, m)
                binom = float(np.mean((mu * (1 - mu)) / nt[ok]))
                e["theory_far_mean"] = mu * 100
                e["theory_far_sd_beta"] = sd * 100
                e["theory_far_sd_beta_plus_binomial"] = math.sqrt(sd ** 2 + binom) * 100
            if ds.startswith("mvtec_ad2"):
                gkeys = sorted({g for x in R for g in x if g.startswith("far_") and g != f"far_{ref_group}"})
                for g in gkeys:
                    v = np.array([x.get(g, np.nan) for x in R], dtype=float)
                    e[g.replace("far_", "far_mean_")] = float(np.nanmean(v))
            agg[f"{sname}/{m}"] = e
    # calibration-set size sweep (gate, linear quantile)
    sweep = {}
    for n in n_sweep:
        far_all = []
        for k in keys:
            r = D[k]; y = r["y"]; normal = y == 0
            if ds.startswith("mvtec_ad2"):
                tags = np.array([light_tag(x) for x in r["names"]]); normal = normal & (tags == "regular")
            N = len(r["s_vlm_cal"])
            for _ in range(n_sub if n < N else 1):
                idx = rng.choice(N, n, replace=False) if n < N else np.arange(N)
                cal, te = gate_scores(r, idx)
                far_all.append(((te[normal] > np.quantile(cal, q)).mean() * 100, int(normal.sum())))
        f = np.array([a for a, _ in far_all]); nt = np.array([b for _, b in far_all])
        mu, sd = beta_far(n, q, "lin_quantile")
        sweep[str(n)] = {"far_mean": float(f.mean()), "far_sd": float(f.std(ddof=1)),
                         "theory_mean": mu * 100, "theory_sd_beta": sd * 100,
                         "theory_sd_beta_plus_binomial": math.sqrt(sd ** 2 + float(np.mean(mu * (1 - mu) / nt))) * 100}
    return {"dataset": ds, "q": q, "p_max": p_max, "delta": delta, "reference_normals": ref_group,
            "methods": agg, "n_sweep_gate_lin_quantile": sweep}


def required_n(p, d):
    """Calibration images needed for SD(FAR) ~= d at nominal FAR p: N ~ p(1-p)/d^2 - 2."""
    return int(math.ceil(p * (1 - p) / d ** 2 - 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["mvtec", "visa", "ksdd2", "mvtec_ad2_val"])
    ap.add_argument("--q", type=float, default=0.90)
    ap.add_argument("--p_max", type=float, default=0.15)
    ap.add_argument("--delta", type=float, default=0.10)
    ap.add_argument("--n_sweep", nargs="+", type=int, default=[10, 20, 30, 40, 50])
    ap.add_argument("--n_sub", type=int, default=20)
    ap.add_argument("--bundle", default="")
    ap.add_argument("--out", default=os.path.join(HERE, "experiments", "threshold_methods", "e21_threshold_methods.json"))
    args = ap.parse_args()
    B = pickle.load(open(args.bundle, "rb")) if args.bundle else None
    res = {"design_table_required_N": {f"p={p},sd={d}": required_n(p, d) for p in (0.05, 0.10) for d in (0.01, 0.02, 0.03, 0.05)},
           "pac_rank_N50": pac_rank(50, args.p_max, args.delta), "results": []}
    for ds in args.datasets:
        D = B[ds] if B else load_from_dirs(ds)
        r = analyse(ds, D, args.q, args.p_max, args.delta, args.n_sweep, args.n_sub, np.random.default_rng(7))
        res["results"].append(r)
        print(f"\n== {ds}  (reference normals: {r['reference_normals']})")
        for k, e in r["methods"].items():
            th = f" | theory {e['theory_far_mean']:.2f} +- {e['theory_far_sd_beta']:.2f} (incl. binomial {e['theory_far_sd_beta_plus_binomial']:.2f})" if "theory_far_mean" in e else ""
            sh = ""
            if "far_mean_shifted_all" in e:
                sh = f" | shifted FAR {e['far_mean_shifted_all']:.1f}"
            print(f"  {k:<34} FAR {e['far_mean']:5.2f} +- {e['far_sd']:5.2f} P(FAR>{args.p_max*100:.0f}%)={e['p_far_gt_pmax']:.2f} "
                  f"recall {e['recall_mean']:5.1f}{th}{sh}")
        print("  N sweep (gate, lin_quantile):", {n: (round(v["far_mean"], 2), round(v["far_sd"], 2), round(v["theory_mean"], 2),
                                                     round(v["theory_sd_beta_plus_binomial"], 2)) for n, v in r["n_sweep_gate_lin_quantile"].items()})
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    print("\nrequired N:", res["design_table_required_N"], " PAC rank (N=50):", res["pac_rank_N50"])
    print(f"Saved -> {args.out}")
