"""
analyze_w8_monitoring.py -- W8: monitoring rule, ARL0/ARL1, two-sided limits, Phase I/II (GPU-free)
==================================================================================================
Pre-registration: raporlar/PIPELINE_SPEC.md par. 6i. Written with the pre-registration, committed BEFORE it is run.

Stream model (as E22, semi-analytic): label-free production stream; the observable is the flag rate. For a cell
(dataset, category, seed, detector) and condition c the per-image flag probability is
    f_c = pi * recall_c + (1 - pi) * FAR_c,  FAR_c / recall_c measured with the CLEAN calibration threshold
(conformal q = 0.9, N = 50) on condition c's test images. In control = clean (G2 data sets) / regular (MVTec AD 2).
Windows of W images; K = flagged count; alarm when K > UCL or (two-sided) K < LCL. Per-window alarm probability
p(f) is exact (binomial); run lengths are geometric in windows: ARL (images) = W / p(f).
Designs
  D0  calibration-only, one-sided (E22): K ~ mixture over FAR ~ Beta(N-k+1, k), f = pi0 + (1-pi0) FAR; UCL = (1-delta) quantile
  D1  calibration-only, two-sided: LCL = delta/2, UCL = 1 - delta/2 quantiles of the same mixture
  D2  Phase I/II, two-sided: after installation n1 images of the in-control stream are counted (x ~ Bin(n1, f_0),
      simulated R = 200 times per cell); Phase II limits from the predictive beta-binomial BetaBin(W, x + 1/2, n1 - x + 1/2)
      (Jeffreys) at delta/2 and 1 - delta/2 -> Phase I estimation uncertainty is included (Jensen et al. 2006).
Primary settings: W = 50, delta = 0.01 per window (nominal ARL0 = 100 windows = 5000 images), pi = pi0 = 0, n1 = 500.
Secondary: W = 100; pi = 0.02 (pi0 = 0.02); n1 = 200.
Conditions: G2 (VisA, KSDD2, MVTec; gain 0.6/0.8/1.25/1.5, gamma 0.7/1.4, blur 1/2, noise 5) for gate (LOO, z_vlm + z_lr),
DINOv3-HR, AnomalyDINO; MVTec AD 2 (overexposed, underexposed, shift_1..4) for the same detectors.
Pre-registered criteria (primary settings)
  C1  in-control: median conditional ARL0 of D2 >= 0.8 x nominal in each of VisA, KSDD2, MVTec, MVTec AD 2 (regular)
  C2  sensitivity: among (cell-mean) conditions with flag-rate change |f_c - f_0| >= 5 pp, the median ARL1 (images) of D2
      <= that of D0 in >= 75 % of (dataset, detector, condition) groups
  C3  two-sided blind spot: among groups whose mean flag rate DROPS by >= 2 pp, D2 detects within 10 windows with
      probability >= 50 % in >= 50 % of them (descriptive if fewer than 5 such groups)
Also reported: share of installations whose conditional ARL0 < 0.5 x nominal (D0, D1, D2).

  python scripts/analyze_w8_monitoring.py
"""
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_transfer_bias_e24 as e24  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = e24.RUN
Q, N_CAL = 0.9, 50
CONDS = ["gain:0.6", "gain:0.8", "gain:1.25", "gain:1.5", "gamma:0.7", "gamma:1.4", "blur:1", "blur:2", "noise:5"]
AD2_CONDS = ["overexposed", "underexposed", "shift_1", "shift_2", "shift_3", "shift_4"]
DETS = ("gate", "dinov3_hr", "anomalydino")
R_PHASE1 = 200


# ------------------------------------------------------------------ distributions
def binom_pmf(W, f):
    k = np.arange(W + 1)
    lg = np.array([math.lgamma(W + 1) - math.lgamma(i + 1) - math.lgamma(W - i + 1) for i in k])
    f = min(max(f, 1e-12), 1 - 1e-12)
    return np.exp(lg + k * math.log(f) + (W - k) * math.log(1 - f))


def betabin_pmf(W, a, b):
    k = np.arange(W + 1)
    lb = lambda x, y: math.lgamma(x) + math.lgamma(y) - math.lgamma(x + y)
    return np.array([math.exp(math.lgamma(W + 1) - math.lgamma(i + 1) - math.lgamma(W - i + 1) + lb(i + a, W - i + b) - lb(a, b)) for i in k])


def calib_mixture_pmf(W, pi0, n=N_CAL, q=Q, grid=4000):
    k = int(math.ceil((n + 1) * q - 1e-9)); a, b = n - k + 1, k
    u = (np.arange(grid) + 0.5) / grid
    lpdf = (a - 1) * np.log(u) + (b - 1) * np.log(1 - u) - (math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b))
    wgt = np.exp(lpdf) / grid
    pmf = np.zeros(W + 1)
    for fr, wg in zip(u, wgt):
        pmf += wg * binom_pmf(W, pi0 + (1 - pi0) * fr)
    return pmf / pmf.sum()


def limits(pmf, lo_tail, hi_tail):
    c = np.cumsum(pmf)
    ucl = int(np.searchsorted(c, 1 - hi_tail - 1e-15))          # smallest u with P(K <= u) >= 1 - hi_tail
    lcl = -1
    if lo_tail > 0:
        below = np.where(c <= lo_tail)[0]                         # largest l with P(K <= l) <= lo_tail -> alarm if K <= l
        lcl = int(below[-1]) if len(below) else -1
    return lcl, ucl                                               # alarm if K <= lcl or K > ucl


def p_alarm(W, f, lcl, ucl):
    pm = binom_pmf(W, f)
    return float(pm[ucl + 1:].sum() + (pm[:lcl + 1].sum() if lcl >= 0 else 0.0))


def arl_images(W, p):
    return float("inf") if p <= 0 else W / p


# ------------------------------------------------------------------ data
def scores(path):
    G = np.load(path, allow_pickle=True)
    out = {"y": G["y"], "gate": (e24.z(G["s_vlm_te"], G["s_vlm_cal"]) + e24.z(G["s_lr_te"], G["s_lr_cal"]),
                                 e24.z(G["s_vlm_cal"], G["s_vlm_cal"]) + e24.z(G["s_lr_cal"], G["s_lr_cal"])),
           "dinov3_hr": (np.asarray(G["d_te"], float), np.asarray(G["d_cal"], float))}
    return out


def ad_scores(path):
    if not os.path.exists(path):
        return None
    A = np.load(path, allow_pickle=True)
    return (np.asarray(A["d_te_all"], float), np.asarray(A["d_cal_all"], float))


def far_rec(te, cal, y, sel=None):
    t = e24.conformal(cal, Q); m = np.ones(len(y), bool) if sel is None else sel
    n, d = m & (y == 0), m & (y == 1)
    return (float((te[n] > t).mean()) if n.any() else float("nan"), float((te[d] > t).mean()) if d.any() else float("nan"))


def load_g2(ds):
    """cells[(cat, seed, det)] = {cond: (FAR, recall)} with 'clean' as in-control."""
    base = os.path.join(HERE, "experiments")
    cells = {}
    conds = [("clean", "")] + [(c, "_pert-" + c.replace(":", "")) for c in CONDS]
    for cname, suf in conds:
        gdir = os.path.join(base, "cascade_final", f"{ds}_{RUN}{suf}", "scores")
        adir = os.path.join(base, "cascade_ad_stage2", f"{ds}_{RUN}_anomalydino{suf}", "scores")
        for f in glob.glob(os.path.join(gdir, "*.npz")):
            k = os.path.basename(f)[:-4]; cat, seed = k.rsplit("_seed", 1)
            S = scores(f); y = S["y"]
            for det in ("gate", "dinov3_hr"):
                cells.setdefault((cat, int(seed), det), {})[cname] = far_rec(*S[det], y)
            A = ad_scores(os.path.join(adir, k + ".npz"))
            if A is not None:
                cells.setdefault((cat, int(seed), "anomalydino"), {})[cname] = far_rec(*A, y)
    return cells


def load_ad2():
    cells = {}
    for (cat, seed), C in e24.load("mvtec_ad2_val").items():
        for det, (te, cal) in C["det"].items():
            d = {}
            for t in ["regular"] + AD2_CONDS:
                sel = C["tags"] == t
                if (sel & (C["y"] == 0)).any():
                    d["clean" if t == "regular" else t] = far_rec(te, cal, C["y"], sel)
            cells[(cat, seed, det)] = d
    return cells


# ------------------------------------------------------------------ evaluation
def evaluate(cells, W, delta, pi, n1, rng):
    pmf0 = calib_mixture_pmf(W, pi)
    D0 = limits(pmf0, 0.0, delta); D1 = limits(pmf0, delta / 2, delta / 2)
    nominal = W / delta
    arl0 = {"D0": [], "D1": [], "D2": []}; groups = {}
    for (cat, seed, det), d in cells.items():
        if "clean" not in d or not np.isfinite(d["clean"][0]):
            continue
        fr0, rc0 = d["clean"]; f0 = pi * (rc0 if np.isfinite(rc0) else 1.0) + (1 - pi) * fr0
        arl0["D0"].append(arl_images(W, p_alarm(W, f0, *D0))); arl0["D1"].append(arl_images(W, p_alarm(W, f0, *D1)))
        lims2 = []
        for x in rng.binomial(n1, f0, R_PHASE1):
            l2 = limits(betabin_pmf(W, x + 0.5, n1 - x + 0.5), delta / 2, delta / 2); lims2.append(l2)
            arl0["D2"].append(arl_images(W, p_alarm(W, f0, *l2)))
        for c, (fr, rc) in d.items():
            if c == "clean" or not np.isfinite(fr):
                continue
            fc = pi * (rc if np.isfinite(rc) else 1.0) + (1 - pi) * fr
            g = groups.setdefault((det, c), {"df": [], "D0": [], "D2": [], "det10_D2": []})
            g["df"].append(fc - f0)
            g["D0"].append(arl_images(W, p_alarm(W, fc, *D0)))
            p2 = [p_alarm(W, fc, *l2) for l2 in lims2[:50]]
            g["D2"].append(float(np.median([arl_images(W, p) for p in p2])))
            g["det10_D2"].append(float(np.mean([1 - (1 - p) ** 10 for p in p2])))
    s_arl0 = {k: {"median": float(np.median(v)), "share_lt_half_nominal": float(np.mean(np.array(v) < 0.5 * nominal))}
              for k, v in arl0.items() if v}
    s_groups = {f"{det}|{c}": {"mean_df_pp": 100 * float(np.mean(g["df"])), "median_ARL1_D0": float(np.median(g["D0"])),
                               "median_ARL1_D2": float(np.median(g["D2"])), "p_detect_10w_D2": float(np.mean(g["det10_D2"]))}
                for (det, c), g in groups.items()}
    return {"limits_D0": D0, "limits_D1": D1, "nominal_ARL0_images": nominal, "ARL0": s_arl0, "groups": s_groups}


def main():
    data = {ds: load_g2(ds) for ds in ("visa", "ksdd2", "mvtec")}
    data["mvtec_ad2"] = load_ad2()
    settings = {"primary": (50, 0.01, 0.0, 500), "W100": (100, 0.01, 0.0, 500), "pi2": (50, 0.01, 0.02, 500), "n1_200": (50, 0.01, 0.0, 200)}
    res = {"design": "PIPELINE_SPEC 6i", "settings": {}}
    for name, (W, delta, pi, n1) in settings.items():
        res["settings"][name] = {}
        for ds, cells in data.items():
            r = evaluate(cells, W, delta, pi, n1, np.random.default_rng(8))
            res["settings"][name][ds] = r
            a = r["ARL0"]
            print(f"[{name}] {ds:9s} nominal ARL0 {r['nominal_ARL0_images']:.0f} | median ARL0 D0 {a['D0']['median']:.0f} "
                  f"D1 {a['D1']['median']:.0f} D2 {a['D2']['median']:.0f} | <half nominal: D0 {100*a['D0']['share_lt_half_nominal']:.0f}% "
                  f"D2 {100*a['D2']['share_lt_half_nominal']:.0f}%", flush=True)
    P = res["settings"]["primary"]; nom = 50 / 0.01
    c1 = {ds: P[ds]["ARL0"]["D2"]["median"] >= 0.8 * nom for ds in P}
    big = [(ds, k, g) for ds in P for k, g in P[ds]["groups"].items() if abs(g["mean_df_pp"]) >= 5]
    c2_pct = float(np.mean([g["median_ARL1_D2"] <= g["median_ARL1_D0"] for *_, g in big]) * 100) if big else float("nan")
    drops = [(ds, k, g) for ds in P for k, g in P[ds]["groups"].items() if g["mean_df_pp"] <= -2]
    c3_pct = float(np.mean([g["p_detect_10w_D2"] >= 0.5 for *_, g in drops]) * 100) if drops else float("nan")
    res["criteria"] = {"C1_D2_median_ARL0_ge_0.8_nominal": c1, "C1_pass": all(c1.values()),
                       "C2_n_groups": len(big), "C2_pct_D2_le_D0": c2_pct, "C2_pass": (c2_pct >= 75) if big else None,
                       "C3_n_groups": len(drops), "C3_pct_detect": c3_pct,
                       "C3_pass": (c3_pct >= 50) if len(drops) >= 5 else "descriptive (fewer than 5 groups)",
                       "C3_groups": [f"{ds}|{k} ({g['mean_df_pp']:+.1f} pp, P10={g['p_detect_10w_D2']:.2f})" for ds, k, g in drops]}
    print("\nCRITERIA:", json.dumps(res["criteria"], indent=1))
    out = os.path.join(HERE, "experiments", "w8", "w8_monitoring.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1, default=float); print("saved", out)


if __name__ == "__main__":
    main()
