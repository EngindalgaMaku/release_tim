"""
w5_numbers.py -- W5 step 2: numbers for the metrological framework (GPU-free; descriptive re-analysis of existing scores)
=====================================================================================================================
Framework (raporlar/W5_OLCULEN_BUYUKLUK_TASLAK.md, decisions 1-4):
  measurand Y = field FAR of one installation; prediction (type B, Beta) vs verification (type A, binomial);
  recall = verification-only measurand; output 'probability that Y exceeds a specification limit' (JCGM 106 logic).
Part 1  prediction before installation: Beta(N+1-k, k), k = ceil((N+1) q): mean, SD, 95 % coverage interval
        (exact and JCGM 101 Monte Carlo, 10^6 draws), P(Y > L) for L in {10, 15, 20} %.
Part 2  realised FAR of simulated installations (cell x split) per dataset/detector: R0 (no field data) and, with M
        verified field normals, R1 and rule S: mean, 2.5/97.5 % quantiles, share of lines with FAR > L.
        Gate: disjoint calibration (N_cal = 30; decision G1b-a) when g1 files exist, LOO version as secondary.
Part 3  verification uncertainty on the lab test sets: per cell, standard uncertainty of FAR (test normals) and of
        recall (defects) from the binomial model, and 95 % Wilson interval half-widths.

  python scripts/w5_numbers.py              -> experiments/w5/w5_numbers.json + printed tables
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_transfer_bias_e24 as e24  # noqa: E402
import analyze_e24_selection_rule as sel  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
Q = 0.9
LIMITS = (10.0, 15.0, 20.0)
NS = (20, 30, 50, 100)
MS = (10, 20)
N_SPLIT = 20
DATASETS = ("visa", "mvtec", "ksdd2")
G1DIR = os.path.join(HERE, "experiments", "g1_gate_disjoint")


# ------------------------------------------------------------------ part 1
def beta_params(n, q=Q):
    k = min(n, int(math.ceil((n + 1) * q - 1e-9)))
    return n - k + 1, k                                    # Y ~ Beta(a, b)


def beta_sf(x, a, b):
    """P(Beta(a, b) > x) for integer a, b: = P(Bin(a+b-1, x) <= a-1)."""
    n = a + b - 1
    return sum(math.comb(n, j) * x ** j * (1 - x) ** (n - j) for j in range(a))


def beta_ppf(p, a, b):
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if 1 - beta_sf(mid, a, b) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def part1():
    rng = np.random.default_rng(101)
    rows = []
    for n in NS:
        a, b = beta_params(n)
        mc = rng.beta(a, b, 1_000_000)
        r = {"N": n, "k": b, "beta": [a, b], "mean": 100 * a / (a + b),
             "sd": 100 * math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1))),
             "ci95_exact": [100 * beta_ppf(0.025, a, b), 100 * beta_ppf(0.975, a, b)],
             "ci95_mc": [100 * float(np.quantile(mc, 0.025)), 100 * float(np.quantile(mc, 0.975))],
             "p_exceed_exact": {f"{L:g}": beta_sf(L / 100, a, b) for L in LIMITS},
             "p_exceed_mc": {f"{L:g}": float((mc > L / 100).mean()) for L in LIMITS}}
        rows.append(r)
        pe = "  ".join(f"P(>{L:g}%)={100 * r['p_exceed_exact'][f'{L:g}']:5.1f}%" for L in LIMITS)
        print(f"N={n:>3} Beta({a},{b}) mean {r['mean']:5.2f}% sd {r['sd']:4.2f}  95% [{r['ci95_exact'][0]:4.1f}, "
              f"{r['ci95_exact'][1]:4.1f}] (MC [{r['ci95_mc'][0]:4.1f}, {r['ci95_mc'][1]:4.1f}])  {pe}")
    return rows


# ------------------------------------------------------------------ data
def add_gate_disjoint(cells, ds):
    """Adds detector 'gate_dj' from G1b files (z and threshold from the 30 disjoint calibration normals)."""
    d = os.path.join(G1DIR, f"{ds}_{e24.RUN}")
    if not os.path.isdir(d):
        return 0
    src = os.path.join(HERE, "experiments", "cascade_final", f"{ds}_{e24.RUN}", "scores")
    n = 0
    for (cat, seed), C in cells.items():
        f = os.path.join(d, f"{cat}_seed{seed}.npz")
        if not os.path.exists(f):
            continue
        D = np.load(f, allow_pickle=True)
        G = np.load(os.path.join(src, f"{cat}_seed{seed}.npz"), allow_pickle=True)
        v, l = D["s_vlm_cal_dj"], D["s_lr_cal_dj"]
        C["det"]["gate_dj"] = (e24.z(G["s_vlm_te"], v) + e24.z(G["s_lr_te"], l), e24.z(v, v) + e24.z(l, l))
        n += 1
    return n


def add_g3(cells, ds):
    n = 0
    for det in ("padim", "patchcore"):
        d = os.path.join(HERE, "experiments", "g3_detectors", f"{ds}_{det}", "scores")
        if not os.path.isdir(d):
            continue
        for (cat, seed), C in cells.items():
            f = os.path.join(d, f"{cat}_seed{seed}.npz")
            if os.path.exists(f):
                A = np.load(f, allow_pickle=True)
                assert len(A["y"]) == len(C["y"]) and (A["y"] == C["y"]).all(), f"label order differs {det} {cat} {seed}"
                C["det"][det] = (np.asarray(A["d_te"], float), np.asarray(A["d_cal"], float))
                n += 1
    return n


# ------------------------------------------------------------------ part 2
def part2(cells, det, rng):
    lines = {"R0": []}
    for M in MS:
        lines[f"R1_M{M}"] = []; lines[f"S_M{M}"] = []
    for (cat, seed), C in cells.items():
        if det not in C["det"]:
            continue
        te, cal = C["det"][det]
        nrm = np.where(C["y"] == 0)[0]
        t0 = e24.conformal(cal, Q)
        lines["R0"].append(float((te[nrm] > t0).mean() * 100))
        for M in MS:
            if len(nrm) - M < e24.MIN_E:
                continue
            for _ in range(N_SPLIT):
                p = rng.permutation(nrm); V, E = p[:M], p[M:]
                th = e24.thresholds(cal, te[V], Q)
                _, tS, _ = sel.decide(cal, te[V], sel.DMAX_PRIMARY)
                lines[f"R1_M{M}"].append(float((te[E] > th["R1"]).mean() * 100))
                lines[f"S_M{M}"].append(float((te[E] > tS).mean() * 100))
    out = {}
    for k, v in lines.items():
        f = np.array(v)
        if not len(f):
            continue
        out[k] = {"n_lines": int(len(f)), "mean": float(f.mean()), "q025": float(np.quantile(f, 0.025)),
                  "q975": float(np.quantile(f, 0.975)), **{f"share_gt{L:g}": float((f > L).mean()) for L in LIMITS}}
    return out


# ------------------------------------------------------------------ part 3
def wilson_half(p, n, z=1.96):
    if n == 0:
        return float("nan")
    den = 1 + z * z / n
    return float(z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den)


def part3(cells, det):
    uF, uR, wF, wR, n0s, n1s = [], [], [], [], [], []
    for (cat, seed), C in cells.items():
        if det not in C["det"]:
            continue
        te, cal = C["det"][det]
        t = e24.conformal(cal, Q)
        y = C["y"]; n0, n1 = int((y == 0).sum()), int((y == 1).sum())
        far = float((te[y == 0] > t).mean()); rec = float((te[y == 1] > t).mean())
        uF.append(100 * math.sqrt(far * (1 - far) / n0)); uR.append(100 * math.sqrt(rec * (1 - rec) / n1))
        wF.append(100 * wilson_half(far, n0)); wR.append(100 * wilson_half(rec, n1)); n0s.append(n0); n1s.append(n1)
    if not uF:
        return None
    med = lambda x: float(np.median(x))
    return {"median_n_test_normals": med(n0s), "median_n_defects": med(n1s),
            "median_u_FAR_pp": med(uF), "median_u_recall_pp": med(uR),
            "median_wilson95_half_FAR_pp": med(wF), "median_wilson95_half_recall_pp": med(wR)}


def main():
    res = {"part1_prediction": part1(), "part2_installations": {}, "part3_verification": {}}
    for ds in DATASETS:
        cells = e24.load(ds)
        ndj, ng3 = add_gate_disjoint(cells, ds), add_g3(cells, ds)
        dets = [d for d in ("gate_dj", "gate", "dinov3_hr", "anomalydino", "padim", "patchcore")
                if any(d in C["det"] for C in cells.values())]
        print(f"\n== {ds}: detectors {dets} (gate_dj cells {ndj}, G3 cells {ng3})")
        for det in dets:
            rng = np.random.default_rng(2024)
            p2 = part2(cells, det, rng); p3 = part3(cells, det)
            res["part2_installations"][f"{ds}|{det}"] = p2
            res["part3_verification"][f"{ds}|{det}"] = p3
            txt = " | ".join(f"{k}: {v['mean']:4.1f} [{v['q025']:4.1f},{v['q975']:4.1f}] >15:{100 * v['share_gt15']:4.1f}%"
                             for k, v in p2.items() if k in ("R0", "R1_M20", "S_M20"))
            print(f"  {det:12s} {txt}")
            if p3:
                print(f"  {'':12s} verification: n0~{p3['median_n_test_normals']:.0f} n1~{p3['median_n_defects']:.0f} "
                      f"u(FAR)~{p3['median_u_FAR_pp']:.1f} pp  u(recall)~{p3['median_u_recall_pp']:.1f} pp")
    path = os.path.join(HERE, "experiments", "w5", "w5_numbers.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print("->", path)


if __name__ == "__main__":
    main()
