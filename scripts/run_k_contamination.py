"""
run_k_contamination.py -- Contamination with a FIXED number k of defective items in the field sample V
(PIPELINE_SPEC 6k; post-hoc follow-up of W11, registered before first run; GPU-free).

Why: in W11 the number of defects in V is Binomial(M, pi); at M = 10 and pi = 5 % about 60 % of draws contain no
defect, so "pi* = 5 %" mixes clean and contaminated installations. Here the defect count is fixed.

Design (same cells, loaders, thresholds and selector as analyze_w11_contamination.py):
  datasets VisA, MVTec AD, KSDD2; detectors Hybrid Gate (LOO), AnomalyDINO, DINOv3-HR; M in {10, 20};
  k in {0, 1, 2, 3}; rules R1, R2, R3, S; 20 splits per cell.
  For each split, one normal permutation and one defect permutation are drawn and shared by all k (paired):
    V = first (M - k) normals + first k defects;  E = remaining normals (FAR);  D = remaining defects (recall).
  Cell eligible if (#normals - M) >= MIN_E and #defects >= 6.
Outcomes:
  (a) mean dFAR(k) and dRecall(k) = outcome(k) - outcome(0), paired within split; mean over splits within cell,
      over cells within unit (category; KSDD2: seed), over units; 95 % CI by unit-cluster bootstrap (2000).
      Descriptive tolerance (same margin as W11): k tolerated if CI of dFAR within [-2, +2] pp and lower CI
      bound of dRecall >= -2 pp.
  (b) station-level risk over all (cell, split) installations: share with recall loss > 5 pp versus the paired
      k = 0 installation, and share with FAR > 15 % at k versus at k = 0.
No pass/fail criterion. Output: scripts/experiments/w11_contamination/k_contamination.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_transfer_bias_e24 as e24  # noqa: E402
import analyze_e24_selection_rule as sel  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "experiments", "w11_contamination", "k_contamination.json")
Q = 0.9
KS = (0, 1, 2, 3)
MS = (10, 20)
RULES = ("R1", "R2", "R3", "S")
N_SPLIT, N_BOOT, MARGIN = 20, 2000, 2.0
DATASETS = ("visa", "mvtec", "ksdd2")
DETECTORS = ("gate", "anomalydino", "dinov3_hr")


def one_cell(te, y, cal, M, rng):
    nrm, dfc = np.where(y == 0)[0], np.where(y == 1)[0]
    if len(nrm) - M < e24.MIN_E or len(dfc) < 6:
        return None
    rows = []                                          # per split: {k: {rule: (far, rec)}}
    for _ in range(N_SPLIT):
        pn, pd = rng.permutation(nrm), rng.permutation(dfc)
        res = {}
        for k in KS:
            V = np.concatenate([pn[:M - k], pd[:k]])
            E, D = pn[M - k:], pd[k:]
            th = e24.thresholds(cal, te[V], Q)
            _, tS, _ = sel.decide(cal, te[V], sel.DMAX_PRIMARY)
            res[k] = {}
            for r in RULES:
                t = tS if r == "S" else th[r]
                if not np.isfinite(t):
                    res[k][r] = None
                    continue
                res[k][r] = (float((te[E] > t).mean() * 100), float((te[D] > t).mean() * 100))
        rows.append(res)
    return rows


def boot_ci(x, rng):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return [float("nan"), float("nan")]
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(N_BOOT)]
    return [float(v) for v in np.percentile(b, [2.5, 97.5])]


def main():
    out = {"design": "PIPELINE_SPEC 6k (post-hoc follow-up of W11, registered before run)", "results": {}}
    for ds in DATASETS:
        cells = e24.load(ds)
        for det in DETECTORS:
            for M in MS:
                rng = np.random.default_rng(2026)
                per = {}
                for (cat, seed), C in sorted(cells.items()):
                    if det not in C["det"]:
                        continue
                    te, cal = C["det"][det]
                    r = one_cell(te, C["y"], cal, M, rng)
                    if r is None:
                        continue
                    unit = cat if ds != "ksdd2" else seed
                    per.setdefault(unit, []).append(r)
                if not per:
                    continue
                brng = np.random.default_rng(5)
                key = f"{ds}|{det}|M{M}"
                out["results"][key] = {}
                for rule in RULES:
                    res_rule = {}
                    for k in KS[1:]:
                        unit_dF, unit_dR = [], []
                        inst_dR, far0_hi, fark_hi = [], [], []
                        for unit, cell_list in per.items():
                            cF, cR = [], []
                            for splits in cell_list:
                                sF, sR = [], []
                                for sp in splits:
                                    a, b = sp[0][rule], sp[k][rule]
                                    if a is None or b is None:
                                        continue
                                    sF.append(b[0] - a[0]); sR.append(b[1] - a[1])
                                    inst_dR.append(b[1] - a[1]); far0_hi.append(a[0] > 15.0); fark_hi.append(b[0] > 15.0)
                                if sF:
                                    cF.append(np.mean(sF)); cR.append(np.mean(sR))
                            if cF:
                                unit_dF.append(np.mean(cF)); unit_dR.append(np.mean(cR))
                        if not unit_dF:
                            continue
                        ciF, ciR = boot_ci(unit_dF, brng), boot_ci(unit_dR, brng)
                        res_rule[str(k)] = {
                            "dFAR": float(np.mean(unit_dF)), "dFAR_ci": ciF,
                            "dRecall": float(np.mean(unit_dR)), "dRecall_ci": ciR,
                            "tolerated": bool(ciF[0] >= -MARGIN and ciF[1] <= MARGIN and ciR[0] >= -MARGIN),
                            "share_recall_loss_gt5": float(np.mean(np.array(inst_dR) < -5.0) * 100),
                            "share_far_gt15_k0": float(np.mean(far0_hi) * 100),
                            "share_far_gt15_k": float(np.mean(fark_hi) * 100),
                            "n_installations": len(inst_dR), "n_units": len(unit_dF)}
                    out["results"][key][rule] = res_rule
                    line = " ".join(f"k={k}:F{v['dFAR']:+.1f}/R{v['dRecall']:+.1f}{'*' if v['tolerated'] else ''}"
                                    f"(loss>5:{v['share_recall_loss_gt5']:.0f}%)" for k, v in res_rule.items())
                    print(f"{key:24s} {rule:3s} {line}", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=float)
    print("->", OUT)


if __name__ == "__main__":
    main()
