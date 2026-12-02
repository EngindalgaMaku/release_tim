"""
analyze_w11_contamination.py -- W11: defect contamination of an unlabelled field sample (GPU-free)
=================================================================================================
Pre-registration: raporlar/PIPELINE_SPEC.md par. 6f. Written together with the pre-registration and committed
BEFORE it is run.

Question: the field-correction rules (R1, R2, R3, rule S) assume that the M field images in V are verified
normals. If V is taken from the unlabelled production stream, a fraction of it is defective. How much does that
change FAR, recall and the re-reference alarm of S?

Simulation (clean E24 cells, same loaders and thresholds as analyze_transfer_bias_e24.py / analyze_e24_selection_rule.py):
  for every (category, seed) cell, detector, M in {10, 20}, contamination pi in {0, 1, 2, 5, 10} %, n_split = 20:
    k ~ Binomial(M, pi) defects are drawn from the cell's defective test images, M - k normals from its test normals;
    V = these M images; E = the remaining test normals (FAR), D = the remaining defects (recall).
    The same random normal draw is shared by all pi values of a split (paired comparison).
  Outcomes per rule r in {R1, R2, R3, S}: FAR on E, recall on D; for S also the RE-REFERENCE alarm rate.
  Effect of contamination = outcome(pi) - outcome(pi = 0), paired within the split.
Summary: mean over splits within a cell, mean over cells per category, then over categories; 95 % CI by
category-cluster bootstrap (KSDD2: seed-cluster), 2000 resamples.
Pre-registered descriptive criterion: for each (dataset, detector, rule, M), pi* = the largest pi in the grid such that
for every pi' <= pi:  CI of delta FAR within [-2, +2] pp  AND  lower CI bound of delta recall >= -2 pp.
No overall pass/fail; pi* tables are reported as they come out.

  python scripts/analyze_w11_contamination.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_transfer_bias_e24 as e24  # noqa: E402
import analyze_e24_selection_rule as sel  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
Q = 0.9
PIS = (0.0, 0.01, 0.02, 0.05, 0.10)
MS = (10, 20)
RULES = ("R1", "R2", "R3", "S")
N_SPLIT, N_BOOT, MARGIN = 20, 2000, 2.0
DATASETS = ("visa", "mvtec", "ksdd2")
DETECTORS = ("gate", "anomalydino", "dinov3_hr")


def one_cell(te, y, cal, M, rng):
    """Returns {pi: {rule: (far, rec, alarm)}} averaged over n_split paired splits."""
    nrm, dfc = np.where(y == 0)[0], np.where(y == 1)[0]
    if len(nrm) - M < e24.MIN_E or len(dfc) < 3:
        return None
    acc = {p: {r: [] for r in RULES} for p in PIS}
    for _ in range(N_SPLIT):
        pn, pd = rng.permutation(nrm), rng.permutation(dfc)
        u = rng.random(M)                                  # shared uniforms -> k(pi) is monotone in pi (paired)
        for p in PIS:
            k = int((u < p).sum())
            k = min(k, len(pd) - 1)
            V = np.concatenate([pn[:M - k], pd[:k]])
            E, D = pn[M - k:], pd[k:]
            th = e24.thresholds(cal, te[V], Q)
            ch, tS, _ = sel.decide(cal, te[V], sel.DMAX_PRIMARY)
            for r in RULES:
                t = tS if r == "S" else th[r]
                if not np.isfinite(t):
                    continue
                far = float((te[E] > t).mean() * 100)
                rec = float((te[D] > t).mean() * 100)
                alarm = float(ch == "ALARM") * 100 if r == "S" else float("nan")
                acc[p][r].append((far, rec, alarm))
    return {p: {r: tuple(np.nanmean(np.array(v), axis=0)) if v else None for r, v in d.items()} for p, d in acc.items()}


def boot_ci(per_unit, rng):
    x = np.asarray(per_unit, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return [float("nan"), float("nan")]
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(N_BOOT)]
    return [float(v) for v in np.percentile(b, [2.5, 97.5])]


def main():
    out = {"design": "PIPELINE_SPEC 6f", "pis": PIS, "Ms": MS, "rules": RULES, "results": {}}
    for ds in DATASETS:
        cells = e24.load(ds)
        for det in DETECTORS:
            for M in MS:
                rng = np.random.default_rng(2024)
                per = {}                                       # unit -> list of cell results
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
                    rows, pistar, ok_so_far = {}, 0.0, True
                    for p in PIS:
                        dF, dR, al = [], [], []
                        for unit, L in per.items():
                            f = [c[p][rule][0] - c[0.0][rule][0] for c in L if c[p][rule] and c[0.0][rule]]
                            g = [c[p][rule][1] - c[0.0][rule][1] for c in L if c[p][rule] and c[0.0][rule]]
                            a = [c[p][rule][2] for c in L if c[p][rule]]
                            if f:
                                dF.append(np.mean(f)); dR.append(np.mean(g)); al.append(np.nanmean(a) if rule == "S" else np.nan)
                        if not dF:
                            continue
                        ciF, ciR = boot_ci(dF, brng), boot_ci(dR, brng)
                        rows[p] = {"dFAR": float(np.mean(dF)), "dFAR_ci": ciF, "dRecall": float(np.mean(dR)),
                                   "dRecall_ci": ciR, "alarm_S": float(np.nanmean(al)) if rule == "S" else None}
                        safe = (ciF[0] >= -MARGIN and ciF[1] <= MARGIN and ciR[0] >= -MARGIN) if p > 0 else True
                        ok_so_far = ok_so_far and safe
                        if ok_so_far:
                            pistar = p
                    out["results"][key][rule] = {"by_pi": rows, "pi_star": pistar}
                    line = " ".join(f"pi={int(p*100)}%:F{v['dFAR']:+.1f}/R{v['dRecall']:+.1f}" for p, v in rows.items() if p > 0)
                    al = rows.get(0.10, {}).get("alarm_S")
                    print(f"{key:28s} {rule:3s} pi*={int(pistar*100):>2}%  {line}" + (f"  alarmS@10%={al:.1f}%" if rule == "S" and al is not None else ""), flush=True)
    path = os.path.join(HERE, "experiments", "w11_contamination", "w11_contamination.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=float)
    print("->", path)


if __name__ == "__main__":
    main()
