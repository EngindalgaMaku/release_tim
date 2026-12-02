"""
run_gate_dj_pchart.py -- 6n: Phase I p-chart baselines (S4c) and selector validation (W3) with the disjoint Hybrid Gate
=======================================================================================================================
Pre-registration: raporlar/PIPELINE_SPEC.md section 6n. Written with the registration, committed BEFORE it is run.

Same computation as run_extra_experiments.exp_b_phase1_shewhart (W = 50, delta = 0.01, pi = 0, n1 = 500, R_PHASE1
draws per cell, limit lookup tables for plug-in Binomial, 3-sigma Shewhart and D2 Beta-Binomial; D0/D1 lab-only
limits from the calibration Beta mixture). Two differences, both declared:
  * D0/D1 limits are computed per detector from its calibration size: N = 30 for disjoint Hybrid Gate, N = 50 for
    DINOv3-HR and AnomalyDINO (exp_b used N = 50 for all). In-control arrays of all detectors are then concatenated.
  * Each detector subset uses its own default_rng(42) stream, so the LOO column is recomputed with the same code
    (not copied from S4c) and both columns are directly comparable.
Data: VisA, KSDD2, MVTec AD via analyze_w8_monitoring.load_g2; Gate calibration swapped to G1b by
run_gate_dj_stage34.install() for the DJ column. MVTec AD 2: unchanged (Gate stays LOO there).
Output: experiments/gate_dj_stage34/pchart_6n.json

Part W3 (selector validation, criteria S1-S3 of analyze_e24_selection_rule): the unchanged W3 script is run with the
6m loader (Gate calibration from G1b; target 9.68 %; Gate removed from MVTec AD 2). Only its Gate tables of VisA,
KSDD2 and MVTec AD are used: they replace the LOO Gate tables in the original W3 output, all other tables (other
detectors; MVTec AD 2, where Gate stays LOO) are kept, and S1-S3 are recomputed with the unchanged formulas.
Output: experiments/gate_dj_stage34/w3__e24_selection_rule_w3.json (raw) and w3_combined_6n.json.
  python scripts/run_gate_dj_pchart.py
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

W, DELTA, PI, N1 = 50, 0.01, 0.0, 500
NOMINAL = W / DELTA
METHODS = ("D0", "D1", "D_plug", "D_3sig", "D2")


def luts():
    plug = [w8.limits(w8.binom_pmf(W, x / N1), DELTA / 2, DELTA / 2) for x in range(N1 + 1)]
    d2 = [w8.limits(w8.betabin_pmf(W, x + 0.5, N1 - x + 0.5), DELTA / 2, DELTA / 2) for x in range(N1 + 1)]
    s3 = []
    for x in range(N1 + 1):
        ph = x / N1; sd = math.sqrt(W * ph * (1 - ph))
        ucl = min(W, int(math.floor(W * ph + 3 * sd))); lv = W * ph - 3 * sd
        s3.append((int(math.ceil(lv)) - 1 if lv > 0 else -1, ucl))
    return plug, s3, d2


def arl(pm, lcl, ucl):
    p = float(pm[ucl + 1:].sum() + (pm[:lcl + 1].sum() if lcl >= 0 else 0.0))
    return float("inf") if p <= 0 else W / p


def in_control(cells, n_cal, L):
    plug, s3, d2 = L
    d = list(w8.calib_mixture_pmf.__defaults__); d[0] = n_cal; w8.calib_mixture_pmf.__defaults__ = tuple(d)
    pmf0 = w8.calib_mixture_pmf(W, PI)
    D0, D1 = w8.limits(pmf0, 0.0, DELTA), w8.limits(pmf0, DELTA / 2, DELTA / 2)
    rng = np.random.default_rng(42)
    out = {m: [] for m in METHODS}
    for (cat, seed, det), dd in cells.items():
        if "clean" not in dd or not np.isfinite(dd["clean"][0]):
            continue
        f0 = dd["clean"][0]
        pm0 = w8.binom_pmf(W, f0)
        out["D0"].append(arl(pm0, *D0)); out["D1"].append(arl(pm0, *D1))
        for x in rng.binomial(N1, f0, w8.R_PHASE1):
            out["D_plug"].append(arl(pm0, *plug[int(x)]))
            out["D_3sig"].append(arl(pm0, *s3[int(x)]))
            out["D2"].append(arl(pm0, *d2[int(x)]))
    return out


def summarise(arrs):
    return {m: {"median_ANOS0": float(np.median(v)), "short_pct": float((np.array(v) < 0.5 * NOMINAL).mean() * 100),
                "n": len(v)} for m, v in arrs.items()}


def run(label, gate_n, L):
    res = {}
    for ds in ("visa", "ksdd2", "mvtec"):
        cells = w8.load_g2(ds)
        g = in_control({k: v for k, v in cells.items() if k[2] == "gate"}, gate_n, L)
        o = in_control({k: v for k, v in cells.items() if k[2] != "gate"}, 50, L)
        pooled = {m: g[m] + o[m] for m in METHODS}
        res[ds] = {"gate": summarise(g), "pooled": summarise(pooled)}
        s = res[ds]["pooled"]; sg = res[ds]["gate"]
        print(f"[{label}] {ds:6s} pooled short%: " + " ".join(f"{m}={s[m]['short_pct']:4.1f}" for m in METHODS)
              + " | gate: " + " ".join(f"{m}={sg[m]['short_pct']:4.1f}" for m in METHODS), flush=True)
    return res


def w3_criteria(R):
    cells_ns = [(ds, det, M, v) for ds, D in R.items() for det, Sc in D.items() for M, v in Sc.get("noshift", {}).items()]
    s1 = float(np.mean([v["rmse_S"] <= v["rmse_R0"] for *_, v in cells_ns]) * 100)
    s2 = {f"{ds}/{det}": float(np.nanmean([v["recall_cost"] for d2, de2, M, v in cells_ns if d2 == ds and de2 == det]))
          for ds in R for det in R[ds]}
    s3_ns = float(np.mean([v["alarm_rate"] for *_, v in cells_ns]))
    A = R["mvtec_ad2_val"]
    s3_sh = {f"{det}/{sn}": A[det][sn]["4"]["alarm_rate"] for det in A for sn in A[det]
             if sn in ("shift:shift_1", "shift:shift_2", "shift:shift_3") and "4" in A[det][sn]}
    return {"S1_pct_cells_rmse_le_R0": s1, "S1_pass": s1 >= 75, "S2_mean_recall_cost": s2,
            "S2_pass": all(v >= -2 for v in s2.values() if np.isfinite(v)), "S3_noshift_alarm_pct": s3_ns,
            "S3_strongshift_alarm_pct_M4": s3_sh,
            "S3_pass": s3_ns <= 5 and (all(v >= 80 for v in s3_sh.values()) if s3_sh else False)}


def part_w3():
    R.CURRENT["step"] = "w3"
    import analyze_e24_selection_rule as w3
    w3.T = R.TARGET_DJ
    w3.main()
    dj = json.load(R._open(os.path.join(R.OUTDIR, "w3__e24_selection_rule_w3.json")))
    orig = json.load(R._open(os.path.join(HERE, "experiments", "transfer_bias_e24", "e24_selection_rule_w3.json")))
    out = {"design": "PIPELINE_SPEC 6n (W3)", "results": {}}
    for dmax, blk in orig["results"].items():
        T = json.loads(json.dumps(blk["tables"]))
        for ds in ("visa", "ksdd2", "mvtec"):
            T[ds]["gate"] = dj["results"][dmax]["tables"][ds]["gate"]
        out["results"][dmax] = {"criteria_LOO": blk["criteria"], "criteria_combined": w3_criteria(T),
                                "gate_tables_DJ": {ds: T[ds]["gate"] for ds in ("visa", "ksdd2", "mvtec")},
                                "gate_tables_LOO": {ds: blk["tables"][ds]["gate"] for ds in ("visa", "ksdd2", "mvtec")}}
        print(f"[W3 dmax={dmax}] combined:", json.dumps(out["results"][dmax]["criteria_combined"]), flush=True)
    with R._open(os.path.join(R.OUTDIR, "w3_combined_6n.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=float)


def main():
    L = luts()
    out = {"design": "PIPELINE_SPEC 6n", "LOO": run("LOO", 50, L)}
    R.install()
    out["DJ"] = run("DJ", R.N_DJ, L)
    os.makedirs(R.OUTDIR, exist_ok=True)
    p = os.path.join(R.OUTDIR, "pchart_6n.json")
    with R._open(p, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=float)
    print("saved", p)
    part_w3()


if __name__ == "__main__":
    main()
