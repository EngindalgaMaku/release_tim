"""
run_gate_dj_w8_split.py -- 6m correction for the W8 step
=========================================================
Deviation from the 6m runner (documented): analyze_w8_monitoring.load_g2 always loads gate, dinov3_hr and anomalydino,
so setting N_CAL = 30 in run_gate_dj_stage34.py applied the N = 30 lab-only limits (D0, D1) to all three detectors.
This script evaluates Hybrid Gate (N = 30 limits) and the other detectors (N = 50 limits) separately with the unchanged
W8 evaluate() and pools the per-dataset ARL0 shares weighted by the number of cells. The same decomposition is applied
to the original LOO data, so both columns are computed identically. MVTec AD 2 is not re-evaluated (Gate stays LOO).
  python scripts/run_gate_dj_w8_split.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_w8_monitoring as w8  # noqa: E402
import run_gate_dj_stage34 as R      # noqa: E402

SETTINGS = {"primary": (50, 0.01, 0.0, 500), "W100": (100, 0.01, 0.0, 500), "pi2": (50, 0.01, 0.02, 500),
            "n1_200": (50, 0.01, 0.0, 200)}


def n_valid(cells):
    return sum(1 for d in cells.values() if "clean" in d and np.isfinite(d["clean"][0]))


def ev(cells, n_cal, W, delta, pi, n1):
    d = list(w8.calib_mixture_pmf.__defaults__); d[0] = n_cal; w8.calib_mixture_pmf.__defaults__ = tuple(d)
    return w8.evaluate(cells, W, delta, pi, n1, np.random.default_rng(8))


def run(label, gate_n):
    out = {}
    for ds in ("visa", "ksdd2", "mvtec"):
        cells = w8.load_g2(ds)
        g = {k: v for k, v in cells.items() if k[2] == "gate"}
        o = {k: v for k, v in cells.items() if k[2] != "gate"}
        out[ds] = {}
        for name, (W, delta, pi, n1) in SETTINGS.items():
            rg, ro = ev(g, gate_n, W, delta, pi, n1), ev(o, 50, W, delta, pi, n1)
            ng, no = n_valid(g), n_valid(o)
            pooled = {k: (ng * rg["ARL0"][k]["share_lt_half_nominal"] + no * ro["ARL0"][k]["share_lt_half_nominal"]) / (ng + no)
                      for k in ("D0", "D1", "D2")}
            out[ds][name] = {"gate": rg, "others": ro, "n_gate": ng, "n_others": no, "pooled_share_lt_half_nominal": pooled}
            print(f"[{label}] {ds:6s} {name:7s} gate share<half: D0 {100*rg['ARL0']['D0']['share_lt_half_nominal']:5.1f}% "
                  f"D2 {100*rg['ARL0']['D2']['share_lt_half_nominal']:4.1f}% | pooled D0 {100*pooled['D0']:5.1f}% "
                  f"D1 {100*pooled['D1']:5.1f}% D2 {100*pooled['D2']:4.1f}%", flush=True)
    return out


def main():
    res = {"design": "PIPELINE_SPEC 6m (W8 correction, see docstring)", "LOO": run("LOO", 50)}
    R.install()
    res["DJ"] = run("DJ", R.N_DJ)
    os.makedirs(R.OUTDIR, exist_ok=True)
    with R._open(os.path.join(R.OUTDIR, "w8_split.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=float)
    print("saved", os.path.join(R.OUTDIR, "w8_split.json"))


if __name__ == "__main__":
    main()
