"""
run_gate_dj_stage34.py -- 6m: Stage 3-4 analyses re-run with the disjoint Hybrid Gate calibration
================================================================================================
Pre-registration: raporlar/PIPELINE_SPEC.md section 6m. Written with the registration, committed BEFORE it is run.

The analysis scripts are NOT modified. This runner imports them and changes only what they load:
  * every clean or perturbed (not re-referenced, i.e. no "_ref") gate score file of VisA / KSDD2 / MVTec AD
    (cascade_final/<ds>_oc_ViT_B_16_SigLIP2_256_webli_lr320[_pert-*]/scores/<cat>_seed<s>.npz) gets its calibration
    arrays s_vlm_cal / s_lr_cal replaced by the 30 disjoint calibration normals of G1b (s_vlm_cal_dj / s_lr_cal_dj,
    same category and seed). Test arrays are unchanged: G1b scored the disjoint normals against the same 50-image
    reference bank, and perturbed runs keep the clean calibration (checked: s_vlm_cal identical in clean and
    perturbed files). z-normalisation therefore uses the disjoint calibration scores, as for Table III.
  * the conformal target becomes 100 * 3/31 = 9.68 % (N = 30, q = 0.9); W8's lab-only limits use N = 30.
  * Hybrid Gate is removed from MVTec AD 2 cells (no disjoint calibration scores exist there).
  * JSON outputs of the analysis scripts are redirected to experiments/gate_dj_stage34/<step>__<name>.json;
    the original result files are not touched. Only Hybrid Gate is evaluated where a script allows restricting
    detectors; otherwise only the Gate rows of the output are used.
Not covered (GPU rescoring needed, deferred): MVTec AD 2 and re-referenced banks (_ref); Gate stays LOO there and
is flagged as such in the paper.

  python scripts/run_gate_dj_stage34.py                 # all steps: g2, w4, w11, k, w8
  python scripts/run_gate_dj_stage34.py --only g2,w8
"""
import argparse
import builtins
import importlib
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
EXP = os.path.join(HERE, "experiments")
OUTDIR = os.path.join(EXP, "gate_dj_stage34")
RUN = "oc_ViT_B_16_SigLIP2_256_webli_lr320"
PAT = re.compile(r"cascade_final[\\/](visa|ksdd2|mvtec)_" + RUN + r"(_pert-[^\\/]+)?[\\/]scores[\\/]([^\\/]+)\.npz$")
N_DJ = 30
TARGET_DJ = 100.0 * (N_DJ - 28 + 1) / (N_DJ + 1)     # r = ceil(31 * 0.9) = 28 -> 3/31 = 9.68 %
STEPS = ("g2", "w4", "w11", "k", "w8")

STATS = {"patched": 0, "ref_untouched": 0, "missing_dj": []}
CURRENT = {"step": None}


class NpzDict(dict):
    @property
    def files(self):
        return list(self.keys())

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


_np_load = np.load


def _load(path, *a, **k):
    obj = _np_load(path, *a, **k)
    p = os.fspath(path) if isinstance(path, (str, os.PathLike)) else ""
    m = PAT.search(p)
    if not m:
        return obj
    ds, suf, key = m.group(1), m.group(2) or "", m.group(3)
    if suf.endswith("_ref"):
        STATS["ref_untouched"] += 1
        return obj
    fdj = os.path.join(EXP, "g1_gate_disjoint", f"{ds}_{RUN}", key + ".npz")
    if not os.path.exists(fdj):
        STATS["missing_dj"].append(f"{ds}{suf}/{key}")
        return obj
    D = _np_load(fdj, allow_pickle=True)
    out = NpzDict({kk: obj[kk] for kk in obj.files})
    out["s_vlm_cal"] = np.asarray(D["s_vlm_cal_dj"], float)
    out["s_lr_cal"] = np.asarray(D["s_lr_cal_dj"], float)
    STATS["patched"] += 1
    return out


_open = builtins.open


def _redirect_open(file, mode="r", *a, **k):
    if isinstance(file, (str, os.PathLike)) and ("w" in mode or "a" in mode) and os.fspath(file).endswith(".json"):
        os.makedirs(OUTDIR, exist_ok=True)
        file = os.path.join(OUTDIR, f"{CURRENT['step']}__{os.path.basename(os.fspath(file))}")
        print("  [redirect] ->", file)
    return _open(file, mode, *a, **k)


def install():
    np.load = _load
    builtins.open = _redirect_open
    import analyze_transfer_bias_e24 as e24
    e24.TARGET = TARGET_DJ
    _e24_load = e24.load

    def load_wo_ad2_gate(ds, *a, **k):
        cells = _e24_load(ds, *a, **k)
        if str(ds).startswith("mvtec_ad2"):
            for C in cells.values():
                C["det"].pop("gate", None)
        return cells
    e24.load = load_wo_ad2_gate
    return e24


def run_step(step):
    CURRENT["step"] = step
    name = {"g2": "analyze_g2", "w4": "analyze_w4_baselines", "w11": "analyze_w11_contamination",
            "k": "run_k_contamination", "w8": "analyze_w8_monitoring"}[step]
    mod = importlib.import_module(name)
    if hasattr(mod, "T"):
        mod.T = TARGET_DJ
    if step == "w4":
        mod.DETS = ("gate",)
    if step in ("w11", "k"):
        mod.DETECTORS = ("gate",)
    if step == "w8":
        mod.DETS = ("gate",)
        mod.N_CAL = N_DJ
        d = list(mod.calib_mixture_pmf.__defaults__)
        d[0] = N_DJ
        mod.calib_mixture_pmf.__defaults__ = tuple(d)
    old_argv = sys.argv
    sys.argv = [name + ".py"]
    t0 = time.time()
    try:
        mod.main()
    finally:
        sys.argv = old_argv
    print(f"== {step} done in {time.time() - t0:.0f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(STEPS))
    args = ap.parse_args()
    install()
    for s in [x for x in args.only.split(",") if x]:
        run_step(s)
    os.makedirs(OUTDIR, exist_ok=True)
    meta = {"design": "PIPELINE_SPEC 6m", "target_far": TARGET_DJ, "n_cal": N_DJ, "steps": args.only,
            "patched_files": STATS["patched"], "ref_files_untouched": STATS["ref_untouched"],
            "missing_disjoint": STATS["missing_dj"]}
    with _open(os.path.join(OUTDIR, f"meta_{args.only.replace(',', '_')}.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    print(json.dumps({k: (v if k != "missing_disjoint" else len(v)) for k, v in meta.items()}, indent=1))


if __name__ == "__main__":
    main()
