"""
run_g2_family.py -- G2 synthetic-shift experiment family: a resumable job queue (design: PIPELINE_SPEC.md par. 6c)
==============================================================================================================
Every job is small and independent (dataset x perturbation x detector group x arm) and writes one score file per
(category, seed) as soon as it is ready. Stop at any time with Ctrl+C; running the same command again skips finished
jobs and resumes unfinished ones at (category, seed) level.

  python scripts/run_g2_family.py status            # what is done / partial / to do, with measured job times
  python scripts/run_g2_family.py smoke             # FIRST: self-tests (perturb module, equivalence, one short perturbed job)
  python scripts/run_g2_family.py run               # run the queue in priority order (Ctrl+C to stop)
  python scripts/run_g2_family.py run --max_hours 6 # do not START a new job after 6 hours
  python scripts/run_g2_family.py run --only visa   # only jobs whose name contains 'visa'

Priority: (1) VisA, every condition: gate+HR then AnomalyDINO; (2) KSDD2 gate+HR, all conditions;
(3) KSDD2 AnomalyDINO; (4) arm 2 (re-reference) for gain:0.6, gain:1.5, blur:2 on both datasets; (5) MVTec gate+HR, then MVTec AnomalyDINO
(amendment 28 Nov; reported separately).
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, "experiments")
LOGDIR = os.path.join(EXP, "g2_family"); os.makedirs(LOGDIR, exist_ok=True)
LOG = os.path.join(LOGDIR, "log.txt")
STAGE1 = "oc:ViT-B-16-SigLIP2-256|webli"; TAG = "oc_ViT_B_16_SigLIP2_256_webli"
SEEDS = 5
NCAT = {"visa": 12, "ksdd2": 1, "mvtec": 15}
CONDS = ["gain:0.6", "gain:0.8", "gain:1.25", "gain:1.5", "gamma:0.7", "gamma:1.4", "blur:1", "blur:2", "noise:5"]
REF_CONDS = ["gain:0.6", "gain:1.5", "blur:2"]


def ptag(cond, ref):
    return "_pert-" + cond.replace(":", "") + ("_ref" if ref else "")


def job(ds, cond, group, ref=False):
    name = f"{ds}|{cond}|{group}|{'ref' if ref else 'test'}"
    if group == "gate_hr":
        cmd = [sys.executable, os.path.join(HERE, "run_cascade_final.py"), "--dataset", ds, "--stage1", STAGE1,
               "--lr_size", "320", "--seeds", str(SEEDS), "--no_pixel", "--resume", "--perturb", cond]
        sdir = os.path.join(EXP, "cascade_final", f"{ds}_{TAG}_lr320" + ptag(cond, ref), "scores")
    else:
        cmd = [sys.executable, os.path.join(HERE, "run_cascade_ad_stage2.py"), "--mode", "acc", "--dataset", ds,
               "--seeds", str(SEEDS), "--resume", "--variants", "all", "--perturb", cond]
        if ds == "ksdd2":
            cmd.append("--te_fp16")
        sdir = os.path.join(EXP, "cascade_ad_stage2", f"{ds}_{TAG}_lr320_anomalydino" + ptag(cond, ref), "scores")
    if ref:
        cmd.append("--perturb_ref")
    return {"name": name, "cmd": cmd, "sdir": sdir, "expected": NCAT[ds] * SEEDS}


def queue():
    Q = []
    for c in CONDS:
        Q += [job("visa", c, "gate_hr"), job("visa", c, "ad")]
    Q += [job("ksdd2", c, "gate_hr") for c in CONDS]
    Q += [job("ksdd2", c, "ad") for c in CONDS]
    for ds in ("visa", "ksdd2"):
        for c in REF_CONDS:
            Q += [job(ds, c, "gate_hr", True), job(ds, c, "ad", True)]
    # amendment 28 Nov 12:45 (author): MVTec added at the end of the queue (gate+HR first, then AnomalyDINO)
    Q += [job("mvtec", c, "gate_hr") for c in CONDS]
    Q += [job("mvtec", c, "ad") for c in CONDS]
    return Q


def n_done(j):
    return len([f for f in glob.glob(os.path.join(j["sdir"], "*.npz")) if f"_seed" in f
                and int(f.rsplit("_seed", 1)[1][:-4]) < SEEDS])


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def durations():
    """Measured durations of finished jobs from the log (minutes)."""
    d, start = {}, {}
    if os.path.exists(LOG):
        for ln in open(LOG, encoding="utf-8"):
            ts = time.mktime(time.strptime(ln[1:20], "%Y-%m-%d %H:%M:%S"))
            if " START " in ln:
                start[ln.split(" START ")[1].strip()] = ts
            elif " DONE " in ln:
                n = ln.split(" DONE ")[1].split(" (")[0].strip()
                if n in start:
                    d[n] = (ts - start[n]) / 60
    return d


def status():
    Q = queue(); dur = durations(); tot_done = 0
    print(f"{'#':>3}  {'job':<34} {'files':>7}  state     measured")
    for i, j in enumerate(Q, 1):
        n = n_done(j); st = "done" if n >= j["expected"] else ("partial" if n else "todo")
        tot_done += st == "done"
        m = f"{dur[j['name']]:.0f} min" if j["name"] in dur else ""
        print(f"{i:>3}  {j['name']:<34} {n:>3}/{j['expected']:<3}  {st:<8}  {m}")
    print(f"\n{tot_done}/{len(Q)} jobs done. Log: {os.path.relpath(LOG, HERE)}")


def run(max_hours, only):
    t0 = time.time()
    for j in queue():
        if only and only not in j["name"]:
            continue
        if n_done(j) >= j["expected"]:
            continue
        if max_hours and (time.time() - t0) / 3600 > max_hours:
            log(f"time budget reached ({max_hours} h); stopping before {j['name']}"); return
        log(f"START {j['name']}")
        try:
            r = subprocess.run(j["cmd"], cwd=os.path.dirname(HERE))
        except KeyboardInterrupt:
            log(f"STOPPED by user during {j['name']} (finished (category, seed) files are kept; rerun to resume)")
            return
        if r.returncode != 0:
            log(f"FAILED {j['name']} (exit {r.returncode}); stopping the queue -- check the output above")
            return
        log(f"DONE {j['name']} ({n_done(j)}/{j['expected']} files)")
    log("queue finished")


def compare(a, b, keys):
    A = np.load(a, allow_pickle=True); B = np.load(b, allow_pickle=True)
    assert (A["names"] == B["names"]).all(), "image order differs"
    return {k: float(np.max(np.abs(np.asarray(A[k], float) - np.asarray(B[k], float)))) for k in keys}


def smoke():
    py = sys.executable; root = os.path.dirname(HERE); cat = "candle"
    steps = [
        ("1/4 perturb module self-test", [py, os.path.join(HERE, "perturb.py")]),
        ("2/4 equivalence, gate+HR, no perturbation (visa/candle, seed 0)",
         [py, os.path.join(HERE, "run_cascade_final.py"), "--dataset", "visa", "--stage1", STAGE1, "--lr_size", "320",
          "--seeds", "1", "--categories", cat, "--no_pixel", "--resume", "--out_suffix", "_eqtest"]),
        ("3/4 equivalence, AnomalyDINO, no perturbation (visa/candle, seed 0)",
         [py, os.path.join(HERE, "run_cascade_ad_stage2.py"), "--mode", "acc", "--dataset", "visa", "--seeds", "1",
          "--categories", cat, "--resume", "--variants", "all", "--out_suffix", "_eqtest"]),
        ("4/4 short perturbed run (gain:0.6, gate+HR, visa/candle, seed 0) -- memory/time check",
         [py, os.path.join(HERE, "run_cascade_final.py"), "--dataset", "visa", "--stage1", STAGE1, "--lr_size", "320",
          "--seeds", "1", "--categories", cat, "--no_pixel", "--resume", "--perturb", "gain:0.6", "--out_suffix", "_smoke"]),
    ]
    for title, cmd in steps:
        log(f"SMOKE {title}"); t = time.time()
        r = subprocess.run(cmd, cwd=root)
        log(f"SMOKE {title}: exit {r.returncode}, {time.time() - t:.0f} s")
        if r.returncode != 0:
            log("SMOKE FAILED -- stop and report"); return
    ref_g = os.path.join(EXP, "cascade_final", f"visa_{TAG}_lr320", "scores", f"{cat}_seed0.npz")
    new_g = os.path.join(EXP, "cascade_final", f"visa_{TAG}_lr320_eqtest", "scores", f"{cat}_seed0.npz")
    ref_a = os.path.join(EXP, "cascade_ad_stage2", f"visa_{TAG}_lr320_anomalydino", "scores", f"{cat}_seed0.npz")
    new_a = os.path.join(EXP, "cascade_ad_stage2", f"visa_{TAG}_lr320_anomalydino_eqtest", "scores", f"{cat}_seed0.npz")
    pert = os.path.join(EXP, "cascade_final", f"visa_{TAG}_lr320_pert-gain0.6_smoke", "scores", f"{cat}_seed0.npz")
    g = compare(ref_g, new_g, ["s_vlm_te", "s_vlm_cal", "s_lr_te", "s_lr_cal", "d_te", "d_cal"])
    a = compare(ref_a, new_a, ["d_te_all", "d_cal_all"])
    p = compare(ref_g, pert, ["s_vlm_te", "s_lr_te", "d_te", "s_vlm_cal"])
    res = {"gate_hr_vs_original_maxabs": g, "ad_vs_original_maxabs": a, "perturbed_vs_original_maxabs": p}
    json.dump(res, open(os.path.join(LOGDIR, "smoke_result.json"), "w"), indent=2)
    ok_eq = max(g.values()) < 1e-3 and max(a.values()) < 1e-3
    ok_p = p["s_vlm_cal"] < 1e-6 and p["d_te"] > 1e-3
    log(f"SMOKE equivalence (no perturbation reproduces the original scores): {'PASS' if ok_eq else 'CHECK'} {g} {a}")
    log(f"SMOKE perturbation changes test scores but not calibration scores: {'PASS' if ok_p else 'CHECK'} {p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["status", "smoke", "run"])
    ap.add_argument("--max_hours", type=float, default=0)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    {"status": status, "smoke": smoke, "run": lambda: run(a.max_hours, a.only)}[a.action]() if a.action != "run" else run(a.max_hours, a.only)
