"""
run_g1_gate_disjoint.py -- G1b: disjoint split-conformal calibration for the joint gate
====================================================================================
Pre-registration: PIPELINE_SPEC.md section 6e.

The gate's test scores are NOT recomputed: reference / bank = the 50 gate normals of the seed,
exactly as in run_cascade_final.py, so s_vlm_te / s_lr_te are read from the existing clean run.
Only new calibration scores are computed: the 30 stage-2 normals (l_idx; toothbrush 10) are scored
against the full 50-image reference without leave-one-out -> a true disjoint split.

Saved per (category, seed): s_vlm_cal_dj, s_lr_cal_dj (len = n_loc).
A consistency check recomputes the scores of the first test image and compares them with the
stored ones (must agree, otherwise the pipeline differs from the original run and we stop).

Usage
  python scripts/run_g1_gate_disjoint.py --dataset mvtec --categories bottle --seeds 1     # smoke
  python scripts/run_g1_gate_disjoint.py --dataset mvtec --seeds 20 --resume
"""
import argparse
import os
import re
import sys
import time
import zlib

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ad_datasets import LOADERS, list_categories  # noqa: E402
import cascade_core as cc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="mvtec")
ap.add_argument("--stage1", default="oc:ViT-B-16-SigLIP2-256|webli")
ap.add_argument("--lr_size", type=int, default=320)
ap.add_argument("--hr_size", type=int, default=512)
ap.add_argument("--alpha", type=float, default=0.3)
ap.add_argument("--n_gate", type=int, default=50)
ap.add_argument("--n_loc", type=int, default=30)
ap.add_argument("--seeds", type=int, default=20)
ap.add_argument("--seed_offset", type=int, default=0)
ap.add_argument("--categories", default="")
ap.add_argument("--resume", action="store_true")
args = ap.parse_args()

KNN_K = 5                                   # same as run_cascade_final.py
dev = "cuda" if torch.cuda.is_available() else "cpu"
cats = [c.strip() for c in args.categories.split(",") if c.strip()] or list_categories(args.dataset)
tag = re.sub(r"[^A-Za-z0-9]+", "_", args.stage1).strip("_")
SRC = os.path.join(HERE, "experiments", "cascade_final", f"{args.dataset}_{tag}_lr{args.lr_size}", "scores")
OUT = os.path.join(HERE, "experiments", "g1_gate_disjoint", f"{args.dataset}_{tag}_lr{args.lr_size}")
os.makedirs(OUT, exist_ok=True)
assert os.path.isdir(SRC), f"original gate run not found: {SRC}"
pipe = cc.Pipeline(args.stage1, cats, args.lr_size, args.hr_size, vlm_fp16=False, device=dev)
seeds = list(range(args.seed_offset, args.seed_offset + args.seeds))


def feats(p, cache):
    if p not in cache:
        f = pipe.features(p, want=("vlm", "lr"))
        # same rounding as run_cascade_final.py (to_cpu: 2-D features stored in fp16, VLM vector unchanged)
        cache[p] = {"vlm": f["vlm"].cpu().float(), "lr": f["lr"].half().cpu().float()}
    return cache[p]


for cat in cats:
    train, items = LOADERS[args.dataset](cat)
    n_pool = len(train)
    if n_pool < args.n_gate + 2:
        print(f"[{cat}] pool too small, skipped"); continue
    n_loc = max(0, min(args.n_loc, n_pool - args.n_gate))
    t_norm, t_anom = pipe.text[cat]
    txt = lambda E: E @ t_anom - E @ t_norm
    todo = [s for s in seeds if not (args.resume and os.path.exists(os.path.join(OUT, f"{cat}_seed{s}.npz")))]
    print(f"\n[{time.strftime('%H:%M:%S')}] [{cat}] pool={n_pool} n_loc={n_loc} seeds_to_run={len(todo)}", flush=True)
    cache, checked = {}, False
    for s in todo:
        cs = (s ^ (zlib.crc32(cat.encode()) & 0xFFFFFFFF)) & 0xFFFFFFFF
        perm = np.random.default_rng(cs).permutation(n_pool)
        g_idx = [int(i) for i in perm[:args.n_gate]]
        l_idx = [int(i) for i in perm[args.n_gate:args.n_gate + n_loc]]
        G = np.load(os.path.join(SRC, f"{cat}_seed{s}.npz"), allow_pickle=True)
        with torch.no_grad():
            Eg = torch.stack([feats(train[i], cache)["vlm"] for i in g_idx]).to(dev)
            ref = torch.nn.functional.normalize(Eg.mean(0), dim=0)
            bankG = torch.cat([feats(train[i], cache)["lr"] for i in g_idx]).to(dev)
            El = torch.stack([feats(train[i], cache)["vlm"] for i in l_idx]).to(dev)
            s_vlm_dj = (args.alpha * (1 - El @ ref) + (1 - args.alpha) * txt(El)).cpu().numpy()
            s_lr_dj = np.array([float(cc.knn_dist(feats(train[i], cache)["lr"].to(dev), bankG, KNN_K).max()) for i in l_idx])
            if not checked:                      # consistency with the original run (first test image)
                f0 = pipe.features(items[0][0], want=("vlm", "lr"))
                f0 = {"vlm": f0["vlm"].cpu().float(), "lr": f0["lr"].half().cpu().float()}
                v0 = float((args.alpha * (1 - f0["vlm"].float().to(dev) @ ref) + (1 - args.alpha) * txt(f0["vlm"].float().to(dev))).item())
                l0 = float(cc.knn_dist(f0["lr"].float().to(dev), bankG, KNN_K).max())
                dv, dl = abs(v0 - float(G["s_vlm_te"][0])), abs(l0 - float(G["s_lr_te"][0]))
                print(f"  check test[0]: |dVLM|={dv:.2e} |dLR|={dl:.2e}", flush=True)
                assert dv < 1e-3 and dl < 1e-3, "pipeline differs from the original gate run -- stop"
                checked = True
        np.savez_compressed(os.path.join(OUT, f"{cat}_seed{s}.npz"), s_vlm_cal_dj=s_vlm_dj, s_lr_cal_dj=s_lr_dj,
                            l_idx=np.array(l_idx), g_idx=np.array(g_idx))
        print(f"  seed {s:>2}: saved ({len(l_idx)} calibration normals)", flush=True)
