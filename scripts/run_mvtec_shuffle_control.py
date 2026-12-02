"""
run_mvtec_shuffle_control.py -- MVTec AD train+test normal shuffle control
=================================================================================
Tests whether MVTec AD's +3.6 to +7.8 pp clean FAR bias disappears when training
normals and test normals are pooled and randomly shuffled (same code, same bank
size, same N_cal=50, same 20 seeds, same 15 categories):
  1) DINOv3-HR (disjoint bank l=30, cal g=50)
  2) AnomalyDINO (shared bank g U l=80, exact LOO over g=50)
Output: scripts/experiments/w5/mvtec_shuffle_control.json
"""
import json
import math
import os
import sys
import time
import zlib

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ad_datasets import LOADERS, list_categories
import cascade_core as cc

DEFAULT_AD_DIR = os.environ.get("ANOMALYDINO_DIR", os.path.expanduser(os.path.join("~", "Documents", "GitHub", "AnomalyDINO")))
OUT_PATH = os.path.join(HERE, "experiments", "w5", "mvtec_shuffle_control.json")
Q = 0.90
N_GATE, N_LOC = 50, 30
MAX_PATCHES, CORESET, KNN_K, EVAL = 400, 12000, 5, 256
SEEDS = list(range(20))


def conformal(cal, q=Q):
    s = np.sort(np.asarray(cal, float))
    k = min(len(s), int(math.ceil((len(s) + 1) * q - 1e-9)))
    return float(s[k - 1])


def cluster_boot_ci(rows, key, nboot=2000):
    cats = sorted({r["cat"] for r in rows})
    by_c = {c: np.array([r[key] for r in rows if r["cat"] == c], float) for c in cats}
    rng = np.random.default_rng(123)
    bs = []
    for _ in range(nboot):
        draw = rng.choice(cats, len(cats), replace=True)
        bs.append(float(np.mean(np.concatenate([by_c[c] for c in draw]))))
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def run_dinov3_hr(device):
    print("\n=== [1/2] DINOv3-HR (Disjoint) Official vs Shuffled on MVTec AD ===", flush=True)
    cats = list_categories("mvtec")
    # Load only DINOv3-HR backbone via cascade_core (stage1 doesn't matter, we only use hr)
    pipe = cc.Pipeline("oc:ViT-B-16-SigLIP2-256|webli", cats, lr_size=320, hr_size=512, vlm_fp16=True, device=device)
    rows_off, rows_shuf = [], []
    t0 = time.time()
    for cat in cats:
        train_paths, items = LOADERS["mvtec"](cat)
        test_norm_paths = [p for p, l, _ in items if l == 0]
        n_tr, n_te = len(train_paths), len(test_norm_paths)
        n_loc = max(0, min(N_LOC, n_tr - N_GATE))
        all_paths = train_paths + test_norm_paths
        # Extract HR features once for all normal images
        with torch.no_grad():
            HR = [pipe.features(p)["hr"].half().cpu() for p in all_paths]
        for mode, out_list in (("official", rows_off), ("shuffled", rows_shuf)):
            for seed in SEEDS:
                cs = (seed ^ (zlib.crc32(cat.encode()) & 0xFFFFFFFF)) & 0xFFFFFFFF
                rng = np.random.default_rng(cs)
                if mode == "official":
                    perm_tr = rng.permutation(n_tr)
                    g_idx = [int(i) for i in perm_tr[:N_GATE]]
                    l_idx = [int(i) for i in perm_tr[N_GATE:N_GATE + n_loc]]
                    te_idx = list(range(n_tr, n_tr + n_te))
                else:
                    perm_all = rng.permutation(n_tr + n_te)
                    te_idx = [int(i) for i in perm_all[:n_te]]
                    rem = perm_all[n_te:]
                    g_idx = [int(i) for i in rem[:N_GATE]]
                    l_idx = [int(i) for i in rem[N_GATE:N_GATE + n_loc]]
                prs = np.random.default_rng(cs ^ 0x5EED)
                with torch.no_grad():
                    bank = []
                    for i in l_idx:
                        f = HR[i]
                        bank.append(f[prs.choice(f.shape[0], min(MAX_PATCHES, f.shape[0]), replace=False)])
                    bank = torch.cat(bank).to(device).float()
                    if bank.shape[0] > CORESET:
                        bank = bank[torch.from_numpy(prs.choice(bank.shape[0], CORESET, replace=False)).to(device)]
                    d_cal = np.array([float(cc.hr_map(cc.knn_dist(HR[i].to(device).float(), bank, KNN_K), EVAL).max()) for i in g_idx])
                    d_te = np.array([float(cc.hr_map(cc.knn_dist(HR[j].to(device).float(), bank, KNN_K), EVAL).max()) for j in te_idx])
                    del bank
                tau = conformal(d_cal, Q)
                far = float((d_te > tau).mean() * 100.0)
                out_list.append({"cat": cat, "seed": seed, "far": far, "gt15": float(far > 15.0) * 100.0})
        mo = np.mean([r["far"] for r in rows_off if r["cat"] == cat])
        ms = np.mean([r["far"] for r in rows_shuf if r["cat"] == cat])
        print(f"  [{cat:11s}] n_tr={n_tr:3d} n_te={n_te:2d} | Official={mo:5.2f}%  Shuffled={ms:5.2f}%  ({time.time()-t0:.0f}s)", flush=True)
    del pipe
    torch.cuda.empty_cache()
    return {
        "official": {
            "mean_far": float(np.mean([r["far"] for r in rows_off])),
            "ci95_far": cluster_boot_ci(rows_off, "far"),
            "share_gt15": float(np.mean([r["gt15"] for r in rows_off])),
        },
        "shuffled": {
            "mean_far": float(np.mean([r["far"] for r in rows_shuf])),
            "ci95_far": cluster_boot_ci(rows_shuf, "far"),
            "share_gt15": float(np.mean([r["gt15"] for r in rows_shuf])),
        },
        "per_cat": {
            c: {
                "official": float(np.mean([r["far"] for r in rows_off if r["cat"] == c])),
                "shuffled": float(np.mean([r["far"] for r in rows_shuf if r["cat"] == c])),
            } for c in cats
        },
    }


def run_anomalydino(device):
    print("\n=== [2/2] AnomalyDINO (LOO 80-bank) Official vs Shuffled on MVTec AD ===", flush=True)
    assert os.path.isdir(os.path.join(DEFAULT_AD_DIR, "src")), f"AnomalyDINO not found: {DEFAULT_AD_DIR}"
    sys.path.insert(0, DEFAULT_AD_DIR)
    from src.backbones import get_model
    from src.utils import get_dataset_info, augment_image
    from src.post_eval import mean_top1p

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = get_model("dinov2_vits14", device, smaller_edge_size=448)
    _, _, mask_list, rot_list = get_dataset_info("MVTec", "agnostic")
    cats = list_categories("mvtec")
    rows_off, rows_shuf = [], []
    t0 = time.time()

    def extract_ad(p, do_rot, mask_fg):
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        if do_rot:
            imgs = augment_image(img)
        else:
            imgs = [img]
        feats = []
        for im in imgs:
            t, g = model.prepare_image(im)
            f = model.extract_features(t)
            if mask_fg:
                m = model.compute_background_mask(f, g, threshold=10, masking_type=True)
                f = f[m] if m.any() else f
            f = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-12)
            feats.append(torch.from_numpy(f.astype(np.float16)))
        return feats

    def score_1nn_gpu(q_feat, bank_gpu, exclude_mask=None):
        # q_feat: [P, D] float32 on GPU; bank_gpu: [B, D] float32 on GPU
        CHUNK = 65536
        best = torch.full((q_feat.shape[0],), -2.0, device=device)
        for s0 in range(0, bank_gpu.shape[0], CHUNK):
            s1 = min(s0 + CHUNK, bank_gpu.shape[0])
            sim = q_feat @ bank_gpu[s0:s1].T
            if exclude_mask is not None:
                ex = exclude_mask[s0:s1]
                if ex.any():
                    sim[:, ex] = -2.0
            best = torch.maximum(best, sim.max(dim=1).values)
        dists = (1.0 - best).clamp(min=0.0).cpu().numpy()
        return float(mean_top1p(dists))

    for cat in cats:
        train_paths, items = LOADERS["mvtec"](cat)
        test_norm_paths = [p for p, l, _ in items if l == 0]
        n_tr, n_te = len(train_paths), len(test_norm_paths)
        n_loc = max(0, min(N_LOC, n_tr - N_GATE))
        all_paths = train_paths + test_norm_paths
        do_rot = cat in rot_list
        mask_fg = cat in mask_list
        with torch.no_grad():
            # Keep raw (unrotated, index 0) and full augmented list for bank
            FEATS = [extract_ad(p, do_rot, mask_fg) for p in all_paths]
        for mode, out_list in (("official", rows_off), ("shuffled", rows_shuf)):
            for seed in SEEDS:
                cs = (seed ^ (zlib.crc32(cat.encode()) & 0xFFFFFFFF)) & 0xFFFFFFFF
                rng = np.random.default_rng(cs)
                if mode == "official":
                    perm_tr = rng.permutation(n_tr)
                    g_idx = [int(i) for i in perm_tr[:N_GATE]]
                    l_idx = [int(i) for i in perm_tr[N_GATE:N_GATE + n_loc]]
                    te_idx = list(range(n_tr, n_tr + n_te))
                else:
                    perm_all = rng.permutation(n_tr + n_te)
                    te_idx = [int(i) for i in perm_all[:n_te]]
                    rem = perm_all[n_te:]
                    g_idx = [int(i) for i in rem[:N_GATE]]
                    l_idx = [int(i) for i in rem[N_GATE:N_GATE + n_loc]]
                bank_ids = g_idx + l_idx
                with torch.no_grad():
                    chunks, owners = [], []
                    for pos, idx_img in enumerate(bank_ids):
                        for f in FEATS[idx_img]:
                            chunks.append(f)
                            owners.append(torch.full((f.shape[0],), pos, dtype=torch.int32))
                    bank_gpu = torch.cat(chunks).to(device).float()
                    owner_gpu = torch.cat(owners).to(device)
                    d_cal = np.array([
                        score_1nn_gpu(FEATS[idx_img][0].to(device).float(), bank_gpu, owner_gpu == pos)
                        for pos, idx_img in enumerate(g_idx)
                    ])
                    d_te = np.array([
                        score_1nn_gpu(FEATS[j][0].to(device).float(), bank_gpu, None)
                        for j in te_idx
                    ])
                    del bank_gpu, owner_gpu
                tau = conformal(d_cal, Q)
                far = float((d_te > tau).mean() * 100.0)
                out_list.append({"cat": cat, "seed": seed, "far": far, "gt15": float(far > 15.0) * 100.0})
        mo = np.mean([r["far"] for r in rows_off if r["cat"] == cat])
        ms = np.mean([r["far"] for r in rows_shuf if r["cat"] == cat])
        print(f"  [{cat:11s}] n_tr={n_tr:3d} n_te={n_te:2d} | Official={mo:5.2f}%  Shuffled={ms:5.2f}%  ({time.time()-t0:.0f}s)", flush=True)
    return {
        "official": {
            "mean_far": float(np.mean([r["far"] for r in rows_off])),
            "ci95_far": cluster_boot_ci(rows_off, "far"),
            "share_gt15": float(np.mean([r["gt15"] for r in rows_off])),
        },
        "shuffled": {
            "mean_far": float(np.mean([r["far"] for r in rows_shuf])),
            "ci95_far": cluster_boot_ci(rows_shuf, "far"),
            "share_gt15": float(np.mean([r["gt15"] for r in rows_shuf])),
        },
        "per_cat": {
            c: {
                "official": float(np.mean([r["far"] for r in rows_off if r["cat"] == c])),
                "shuffled": float(np.mean([r["far"] for r in rows_shuf if r["cat"] == c])),
            } for c in cats
        },
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device, flush=True)
    out = {
        "dinov3_hr": run_dinov3_hr(device),
        "anomalydino": run_anomalydino(device),
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nSUMMARY:")
    for det, d in out.items():
        print(f"  {det:11s}: Official={d['official']['mean_far']:.2f}% CI{d['official']['ci95_far']} (>15%: {d['official']['share_gt15']:.1f}%) | Shuffled={d['shuffled']['mean_far']:.2f}% CI{d['shuffled']['ci95_far']} (>15%: {d['shuffled']['share_gt15']:.1f}%)")
    print("SAVED ->", OUT_PATH)


if __name__ == "__main__":
    main()
