"""
run_g3_detectors.py -- G3: PatchCore (WRN-50) and PaDiM (ResNet18) under the common protocol
==========================================================================================
Pre-registration: PIPELINE_SPEC.md section 6d, commit 012f9e8 (28 Nov 2026).

Protocol (same as AnomalyDINO 'all' in run_cascade_ad_stage2.py)
  * same loaders (ad_datasets.py) and the same per-seed permutation (seed_perm):
    g_idx = 50 gate normals, l_idx = 30 stage-2 normals (toothbrush: 50 + 10)
  * detector bank = all 80 normals (g_idx + l_idx)
  * calibration scores d_cal = scores of the 50 gate normals, leave-one-out
  * test scores d_te = scores of all test images against the full bank
  * settings fixed from the existing scripts (run_patchcore_anomalib.py, run_padim_anomalib.py):
      PatchCore: anomalib PatchcoreModel, wide_resnet50_2, layer2+layer3, 256 px, num_neighbors 9,
                 K-Center-Greedy coreset ratio 0.1
      PaDiM    : anomalib PadimModel, resnet18, layer1-3, 256 px
  * scoring always goes through anomalib's own eval forward (pred_score); only the bank /
    Gaussian statistics are swapped for leave-one-out.

Leave-one-out
  PaDiM    : exact. Per-position mean and covariance (unbiased + 0.01*I, as anomalib) recomputed
             without the scored normal (closed-form rank-1 downdate), then inverted.
  PatchCore: approximate (declared in the spec). The coreset is built once from all 80 normals;
             when a normal is scored, coreset rows that came from that image are removed.

Modes
  --selfcheck   short correctness checks on one category, 1 seed (run this first):
                PaDiM: our full-data mean / inverse covariance == anomalib's own fit()
                PatchCore: with the full (uncored) bank a training image scores ~0, and its LOO
                score is > 0 (owner bookkeeping works)
  (default)     acc run, saves scores; --resume skips finished (category, seed) files

Usage
  python scripts/run_g3_detectors.py --detector padim --dataset mvtec --selfcheck
  python scripts/run_g3_detectors.py --detector patchcore --dataset mvtec --selfcheck
  python scripts/run_g3_detectors.py --detector padim --dataset visa --seeds 20 --resume
"""
import argparse
import json
import os
import random
import sys
import time
import warnings
import zlib

warnings.filterwarnings("ignore")

import cv2
import numpy as np
import torch
import torchvision.transforms.v2 as Tv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ad_datasets import LOADERS, list_categories  # noqa: E402

N_GATE, N_LOC = 50, 30
CFG = {
    "patchcore": dict(backbone="wide_resnet50_2", layers=["layer2", "layer3"], num_neighbors=9, coreset_ratio=0.1),
    "padim": dict(backbone="resnet18", layers=["layer1", "layer2", "layer3"]),
}
IMG_SIZE = (256, 256)
TRANSFORM = Tv2.Compose([
    Tv2.ToImage(),                      # first: v2 transforms pass plain numpy arrays through untouched (Resize was skipped)
    Tv2.Resize(IMG_SIZE, antialias=True),
    Tv2.ToDtype(torch.float32, scale=True),
    Tv2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

ap = argparse.ArgumentParser()
ap.add_argument("--detector", choices=["patchcore", "padim"], required=True)
ap.add_argument("--dataset", default="mvtec")
ap.add_argument("--categories", default="")
ap.add_argument("--seeds", type=int, default=20)
ap.add_argument("--seed_offset", type=int, default=0)
ap.add_argument("--resume", action="store_true")
ap.add_argument("--selfcheck", action="store_true")
ap.add_argument("--q", type=float, default=0.90)
args = ap.parse_args()

assert torch.cuda.is_available(), "CUDA GPU required"
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
cats = [c.strip() for c in args.categories.split(",") if c.strip()] or list_categories(args.dataset)
OUT = os.path.join(HERE, "experiments", "g3_detectors", f"{args.dataset}_{args.detector}")
os.makedirs(os.path.join(OUT, "scores"), exist_ok=True)


# ----------------------------------------------------------------- common helpers
def seed_perm(cat, n_pool, seed):
    """Identical to run_cascade_ad_stage2.py / run_cascade_final.py."""
    cs = (seed ^ (zlib.crc32(cat.encode()) & 0xFFFFFFFF)) & 0xFFFFFFFF
    perm = np.random.default_rng(cs).permutation(n_pool)
    n_loc = max(0, min(N_LOC, n_pool - N_GATE))
    return [int(i) for i in perm[:N_GATE]], [int(i) for i in perm[N_GATE:N_GATE + n_loc]]


def set_all_seeds(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def load(p):
    img = cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return TRANSFORM(img).unsqueeze(0).to(dev)


def pred_score(out):
    """anomalib 2.x returns an InferenceBatch; older versions a tuple/dict."""
    if hasattr(out, "pred_score"):
        v = out.pred_score
    elif isinstance(out, dict):
        v = out["pred_score"]
    elif isinstance(out, (tuple, list)):
        v = out[1] if len(out) > 1 and out[1].numel() == 1 else out[0].amax()
    else:
        raise TypeError(type(out))
    return float(v.reshape(-1)[0])


def auc(y, s):
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.bincount(inv, weights=r) / cnt)[inv]
    p = y == 1; n1, n0 = int(p.sum()), int((~p).sum())
    return (r[p].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) * 100


def conformal(cal, q):
    c = np.sort(np.asarray(cal, dtype=float))
    k = min(len(c), int(np.ceil((len(c) + 1) * q - 1e-9)))
    return float(c[k - 1])


def names_of(items):
    return np.array(["/".join(os.path.normpath(p).replace("\\", "/").split("/")[-3:]) for p, _, _ in items])


# ----------------------------------------------------------------- PaDiM
def new_padim(seed):
    from anomalib.models.image.padim.torch_model import PadimModel
    set_all_seeds(seed)          # fixes the random feature subset (model.idx) per seed
    c = CFG["padim"]
    return PadimModel(backbone=c["backbone"], layers=c["layers"], pre_trained=True).to(dev)


def padim_embed(model, paths):
    """Reduced embeddings (B, C, H, W) via anomalib's own train-mode forward."""
    model.train()
    if hasattr(model, "memory_bank"):
        model.memory_bank = []
    E = []
    with torch.no_grad():
        for p in paths:
            out = model(load(p))
            if not torch.is_tensor(out):                  # versions that only store internally
                out = model.memory_bank[-1]
            E.append(out.detach())
    return torch.cat(E)                                   # (N, C, H, W)


def gauss_stats(E):
    """E: (N, C, HW) float64. Returns mean (C, HW), centered scatter S (HW, C, C)."""
    m = E.mean(0)
    X = (E - m).permute(2, 0, 1)                          # (HW, N, C)
    S = X.transpose(1, 2) @ X                             # (HW, C, C)
    return m, S


def inv_cov(S, n_obs):
    C = S.shape[-1]
    cov = S / (n_obs - 1) + 0.01 * torch.eye(C, dtype=S.dtype, device=S.device)
    return torch.linalg.inv(cov)


def set_gauss(model, mean, inv):
    g = model.gaussian
    g.mean = mean.float().contiguous()
    g.inv_covariance = inv.float().contiguous()


def padim_seed(cat, train, items, seed, model_cache):
    g_idx, l_idx = seed_perm(cat, len(train), seed)
    model = new_padim(seed)
    bank_paths = [train[i] for i in g_idx + l_idx]
    E = padim_embed(model, bank_paths).double()
    n, C, H, W = E.shape
    E = E.reshape(n, C, H * W)
    m, S = gauss_stats(E)
    model.eval()
    set_gauss(model, m, inv_cov(S, n))
    with torch.no_grad():
        d_te = np.array([pred_score(model(load(p))) for p, _, _ in items])
        d_cal = []
        for a in range(len(g_idx)):                       # gate normals are the first 50 bank rows
            x = E[a]
            m_a = (n * m - x) / (n - 1)
            u = (x - m).T.unsqueeze(-1)                   # (HW, C, 1)
            S_a = S - (n / (n - 1)) * (u @ u.transpose(1, 2))
            set_gauss(model, m_a, inv_cov(S_a, n - 1))
            d_cal.append(pred_score(model(load(train[g_idx[a]]))))
    del model, E, S
    torch.cuda.empty_cache()
    return np.array(d_cal), d_te, g_idx, l_idx


def padim_selfcheck(cat, train):
    g_idx, l_idx = seed_perm(cat, len(train), 0)
    paths = [train[i] for i in g_idx + l_idx]
    model = new_padim(0)
    E = padim_embed(model, paths)
    # anomalib's own fit on the same embeddings
    model.memory_bank = [E]
    model.fit()
    ref_mean, ref_inv = model.gaussian.mean.double(), model.gaussian.inv_covariance.double()
    n, C, H, W = E.shape
    m, S = gauss_stats(E.double().reshape(n, C, H * W))
    inv = inv_cov(S, n)
    dm = float((m.to(ref_mean.device) - ref_mean).abs().max())
    di = float(((inv.to(ref_inv.device) - ref_inv).abs().max()) / ref_inv.abs().max())
    print(f"[selfcheck padim] max|mean diff| = {dm:.2e}   max rel |inv-cov diff| = {di:.2e}")
    model.eval()
    with torch.no_grad():
        s_ref = pred_score(model(load(paths[0])))
        set_gauss(model, m, inv)
        s_our = pred_score(model(load(paths[0])))
    print(f"[selfcheck padim] score of bank image 0: anomalib fit {s_ref:.6f} vs ours {s_our:.6f}")
    # anomalib computes the covariance in float32, we in float64; inverting a near-singular covariance amplifies the
    # rounding to ~1e-3 relative (observed 1.00e-03 on 30 Nov). Decisive check = identical image scores.
    ok = dm < 1e-4 and di < 1e-2 and abs(s_ref - s_our) <= 1e-3 * max(1.0, abs(s_ref))
    print("[selfcheck padim]", "PASS" if ok else "FAIL")
    return ok


# ----------------------------------------------------------------- PatchCore
def new_patchcore(seed):
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel
    set_all_seeds(seed)
    c = CFG["patchcore"]
    return PatchcoreModel(layers=c["layers"], backbone=c["backbone"], pre_trained=True,
                          num_neighbors=c["num_neighbors"]).to(dev)


def patchcore_embed(model, paths):
    """Patch embeddings (rows) and owner index per row, via anomalib's train-mode forward."""
    model.train()
    rows, owner = [], []
    with torch.no_grad():
        for a, p in enumerate(paths):
            e = model(load(p))
            if not torch.is_tensor(e):                    # versions that only store internally
                e = model.embedding_store[-1]
            e = e.detach()
            if e.dim() == 4:                             # (1, C, H, W) in some versions -> rows
                e = e.permute(0, 2, 3, 1).reshape(-1, e.shape[1])
            rows.append(e); owner += [a] * e.shape[0]
    if hasattr(model, "embedding_store"):
        model.embedding_store = []
    return torch.cat(rows), torch.tensor(owner, device=dev)


def coreset_idx(E, ratio, seed):
    from anomalib.models.components.sampling import KCenterGreedy
    set_all_seeds(seed)
    sampler = KCenterGreedy(embedding=E, sampling_ratio=ratio)
    return torch.as_tensor(sampler.select_coreset_idxs(), device=E.device, dtype=torch.long)


def set_bank(model, B):
    model.memory_bank = B.contiguous()


def patchcore_seed(cat, train, items, seed, model_cache):
    g_idx, l_idx = seed_perm(cat, len(train), seed)
    if "pc" not in model_cache:                           # backbone is deterministic: one model per run
        model_cache["pc"] = new_patchcore(0)
    model = model_cache["pc"]
    E, owner = patchcore_embed(model, [train[i] for i in g_idx + l_idx])
    idx = coreset_idx(E, CFG["patchcore"]["coreset_ratio"], seed)
    core, core_owner = E[idx], owner[idx]
    del E
    model.eval()
    set_bank(model, core)
    with torch.no_grad():
        d_te = np.array([pred_score(model(load(p))) for p, _, _ in items])
        d_cal = []
        for a in range(len(g_idx)):
            set_bank(model, core[core_owner != a])
            d_cal.append(pred_score(model(load(train[g_idx[a]]))))
    set_bank(model, torch.empty(0, device=dev))
    torch.cuda.empty_cache()
    return np.array(d_cal), d_te, g_idx, l_idx


def patchcore_selfcheck(cat, train):
    g_idx, l_idx = seed_perm(cat, len(train), 0)
    paths = [train[i] for i in g_idx + l_idx][:10]
    model = new_patchcore(0)
    E, owner = patchcore_embed(model, paths)
    per_img = int((owner == 0).sum())
    print(f"[selfcheck patchcore] rows per image = {per_img} (expected 32x32 = 1024 at 256 px), total rows = {E.shape[0]}, dim = {E.shape[1]}")
    assert per_img == 1024, "input is not 256 px -> resize not applied"
    model.eval()
    with torch.no_grad():
        set_bank(model, E)
        s_in = pred_score(model(load(paths[0])))
        set_bank(model, E[owner != 0])
        s_loo = pred_score(model(load(paths[0])))
    print(f"[selfcheck patchcore] image 0 with itself in bank: {s_in:.6f}   LOO: {s_loo:.6f}")
    idx = coreset_idx(E, CFG["patchcore"]["coreset_ratio"], 0)
    print(f"[selfcheck patchcore] coreset rows = {len(idx)} ({len(idx) / E.shape[0]:.3f} of bank)")
    # self-distance is not exactly 0: anomalib's euclidean distance uses |x|^2 + |y|^2 - 2xy (float rounding, then sqrt);
    # criterion (fixed 30 Nov, before any real run): self score < 1 % of the LOO score
    ok = s_in < 0.01 * s_loo and abs(len(idx) / E.shape[0] - 0.1) < 0.01
    print("[selfcheck patchcore]", "PASS" if ok else "FAIL")
    return ok


# ----------------------------------------------------------------- main
def main():
    run_seed = padim_seed if args.detector == "padim" else patchcore_seed
    if args.selfcheck:
        cat = cats[0]
        train, _ = LOADERS[args.dataset](cat)
        ok = (padim_selfcheck if args.detector == "padim" else patchcore_selfcheck)(cat, train)
        sys.exit(0 if ok else 1)

    seeds = list(range(args.seed_offset, args.seed_offset + args.seeds))
    cache = {}
    for cat in cats:
        train, items = LOADERS[args.dataset](cat)
        if len(train) < N_GATE + 2:
            print(f"[{cat}] pool too small ({len(train)}), skipped"); continue
        y = np.array([l for _, l, _ in items]); names = names_of(items)
        todo = [s for s in seeds if not (args.resume and os.path.exists(os.path.join(OUT, "scores", f"{cat}_seed{s}.npz")))]
        print(f"\n[{time.strftime('%H:%M:%S')}] [{cat}] pool={len(train)} test={len(items)} seeds_to_run={len(todo)}", flush=True)
        for s in todo:
            t0 = time.time()
            d_cal, d_te, g_idx, l_idx = run_seed(cat, train, items, s, cache)
            np.savez_compressed(os.path.join(OUT, "scores", f"{cat}_seed{s}.npz"), y=y, names=names, d_te=d_te,
                                d_cal=d_cal, g_idx=np.array(g_idx), l_idx=np.array(l_idx))
            tau = conformal(d_cal, args.q)
            far = float((d_te[y == 0] > tau).mean() * 100)
            print(f"  [{time.strftime('%H:%M:%S')}] seed {s:>2}: AUROC={auc(y, d_te):.2f}  FAR@conf={far:.1f}%  ({time.time() - t0:.0f} s)", flush=True)
    summarise(seeds)


def summarise(seeds):
    au, fa = [], []
    for s in seeds:
        a_c, f_c = [], []
        for cat in cats:
            f = os.path.join(OUT, "scores", f"{cat}_seed{s}.npz")
            if not os.path.exists(f):
                break
            A = np.load(f, allow_pickle=True)
            a_c.append(auc(A["y"], A["d_te"]))
            f_c.append(float((A["d_te"][A["y"] == 0] > conformal(A["d_cal"], args.q)).mean() * 100))
        else:
            if a_c:
                au.append(np.mean(a_c)); fa.append(np.mean(f_c))
    res = {"detector": args.detector, "dataset": args.dataset, "config": CFG[args.detector], "n_seeds_complete": len(au),
           "auroc_mean": float(np.mean(au)) if au else None, "auroc_sd": float(np.std(au, ddof=1)) if len(au) > 1 else None,
           "far_conformal_mean": float(np.mean(fa)) if fa else None,
           "note": "category mean per seed, then mean/SD over complete seeds; FAR on test normals at conformal q threshold"}
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
