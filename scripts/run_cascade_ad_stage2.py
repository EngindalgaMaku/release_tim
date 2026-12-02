"""
run_cascade_ad_stage2.py -- E15b: calibrated joint gate + AnomalyDINO as Stage-2
================================================================================
Same gate, same calibration, same seeds and reference images as run_cascade_final.py /
run_fps_final.py; only Stage-2 is replaced by the official AnomalyDINO pipeline
(dinov2_vits14, 448 px, 'agnostic' preprocessing, 1-NN cosine distance, mean of the top-1%
patch distances; official building blocks imported from the AnomalyDINO repository, kNN on
the GPU in exact fp32 as in run_anomalydino_e15.py).

Stage-2 bank variants (total budget is always the 50 gate + 30 HR normals of the seed):
  disjoint  AnomalyDINO bank = the 30 HR normals (perm[50:80]); Stage-2 calibration scores
            d_cal = AnomalyDINO scores of the 50 gate normals against this bank.
            Same structure as our DINOv3 Stage-2 (banks disjoint).
  all       AnomalyDINO bank = all 80 normals (perm[:80]); d_cal of the 50 gate normals is
            leave-one-out (the 8 rotations of the scored image are excluded from the bank).

Modes
  acc  Gate scores are read from the existing run_cascade_final.py score files of the same
       seed (identical gate, verified by test-image names); AnomalyDINO Stage-2 scores are
       computed and saved; strict-cascade AUROC, gate recall and skip rate are summarised.
  fps  Integrated timing: one read (cascade_core), VLM + LR gate on the GPU, AnomalyDINO
       Stage-2; component timing for every image (as run_fps_final.py) + wall clock of the
       real joint->AnomalyDINO loop. One category's banks on the GPU at a time.
       --prevalence / --stream_seed as in run_fps_final.py (E17 on this pipeline).

Usage
  python scripts/run_cascade_ad_stage2.py --mode acc --dataset mvtec --categories bottle --seeds 2   # smoke test
  python scripts/run_cascade_ad_stage2.py --mode acc --dataset mvtec --seeds 20
  python scripts/run_cascade_ad_stage2.py --mode fps --dataset ksdd2 --variant all --repeats 3
"""
import argparse
import json
import os
import platform
import sys
import time
import zlib

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ad_datasets import LOADERS, list_categories  # noqa: E402

DEFAULT_AD_DIR = os.environ.get("ANOMALYDINO_DIR", os.path.expanduser(os.path.join("~", "Documents", "GitHub", "AnomalyDINO")))
OFFICIAL_NAME = {"mvtec": "MVTec", "visa": "VisA"}
N_GATE, N_LOC = 50, 30

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["acc", "fps"], required=True)
ap.add_argument("--dataset", default="mvtec")
ap.add_argument("--stage1", default="oc:ViT-B-16-SigLIP2-256|webli")
ap.add_argument("--lr_size", type=int, default=320)
ap.add_argument("--alpha", type=float, default=0.3)
ap.add_argument("--q", type=float, default=0.90, help="fps mode: gate quantile")
ap.add_argument("--threshold", choices=["conformal", "linear"], default="conformal", help="threshold rule (primary since 26 Nov: conformal)")
ap.add_argument("--q_grid", default="0.5,0.6,0.7,0.8,0.85,0.9,0.95")
ap.add_argument("--seeds", type=int, default=20)
ap.add_argument("--seed_offset", type=int, default=0)
ap.add_argument("--variants", nargs="+", default=["disjoint", "all"], choices=["disjoint", "all"])
ap.add_argument("--variant", default="all", choices=["disjoint", "all"], help="fps mode bank (default all = 80 normals, same as the accuracy tables)")
ap.add_argument("--categories", default="")
ap.add_argument("--anomalydino_dir", default=DEFAULT_AD_DIR)
ap.add_argument("--resolution", type=int, default=448)
ap.add_argument("--preprocess", default="agnostic")
ap.add_argument("--num_threads", type=int, default=4, help="BLAS/OpenCV thread limit (PCA masking), official default 4")
ap.add_argument("--knn_chunk", type=int, default=65536, help="bank rows per 1-NN chunk; 131072 saturates 8 GB VRAM here because the gate models are also loaded (28 Nov 2026)")
ap.add_argument("--te_fp16", action="store_true", help="acc mode: keep test features in fp16 in RAM (large datasets, e.g. ksdd2)")
ap.add_argument("--resume", action="store_true")
ap.add_argument("--perturb", default="", help="G2: perturbation applied to TEST images (acc mode), e.g. gain:0.6")
ap.add_argument("--perturb_ref", action="store_true", help="G2 arm 2: same perturbation on reference/calibration images")
ap.add_argument("--out_suffix", default="", help="extra output-folder suffix (gate run with the same suffix is used)")
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--warmup", type=int, default=20)
ap.add_argument("--prevalence", type=float, default=0.0)
ap.add_argument("--stream_seed", type=int, default=0)
args = ap.parse_args()

assert torch.cuda.is_available(), "CUDA GPU required"
assert os.path.isdir(os.path.join(args.anomalydino_dir, "src")), f"AnomalyDINO repo not found: {args.anomalydino_dir}"
sys.path.insert(0, args.anomalydino_dir)
from src.backbones import get_model  # noqa: E402
from src.utils import get_dataset_info, augment_image  # noqa: E402
from src.post_eval import mean_top1p  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
if args.num_threads > 0:
    from threadpoolctl import threadpool_limits
    threadpool_limits(args.num_threads)
    torch.set_num_threads(args.num_threads)          # same as run_anomalydino_e15.py (27 Nov 2026)
    cv2.setNumThreads(args.num_threads)

dev = "cuda"
cats = [c.strip() for c in args.categories.split(",") if c.strip()] or list_categories(args.dataset)
base_ds = "mvtec_ad2" if args.dataset.startswith("mvtec_ad2") else args.dataset
if base_ds in OFFICIAL_NAME:
    _, _, MASKING, ROTATION = get_dataset_info(OFFICIAL_NAME[base_ds], args.preprocess)
else:  # official default for custom datasets ('agnostic_no_mask'): no masking, rotation
    MASKING, ROTATION = {c: False for c in cats}, {c: True for c in cats}
ad = get_model("dinov2_vits14", dev, smaller_edge_size=args.resolution)
TAG = "oc_" + args.stage1[3:].replace("-", "_").replace("|", "_") if args.stage1.startswith("oc:") else args.stage1
PTAG = ("_pert-" + args.perturb.replace(":", "") + ("_ref" if args.perturb_ref else "")) if args.perturb else ""
GATE_RUN = os.path.join(HERE, "experiments", "cascade_final", f"{args.dataset}_{TAG}_lr{args.lr_size}" + PTAG + args.out_suffix)


def seed_perm(cat, n_pool, seed):
    cs = (seed ^ (zlib.crc32(cat.encode()) & 0xFFFFFFFF)) & 0xFFFFFFFF
    perm = np.random.default_rng(cs).permutation(n_pool)
    n_loc = max(0, min(N_LOC, n_pool - N_GATE))
    return [int(i) for i in perm[:N_GATE]], [int(i) for i in perm[N_GATE:N_GATE + n_loc]]


def read_rgb(p):
    return cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def read_rgb_test(p):
    """G2: test images perturbed when --perturb is set."""
    img = read_rgb(p)
    if args.perturb:
        import perturb
        img = perturb.apply_hwc(img, args.perturb, p)
    return img


def read_rgb_ref(p):
    """G2 arm 2: reference/calibration images perturbed only with --perturb_ref."""
    img = read_rgb(p)
    if args.perturb and args.perturb_ref:
        import perturb
        img = perturb.apply_hwc(img, args.perturb, p)
    return img


def ad_ref(img, rotation):
    """Rotated reference features (official: no masking of references). Rotation 0 = original image."""
    feats, grid0 = [], None
    for j, im in enumerate(augment_image(img) if rotation else [img]):
        t, grid = ad.prepare_image(im)
        feats.append(torch.from_numpy(ad.extract_features(t)))  # CPU; bank is assembled once on the GPU
        if j == 0:
            grid0 = grid
    return feats, grid0


def ad_test_feat(img, masking):
    t, grid = ad.prepare_image(img)
    f = ad.extract_features(t)
    m = ad.compute_background_mask(f, grid, threshold=10, masking_type=masking) if masking else np.ones(f.shape[0], dtype=bool)
    return f, m


def mask_of(f_np, grid, masking):
    return ad.compute_background_mask(f_np, grid, threshold=10, masking_type=masking) if masking else np.ones(f_np.shape[0], dtype=bool)


def knn_min_dist(q, bank, excl=None):
    """Exact 1-NN cosine distance; rows of `bank` with excl==True are ignored (LOO)."""
    q = torch.nn.functional.normalize(q, dim=1)
    best = None
    for s in range(0, bank.shape[0], args.knn_chunk):
        sim = q @ bank[s:s + args.knn_chunk].T
        if excl is not None:
            e = excl[s:s + args.knn_chunk]
            if bool(e.any()):
                sim[:, e] = -2.0
        m = sim.max(dim=1).values
        best = m if best is None else torch.maximum(best, m)
    return (1.0 - best).clamp_min(0.0)


def ad_score(f_np, m, bank, excl=None):
    d = knn_min_dist(torch.from_numpy(f_np[m]).to(dev).float(), bank, excl).cpu().numpy()
    out = np.zeros(m.shape[0], dtype=float)
    out[m] = d
    return float(mean_top1p(out.flatten()))


def calib_threshold(cal, q, rule="conformal"):
    c = np.sort(np.asarray(cal, dtype=float))
    if rule == "linear":
        return float(np.quantile(c, q))
    k = min(len(c), int(np.ceil((len(c) + 1) * q - 1e-9)))
    return float(c[k - 1])


def zsc(s, cal):
    return (s - float(np.mean(cal))) / max(float(np.std(cal, ddof=1)), 1e-6)


def auc(y, s):
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.bincount(inv, weights=r) / cnt)[inv]
    p = y == 1; n1, n0 = int(p.sum()), int((~p).sum())
    return (r[p].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) * 100


# ======================================================================== acc
def run_acc():
    assert os.path.isdir(os.path.join(GATE_RUN, "scores")), f"gate score files not found: {GATE_RUN}"
    seeds = list(range(args.seed_offset, args.seed_offset + args.seeds))
    out_dir = os.path.join(HERE, "experiments", "cascade_ad_stage2", f"{args.dataset}_{TAG}_lr{args.lr_size}_anomalydino" + PTAG + args.out_suffix)
    os.makedirs(os.path.join(out_dir, "scores"), exist_ok=True)
    for cat in cats:
        train, items = LOADERS[args.dataset](cat)
        if len(train) < N_GATE + 2:
            print(f"[{cat}] pool too small ({len(train)}), skipped")
            continue
        y = np.array([l for _, l, _ in items])
        names = np.array(["/".join(os.path.normpath(p).replace("\\", "/").split("/")[-3:]) for p, _, _ in items])
        todo = [s for s in seeds if not (args.resume and os.path.exists(os.path.join(out_dir, "scores", f"{cat}_seed{s}.npz")))]
        print(f"\n[{cat}] pool={len(train)} test={len(items)} masking={MASKING[cat]} rotation={ROTATION[cat]} seeds_to_run={len(todo)}")
        if not todo:
            continue
        with torch.inference_mode():
            TE = [ad_test_feat(read_rgb_test(p), MASKING[cat]) for p, _, _ in items]
            if args.te_fp16:
                TE = [(f.astype(np.float16), m) for f, m in TE]
            for s in todo:
                G = np.load(os.path.join(GATE_RUN, "scores", f"{cat}_seed{s}.npz"), allow_pickle=True)
                assert (G["names"] == names).all(), f"test image order differs from gate run ({cat}, seed {s})"
                g_idx, l_idx = seed_perm(cat, len(train), s)
                rows, owner, cal_feats = [], [], []
                for a, i in enumerate(g_idx):                       # gate normals: bank rows (owner a) + calibration feature
                    feats, grid = ad_ref(read_rgb_ref(train[i]), ROTATION[cat])
                    rows += feats; owner += [a] * sum(f.shape[0] for f in feats)
                    f0 = feats[0].numpy()
                    cal_feats.append((f0, mask_of(f0, grid, MASKING[cat])))
                for i in l_idx:                                     # HR normals: bank rows (owner -1)
                    feats, _ = ad_ref(read_rgb_ref(train[i]), ROTATION[cat])
                    rows += feats; owner += [-1] * sum(f.shape[0] for f in feats)
                bank = torch.cat(rows).float().to(dev)
                del rows
                bank /= bank.norm(dim=1, keepdim=True).clamp_min(1e-12)   # in place (peak GPU memory)
                owner = torch.tensor(owner, device=dev)
                rec = dict(y=y, names=names, n_loc=len(l_idx), g_idx=np.array(g_idx), l_idx=np.array(l_idx))
                if "disjoint" in args.variants:
                    bD = bank[owner == -1]
                    rec["d_te_disjoint"] = np.array([ad_score(f, m, bD) for f, m in TE])
                    rec["d_cal_disjoint"] = np.array([ad_score(f, m, bD) for f, m in cal_feats])
                    del bD
                if "all" in args.variants:
                    rec["d_te_all"] = np.array([ad_score(f, m, bank) for f, m in TE])
                    rec["d_cal_all"] = np.array([ad_score(f, m, bank, excl=(owner == a)) for a, (f, m) in enumerate(cal_feats)])
                del bank, owner
                torch.cuda.empty_cache()
                np.savez_compressed(os.path.join(out_dir, "scores", f"{cat}_seed{s}.npz"), **rec)
                msg = " ".join(f"{v}={auc(y, rec['d_te_' + v]):.2f}" for v in args.variants if 'd_te_' + v in rec)
                print(f"  seed {s:>2}: AnomalyDINO-only {msg} | DINOv3-HR={auc(y, G['d_te']):.2f}", flush=True)
        del TE
    summarise(out_dir, seeds)


def summarise(out_dir, seeds):
    qs = [float(x) for x in args.q_grid.split(",") if x.strip()]
    res = {}
    for v in args.variants:
        acc = {}
        for s in seeds:
            per = {}
            for cat in cats:
                fs = os.path.join(out_dir, "scores", f"{cat}_seed{s}.npz")
                if not os.path.exists(fs):
                    continue
                A = np.load(fs, allow_pickle=True)
                if "d_te_" + v not in A:
                    continue
                G = np.load(os.path.join(GATE_RUN, "scores", f"{cat}_seed{s}.npz"), allow_pickle=True)
                y = G["y"]
                zv, zl = zsc(G["s_vlm_te"], G["s_vlm_cal"]), zsc(G["s_lr_te"], G["s_lr_cal"])
                jc = zsc(G["s_vlm_cal"], G["s_vlm_cal"]) + zsc(G["s_lr_cal"], G["s_lr_cal"])
                za = zsc(A["d_te_" + v], A["d_cal_" + v])
                zh = zsc(G["d_te"], G["d_cal"])
                r = {"anomalydino_only": auc(y, A["d_te_" + v]), "dinov3_hr_only": auc(y, G["d_te"])}
                for q in qs:
                    fl = (zv + zl) > calib_threshold(jc, q, args.threshold)
                    # primary ranking (26 Nov 2026): flagged images ranked by the Stage-2 score alone;
                    # '_fus' = VLM-fusion ranking (1e6 + z_vlm + z_stage2), kept as an ablation row
                    r[f"joint_ad_q{q:g}"] = auc(y, np.where(fl, 1e6 + za, zv + zl))
                    r[f"joint_ad_fus_q{q:g}"] = auc(y, np.where(fl, 1e6 + zv + za, zv + zl))
                    r[f"joint_hr_q{q:g}"] = auc(y, np.where(fl, 1e6 + zh, zv + zl))
                    r[f"joint_hr_fus_q{q:g}"] = auc(y, np.where(fl, 1e6 + zv + zh, zv + zl))
                    r[f"gate_recall_q{q:g}"] = float(fl[y == 1].mean() * 100)
                    r[f"skip_q{q:g}"] = float((~fl[y == 0]).mean() * 100)
                per[cat] = r
            if len(per) == len([c for c in cats if os.path.exists(os.path.join(out_dir, "scores", f"{c}_seed{s}.npz"))]) and per:
                for k in next(iter(per.values())):
                    acc.setdefault(k, []).append(float(np.mean([per[c][k] for c in per])))
        res[v] = {k: {"mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0, "n_seeds": len(x)}
                  for k, x in acc.items()}
    summary = {"config": vars(args), "gate_run": os.path.basename(GATE_RUN), "categories": cats,
               "masking": {c: bool(MASKING[c]) for c in cats}, "rotation": {c: bool(ROTATION[c]) for c in cats},
               "results": res,
               "notes": "Strict ranking: flagged = 1e6 + z_stage2 (primary), unflagged = gate score. z-scores from calibration "
                        "normals only. *_fus: flagged ranked by 1e6 + z_vlm + z_stage2 (VLM-fusion ablation). Category mean per seed, then mean/SD over seeds."}
    with open(os.path.join(out_dir, f"summary_{args.threshold}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    for v, r in res.items():
        if not r:
            continue
        print(f"\n== variant {v} ({r['anomalydino_only']['n_seeds']} seeds)")
        print(f"  AnomalyDINO only {r['anomalydino_only']['mean']:.2f}  |  DINOv3-HR only {r['dinov3_hr_only']['mean']:.2f}")
        for q in qs:
            print(f"  q={q:<4g} joint->AD {r[f'joint_ad_q{q:g}']['mean']:.2f}+-{r[f'joint_ad_q{q:g}']['sd']:.2f}"
                  f" (fus {r[f'joint_ad_fus_q{q:g}']['mean']:.2f}) | joint->HR {r[f'joint_hr_q{q:g}']['mean']:.2f} | recall {r[f'gate_recall_q{q:g}']['mean']:.1f}"
                  f" | skip {r[f'skip_q{q:g}']['mean']:.1f}")
    print(f"\nSaved -> {out_dir}")


# ======================================================================== fps
def run_fps():
    import cascade_core as cc
    pipe = cc.Pipeline(args.stage1, cats, args.lr_size, 512, device=dev, load_dino=True)
    K = 5
    sync = torch.cuda.synchronize

    @torch.no_grad()
    def setup(cat):
        train, items = LOADERS[args.dataset](cat)
        if args.prevalence > 0:
            norm = [it for it in items if it[1] == 0]; anom = [it for it in items if it[1] == 1]
            n_a = min(int(round(args.prevalence / (1.0 - args.prevalence) * len(norm))), len(anom))
            rs = np.random.default_rng((args.stream_seed * 1000003) ^ (zlib.crc32(cat.encode()) & 0xFFFFFFFF))
            keep = sorted(rs.choice(len(anom), n_a, replace=False).tolist()) if n_a > 0 else []
            items = norm + [anom[i] for i in keep]; rs.shuffle(items)
        g_idx, l_idx = seed_perm(cat, len(train), args.seed_offset)
        tn, ta = pipe.text[cat]
        F_ = [pipe.features(train[i], want=("vlm", "lr")) for i in g_idx]
        Eg = torch.stack([f["vlm"] for f in F_])
        refs = torch.nn.functional.normalize(Eg.sum(0, keepdim=True) - Eg, dim=-1)
        s_cal = (args.alpha * (1 - (Eg * refs).sum(1)) + (1 - args.alpha) * (Eg @ ta - Eg @ tn)).cpu().numpy()
        ref = torch.nn.functional.normalize(Eg.mean(0), dim=0)
        lr_list = [f["lr"] for f in F_]
        bankG = torch.cat(lr_list)
        own = torch.arange(len(lr_list), device=dev).repeat_interleave(lr_list[0].shape[0])
        cal_lr = []
        for a, q_ in enumerate(lr_list):
            sim = q_ @ bankG.T; sim[:, own == a] = -2.0
            cal_lr.append(float((1.0 - sim.topk(K, dim=1).values).mean(1).max()))
        cal_lr = np.asarray(cal_lr)
        mu_v, sd_v = float(s_cal.mean()), max(float(s_cal.std(ddof=1)), 1e-6)
        mu_l, sd_l = float(cal_lr.mean()), max(float(cal_lr.std(ddof=1)), 1e-6)
        tau = calib_threshold((s_cal - mu_v) / sd_v + (cal_lr - mu_l) / sd_l, args.q, args.threshold)
        rows = []
        for i in (l_idx if args.variant == "disjoint" else g_idx + l_idx):
            rows += ad_ref(read_rgb(train[i]), ROTATION[cat])[0]
        bank = torch.cat(rows).float().to(dev)
        del rows
        bank /= bank.norm(dim=1, keepdim=True).clamp_min(1e-12)
        sync()
        return dict(items=items, ref=ref, tn=tn, ta=ta, bankG=bankG, bank=bank, mu_v=mu_v, sd_v=sd_v,
                    mu_l=mu_l, sd_l=sd_l, tau=tau, masking=MASKING[cat])

    @torch.no_grad()
    def gate(x, C):
        f = pipe.vlm_embed(pipe.vlm_prep(x))
        sv = float(args.alpha * (1 - f @ C["ref"]) + (1 - args.alpha) * (f @ C["ta"] - f @ C["tn"]))
        sync(); t1 = time.perf_counter()
        sl = float(cc.knn_dist(pipe.dino_tokens(pipe.prep_lr(x)), C["bankG"], K).max())
        return sv, sl, t1

    @torch.no_grad()
    def stage2(x, C):
        img = x.permute(1, 2, 0).contiguous().cpu().numpy()   # same decoded image as the gate (single read)
        f, m = ad_test_feat(img, C["masking"])
        return ad_score(f, m, C["bank"])

    def joint(sv, sl, C):
        return ((sv - C["mu_v"]) / C["sd_v"] + (sl - C["mu_l"]) / C["sd_l"]) > C["tau"]

    tot = {"read": [0.0] * args.repeats, "vlm": [0.0] * args.repeats, "lr": [0.0] * args.repeats,
           "ad": [0.0] * args.repeats, "ad_flagged": [0.0] * args.repeats}
    walls = [0.0] * args.repeats
    n_tot, n_flag, n_anom, warmed, bank_rows = 0, 0, 0, False, {}
    torch.cuda.reset_peak_memory_stats()
    print(f"[{time.strftime('%H:%M:%S')}] models loaded, starting timing", flush=True)
    for cat in cats:
        C = setup(cat)
        bank_rows[cat] = int(C["bank"].shape[0])
        print(f"[{time.strftime('%H:%M:%S')}] [{cat}] banks ready ({bank_rows[cat]} rows), timing {len(C['items'])} images x {args.repeats}", flush=True)
        paths = [(p, l) for p, l, _ in C["items"]]

        def timed(p):
            sync(); a = time.perf_counter(); x = cc.read_image(p, dev); sync(); b = time.perf_counter()
            sv, sl, t1 = gate(x, C); sync(); c = time.perf_counter()
            _ = stage2(x, C); sync(); d = time.perf_counter()
            return (b - a), (t1 - b), (c - t1), (d - c), bool(joint(sv, sl, C))

        if not warmed:
            for p, _ in paths[:args.warmup]:
                timed(p)
            warmed = True
        for p, _ in paths[:2]:
            timed(p)
        flags = None
        snap = {k: sum(v) for k, v in tot.items()}
        for r in range(args.repeats):
            fr = []
            for p, _ in paths:
                tr, tv, tl, ta_, fj = timed(p)
                tot["read"][r] += tr; tot["vlm"][r] += tv; tot["lr"][r] += tl; tot["ad"][r] += ta_
                tot["ad_flagged"][r] += ta_ * fj
                fr.append(fj)
            flags = fr
            sync(); a = time.perf_counter()                # real joint -> AnomalyDINO loop
            for p, _ in paths:
                x = cc.read_image(p, dev)
                sv, sl, _ = gate(x, C)
                if joint(sv, sl, C):
                    stage2(x, C)
            sync(); walls[r] += time.perf_counter() - a
            print(f"[{time.strftime('%H:%M:%S')}]   repeat {r + 1}/{args.repeats} done", flush=True)
        n_tot += len(paths); n_flag += int(np.sum(flags)); n_anom += int(sum(l for _, l in paths))
        cm = {k: (sum(tot[k]) - snap[k]) / (len(paths) * args.repeats) * 1e3 for k in ("read", "vlm", "lr", "ad")}
        print(f"  [{cat}] n={len(paths)} flag={np.mean(flags):.3f} bank_rows={bank_rows[cat]} | ms/img read {cm['read']:.1f} "
              f"vlm {cm['vlm']:.1f} lr {cm['lr']:.1f} ad {cm['ad']:.1f}", flush=True)
        if cm["lr"] > 30:
            print("  !! WARNING: LR-DINO > 30 ms/img (normally ~18): GPU looks throttled (power mode / temperature). "
                  "Timing is not reliable.", flush=True)
        del C
        torch.cuda.empty_cache()
    N = n_tot
    ms = {k: float(np.mean(v)) / N * 1e3 for k, v in tot.items()}
    per_rep = []
    for r in range(args.repeats):
        rd, v, l, a, af = (tot[k][r] for k in ("read", "vlm", "lr", "ad", "ad_flagged"))
        per_rep.append({"anomalydino_only_singleread": N / (rd + a), "joint_to_anomalydino": N / (rd + v + l + af),
                        "gpu_cpu_stage2_only": N / a})
    fps = {k: float(np.mean([p[k] for p in per_rep])) for k in per_rep[0]}
    wall_fps = [N / w for w in walls]
    out = {"config": vars(args), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "platform": platform.platform(), "n_images": N, "flag_rate_joint": n_flag / N, "stream_prevalence": n_anom / N,
           "bank_rows_per_category": bank_rows, "ms_component_mean": ms, "fps_mean_derived": fps,
           "wallclock_fps_joint_to_anomalydino": wall_fps,
           "wallclock_vs_derived_pct": float((np.mean(wall_fps) / fps["joint_to_anomalydino"] - 1) * 100),
           "memory": {"peak_GB": torch.cuda.max_memory_allocated() / 1e9},
           "notes": "ad = AnomalyDINO Stage-2 on the already decoded image (D2H + official prepare_image + forward + "
                    "masking + exact 1-NN + top-1% mean), timed for every image; joint_to_anomalydino uses the joint-gate "
                    "flags of the same pass. Wall clock = real gated loop. One category's banks on the GPU at a time."}
    od = os.path.join(HERE, "experiments", "fps_final", f"{args.dataset}_{TAG}_lr{args.lr_size}_joint_anomalydino_{args.variant}"
                      + (f"_pi{args.prevalence:g}_s{args.stream_seed}" if args.prevalence > 0 else "")
                      + ("_conf" if args.threshold == "conformal" else ""))
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nN={N} flag={n_flag / N:.3f} ms={ {k: round(v, 1) for k, v in ms.items()} }")
    for k, v in fps.items():
        print(f"  {k:<30} {v:7.2f} FPS")
    print(f"  wall clock joint->AnomalyDINO     {np.mean(wall_fps):7.2f} FPS ({out['wallclock_vs_derived_pct']:+.1f}% vs derived)")
    print(f"Saved -> {od}")


if __name__ == "__main__":
    if args.mode == "fps" and args.perturb:
        raise SystemExit("--perturb is only supported in acc mode (G2)")
    run_acc() if args.mode == "acc" else run_fps()
