"""
run_cascade_final.py — SON HAT dogruluk deneyi (cascade_core kullanir)
=====================================================================
run_cascade_pareto.py ile ayni deney mantigi (20 seed, ayrik bankalar, LOO kalibrasyon,
skor dokumu + piksel taramasi); fark: goruntu bir kez okunur, on-isleme GPU'da (cascade_core),
VLM metin kulesi bellekte tutulmaz, istege bagli VLM fp16.
Cikti formati analyze_cascade_pareto.py ile uyumludur.

Kullanim:
    $env:HF_TOKEN="hf_..."
    # 1) Oz-test (GPU on-isleme vs eski CPU on-isleme):
    python scripts/run_cascade_final.py --selftest --dataset mvtec --stage1 clip_b16
    python scripts/run_cascade_final.py --selftest --dataset mvtec --stage1 siglip2
    # 2) Duman testi:
    python scripts/run_cascade_final.py --dataset mvtec --stage1 clip_b16 --categories bottle --seeds 2
    # 3) Son kosu:
    python scripts/run_cascade_final.py --dataset mvtec --stage1 siglip2 --seeds 20
    python scripts/run_cascade_final.py --dataset mvtec --stage1 "oc:ViT-B-16-SigLIP2|webli" --seeds 20

Cikti: scripts/experiments/cascade_final/<dataset>_<stage1>_lr<lr>[_fp16]/
"""
import argparse
import json
import os
import re
import sys
import time
import zlib

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ad_datasets import LOADERS, list_categories  # noqa: E402
import cascade_core as cc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=list(LOADERS), default="mvtec")
ap.add_argument("--stage1", default="clip_b16", help="clip_b16 | siglip | siglip2 | oc:<arch>|<pretrained>")
ap.add_argument("--vlm_fp16", action="store_true")
ap.add_argument("--seeds", type=int, default=20)
ap.add_argument("--seed_offset", type=int, default=0)
ap.add_argument("--alpha", type=float, default=0.3)
ap.add_argument("--n_gate", type=int, default=50)
ap.add_argument("--n_loc", type=int, default=30)
ap.add_argument("--lr_size", type=int, default=224)
ap.add_argument("--hr_size", type=int, default=512)
ap.add_argument("--q_grid", type=str, default="0.5,0.6,0.7,0.75,0.8,0.85,0.9,0.95,0.97,0.99")
ap.add_argument("--pool_cap", type=int, default=0)
ap.add_argument("--test_cap", type=int, default=0)
ap.add_argument("--categories", type=str, default="")
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--threshold", choices=["conformal", "linear"], default="conformal")
ap.add_argument("--perturb", default="", help="G2: perturbation applied to TEST images, e.g. gain:0.6 (see perturb.py)")
ap.add_argument("--perturb_ref", action="store_true", help="G2 arm 2: apply the same perturbation to reference/calibration images too")
ap.add_argument("--resume", action="store_true", help="skip (category, seed) score files that already exist")
ap.add_argument("--no_pixel", action="store_true", help="image scores only (skip pixel maps / pixel sweep)")
ap.add_argument("--out_suffix", default="", help="extra suffix for the output folder (e.g. _eqtest); never overwrite the main runs")
args = ap.parse_args()
THRESHOLD_RULE = args.threshold

MAX_PATCHES, CORESET, KNN_K, EVAL = 400, 12000, 5, 256
Q_GRID = sorted({float(x) for x in args.q_grid.split(",") if x.strip()})
device = "cuda" if torch.cuda.is_available() else "cpu"
cats = [c.strip() for c in args.categories.split(",") if c.strip()] or list_categories(args.dataset)

# ------------------------------------------------------------------ oz-test
if args.selftest:
    paths = []
    for c in cats[:5]:
        tr, it = LOADERS[args.dataset](c)
        paths += [it[0][0], it[-1][0]]
    rows = cc.selftest(args.stage1, paths, args.lr_size, args.hr_size, args.vlm_fp16)
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(df.round(5).to_string(index=False))
    print("\nOZET: cos_vlm min=%.5f  cos_hr min=%.5f  cos_lr min=%.5f  (1.0 = birebir ayni)"
          % (df.cos_vlm.min(), df.cos_hr_patch.min(), df.cos_lr_patch.min()))
    ok = df.shape_ok.all() and df.cos_vlm.min() > 0.99 and df.cos_hr_patch.min() > 0.99 and df.cos_lr_patch.min() > 0.99
    print("SONUC:", "GECTI (fark ihmal edilebilir)" if ok else "DIKKAT — fark beklenenden buyuk, son kosulara baslamadan inceleyin")
    sys.exit(0)

# ------------------------------------------------------------------ kosu
tag = re.sub(r"[^A-Za-z0-9]+", "_", args.stage1).strip("_")
PTAG = ("_pert-" + args.perturb.replace(":", "") + ("_ref" if args.perturb_ref else "")) if args.perturb else ""
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments", "cascade_final",
                   f"{args.dataset}_{tag}_lr{args.lr_size}" + ("_fp16" if args.vlm_fp16 else "") + PTAG + args.out_suffix)
SC = os.path.join(OUT, "scores")
os.makedirs(SC, exist_ok=True)
print(f"Device={device} dataset={args.dataset} stage1={args.stage1} fp16={args.vlm_fp16} "
      f"lr={args.lr_size} hr={args.hr_size} kategori={len(cats)}")
pipe = cc.Pipeline(args.stage1, cats, args.lr_size, args.hr_size, vlm_fp16=args.vlm_fp16, device=device)


def load_mask(p):
    from PIL import Image
    m = Image.open(p).convert("L").resize((EVAL, EVAL), Image.NEAREST)
    return (np.asarray(m, dtype=np.uint8) > 127).reshape(-1)


def hist_auc(pc, nc):
    P, N = pc.sum(), nc.sum()
    if P == 0 or N == 0:
        return float("nan")
    nb = np.concatenate([[0], np.cumsum(nc)[:-1]])
    return float((pc * (nb + 0.5 * nc)).sum() / (P * N))


def to_cpu(f):
    return {k: (v.half().cpu() if v.dim() == 2 else v.cpu()) for k, v in f.items()}


pix_rows, t0 = [], time.time()
seeds = list(range(args.seed_offset, args.seed_offset + args.seeds))
for cat in cats:
    train, items = LOADERS[args.dataset](cat)
    if args.pool_cap and len(train) > args.pool_cap:
        rs = np.random.default_rng(zlib.crc32(cat.encode()))
        train = sorted(rs.choice(train, args.pool_cap, replace=False).tolist())
    if args.test_cap and len(items) > args.test_cap:
        rs = np.random.default_rng(zlib.crc32((cat + "_test").encode()))
        items = [items[i] for i in sorted(rs.choice(len(items), args.test_cap, replace=False))]
    n_pool = len(train)
    if n_pool < args.n_gate + 2:
        print(f"[{cat}] havuz kucuk ({n_pool}), atlandi")
        continue
    n_loc = max(0, min(args.n_loc, n_pool - args.n_gate))
    t_norm, t_anom = pipe.text[cat]
    y = np.array([l for _, l, _ in items])
    names = np.array(["/".join(os.path.normpath(p).replace("\\", "/").split("/")[-3:]) for p, _, _ in items])
    todo = [sd for sd in seeds if not (args.resume and os.path.exists(os.path.join(SC, f"{cat}_seed{sd}.npz")))]
    print(f"\n[{cat}] pool={n_pool} test={len(items)} n_loc={n_loc} seeds_to_run={len(todo)} perturb={args.perturb or 'none'}"
          f"{' (+ref)' if args.perturb_ref else ''}", flush=True)
    if not todo:
        continue
    cc.PERTURB = args.perturb or None                     # test images: perturbed (G2)
    TE = [to_cpu(pipe.features(p)) for p, _, _ in items]
    cc.PERTURB = (args.perturb or None) if args.perturb_ref else None   # reference images: perturbed only in arm 2
    E_te = torch.stack([f["vlm"] for f in TE]).to(device)
    ZERO_MASK = np.zeros(EVAL * EVAL, dtype=bool)
    gts = [None] * len(items) if args.no_pixel else [
        load_mask(m) if m else (ZERO_MASK if (l == 0 and "/validation/" not in p.replace("\\", "/")) else None)
        for p, l, m in items
    ]
    eval_idx = [j for j, g in enumerate(gts) if g is not None]
    anom_idx = [j for j in eval_idx if y[j] == 1]
    TR = {}

    def tr(i):
        if i not in TR:
            TR[i] = to_cpu(pipe.features(train[i]))
        return TR[i]

    for seed in todo:
        cs = (seed ^ (zlib.crc32(cat.encode()) & 0xFFFFFFFF)) & 0xFFFFFFFF
        perm = np.random.default_rng(cs).permutation(n_pool)
        g_idx = [int(i) for i in perm[:args.n_gate]]
        l_idx = [int(i) for i in perm[args.n_gate:args.n_gate + n_loc]]
        with torch.no_grad():
            # VLM kapisi (LOO)
            Eg = torch.stack([tr(i)["vlm"] for i in g_idx]).to(device)
            ref = torch.nn.functional.normalize(Eg.mean(0), dim=0)
            refs = torch.nn.functional.normalize(Eg.sum(0, keepdim=True) - Eg, dim=-1)
            txt = lambda E: E @ t_anom - E @ t_norm
            s_vlm_cal = (args.alpha * (1 - (Eg * refs).sum(1)) + (1 - args.alpha) * txt(Eg)).cpu().numpy()
            s_vlm_te = (args.alpha * (1 - E_te @ ref) + (1 - args.alpha) * txt(E_te)).cpu().numpy()
            # LR DINO kapisi (LOO)
            lr_list = [tr(i)["lr"].to(device).float() for i in g_idx]
            bankG = torch.cat(lr_list)
            owner = torch.arange(len(g_idx), device=device).repeat_interleave(lr_list[0].shape[0])
            s_lr_cal = np.zeros(len(g_idx))
            for a in range(len(g_idx)):
                sim = lr_list[a] @ bankG.T
                sim[:, owner == a] = -2.0
                s_lr_cal[a] = float((1.0 - sim.topk(KNN_K, dim=1).values).mean(1).max())
            s_lr_te = np.array([float(cc.knn_dist(f["lr"].to(device).float(), bankG, KNN_K).max()) for f in TE])
            del bankG, lr_list
            # Stage-2 HR bankasi (ayrik)
            prs = np.random.default_rng(cs ^ 0x5EED)
            bank = []
            for i in l_idx:
                f = tr(i)["hr"]
                bank.append(f[prs.choice(f.shape[0], min(MAX_PATCHES, f.shape[0]), replace=False)])
            bank = torch.cat(bank).to(device).float()
            if bank.shape[0] > CORESET:
                bank = bank[torch.from_numpy(prs.choice(bank.shape[0], CORESET, replace=False)).to(device)]
            d_cal = np.array([float(cc.hr_map(cc.knn_dist(tr(i)["hr"].to(device).float(), bank, KNN_K), EVAL).max())
                              for i in g_idx])
            d_te = np.zeros(len(y))
            gt_maps = {}
            for j, f in enumerate(TE):
                amap = cc.hr_map(cc.knn_dist(f["hr"].to(device).float(), bank, KNN_K), EVAL)
                d_te[j] = float(amap.max())
                if gts[j] is not None:
                    gt_maps[j] = amap.reshape(-1).cpu().numpy()
            del bank
        np.savez_compressed(os.path.join(SC, f"{cat}_seed{seed}.npz"), y=y, s_vlm_te=s_vlm_te, s_vlm_cal=s_vlm_cal,
                            s_lr_te=s_lr_te, s_lr_cal=s_lr_cal, d_te=d_te, d_cal=d_cal, names=names)
        if eval_idx and anom_idx:
            def _z(s, cal):
                sd = float(np.std(cal, ddof=1)) if len(cal) > 1 else 1.0
                return (s - float(np.mean(cal))) / max(sd, 1e-6)

            jg_cal = _z(s_vlm_cal, s_vlm_cal) + _z(s_lr_cal, s_lr_cal)
            jg_te = _z(s_vlm_te, s_vlm_cal) + _z(s_lr_te, s_lr_cal)

            max_val = max(float(gt_maps[j].max()) for j in eval_idx)
            edges = np.concatenate([[-1.0, 1e-12], np.linspace(1e-12 + 1e-9, max_val + 1e-6, 8192)])
            per = {}
            hpA_all = np.zeros(len(edges) - 1, dtype=np.int64)
            hnA_all = np.zeros(len(edges) - 1, dtype=np.int64)
            hpA_anom = np.zeros(len(edges) - 1, dtype=np.int64)
            hnA_anom = np.zeros(len(edges) - 1, dtype=np.int64)
            for j in eval_idx:
                gj = gts[j]
                if y[j] == 0:
                    hp = np.zeros(len(edges) - 1, dtype=np.int64)
                    hn, _ = np.histogram(gt_maps[j], bins=edges)
                    npos, nneg = 0, EVAL * EVAL
                else:
                    hp, _ = np.histogram(gt_maps[j][gj], bins=edges)
                    hn, _ = np.histogram(gt_maps[j][~gj], bins=edges)
                    npos, nneg = int(gj.sum()), int((~gj).sum())
                    hpA_anom += hp
                    hnA_anom += hn
                hpA_all += hp
                hnA_all += hn
                per[j] = (hp, hn, npos, nneg)

            pix_rows.append(dict(
                seed=seed, category=cat, gate="none(dino_only)", q=np.nan,
                pix_auroc_e2e=hist_auc(hpA_all, hnA_all),
                pix_auroc_cond=hist_auc(hpA_all, hnA_all),
                pix_auroc_anom_e2e=hist_auc(hpA_anom, hnA_anom),
                pix_auroc_anom_cond=hist_auc(hpA_anom, hnA_anom),
            ))
            for gname, sc, st in [("vlm", s_vlm_cal, s_vlm_te), ("lr", s_lr_cal, s_lr_te), ("joint", jg_cal, jg_te)]:
                for q in Q_GRID:
                    fq = st > cc.calib_threshold(sc, q, THRESHOLD_RULE)
                    hpE, hnE, hpC, hnC = (np.zeros_like(hpA_all) for _ in range(4))
                    hpEA, hnEA, hpCA, hnCA = (np.zeros_like(hpA_all) for _ in range(4))
                    for j in eval_idx:
                        hp, hn, npos, nneg = per[j]
                        if fq[j]:
                            hpE += hp; hnE += hn; hpC += hp; hnC += hn
                            if y[j] == 1:
                                hpEA += hp; hnEA += hn; hpCA += hp; hnCA += hn
                        else:
                            hpE[0] += npos; hnE[0] += nneg
                            if y[j] == 1:
                                hpEA[0] += npos; hnEA[0] += nneg
                    pix_rows.append(dict(
                        seed=seed, category=cat, gate=gname, q=q,
                        pix_auroc_e2e=hist_auc(hpE, hnE),
                        pix_auroc_cond=hist_auc(hpC, hnC),
                        pix_auroc_anom_e2e=hist_auc(hpEA, hnEA),
                        pix_auroc_anom_cond=hist_auc(hpCA, hnCA),
                    ))
        from sklearn.metrics import roc_auc_score
        aa = lambda s: roc_auc_score(y, s) if len(np.unique(y)) > 1 else float("nan")
        print(f"  seed {seed:>3}: VLM={aa(s_vlm_te):.4f} LR{args.lr_size}={aa(s_lr_te):.4f} HR{args.hr_size}={aa(d_te):.4f}")
    del TE, TR, E_te
    if device == "cuda":
        torch.cuda.empty_cache()
    if not args.no_pixel:
        pd.DataFrame(pix_rows).to_csv(os.path.join(OUT, "pixel_sweep.csv"), index=False)

if not args.no_pixel:
    pd.DataFrame(pix_rows).to_csv(os.path.join(OUT, "pixel_sweep.csv"), index=False)
with open(os.path.join(OUT, "config.json" if not args.resume else f"config_{int(time.time())}.json"), "w") as f:
    json.dump({**vars(args), "runtime_min": round((time.time() - t0) / 60, 1), "pipeline": "cascade_core (GPU prep)",
               "vlm_params_visual_M": pipe.vlm_params_visual / 1e6, "max_patches": MAX_PATCHES,
               "coreset": CORESET, "k": KNN_K}, f, indent=2)
print(f"\nBitti ({(time.time()-t0)/60:.1f} dk). Analiz:\n  python scripts/analyze_cascade_pareto.py --run {OUT}")
