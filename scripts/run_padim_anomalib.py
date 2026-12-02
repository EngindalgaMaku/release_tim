"""
PaDiM Baseline — anomalib ResNet18 (varsayilan)

Kaynak:
    Defard et al., "PaDiM: a Patch Distribution Modeling Framework
    for Anomaly Detection and Localization", ICPR 2021.

Paradigma:
    - Patch basina cok degiskenli Gaussian (Mahalanobis mesafesi)
    - Egitim yok; N normal goruntu ile istatistik hesabi

Kullanim:
    conda run -n zeroshot python scripts/run_padim_anomalib.py --category bottle
    conda run -n zeroshot python scripts/run_padim_anomalib.py --category all --n_bank 50
"""

import argparse
import gc
import glob
import os
import random
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.transforms.v2 as Tv2
from PIL import Image
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from anomalib.models.image.padim.torch_model import PadimModel

MVTEC_ROOT = r"C:\Users\Engin Dalga\Documents\datasets\mvtec_ad"
MVTEC_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
]

BACKBONE = "resnet18"
LAYERS = ["layer1", "layer2", "layer3"]
IMG_SIZE = (256, 256)
EVAL_SIZE = 256
SEED = 42

OUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "experiments", "padim_anomalib"
)
os.makedirs(OUT_DIR, exist_ok=True)

TRANSFORM = Tv2.Compose([
    Tv2.Resize(IMG_SIZE, antialias=True),
    Tv2.ToImage(),
    Tv2.ToDtype(torch.float32, scale=True),
    Tv2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_image_rgb(path: str):
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        return None


def vram_mb(device) -> float:
    if device.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated(device) / 1024 ** 2


def reset_vram(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()


def get_mvtec_paths(root: str, cat: str):
    cat_root = os.path.join(root, cat)
    train = sorted(glob.glob(os.path.join(cat_root, "train", "good", "*.*")))

    test_dir = os.path.join(cat_root, "test")
    gt_dir = os.path.join(cat_root, "ground_truth")
    if not os.path.exists(test_dir):
        return train, []

    items = []
    for defect in sorted(os.listdir(test_dir)):
        dp = os.path.join(test_dir, defect)
        if not os.path.isdir(dp):
            continue
        label = 0 if defect == "good" else 1
        for img_path in sorted(glob.glob(os.path.join(dp, "*.*"))):
            if label == 1:
                stem = os.path.splitext(os.path.basename(img_path))[0]
                mask_path = os.path.join(gt_dir, defect, stem + "_mask.png")
                mask_path = mask_path if os.path.exists(mask_path) else None
            else:
                mask_path = None
            items.append((img_path, label, mask_path))
    return train, items


def build_padim(train_paths: list, n_bank: int, device) -> PadimModel:
    model = PadimModel(
        backbone=BACKBONE,
        layers=LAYERS,
        pre_trained=True,
    ).to(device)

    model.train()
    if n_bank is None or n_bank <= 0:
        selected = train_paths
    else:
        selected = train_paths[:n_bank]

    for p in tqdm(selected, desc="  [PaDiM] istatistik toplaniyor", leave=False):
        img = load_image_rgb(p)
        if img is None:
            continue
        tensor = TRANSFORM(img).unsqueeze(0).to(device)
        with torch.no_grad():
            model(tensor)

    model.fit()
    model.eval()
    return model


def compute_pixel_auroc(items, score_maps: list, max_pixels: int = 10_000_000) -> float:
    gt_parts, sc_parts = [], []
    for (_, label, mask_path), sc_map in zip(items, score_maps):
        sc_resized = cv2.resize(
            sc_map, (EVAL_SIZE, EVAL_SIZE), interpolation=cv2.INTER_LINEAR
        )
        if label == 1 and mask_path is not None:
            mask = np.array(
                Image.open(mask_path).convert("L").resize(
                    (EVAL_SIZE, EVAL_SIZE), Image.NEAREST
                )
            ) > 0
        else:
            mask = np.zeros((EVAL_SIZE, EVAL_SIZE), dtype=bool)
        gt_parts.append(mask.ravel())
        sc_parts.append(sc_resized.ravel().astype(np.float32))

    flat_gt = np.concatenate(gt_parts)
    flat_sc = np.concatenate(sc_parts)

    if len(np.unique(flat_gt)) < 2:
        return float("nan")

    if len(flat_gt) > max_pixels:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(flat_gt), size=max_pixels, replace=False)
        flat_gt = flat_gt[idx]
        flat_sc = flat_sc[idx]

    return roc_auc_score(flat_gt, flat_sc)


def run_category(cat: str, n_bank: int, device) -> dict:
    print(f"\n{'='*55}")
    print(f"  Kategori: {cat.upper()}  |  N_bank={n_bank}  |  PaDiM  |  MVTEC")
    print(f"{'='*55}")

    train, items = get_mvtec_paths(MVTEC_ROOT, cat)
    if not items:
        print(f"  UYARI: {cat} icin test verisi bulunamadi.")
        return {}

    n_use = len(train) if (n_bank is None or n_bank <= 0) else min(n_bank, len(train))
    n_test = len(items)
    n_anom = sum(1 for _, l, _ in items if l == 1)
    n_norm = n_test - n_anom
    print(f"  Train (mevcut): {len(train)}  |  Kullanilan: {n_use}")
    print(f"  Test           : {n_test}  ({n_norm} normal, {n_anom} anormal)")

    reset_vram(device)
    t_setup = time.time()
    model = build_padim(train, n_use, device)
    setup_s = round(time.time() - t_setup, 2)
    vram_setup = vram_mb(device)
    print(f"  Setup suresi   : {setup_s:.1f} s")
    print(f"  VRAM (setup)   : {vram_setup:.0f} MB")

    scores, maps, labels = [], [], []
    reset_vram(device)
    t0 = time.time()

    for img_path, label, mask_path in tqdm(items, desc="  Inference", leave=False):
        img = load_image_rgb(img_path)
        if img is None:
            continue
        tensor = TRANSFORM(img).unsqueeze(0).to(device)
        with torch.no_grad():
            result = model(tensor)

        img_score = float(result.pred_score.cpu())
        amap = result.anomaly_map[0, 0].cpu().numpy().astype(np.float32)

        scores.append(img_score)
        maps.append(amap)
        labels.append(label)

    dt = time.time() - t0
    fps = round(len(labels) / dt, 3) if dt > 0 else 0.0
    vram_i = vram_mb(device)

    auroc_img = roc_auc_score(labels, scores) \
        if len(np.unique(labels)) > 1 else float("nan")
    auroc_pix = compute_pixel_auroc(items, maps)

    print(f"  FPS            : {fps:.2f}")
    print(f"  Image AUROC    : {auroc_img*100:.2f}%")
    print(f"  Pixel AUROC    : {auroc_pix*100:.2f}%" if not np.isnan(auroc_pix)
          else "  Pixel AUROC    : N/A")
    print(f"  VRAM (inf.)    : {vram_i:.0f} MB")

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return dict(
        dataset="mvtec",
        category=cat,
        method="padim",
        backbone=BACKBONE,
        layers="+".join(LAYERS),
        n_bank=n_use,
        setup_s=setup_s,
        n_test=len(labels),
        runtime_s=round(dt, 2),
        fps=fps,
        auroc_img=round(auroc_img, 4),
        auroc_pix=round(auroc_pix, 4) if not np.isnan(auroc_pix) else None,
        vram_mb_peak=round(vram_i, 1),
    )


def main():
    global BACKBONE, LAYERS, IMG_SIZE, EVAL_SIZE, TRANSFORM

    parser = argparse.ArgumentParser(description="PaDiM baseline — MVTec AD")
    parser.add_argument("--category", type=str, default="all")
    parser.add_argument("--n_bank", type=int, default=50)
    parser.add_argument("--use_all", action="store_true",
                        help="Her kategoride mevcut tum normal train goruntulerini kullan")
    parser.add_argument("--backbone", type=str, default=BACKBONE)
    parser.add_argument("--layers", type=str, default=None)
    parser.add_argument("--dataset_root", type=str, default=None)
    parser.add_argument("--img_size", type=int, default=256)
    args = parser.parse_args()

    if args.dataset_root:
        global MVTEC_ROOT
        MVTEC_ROOT = args.dataset_root

    if not os.path.exists(MVTEC_ROOT):
        print(f"HATA: Dataset bulunamadi: {MVTEC_ROOT}")
        sys.exit(1)

    BACKBONE = args.backbone
    if args.layers:
        LAYERS = [l.strip() for l in args.layers.split(",")]
    else:
        b = BACKBONE.lower()
        if "efficientnet" in b:
            LAYERS = ["blocks.2", "blocks.4", "blocks.6"]
        else:
            LAYERS = ["layer1", "layer2", "layer3"]

    img_sz = args.img_size
    IMG_SIZE = (img_sz, img_sz)
    EVAL_SIZE = img_sz
    TRANSFORM = Tv2.Compose([
        Tv2.Resize(IMG_SIZE, antialias=True),
        Tv2.ToImage(),
        Tv2.ToDtype(torch.float32, scale=True),
        Tv2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    if args.category == "all":
        categories = MVTEC_CATEGORIES
    elif args.category in MVTEC_CATEGORIES:
        categories = [args.category]
    else:
        print(f"HATA: Bilinmeyen kategori '{args.category}'")
        sys.exit(1)

    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "="*55)
    print("  PaDiM — anomalib | MVTEC AD")
    print("="*55)
    print(f"  Cihaz    : {device}")
    if device.type == "cuda":
        print(f"  GPU      : {torch.cuda.get_device_name(0)}")
    print(f"  Backbone : {BACKBONE}")
    print(f"  Layers   : {LAYERS}")
    n_train = None if args.use_all else args.n_bank
    n_tag = "full" if args.use_all else str(args.n_bank)
    print(f"  N_bank   : {'TUMU (kategori bazli)' if args.use_all else args.n_bank}")
    print(f"  Kategoriler ({len(categories)}): {categories}")

    all_results = []
    for cat in categories:
        row = run_category(cat, n_train, device)
        if row:
            all_results.append(row)

    if not all_results:
        print("\nKaydedilecek sonuc yok.")
        return

    df = pd.DataFrame(all_results)
    bb_tag = BACKBONE.replace("/", "-")
    cat_tag = "all" if args.category == "all" else args.category
    out_csv = os.path.join(OUT_DIR, f"padim_{bb_tag}_mvtec_{cat_tag}_N{n_tag}.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nDetayli CSV : {out_csv}")

    if len(all_results) > 1:
        print("\n" + "="*55)
        print(f"  GENEL OZET — MVTEC ({len(all_results)} kategori)")
        print("="*55)
        print(f"  FPS (ort.)           : {df['fps'].mean():.2f}")
        print(f"  Image AUROC (ort.)   : {df['auroc_img'].mean()*100:.2f}%")
        valid_pix = df["auroc_pix"].dropna()
        if len(valid_pix) > 0:
            print(f"  Pixel AUROC (ort.)   : {valid_pix.mean()*100:.2f}%")
        print(f"  Setup (ort.)         : {df['setup_s'].mean():.1f}s")

        sum_csv = os.path.join(OUT_DIR, f"padim_{bb_tag}_mvtec_summary_N{n_tag}.csv")
        df.to_csv(sum_csv, index=False)
        print(f"  Ozet CSV : {sum_csv}")

    print("\nTamamlandi.")


if __name__ == "__main__":
    main()
