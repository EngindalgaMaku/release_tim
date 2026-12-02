"""
Gercek PatchCore Karsilastirmasi — anomalib WideResNet50

Kaynak:
    Roth et al., "Towards Total Recall in Industrial Anomaly Detection",
    CVPR 2022.  https://arxiv.org/abs/2106.08265

Bu script anomalib'in ORIJINAL PatchCore implementasyonunu kullanir:
    - Backbone  : WideResNet50-2 (CNN, Transformer DEGIL)
    - Layers    : layer2 + layer3 (ara CNN katmanlari)
    - Coreset   : K-Center-Greedy alt-ornekleme
    - Skor      : agirlikli patch k-NN Oklid mesafesi (num_neighbors=9)

N_bank parametresi kac normal goruntu kullanilacagini belirler (max 50).
Orijinal makalede tum train seti (~200-300 goruntu) kullanilir;
burada N<=50 kisiti altinda test ediyoruz.

Olculen metrikler:
    setup_s    : bank olusturma suresi (tek seferlik, goruntu basina)
    fps        : test inference gorsel/saniye
    auroc_img  : Image AUROC (per-category aritmetik ortalama)
    auroc_pix  : Pixel AUROC (ground-truth mask ile)
    vram_mb    : Peak GPU bellek kullanimi (MB)

Kullanim:
    conda run -n zeroshot python scripts/run_patchcore_anomalib.py
    conda run -n zeroshot python scripts/run_patchcore_anomalib.py --category bottle
    conda run -n zeroshot python scripts/run_patchcore_anomalib.py --category screw --n_bank 30
    conda run -n zeroshot python scripts/run_patchcore_anomalib.py --category all
    conda run -n zeroshot python scripts/run_patchcore_anomalib.py --category all --n_bank 50

MVTec AD kategorileri:
    bottle, cable, capsule, carpet, grid, hazelnut, leather,
    metal_nut, pill, screw, tile, toothbrush, transistor, wood, zipper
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

# anomalib orijinal PatchCore — WideResNet50 tabanli
from anomalib.models.image.patchcore.torch_model import PatchcoreModel

# ── Sabitler ────────────────────────────────────────────────────────────────

MVTEC_ROOT   = r"C:\Users\Engin Dalga\Documents\datasets\mvtec_ad"
REALIAD_ROOT = r"C:\Users\Engin Dalga\Documents\datasets\realiad"

MVTEC_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
]

REALIAD_CATEGORIES = [
    "audiojack", "bottle_cap", "button_battery", "capacitor", "console_plug",
    "eraser", "fire_hood", "mint", "mobilephone", "pcb",
    "phone_battery", "plastic_nut", "plastic_plug", "porcelain_doll", "regulator",
    "rolled_strip_base", "sim_card_set", "switch", "tape", "terminalblock",
    "toothbrush", "toy", "toy_brick", "transistor1", "u_block",
    "usb", "usb_adaptor", "vcpill", "wooden_beads", "zipper",
]

# PatchCore paper ayarlari (anomalib varsayilani)
BACKBONE        = "wide_resnet50_2"
LAYERS          = ["layer2", "layer3"]
NUM_NEIGHBORS   = 9
CORESET_RATIO   = 0.1       # bank'in %10'u coreset olarak tutulur
IMG_SIZE        = (256, 256) # paper: 256x256 resize
EVAL_SIZE       = 256        # piksel harita degerl. boyutu
SEED            = 42

# Cikti
OUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "experiments", "patchcore_anomalib"
)
os.makedirs(OUT_DIR, exist_ok=True)

# ── ImageNet on-isleme (PatchCore paper ile ayni) ────────────────────────────

TRANSFORM = Tv2.Compose([
    Tv2.Resize(IMG_SIZE, antialias=True),
    Tv2.ToImage(),
    Tv2.ToDtype(torch.float32, scale=True),   # [0,1]
    Tv2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ── Yardimci fonksiyonlar ────────────────────────────────────────────────────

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


# ── Dataset ──────────────────────────────────────────────────────────────────

def get_mvtec_paths(root: str, cat: str):
    """
    Doner: (train_paths, test_items)
    test_items: list of (img_path, label, mask_path_or_None)
    """
    cat_root = os.path.join(root, cat)
    train = sorted(glob.glob(os.path.join(cat_root, "train", "good", "*.*")))

    test_dir = os.path.join(cat_root, "test")
    gt_dir   = os.path.join(cat_root, "ground_truth")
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
                stem      = os.path.splitext(os.path.basename(img_path))[0]
                mask_path = os.path.join(gt_dir, defect, stem + "_mask.png")
                mask_path = mask_path if os.path.exists(mask_path) else None
            else:
                mask_path = None
            items.append((img_path, label, mask_path))
    return train, items


def get_realiad_paths(root: str, cat: str):
    """Real-IAD JSON split dosyasindan train/test yollarini olusturur.
    Multi-view (C1-C5): her kamera acisi bagimsiz gorsel olarak islenir.
    """
    import json as _json
    json_path = os.path.join(root, "realiad_jsons", f"{cat}.json")
    img_root  = os.path.join(root, "realiad_1024", cat)

    if not os.path.exists(json_path):
        return [], []

    with open(json_path, encoding="utf-8") as f:
        data = _json.load(f)

    train = []
    for item in data["train"]:
        p = os.path.join(img_root, item["image_path"])
        if os.path.exists(p):
            train.append(p)

    items = []
    for item in data["test"]:
        p = os.path.join(img_root, item["image_path"])
        if not os.path.exists(p):
            continue
        label = 0 if item["anomaly_class"] == "OK" else 1
        mask  = None
        if label == 1 and item.get("mask_path"):
            mp   = os.path.join(img_root, item["mask_path"])
            mask = mp if os.path.exists(mp) else None
        items.append((p, label, mask))

    return train, items


# ── PatchCore bank olusturma ─────────────────────────────────────────────────

def build_patchcore(train_paths: list, n_bank: int, device) -> PatchcoreModel:
    """
    Orijinal PatchCore memory bank:
      1. WideResNet50 layer2+layer3 feature extraction (train modu)
      2. K-Center-Greedy coreset alt-ornekleme
    Doner: hazir PatchcoreModel (eval modunda)
    """
    model = PatchcoreModel(
        layers=LAYERS,
        backbone=BACKBONE,
        pre_trained=True,
        num_neighbors=NUM_NEIGHBORS,
    ).to(device)

    # Egitim modu: embedding_store dolduruluyor
    model.train()
    if n_bank is None or n_bank <= 0:
        selected = train_paths
    else:
        selected = train_paths[:n_bank]

    for p in tqdm(selected, desc="  [PatchCore] bank olusturuluyor", leave=False):
        img = load_image_rgb(p)
        if img is None:
            continue
        tensor = TRANSFORM(img).unsqueeze(0).to(device)
        with torch.no_grad():
            model(tensor)   # embedding_store'a ekler, geri donus kullanilmaz

    # Coreset: K-Center-Greedy alt-ornekleme → memory_bank hazir
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.subsample_embedding(CORESET_RATIO)

    model.eval()
    return model


# ── Metrik yardimcilari ──────────────────────────────────────────────────────

def compute_pixel_auroc(items, score_maps: list, max_pixels: int = 10_000_000) -> float:
    """
    Pixel AUROC: ground-truth masklarla karsilastirilir.
    Yalnizca anomali gorsellerinin mask'lari kullanilir;
    normal gorseller icin sifir mask kabul edilir.
    Buyuk datasetlerde (Real-IAD gibi) max_pixels kadar random subsample yapilir.
    """
    gt_parts, sc_parts = [], []
    for (img_path, label, mask_path), sc_map in zip(items, score_maps):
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

    # Cok buyuk array RAM patlatmasin: subsample
    if len(flat_gt) > max_pixels:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(flat_gt), size=max_pixels, replace=False)
        flat_gt = flat_gt[idx]
        flat_sc = flat_sc[idx]

    return roc_auc_score(flat_gt, flat_sc)


# ── Kategori dongusu ──────────────────────────────────────────────────────────

def run_category(cat: str, n_bank: int, device, dataset: str = "mvtec") -> dict:
    """
    Bir kategori icin PatchCore calistirir.
    dataset: 'mvtec' veya 'realiad'
    Doner: sonuc dict.
    """
    print(f"\n{'='*55}")
    print(f"  Kategori: {cat.upper()}  |  N_bank={n_bank}  |  {BACKBONE}  |  {dataset.upper()}")
    print(f"{'='*55}")

    if dataset == "realiad":
        train, items = get_realiad_paths(REALIAD_ROOT, cat)
    else:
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

    # ── 1. Bank olusturma ─────────────────────────────────────────────────────
    reset_vram(device)
    t_setup = time.time()
    model   = build_patchcore(train, n_use, device)
    setup_s = round(time.time() - t_setup, 2)
    vram_setup = vram_mb(device)
    print(f"  Setup suresi   : {setup_s:.1f} s")
    print(f"  Memory bank    : {model.memory_bank.shape[0]:,} patch vektoru  "
          f"(dim={model.memory_bank.shape[1]})")
    print(f"  VRAM (setup)   : {vram_setup:.0f} MB")

    # ── 2. Inference ──────────────────────────────────────────────────────────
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
        # anomaly_map: (1, 1, H, W) → (H, W) numpy
        amap = result.anomaly_map[0, 0].cpu().numpy().astype(np.float32)

        scores.append(img_score)
        maps.append(amap)
        labels.append(label)

    dt     = time.time() - t0
    fps    = round(len(labels) / dt, 3) if dt > 0 else 0.0
    vram_i = vram_mb(device)

    auroc_img = roc_auc_score(labels, scores) \
        if len(np.unique(labels)) > 1 else float("nan")
    auroc_pix = compute_pixel_auroc(items, maps)

    print(f"  FPS            : {fps:.2f}")
    print(f"  Image AUROC    : {auroc_img*100:.2f}%")
    print(f"  Pixel AUROC    : {auroc_pix*100:.2f}%" if not np.isnan(auroc_pix)
          else "  Pixel AUROC    : N/A (maske yok)")
    print(f"  VRAM (inf.)    : {vram_i:.0f} MB")

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return dict(
        dataset      = dataset,
        category     = cat,
        backbone     = BACKBONE,
        layers       = "+".join(LAYERS),
        n_bank       = n_use,
        setup_s      = setup_s,
        n_test       = len(labels),
        runtime_s    = round(dt, 2),
        fps          = fps,
        auroc_img    = round(auroc_img, 4),
        auroc_pix    = round(auroc_pix, 4) if not np.isnan(auroc_pix) else None,
        vram_mb_peak = round(vram_i, 1),
    )


# ── Entrypoint ───────────────────────────────────────────────────────────────

def main():
    global MVTEC_ROOT, REALIAD_ROOT

    parser = argparse.ArgumentParser(
        description="Gercek PatchCore (WideResNet50) — MVTec AD / Real-IAD karsilastirmasi"
    )
    parser.add_argument(
        "--dataset", type=str, default="mvtec",
        choices=["mvtec", "realiad"],
        help="Kullanilacak dataset (varsayilan: mvtec)"
    )
    parser.add_argument(
        "--category", type=str, default="all",
        help="Test kategorisi veya 'all' (varsayilan: all)"
    )
    parser.add_argument(
        "--n_bank", type=int, default=50,
        help="Kullanilacak normal goruntu sayisi (varsayilan: 50); --use_all ile yok sayilir"
    )
    parser.add_argument(
        "--use_all", action="store_true",
        help="Her kategoride mevcut tum normal train goruntulerini kullan"
    )
    parser.add_argument(
        "--backbone", type=str, default="wide_resnet50_2",
        help="Backbone CNN adi — timm destekli herhangi bir model "
             "(varsayilan: wide_resnet50_2)"
    )
    parser.add_argument(
        "--layers", type=str, default=None,
        help="Virgülle ayrılmış feature layer isimleri. "
             "Belirtilmezse backbone'a göre otomatik seçilir. "
             "Örn: 'stages.2,stages.3' (ConvNeXt için)"
    )
    parser.add_argument(
        "--dataset_root", type=str, default=None,
        help="Dataset kok dizini (varsayilan: sabit yol)"
    )
    parser.add_argument(
        "--img_size", type=int, default=None,
        help="Giris resim boyutu (varsayilan: backbone'a gore otomatik — "
             "Swin icin 224, digerleri icin 256)"
    )
    args = parser.parse_args()

    # Dataset secimi
    if args.dataset == "realiad":
        if args.dataset_root:
            REALIAD_ROOT = args.dataset_root
        dataset_root = REALIAD_ROOT
        all_cats     = REALIAD_CATEGORIES
        dataset_name = "realiad"
    else:
        if args.dataset_root:
            MVTEC_ROOT = args.dataset_root
        dataset_root = MVTEC_ROOT
        all_cats     = MVTEC_CATEGORIES
        dataset_name = "mvtec"

    if not os.path.exists(dataset_root):
        print(f"HATA: Dataset dizini bulunamadi: {dataset_root}")
        sys.exit(1)

    # Real-IAD icin JSON dosyalarindan mevcut kategorileri filtrele
    if dataset_name == "realiad":
        import json as _json
        json_dir = os.path.join(dataset_root, "realiad_jsons")
        available = set()
        if os.path.exists(json_dir):
            for f in os.listdir(json_dir):
                if f.endswith(".json"):
                    available.add(f[:-5])
        all_cats = [c for c in all_cats if c in available]
        if not all_cats:
            print(f"HATA: {json_dir} altinda JSON bulunamadi.")
            sys.exit(1)

    if args.category == "all":
        categories = all_cats
    elif "," in args.category:
        # Virgülle ayrilmis liste: --category "pcb,usb,zipper"
        requested = [c.strip() for c in args.category.split(",")]
        unknown   = [c for c in requested if c not in all_cats]
        if unknown:
            print(f"HATA: Bilinmeyen kategoriler: {unknown}")
            sys.exit(1)
        categories = requested
    elif args.category in all_cats:
        categories = [args.category]
    else:
        print(f"HATA: Bilinmeyen kategori '{args.category}'")
        print(f"      Mevcut: {', '.join(all_cats)}, all")
        sys.exit(1)

    # Backbone ve layers ayarla
    global BACKBONE, LAYERS
    BACKBONE = args.backbone
    if args.layers:
        LAYERS = [l.strip() for l in args.layers.split(",")]
    else:
        # Backbone'a gore otomatik layer secimi
        b = BACKBONE.lower()
        if "convnext" in b:
            LAYERS = ["stages.2", "stages.3"]
        elif "efficientnet" in b:
            LAYERS = ["blocks.4", "blocks.6"]
        elif "mobilenet" in b:
            LAYERS = ["features.10", "features.16"]
        elif "swin" in b:
            LAYERS = ["layers.2", "layers.3"]  # Swin hiyerarsik stage'leri
        else:
            LAYERS = ["layer2", "layer3"]  # ResNet ailesi varsayilan

    # IMG_SIZE: kullanici vermediyse backbone'a gore otomatik sec
    global IMG_SIZE, EVAL_SIZE, TRANSFORM
    if args.img_size:
        img_sz = args.img_size
    elif "swin" in BACKBONE.lower():
        img_sz = 224  # Swin strict 224x224 bekler
    else:
        img_sz = 256  # Diger backbone'lar icin PatchCore paper default
    IMG_SIZE  = (img_sz, img_sz)
    EVAL_SIZE = img_sz
    TRANSFORM = Tv2.Compose([
        Tv2.Resize(IMG_SIZE, antialias=True),
        Tv2.ToImage(),
        Tv2.ToDtype(torch.float32, scale=True),
        Tv2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "="*55)
    print(f"  GERCEK PATCHCORE — anomalib | {dataset_name.upper()}")
    print("="*55)
    print(f"  Cihaz    : {device}")
    if device.type == "cuda":
        print(f"  GPU      : {torch.cuda.get_device_name(0)}")
    print(f"  Backbone : {BACKBONE}")
    print(f"  Layers   : {LAYERS}")
    print(f"  Coreset  : K-Center-Greedy (ratio={CORESET_RATIO})")
    n_train = None if args.use_all else args.n_bank
    n_tag = "full" if args.use_all else str(args.n_bank)
    print(f"  N_bank   : {'TUMU (kategori bazli)' if args.use_all else args.n_bank}")
    print(f"  Dataset  : {dataset_root}")
    print(f"  Kategoriler ({len(categories)}): {categories}")

    all_results = []
    for cat in categories:
        row = run_category(cat, n_train, device, dataset=dataset_name)
        if row:
            all_results.append(row)

    if not all_results:
        print("\nKaydedilecek sonuc yok.")
        return

    df = pd.DataFrame(all_results)

    # Backbone adini dosya adinda kullan (ezilmesin)
    bb_tag = BACKBONE.replace("/", "-").replace("\\", "-")
    cat_tag = "all" if args.category == "all" else args.category
    out_csv = os.path.join(OUT_DIR, f"patchcore_{bb_tag}_{dataset_name}_{cat_tag}_N{n_tag}.csv")
    df.to_csv(out_csv, index=False)
    print(f"\n\nDetayli CSV : {out_csv}")

    # Genel ozet (birden fazla kategori)
    if len(all_results) > 1:
        print("\n" + "="*55)
        print(f"  GENEL OZET — {dataset_name.upper()} ({len(all_results)} kategori ortalamasi)")
        print("="*55)
        print(f"  {'Metrik':<20} {'Deger':>10}")
        print(f"  {'-'*30}")
        print(f"  {'FPS (ort.)':<20} {df['fps'].mean():>10.2f}")
        print(f"  {'Image AUROC (ort.)':<20} {df['auroc_img'].mean()*100:>9.2f}%")
        valid_pix = df['auroc_pix'].dropna()
        if len(valid_pix) > 0:
            print(f"  {'Pixel AUROC (ort.)':<20} {valid_pix.mean()*100:>9.2f}%")
        print(f"  {'Setup (ort.)':<20} {df['setup_s'].mean():>9.1f}s")
        print(f"  {'VRAM peak (ort.)':<20} {df['vram_mb_peak'].mean():>8.0f} MB")

        sum_csv = os.path.join(OUT_DIR, f"patchcore_{bb_tag}_{dataset_name}_summary_N{n_tag}.csv")
        df.to_csv(sum_csv, index=False)
        print(f"\n  Ozet CSV : {sum_csv}")

    print("\nTamamlandi.")


if __name__ == "__main__":
    main()