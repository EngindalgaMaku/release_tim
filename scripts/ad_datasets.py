"""
Ortak veri seti yukleyicileri (T-IM revizyonu)
=============================================
Her yukleyici:  train_normal_paths, test_items = loader(category)
  test_items = [(image_path, label{0,1}, mask_path_or_None), ...]
list_categories(name) -> kategori listesi.

Veri setleri (--dataset):
  mvtec        : MVTec AD (resmi train/test)
  visa         : VisA RESMI 1cls bolmesi (datasets/split_csv/1cls.csv)  <- yeni varsayilan
  visa_legacy  : eski %80/%20 ozel bolme (yalnizca eski sonuclarla kiyas icin)
  realiad      : Real-IAD (realiad_jsons/<cat>.json)
  ksdd2        : KolektorSDD2 (train/test, *_GT.png maskeler; etiket = maske bos degil)
  mvtec_ad2    : MVTec AD 2, test_public (aydinlatma kosullari dosya adindan; bkz. lighting_tag)
"""
import csv
import glob
import json
import os
from functools import lru_cache

import numpy as np
from PIL import Image

DATA = os.environ.get("AD_DATA_ROOT", r"C:\Users\Engin Dalga\Documents\datasets")
MVTEC_ROOT = os.path.join(DATA, "mvtec_ad")
VISA_ROOT = os.path.join(DATA, "visa")
VISA_SPLIT = os.path.join(DATA, "split_csv", "1cls.csv")
REALIAD_ROOT = os.path.join(DATA, "realiad")
KSDD2_ROOT = os.path.join(DATA, "ksdd2")
MVTEC_AD2_ROOT = os.path.join(DATA, "mvtec_ad_2")

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _stem(p):
    return os.path.splitext(os.path.basename(p))[0]


def _imgs(d):
    return sorted(p for p in glob.glob(os.path.join(d, "*")) if p.lower().endswith(IMG_EXT))


# ------------------------------------------------------------------ MVTec AD
def get_mvtec(cat):
    r = os.path.join(MVTEC_ROOT, cat)
    train = _imgs(os.path.join(r, "train", "good"))
    items = []
    tdir, gdir = os.path.join(r, "test"), os.path.join(r, "ground_truth")
    for d in sorted(os.listdir(tdir)):
        dp = os.path.join(tdir, d)
        if not os.path.isdir(dp):
            continue
        imgs = _imgs(dp)
        if d == "good":
            items += [(p, 0, None) for p in imgs]
            continue
        mmap = {}
        for m in _imgs(os.path.join(gdir, d)):
            b = _stem(m)
            mmap[b[:-5] if b.endswith("_mask") else b] = m
        items += [(p, 1, mmap.get(_stem(p))) for p in imgs]
    return train, items


# ------------------------------------------------------------------ VisA (resmi 1cls)
@lru_cache(maxsize=1)
def _visa_rows():
    with open(VISA_SPLIT, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def get_visa(cat):
    rows = [r for r in _visa_rows() if r["object"] == cat]
    j = lambda rel: os.path.join(VISA_ROOT, *rel.replace("\\", "/").split("/")) if rel else None
    train = sorted(j(r["image"]) for r in rows if r["split"] == "train" and r["label"] == "normal")
    items = []
    for r in rows:
        if r["split"] != "test":
            continue
        lab = 0 if r["label"] == "normal" else 1
        items.append((j(r["image"]), lab, j(r["mask"]) if lab else None))
    items.sort(key=lambda x: (x[1], x[0]))
    return train, items


def get_visa_legacy(cat):
    nd = os.path.join(VISA_ROOT, cat, "Data", "Images", "Normal")
    ad = os.path.join(VISA_ROOT, cat, "Data", "Images", "Anomaly")
    md = os.path.join(VISA_ROOT, cat, "Data", "Masks", "Anomaly")
    normal = _imgs(nd)
    split = max(1, int(len(normal) * 0.2))
    train, test_n = normal[:-split], normal[-split:]
    mmap = {_stem(m): m for m in _imgs(md)}
    return train, [(p, 0, None) for p in test_n] + [(p, 1, mmap.get(_stem(p))) for p in _imgs(ad)]


# ------------------------------------------------------------------ Real-IAD
def get_realiad(cat):
    with open(os.path.join(REALIAD_ROOT, "realiad_jsons", f"{cat}.json"), encoding="utf-8") as f:
        data = json.load(f)
    root = os.path.join(REALIAD_ROOT, "realiad_1024", cat)
    train = [os.path.join(root, it["image_path"]) for it in data["train"]
             if os.path.exists(os.path.join(root, it["image_path"]))]
    items = []
    for it in data["test"]:
        p = os.path.join(root, it["image_path"])
        if not os.path.exists(p):
            continue
        lab = 0 if it["anomaly_class"] == "OK" else 1
        m = None
        if lab and it.get("mask_path"):
            mp = os.path.join(root, it["mask_path"])
            m = mp if os.path.exists(mp) else None
        items.append((p, lab, m))
    return train, items


# ------------------------------------------------------------------ KolektorSDD2
def _ksdd2_split(split):
    d = os.path.join(KSDD2_ROOT, split)
    out = []
    for p in _imgs(d):
        if _stem(p).endswith("_GT"):
            continue
        cands = [os.path.join(d, _stem(p) + "_GT" + e) for e in (".png", ".bmp")]
        m = next((c for c in cands if os.path.exists(c)), None)
        lab = int(m is not None and np.asarray(Image.open(m).convert("L")).max() > 0)
        out.append((p, lab, m if lab else None))
    return out


def get_ksdd2(cat="ksdd2"):
    # Normal-only referans: egitim setindeki KUSURSUZ goruntuler (egitim kusurlulari kullanilmaz)
    train = [p for p, l, _ in _ksdd2_split("train") if l == 0]
    return train, _ksdd2_split("test")


# ------------------------------------------------------------------ MVTec AD 2 (test_public)
def get_mvtec_ad2(cat):
    r = os.path.join(MVTEC_AD2_ROOT, cat)
    if not os.path.isdir(os.path.join(r, "train")):          # arsiv bir ust klasorle acildiysa
        alt = glob.glob(os.path.join(MVTEC_AD2_ROOT, "*", cat))
        r = alt[0] if alt else r
    train = _imgs(os.path.join(r, "train", "good"))
    tp = os.path.join(r, "test_public")
    items = [(p, 0, None) for p in _imgs(os.path.join(tp, "good"))]
    gdir = os.path.join(tp, "ground_truth", "bad")
    mmap = {}
    for m in _imgs(gdir):
        b = _stem(m)
        mmap[b[:-5] if b.endswith("_mask") else b] = m
    items += [(p, 1, mmap.get(_stem(p))) for p in _imgs(os.path.join(tp, "bad"))]
    return train, items


def get_mvtec_ad2_val(cat):
    """MVTec AD 2 test_public + validation/good (regular aydinlatma, egitimde kullanilmamis normaller).
    Validation normalleri 'kayma yok' referans FAR'i icin; ad yolunda 'validation' gecer."""
    train, items = get_mvtec_ad2(cat)
    r = os.path.dirname(os.path.dirname(os.path.dirname(train[0]))) if train else os.path.join(MVTEC_AD2_ROOT, cat)
    items = items + [(p, 0, None) for p in _imgs(os.path.join(r, "validation", "good"))]
    return train, items


def lighting_tag(path):
    """MVTec AD 2 dosya adindan aydinlatma kosulu (ornek: ..._overexposed.png). Bulunamazsa 'regular'.
    NOT: indirme sonrasi gercek adlandirmaya gore dogrulanacak."""
    s = _stem(path).lower()
    for tag in ("overexposed", "underexposed", "shift_1", "shift_2", "shift_3", "shift_4", "regular"):
        if tag in s:
            return tag
    return "regular"


# ------------------------------------------------------------------ API
LOADERS = {"mvtec": get_mvtec, "visa": get_visa, "visa_legacy": get_visa_legacy,
           "realiad": get_realiad, "ksdd2": get_ksdd2, "mvtec_ad2": get_mvtec_ad2, "mvtec_ad2_val": get_mvtec_ad2_val}


def list_categories(name):
    if name == "mvtec":
        return sorted(d for d in os.listdir(MVTEC_ROOT) if os.path.isdir(os.path.join(MVTEC_ROOT, d, "train")))
    if name == "visa":
        return sorted({r["object"] for r in _visa_rows()})
    if name == "visa_legacy":
        return sorted(d for d in os.listdir(VISA_ROOT)
                      if os.path.isdir(os.path.join(VISA_ROOT, d, "Data", "Images", "Normal")))
    if name == "realiad":
        return sorted(_stem(p) for p in glob.glob(os.path.join(REALIAD_ROOT, "realiad_jsons", "*.json")))
    if name == "ksdd2":
        return ["ksdd2"]
    if name in ("mvtec_ad2", "mvtec_ad2_val"):
        cats = set()
        for t in glob.glob(os.path.join(MVTEC_AD2_ROOT, "**", "test_public"), recursive=True):
            cats.add(os.path.basename(os.path.dirname(t)))
        return sorted(cats)
    raise ValueError(name)


if __name__ == "__main__":     # hizli kontrol:  python scripts/ad_datasets.py visa
    import sys
    for ds in (sys.argv[1:] or list(LOADERS)):
        try:
            cats = list_categories(ds)
        except Exception as e:
            print(f"{ds:<12} HATA: {e}")
            continue
        tot = [0, 0, 0, 0]
        for c in cats:
            tr, it = LOADERS[ds](c)
            tot[0] += len(tr); tot[1] += sum(1 for _, l, _ in it if l == 0)
            tot[2] += sum(1 for _, l, _ in it if l == 1); tot[3] += sum(1 for _, l, m in it if l == 1 and m)
        print(f"{ds:<12} kategori={len(cats):>2}  train_normal={tot[0]:>6}  test_normal={tot[1]:>5}  "
              f"test_anom={tot[2]:>5}  maskeli_anom={tot[3]:>5}")
