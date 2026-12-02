"""
VisA resmi 1cls bolmesini AnomalyDINO'nun bekledigi klasor yapisina kurar.
  <VISA_ROOT>/visa_pytorch/1cls/<obj>/train/good, test/good, test/bad, ground_truth/bad
Dosyalar KOPYALANMAZ, sabit baglanti (hardlink) ile baglanir -> ek disk alani harcanmaz.
Hardlink desteklenmezse kopyalar.

Kullanim:  python scripts/prepare_visa_1cls.py
"""
import csv
import os
import shutil

DATA = os.environ.get("AD_DATA_ROOT", r"C:\Users\Engin Dalga\Documents\datasets")
VISA = os.path.join(DATA, "visa")
SPLIT = os.path.join(DATA, "split_csv", "1cls.csv")
OUT = os.path.join(VISA, "visa_pytorch", "1cls")


def place(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        return "var"
    try:
        os.link(src, dst)
        return "link"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


stats = {"link": 0, "copy": 0, "var": 0}
with open(SPLIT, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        src = os.path.join(VISA, *r["image"].split("/"))
        name = os.path.basename(src)
        obj = r["object"]
        if r["split"] == "train":
            stats[place(src, os.path.join(OUT, obj, "train", "good", name))] += 1
        elif r["label"] == "normal":
            stats[place(src, os.path.join(OUT, obj, "test", "good", name))] += 1
        else:
            stats[place(src, os.path.join(OUT, obj, "test", "bad", name))] += 1
            m = os.path.join(VISA, *r["mask"].split("/"))
            stats[place(m, os.path.join(OUT, obj, "ground_truth", "bad",
                                        os.path.splitext(name)[0] + ".png"))] += 1
print(f"Tamam: {OUT}\n  {stats}")
