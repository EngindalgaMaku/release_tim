"""
audit_m2_g2.py -- M2 (pool sizes, overlap ratios, FPC) and G2 (gain:1.5 saturation & effective blur sigma)
"""
import json
import math
import os
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ad_datasets import LOADERS, list_categories

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    out = {"m2_pools": {}, "g2_resolution_saturation": {}}

    print("=== M2: POOL SIZES & FINITE-POOL OVERLAP (N_cal=50, N_bank=80) ===")
    for ds in ("ksdd2", "visa", "mvtec", "mvtec_ad2_val"):
        cats = list_categories(ds)
        rows = []
        for c in cats:
            tr, it = LOADERS[ds](c)
            n_pool = len(tr)
            n_t0 = sum(1 for _, l, _ in it if l == 0)
            n_t1 = sum(1 for _, l, _ in it if l == 1)
            f50 = 50.0 / n_pool if n_pool else float("nan")
            f80 = min(80, n_pool) / n_pool if n_pool else float("nan")
            fpc50 = math.sqrt(max(0.0, 1.0 - f50))
            fpc80 = math.sqrt(max(0.0, 1.0 - f80))
            rows.append({
                "cat": c, "n_pool": n_pool, "n_test_normal": n_t0, "n_test_defect": n_t1,
                "frac_50": f50, "frac_80": f80, "fpc_50": fpc50, "fpc_80": fpc80
            })
        out["m2_pools"][ds] = rows
        pools = [r["n_pool"] for r in rows]
        t0s = [r["n_test_normal"] for r in rows]
        f50s = [r["frac_50"] for r in rows]
        print(f"\n[{ds}] n_cats={len(rows)} | n_pool: min={min(pools)} med={np.median(pools):.0f} max={max(pools)} | "
              f"n_test_norm: min={min(t0s)} med={np.median(t0s):.0f} max={max(t0s)} | "
              f"50/N_pool: min={min(f50s)*100:.1f}% med={np.median(f50s)*100:.1f}% max={max(f50s)*100:.1f}%")
        for r in rows:
            if ds == "ksdd2" or r["frac_50"] >= 0.25:
                print(f"   {r['cat']:16s} pool={r['n_pool']:4d} test0={r['n_test_normal']:3d} test1={r['n_test_defect']:3d} "
                      f"50/pool={r['frac_50']*100:5.1f}% (FPC={r['fpc_50']:.3f})  80/pool={r['frac_80']*100:5.1f}% (FPC={r['fpc_80']:.3f})")

    print("\n=== G2: NATIVE RESOLUTION, EFFECTIVE BLUR SIGMA & GAIN SATURATION ===")
    for ds in ("ksdd2", "visa", "mvtec"):
        cats = list_categories(ds)
        hs, ws = [], []
        sat_none, sat_g125, sat_g15, sat_gam07 = [], [], [], []
        for c in cats:
            _, it = LOADERS[ds](c)
            # sample up to 40 test images per category evenly
            step = max(1, len(it) // 40)
            for p, _, _ in it[::step][:40]:
                img = cv2.imread(p, cv2.IMREAD_COLOR)
                if img is None:
                    continue
                h, w = img.shape[:2]
                hs.append(h); ws.append(w)
                x = img.astype(np.float32)
                sat_none.append(float((img == 255).mean()))
                sat_g125.append(float((np.clip(np.round(x * 1.25), 0, 255) == 255).mean()))
                sat_g15.append(float((np.clip(np.round(x * 1.5), 0, 255) == 255).mean()))
                sat_gam07.append(float((np.clip(np.round(255.0 * (x / 255.0) ** 0.7), 0, 255) == 255).mean()))
        mh, mw = float(np.median(hs)), float(np.median(ws))
        # Effective sigma at model input sizes S in {256, 320, 448, 512}:
        # Resize(S, S) scales axis by S/H and S/W; geometric mean scale = S / sqrt(H*W)
        gmean = math.sqrt(mh * mw)
        eff = {str(S): {"sigma1_eff": 1.0 * S / gmean, "sigma2_eff": 2.0 * S / gmean,
                        "sigma1_w": 1.0 * S / mw, "sigma1_h": 1.0 * S / mh}
               for S in (256, 320, 448, 512)}
        rec = {
            "median_H": mh, "median_W": mw, "min_H": int(min(hs)), "max_H": int(max(hs)),
            "min_W": int(min(ws)), "max_W": int(max(ws)),
            "sat_255_pct": {
                "none": 100 * float(np.mean(sat_none)),
                "gain_1.25": 100 * float(np.mean(sat_g125)),
                "gain_1.5": 100 * float(np.mean(sat_g15)),
                "gamma_0.7": 100 * float(np.mean(sat_gam07)),
            },
            "effective_sigma": eff,
        }
        out["g2_resolution_saturation"][ds] = rec
        s = rec["sat_255_pct"]
        print(f"[{ds:6s}] med HxW = {mh:.0f}x{mw:.0f} (geom={gmean:.0f}) | "
              f"sat(==255): none={s['none']:.2f}%  gain1.25={s['gain_1.25']:.2f}%  gain1.5={s['gain_1.5']:.2f}%  gamma0.7={s['gamma_0.7']:.2f}% | "
              f"eff sigma(blur:2) @320={eff['320']['sigma2_eff']:.2f}px  @448={eff['448']['sigma2_eff']:.2f}px  @512={eff['512']['sigma2_eff']:.2f}px")

    out_path = os.path.join(HERE, "experiments", "w5", "audit_m2_g2.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(out, open(out_path, "w"), indent=1)
    print("\nsaved", out_path)


if __name__ == "__main__":
    main()
