"""
run_extra_experiments.py -- GPU-free extra experiments for the manuscript revision:
  Exp A: MVTec AD 2 shift AUROC, Oracle@10%FAR recall, and Clipped 1-D WCP (vs Phi / Exact WCP)
  Exp B: Stage 4 Phase I plug-in Binomial p-chart (D_plug) & 3-sigma Shewhart (D_3sig) vs D0/D1/D2
  Exp C: Strict AOI alpha=0.01 theoretical Table I rows + empirical check on KSDD2/VisA scores
  Output: scripts/experiments/w5/extra_experiments.json
"""
import json
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_transfer_bias_e24 as e24
import analyze_e24_selection_rule as sel
import analyze_w4_baselines as w4
import analyze_w8_monitoring as w8
import w5_numbers as w5
import verify_m3_exact_wcp as m3

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(HERE, "experiments", "w5", "extra_experiments.json")


def roc_auc_fast(scores_norm, scores_def):
    """Exact AUROC via Mann-Whitney U (ranks)."""
    n0, n1 = len(scores_norm), len(scores_def)
    if n0 == 0 or n1 == 0:
        return float("nan")
    s = np.concatenate([scores_norm, scores_def])
    # Rank with average ties
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    s_sorted = s[order]
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_r
        i = j
    u1 = ranks[n0:].sum() - n1 * (n1 + 1) / 2.0
    return float(u1 / (n0 * n1))


def wcp_clipped_alarms(cal, V, test_scores, q=w4.Q, mode="cap_calmax", wmax=10.0):
    """Clipped 1-D WCP:
    - cap_calmax: cap test weight wt <= max(wc) (prevents exponential extrapolation on high-scoring defects)
    - clip_ratio: clip density ratio w(s) in [1/wmax, wmax] for both cal and test
    """
    cal = np.asarray(cal, float)
    V = np.asarray(V, float)
    ts = np.asarray(test_scores, float)
    if len(ts) == 0:
        return np.zeros(0, dtype=bool)
    mu, sd = cal.mean(), max(cal.std(ddof=1), 1e-6)
    x = np.concatenate([(cal - mu) / sd, (V - mu) / sd])
    y = np.concatenate([np.zeros(len(cal)), np.ones(len(V))])
    b = w4.logit_fit(x, y)

    def wr(s):
        z = np.clip(b[0] + b[1] * (s - mu) / sd, -50.0, 50.0)
        return np.exp(z) * len(cal) / len(V)

    wc = wr(cal)
    wt = wr(ts)
    if mode == "cap_calmax":
        cap = float(np.max(wc))
        wt = np.minimum(wt, cap)
    elif mode == "clip_ratio":
        wc = np.clip(wc, 1.0 / wmax, wmax)
        wt = np.clip(wt, 1.0 / wmax, wmax)
    W = float(wc.sum())
    o = np.argsort(cal)
    cal_s = cal[o]
    cs = np.concatenate([[0.0], np.cumsum(wc[o])])
    idx = np.searchsorted(cal_s, ts, side="left")
    w_lt = cs[idx]
    return (w_lt / (W + wt)) >= (q - 1e-12)


def exp_a_oracle_and_clipped_wcp():
    print("\n=== EXP A: MVTec AD 2 AUROC, Oracle@10%FAR, Clipped WCP ===")
    cells_ad2 = e24.load("mvtec_ad2_val")
    w5.add_g3(cells_ad2, "mvtec_ad2_val")
    tags = ("overexposed", "underexposed", "shift_1", "shift_2", "shift_3")
    dets = ("gate", "dinov3_hr", "anomalydino")

    # 1. Clean (regular) vs Shifted AUROC & Oracle@10%FAR recall per (det, tag)
    auroc_oracle = {}
    for det in dets:
        auroc_oracle[det] = {}
        for tag in ("regular",) + tags:
            aucs, or_recs, r0_fars, r0_recs = [], [], [], []
            for (cat, seed), C in cells_ad2.items():
                if det not in C["det"]:
                    continue
                te, cal = C["det"][det]
                m_norm = (C["y"] == 0) & (C["tags"] == tag)
                m_def = (C["y"] == 1) & (C["tags"] == tag)
                if not m_norm.any() or not m_def.any():
                    continue
                sn, sd_arr = te[m_norm], te[m_def]
                aucs.append(roc_auc_fast(sn, sd_arr) * 100.0)
                # Oracle threshold giving 10% FAR on this shifted normal set: 90th percentile
                t_oracle = float(np.quantile(sn, 0.90))
                or_recs.append(float((sd_arr > t_oracle).mean() * 100.0))
                t_r0 = e24.conformal(cal, w4.Q)
                r0_fars.append(float((sn > t_r0).mean() * 100.0))
                r0_recs.append(float((sd_arr > t_r0).mean() * 100.0))
            auroc_oracle[det][tag] = {
                "n_cells": len(aucs),
                "auroc_pct": float(np.mean(aucs)),
                "oracle_rec_at_10far": float(np.mean(or_recs)),
                "r0_far": float(np.mean(r0_fars)),
                "r0_rec": float(np.mean(r0_recs)),
            }
            print(f"  {det:11s} | {tag:12s}: AUROC={np.mean(aucs):5.1f}%  Oracle@10%Rec={np.mean(or_recs):5.1f}%  R0={np.mean(r0_fars):5.1f}%/{np.mean(r0_recs):5.1f}%")

    # 2. Clipped WCP vs Phi vs Exact WCP on MVTec AD 2 (M=4,6) and Clean MVTec AD (M=10)
    wcp_eval = {}
    for det in dets:
        for tag in tags:
            for M in (4, 6):
                rng = np.random.default_rng(2024 + M)
                ps = lambda C, t=tag: (C["y"] == 0) & (C["tags"] == t)
                ds = lambda C, t=tag: (C["y"] == 1) & (C["tags"] == t)
                rows = []
                for (cat, seed), C in cells_ad2.items():
                    if det not in C["det"]:
                        continue
                    te, cal = C["det"][det]
                    pool = np.where(ps(C))[0]
                    dm = ds(C)
                    if len(pool) - M < e24.MIN_E or not dm.any():
                        continue
                    # Oracle threshold on full shifted normal pool of this cell
                    t_ora = float(np.quantile(te[pool], 0.90))
                    rec_ora = float((te[dm] > t_ora).mean() * 100.0)
                    for _ in range(w4.N_SPLIT):
                        p = rng.permutation(pool)
                        V, E = p[:M], p[M:]
                        _, tS, _ = sel.decide(cal, te[V], sel.DMAX_PRIMARY)
                        al_e_ex = m3.wcp_exact_alarms(cal, te[V], te[E], w4.Q)
                        al_d_ex = m3.wcp_exact_alarms(cal, te[V], te[dm], w4.Q)
                        al_e_cap = wcp_clipped_alarms(cal, te[V], te[E], w4.Q, mode="cap_calmax")
                        al_d_cap = wcp_clipped_alarms(cal, te[V], te[dm], w4.Q, mode="cap_calmax")
                        al_e_c10 = wcp_clipped_alarms(cal, te[V], te[E], w4.Q, mode="clip_ratio", wmax=10.0)
                        al_d_c10 = wcp_clipped_alarms(cal, te[V], te[dm], w4.Q, mode="clip_ratio", wmax=10.0)
                        rows.append({
                            "far_S": float((te[E] > tS).mean() * 100),
                            "rec_S": float((te[dm] > tS).mean() * 100),
                            "rec_ora": rec_ora,
                            "far_ex": float(al_e_ex.mean() * 100),
                            "rec_ex": float(al_d_ex.mean() * 100),
                            "far_cap": float(al_e_cap.mean() * 100),
                            "rec_cap": float(al_d_cap.mean() * 100),
                            "far_c10": float(al_e_c10.mean() * 100),
                            "rec_c10": float(al_d_c10.mean() * 100),
                        })
                if rows:
                    k = f"mvtec_ad2|{tag}|{det}|M{M}"
                    wcp_eval[k] = {
                        m: {
                            "far": float(np.mean([r[f"far_{m}"] for r in rows])),
                            "rmse": float(math.sqrt(np.mean([(r[f"far_{m}"] - w4.T) ** 2 for r in rows]))),
                            "rec": float(np.mean([r[f"rec_{m}"] for r in rows])),
                        }
                        for m in ("S", "ex", "cap", "c10")
                    }
                    wcp_eval[k]["oracle_rec"] = float(np.mean([r["rec_ora"] for r in rows]))
                    if det == "anomalydino" and M == 6:
                        e_ = wcp_eval[k]
                        print(f"  AD2 {tag:12s} ADINO M=6: Oracle={e_['oracle_rec']:4.1f}%  Phi={e_['S']['rec']:4.1f}%  Wex={e_['ex']['rec']:4.1f}%  Wcap={e_['cap']['rec']:4.1f}% (FAR {e_['cap']['far']:4.1f}%)  Wc10={e_['c10']['rec']:4.1f}% (FAR {e_['c10']['far']:4.1f}%)")

    # Also Clean MVTec AD (M=10) across 5 detectors for Clipped WCP
    cells_mv = e24.load("mvtec")
    w5.add_g3(cells_mv, "mvtec")
    clean_mv = {}
    for det in ("gate", "dinov3_hr", "anomalydino", "padim", "patchcore"):
        rng = np.random.default_rng(2024 + 10)
        rows = []
        for (cat, seed), C in cells_mv.items():
            if det not in C["det"]:
                continue
            te, cal = C["det"][det]
            pool = np.where(C["y"] == 0)[0]
            dm = C["y"] == 1
            if len(pool) - 10 < e24.MIN_E or not dm.any():
                continue
            for _ in range(w4.N_SPLIT):
                p = rng.permutation(pool)
                V, E = p[:10], p[10:]
                _, tS, _ = sel.decide(cal, te[V], sel.DMAX_PRIMARY)
                al_e_ex = m3.wcp_exact_alarms(cal, te[V], te[E], w4.Q)
                al_d_ex = m3.wcp_exact_alarms(cal, te[V], te[dm], w4.Q)
                al_e_cap = wcp_clipped_alarms(cal, te[V], te[E], w4.Q, mode="cap_calmax")
                al_d_cap = wcp_clipped_alarms(cal, te[V], te[dm], w4.Q, mode="cap_calmax")
                al_e_c10 = wcp_clipped_alarms(cal, te[V], te[E], w4.Q, mode="clip_ratio", wmax=10.0)
                al_d_c10 = wcp_clipped_alarms(cal, te[V], te[dm], w4.Q, mode="clip_ratio", wmax=10.0)
                rows.append({
                    "far_S": float((te[E] > tS).mean() * 100),
                    "rec_S": float((te[dm] > tS).mean() * 100),
                    "far_ex": float(al_e_ex.mean() * 100),
                    "rec_ex": float(al_d_ex.mean() * 100),
                    "far_cap": float(al_e_cap.mean() * 100),
                    "rec_cap": float(al_d_cap.mean() * 100),
                    "far_c10": float(al_e_c10.mean() * 100),
                    "rec_c10": float(al_d_c10.mean() * 100),
                })
        clean_mv[det] = {
            m: {
                "far": float(np.mean([r[f"far_{m}"] for r in rows])),
                "rmse": float(math.sqrt(np.mean([(r[f"far_{m}"] - w4.T) ** 2 for r in rows]))),
                "rec": float(np.mean([r[f"rec_{m}"] for r in rows])),
            }
            for m in ("S", "ex", "cap", "c10")
        }
        e_ = clean_mv[det]
        print(f"  Clean MVTec {det:11s} M=10: Phi={e_['S']['rec']:5.1f}% (RMSE {e_['S']['rmse']:4.1f})  Wex={e_['ex']['rec']:5.1f}%  Wcap={e_['cap']['rec']:5.1f}% (RMSE {e_['cap']['rmse']:4.1f})  Wc10={e_['c10']['rec']:5.1f}% (RMSE {e_['c10']['rmse']:4.1f})")

    return {"auroc_oracle": auroc_oracle, "ad2_wcp": wcp_eval, "clean_mvtec_wcp": clean_mv}


def exp_b_phase1_shewhart():
    print("\n=== EXP B: Stage 4 Phase I Plug-in Shewhart p-chart vs D0/D1/D2 ===")
    W, delta, pi, n1 = 50, 0.01, 0.0, 500
    nominal = W / delta  # 5000 images
    datasets = {
        "visa": w8.load_g2("visa"),
        "ksdd2": w8.load_g2("ksdd2"),
        "mvtec": w8.load_g2("mvtec"),
        "mvtec_ad2": w8.load_ad2(),
    }
    # Precompute limit lookup tables for x in 0..n1 (501 entries -> 500x speedup!)
    lim_plug_lut = [w8.limits(w8.binom_pmf(W, x / n1), delta / 2, delta / 2) for x in range(n1 + 1)]
    lim_d2_lut = [w8.limits(w8.betabin_pmf(W, x + 0.5, n1 - x + 0.5), delta / 2, delta / 2) for x in range(n1 + 1)]
    lim_3sig_lut = []
    for x in range(n1 + 1):
        phat = x / n1
        sd_k = math.sqrt(W * phat * (1.0 - phat))
        ucl3 = min(W, int(math.floor(W * phat + 3.0 * sd_k)))
        lcl3_val = W * phat - 3.0 * sd_k
        lcl3 = int(math.ceil(lcl3_val)) - 1 if lcl3_val > 0 else -1
        lim_3sig_lut.append((lcl3, ucl3))

    def arl_from_pm(pm, lcl, ucl):
        p = float(pm[ucl + 1:].sum() + (pm[:lcl + 1].sum() if lcl >= 0 else 0.0))
        return float("inf") if p <= 0 else W / p

    res = {}
    all_groups_d2_vs_plug = []
    for ds_name, cells in datasets.items():
        rng = np.random.default_rng(42)
        pmf0 = w8.calib_mixture_pmf(W, pi)
        D0 = w8.limits(pmf0, 0.0, delta)
        D1 = w8.limits(pmf0, delta / 2, delta / 2)
        arl0 = {"D0": [], "D1": [], "D_plug": [], "D_3sig": [], "D2": []}
        groups = {}
        for (cat, seed, det), d in cells.items():
            if "clean" not in d or not np.isfinite(d["clean"][0]):
                continue
            fr0, rc0 = d["clean"]
            f0 = pi * (rc0 if np.isfinite(rc0) else 1.0) + (1 - pi) * fr0
            pm0 = w8.binom_pmf(W, f0)
            arl0["D0"].append(arl_from_pm(pm0, *D0))
            arl0["D1"].append(arl_from_pm(pm0, *D1))
            xs = rng.binomial(n1, f0, w8.R_PHASE1)
            lims_plug = [lim_plug_lut[int(x)] for x in xs]
            lims_3sig = [lim_3sig_lut[int(x)] for x in xs]
            lims_d2 = [lim_d2_lut[int(x)] for x in xs]
            for lp, l3, l2 in zip(lims_plug, lims_3sig, lims_d2):
                arl0["D_plug"].append(arl_from_pm(pm0, *lp))
                arl0["D_3sig"].append(arl_from_pm(pm0, *l3))
                arl0["D2"].append(arl_from_pm(pm0, *l2))
            for c, (fr, rc) in d.items():
                if c == "clean" or not np.isfinite(fr):
                    continue
                fc = pi * (rc if np.isfinite(rc) else 1.0) + (1 - pi) * fr
                pmc = w8.binom_pmf(W, fc)
                g = groups.setdefault((det, c), {"df": [], "D0": [], "D_plug": [], "D_3sig": [], "D2": []})
                g["df"].append(fc - f0)
                g["D0"].append(arl_from_pm(pmc, *D0))
                g["D_plug"].append(float(np.median([arl_from_pm(pmc, *lp) for lp in lims_plug])))
                g["D_3sig"].append(float(np.median([arl_from_pm(pmc, *l3) for l3 in lims_3sig])))
                g["D2"].append(float(np.median([arl_from_pm(pmc, *l2) for l2 in lims_d2])))
        ds_out = {}
        for m in ("D0", "D1", "D_plug", "D_3sig", "D2"):
            arr = np.array(arl0[m], float)
            ds_out[m] = {
                "median_ANOS0": float(np.median(arr)),
                "short_pct": float((arr < 0.5 * nominal).mean() * 100.0),
            }
        # Out-of-control median ANOS1 for |df| >= 5 pp
        g_list = []
        for (det, c), g in groups.items():
            mdf = float(np.mean(g["df"]) * 100.0)
            if abs(mdf) >= 5.0:
                item = {
                    "det": det, "cond": c, "mean_df_pp": mdf,
                    "D0": float(np.median(g["D0"])),
                    "D_plug": float(np.median(g["D_plug"])),
                    "D_3sig": float(np.median(g["D_3sig"])),
                    "D2": float(np.median(g["D2"])),
                }
                g_list.append(item)
                all_groups_d2_vs_plug.append(item)
        res[ds_name] = {"in_control": ds_out, "n_shift_groups": len(g_list)}
        print(f"  {ds_name:10s} short(<2500): D0={ds_out['D0']['short_pct']:4.1f}%  D1={ds_out['D1']['short_pct']:4.1f}%  D_plug={ds_out['D_plug']['short_pct']:4.1f}%  D_3sig={ds_out['D_3sig']['short_pct']:4.1f}%  D2={ds_out['D2']['short_pct']:4.1f}%  | med ANOS0: D_plug={ds_out['D_plug']['median_ANOS0']:.0f}, D_3sig={ds_out['D_3sig']['median_ANOS0']:.0f}, D2={ds_out['D2']['median_ANOS0']:.0f}")

    # Summary across all 41 shift groups
    med_anos1 = {m: float(np.median([g[m] for g in all_groups_d2_vs_plug])) for m in ("D0", "D_plug", "D_3sig", "D2")}
    print(f"  ALL {len(all_groups_d2_vs_plug)} shift groups median ANOS1: {med_anos1}")
    res["all_shift_median_ANOS1"] = med_anos1
    return res


def exp_c_alpha_001():
    print("\n=== EXP C: Strict AOI alpha=0.01 Theoretical & Empirical (VisA / KSDD2) ===")
    theo = []
    q = 0.99
    for N in (100, 200, 300):
        a, b = w5.beta_params(N, q=q)
        mean = 100.0 * a / (a + b)
        sd = 100.0 * math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
        ci = [100.0 * w5.beta_ppf(0.025, a, b), 100.0 * w5.beta_ppf(0.975, a, b)]
        p2 = 100.0 * w5.beta_sf(0.02, a, b)
        p3 = 100.0 * w5.beta_sf(0.03, a, b)
        theo.append({"N": N, "r": b, "a": a, "b": b, "mean": mean, "sd": sd, "ci95": ci, "p_gt_2": p2, "p_gt_3": p3})
        print(f"  q=0.99 N={N:3d} r={b:3d} Beta({a},{b}): mean={mean:.2f} +/- {sd:.2f}%  95% CI [{ci[0]:.2f}, {ci[1]:.2f}]%  P(>2%)={p2:.1f}%  P(>3%)={p3:.1f}%")

    # Empirical check on KSDD2 (894 test normals -> split N_cal=100, 200, 300 from clean test normals; 200 random splits)
    # and VisA (using 50 cal + 50 test -> N_cal=100 is not enough to leave large E, so on KSDD2 894 normals we can test N=100, 200, 300 cleanly!)
    emp = {}
    cells_ks = e24.load("ksdd2")
    w5.add_g3(cells_ks, "ksdd2")
    for det in ("gate", "dinov3_hr", "anomalydino", "padim", "patchcore"):
        # Use seed 0 test normals (894 clean normals, independent of bank) and repeatedly split into cal (N) and eval (894-N)
        te_list = [C["det"][det][0][C["y"] == 0] for (cat, s), C in cells_ks.items() if det in C["det"]]
        emp[det] = {}
        for N in (100, 200, 300):
            rng = np.random.default_rng(100 + N)
            fars = []
            for sn in te_list:  # 20 seeds
                for _ in range(10):  # 200 draws total
                    p = rng.permutation(len(sn))
                    cal_s, ev_s = sn[p[:N]], sn[p[N:]]
                    t = e24.conformal(cal_s, q)
                    fars.append(float((ev_s > t).mean() * 100.0))
            fars = np.array(fars)
            emp[det][f"N{N}"] = {
                "mean_far": float(fars.mean()),
                "sd_far": float(fars.std(ddof=1)),
                "share_gt_2pct": float((fars > 2.0).mean() * 100.0),
                "share_gt_3pct": float((fars > 3.0).mean() * 100.0),
            }
        print(f"  KSDD2 emp {det:11s} (q=0.99): N=100 FAR={emp[det]['N100']['mean_far']:.2f}% (>2%: {emp[det]['N100']['share_gt_2pct']:.1f}%) | N=200 FAR={emp[det]['N200']['mean_far']:.2f}% (>2%: {emp[det]['N200']['share_gt_2pct']:.1f}%) | N=300 FAR={emp[det]['N300']['mean_far']:.2f}% (>2%: {emp[det]['N300']['share_gt_3pct']:.1f}% >3%)")

    return {"theoretical": theo, "ksdd2_empirical": emp}


def main():
    out = {
        "exp_a": exp_a_oracle_and_clipped_wcp(),
        "exp_b": exp_b_phase1_shewhart(),
        "exp_c": exp_c_alpha_001(),
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nSAVED ->", OUT_PATH)


if __name__ == "__main__":
    main()
