"""
make_tim_figures.py -- Generate publication-grade IEEE T-IM figures (Figs. 1-6)
======================================================================================
Reads directly from verified repository JSON outputs (zero hardcoded guesses).
Outputs 300-DPI PNG + embedded-font vector PDF into figures/tim/.
"""
import json
import os
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "scripts", "experiments")
OUT = os.path.join(ROOT, "figures", "tim")
os.makedirs(OUT, exist_ok=True)

# IEEE T-IM style defaults (Type 42 embedded fonts, colorblind-safe Okabe-Ito)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.35,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_AMBER = "#E69F00"
C_SKY = "#56B4E9"
C_DARK = "#2B2B2B"
C_GRAY = "#7F7F7F"


def save(fig, name):
    for ext in ("pdf", "png"):
        p = os.path.join(OUT, f"{name}.{ext}")
        fig.savefig(p, dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"saved {name}.pdf / .png")


# ============================================================================
# FIG 1: Four-Stage Measurement-System Lifecycle Diagram
# ============================================================================
DJ = os.path.join(EXP, "gate_dj_stage34")   # 6m/6n: Hybrid Gate with disjoint calibration (VisA, KSDD2, MVTec AD)


def dj_json(name):
    p = os.path.join(DJ, name)
    return json.load(open(p)) if os.path.exists(p) else None


def make_fig1():
    fig, ax = plt.subplots(figsize=(7.16, 1.95))
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 3.7)
    ax.axis("off")

    stages = [
        (0.05, "#E8F1F8", C_BLUE, "Stage 1: Lab Calibration\n& Predictive Uncertainty",
         "• N = 50 normal images\n• Conformal $\\hat{\\tau} = S_{(r)}$\n• Beta(5,46): [3.3, 19.2]%\n• Tolerance-bound rank"),
        (2.90, "#E8F6F1", C_GREEN, "Stage 2: Field Transfer\n& Conformity Verification",
         "• $M_{\\mathrm{ver}}$ field normals\n• Accept if $K \\leq K_A$\n• Score shift η vs. FAR\n• Recall: verification-only"),
        (5.75, "#FDF1E6", C_ORANGE, "Stage 3: Few-Shot Field\nRecalibration & Limits",
         "• R1–R3, Φ ($M_{\\mathrm{rec}}$ = 4–20)\n• Unlabeled, 1 defect:\n   R1 16/18, Φ 6/18\n• Strong shift: recall ceiling\n• Optical limit: clip / blur"),
        (8.60, "#F6ECF3", C_PURPLE, "Stage 4: Post-Verification\nAlarm-Rate Monitoring",
         "• Verified Phase I baseline\n• $n_{\\mathrm{I}} = 500$, $W = 50$\n• Phase I limits (D2)\n• Short-run share: 13–19%"),
    ]

    bw = 2.72
    for x, fc, ec, title, body in stages:
        box = FancyBboxPatch((x, 0.85), bw, 2.62, boxstyle="round,pad=0.05,rounding_size=0.12",
                             facecolor=fc, edgecolor=ec, linewidth=1.3)
        ax.add_patch(box)
        ax.text(x + bw / 2, 3.12, title, ha="center", va="center", fontsize=6.6, fontweight="bold", color=ec)
        ax.plot([x + 0.10, x + bw - 0.10], [2.70, 2.70], color=ec, lw=0.8, alpha=0.5)
        ax.text(x + 0.10, 2.54, body, ha="left", va="top", fontsize=6.3, color=C_DARK, linespacing=1.45)

    for x_arr in (2.775, 5.625, 8.475):
        arr = FancyArrowPatch((x_arr, 2.15), (x_arr + 0.12, 2.15),
                              arrowstyle="-|>,head_length=4.5,head_width=3.2", color=C_DARK, lw=1.3)
        ax.add_patch(arr)

    ax.plot([9.96, 9.96, 1.41], [0.80, 0.42, 0.42], color=C_GRAY, lw=1.1, ls="--")
    fb_tip = FancyArrowPatch((1.41, 0.42), (1.41, 0.82),
                             arrowstyle="-|>,head_length=4.5,head_width=3.2", color=C_GRAY, lw=1.1, ls="--")
    ax.add_patch(fb_tip)
    ax.text(5.70, 0.16, "Strong shift (|η| ≥ 1 SD) or Phase II alarm → Re-reference bank / inspect optics & lighting",
            ha="center", va="center", fontsize=7.0, style="italic", color=C_DARK)

    save(fig, "fig1_lifecycle")


# ============================================================================
# FIG 2: MVTec AD Lab-Internal Transfer Bias (delta vs FAR excess + 5 dets)
# ============================================================================
def make_fig2():
    e_mv = json.load(open(os.path.join(EXP, "transfer_bias_e24", "e24_mvtec.json")))
    e_vi = json.load(open(os.path.join(EXP, "transfer_bias_e24", "e24_visa.json")))
    e_ks = json.load(open(os.path.join(EXP, "transfer_bias_e24", "e24_ksdd2.json")))
    e_g3 = json.load(open(os.path.join(EXP, "transfer_bias_e24", "e24_g3.json")))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.02), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel (a): Category-level delta vs FAR excess on MVTec for PatchCore & AnomalyDINO
    pc_cats = e_g3["e24"]["mvtec|patchcore"]["describe"]["per_category"]
    ad_cats = e_mv["detectors"]["anomalydino"]["describe"]["per_category"]

    for cats_dict, label, col, mk in [
        (pc_cats, "PatchCore", C_BLUE, "o"),
        (ad_cats, "AnomalyDINO", C_ORANGE, "s"),
    ]:
        xs = np.array([v["delta_sd"] for v in cats_dict.values()])
        ys = np.array([v["excess_pp"] for v in cats_dict.values()])
        rho = spearmanr(xs, ys).statistic
        ax1.scatter(xs, ys, color=col, marker=mk, s=34, alpha=0.88, edgecolor="white", lw=0.4,
                    label=f"{label} ($\\rho={rho:.2f}$)")

    # Annotate each detector's three largest clean FAR excesses (selected from the JSON, not hard-coded).
    # Label positions (data coordinates) are chosen only to avoid overlap; unknown names fall back to an offset.
    label_pos = {("pc", "leather"): (1.50, 47.0), ("pc", "wood"): (1.00, 46.0), ("pc", "carpet"): (0.42, 22.0),
                 ("ad", "grid"): (1.25, 55.0), ("ad", "wood"): (0.86, 55.0), ("ad", "leather"): (1.50, 24.0)}
    for tag, cats_dict, col in [("pc", pc_cats, C_BLUE), ("ad", ad_cats, C_ORANGE)]:
        top3 = sorted(cats_dict, key=lambda c: -cats_dict[c]["excess_pp"])[:3]
        for cname in top3:
            x0, y0 = cats_dict[cname]["delta_sd"], cats_dict[cname]["excess_pp"]
            xt, yt = label_pos.get((tag, cname), (x0 - 0.25, y0 + 4.0))
            ax1.annotate(cname, (x0, y0), xytext=(xt, yt), textcoords="data", ha="center", va="center",
                         fontsize=7.2, fontweight="bold", color=col,
                         arrowprops=dict(arrowstyle="-", color=C_GRAY, lw=0.6, shrinkA=1, shrinkB=3))
    ax1.set_ylim(-13, 66)
    ax1.set_yticks([0, 20, 40])
    ax1.set_xlim(-0.45, 1.65)

    ax1.axhline(0, color=C_DARK, lw=0.9, ls=":")
    ax1.axvline(0, color=C_DARK, lw=0.9, ls=":")
    ax1.set_xlabel("Standardized median score shift $\\eta$ (calibration SD)")
    ax1.set_ylabel("Clean FAR excess\nover 9.80% (pp)")
    ax1.set_title("(a) MVTec AD Category-Level Transfer Bias")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, handletextpad=0.3, borderpad=0.35)

    # Panel (b): Mean clean FAR excess across 5 detectors (using primary disjoint Gate N=30, target 9.68%)
    w5 = json.load(open(os.path.join(EXP, "w5", "w5_numbers.json")))["part2_installations"]
    det_labels = ["Hybrid\nGate*", "DINOv3\nHR", "Anomaly\nDINO", "PaDiM", "PatchCore"]
    def get_excess(ds_name, det_key):
        if det_key == "gate_dj":
            return float(w5[f"{ds_name}|gate_dj"]["R0"]["mean"] - 100.0 * 3.0 / 31.0)
        return float(w5[f"{ds_name}|{det_key}"]["R0"]["mean"] - 100.0 * 5.0 / 51.0)

    keys = ["gate_dj", "dinov3_hr", "anomalydino", "padim", "patchcore"]
    x = np.arange(len(keys))
    w = 0.26
    mv_vals = [get_excess("mvtec", k) for k in keys]
    vi_vals = [get_excess("visa", k) for k in keys]
    ks_vals = [get_excess("ksdd2", k) for k in keys]

    ax2.bar(x - w, mv_vals, width=w, color=C_ORANGE, label="MVTec AD")
    ax2.bar(x, vi_vals, width=w, color=C_BLUE, label="VisA")
    ax2.bar(x + w, ks_vals, width=w, color=C_GREEN, label="KSDD2")
    ax2.axhline(0, color=C_DARK, lw=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(det_labels, fontsize=7.4)
    ax2.set_ylabel("Mean FAR excess\nover nominal (pp)")
    ax2.set_ylim(-2.8, 10.6)
    ax2.set_title("(b) Dataset-Level Transfer Bias (5 Detectors)")
    ax2.legend(loc="upper left", ncol=3, frameon=True, framealpha=0.92, fontsize=6.6, columnspacing=0.8, handletextpad=0.4)

    fig.tight_layout()
    save(fig, "fig2_mvtec_transfer_bias")


# ============================================================================
# FIG 3: Pre-registered W4 baselines (Phi vs fixed-threshold WCP vs PAC) + post-hoc oracle recall
# ============================================================================
def make_fig3():
    w4r = json.load(open(os.path.join(EXP, "w4", "w4_baselines.json")))["results"]
    w4dj = dj_json("w4__w4_baselines.json")
    if w4dj:
        w4r.update(w4dj["results"])            # Gate clean cells: disjoint calibration (6m)
    ext_a = json.load(open(os.path.join(EXP, "w5", "extra_experiments.json")))["exp_a"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.02))

    # Panel (a): clean MVTec AD (M=10), recall: Phi, fixed-threshold WCP, PAC (all from the pre-registered W4 run)
    dets = ["gate", "dinov3_hr", "anomalydino", "padim", "patchcore"]
    dlabels = ["Gate", "DINOv3\nHR", "Anomaly\nDINO", "PaDiM", "PatchCore"]
    x = np.arange(len(dets))
    w = 0.26
    rec_S = [w4r[f"mvtec|clean|{d}|M10"]["S"]["recall"] for d in dets]
    rec_W = [w4r[f"mvtec|clean|{d}|M10"]["WCP"]["recall"] for d in dets]
    rec_P = [w4r[f"mvtec|clean|{d}|M10"]["PAC"]["recall"] for d in dets]
    ax1.bar(x - w, rec_S, width=w, color=C_GREEN, label="Selector $\\Phi$ (ours)")
    ax1.bar(x, rec_W, width=w, color=C_SKY, label="WCP (fixed thr.)")
    ax1.bar(x + w, rec_P, width=w, color=C_AMBER, label="PAC (Deng)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(dlabels, fontsize=7.5)
    ax1.set_ylabel("Defect Recall (%)")
    ax1.set_ylim(0, 134)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_title("(a) Clean MVTec AD ($M_{\\mathrm{rec}} = 10$): Recall")
    ax1.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.92, fontsize=6.4)

    # Panel (b): MVTec AD 2 real lighting shifts (AnomalyDINO, M=6): Phi and fixed WCP (pre-registered), oracle (post-hoc)
    shifts = ["shift_1", "shift_2", "shift_3", "overexposed", "underexposed"]
    slabels = ["shift_1", "shift_2", "shift_3", "overexp.", "underexp."]
    xs = np.arange(len(shifts))
    w2 = 0.34
    ad_S = [w4r[f"mvtec_ad2_val|shift:{s}|anomalydino|M6"]["S"]["recall"] for s in shifts]
    ad_W = [w4r[f"mvtec_ad2_val|shift:{s}|anomalydino|M6"]["WCP"]["recall"] for s in shifts]
    ad_Or = [ext_a["ad2_wcp"][f"mvtec_ad2|{s}|anomalydino|M6"]["oracle_rec"] for s in shifts]
    ax2.bar(xs - w2 / 2, ad_S, width=w2, color=C_GREEN, label="Selector $\\Phi$ (ours)")
    ax2.bar(xs + w2 / 2, ad_W, width=w2, color=C_SKY, label="WCP (fixed thr.)")
    ax2.scatter(xs, ad_Or, color=C_DARK, marker="D", s=34, zorder=5, label="Oracle @ empirical P90 (post-hoc)")
    for i, ov in enumerate(ad_Or):
        ax2.plot([xs[i] - 0.38, xs[i] + 0.38], [ov, ov], color=C_DARK, lw=1.1, ls="--", zorder=4)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(slabels, fontsize=7.5)
    ax2.set_ylabel("Defect Recall (%)")
    ax2.set_ylim(0, 50)
    ax2.set_yticks([0, 10, 20, 30, 40])
    ax2.set_title("(b) MVTec AD 2 Shift (AnomalyDINO, $M_{\\mathrm{rec}}=6$)")
    ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.92, fontsize=6.4, columnspacing=0.8)

    fig.tight_layout()
    save(fig, "fig3_w4_baselines")


# ============================================================================
# FIG 4: Unlabeled Field Stream Defect Contamination (W11)
# ============================================================================
def make_fig4():
    w11 = json.load(open(os.path.join(EXP, "w11_contamination", "w11_contamination.json")))
    w11dj = dj_json("w11__w11_contamination.json")
    if w11dj:
        w11["results"].update(w11dj["results"])  # Gate cells: disjoint calibration (6m)
    pis = [float(p) for p in w11["pis"]]
    pi_pct = [100 * p for p in pis]
    rules = ["R1", "S", "R2", "R3"]
    styles = {
        "R1": (C_BLUE, "o", "-"),
        "S":  (C_GREEN, "s", "-"),
        "R2": (C_PURPLE, "^", "--"),
        "R3": (C_ORANGE, "D", ":"),
    }

    # Aggregate across all 9 dataset x detector combinations at M = 20
    keys_m20 = [k for k in w11["results"] if k.endswith("|M20")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 1.98))

    for r in rules:
        col, mk, ls = styles[r]
        dfar_m = [np.mean([w11["results"][k][r]["by_pi"][str(p)]["dFAR"] for k in keys_m20]) for p in pis]
        drec_m = [np.mean([w11["results"][k][r]["by_pi"][str(p)]["dRecall"] for k in keys_m20]) for p in pis]
        dfar_lo = [np.min([w11["results"][k][r]["by_pi"][str(p)]["dFAR"] for k in keys_m20]) for p in pis]
        dfar_hi = [np.max([w11["results"][k][r]["by_pi"][str(p)]["dFAR"] for k in keys_m20]) for p in pis]
        drec_lo = [np.min([w11["results"][k][r]["by_pi"][str(p)]["dRecall"] for k in keys_m20]) for p in pis]
        drec_hi = [np.max([w11["results"][k][r]["by_pi"][str(p)]["dRecall"] for k in keys_m20]) for p in pis]

        disp = "$\\Phi$" if r == "S" else f"$\\mathrm{{{r}}}$"
        ax1.plot(pi_pct, dfar_m, color=col, marker=mk, ls=ls, lw=1.7, ms=5, label=disp)
        ax1.fill_between(pi_pct, dfar_lo, dfar_hi, color=col, alpha=0.10)
        ax2.plot(pi_pct, drec_m, color=col, marker=mk, ls=ls, lw=1.7, ms=5, label=disp)
        ax2.fill_between(pi_pct, drec_lo, drec_hi, color=col, alpha=0.10)

    ax1.axhspan(-2.0, 2.0, color=C_GREEN, alpha=0.08)
    ax1.axhline(-2.0, color=C_DARK, lw=0.8, ls=":")
    ax1.axhline(0.0, color=C_DARK, lw=0.8)
    ax1.set_xlabel("Defect contamination rate in field sample $\\pi$ (%)")
    ax1.set_ylabel("$\\Delta\\overline{\\mathrm{FAR}}$ vs. clean (pp)")
    ax1.set_title("(a) FAR Shift Under Contamination ($M_{\\mathrm{rec}}=20$)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)

    ax2.axhspan(-2.0, 2.0, color=C_GREEN, alpha=0.08)
    ax2.axhline(-2.0, color=C_DARK, lw=0.8, ls=":")
    ax2.axhline(0.0, color=C_DARK, lw=0.8)
    ax2.set_xlabel("Defect contamination rate in field sample $\\pi$ (%)")
    ax2.set_ylabel("$\\Delta\\overline{\\mathrm{Recall}}$ vs. clean (pp)")
    ax2.set_title("(b) Recall Cost Under Contamination ($M_{\\mathrm{rec}}=20$)")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92)

    fig.tight_layout()
    save(fig, "fig4_w11_contamination")


# ============================================================================
# FIG 5: G2 Re-Referencing Physical Limits (Q3) + Clipping & Effective Blur
# ============================================================================
def make_fig5():
    g2 = json.load(open(os.path.join(EXP, "g2_family", "g2_analysis.json")))["cells"]
    aud = json.load(open(os.path.join(EXP, "w5", "audit_m2_g2.json")))["g2_resolution_saturation"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.05), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel (a): Arm 2 (re-referenced) delta Recall across all 6 Q3 conditions (18 cells)
    conds = [
        ("VisA\ngain:0.6", "visa", "gain:0.6"),
        ("VisA\ngain:1.5", "visa", "gain:1.5"),
        ("VisA\nblur:2", "visa", "blur:2"),
        ("KSDD2\ngain:0.6", "ksdd2", "gain:0.6"),
        ("KSDD2\ngain:1.5", "ksdd2", "gain:1.5"),
        ("KSDD2\nblur:2", "ksdd2", "blur:2"),
    ]
    dets = [("gate", "Gate", C_BLUE), ("dinov3_hr", "DINOv3-HR", C_GREEN), ("anomalydino", "AnomalyDINO", C_ORANGE)]
    x = np.arange(len(conds))
    w = 0.25

    for idx_d, (dk, dlab, col) in enumerate(dets):
        vals = [g2[f"{ds}|{dk}|{p}|ref"]["d_recall_clean_R0"] for _, ds, p in conds]
        cis = [g2[f"{ds}|{dk}|{p}|ref"]["d_recall_clean_R0_ci"] for _, ds, p in conds]
        elo = [max(0.0, v - ci[0]) for v, ci in zip(vals, cis)]
        ehi = [max(0.0, ci[1] - v) for v, ci in zip(vals, cis)]
        ax1.bar(x + (idx_d - 1) * w, vals, width=w, color=col, label=dlab,
                yerr=[elo, ehi], capsize=2.0, error_kw=dict(ecolor=C_DARK, lw=0.75))

    ax1.axhline(-5.0, color=C_ORANGE, lw=1.0, ls="--", label="Recovery limit ($-5$ pp)")
    ax1.axhline(0.0, color=C_DARK, lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([c[0] for c in conds], fontsize=7.2)
    ax1.set_ylabel("Re-referenced $\\Delta$Recall\nvs. clean (pp)")
    ax1.set_ylim(-15.5, 5.5)
    ax1.set_title("(a) Re-Referencing Recall (95% CI)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.7)

    # Panel (b): Measured physical mechanisms (Saturation = 255 & Effective blur sigma @448px)
    dss = ["visa", "mvtec", "ksdd2"]
    dslabs = ["VisA\n(1070×1404)", "MVTec AD\n(1024×1024)", "KSDD2\n(638×229)"]
    xb = np.arange(len(dss))
    wb = 0.28

    sat_g15 = [aud[d]["sat_255_pct"]["gain_1.5"] for d in dss]
    sat_gam = [aud[d]["sat_255_pct"]["gamma_0.7"] for d in dss]
    ax2.bar(xb - wb / 2, sat_g15, width=wb, color=C_ORANGE, label="Sat. ($=255$) gain:1.5")
    ax2.bar(xb + wb / 2, sat_gam, width=wb, color=C_SKY, label="Sat. ($=255$) gamma:0.7")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(dslabs, fontsize=7.2)
    ax2.set_ylabel("Saturated pixels\n$= 255$ (%)")
    ax2.set_ylim(0, 36)
    ax2.set_yticks([0, 10, 20, 30])

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    eff_sig = [aud[d]["effective_sigma"]["448"]["sigma2_eff"] for d in dss]
    ax2_r.plot(xb, eff_sig, color=C_DARK, marker="D", lw=1.6, ms=5.5, label="Eff. $\\sigma$ (blur:2 @448)")
    ax2_r.set_ylabel("Effective blur $\\sigma$\nat 448 px (px)", color=C_DARK)
    ax2_r.set_ylim(0, 3.5)
    for i, sv in enumerate(eff_sig):
        ax2_r.annotate(f"{sv:.2f} px", (xb[i], sv), xytext=(0, 7), textcoords="offset points",
                       ha="center", fontsize=7.2, fontweight="bold", color=C_DARK)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.94, fontsize=6.7)
    ax2.set_title("(b) Clipping & Effective Blur Scale")

    fig.tight_layout()
    save(fig, "fig5_g2_physical_limits")


# ============================================================================
# FIG 6: Post-Verification Phase I/II Stability Monitoring (W8)
# ============================================================================
def make_fig6():
    w8 = json.load(open(os.path.join(EXP, "w8", "w8_monitoring.json")))
    ext_b = json.load(open(os.path.join(EXP, "w5", "extra_experiments.json")))["exp_b"]
    prim = w8["settings"]["primary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 1.98))

    # Panel (a): Share of installations with ANOS0 < 2500 images (D0, Phase I 3-sigma p-chart, Phase I plug-in Binom, D2)
    dss = ["visa", "ksdd2", "mvtec", "mvtec_ad2"]
    dlabs = ["VisA", "KSDD2", "MVTec AD", "MVTec AD 2"]
    x = np.arange(len(dss))
    w = 0.20

    pc = dj_json("pchart_6n.json")             # 6n: VisA/KSDD2/MVTec AD with disjoint Gate; MVTec AD 2 from exp_b
    mt = dj_json("matched_anos0_6p_sorted.json")      # 6p: all charts at matched median ANOS0 (preferred when present)
    aq = dj_json("accepted_monitoring_6q.json")   # 6q: accepted stations, charts retuned (analysis A); required
    if aq is None:
        raise FileNotFoundError("gate_dj_stage34/accepted_monitoring_6q.json (6q) is required for Fig. 6a")
    def ic(d, m):
        if aq:
            return aq["datasets"][d]["A"][m]["short_pct"]
        if mt:
            return mt["datasets"][d]["charts"][m]["short_pct"]
        if pc and d in pc["DJ"]:
            return pc["DJ"][d]["pooled"][m]["short_pct"]
        return ext_b[d]["in_control"][m]["short_pct"]
    s_d0 = [ic(d, "D0") for d in dss]
    s_3s = [ic(d, "D_3sig") for d in dss]
    s_pl = [ic(d, "D_plug") for d in dss]
    s_d2 = [ic(d, "D2") for d in dss]

    ax1.bar(x - 1.5 * w, s_d0, width=w, color=C_ORANGE, label="D0 (Lab-only)")
    ax1.bar(x - 0.5 * w, s_3s, width=w, color=C_AMBER, label="Phase I $k\\sigma$ $p$-chart")
    ax1.bar(x + 0.5 * w, s_pl, width=w, color=C_SKY, label="Phase I plug-in Binom.")
    ax1.bar(x + 1.5 * w, s_d2, width=w, color=C_GREEN, label="D2 (Phase I/II Beta-Binom.)")
    for i, val in enumerate(s_d2):
        ax1.text(x[i] + 1.5 * w, val + 0.8, f"{val:.1f}%", ha="center", va="bottom",
                 fontsize=6.6, fontweight="bold", color=C_GREEN)

    ax1.set_xticks(x)
    ax1.set_xticklabels(dlabs, fontsize=7.6)
    ax1.set_ylabel("Stations with\n$\\mathrm{ANOS}_0 < 2500$ (%)")
    ax1.set_ylim(0, 80 if mt else 48)
    ax1.set_yticks([0, 20, 40, 60] if mt else [0, 10, 20, 30, 40])
    ax1.set_title("(a) Accepted Stations: Short Runs")
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.92, fontsize=6.2, columnspacing=0.8)

    # Panel (b): ANOS1 comparison D0 vs D2 across all 41 shift groups (|df| >= 5 pp), capped at 1e5 for display
    CAP = 1e5
    ds_col = {"visa": C_BLUE, "ksdd2": C_GREEN, "mvtec": C_ORANGE, "mvtec_ad2": C_PURPLE}
    n_tot, n_cap = 0, 0
    sp = dj_json("w8_split.json")             # 6m: per-detector W8 with disjoint Gate (VisA, KSDD2, MVTec AD)
    def groups(d):
        if mt:
            return [{"mean_df_pp": g["mean_df_pp"], "median_ARL1_D0": g["D0"], "median_ARL1_D2": g["D2"]}
                    for g in mt["datasets"][d]["groups"]]
        if sp and d in sp["DJ"]:
            p = sp["DJ"][d]["primary"]
            return list(p["gate"]["groups"].values()) + list(p["others"]["groups"].values())
        return list(prim[d].get("groups", {}).values())
    n_fast = 0
    for d, dlab in zip(dss, dlabs):
        xs_d, ys_d = [], []
        for g in groups(d):
            if abs(g["mean_df_pp"]) >= 5.0:
                n_tot += 1
                v0, v2 = g["median_ARL1_D0"], g["median_ARL1_D2"]
                n_fast += int(v2 <= v0)
                if v0 > CAP or v2 > CAP:
                    n_cap += 1
                xs_d.append(min(v0, CAP))
                ys_d.append(min(v2, CAP))
        if xs_d:
            ax2.scatter(xs_d, ys_d, color=ds_col[d], s=30, alpha=0.85, edgecolor="white", lw=0.4, label=dlab)

    lo, hi = 40.0, 1.6e5
    ax2.plot([lo, CAP], [lo, CAP], color=C_DARK, lw=1.0, ls="--", label="$\\mathrm{ANOS}_1(\\mathrm{D2}) = \\mathrm{ANOS}_1(\\mathrm{D0})$")
    ax2.axvline(CAP, color=C_GRAY, lw=0.8, ls=":")
    ax2.axhline(CAP, color=C_GRAY, lw=0.8, ls=":")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(lo, hi)
    ax2.set_ylim(lo, hi)
    ax2.set_xticks([1e2, 1e3, 1e4, 1e5])
    ax2.set_xticklabels(["$10^2$", "$10^3$", "$10^4$", "$\\geq 10^5$"])
    ax2.set_yticks([1e2, 1e3, 1e4, 1e5])
    ax2.set_yticklabels(["$10^2$", "$10^3$", "$10^4$", "$\\geq 10^5$"])
    ax2.set_xlabel("Lab-only D0 median $\\mathrm{ANOS}_1$ (images)")
    ax2.set_ylabel("Phase I/II D2\nmedian $\\mathrm{ANOS}_1$")
    ax2.set_title(f"(b) Detection Speed ({n_tot} groups, {100 * n_fast / n_tot:.0f}% D2 $\\leq$ D0)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.2)

    fig.tight_layout()
    save(fig, "fig6_w8_monitoring_arl")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("ALL 6 FIGURES GENERATED ->", OUT)
