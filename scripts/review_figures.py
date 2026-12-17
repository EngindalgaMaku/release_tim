"""Draw all six Measurement figures at the final single-column width, in PDF points."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "measurement"
DATA = ROOT / "results"
DJ = "gate_dj_stage34/"
WIDTH = 466
INK, GRAY, RULE = "#182C3C", "#455D71", "#D0DBE1"
BLUE, GREEN, ORANGE, PURPLE = "#0072B2", "#008267", "#C6540B", "#A24D8B"
AMBER, SKY = "#E9A621", "#54B3E1"
DETS = ["gate", "dinov3_hr", "anomalydino", "padim", "patchcore"]
LABELS = ["Hybrid\nGate", "DINOv3\nHR", "Anomaly\nDINO", "PaDiM", "PatchCore"]
DATASETS = {"visa": ("VisA", BLUE), "ksdd2": ("KSDD2", GREEN),
            "mvtec": ("MVTec AD", ORANGE), "mvtec_ad2": ("MVTec AD 2", PURPLE)}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRAY,
    "axes.linewidth": .65, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "axes.labelsize": 8, "axes.labelpad": 4,
    "xtick.labelsize": 7.25, "ytick.labelsize": 7.25,
    "legend.fontsize": 7.6, "legend.frameon": False, "legend.borderpad": 0,
    "legend.columnspacing": 1.45, "legend.handlelength": 1.55,
    "legend.handletextpad": .5, "legend.labelspacing": .65,
    "grid.color": RULE, "grid.linewidth": .55, "grid.linestyle": (0, (3, 2)),
    "lines.linewidth": 1.45, "lines.markersize": 4.6,
    "savefig.bbox": None,
})
for axis in ("xtick", "ytick"):
    plt.rcParams.update({f"{axis}.color": INK, f"{axis}.major.width": .65,
                         f"{axis}.major.size": 2.6, f"{axis}.major.pad": 3})


def read(name):
    return json.loads((DATA / (name + ".json")).read_text(encoding="utf-8"))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print(name)


def panels(titles, height=182, bottom=52, spans=((38, 228), (270, 460))):
    """Position axes independently of the legend and tick label widths."""
    fig = plt.figure(figsize=(WIDTH / 72, height / 72))
    for title, (left, right) in zip(titles, spans):
        ax = fig.add_axes([left/WIDTH, bottom/height, (right-left)/WIDTH,
                           (height-bottom-24)/height])
        ax.grid(axis="y")
        fig.text((left+right)/2/WIDTH, 1-10/height, title,
                 fontsize=9, weight="bold", ha="center", va="center")
    return fig, *fig.axes


def key(fig, items, center, y=11, **kwargs):
    """A legend row in a dedicated strip, outside both data rectangles."""
    fig.legend(items, [h.get_label() for h in items], loc="center",
               bbox_to_anchor=(center/WIDTH, y/(fig.get_figheight()*72)),
               ncol=len(items), borderaxespad=0, **kwargs)


def make_fig1():
    fig = plt.figure(figsize=(WIDTH/72, 150/72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(0, 150))
    ax.set_axis_off()
    stages = [
        (BLUE, "Lab calibration", [
            "50 normal images", r"Threshold $\hat{\tau}=S_{(r)}$",
            r"FAR $\sim$ Beta(5, 46)", "95% range 3.3–19.2%", "Tolerance-bound rank"]),
        (GREEN, "Field verification", [
            r"$M_{\mathrm{ver}}$ normal parts", r"Accept when $K\leq K_A$",
            r"Score shift $\eta$ vs. FAR", "Verify recall with", "known defects"]),
        (ORANGE, "Recalibration", [
            r"R1–R3, $\Phi$ ($M_{\mathrm{rec}}$ = 4–20)", "Within limit (1 defect)",
            r"R1 16/18, $\Phi$ 6/18", "Check recall, clipping", "and blur under shift"]),
        (PURPLE, "Monitoring", [
            "Phase I baseline", r"$n_{\mathrm{I}}=500$, $W=50$",
            "D2 limits after retuning", "Short runs in 13–19%", "of accepted stations"]),
    ]
    for j, (color, title, body) in enumerate(stages):
        x = 5 + j*117
        ax.add_patch(Rectangle((x, 37), 105, 107, facecolor="#F3F7F9", edgecolor="none"))
        ax.plot([x, x+105], [144, 144], lw=2, color=color, solid_capstyle="butt")
        ax.text(x+6, 132, f"STAGE {j+1}", color=color, fontsize=7.3, weight="bold", va="center")
        ax.text(x+6, 119, title, weight="bold", fontsize=8.6, va="center")
        for i, line in enumerate(body):
            ax.text(x+6, 101-13.4*i, line, va="center", fontsize=7.6)
        if j:
            ax.annotate("", (x-1, 90), (x-11, 90),
                        arrowprops=dict(arrowstyle="-|>", lw=1.1, color=GRAY, shrinkA=0, shrinkB=0))
    ax.plot([408.5, 408.5, 57.5], [37, 28, 28], color=GRAY, lw=.85, ls="--")
    ax.annotate("", (57.5, 37), (57.5, 27),
                arrowprops=dict(arrowstyle="-|>", lw=1, color=GRAY, shrinkB=0))
    ax.text(WIDTH/2, 13, r"$\Phi$ alarm ($p_{\mathrm{MW}}<0.05$, $\hat{\eta}\geq1$) or Phase II alarm → Inspect optics and bank. Reverify any new threshold.",
            va="center", ha="center", fontsize=7.6)
    save(fig, "fig1_lifecycle")


def make_fig2():
    pc = read("transfer_bias_e24/e24_g3")["e24"]["mvtec|patchcore"]
    ad = read("transfer_bias_e24/e24_mvtec")["detectors"]["anomalydino"]
    w5 = read("w5/w5_numbers")["part2_installations"]
    fig, a, b = panels(["(a) MVTec AD by category", "(b) Mean excess by dataset"],
                       height=193, bottom=54, spans=((39, 230), (272, 460)))
    labels = {"PatchCore": {"leather": (1.52, 45), "wood": (.97, 41), "carpet": (.49, 24)},
              "AnomalyDINO": {"grid": (1.15, 50), "wood": (.48, 42), "leather": (1.49, 24)}}
    dots = []
    for det, name, color, marker in [(pc, "PatchCore", BLUE, "o"), (ad, "AnomalyDINO", ORANGE, "s")]:
        cats = det["describe"]["per_category"]
        x, y = zip(*[(v["delta_sd"], v["excess_pp"]) for v in cats.values()])
        rho = spearmanr(x, y).statistic
        dots.append(a.scatter(x, y, color=color, marker=marker, s=26, alpha=.9,
                              edgecolor="white", lw=.4, label=rf"{name} ($\rho={rho:.2f}$)", zorder=3))
        for cat in sorted(cats, key=lambda k: -cats[k]["excess_pp"])[:3]:
            xy = (cats[cat]["delta_sd"], cats[cat]["excess_pp"])
            a.annotate(cat, xy, xytext=labels[name][cat], ha="center", va="center",
                       color=color, fontsize=7.25, weight="bold",
                       arrowprops=dict(arrowstyle="-", color=GRAY, lw=.6, shrinkA=1, shrinkB=3))
    a.set(xlim=(-.5, 1.78), ylim=(-13, 55), yticks=range(-10, 51, 10),
          xlabel=r"Median score shift $\eta$ (calibration SD)", ylabel="FAR excess above 9.80% (pp)")
    a.axhline(0, color=GRAY, ls=":", lw=.8)
    a.axvline(0, color=GRAY, ls=":", lw=.8)
    key(fig, dots, 132, columnspacing=1.1, handlelength=1)
    bars = []
    x = np.arange(5)
    for j, ds in enumerate(["mvtec", "visa", "ksdd2"]):
        name, color = DATASETS[ds]
        excess = [w5[f"{ds}|{d}"]["R0"]["mean"] - (300/31 if d=="gate_dj" else 500/51)
                  for d in ["gate_dj", *DETS[1:]]]
        bars.append(b.bar(x + (j-1)*.26, excess, .26, color=color, label=name))
    b.axhline(0, color=GRAY, lw=.8)
    b.set(ylim=(-3, 9), ylabel="Mean FAR excess (pp)", xlim=(-.52, 4.55))
    b.set_xticks(x, [LABELS[0]+"*", *LABELS[1:]])
    key(fig, bars, 364)
    save(fig, "fig2_mvtec_transfer_bias")


def make_fig3():
    results = read("w4/w4_baselines")["results"]
    results.update(read(DJ+"w4__w4_baselines")["results"])  # disjoint Gate calibration
    oracle = read("w5/extra_experiments")["exp_a"]["ad2_wcp"]
    fig, a, b = panels([r"(a) Clean MVTec AD ($M_{\mathrm{rec}}=10$)",
                        r"(b) MVTec AD 2 shifts ($M_{\mathrm{rec}}=6$)"], height=173, bottom=49)
    shifts = ["shift_1", "shift_2", "shift_3", "overexposed", "underexposed"]
    methods = [("S", GREEN, r"Selector $\Phi$"), ("WCP", SKY, "Fixed-threshold WCP"),
               ("PAC", AMBER, "PAC (Deng)")]
    x = np.arange(5)
    bars = []
    for j, (method, color, name) in enumerate(methods):
        clean = [results[f"mvtec|clean|{d}|M10"][method]["recall"] for d in DETS]
        bars.append(a.bar(x + (j-1)*.26, clean, .26, color=color, label=name))
        if method != "PAC":
            shifted = [results[f"mvtec_ad2_val|shift:{s}|anomalydino|M6"][method]["recall"]
                       for s in shifts]
            b.bar(x + (j-.5)*.34, shifted, .34, color=color)
    ref = [oracle[f"mvtec_ad2|{s}|anomalydino|M6"]["oracle_rec"] for s in shifts]
    b.hlines(ref, x-.38, x+.38, color=INK, ls="--", lw=1.05)
    dots = b.scatter(x, ref, color=INK, marker="D", s=24, zorder=4, label="Oracle at empirical P90 (post hoc)")
    a.set_xticks(x, LABELS)
    b.set_xticks(x, ["shift_1", "shift_2", "shift_3", "Over-\nexposed", "Under-\nexposed"])
    a.set(ylim=(0, 105), yticks=range(0, 101, 25))
    b.set(ylim=(0, 41), yticks=range(0, 41, 10))
    for ax in (a, b):
        ax.set(xlim=(-.54, 4.57), ylabel="Defect recall (%)")
    key(fig, [*bars, dots], WIDTH/2, 11, columnspacing=1.75)
    save(fig, "fig3_w4_baselines")


def make_fig4():
    raw = read("w11_contamination/w11_contamination")
    results = raw["results"]
    results.update(read(DJ+"w11__w11_contamination")["results"])
    cases = [v for k, v in results.items() if k.endswith("|M20")]
    assert len(cases) == 9
    pi = np.array(raw["pis"], dtype=float)
    fig, a, b = panels([r"(a) FAR change ($M_{\mathrm{rec}}=20$)",
                        r"(b) Recall change ($M_{\mathrm{rec}}=20$)"], height=173, bottom=53)
    for ax, metric, label in [(a, "dFAR", "FAR"), (b, "dRecall", "recall")]:
        ax.axhspan(-2, 2, color=GREEN, alpha=.07)
        ax.axhline(-2, color=GRAY, lw=.85, ls=":")
        ax.axhline(0, color=GRAY, lw=.8)
        for rule, color, marker, line in [("R1", BLUE, "o", "-"), ("S", GREEN, "s", "-"),
                                          ("R2", PURPLE, "^", "--"), ("R3", ORANGE, "D", ":")]:
            values = np.array([[v[rule]["by_pi"][str(p)][metric] for v in cases] for p in pi])
            ax.fill_between(100*pi, values.min(1), values.max(1), color=color, alpha=.1)
            ax.plot(100*pi, values.mean(1), color=color, marker=marker, ls=line,
                    label=(r"Selector $\Phi$" if rule == "S" else rule))
        ax.set(xlabel=r"Defective items in field sample $\pi$ (%)",
               ylabel=f"Δ mean {label} (pp)", xticks=range(0, 11, 2))
    key(fig, a.get_legend_handles_labels()[0], WIDTH/2, handlelength=2.6, columnspacing=2.7)
    save(fig, "fig4_w11_contamination")


def make_fig5():
    cells = read("g2_family/g2_analysis")["cells"]
    audit = read("w5/audit_m2_g2")["g2_resolution_saturation"]
    fig, a, b = panels(["(a) Recall after re-referencing (95% CI)", "(b) Clipping and effective blur"],
                       height=202, bottom=65, spans=((37, 241), (283, 427)))
    conditions = [(ds, p) for ds in ("visa", "ksdd2") for p in ("gain:0.6", "gain:1.5", "blur:2")]
    x = np.arange(6)
    bars = []
    for i, (det, name, color) in enumerate(zip(DETS[:3], ["Gate", "DINOv3-HR", "AnomalyDINO"],
                                             [BLUE, GREEN, ORANGE])):
        rows = [cells[f"{ds}|{det}|{p}|ref"] for ds, p in conditions]
        vals = np.array([v["d_recall_clean_R0"] for v in rows])
        lo, hi = np.array([v["d_recall_clean_R0_ci"] for v in rows]).T
        bars.append(a.bar(x+(i-1)*.25, vals, .25, color=color, label=name,
                          yerr=np.maximum(0, [vals-lo, hi-vals]), capsize=1.8,
                          error_kw=dict(ecolor=INK, lw=.85, capthick=.85)))
    limit = a.axhline(-5, color=PURPLE, lw=1.15, ls="--", label="Recovery limit (−5 pp)")
    a.axvline(2.5, color=RULE, lw=.8)
    a.axhline(0, color=GRAY, lw=.8)
    a.set(ylabel="Recall change vs. clean (pp)", ylim=(-15.5, 5.5), xlim=(-.55, 5.55))
    a.set_xticks(x, ["Gain 0.6", "Gain 1.5", "Blur 2"]*2)
    for pos, name in [(.25, "VisA"), (.75, "KSDD2")]:
        a.annotate(name, (pos, 0), xycoords="axes fraction", xytext=(0, -21),
                   textcoords="offset points", ha="center", va="center", fontsize=7.5, weight="bold")
    key(fig, bars, 135, 26)
    key(fig, [limit], 135, 11, handlelength=2.5)
    datasets = ["visa", "mvtec", "ksdd2"]
    x = np.arange(3)
    sat = []
    for j, (setting, name, color) in enumerate([("gain_1.5", "Gain 1.5", ORANGE),
                                               ("gamma_0.7", "Gamma 0.7", SKY)]):
        vals = [audit[ds]["sat_255_pct"][setting] for ds in datasets]
        sat.append(b.bar(x+(j-.5)*.29, vals, .29, color=color, label=name))
    b.set_xticks(x, ["VisA\n1070×1404", "MVTec AD\n1024×1024", "KSDD2\n638×229"])
    b.set(ylabel="Pixels at 255 (%)", ylim=(0, 25), yticks=range(0, 26, 5))
    c = b.twinx()
    c.spines["right"].set_visible(True)
    sigma = [audit[ds]["effective_sigma"]["448"]["sigma2_eff"] for ds in datasets]
    line, = c.plot(x, sigma, color=INK, marker="D", label=r"Effective $\sigma$ (blur 2, 448 px)")
    c.set(ylim=(0, 3), ylabel=r"Effective $\sigma$ (px)", yticks=[0, 1, 2, 3])
    for i, v in enumerate(sigma):
        c.annotate(f"{v:.2f}", (i, v), xytext=[(12, 8), (16, -1), (0, 8)][i], textcoords="offset points",
                   ha="center", fontsize=7.35, weight="bold")
    key(fig, sat, 354, 26)
    key(fig, [line], 354, 11)
    save(fig, "fig5_g2_physical_limits")


def make_fig6():
    accepted = read(DJ+"accepted_monitoring_6q")["datasets"]
    matched = read(DJ+"matched_anos0_6p_sorted")["datasets"]
    groups = [(ds, g) for ds in DATASETS for g in matched[ds]["groups"] if abs(g["mean_df_pp"]) >= 5]
    assert len(groups) == 40
    fast = sum(g["D2"] <= g["D0"] for _, g in groups)
    fig, a, b = panels(["(a) Short runs at accepted stations",
                        rf"(b) Detection speed ({fast/len(groups):.0%} D2 $\leq$ D0)"],
                       height=213, bottom=74, spans=((44, 235), (285, 452)))
    bars = []
    x = np.arange(4)
    for j, (chart, name, color) in enumerate([
        ("D0", "D0 laboratory", ORANGE), ("D_3sig", r"Phase I $k\sigma$ chart", AMBER),
        ("D_plug", "Phase I plug-in binomial", SKY), ("D2", "D2 Beta-binomial", GREEN)
    ]):
        values = [accepted[ds]["A"][chart]["short_pct"] for ds in DATASETS]
        bars.append(a.bar(x+(j-1.5)*.2, values, .2, color=color, label=name))
        if chart == "D2":
            for i, v in enumerate(values):
                a.annotate(f"D2 {v:.1f}%", (i, 0), xycoords=("data", "axes fraction"),
                           xytext=(0, -21), textcoords="offset points", ha="center",
                           va="center", fontsize=7.25, color=GREEN, weight="bold")
    a.set_xticks(x, ["VisA", "KSDD2", "MVTec AD", "MVTec AD 2"])
    a.set(xlim=(-.50, 3.57), ylim=(0, 50), ylabel="Stations with\n"+r"$\mathrm{ANOS}_0 < 2500$ (%)")
    key(fig, bars[:2], 134, 28)
    key(fig, bars[2:], 134, 12)
    cap, low, high = 1e5, 34, 2.6e5
    dots = []
    for (ds, (label, color)), marker in zip(DATASETS.items(), ["o", "s", "^", "D"]):
        xy = [(min(g["D0"], cap), min(g["D2"], cap)) for d, g in groups if d == ds]
        dots.append(b.scatter(*zip(*xy), color=color, marker=marker, s=24, alpha=.85,
                              edgecolor="white", lw=.45, label=label, zorder=3))
    equality, = b.plot([low, cap], [low, cap], color=INK, lw=1, ls="--", label="Equal speed")
    b.axvline(cap, color=GRAY, lw=.75, ls=":")
    b.axhline(cap, color=GRAY, lw=.75, ls=":")
    b.set(xscale="log", yscale="log", xlim=(low, high), ylim=(low, high),
          xlabel=r"D0 median $\mathrm{ANOS}_1$ (images)", ylabel=r"D2 median $\mathrm{ANOS}_1$ (images)")
    for ticks in (b.set_xticks, b.set_yticks):
        ticks([1e2, 1e3, 1e4, 1e5], [r"$10^2$", r"$10^3$", r"$10^4$", r"$\geq 10^5$"])
    b.grid(axis="x")
    b.minorticks_off()
    key(fig, dots, 364, 28, handlelength=.85, columnspacing=1.1)
    key(fig, [equality], 364, 12, handlelength=2.5)
    save(fig, "fig6_w8_monitoring_arl")


if __name__ == "__main__":
    for draw in (make_fig1, make_fig2, make_fig3, make_fig4, make_fig5, make_fig6):
        draw()
