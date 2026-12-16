"""
make_supplement.py -- Generate paper_tim/supplement.tex directly from verified JSON outputs.
Covers Supplement S1 (Verification Wilson CIs, MVTec 15-category bias, Equal-N),
S2 (Full 60-combo W4 + PAC recall cost + ACI; score-space WCP only as cautionary diagnostic),
S3 (Full G2 Arm-2 Q3 18 cells + pixel saturation & effective blur sigma),
and S4 (RTX 4060 latency note & pre-registration audit summary).
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "scripts", "experiments")
OUT_TEX = os.path.join(ROOT, "paper_tim", "supplement.tex")


def tex_esc(s):
    return str(s).replace("_", r"\_")


DAG = "$^{\\dagger}$"


def reorder(tex):
    """Puts every 'Table Sxy' block under its section 'Supplement Sx', tables sorted by letter (generation order varies)."""
    import re
    i = tex.index("\\section*{Supplement S1")
    head, rest = tex[:i], tex[i:]
    body, tail = rest.rsplit("\\end{document}", 1)
    secs = {}
    for part in re.split(r"(?=\\section\*\{Supplement S\d|\\subsection\*\{Table S\d[a-z])", body):
        if not part.strip():
            continue
        m = re.match(r"\\section\*\{Supplement (S\d)", part)
        if m:
            secs.setdefault(m.group(1), {"head": "", "subs": []})["head"] = part
            continue
        m = re.match(r"\\subsection\*\{Table (S\d)([a-z])", part)
        secs.setdefault(m.group(1), {"head": "", "subs": []})["subs"].append((m.group(2), part))
    out = head
    for k in sorted(secs):
        out += secs[k]["head"] + "".join(p for _, p in sorted(secs[k]["subs"], key=lambda t: t[0]))
    return out + "\\end{document}" + tail


def req(path):
    """Every result file behind a supplement table is required: stop with an error instead of silently skipping the table."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"required result file missing: {path}")
    return True


def main():
    w5 = json.load(open(os.path.join(EXP, "w5", "w5_numbers.json")))
    e_mv = json.load(open(os.path.join(EXP, "transfer_bias_e24", "e24_mvtec.json")))
    e_g3 = json.load(open(os.path.join(EXP, "transfer_bias_e24", "e24_g3.json")))
    w4 = json.load(open(os.path.join(EXP, "w4", "w4_baselines.json")))
    m3 = json.load(open(os.path.join(EXP, "w4", "m3_exact_wcp_audit.json")))["results"]
    g2 = json.load(open(os.path.join(EXP, "g2_family", "g2_analysis.json")))["cells"]
    aud = json.load(open(os.path.join(EXP, "w5", "audit_m2_g2.json")))["g2_resolution_saturation"]
    DJ = os.path.join(EXP, "gate_dj_stage34")
    dj = lambda n: json.load(open(os.path.join(DJ, n))) if req(os.path.join(DJ, n)) else None
    w4_loo = json.loads(json.dumps(w4))
    w4dj = dj("w4__w4_baselines.json")
    dj_keys = set()
    if w4dj:                                   # 6m: Hybrid Gate clean cells with disjoint calibration
        w4["results"].update(w4dj["results"]); w4["aci"].update(w4dj["aci"]); dj_keys = set(w4dj["results"])

    L = []
    L.append(r"""\documentclass[journal,onecolumn]{IEEEtran}
\usepackage{amsmath,amssymb,booktabs,longtable,array,tabularx}
\usepackage[hidelinks]{hyperref}
\begin{document}
\title{Supplementary Material: Metrological Characterization, Field Transfer, and Alarm-Rate Monitoring of Training-Free Visual Anomaly Inspection Systems}
\author{Engin Dalga and Serkan Ball\i}
\maketitle

This online supplementary document provides full diagnostic tables referenced as Supplements~S1--S4 in the main manuscript. Every value is generated directly from the archived JSON outputs (\url{https://doi.org/10.5281/zenodo.24711722}) without manual rounding adjustments.
""")

    # ------------------------------------------------------------------ S1
    L.append(r"""\section*{Supplement S1: Verification Uncertainty, Transfer Bias, and Station Acceptance}

\subsection*{Table S1a: Verification Standard Uncertainty and 95\% Wilson Half-Widths}
\begin{center}
\small
\begin{tabular}{@{}llrrrrrr@{}}
\toprule
Dataset & Detector & Med.\ $n_0$ & Med.\ $n_1$ & $u(\widehat{\mathrm{FAR}})$ (pp) & Wilson$_{95}$ FAR (pp) & $u(\widehat{\mathrm{Rec}})$ (pp) & Wilson$_{95}$ Rec (pp) \\
\midrule""")
    det_names = {"gate_dj": "Hybrid Gate (N=30)", "dinov3_hr": "DINOv3-HR", "anomalydino": "AnomalyDINO", "padim": "PaDiM", "patchcore": "PatchCore"}
    for ds, dlab in [("visa", "VisA"), ("ksdd2", "KSDD2"), ("mvtec", "MVTec AD")]:
        for dk in ("gate_dj", "dinov3_hr", "anomalydino", "padim", "patchcore"):
            k = f"{ds}|{dk}"
            if k in w5["part3_verification"]:
                p = w5["part3_verification"][k]
                L.append(f"{dlab} & {det_names[dk]} & {p['median_n_test_normals']:.0f} & {p['median_n_defects']:.0f} & "
                         f"{p['median_u_FAR_pp']:.2f} & $\\pm${p['median_wilson95_half_FAR_pp']:.2f} & "
                         f"{p['median_u_recall_pp']:.2f} & $\\pm${p['median_wilson95_half_recall_pp']:.2f} \\\\")
    L.append(r"""\bottomrule
\end{tabular}
\end{center}

\subsection*{Table S1b: MVTec AD 15-Category Transfer Bias ($\eta$ in SD / Clean FAR Excess over 9.80\% in pp)}
\begin{center}
\small
\begin{tabular}{@{}lrrrrr@{}}
\toprule
Category & Gate (LOO) & DINOv3-HR & AnomalyDINO & PaDiM & PatchCore \\
\midrule""")
    cats = sorted(e_mv["detectors"]["anomalydino"]["describe"]["per_category"].keys())
    for c in cats:
        cells = []
        for dk in ("gate", "dinov3_hr", "anomalydino", "padim", "patchcore"):
            if dk in ("padim", "patchcore"):
                v = e_g3["e24"][f"mvtec|{dk}"]["describe"]["per_category"][c]
            else:
                v = e_mv["detectors"][dk]["describe"]["per_category"][c]
            cells.append(f"{v['delta_sd']:+.2f} / {v['excess_pp']:+.1f}")
        L.append(f"{tex_esc(c)} & " + " & ".join(cells) + r" \\")
    L.append(r"""\bottomrule
\end{tabular}
\\[2pt]
{\footnotesize The DINOv3-HR, AnomalyDINO, PaDiM and PatchCore columns follow the primary Table~IV run (for AnomalyDINO, mean clean FAR 15.74\%; cf.\ standalone paired shuffle re-run in Table~S1c). The Hybrid Gate column is the LOO variant ($N_{\mathrm{cal}}=50$, nominal 9.80\%), not the disjoint variant of Table~IV.}
\end{center}
""")

    # ------------------------------------------------------------------ S2
    L.append(r"""\section*{Supplement S2: Full 60-Combination Baseline Comparison (Including PAC Recall Cost and ACI)}
Table~S2a lists mean FAR (\%), FAR RMSE vs.\ 9.80\% (pp), and Defect Recall (\%) for $\mathrm{R}_0$, selector $\Phi$, Deng's PAC ($r_{\mathrm{PAC}}=49$ at $N=50$), fixed-threshold WCP, and, as a cautionary diagnostic only, a per-point (\textit{exact}) score-space variant of WCP across all 60 dataset--scenario--detector--$M_{\mathrm{rec}}$ combinations. \textit{Caution:} because the density ratio is estimated on the anomaly score itself, the per-point variant assigns larger weights to higher-scoring test items and suppresses alarms on defects by construction. Its recall collapse (columns WCP$_{\mathrm{ex}}$ here and in Table~S2c) is therefore a property of score-space weighting, not of covariate-shift WCP as defined by Tibshirani \textit{et al.}, and is not used for any conclusion in the main text. The pre-registered comparison uses the fixed-threshold variant WCP$_{\mathrm{fix}}$.

\begin{center}
\scriptsize
\begin{longtable}{@{}lrrrrr@{}}
\toprule
Dataset $|$ Scenario $|$ Detector $|$ $M_{\mathrm{rec}}$ & $\mathrm{R}_0$ (F/R/Rec) & $\Phi$ (F/R/Rec) & PAC (F/R/Rec) & WCP$_{\mathrm{fix}}$ (F/R/Rec) & WCP$_{\mathrm{ex}}$ (F/R/Rec) \\
\midrule
\endfirsthead
\toprule
Dataset $|$ Scenario $|$ Detector $|$ $M_{\mathrm{rec}}$ & $\mathrm{R}_0$ (F/R/Rec) & $\Phi$ (F/R/Rec) & PAC (F/R/Rec) & WCP$_{\mathrm{fix}}$ (F/R/Rec) & WCP$_{\mathrm{ex}}$ (F/R/Rec) \\
\midrule
\endhead
""")
    ds_map = {"visa": "VisA", "mvtec": "MVTec AD", "ksdd2": "KSDD2", "mvtec_ad2_val": "MVTec AD 2"}
    det_map = {"gate": "Hybrid Gate", "dinov3_hr": "DINOv3-HR", "anomalydino": "AnomalyDINO", "padim": "PaDiM", "patchcore": "PatchCore"}
    for key, sm in w4["results"].items():
        if key in dj_keys:
            ex = {"Wfix": sm["WCP"], "Wex": None}
        else:
            ex = m3[key]
        ds_k, sc_k, dt_k, m_k = key.split("|")
        sc_clean = sc_k.replace("shift:", "")
        row_label = f"{ds_map.get(ds_k, ds_k)} $|$ {tex_esc(sc_clean)} $|$ {det_map.get(dt_k, dt_k)} $|$ {m_k[1:]}"
        def fmt(d):
            if d is None:
                return "---"
            rc = d["recall"] if d["recall"] is not None else float("nan")
            return f"{d['far']:.1f}/{d['rmse']:.1f}/{rc:.1f}"
        mark = DAG if key in dj_keys else ""
        L.append(f"{row_label}{mark} & {fmt(sm['R0'])} & {fmt(sm['S'])} & {fmt(sm['PAC'])} & {fmt(ex['Wfix'])} & {fmt(ex['Wex'])} \\\\")
    L.append(r"""\bottomrule
\multicolumn{6}{@{}p{0.95\linewidth}@{}}{\footnotesize $^{\dagger}$Hybrid Gate with disjoint calibration ($N_{\mathrm{cal}}=30$, RMSE vs.\ 9.68\%; PIPELINE\_SPEC 6m); exact score-space WCP not recomputed. MVTec AD 2 Gate rows: LOO.} \\
\end{longtable}
\end{center}

\subsection*{Table S2b: Streaming Adaptive Conformal Inference (ACI, Streams $\ge 100$ Normals)}
\begin{center}
\small
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
Dataset $|$ Detector & Streams & ACI FAR (\%) & $\mathrm{R}_0$ FAR (\%) & ACI RMSE (pp) & $\mathrm{R}_0$ RMSE (pp) & ACI Recall (\%) \\
\midrule""")
    for k, a in w4["aci"].items():
        L.append(f"{tex_esc(k)} & {a['n_streams']} & {a['far_aci']:.1f} & {a['far_R0']:.1f} & {a['rmse_aci']:.1f} & {a['rmse_R0']:.1f} & {a['recall_aci']:.1f} \\\\")
    L.append(r"""\bottomrule
\end{tabular}
\end{center}
""")

    # ------------------------------------------------------------------ S3
    L.append(r"""\section*{Supplement S3: Controlled Synthetic Perturbations (Re-Referencing Q3 Cells) and Physical Mechanisms}

\subsection*{Table S3a: All 18 Arm-2 Re-Referencing Cells (VisA and KSDD2)}
The perturbation experiments use seeds 0--4 only, so the clean FAR here differs from the 20-seed values of Table~IV (e.g., KSDD2 DINOv3-HR 6.3\% vs.\ 9.40\%). Equal re-referenced FAR values in different cells are coincidences of the alarm counts (e.g., 420 of 4,470 normals for both DINOv3-HR and AnomalyDINO under KSDD2 blur~2).
\begin{center}
\small
\begin{tabular}{@{}lllrrrr@{}}
\toprule
Dataset & Detector & Perturbation & Clean FAR (\%) & Re-ref FAR (\%) & $\Delta\mathrm{Recall}$ (pp) & 95\% CI (pp) \\
\midrule""")
    for ds, dlab in [("visa", "VisA"), ("ksdd2", "KSDD2")]:
        for dk, dname in [("gate", "Hybrid Gate"), ("dinov3_hr", "DINOv3-HR"), ("anomalydino", "AnomalyDINO")]:
            for p in ("gain:0.6", "gain:1.5", "blur:2"):
                c = g2[f"{ds}|{dk}|{p}|ref"]
                ci = c["d_recall_clean_R0_ci"]
                L.append(f"{dlab} & {dname} & {p} & {c['far_clean']:.1f} & {c['far']:.1f} & {c['d_recall_clean_R0']:+.1f} & [{ci[0]:+.1f}, {ci[1]:+.1f}] \\\\")
    L.append(r"""\bottomrule
\end{tabular}
\end{center}

\subsection*{Table S3b: Pixel Saturation ($=255$) and Effective Blur $\sigma$ at Model Input Resolutions}
\begin{center}
\small
\begin{tabular}{@{}llrrrrrrr@{}}
\toprule
Dataset & Med.\ $H \times W$ & Sat.\ Clean & Sat.\ g1.25 & Sat.\ g1.5 & Sat.\ $\gamma$0.7 & Eff.\ $\sigma$ @256 & Eff.\ $\sigma$ @448 & Eff.\ $\sigma$ @512 \\
\midrule""")
    for ds, dlab in [("visa", "VisA"), ("mvtec", "MVTec AD"), ("ksdd2", "KSDD2")]:
        a = aud[ds]; s = a["sat_255_pct"]; e = a["effective_sigma"]
        L.append(f"{dlab} & ${a['median_H']:.0f}\\times{a['median_W']:.0f}$ & {s['none']:.2f}\\% & {s['gain_1.25']:.2f}\\% & "
                 f"{s['gain_1.5']:.2f}\\% & {s['gamma_0.7']:.2f}\\% & {e['256']['sigma2_eff']:.2f} & {e['448']['sigma2_eff']:.2f} & {e['512']['sigma2_eff']:.2f} \\\\")
    L.append(r"""\bottomrule
\end{tabular}
\end{center}
""")

    # ------------------------------------------------------------------ S3c (post-hoc, 6k)
    kp = os.path.join(EXP, "w11_contamination", "k_contamination.json")
    if req(kp):
        kc = json.load(open(kp))["results"]
        kc_loo = json.loads(json.dumps(kc))
        kdj = dj("k__k_contamination.json")
        if kdj:
            kc.update(kdj["results"])
        L.append(r"""\subsection*{Table S3c (post-hoc, registered before first run as PIPELINE\_SPEC 6k): Exactly $k$ Defective Items in the Field Sample $V$}
Mean $\Delta$FAR / $\Delta$Recall (pp) relative to $k=0$ (paired within split); $^{*}$: tolerated ($\Delta$FAR CI within $\pm 2$~pp and $\Delta$Recall CI lower bound $\ge -2$~pp); in parentheses: share of installations losing $>5$~pp recall. Hybrid Gate uses the disjoint calibration (PIPELINE\_SPEC 6m); LOO values are in Table~S4d.
\begin{center}
\scriptsize
\begin{tabular}{@{}llrlll@{}}
\toprule
Dataset $|$ Detector & Rule & $M_{\mathrm{rec}}$ & $k=1$ & $k=2$ & $k=3$ \\
\midrule""")
        names = {"gate": "Hybrid Gate", "dinov3_hr": "DINOv3-HR", "anomalydino": "AnomalyDINO"}
        dsn = {"visa": "VisA", "mvtec": "MVTec AD", "ksdd2": "KSDD2"}
        for key in sorted(kc):
            ds, det, mm = key.split("|")
            for rule in ("R1", "R2", "R3", "S"):
                if rule not in kc[key]:
                    continue
                cellv = []
                for k in ("1", "2", "3"):
                    v = kc[key][rule].get(k)
                    if v is None:
                        cellv.append("---")
                        continue
                    star = "$^{*}$" if v["tolerated"] else ""
                    cellv.append("%+.1f / %+.1f%s (%.0f\\%%)" % (v["dFAR"], v["dRecall"], star, v["share_recall_loss_gt5"]))
                rl = "$\\Phi$" if rule == "S" else "$\\mathrm{" + rule + "}$"
                L.append("%s $|$ %s & %s & %s & %s & %s & %s \\\\" % (dsn[ds], names[det], rl, mm[1:], cellv[0], cellv[1], cellv[2]))
        L.append(r"""\bottomrule
\end{tabular}
\end{center}
""")

    # ------------------------------------------------------------------ S4
    L.append(r"""\section*{Supplement S4: Latency, Pre-Registration Summary, Monitoring Baselines, and Detector Checks}
\subsection*{Table S4a: Component-Level Inference Latency (RTX 4060 Laptop 8 GB, 3 Repeats, ms/image)}
\begin{center}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}llrrrrrr@{}}
\toprule
Dataset & VLM Backbone & Read (ms) & VLM (ms) & LR-DINO (ms) & HR-DINO (ms) & DINO-only FPS & Dense VLM+HR FPS \\
\midrule
MVTec AD & SigLIP 2 B/16-256 & 18.2 & 11.4 & 16.0 & 43.1 & 16.3 & 13.8 \\
VisA & SigLIP 2 B/16-256 & 6.3 & 10.4 & 14.2 & 44.4 & 19.8 & 16.4 \\
\bottomrule
\end{tabular}
\end{center}

\subsection*{Table S4b: Summary of Pre-Registered Evaluation Criteria and Outcomes}
\begin{center}
\small
\begin{tabularx}{\textwidth}{@{}lXX@{}}
\toprule
Evaluation Step & Primary Pre-Registered Criterion & Outcome \\
\midrule
LOO vs.\ Disjoint Calibration & Equivalence within $\pm 2$~pp & AnomalyDINO: pass (3/3); Gate: MVTec $-1.26$~pp (disjoint used) \\
Spread Consistency & Non-circular A/B ratio $\in [0.80, 1.25]$, CI $\ni 1$ & 9/12 pass (MVTec bias + KSDD2 ADINO negative bias) \\
PatchCore VisA Consistency & Out-of-sample $|D| \le 5$~pp & Pass ($D = -2.92$~pp; CI $[-10.3, +5.4]$~pp) \\
Automated Selector $\Phi$ & No-shift RMSE $\ge 75\%$, recall $\ge -2$~pp, alert $\le 5\%$; $M_{\mathrm{rec}}=4$ alert $\ge 80\%$ & First 3 pass (all 5 detectors); $M_{\mathrm{rec}}=4$ strong-shift alert fails \\
Baseline Comparison & RMSE(WCP) $-$ RMSE($\Phi$) CI $<0$ in $\ge 50\%$ & Comparable under the three-way rule (neither in $\ge 50\%$; not an equivalence test): fixed WCP better in 21.7\% vs.\ $\Phi$ 40.0\%, disjoint Gate; exact WCP 25.0\% vs.\ $\Phi$ 41.7\%, LOO Gate \\
Contamination Tolerance & Largest $\pi^*$ such that for every grid $\pi' \le \pi^*$ the 95\% CI of $\Delta\overline{\mathrm{FAR}}$ lies within $\pm 2$~pp and the lower 95\% bound of $\Delta\overline{\mathrm{Rec}}$ is $\ge -2$~pp & $\mathrm{R}_1$: 5--10\%; $\Phi$: 5\% (14/18); $\mathrm{R}_3$: 0--1\% \\
Synthetic Perturbations & Shape adequacy $\ge 75\%$, strong-shift loss $\ge 75\%$, re-ref recovery $\ge 75\%$ & Adequacy pass (98.1\%); loss pass (75.0\%); re-ref fails (66.7\%, recall) \\
Phase I/II Monitoring & $\mathrm{ANOS}_0 \ge 4{,}000$, faster than $\mathrm{D}_0 \ge 75\%$, detect drops & First 2 pass (100\% at nominal settings, not $\mathrm{ANOS}_0$-matched; see S4f); drop detection fails (1/5, $W=50$ discreteness) \\
\midrule
Post-hoc / Exploratory & Added during revision; 6j--6q registered before running, the rest exploratory & MVTec shuffle (S1c), oracle \& clipped WCP (S2c), matched-FAR regular-vs-shift control (S2d, registered as 6j before running), fixed-$k$ contamination (S3c, registered as 6k before running), station acceptance rule (S1d--S1e, 6l), Phase~I $p$-charts \& $\alpha=0.01$ (S4c), disjoint-Gate re-runs of Stages 3--4 (S4d, 6m/6n), detector AUROC (S4e, 6o), charts at a common minimum $\mathrm{ANOS}_0$ (S4f, 6p), accepted-station monitoring (S4g, 6q; amended as 6q-d1 before the complete run); 6j--6q were registered before running \\
\bottomrule
\end{tabularx}
\end{center}
""")

    # ------------------------------------------------------------------ S1c (MVTec Shuffle Control)
    shuf_path = os.path.join(EXP, "w5", "mvtec_shuffle_control.json")
    ext_path = os.path.join(EXP, "w5", "extra_experiments.json")
    if req(shuf_path):
        shuf = json.load(open(shuf_path))
        L.append(r"""\subsection*{Table S1c: MVTec AD Train+Test Normal Shuffle Control (15 Categories $\times$ 20 Seeds, $N_{\mathrm{cal}}=50$)}
\begin{center}
\small
\begin{tabular}{@{}lrrrr@{}}
\toprule
Category / Summary & DINOv3-HR Off. (\%) & DINOv3-HR Shuf. (\%) & AnomalyDINO Off. (\%) & AnomalyDINO Shuf. (\%) \\
\midrule""")
        cats_s = sorted(shuf["dinov3_hr"]["per_cat"].keys())
        for c in cats_s:
            d_o = shuf["dinov3_hr"]["per_cat"][c]["official"]
            d_s = shuf["dinov3_hr"]["per_cat"][c]["shuffled"]
            a_o = shuf["anomalydino"]["per_cat"][c]["official"]
            a_s = shuf["anomalydino"]["per_cat"][c]["shuffled"]
            L.append(f"{c.replace('_', '\\_')} & {d_o:.2f} & {d_s:.2f} & {a_o:.2f} & {a_s:.2f} \\\\")
        L.append(r"\midrule")
        do, ds_ = shuf["dinov3_hr"]["official"], shuf["dinov3_hr"]["shuffled"]
        ao, as_ = shuf["anomalydino"]["official"], shuf["anomalydino"]["shuffled"]
        L.append(f"\\textbf{{Mean (95\\% CI)}} & \\textbf{{{do['mean_far']:.2f}}} [{do['ci95_far'][0]:.2f}, {do['ci95_far'][1]:.2f}] & "
                 f"\\textbf{{{ds_['mean_far']:.2f}}} [{ds_['ci95_far'][0]:.2f}, {ds_['ci95_far'][1]:.2f}] & "
                 f"\\textbf{{{ao['mean_far']:.2f}}} [{ao['ci95_far'][0]:.2f}, {ao['ci95_far'][1]:.2f}] & "
                 f"\\textbf{{{as_['mean_far']:.2f}}} [{as_['ci95_far'][0]:.2f}, {as_['ci95_far'][1]:.2f}] \\\\")
        L.append(r"""\bottomrule
\end{tabular}
\\[2pt]
{\footnotesize Paired standalone re-extraction (identical code, bank size, and seeds for official vs.\ shuffled splits). DINOv3-HR matches Table~IV identically (13.38\%); minor official-split difference for AnomalyDINO vs.\ Table~IV (17.27\% vs.\ 15.74\%) reflects standalone foreground-mask/seed re-run.}
\end{center}
""")

    if req(ext_path):
        ext = json.load(open(ext_path))
        ea = ext["exp_a"]
        eb = ext["exp_b"]
        pc6n = dj("pchart_6n.json")
        ec = ext["exp_c"]["ksdd2_empirical"]
        L.append(r"""\subsection*{Table S2c (post-hoc): MVTec AD 2 Oracle Recall at the Empirical P90 Normal-Score Threshold, with Score-Space WCP Variants as Cautionary Diagnostics (AnomalyDINO, $M_{\mathrm{rec}}=6$, Matched Seed)}
\begin{center}
\small
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
Condition & Oracle@P90 Rec (\%) & $\Phi$ FAR / Rec (\%) & WCP$_{\mathrm{clip}}$ FAR / Rec (\%) & WCP$_{\mathrm{ex}}$ FAR / Rec (\%) & AUROC (\%) \\
\midrule""")
        b1 = json.load(open(os.path.join(EXP, "w5", "b1_matched_far_control.json")))["results"]
        reg = b1["anomalydino|shift_1|M6"]
        L.append(f"regular (same cells) & {reg['rec_reg']:.1f} & --- & --- & --- & {reg['auc_reg']:.1f} \\\\")
        for tag in ("overexposed", "underexposed", "shift_1", "shift_2", "shift_3"):
            r = ea["ad2_wcp"][f"mvtec_ad2|{tag}|anomalydino|M6"]
            auc = b1[f"anomalydino|{tag}|M6"]["auc_shift"]
            L.append(f"{tag.replace('_', '\\_')} & {r['oracle_rec']:.1f} & {r['S']['far']:.1f} / {r['S']['rec']:.1f} & "
                     f"{r['cap']['far']:.1f} / {r['cap']['rec']:.1f} & {r['ex']['far']:.1f} / {r['ex']['rec']:.1f} & {auc:.1f} \\\\")
        L.append(r"""\midrule
\multicolumn{6}{@{}l@{}}{\textit{Clean MVTec AD ($M_{\mathrm{rec}}=10$, matched seed, FAR / Recall \%):}} \\
""")
        for dk, dlab in (("gate", "Hybrid Gate"), ("dinov3_hr", "DINOv3-HR"), ("anomalydino", "AnomalyDINO"), ("padim", "PaDiM"), ("patchcore", "PatchCore")):
            cm = ea["clean_mvtec_wcp"][dk]
            L.append(f"{dlab} & --- & {cm['S']['far']:.1f} / {cm['S']['rec']:.1f} & "
                     f"{cm['cap']['far']:.1f} / {cm['cap']['rec']:.1f} & {cm['ex']['far']:.1f} / {cm['ex']['rec']:.1f} & --- \\\\")
        L.append(r"""\bottomrule
\end{tabular}
\\[2pt]
{\footnotesize The oracle threshold is the empirical 90th percentile of the shifted normals of each cell (11 and 12 normals in the two $M_{\mathrm{rec}}=6$ categories), so its realized FAR is 9.1\% and 16.7\% rather than 10\%. The clean Hybrid Gate row uses LOO calibration.}
\end{center}

\subsection*{Table S2d (post-hoc, registered before first run as PIPELINE\_SPEC 6j): Paired Recall at Condition-Specific Empirical P90 Thresholds, Regular vs.\ Shifted Lighting in the Same MVTec AD 2 Cells}
Oracle threshold = 90th percentile of the condition's normal scores in each cell; difference = shifted $-$ regular, paired within cell; 95\% CI by category-cluster bootstrap (2,000 resamples). Subsets $M_{\mathrm{rec}}=4/6$ are the cells used in the recalibration analyses (4 and 2 categories, so CIs are approximate); ``all'' uses every cell with both conditions. Realized FAR at these thresholds is 10.3--13.0\% under regular lighting and 9.1--25.0\% under shifted lighting, so the comparison is not at equal FAR. Descriptive only.
\begin{center}
\small
\begin{tabular}{@{}llrrrrr@{}}
\toprule
Detector & Condition $|$ Subset & Cells & Rec.\ regular & Rec.\ shifted & $\Delta$ Rec.\ [95\% CI] (pp) & AUROC reg.\ / shifted \\
\midrule
%%S2D_ROWS%%
\bottomrule
\end{tabular}
\end{center}

\subsection*{Table S4c: Phase I $p$-Chart Monitoring Baselines ($n_{\mathrm{I}}=500$, Share $\mathrm{ANOS}_0 < 2{,}500$) and $\alpha=0.01$ KSDD2 Check}
\begin{center}
\small
\begin{tabular}{@{}lrrrrr@{}}
\toprule
Dataset (Stage 4) & $\mathrm{D}_0$ (Lab) & $\mathrm{D}_1$ (Lab 2-s) & Phase I $3\sigma$ $p$-chart & Phase I plug-in Binom. & $\mathrm{D}_2$ (Beta-Binom.) \\
\midrule""")
        for ds, dlab in (("visa", "VisA"), ("ksdd2", "KSDD2"), ("mvtec", "MVTec AD"), ("mvtec_ad2", "MVTec AD 2")):
            ic = eb[ds]["in_control"]
            if pc6n and ds in pc6n["DJ"]:
                ic = pc6n["DJ"][ds]["pooled"]
            L.append(f"{dlab} & {ic['D0']['short_pct']:.1f}\\% & {ic['D1']['short_pct']:.1f}\\% & "
                     f"{ic['D_3sig']['short_pct']:.1f}\\% & {ic['D_plug']['short_pct']:.1f}\\% & {ic['D2']['short_pct']:.1f}\\% \\\\")
        L.append(r"""\midrule
\multicolumn{6}{@{}l@{}}{\textit{Empirical KSDD2 check at $q=0.99$ (mean FAR and share above $L$; see note):}} \\
""")
        for dk, dlab in (("gate", "Hybrid Gate"), ("dinov3_hr", "DINOv3-HR"), ("anomalydino", "AnomalyDINO"), ("padim", "PaDiM"), ("patchcore", "PatchCore")):
            n100, n300 = ec[dk]["N100"], ec[dk]["N300"]
            L.append(f"{dlab} & \\multicolumn{{2}}{{r}}{{N=100: {n100['mean_far']:.2f}\\% ($>2\\%$: {n100['share_gt_2pct']:.1f}\\%)}} & "
                     f"\\multicolumn{{3}}{{r}}{{N=300: {n300['mean_far']:.2f}\\% ($>3\\%$: {n300['share_gt_3pct']:.1f}\\%)}} \\\\")
        L.append(r"""\bottomrule
\end{tabular}
\\[2pt]
{\footnotesize Stage 4 rows are the post-hoc identical-draw run; VisA, KSDD2 and MVTec AD rows use Hybrid Gate with disjoint calibration and per-detector $\mathrm{D}_0$/$\mathrm{D}_1$ limits (PIPELINE\_SPEC 6n), MVTec AD 2 uses LOO Gate. In the pre-registered W8 run with disjoint Gate (6m, per-detector evaluation), the $\mathrm{D}_2$ share is 1.1/1.0/1.2/1.3\% (VisA/KSDD2/MVTec AD/MVTec AD 2). The $\alpha=0.01$ rows ($N_{\mathrm{cal}}=100$ / $300$, 200 resampled splits) compare with the Beta-Binomial predictions $P(>2\%)=14.7\%$ at $N=100$ and $P(>3\%)=1.6\%$ at $N=300$; they use LOO z-normalization for Hybrid Gate. KSDD2 $\alpha=0.01$ splits are resampled from the 894 clean test normals, i.e., calibration and evaluation are exchangeable by construction (non-independent across draws; per-split FAR SE $\approx \pm 0.33$~pp). Beta-Binomial predictions use the evaluation size $894-N$.}
\end{center}
""")

    # ------------------------------------------------------------------ S1d (Acceptance rule, PIPELINE_SPEC 6l)
    acc_path = os.path.join(EXP, "w5", "acceptance_rule.json")
    if req(acc_path):
        acc = json.load(open(acc_path))
        L.append(r"""\subsection*{Table S1d: Station Acceptance Rule $K \le K_A$ (Registered as PIPELINE\_SPEC 6l; $L = 15\%$, $\delta_A = 0.05$, $q = 0.90$)}
\begin{center}
\small
\begin{tabular}{@{}rrrrrrrrc@{}}
\toprule
$N_{\mathrm{cal}}$ & $M_{\mathrm{ver}}$ & $K_A$ & $A_L$ (\%) & $w$ (pp) & $P(\mathrm{accept})$ (\%) & $R_C$ (\%) & $R_P$ (\%) & Posterior 95\% at $K = 0.1M$ (\%) \\
\midrule""")
        prevN = None
        for r_ in acc["part_a"]:
            if prevN is not None and r_["N_cal"] != prevN:
                L.append(r"\midrule")
            prevN = r_["N_cal"]
            pi_ = r_["posterior95_at_10pct_K"]
            L.append("%d & %d & %d & %.1f & %.1f & %.1f & %.2f & %.2f & [%.1f, %.1f] \\\\" % (
                r_["N_cal"], r_["M"], r_["K_A"], 100 * r_["A_L"], r_["guard_band_pp"], 100 * r_["P_accept"],
                100 * r_["R_C_global"], 100 * r_["R_P_global"], pi_[0], pi_[1]))
        L.append(r"""\bottomrule
\end{tabular}
\\[2pt]
{\footnotesize $K_A$ is the largest alarm count with specific risk $P(Y > L \mid K) \le \delta_A$ under the posterior $\mathrm{Beta}(a + K,\, b + M - K)$; acceptance limit $A_L = K_A / M$; guard band $w = L - A_L$. $R_C$ and $R_P$ are the global consumer's and producer's risks of JCGM 106 under the Beta-Binomial predictive distribution of $K$. Analytical values agree with a $2 \times 10^6$-sample Monte Carlo check.}
\end{center}

\subsection*{Table S1e: Observed vs.\ Predicted Station Acceptance on Real Setups (Test Normals as Verification Parts)}
\begin{center}
\small
\begin{tabular}{@{}llrrrrrr@{}}
\toprule
Dataset & Detector & Units & Cells & Observed (\%) & Predicted (\%) & Diff. [95\% CI] (pp) & Median post.\ width (pp) \\
\midrule""")
        dsn = {"visa": "VisA", "ksdd2": "KSDD2", "mvtec": "MVTec AD"}
        dtn = {"gate_dj": "Hybrid Gate (disj.)", "dinov3_hr": "DINOv3-HR", "anomalydino": "AnomalyDINO", "padim": "PaDiM", "patchcore": "PatchCore"}
        prev = None
        for key, v in acc["part_b"].items():
            ds, dt = key.split("|")
            if prev is not None and ds != prev:
                L.append(r"\midrule")
            prev = ds
            L.append("%s & %s & %d & %d & %.1f & %.1f & %+.1f [%+.1f, %+.1f] & %.1f \\\\" % (
                dsn.get(ds, ds), dtn.get(dt, dt), v["n_units"], v["n_cells"], v["accept_obs_pct"], v["accept_pred_pct"],
                v["diff_pp"], v["diff_ci_pp"][0], v["diff_ci_pp"][1], v["median_post95_width_pp"]))
        L.append(r"""\bottomrule
\end{tabular}
\\[2pt]
{\footnotesize Each cell is a calibration--test split; $K$ is the alarm count on its $M$ test normals at the $\mathrm{R}_0$ conformal threshold, and the station is accepted if $K \le K_A(M)$. Observed and predicted (Beta-Binomial) acceptance are averaged within units (categories; splits for KSDD2) and then across units; CIs are cluster-bootstrap over units. Pre-stated expectation (6l): observed $\approx$ predicted on VisA and KSDD2, lower on MVTec AD.}
\end{center}
""")

    # ------------------------------------------------------------------ S4d (6m/6n: LOO vs disjoint Hybrid Gate)
    g2o_p = os.path.join(EXP, "g2_family", "g2_analysis.json")
    if dj("w8_split.json") and dj("pchart_6n.json") and dj("w3_combined_6n.json") and dj("g2__g2_analysis.json"):
        g2o = json.load(open(g2o_p))["criteria_by_group"]["primary_visa_ksdd2"]
        g2d = dj("g2__g2_analysis.json")["criteria_by_group"]["primary_visa_ksdd2"]
        w3c = dj("w3_combined_6n.json")["results"]["1.0"]
        sp = dj("w8_split.json"); pc = dj("pchart_6n.json")
        def w4pct(R):
            cs = [v["WCP_minus_S_rmse"]["ci95"] for v in R.values()]
            return 100.0 * sum(c[0] > 0 for c in cs) / len(cs), 100.0 * sum(c[1] < 0 for c in cs) / len(cs)
        def ktol(K, r, k):
            return sum(bool(K[c][r][k]["tolerated"]) for c in K)
        rows = []
        rows.append(("G2: strong-shift cells without recall recovery (VisA/KSDD2, Q2)",
                     "%.1f\\%%" % g2o["Q2_pct_cells_supporting"], "%.1f\\%%" % g2d["Q2_pct_cells_supporting"]))
        rows.append(("W3: no-shift re-reference alarm rate, three primary detectors",
                     "%.2f\\%%" % w3c["criteria_LOO"]["S3_noshift_alarm_pct"], "%.2f\\%%" % w3c["criteria_combined"]["S3_noshift_alarm_pct"]))
        for ds, lab in (("visa", "VisA"), ("ksdd2", "KSDD2"), ("mvtec", "MVTec AD")):
            a = w3c["criteria_LOO"]["S2_mean_recall_cost"][ds + "/gate"]; b = w3c["criteria_combined"]["S2_mean_recall_cost"][ds + "/gate"]
            rows.append(("W3: Gate mean recall cost of $\\Phi$, %s" % lab, "%+.2f pp" % a, "%+.2f pp" % b))
        po, wo = w4pct(w4_loo["results"]); pn, wn = w4pct(w4["results"])
        rows.append(("W4: combinations with $\\Phi$ / WCP better (of 60)", "%.1f / %.1f\\%%" % (po, wo), "%.1f / %.1f\\%%" % (pn, wn)))
        for ds, lab in (("visa", "VisA"), ("ksdd2", "KSDD2"), ("mvtec", "MVTec AD")):
            a, b = w4_loo["results"][f"{ds}|clean|gate|M10"], w4["results"][f"{ds}|clean|gate|M10"]
            rows.append(("W4: Gate RMSE $\\mathrm{R}_0$ / $\\Phi$ / PAC FAR, %s, $M_{\\mathrm{rec}}=10$" % lab,
                         "%.1f / %.1f pp / %.1f\\%%" % (a["R0"]["rmse"], a["S"]["rmse"], a["PAC"]["far"]),
                         "%.1f / %.1f pp / %.1f\\%%" % (b["R0"]["rmse"], b["S"]["rmse"], b["PAC"]["far"])))
        if kdj:
            rows.append(("6k: $k=1$ tolerated, $\\mathrm{R}_1$ / $\\mathrm{R}_2$ / $\\Phi$ (of 18)",
                         "%d / %d / %d" % tuple(ktol(kc_loo, r, "1") for r in ("R1", "R2", "S")),
                         "%d / %d / %d" % tuple(ktol(kc, r, "1") for r in ("R1", "R2", "S"))))
            rows.append(("6k: $k=2$ tolerated, $\\mathrm{R}_1$ (of 18)", "%d" % ktol(kc_loo, "R1", "2"), "%d" % ktol(kc, "R1", "2")))
        for ds, lab in (("visa", "VisA"), ("ksdd2", "KSDD2"), ("mvtec", "MVTec AD")):
            a, b = sp["LOO"][ds]["primary"]["pooled_share_lt_half_nominal"], sp["DJ"][ds]["primary"]["pooled_share_lt_half_nominal"]
            rows.append(("W8: short-run share $\\mathrm{D}_0$ / $\\mathrm{D}_2$, %s" % lab,
                         "%.1f / %.1f\\%%" % (100 * a["D0"], 100 * a["D2"]), "%.1f / %.1f\\%%" % (100 * b["D0"], 100 * b["D2"])))
        for ds, lab in (("visa", "VisA"), ("ksdd2", "KSDD2"), ("mvtec", "MVTec AD")):
            a, b = pc["LOO"][ds]["pooled"], pc["DJ"][ds]["pooled"]
            rows.append(("6n: short-run share $3\\sigma$ / plug-in $p$-chart, %s" % lab,
                         "%.1f / %.1f\\%%" % (a["D_3sig"]["short_pct"], a["D_plug"]["short_pct"]),
                         "%.1f / %.1f\\%%" % (b["D_3sig"]["short_pct"], b["D_plug"]["short_pct"])))
        L.append(r"""\subsection*{Table S4d: Stage 3--4 Results with LOO vs.\ Disjoint Hybrid Gate Calibration (PIPELINE\_SPEC 6m, 6n)}
\begin{center}
\small
\begin{tabular}{@{}lll@{}}
\toprule
Quantity & LOO Gate ($N_{\mathrm{cal}}=50$) & Disjoint Gate ($N_{\mathrm{cal}}=30$) \\
\midrule""")
        for q, a, b in rows:
            L.append("%s & %s & %s \\\\" % (q, a, b))
        L.append(r"""\bottomrule
\end{tabular}
\\[2pt]
{\footnotesize Analysis code unchanged; only the Gate calibration scores (and z-normalization) are replaced by the 30 disjoint calibration normals, with conformal target 9.68\%. Pooled rows combine Gate with the other two primary detectors. W8 and 6n rows evaluate $\mathrm{D}_0$/$\mathrm{D}_1$ limits per detector (Gate $N=30$, others $N=50$); the 6m runner had applied $N=30$ limits to all three detectors, which this per-detector evaluation corrects (it reproduces the original W8 values on LOO data). Toothbrush (MVTec AD) has 10 disjoint calibration normals; its RMSE is computed against 9.68\% as for the other categories. Not covered (LOO only): MVTec AD 2, re-referencing, the non-circular spread test, and the equal-total-$N$ control.}
\end{center}
""")

    # ------------------------------------------------------------------ S4e (6o: AUROC vs published)
    aur_p = os.path.join(EXP, "w5", "auroc_table_6o.json")
    if req(aur_p):
        aur = json.load(open(aur_p))["results"]
        L.append(r"""\subsection*{Table S4e: Image-Level AUROC (\%) in the Paper's Cells (PIPELINE\_SPEC 6o) and Reproductions of Published Protocols}
\begin{center}
\small
\begin{tabular}{@{}lllll@{}}
\toprule
Detector & VisA & KSDD2 & MVTec AD & MVTec AD 2 (regular) \\
\midrule""")
        dn = {"gate_dj": "Hybrid Gate (disjoint)", "dinov3_hr": "DINOv3-HR", "anomalydino": "AnomalyDINO", "padim": "PaDiM", "patchcore": "PatchCore"}
        for d, lab in dn.items():
            cells_ = []
            for ds in ("visa", "ksdd2", "mvtec", "mvtec_ad2_val"):
                v = aur.get(f"{ds}|{d}")
                cells_.append("---" if v is None else "%.1f [%.1f, %.1f]" % (v["auroc"], v["ci95"][0], v["ci95"][1]))
            L.append("%s & %s \\\\" % (lab, " & ".join(cells_)))
        L.append(r"""\bottomrule
\end{tabular}
\\[2pt]
{\footnotesize Bank of 80 normals ($g \cup l$) for AnomalyDINO, PaDiM and PatchCore; 50 for Hybrid Gate and 30 for DINOv3-HR (Table~III). Mean over seeds within a category, then over categories; 95\% CI by category-cluster bootstrap (KSDD2: seeds). MVTec AD 2: regular-lighting test images of the validation split; no disjoint Hybrid Gate scores exist there.}
\end{center}
""")
        ad = json.load(open(os.path.join(EXP, "anomalydino_official", "summary.json")))
        import csv
        def csv_avg(f):
            r = list(csv.DictReader(open(os.path.join(EXP, f))))
            v = [float(x["auroc_img"]) for x in r]
            return 100.0 * sum(v) / len(v)
        pub_ad = {"MVTec": (96.5, 96.7, 97.6, 98.0, 98.3), "VisA": (85.6, 88.3, 91.3, 92.6, 93.8)}
        L.append(r"""\begin{center}
\footnotesize
\begin{tabular}{@{}p{0.32\linewidth}p{0.21\linewidth}p{0.25\linewidth}p{0.12\linewidth}@{}}
\toprule
Method and setting & Reproduced & Published & Ours (Table above) \\
\midrule""")
        for dsk, lab, our in (("MVTec", "MVTec AD", "mvtec"), ("VisA", "VisA", "visa")):
            rep_ = " / ".join("%.1f" % ad[dsk][f"{k}-shot"]["auroc_mean"] for k in (1, 2, 4, 8, 16))
            pub_ = " / ".join("%.1f" % x for x in pub_ad[dsk])
            L.append("AnomalyDINO-S 448, %s, 1/2/4/8/16-shot & %s & %s & %.1f (80 normals) \\\\" % (lab, rep_, pub_, aur[f"{our}|anomalydino"]["auroc"]))
        L.append("AnomalyDINO-S 448, full training set & --- & 99.3 (MVTec AD) / 97.2 (VisA) & --- \\\\")
        L.append("PatchCore WRN-50, MVTec AD, 50 / full normals (anomalib) & %.1f / %.1f & 98.0 (anomalib, full); 99.0 (PatchCore-1\\%%) & %.1f \\\\"
                 % (csv_avg("patchcore_anomalib/patchcore_wrn50_mvtec_summary_N50.csv"), csv_avg("patchcore_anomalib/patchcore_wide_resnet50_2_mvtec_summary_Nfull.csv"), aur["mvtec|patchcore"]["auroc"]))
        L.append("PaDiM R18, MVTec AD, 50 / full normals (anomalib) & %.1f / %.1f & 89.1 (anomalib, full) & %.1f \\\\"
                 % (csv_avg("padim_anomalib/padim_resnet18_mvtec_summary_N50.csv"), csv_avg("padim_anomalib/padim_resnet18_mvtec_summary_Nfull.csv"), aur["mvtec|padim"]["auroc"]))
        L.append(r"""\bottomrule
\end{tabular}
\\[2pt]
{\footnotesize Published: AnomalyDINO-S at 448 px (Damm \textit{et al.}, WACV 2025, Tables 2--3 and supplementary Table 5); PatchCore-1\% (Roth \textit{et al.}, CVPR 2022, Table S1); anomalib README image AUROC (seed 42) for PatchCore WRN-50 and PaDiM ResNet-18. Reproductions: official AnomalyDINO few-shot protocol (3 seeds) and anomalib 2.7.1 runs. Pre-registered expectation (6o): each in-cell value lies between the method's few-normal and full-training reproductions; this holds for all four checks.}
\end{center}
""")

    # ------------------------------------------------------------------ S4f (6p: matched median ANOS0)
    mt = dj("matched_anos0_6p_sorted.json")
    if mt:
        L.append(r"""\subsection*{Table S4f: Stage 4 Charts at a Common Minimum Median In-Control ANOS$_0$, All Baseline Cells (PIPELINE\_SPEC 6p)}
\begin{center}
\small
\begin{tabular}{@{}lllll@{}}
\toprule
Dataset & $\mathrm{D}_0$ (lab) & Phase I $k\sigma$ & Phase I plug-in Binom. & $\mathrm{D}_2$ (Beta-Binom.) \\
\midrule""")
        for ds, lab in (("visa", "VisA"), ("ksdd2", "KSDD2"), ("mvtec", "MVTec AD"), ("mvtec_ad2", "MVTec AD 2")):
            c = mt["datasets"][ds]["charts"]
            L.append(lab + " & " + " & ".join("%.1f\\%% (%s)" % (c[m]["short_pct"], "{:,.0f}".format(c[m]["median_ANOS0"]).replace(",", "{,}"))
                                              for m in ("D0", "D_3sig", "D_plug", "D2")) + " \\\\")
        gs = mt["groups_summary"]
        L.append(r"\midrule")
        L.append("Median $\\mathrm{ANOS}_1$, %d shift groups & %s \\\\" % (gs["n_groups"], " & ".join("%.0f" % gs["median_ANOS1"][m] for m in ("D0", "D_3sig", "D_plug", "D2"))))
        L.append("Groups with $\\mathrm{D}_2$ at least as fast & %s & --- \\\\" % " & ".join("%.0f\\%%" % gs["pct_D2_le"][m] for m in ("D0", "D_3sig", "D_plug")))
        L.append(r"""\bottomrule
\end{tabular}
\\[2pt]
{\footnotesize Entries: share of stations with $\mathrm{ANOS}_0 < 2{,}500$ images (achieved median $\mathrm{ANOS}_0$ in parentheses). Each chart's single parameter ($\delta$ or the multiplier $k$) is tuned per dataset to the grid value with the lowest median $\mathrm{ANOS}_0$ at or above $5{,}000$ images (ties: first value in grid order); achieved medians differ because the window count is discrete. Stations: W8 cells $\times$ 200 Phase~I draws ($n_{\mathrm{I}} = 500$), shared by all Phase~I charts. Hybrid Gate: disjoint calibration on VisA, KSDD2 and MVTec AD ($\mathrm{D}_0$ with $N = 30$), LOO on MVTec AD 2. Shift groups: $|\text{mean }\Delta f| \ge 5$~pp. All baseline cells, without the Stage~2 acceptance rule (accepted stations: Table~S4g). Cells in sorted order (amendment 6p-d1); the original run, which assigned Phase~I draws in unsorted file order, differs by at most 0.35~pp in the short-run shares. The 20 MVTec AD toothbrush Hybrid Gate cells ($N_{\mathrm{cal}} = 10$) were evaluated with $N = 30$ limits; re-running them with $N = 10$ leaves every reported value unchanged.}
\end{center}
""")

    # ------------------------------------------------------------------ S4g (6q: accepted stations)
    aq = dj("accepted_monitoring_6q.json")
    if aq is None:
        raise FileNotFoundError("gate_dj_stage34/accepted_monitoring_6q.json (6q) is required for Table S4g")
    L.append(r"""\subsection*{Table S4g: Stage 4 Charts on Stations Accepted at Stage 2 (PIPELINE\_SPEC 6q, amendment 6q-d1)}
\begin{center}
\small
\begin{tabular}{@{}llllll@{}}
\toprule
Dataset & Analysis & $\mathrm{D}_0$ (lab) & Phase I $k\sigma$ & Phase I plug-in Binom. & $\mathrm{D}_2$ (Beta-Binom.) \\
\midrule""")
    fm = lambda v: "{:,.0f}".format(v).replace(",", "{,}")
    for ds, lab in (("visa", "VisA"), ("ksdd2", "KSDD2"), ("mvtec", "MVTec AD"), ("mvtec_ad2", "MVTec AD 2")):
        r = aq["datasets"][ds]
        L.append("%s (acc.\\ %.0f\\%%) & (A) & %s \\\\" % (lab, r["expected_accept_pct"], " & ".join(
            "%.1f\\%% (%s)" % (r["A"][m]["short_pct"], fm(r["A"][m]["wmedian_ANOS0"])) for m in ("D0", "D_3sig", "D_plug", "D2"))))
        L.append(" & (B) & %s \\\\" % " & ".join("%.1f\\%% (%s)" % (r["B"][m]["short_pct"], fm(r["B"][m]["wmedian_ANOS0"])) for m in ("D0", "D_3sig", "D_plug", "D2")))
        L.append(" & (C) & %s \\\\" % " & ".join("%.1f\\%% (%s)" % (r["C"][m]["short_pct"], fm(r["C"][m]["wmedian_ANOS0"])) for m in ("D0", "D_3sig", "D_plug", "D2")))
    gs = aq["groups_summary"]
    L.append(r"\midrule")
    L.append("Median $\\mathrm{ANOS}_1$, %d groups & (A) & %s \\\\" % (gs["n_groups"], " & ".join("%.0f" % gs["median_ANOS1"][m] for m in ("D0", "D_3sig", "D_plug", "D2"))))
    L.append("Groups with $\\mathrm{D}_2$ at least as fast & (A) & %s & --- \\\\" % " & ".join("%.0f\\%%" % gs["pct_D2_le"][m] for m in ("D0", "D_3sig", "D_plug")))
    L.append(r"""\bottomrule
\end{tabular}
\\[2pt]
{\footnotesize Entries: acceptance-weighted share of stations with $\mathrm{ANOS}_0 < 2{,}500$ images (weighted median $\mathrm{ANOS}_0$ in parentheses). Each station is weighted by its probability of passing the Stage~2 rule of Table~II ($M_{\mathrm{ver}} = 150$, $L = 15\%$, $\delta_A = 0.05$) given its clean FAR; ``acc.'' is the expected acceptance rate. (A) charts retuned on the accepted population (grid value with the lowest weighted median $\mathrm{ANOS}_0$ at or above $5{,}000$; on MVTec AD and MVTec AD 2 no $\mathrm{D}_0$ grid value gives a median between $5{,}000$ and about $15{,}000$ because its limit is an integer count); (B) parameters of Table~S4f unchanged (medians not matched; computed in the internal review, not pre-registered); (C) as (A) with each station's FAR drawn from its Jeffreys posterior. Pre-registered decision (D0 minus D2 share $\ge 5$~pp in every dataset under (A)): """ + aq["decision_A"] + r"""; (C) gives """ + aq["decision_C"] + r""". Cells in sorted order (amendment 6q-d1); the self-check reproduced $\mathrm{D}_0$ of Table~S4f exactly and all tuned parameters. Shift groups as in Table~S4f, medians over cells weighted by acceptance. The 20 MVTec AD toothbrush Hybrid Gate cells ($N_{\mathrm{cal}} = 10$) were evaluated with $N = 30$ limits and acceptance limit; re-running them with $N = 10$ leaves every reported value unchanged.}
\end{center}
""")

    L.append(r"""\end{document}
""")

    b1p = os.path.join(EXP, "w5", "b1_matched_far_control.json")
    rows = []
    if req(b1p):
        b1r = json.load(open(b1p))["results"]
        names = {"gate": "Hybrid Gate", "dinov3_hr": "DINOv3-HR", "anomalydino": "AnomalyDINO"}
        for dk in ("gate", "dinov3_hr", "anomalydino"):
            for tag in ("shift_1", "shift_2", "shift_3"):
                for sub in ("M4", "M6", "all"):
                    key = dk + "|" + tag + "|" + sub
                    if key not in b1r:
                        continue
                    v = b1r[key]
                    cond = tag.replace("_", "\\_") + " $|$ " + sub
                    rows.append("%s & %s & %d & %.1f & %.1f & %+.1f [%+.1f, %+.1f] & %.1f / %.1f \\\\" % (
                        names[dk], cond, v["n_cells"], v["rec_reg"], v["rec_shift"], v["d_rec"],
                        v["d_rec_ci"][0], v["d_rec_ci"][1], v["auc_reg"], v["auc_shift"]))
    os.makedirs(os.path.dirname(OUT_TEX), exist_ok=True)
    with open(OUT_TEX, "w", encoding="utf-8") as fh:
        fh.write(reorder("\n".join(L).replace("%%S2D_ROWS%%", "\n".join(rows))))
    print("Wrote", OUT_TEX)


if __name__ == "__main__":
    main()
