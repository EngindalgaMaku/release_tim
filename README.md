# Measurement framework for training-free visual anomaly inspection

Code and aggregated results for the manuscript *Measurement uncertainty, conformity assessment and alarm-rate monitoring in training-free visual inspection* (E. Dalga, S. Ballı).

File and folder names containing `tim` (for example `release_tim`, `paper_tim`, `make_tim_figures.py`) are historical working names from an earlier draft of the manuscript. They do not refer to a journal submission.

## Contents
- `scripts/` - score extraction (GPU) and all analyses (CPU). Detector scoring: `run_cascade_final.py` (hybrid gate, DINOv3-HR), `run_cascade_ad_stage2.py` (AnomalyDINO, official code required), `run_g3_detectors.py` (PaDiM, PatchCore via anomalib 2.7.1), `run_g1_gate_disjoint.py`, `run_g2_family.py` + `perturb.py` (controlled perturbations), `run_mvtec_shuffle_control.py`.
- `results/` - aggregated JSON outputs behind every table and figure.
- `paper/supplement.tex` - LaTeX source of the supplementary material as submitted (see "Supplement and figures" below).
- `preregistration/` - the analysis plan with pass/fail criteria (`PIPELINE_SPEC.md`) and an index of the commits that registered each analysis before it was run (`PREREGISTRATION_INDEX.md`).
- Per-image score files (`release_tim_scores.zip`, 21 MB, 6,114 files) are archived on Zenodo: https://doi.org/10.5281/zenodo.24711722. Unzip them into `scripts/experiments/` to rerun every analysis without a GPU.

## Data
MVTec AD, VisA (official 1-class split), KolektorSDD2 and MVTec AD 2 are downloaded from their official sources. Set `AD_DATA_ROOT` to the folder that contains them (layout in `scripts/ad_datasets.py`). AnomalyDINO: set `ANOMALYDINO_DIR` to a clone of the official repository.

## Reproducing the paper (CPU only, from the archived scores)
Python 3.12 or newer is required (`make_supplement.py` uses f-string syntax introduced in 3.12). From the folder that contains `scripts/`, `results/` and this README:

1. `pip install numpy scipy matplotlib`. These three are enough for the analyses that start from the archived scores and for the supplement and figures; `audit_m2_g2.py` also needs `opencv-python` and the datasets, and the scoring scripts need the full `requirements.txt` and a GPU.
2. Unzip `release_tim_scores.zip` here; it creates `experiments/`. Move it to `scripts/experiments/`.
3. Copy the contents of `results/` into `scripts/experiments/`, keeping the subfolders (for example `results/w5/` becomes `scripts/experiments/w5/`). All scripts read from and write to `scripts/experiments/`.
4. Run `python scripts/review_figures.py` (writes the six manuscript figures to `figures/measurement/`; it reads `results/` directly) and `python scripts/acceptance_analytic.py` (prints Tables S1f and S1g). `python scripts/make_supplement.py` (writes `paper_tim/supplement.tex`) and `python scripts/make_tim_figures.py` (writes `figures/tim/`) regenerate the tables and figures of the earlier archived draft; see "Supplement and figures" below. Each script stops with an error if a required result file is missing.
5. To recompute a result, run its script from the table below; it overwrites the matching file in `scripts/experiments/`.

Steps 1-3 and the draft outputs of step 4 were checked on 16 Dec 2026 in a clean Linux directory (Python 3.13, numpy 2.5, scipy 1.18, matplotlib 3.11) by following these steps: `supplement.tex` was byte-identical to the archived draft version, and Figs. 1, 3, 4 and 6 were pixel-identical (Figs. 2 and 5 differ only in margins). Re-running 6p, 6q and the acceptance rule reproduced every tuned parameter, decision and group count. Short-run shares differed by at most 0.01 pp and medians by at most 1 image from the published Windows run, which changes the last printed digit in seven cells of Tables S4f and S4g. An independent re-run with numpy 2.3.5 reproduced 6q and 6l to within 3e-14, so these differences come from the numpy version.

| Paper element | Script |
|---|---|
| Table 1 (Beta prediction), Section 5.1 consistency | `w5_numbers.py`, `w6_w5_intervals.py`, `analyze_g3_consistency.py` |
| LOO vs disjoint audit | `analyze_g1.py` |
| Transfer bias, recalibration, selector | `analyze_transfer_bias_e24.py`, `analyze_e24_controls.py`, `analyze_e24_intervals.py`, `analyze_e24_selection_rule.py`, `analyze_e24_g3.py` |
| Baseline comparison (PAC, WCP, ACI) | `analyze_w4_baselines.py`; diagnostic: `verify_m3_exact_wcp.py` |
| Contamination | `analyze_w11_contamination.py`; fixed-k follow-up (post-hoc, 6k, Table S3c): `run_k_contamination.py` |
| Controlled perturbations / re-referencing | `analyze_g2.py`, `audit_m2_g2.py` |
| MVTec AD 2 oracle recall and score-space WCP diagnostics (post-hoc, Table S2c) | `run_extra_experiments.py` |
| Paired regular-vs-shift recall at condition-specific P90 thresholds (post-hoc, registered as 6j, Table S2d) | `run_b1_matched_far_control.py` |
| Station acceptance rule (post-hoc, registered as 6l, Tables 2, S1d, S1e) | `run_acceptance_rule.py --part AB` (the default `--part A` recomputes only part A and keeps a stored part B) |
| Stage 3-4 with disjoint Hybrid Gate (6m, 6n; Table S4d) | `run_gate_dj_stage34.py`, `run_gate_dj_w8_split.py`, `run_gate_dj_pchart.py` |
| Detector AUROC vs published (6o, Table S4e) | `run_auroc_table.py`; published-protocol reproductions: AnomalyDINO with the authors' code (github.com/dammsi/AnomalyDINO; `run_anomalydino.py --shots 1 2 4 8 16 --num_seeds 3 --preprocess agnostic --faiss_on_cpu`, DINOv2 ViT-S/14 at 448 px; VisA official 1cls split via `prepare_visa_1cls.py`), PaDiM and PatchCore with `run_padim_anomalib.py`, `run_patchcore_anomalib.py` (anomalib 2.7.1) |
| Monitoring | `analyze_w8_monitoring.py`, `run_extra_experiments.py` |
| Stage 4 charts at a common minimum median ANOS0, all baseline cells (6p, re-run in sorted cell order as 6p-d1; Table S4f, Fig. 6b) | `run_matched_anos0.py` (writes `matched_anos0_6p_sorted.json`; the original 6p output `matched_anos0_6p.json` is kept for reference) |
| Stage 4 charts for accepted stations only (6q, amendment 6q-d1; Table S4g, Fig. 6a) | `run_accepted_monitoring.py` (`--selftest` checks the acceptance weights without data) |
| Stage 4 charts at q = 0.99 on synthetic accepted stations (6r, registered and pushed before running; Table S4j; no data needed) | `run_low_far_monitoring.py` (`--selftest` runs a small synthetic check without writing) |
| AR(1) dependence sensitivity of the acceptance rule and the D2 chart (post-hoc, Tables S1h, S4i; no data needed) | `ar1_sensitivity.py`, `ar1_independent_calibration.py` |
| Prior sensitivity of the acceptance rule: Jeffreys, flat and Clopper-Pearson (post-hoc, Table S1i; no data needed) | `prior_sensitivity.py` |
| Table 5 (prediction-error decomposition) | `analyze_e24_budget.py` |
| Operating characteristic and transfer bias; rule at q = 0.99 (post-hoc, Tables S1f, S1g; no data needed) | `acceptance_analytic.py` |
| Figures 1-6 | `review_figures.py` |
| Supplement tables in the earlier draft layout | `make_supplement.py`; draft figures: `make_tim_figures.py` |

## Supplement and figures
`make_supplement.py` writes the supplement of the earlier archived draft. The submitted supplement, `paper/supplement.tex`, was edited by hand from that output: headings, table numbering and notes were revised, Table S2a was regrouped, and Tables S1f-S1i, S4h, S4i and S4j were added. The numbers in the added tables come from `acceptance_analytic.py` (S1f, S1g), `ar1_sensitivity.py` and `ar1_independent_calibration.py` (S1h, S4i), `prior_sensitivity.py` (S1i) and `run_low_far_monitoring.py` (S4j). Table S4h describes the detector settings used in the scoring scripts and has no generating script. All other supplement tables carry the numbers produced by `make_supplement.py` from `results/`.

The figures of the manuscript are produced by `review_figures.py`. They match the submitted figures in content and layout; small text-rendering differences can occur between matplotlib versions. `make_tim_figures.py` produces the earlier draft layout.

Seeds: 20 per category (0-19); the permutation for each category and seed is defined in the scoring scripts (`seed_perm`).

## License
MIT (code). Datasets keep their own licenses.
