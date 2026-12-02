# Measurement framework for training-free visual anomaly inspection

Code and aggregated results for the manuscript *Metrological Characterization, Field Transfer, and Alarm-Rate Monitoring of Training-Free Visual Anomaly Inspection Systems* (E. Dalga, S. Ballı; submitted to IEEE Transactions on Instrumentation and Measurement).

## Contents
- `scripts/` - score extraction (GPU) and all analyses (CPU). Detector scoring: `run_cascade_final.py` (hybrid gate, DINOv3-HR), `run_cascade_ad_stage2.py` (AnomalyDINO, official code required), `run_g3_detectors.py` (PaDiM, PatchCore via anomalib 2.7.1), `run_g1_gate_disjoint.py`, `run_g2_family.py` + `perturb.py` (controlled perturbations), `run_mvtec_shuffle_control.py`.
- `results/` - aggregated JSON outputs behind every table and figure.
- `preregistration/` - the analysis plan with pass/fail criteria (`PIPELINE_SPEC.md`) and an index of the commits that registered each analysis before it was run (`PREREGISTRATION_INDEX.md`).
- Per-image score files (`release_tim_scores.zip`, 21 MB, 6,114 files) are archived on Zenodo: https://doi.org/10.5281/zenodo.24711722. Unzip them into `scripts/experiments/` to rerun every analysis without a GPU.

## Data
MVTec AD, VisA (official 1-class split), KolektorSDD2 and MVTec AD 2 are downloaded from their official sources. Set `AD_DATA_ROOT` to the folder that contains them (layout in `scripts/ad_datasets.py`). AnomalyDINO: set `ANOMALYDINO_DIR` to a clone of the official repository.

## Reproducing the paper (CPU only, from the archived scores)
| Paper element | Script |
|---|---|
| Table I (Beta prediction), Sec. V-A consistency | `w5_numbers.py`, `w6_w5_intervals.py`, `analyze_g3_consistency.py` |
| LOO vs disjoint audit | `analyze_g1.py` |
| Transfer bias, recalibration, selector | `analyze_transfer_bias_e24.py`, `analyze_e24_controls.py`, `analyze_e24_intervals.py`, `analyze_e24_selection_rule.py`, `analyze_e24_g3.py` |
| Baseline comparison (PAC, WCP, ACI) | `analyze_w4_baselines.py`; diagnostic: `verify_m3_exact_wcp.py` |
| Contamination | `analyze_w11_contamination.py`; fixed-k follow-up (post-hoc, 6k, Table S3c): `run_k_contamination.py` |
| Controlled perturbations / re-referencing | `analyze_g2.py`, `audit_m2_g2.py` |
| MVTec AD 2 oracle recall and score-space WCP diagnostics (post-hoc, Table S2c) | `run_extra_experiments.py` |
| Matched-FAR regular-vs-shift control (post-hoc, registered as 6j, Table S2d) | `run_b1_matched_far_control.py` |
| Station acceptance rule (post-hoc, registered as 6l, Tables II, S1d, S1e) | `run_acceptance_rule.py` |
| Stage 3-4 with disjoint Hybrid Gate (6m, 6n; Table S4d) | `run_gate_dj_stage34.py`, `run_gate_dj_w8_split.py`, `run_gate_dj_pchart.py` |
| Detector AUROC vs published (6o, Table S4e) | `run_auroc_table.py`; published-protocol reproductions: AnomalyDINO with the authors' code (github.com/dammsi/AnomalyDINO; `run_anomalydino.py --shots 1 2 4 8 16 --num_seeds 3 --preprocess agnostic --faiss_on_cpu`, DINOv2 ViT-S/14 at 448 px; VisA official 1cls split via `prepare_visa_1cls.py`), PaDiM and PatchCore with `run_padim_anomalib.py`, `run_patchcore_anomalib.py` (anomalib 2.7.1) |
| Monitoring | `analyze_w8_monitoring.py`, `run_extra_experiments.py` |
| Figures / supplement tables | `make_tim_figures.py`, `make_supplement.py` |

Seeds: 20 per category (0-19); the permutation for each category and seed is defined in the scoring scripts (`seed_perm`).

## License
MIT (code). Datasets keep their own licenses.
