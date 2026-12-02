# Pre-registration index

Analysis plans and pass/fail criteria were written in `PIPELINE_SPEC.md` (in Turkish) and committed to the public development repository **before** the corresponding analysis code was first run on the score files. The table links each commit; the commit timestamp is the registration time. Where the plan was changed or where results had been seen earlier, this is stated in the last column and in the paper.

| Commit | Date (UTC+3) | What was registered | Notes / deviations |
|---|---|---|---|
| [`7ba78ef`](https://github.com/EngindalgaMaku/clip-dinov3-cascade-anomaly-detection/commit/7ba78ef95b7500a1077d80d2e96d619a7d002660) | 2026-11-27 23:18 | E24 design, W1/W2 criteria | Disclosed: E24 steps 1-3 had been run before this commit; W1/W2 criteria precede their results. |
| [`4585ba8`](https://github.com/EngindalgaMaku/clip-dinov3-cascade-anomaly-detection/commit/4585ba8d94aeaa840947aeeee8fa7653a5710610) | 2026-11-28 02:53 | W3: field rule-selection S, criteria S1-S3 | Grid corrected (M=9 infeasible -> {2,4,6}, S3 at M=4) before first run. |
| [`67e2f8b`](https://github.com/EngindalgaMaku/clip-dinov3-cascade-anomaly-detection/commit/67e2f8bb137482df39960dc6ddb2edded730b3e4) | 2026-11-28 09:10 | G2 synthetic perturbations, criteria Q1-Q4 | Partial-cell exclusion fix (conformance with the written rule) in the next commit. |
| [`fd67598`](https://github.com/EngindalgaMaku/clip-dinov3-cascade-anomaly-detection/commit/fd67598641a836df1def30aeb3c672225fdefb58) | 2026-11-28 12:44 | G2 amendment: MVTec AD as separate group | Added before any MVTec G2 scores existed. |
| [`012f9e8`](https://github.com/EngindalgaMaku/clip-dinov3-cascade-anomaly-detection/commit/012f9e8e6f3558ca0ebb0ea87427b278045f10e8) | 2026-11-28 17:54 | G3: PatchCore (WRN-50) and PaDiM (ResNet18) | Self-check tolerances adjusted (resize bug fixed; float32/64 inverse-covariance tolerance; PatchCore self-distance) before any G3 score was produced. |
| [`8743108`](https://github.com/EngindalgaMaku/clip-dinov3-cascade-anomaly-detection/commit/8743108b913c643cc322d2e027ad06a4ad5bd9e5) | 2026-11-29 17:30 | G1: LOO vs disjoint calibration, equivalence margin 2 pp | G1a (AnomalyDINO) descriptive: both variants had been seen in summaries. Gate margin exceeded on MVTec -> main gate tables use disjoint calibration (rule applied as written). |
| [`fe2183d`](https://github.com/EngindalgaMaku/clip-dinov3-cascade-anomaly-detection/commit/fe2183d37a0f0369cd2b437cddda8a548932e584) | 2026-11-29 18:31 | W11: defect contamination of unlabelled field samples |  |
| [`ecf1511`](https://github.com/EngindalgaMaku/clip-dinov3-cascade-anomaly-detection/commit/ecf15115c7d241af12371574394b882da1f7c1b9) | 2026-11-30 13:36 | 6g: prediction-verification consistency, PatchCore on VisA (|D| <= 5 pp) | MVTec excluded (partial PatchCore MVTec results seen earlier). |
| [`389c81e`](https://github.com/EngindalgaMaku/clip-dinov3-cascade-anomaly-detection/commit/389c81ec0029132b42486f93dd8e20cb55a0de59) | 2026-11-30 17:12 | W4: comparison with PAC (Deng), weighted conformal (fixed threshold), ACI |  |
| [`59e9a13`](https://github.com/EngindalgaMaku/clip-dinov3-cascade-anomaly-detection/commit/59e9a13294f5f5850786addd1bf035c8e66a3f8f) | 2026-11-30 17:19 | W8: monitoring, ARL0/ARL1, two-sided limits, Phase I/II (Jeffreys prior) |  |
| [`0d111db`](https://github.com/EngindalgaMaku/clip-dinov3-cascade-anomaly-detection/commit/0d111dbee37f695c8f3d28787c4a1e6549512772) | 2026-12-02 09:46 | 6j (post-hoc, descriptive): recall at matched 10% FAR, regular vs. shifted lighting in the same MVTec AD 2 cells | Registered after the related oracle results had been seen, but before this control was run; reported as post-hoc (Table S2d). |
| [`c4fc24a`](https://github.com/EngindalgaMaku/clip-dinov3-cascade-anomaly-detection/commit/c4fc24ac662b2dadd2194d02a10738e81b1ceb72) | 2026-12-02 10:28 | 6k (post-hoc follow-up of W11): exactly k = 1, 2, 3 defective items in the field sample | Prompted by an independent review; registered before the first run; reported as post-hoc (Table S3c). |
| [`06d0c1f`](https://github.com/EngindalgaMaku/clip-dinov3-cascade-anomaly-detection/commit/06d0c1f519dd9ea21f025ac8cbbc50ff24343b20) | 2026-12-02 16:25 | 6l: station acceptance rule $K \le K_A$ (JCGM 106 guard band on the verification count); part A analytical, part B applied to VisA, KSDD2, MVTec AD setups | Prompted by an independent review; part B registered with its expected outcome before the first run (Tables S1d, S1e). |

## Analyses added after pre-registration (exploratory)

MVTec AD train/test shuffle control; strict target q = 0.99 on KSDD2; matched 10%-FAR oracle recall; pixel-saturation and effective-blur measurements; Phase I plug-in and 3-sigma p-chart baselines; matched-FAR regular-vs-shift control (6j, Table S2d); fixed-k contamination (6k, Table S3c); score-space per-point WCP variants (cautionary diagnostic only). These are labelled post-hoc in the paper and supplement.

## Outcomes that did not meet a pre-registered criterion

W3 S3b (strong-shift alarm rate at M = 4); G2 Q3 (re-referencing restores recall, 12/18); G2 Q2 in the MVTec amendment group (0/2); W8 C3 (two-sided detection of alarm-rate drops, 1/5); W1 budget closure in 3 of 12 cells; G1 gate equivalence on MVTec (margin exceeded) and KSDD2 (inconclusive).
