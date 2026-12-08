# `code/` Directory Guide

This directory contains the 29 self-contained Python scripts and bundled data (`data/`) supporting all experiments, figures, and interval-arithmetic verifications in the manuscript. Run all commands from the repository root; see the root [`README.md`](../README.md) for the full reproduction guide.

## Shared Modules
- `circle_two_means.py` — Exact $O(n^2)$ global 2-means readout on the unit circle (Appendix C.2).
- `interval_core.py` — 40-digit outward-rounded integer interval arithmetic routines (Appendices C & D.1).
- `fixed_image_events.py` — Fixed eight-image Digits witness definitions (Appendix D.1).
- `paper_figure_style.py` — Shared publication figure palette and styling.
- `test_circle_solver.py` — Independent unit tests for `circle_two_means.py`.

## Analytical Witness & Geometry (Sections 3.2, 4; Table 1; Figure 3; Appendices A & C)
- `verify_witness_intervals.py` — 40-digit rational interval verification of the eight-object witness (Table 1).
- `verify_core.py` — Numerical verification of the eight-object witness and parameter model.
- `plot_explanatory_figures.py` — Generates Figure 3 (`figures/reversal_mechanism.pdf`).
- `check_structural_limits.py` — Numerical checks for acute-angle reference geometry and consensus depth (Appendix A).

## Real Multi-View Benchmarks & Strict Witnesses (Section 6.1; Tables 2 & 6; Appendices D.1 & D.3)
- `search_exact_digits.py` / `search_larger_tasks.py` — Digits G/L/O view construction and fixed-budget screening.
- `audit_general_digits.py` / `complete_digit_scale_batches.py` — Digits rows of Table 2.
- `run_general_reversal.py` / `verify_general_reversal.py` — 3Sources & MSRC-v1 rows of Table 2 and exhaustive verification.
- `search_native_strict.py` / `verify_native_strict.py` — Screening and 40-digit verification of the 5 native strict witnesses.
- `verify_event_intervals.py` / `path_diagnostics.py` — 40-digit verification of the 3 Digits L strict witnesses and continuous paths.
- `verify_kernel_witnesses.py` — Reproduces the large-sample MNIST test-set 5/9 ($n=512$) natural reversal witness (Section 6.1).
- `verify_class_pair_scale.py` — Cross-scale Digits class-pair-balanced sampling (Table 6).
- `analyze_positive_gap_reversals.py` — Positive-gap reversal path and local linear zero-crossing diagnostics.

## Controlled Two-Factor Pixel Interventions (Section 6.2; Table 3; Figure 6; Appendix D.2)
- `run_two_factor_intervention.py` — Full factorial ($n=128,512,1024$), out-of-sample disjoint digits 4/5, and 4 ablations.
- `summarize_two_factor_intervention.py` — Table 3 summary and Figure 6 (`figures/two_factor_intervention.pdf`).
- `verify_two_factor_intervention.py` — Independent verification of tensor spectrum, readouts, and paths.

## Identifiability Controls, 50-Digit Verification & Positive Coverage (Sections 6.2–6.3; Tables 4 & 5; Figures 5 & 7; Appendix E.2.4)
- `run_v26_identifiability_suite.py` — Phase diagram (Figure 5), signed-cycle controls, dense perturbations (Figure 7), and value-neutrality checks.
- `run_e3_full_upgrade.py` — Table 4 (top panel, $r=k=2$) and 50-digit `mpmath` interval verification (9,451 dyadic sub-triangles).
- `run_e3_centered_gram_r1.py` — Table 4 (bottom panel, $r=k-1=1$) and non-uniform weight evaluations.
- `run_e3_positive_coverage.py` — Table 5 positive criterion pass rates vs. Weyl/Davis--Kahan baseline across real binary, real $k=3$, and synthetic $k=3,5$ suites.

## Bundled Data (`data/`)
- `data/operator_pools/` — Six archived real binary operator pools (`.npz`) used by `run_e3_positive_coverage.py`.
- `data/mnist/` — Raw MNIST train/test IDX gzip archives (`.gz`) used by `run_e3_positive_coverage.py` and `verify_kernel_witnesses.py`.
- `data/mnist_59_witness.json` — Fixed 512-object index specification for `verify_kernel_witnesses.py`.
