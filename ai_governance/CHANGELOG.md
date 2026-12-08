# CHANGELOG

## v0.1.1 – 2026-12-08 (audit done with AI assistance, see `ai_governance/`)

Every change is marked `[MODIF]` in `notebooks/Projet_ML.ipynb`. The previous version is kept in `notebooks/archive/Projet_ML_v0.1.ipynb` for comparison.

| # | Where | Change | Why (AI_AUDIT ref.) |
|---|---|---|---|
| 1 | §0 config | `import io` added | `_parse_secom` raised NameError on a fresh kernel (#4) |
| 2 | §0.1 loading | `load_secom()` reads `../data/` first, UCI download only as fallback; integrity `assert` | Offline, deterministic runs (#4) |
| 3 | §0 config | `EVALUATE_ON_TEST = False` | Test set was scored on every run (#3) |
| 4 | §0 config | `QUICK_MODE`, global seeds, library versions printed | Reproducibility; fast iteration without changing official results |
| 5 | §1.2 | Benjamini-Hochberg FDR on the 123 Fisher tests; §1.8 justification rewritten | Raw p<0.01 count was compatible with chance (#2) |
| 6 | §2 table | Dev set size corrected (1 253 units / 83 fails) | Full-dataset figures were shown (#9) |
| 7 | §2.1 | `conditional_threshold_eval`, `summarize_nested` | Threshold was chosen and evaluated on the same OOF scores (#1) |
| 8 | §5.5 bis (new) | In-sample vs nested operating point, baseline and AutoML | Honest estimate for objective O3 (#1) |
| 9 | §5.9 (new) | Experiment: HistGradientBoosting with native NaN vs median imputation | Hypothesis test (does imputation discard signal?), paired corrected t-test |
| 10 | §6 | Objectives table completed with O3, O4, O5 | They were computed but not reported (#9) |
| 10b | §5.5, §6 | O2 verdict now requires gain > 1 σ **and** p < 0.05 | Protocol §6 criterion was not applied (#5) |
| 10c | §4.2 `l1_logreg` | `max_iter = 1000` by default | L1 selector did not converge (#6) |
| 11 | exports | `conditional_threshold_eval.csv`, `experiment_hgb_nan.csv` | Traceability |
| 12 | archive | Mandatory structure (`requirements.txt`, `notebooks/`, `report/`, `ai_governance/`), pinned versions | Brief §2, rubric §3 (#8) |
