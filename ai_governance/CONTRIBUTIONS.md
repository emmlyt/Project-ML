# CONTRIBUTIONS – who owns what

Group XX: Emma, Celine, Théophile.

We split the pipeline into four modules. There are three of us, so Celine owns two of the smaller ones (M2 and M3). Each owner has to be able to explain every line of their module during the 3-minute oral walkthrough, and each of us has at least one entry in `PROMPT_LOG.md` and one in `AI_AUDIT.md`.

## Modules

| Module | Owner | Notebook sections (`notebooks/Projet_ML.ipynb`) | Main code objects | Human design decisions | AI assistance (disclosed) |
|---|---|---|---|---|---|
| M1 – Data loading and EDA | Emma | §0, §0.1, §0.2, §1.1–§1.8 | `load_secom`, `_parse_secom`, test split, missingness / Fisher + BH-FDR, KS drift, correlation, PCA, `preproc_plan` | Split before any EDA that uses the target; FDR correction; which preprocessing steps to propose | Code drafted with an LLM; audited with Claude (AI_AUDIT #2, #4) |
| M2 – Learning and test plan, evaluation tools | Celine | §2, §2.1, §5.5 bis, §6 | `CV`, `SCORING`, leakage demo, `run_cv`, `oof_scores`, `choose_threshold`, `corrected_ttest`, `bootstrap_ci`, `conditional_threshold_eval` | PR-AUC as main metric; 5×3 repeated CV; Nadeau-Bengio test; nested threshold | Code drafted with an LLM; audited with Claude (AI_AUDIT #1, #3) |
| M3 – Baseline and benchmarks | Celine | §3.1–§3.6, §4.1–§4.3 | `baseline_spec`, 1-SE choice of `C`, learning curve, Platt calibration, `SMOTEClassifier`, benchmark pipelines | 1-SE rule; literature comparison at the same operating point | Code drafted with an LLM; literature figures checked against the NHSJS 2026 source (AI_AUDIT #7) |
| M4 – AutoML v0.1 and analysis | Théophile | §5.1–§5.9, §7, exports, test annex | `make_automl_pipeline`, `PREP_SPACE`, `SELECT_SPACES`, `FAMILIES`, `AutoMLv01`, O4/O5, chronological split, error analysis, HGB-NaN experiment | Search space; complexity ranks; 1-SE model choice | Code drafted with an LLM; HGB-NaN experiment added during the Claude audit (AI_AUDIT #5, #6) |

## Shared deliverables

| Deliverable | Responsible | Reviewer |
|---|---|---|
| `requirements.txt`, reproducibility run | Celine | Théophile |
| Report (English), one part per module | everyone | rotating |
| `ai_governance/PROMPT_LOG.md` | everyone (at least 1 entry each) | Emma |
| `ai_governance/AI_AUDIT.md` | everyone (at least 1 entry each) | Théophile |

## Workload

| Student | Code lines owned (approx.) | Report sections | Prompt-log entries | Audit entries |
|---|---|---|---|---|
| Emma | ~320 (§0–§1) | 3.1, 3.2 | P2 | #2, #4 |
| Celine | ~360 (§2–§4, §5.5 bis) + requirements and reproducibility run | 2, 3.3, 4.1, 4.2, 4.3 (operating point, literature) | P1, P3, P4 | #1, #3, #7, #8, #9 |
| Théophile | ~300 (§5, exports) | 3.4, 4.3 (model selection, O4/O5, time test), 4.4 | P5 | #5, #6 |

Sections 1, 5, 6 and 7 of the report were written together.
