# AI_AUDIT – "Catch & Correct" log

The v0.1 notebook was drafted with the help of an LLM. On 2026-12-08 we audited it with Claude (logged in `PROMPT_LOG.md`, P1). For each problem we give the flaw, why it happened, the fix and how we checked the fix. Changed code is marked `[MODIF]` in `notebooks/Projet_ML.ipynb`, and the v0.1 code is in `notebooks/archive/Projet_ML_v0.1.ipynb`.

The AI review was only a starting point. The final notebook was re-run from a clean Python 3.13 environment (CV 5×3, seed 42, `requirements.txt`). The verification lines below come from that run, which is the executed `notebooks/Projet_ML.ipynb` in the archive. The earlier release candidate is kept as `notebooks/archive/Projet_ML_v0.1.1-rc_executed.ipynb`.

---

## #1 – Threshold chosen and evaluated on the same data
- Module / owner: M2, Celine. Severity: high (the O3 headline metric was biased).
- Flaw: `choose_threshold` picked the threshold on the OOF scores, and `metrics_at` then reported recall and precision on the same OOF scores. So recall was ≥ 0.60 by construction, and the table hid how much the operating point moves on new data.
- Why: the threshold is a fitted parameter, but we did not treat it like one. It is the same mistake as tuning hyperparameters on a validation fold and then reporting that fold's score.
- Fix: `conditional_threshold_eval` (§2.1). In each outer fold the threshold comes from an inner OOF on the training part and is applied unchanged to the outer validation fold. §5.5 bis compares both estimates, and O3 is now judged on the nested one. This nests the threshold only, not the whole AutoML (see open issue 1).
- Check (baseline LR, final run):

  | estimate | recall | precision | false-alarm rate | folds with recall ≥ 0.60 |
  |---|---|---|---|---|
  | v0.1 in-sample | 0.651 | 0.100 | 0.414 | 100 % by construction |
  | v0.1.1 nested | 0.607 ± 0.185 | 0.106 ± 0.030 | 0.358 ± 0.039 | 60 % |

  The mean barely moves, but the spread is large and the target is missed in 40 % of folds. The in-sample table could not show that (risk R5).

## #2 – Multiple testing ignored for "informative missingness"
- Module / owner: M1, Emma. Severity: medium (a statistical claim with no support was used to justify a feature).
- Flaw: 123 Fisher exact tests at α = 0.01. The 4 "significant" sensors were taken as proof that missingness predicts failure, and that was the reason for `AddMissingCount`.
- Why: no family-wise or FDR correction. Under H0 you expect about 123 × 0.01 ≈ 1.2 false positives, so 4 is weak evidence.
- Fix: Benjamini-Hochberg correction (`scipy.stats.false_discovery_control`). We rewrote the §1.8 justification: the feature stays only as an on/off option of the search.
- Check: raw p < 0.01: 4; after FDR (q < 0.05): 0. Mean missing rate 4.61 % for passes and 4.22 % for fails. In the HPO effect table `miss_count__active` makes almost no difference (mean AP 0.171 when on vs 0.169 when off).

## #3 – Locked test set scored at every run
- Module / owner: M2, Celine. Severity: high (data snooping, against the §6 protocol).
- Flaw: `EVALUATE_ON_TEST = True` was the default, so every re-run printed the test metrics. Any choice made after seeing them would be informed by the test set.
- Why: a default value that contradicted our own protocol ("test used once, week 4").
- Fix: default set to `False`; the annex explains how to unlock it once. The v0.1 outputs had already shown the test metrics once. We say so in the report (Section 3.1) and nothing was tuned on them.
- Check: the final run prints "Test set verrouillé (EVALUATE_ON_TEST = False)" and no test metric appears anywhere in the notebook.

## #4 – Notebook would not run from a clean kernel
- Module / owner: M1, Emma. Severity: high for the reproducibility criterion.
- Flaw: (a) `_parse_secom` uses `io.StringIO` but `io` was never imported, so a fresh kernel raised `NameError`; the saved v0.1 outputs must have come from a kernel with hidden state. (b) The data were always downloaded from UCI, even though `data/` was in the zip.
- Why: the code had never been run end to end from a clean kernel, and it depended on the network.
- Fix: `import io`. `load_secom()` reads `../data/` first and only downloads as a fallback. An assert checks 1 567 × 590 and 104 fails.
- Check: `jupyter nbconvert --execute` in a fresh virtual environment, quick mode first and then the full run. No error in either.

## #5 – O2 declared met without the required significance test
- Module / owner: M4, Théophile. Severity: high (a wrong conclusion given to the reader).
- Flaw: protocol §6 says a model beats the baseline only if the gain is > 1 σ and the corrected t-test is significant. The code only checked the gain. Run 1 printed "→ O2 atteint" with ΔAP = +0.053, σ = 0.032 and p = 0.18.
- Why: the verdict was coded from a summary instead of from the protocol table.
- Fix: `o2_ok = d_ap > base_std and p_ap < 0.05`, used in §5.5 and in the objectives table.
- Check: the final run prints "Δ PR-AUC = +0.053 | σ baseline = 0.032 | p = 0.181 → O2 non atteint", and the §6 table shows O2 as not significant.

## #6 – L1 feature selector did not converge
- Module / owner: M4, Théophile. Severity: medium (the selected sensors were not reliable, which affects O4/O5).
- Flaw: `SelectFromModel(l1_logreg(...))` used liblinear's default `max_iter = 100`. Run 1 logged 42 "Liblinear failed to converge" warnings during HPO.
- Why: `max_iter` was passed to the model family but not to the selector built by the same helper.
- Fix: `l1_logreg` now uses `max_iter = 1000` by default. We tried 5000 first, but the full run went from 32 min to over 85 min and we stopped it.
- Check: the final run logs 21 liblinear warnings, half as many as before. Some remain, so this entry stays partly open: the next step is to try a larger `tol` or a narrower C range for the selector. The selected random forest does not use the L1 selector, so its score is not affected.

## #7 – Baseline C at the edge of the grid (checked, no code change)
- Module / owner: M3, Celine. Severity: low.
- Concern: the 1-SE rule picked `C = 1e-5`, the smallest value in `C_range`. A solution on the edge usually means the grid is too narrow.
- Analysis: when C → 0, the coefficients of a balanced logistic regression become proportional to the gradient at w = 0, which is the difference of class-weighted feature means. The ranking of units, and so the AP, stops changing. The validation curve is flat on the left (AP 0.155 at 1e-5 vs best 0.162 at 3e-1, within 1 SE). A wider grid would not change the AP.
- Decision: no change. To be explained at the oral; it is a likely "what if" question.

## #8 – Library versions not pinned
- Module / owner: M2, Celine. Severity: medium (reproducibility).
- Flaw: no `requirements.txt`. With scikit-learn 1.6.1 and SciPy 1.18, every logistic fit printed `OptimizeWarning: Unknown solver options: iprint`, and results could change between machines without anyone noticing.
- Fix: compatible pinned versions (numpy 2.2.6, pandas 2.2.3, scipy 1.15.3, scikit-learn 1.6.1, matplotlib 3.10.3, joblib 1.4.2), printed at the top of the notebook.
- Check: fresh virtual environment, full run, zero `OptimizeWarning`.

## #9 – Documentation errors (minor)
- Module / owner: M2 / M3, Celine. Severity: low.
- The §2 table gave the development set as "≈ 1 567 units, ≈ 104 defects", which are the full-dataset figures. Correct values: 1 253 / 83.
- O3, O4 and O5 were computed in v0.1 but missing from the §6 objectives table. They are now in it.

---

## Leakage check
All fitted transforms (imputer, scaler, variance and correlation filters, selectors, SMOTE) are inside a `Pipeline` or inside `SMOTEClassifier.fit`, so they are refitted on each training fold. The permuted-label test in §2 backs this up: selecting features before CV gives AP 0.197 on pure noise, selecting inside the pipeline gives 0.104, close to the prevalence of 0.066. EDA that uses the target is done on the development set only. We found no preprocessing leakage.

## Still open (planned for v0.2)
1. Winner's curse: the AutoML keeps the best of about 100 configurations evaluated on the same 15 folds, so its CV AP is optimistic. Fix: nested CV of the whole AutoML (about 5× the compute).
2. Process drift: on a chronological 70/30 split of the development set, AP drops to about 0.075 for both models, which is chance level (prevalence 0.066). Random CV overstates what a model trained on the past would do in production. This is the main failure mode discussed in the report.
3. 9 lbfgs convergence warnings for `logreg_l2` at large C during HPO (confirmed in the final run).
4. Some liblinear warnings left for the L1 selector (see #6).
