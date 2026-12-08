# PROMPT_LOG – AI interactions that shaped decisions

The brief asks for 4–6 entries, at least one per student, showing how we constrained the LLM (data schema, leakage boundaries, statistical assumptions, fallback tests) and how we moved from a bare prompt to a constrained one.

Status: LOGGED means the interaction really happened and the prompt is copied as sent. TO RUN means the constrained prompt is written but the owner still has to send it, paste a summary of the answer and say what was kept or rejected. A TO RUN entry is never presented as if it had been run.

---

## P1 – First model and guideline compliance (bare prompt) – LOGGED

- Date / tool: 2026-12-08, Claude (claude.ai, session with code execution)
- Author: Celine
- Decision at stake: build the first model (Step 2) and bring the archive in line with the guidelines.
- Prompt (as sent, in French):
  > crée moi un premier modèle en prenant en compte les 3 documents ci-joint. toutes les guidelines doivent être respectées. experimente avec le modele et modifie le ProjetML.zip si besoin, mais ajoute et spécifie ce que tu as changé en commentaire très bref et concis. Explique nous le code ligne par ligne en parallèle
- Attachments: `Projet_ML.zip` (notebook v0.1 + SECOM data), `Project-Guidelines-ML-2026.pdf`, `PROJECT_BRIEF__GOVERNANCE_POLICY.pdf`.
- What was wrong with the prompt: it is a bare prompt. No schema, no metric, no leakage boundary, no statistical assumption. The rubric uses exactly this kind of prompt ("Build a model for this CSV") as its failing example.
- What the AI did: ran the notebook, checked it against both PDFs, made the v0.1.1 changes marked `[MODIF]`, reorganised the archive, drafted the governance files and a page explaining the code line by line.
- What was checked afterwards: the final `notebooks/Projet_ML.ipynb` was re-run from a clean Python 3.13 environment and its numbers compared with `AI_AUDIT.md` (see the check lines there).
- Next iteration: P2–P5 split the same request into constrained prompts, one decision each.

---

## P2 – Missingness feature and multiple testing (M1) – TO RUN (owner: Emma)

```
Context: SECOM, 1 253 dev units × 590 float sensors, target fail ∈ {0,1}, prevalence 6.6 %.
Test set (314 units) is locked: do not use it.
Task: decide whether "number of missing values per unit" is justified as a feature.
Constraints:
1. For each sensor with 1 %–99 % missing values, run Fisher's exact test (missing × fail).
   Report raw p-values AND Benjamini-Hochberg q-values; state how many raw p<0.01 are expected by chance.
2. Assumptions to check: independence of units (timestamps — is there temporal clustering?), expected cell counts.
3. Fallback if no q < 0.05: keep the feature only as a hyper-parameter (on/off) of the CV search; do not claim it is informative.
4. Do not fit anything on the full dataset; EDA uses dev only.
Output: a table (sensor, p, q) and one sentence of conclusion with its uncertainty.
```
- Answer summary / kept / rejected: _(Emma, after running it)_

---

## P3 – Decision threshold without optimism (M2) – TO RUN (owner: Celine)

```
Context: binary classifier scores, prevalence 6.6 %, business target recall ≥ 0.60.
Task: choose the decision threshold AND estimate recall/precision at that threshold.
Constraints:
1. The threshold must never be chosen on the data used to report its performance.
   Use nested CV: inner OOF on the training fold → threshold; apply it unchanged on the outer validation fold.
2. Report mean ± sd over outer folds and the share of folds where recall ≥ 0.60.
3. Same folds for every model (paired comparison); seeds fixed.
4. Fallback: if recall varies by more than ±0.15 across folds, say that the operating point is unstable and propose a cost-based threshold instead.
Output: code using scikit-learn 1.6.1 only, plus a 3-line interpretation.
```
- Answer summary / kept / rejected: _(Celine, after running it)_

---

## P4 – Benchmarks and literature figures (M3) – TO RUN (owner: Celine)

```
Task: list published SECOM results to use as benchmarks.
Constraints:
1. Give only papers you can cite with authors, year and venue; give the URL or DOI. If unsure, say "unknown" — do not invent.
2. For each result say whether preprocessing was fitted before or after the split (leakage risk), the imbalance method, and whether metrics are minority-class or overall.
3. Separate minority-class metrics (recall, precision of fail) from global metrics (accuracy, macro-F1) — never compare them.
4. We will verify every figure against the source PDF before using it.
Output: a table; one row per study.
```
- Answer summary / kept / rejected: _(Celine, after running it. The v0.1 table already matched the NHSJS 2026 source when we checked it; the primary papers still have to be read.)_

---

## P5 – AutoML search space and model selection (M4) – TO RUN (owner: Théophile)

```
Context: SECOM dev set (1 253 × 590, 83 fails), RepeatedStratifiedKFold(5, 3, seed 42), primary metric average_precision.
Task: review our RandomizedSearchCV space (prep + selector + 8 model families) and the 1-SE selection rule.
Constraints:
1. Every transformer (imputer, scaler, correlation filter, selector, SMOTE) must stay inside the Pipeline; flag anything fitted outside.
2. Name the bias of choosing the best of many configs on the same folds (winner's curse) and propose an unbiased estimate (nested CV) with its compute cost on 2 CPUs.
3. Check solver convergence warnings (liblinear L1) and propose settings.
4. Do not touch the test set.
Output: list of issues ranked by impact on the reported AP, with the fix for each.
```
- Answer summary / kept / rejected: _(Théophile, after running it)_
