# Project-ML
SECOM – predicting semiconductor test failures (ML-2026, Group XX)
Emma, Celine, Théophile · ESILV, IRO major · Supervisor: Nédra Mellouli
We try to predict which units of a semiconductor line will fail the end-of-line test, using the UCI SECOM process-sensor data. This is a student research prototype, not a production tool.
What is in the archive
```text
.
├── data/                     raw UCI files (secom.data, secom_labels.data, secom.names)
├── notebooks/
│   ├── Projet_ML.ipynb       main notebook, v0.1.1, executed
│   ├── outputs/              CSV / JSON exports written by the notebook
│   └── archive/              v0.1 and the v0.1.1 release candidate, kept for the audit trail
├── report/
│   ├── Report_Group_XX.docx  report (English)
│   └── README.md
├── ai_governance/
│   ├── CONTRIBUTIONS.md      who owns which module
│   ├── PROMPT_LOG.md         prompts that shaped decisions
│   └── AI_AUDIT.md           problems found in AI-generated code and how we fixed them
├── requirements.txt          pinned versions
└── CHANGELOG.md              v0.1 → v0.1.1
```
Data
UCI SECOM: https://archive.ics.uci.edu/dataset/179/secom
1 567 units, 590 sensor readings, 104 failures (6.6 %).
Original target: `-1` = pass, `+1` = fail (recoded 0/1 in the notebook).
The notebook reads `data/` first and only downloads from UCI if the files are missing.
Running it
Python 3.13 with the versions in `requirements.txt`.
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Then, from the root of the archive:
```bash
jupyter nbconvert --to notebook --execute notebooks/Projet_ML.ipynb \
  --output Projet_ML_executed.ipynb --output-dir notebooks/outputs \
  --ExecutePreprocessor.timeout=7000
```
This writes a separate executed copy, so the original notebook is not overwritten. A full run takes about an hour on two CPU cores. For a quick check, set `QUICK_MODE = True` in §0 (5×1 CV, smaller search); those numbers are not the official ones.
`EVALUATE_ON_TEST` is `False` by default. The test set is meant to be scored once, at the end of the project.
Things to keep in mind when reading the results
The decision threshold is nested inside the cross-validation, but the AutoML model family and hyperparameters were chosen on the whole development set. This is not a full nested CV of the AutoML, so the operating-point figures are conditional and probably a bit optimistic. Full nested CV is planned for v0.2.
The v0.1 notebook printed the test metrics once by mistake (`ai_governance/AI_AUDIT.md`, #3). Nothing was tuned on them.
On a chronological split both models fall to chance level. The process drifts, and random CV does not capture that. Any real use would need time-aware validation, cost-based thresholds, monitoring and people in the loop.
