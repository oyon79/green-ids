# Green IDS: Energy-Aware Cascaded Intrusion Detection for Smart Home IoT Gateways

University Green Computing project (UIU, Section G, five students).

A smart-home gateway runs its intrusion detection system 24/7, so the energy spent on each prediction matters.
This project builds and evaluates a **two-stage cascade** that spends energy only on suspicious traffic, and measures how much
energy it saves and how much detection performance it gives up.

Approved proposal (source of truth): `docs/Energy-Aware Cascaded Intrusion Detection for Smart Home IoT Gateways.pdf`

## Contents
[Method](#method) · [Dataset](#dataset) · [Energy measurement](#energy-measurement) · [Results at a glance](#results-at-a-glance) ·
[Setup](#setup) · [Reproduce](#reproduce) · [Repository layout](#repository-layout) · [Output files](#output-files) ·
[Project rules](#project-rules) · [Limitations](#limitations)

## Method

1. **Feature selection**: mutual information plus Random Forest importance, averaged ranks, about 10-15 features (12 used).
2. **Stage 1**: a shallow Decision Tree (depth 4-6) separates normal from suspicious traffic. Its threshold is tuned on the
   validation set for very high attack recall (at least 99%). Isolation Forest was tested as an alternative.
3. **Stage 2**: a LightGBM multiclass classifier, trained on attack rows only, runs only on flows that Stage 1 flags.
4. Flows Stage 1 does not flag are final "normal".

### Research questions
- **RQ1**: How much energy do feature selection and the cascade save, separately and together?
- **RQ2**: How much detection performance (recall, macro F1) is lost?
- **RQ3**: How does the benefit change with the share of attack traffic?

### Baselines and ablation
- Baselines: MLP, large Random Forest, LightGBM (single stage), Decision Tree (single stage), proposed cascade.
- Ablation: feature selection only, cascade only, both.
- Trade-off: energy vs macro F1 Pareto front over a grid of Stage 1 threshold, number of features and tree depth.

## Dataset

`data/train_test_network.csv`: ToN-IoT network subset, 211,043 rows, 44 columns. Labels: `label` (0 normal, 1 attack) and
`type` (normal plus 9 attack classes: backdoor, ddos, dos, injection, password, scanning, ransomware, xss, mitm).
The raw file is never edited.

Cleaning (`src/data_prep.py`):
- Read with `utf-8-sig` (the first column name has a BOM) and strip column names.
- Drop exact duplicate rows **before** splitting (211,043 to 190,474).
- Drop leakage columns: `src_ip, dst_ip, src_port, dst_port, dns_query, http_uri, http_user_agent, ssl_subject, ssl_issuer, weird_addl`.
- `"-"` is kept as its own category; categorical columns are ordinal-encoded.

Splitting (`src/split.py`): one stratified 60/20/20 split (seed 42) saved to `data/processed/`. Every experiment loads these
saved splits. The test set is never used for tuning. Test sets are resampled to normal:attack of **50:50, 90:10 and 99:1**
by undersampling attacks.

## Energy measurement

One shared function set in `src/energy.py` (CodeCarbon `OfflineEmissionsTracker`, `country_iso_code="BGD"`):
- Inference energy in **joules per 1,000 flows**, latency in **ms per flow**, CO2 in **grams**.
- Training and inference are measured separately.
- Each measurement is repeated **10 times** (mean and standard deviation). Prediction is looped for at least 3 seconds per
  repeat and the result is divided down, because one pass is too fast to read.
- All inference runs single-threaded (`n_jobs=1`).

For best results, close background programs and use mains power while measuring.

## Results at a glance

Inference energy (J per 1,000 flows) / macro F1 on the test sets (same measurement session):

| Model | 50:50 | 90:10 | 99:1 |
|---|---|---|---|
| Decision Tree | 0.006 / 0.942 | 0.005 / 0.889 | 0.004 / 0.706 |
| MLP | 0.309 / 0.874 | 0.324 / 0.814 | 0.308 / 0.596 |
| Random Forest (large) | 1.177 / 0.946 | 0.734 / 0.911 | 0.649 / 0.770 |
| LightGBM, single stage | 2.169 / 0.949 | 2.265 / 0.909 | 2.259 / 0.759 |
| Feature selection only | 2.173 / 0.946 | 2.145 / 0.910 | 2.165 / 0.740 |
| Cascade only | 0.974 / 0.933 | 0.237 / 0.845 | 0.078 / 0.562 |
| **Cascade + feature selection (proposed)** | 1.010 / 0.938 | 0.233 / 0.854 | 0.068 / 0.569 |
| Cascade + FS, Isolation Forest Stage 1 | 1.560 / 0.740 | 1.306 / 0.476 | 1.241 / 0.198 |

Key findings (details and caveats in [`results/FINDINGS.md`](results/FINDINGS.md)):
- **RQ1**: The cascade saves 53%, 90% and 97% of energy versus single-stage LightGBM at 50:50, 90:10 and 99:1.
  Feature selection alone saves essentially nothing for LightGBM, because its cost depends on trees and classes, not input width.
- **RQ2**: Attack recall stays at 99% or higher (Stage 1 miss rate under 1%). Macro F1 drops 1.2, 5.5 and 19 points,
  mostly because of Stage 1 false alarms.
- **RQ3**: The saving grows as attacks get rarer, tracking the share of traffic sent to Stage 2 (50.7%, 11.9%, 3.2%).
- **Honest caveat**: a single depth-20 Decision Tree uses far less energy than the cascade and has higher macro F1 on this data.
- **Extension (beyond the proposal)**: shrinking Stage 2 to 50 trees and 15 leaves cuts cascade energy about 74% at 90:10
  with unchanged macro F1.

Figures are in `figures/` (PNG and PDF, Times New Roman): Pareto front, ratio study, ablation, Stage 2 share and miss rate,
feature ranking.

## Setup

Requires Python 3.10 or newer.

```powershell
pip install -r requirements.txt
```

Place the raw dataset at `data/train_test_network.csv`.

## Reproduce

Run from the repository root, in this order:

```powershell
python -m src.data_prep           # clean the data
python -m src.split               # split once, build the ratio test sets
python -m src.run_baselines       # MLP, Random Forest, LightGBM, Decision Tree
python -m src.features            # feature ranking and selection
python -m src.run_cascade         # proposed cascade, Isolation Forest variant
python -m src.run_ablation        # feature selection only, cascade only
python -m src.remeasure           # re-measure all models in one session and rerun the grid
python -m src.run_stage2_sweep    # extension: smaller Stage 2
python -m src.analyze             # RQ1-RQ3 tables
python -m src.plots               # figures
```

Run the tests with `python -m pytest tests`.

## Repository layout

```
README.md
CLAUDE.md
requirements.txt
docs/               proposal PDF
data/
  train_test_network.csv   raw data (never edited)
  processed/               saved splits and ratio test sets (not in git)
src/                reusable code: config, data prep, split, energy, features, cascade, runners, analysis, plots
notebooks/          exploration only
results/            CSV outputs (experiments.csv, tables), logs, FINDINGS.md
figures/            plots (PNG and PDF)
tests/              small tests (e.g. energy function)
```

Every experiment is appended as one row to `results/experiments.csv` (model, settings, ratio, accuracy, precision, recall,
macro F1, Stage 1 miss rate, energy, latency, model size, CO2, and extra columns). `SEED` (42) is set once in `src/config.py`.

## Output files

| File | Content |
|---|---|
| `results/FINDINGS.md` | Written answers to RQ1-RQ3, data summary, trade-off analysis, limitations, extension |
| `results/rq_tables.md` | All result tables in one place (generated by `src.analyze`) |
| `results/experiments.csv` | Every experiment, one row each |
| `results/all_models_table.csv`, `rq1_rq2_ablation_table.csv`, `rq3_ratio_table.csv`, `ext_stage2_table.csv` | Tables as CSV |
| `results/pareto_points.csv` | Grid configurations and Pareto-front flags |
| `results/baseline_tuning.csv`, `cascade_tuning.csv`, `stage2_sweep_tuning.csv`, `feature_ranking.csv` | Validation tuning and feature ranking |
| `results/drift_check.csv`, `experiments_first_pass.csv` | Energy drift checks and the first-pass backup |
| `figures/` | Publication figures (PNG and PDF) |

## Limitations

1. **Energy is an estimate.** On Windows, CodeCarbon has no hardware power counter and estimates from CPU load and TDP.
   Compare models only within one session; readings drift between sessions (about 25%, see `results/drift_check.csv`).
2. **Duplicate feature rows.** After dropping IP and port columns, 53% of test rows match a train row exactly, so absolute
   accuracy is inflated for every model. This was kept on purpose and is reported.
3. **The 99:1 test set has only 84 attacks** (1 mitm), so its macro F1 and per-class numbers are noisy. `mitm` has only about
   1,000 rows overall.
4. **Training energy is noisy** and should not be used for conclusions.
5. Single seed, single machine, no Raspberry Pi check, and ONNX/Treelite compression not done.

## Project rules

- Libraries: Python, pandas, scikit-learn, LightGBM, CodeCarbon, psutil, matplotlib.
- Split once (60/20/20, stratified, fixed seed); every experiment loads the saved splits; the test set is never used for tuning.
- Validation is used only for thresholds and hyperparameters.
- One `SEED` constant in `src/config.py`; seeds are set everywhere.
- Keep code simple and commented so all five students can read and present it.
- The research design (methodology, RQs, baselines, metrics) follows the approved proposal and should not change without team agreement.
- Only compare energy readings taken in the same session (see `results/drift_check.csv`).
- Known data detail: 97,006 rows share an identical feature vector with another row after dropping IP and port columns.
  We decided to keep them and report the effect; do not deduplicate on features unless the team decides to.

## Team

United International University (UIU), Section G. Green Computing course project.

| # | Name | Student ID |
|---|---|---|
| 1 | Muhammad Yeakub | 0112231003 |
| 2 | Md. Sahriar Hossain | 0112230969 |
| 3 | Madhobi Akter Munni | 0112230481 |
| 4 | MD SHAKIB AHMED | 0112230862 |
| 5 | Mahir Ahmed | 0112230768 |
