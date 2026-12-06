# Green IDS: Energy-Aware Cascaded Intrusion Detection for Smart Home IoT Gateways

University Green Computing project (UIU, Section G, five students).
**Source of truth:** `docs/Energy-Aware Cascaded Intrusion Detection for Smart Home IoT Gateways.pdf`
(approved proposal). Do not change the research design (methodology, RQs, baselines, metrics) without asking the user.

## What the project does
A smart-home gateway IDS runs 24/7, so per-prediction energy matters. We build a **cascade**:
1. Feature selection (mutual information + RF importance) -> about 10-15 features.
2. Stage 1: shallow Decision Tree (depth 4-6), normal vs suspicious, threshold tuned for very high recall (Isolation Forest tested as alternative).
3. Stage 2: LightGBM multiclass attack classifier, run only on flows Stage 1 flags.
4. Optional: ONNX / Treelite export.

Research questions: RQ1 energy saved by feature selection and cascade (separately and together); RQ2 detection (recall) lost; RQ3 how the benefit changes with attack share.

Baselines: MLP (heavy), large Random Forest (heavy), LightGBM (single stage), Decision Tree (single stage), proposed cascade. Ablation: feature selection only, cascade only, both. Main contribution: energy vs macro-F1 Pareto front over a grid of Stage 1 threshold, number of features, tree depth.

## Dataset
`data/train_test_network.csv`: ToN-IoT network subset, 211,043 rows, 44 columns.
Labels: `label` (0 normal, 1 attack) and `type` (normal + 9 attack classes: backdoor, ddos, dos, injection, password, scanning, ransomware, xss, mitm).

Known issues (must be handled in cleaning):
- ~20,569 exact duplicate rows: drop **before** splitting.
- Leakage columns to drop: `src_ip, dst_ip, src_port, dst_port, dns_query, http_uri, http_user_agent, ssl_subject, ssl_issuer, weird_addl`.
- `"-"` means missing in many columns; some columns are >99% `"-"`.
- First column name has a BOM character (read with `encoding="utf-8-sig"` and strip names).
- ~76% of raw rows are attacks. Test sets are resampled to normal:attack = 50:50, 90:10, 99:1 by **undersampling attacks**.
- `mitm` has only ~1,000 rows (rare class: report per-class metrics carefully).

Known limitation (decision: keep, report in the paper): after dropping IP/port columns, 97,006 rows share an identical feature vector with another row, and 20,086 of 38,095 test rows (53%) match a train row exactly. Accuracy will be inflated. Do not dedup on features unless the user asks.
The 99:1 test set has only 84 attacks (1 mitm), so per-class metrics there are noisy.

## Rules for the whole project
- Python, pandas, scikit-learn, LightGBM, CodeCarbon, psutil, matplotlib.
- Split **once** into train/val/test (60/20/20, stratified, fixed `random_state`) and save to `data/processed/`. Every later experiment loads these saved splits.
- The test set is never used for tuning. Validation is used for thresholds and hyperparameters only.
- One shared energy function in `src/energy.py`: CodeCarbon `OfflineEmissionsTracker(country_iso_code="BGD")`.
  Report inference energy in **joules per 1,000 flows**, latency in **ms per flow**, CO2 in **grams**.
  Measure training and inference separately. Repeat each measurement **10 times**, report mean and std.
  Loop the prediction enough times for a stable reading, then divide.
- Append every experiment as one row to `results/experiments.csv`:
  model, settings, ratio, accuracy, precision, recall, macro F1, Stage 1 miss rate, energy, latency, model size KB, CO2.
- Set random seeds everywhere (one `SEED` constant in `src/config.py`).
- Keep code simple and commented so five students can read and present it.
- Measure with background programs closed and the laptop on mains power.

## Folder structure
```
CLAUDE.md
README.md
docs/               proposal PDF
data/
  train_test_network.csv   raw data (never edited)
  processed/               saved splits and ratio test sets
src/                reusable code (config, data prep, energy, models, metrics)
notebooks/          exploration only
results/            CSV outputs (experiments.csv, ...)
figures/            plots
tests/              small tests (e.g. energy function)
```

## Project status (all phases run)
Run order: `python -m src.data_prep`, `src.split`, `src.run_baselines`, `src.features`, `src.run_cascade`,
`src.run_ablation`, `src.remeasure` (re-measures every model in one session and reruns the grid), `src.run_stage2_sweep` (extension: smaller Stage 2), `src.analyze`, `src.plots`.
Results and written answers to RQ1-RQ3: `results/FINDINGS.md`. Figures (Times New Roman, PNG + PDF): `figures/`.
Energy readings drift between sessions: only compare models measured in the same session (see `results/drift_check.csv`).
