# Findings: energy-aware cascaded IDS (ToN-IoT network subset)

All numbers come from `results/experiments.csv` (one row per model and ratio). Tables: `results/rq_tables.md`,
`results/all_models_table.csv`, `results/pareto_points.csv`. Figures: `figures/` (PNG and PDF).
Energy = CodeCarbon estimate, joules per 1,000 flows, mean of 10 repeats (std in the tables), BGD grid factor.
Reference model for savings: single-stage LightGBM on all features (the fair lightweight baseline).
Detection = 10-class macro F1 on the ratio test sets; "attack recall" = share of real attacks not called normal.

## Setup in one paragraph
Cleaned data: 190,474 rows, 32 features. Split 60/20/20 once (seed 42). Feature selection (mutual information +
Random Forest importance, average rank) keeps 12 features. Cascade: Stage 1 = Decision Tree (depth 6, chosen on
validation) with a threshold giving at least 99% attack recall on validation; Stage 2 = LightGBM trained on attack rows only.
Isolation Forest was tested as an alternative Stage 1.

## Data and splits
- Raw 211,043 rows x 44 columns, minus 20,569 exact duplicates = 190,474 rows, minus 10 leakage columns = 32 features + `label` + `type`.
- Splits (stratified on `type`, seed 42): train 114,284 / val 38,095 / test 38,095.
- Ratio test sets (all 8,408 test normals kept, attacks undersampled): 50:50 = 16,817 rows (8,409 attacks); 90:10 = 9,344 (936); 99:1 = 8,492 (84).
- `mitm`: 625 train / 208 val / 208 test; 59 / 7 / 1 attacks in the 50:50 / 90:10 / 99:1 test sets.
- Open issue, kept on purpose and reported as a limitation: 97,006 rows share an identical feature vector with another row (after dropping IP and ports), and 20,086 of 38,095 test rows match a train row exactly.

## Main results (test sets)

| Model | 50:50 J / F1 | 90:10 J / F1 | 99:1 J / F1 |
|---|---|---|---|
| Decision Tree | 0.006 / 0.942 | 0.005 / 0.889 | 0.004 / 0.706 |
| MLP | 0.309 / 0.874 | 0.324 / 0.814 | 0.308 / 0.596 |
| Random Forest (large) | 1.177 / 0.946 | 0.734 / 0.911 | 0.649 / 0.770 |
| LightGBM, single stage | 2.169 / 0.949 | 2.265 / 0.909 | 2.259 / 0.759 |
| Feature selection only | 2.173 / 0.946 | 2.145 / 0.910 | 2.165 / 0.740 |
| Cascade only (32 features) | 0.974 / 0.933 | 0.237 / 0.845 | 0.078 / 0.562 |
| **Cascade + FS (proposed)** | **1.010 / 0.938** | **0.233 / 0.854** | **0.068 / 0.569** |
| Cascade + FS, Isolation Forest Stage 1 | 1.560 / 0.740 | 1.306 / 0.476 | 1.241 / 0.198 |

## RQ1: How much energy do feature selection and the cascade save?
- **Feature selection alone: about nothing.** Versus LightGBM it changes energy by -0.2%, +5.3% and +4.2% across the three ratios,
  which is inside the run-to-run noise (std 0.04 to 0.38 J). A direct test (pre-sliced columns, same session) gave 2.19 J for 32 features and 2.22 J for 12.
  LightGBM's cost depends on trees x classes, not on the width of the input. Our measurement starts after features exist, so any
  saving from extracting fewer features from raw packets is **not measured** here.
- **Cascade alone: large savings that grow as attacks get rarer:** 55%, 90% and 97% (50:50, 90:10, 99:1).
- **Both together:** 53%, 90% and 97%. Feature selection adds no measurable extra saving on top of the cascade (differences are inside the noise).
- Versus the other baselines at 90:10, the cascade uses 68% less than the large Random Forest and 28% less than the MLP.
  **It uses about 46 times more energy than the single Decision Tree** (0.233 vs 0.005 J).

## RQ2: How much detection performance is lost?
| | 50:50 | 90:10 | 99:1 |
|---|---|---|---|
| Macro F1 change vs LightGBM | -1.2 pts | -5.5 pts | -19.0 pts |
| Attack recall | 99.1% | 99.3% | 100% |
| Stage 1 miss rate | 0.89% | 0.75% | 0% (84 attacks only) |
| Share of traffic sent to Stage 2 | 50.7% | 11.9% | 3.2% |

- Attack recall stays high: Stage 1 meets its recall target, and a miss rate under 1% is what the 99% validation target promised.
- The macro F1 loss is mostly **false alarms**, not misses. Normal flows that Stage 1 flags reach a Stage 2 model that has
  never seen the normal class, so it labels them as some attack type. That lowers precision of the attack classes. At 99:1 about 180 of the
  roughly 268 flows sent to Stage 2 are normal (derived from the share and the 84 attacks).
- **The single Decision Tree beats the cascade on both axes** at every ratio: 50:50 (0.942 vs 0.938 F1), 90:10 (0.889 vs 0.854), 99:1 (0.706 vs 0.569), at about 1/46 to 1/170 of the energy.
- Isolation Forest as Stage 1 is clearly worse: it sends 52 to 75% of traffic to Stage 2, saves only 28 to 45% of energy and collapses macro F1
  (0.74, 0.48, 0.20). The Decision Tree is the right Stage 1.

## RQ3: How does the benefit change with the attack share?
| Attack share | 50% | 10% | 1% |
|---|---|---|---|
| Traffic sent to Stage 2 | 50.7% | 11.9% | 3.2% |
| Cascade energy saving vs LightGBM | 53% | 90% | 97% |

- Saving rises steadily as attacks get rarer, as the proposal predicted. Stage 2 traffic tracks the attack share plus a small false-alarm part.
- **No break-even point was found inside the tested range:** even at 50:50 the cascade saves 53% against LightGBM. The break-even against LightGBM would be near
  the raw dataset's own 78% attack share, which was not measured (on validation, 77.7% of traffic went to Stage 2, so the saving there would be small).
- The cascade never beats the Decision Tree baseline on energy at any ratio, so the "pays off" threshold depends entirely on which single-stage model you compare with.

## Trade-off and Pareto front (90:10)
- 36 grid configurations (3 feature counts x 3 depths x distinct thresholds). Within the grid the front has only three points, all near 0.19 J:
  macro F1 0.785 to 0.868. Best grid point: 12 features, depth 6, threshold 0.979 (recall target 0.95): F1 0.868, miss rate 5.5%, 0.194 J.
  The 99% recall rule (threshold 0.766) gives F1 0.854, miss 0.75%, 0.233 J, which costs about 1.4 F1 points for nine times fewer missed attacks.
- Energy hardly moves with the number of features or the depth; it moves with the **threshold** through the share sent to Stage 2. Pushing recall to 99.9% flags too much
  (12 to 27% of traffic) and lowers F1 through false alarms.
- Including the baselines, the overall front is **Decision Tree then Random Forest**; every cascade configuration is dominated by the Decision Tree.
  `figures/fig_pareto_energy_vs_f1.*` marks both fronts.

## Limitations (must be reported)
1. **Energy is an estimate.** On Windows CodeCarbon has no hardware power counter, so it estimates from CPU load and TDP. Values are good for comparing models in one session, not absolute watts.
2. **Readings drift between sessions** (a reference LightGBM read 1.7 J in the first pass and 2.2 J later; 2.28, 2.19, 2.17 and 1.75 J at the start, middle, before and end of the final session, `results/drift_check.csv`). All models in the table above were re-measured back to back in one session (reference drift under 5%).
   The grid ran later, so each of its points is rescaled with a reference LightGBM measured right before and after (`energy_norm_j_per_1000`); the check point (12 features, depth 6, 99% recall) reproduces the main table (0.233 vs 0.233 J).
   Training energy (`train_energy_j`) was measured in the earlier sessions and is noisy (the same model read 173 J and 254 J); do not use it for conclusions.
3. **Duplicate feature rows:** after dropping IP and port columns, 53% of test rows match a train row exactly, so absolute accuracy is inflated for every model equally.
4. **99:1 test set** has only 84 attacks (1 mitm), so macro F1 and per-class numbers there are very noisy.
5. **The grid front was read off test-set results** to describe the trade-off; no model or threshold was chosen on the test set (the main cascade threshold and depth come from validation).
6. One seed, one machine, no Raspberry Pi hardware check, ONNX/Treelite compression not done (optional in the proposal).

## What this means for the proposal (needs your decision, nothing changed)
The cascade saves a lot against LightGBM, Random Forest and the MLP, but a plain depth-20 Decision Tree is cheaper and more accurate on this data. Options that stay close to the
proposal, none applied yet: (a) report this honestly as the result; (b) replace Stage 2's LightGBM with a lighter model (smaller LightGBM or a Decision Tree) since Stage 2 dominates the cascade's cost;
(c) add a "normal" class to Stage 2 or raise the threshold to cut false alarms. (b) and (c) change the method, so they need your approval.

## Extension (beyond the proposal): smaller Stage 2
Because Stage 2 dominates the cascade's cost, we shrank its LightGBM (10, 25, 50, 100 trees; 15 or 31 leaves). Everything else is unchanged
(12 features, depth-6 Stage 1, 99% validation recall). Each point was measured with a paired reference model, so energy is comparable to the main table.
Rule used on validation: pick the smallest Stage 2 within 0.01 macro F1 of the best, which selects 50 trees and 15 leaves.
Full numbers: `results/ext_stage2_table.csv`, `results/stage2_sweep_tuning.csv`.

| Stage 2 (trees, leaves) | 90:10 J / macro F1 | 50:50 J / macro F1 | 99:1 J / macro F1 |
|---|---|---|---|
| 100, 31 (proposed cascade) | 0.238 / 0.854 | 0.993 / 0.938 | 0.072 / 0.569 |
| **50, 15 (selected)** | **0.063 / 0.856** | **0.236 / 0.926** | **0.021 / 0.581** |
| 10, 15 (smallest) | 0.015 / 0.852 | 0.053 / 0.908 | 0.008 / 0.563 |
| Decision Tree (single stage) | 0.005 / 0.889 | 0.006 / 0.942 | 0.004 / 0.706 |
| LightGBM (single stage) | 2.265 / 0.909 | 2.169 / 0.949 | 2.259 / 0.759 |

- Energy scales almost linearly with trees x leaves. At 90:10 the selected Stage 2 cuts the cascade's energy by about 74% (0.238 to 0.063 J) with no change in test macro F1 (0.854 to 0.856), and 97% less than single-stage LightGBM.
- At 90:10 the macro F1 stays between 0.852 and 0.864 for every Stage 2 size. So the F1 loss versus LightGBM does **not** come from Stage 2 capacity. It comes from Stage 1 false alarms (see RQ2). On 50:50 and in validation, smaller Stage 2 does cost 1 to 3 F1 points.
- The smallest cascade (10 trees) is about 3 times the Decision Tree's energy at 90:10 (0.015 vs 0.005 J), still with lower macro F1 (0.852 vs 0.889). The Decision Tree's lead shrinks from about 46 times to about 3 times in energy but remains on accuracy.
- This is an extension, not part of the approved design. Report it as a sensitivity analysis; the main results above (100 trees, 31 leaves) remain the proposal's configuration.
