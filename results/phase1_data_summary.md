# Phase 1 data summary
Raw 211,043 rows x 44 cols -> drop 20,569 exact duplicates -> 190,474 rows -> drop 10 leakage cols -> 32 features + label + type.
Splits (stratified on type, SEED=42): train 114,284 / val 38,095 / test 38,095.
Ratio test sets (all 8,408 test normals kept, attacks undersampled): 50:50 = 16,817 rows (8,409 attacks); 90:10 = 9,344 (936); 99:1 = 8,492 (84).
mitm: 625 train / 208 val / 208 test; 59 / 7 / 1 in the 50:50 / 90:10 / 99:1 test sets.
Open issue: 97,006 rows share identical feature vectors with another row (after dropping IP/ports); 20,086 of 38,095 test rows match a train row exactly.

Decision: identical feature rows are kept and must be reported as a limitation.
