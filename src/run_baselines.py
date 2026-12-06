"""Phase 2: tune (validation only), train, evaluate and measure the four baselines.

Run:  python -m src.run_baselines
Models: Decision Tree, Random Forest (large), LightGBM, MLP. All use all 32 features and
predict the 10-class attack type. Test sets are used ONLY for the final numbers.
"""
import itertools
import sys
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import SEED, RATIOS, RESULTS, TYPE
from src.energy import measure_inference, measure_training
from src.results import (split_xy, detection_metrics, model_size_kb, append_result,
                         remove_models)
from src.split import load_split

np.random.seed(SEED)

# name -> (builder(params, n_jobs), small grid searched on the validation set)
# Inference always uses n_jobs=1: a home gateway has few cores, and it keeps the comparison fair.
BASELINES = {
    "decision_tree": (
        lambda p, nj: DecisionTreeClassifier(random_state=SEED, **p),
        {"max_depth": [5, 10, 20, None]}),
    "random_forest": (   # "large": hundreds of deep trees
        lambda p, nj: RandomForestClassifier(random_state=SEED, n_jobs=nj, **p),
        {"n_estimators": [100, 300], "max_depth": [None]}),
    "lightgbm": (
        lambda p, nj: LGBMClassifier(random_state=SEED, n_jobs=nj, verbose=-1, **p),
        # lower learning rate + larger leaves keep multiclass boosting stable (the first grid
        # with learning_rate=0.1 diverged: validation macro F1 fell to ~0.33)
        {"n_estimators": [100, 300], "num_leaves": [31], "learning_rate": [0.05],
         "min_child_samples": [20, 100]}),
    "mlp": (             # scaling is part of the model, so its cost is measured too
        lambda p, nj: make_pipeline(StandardScaler(), MLPClassifier(
            random_state=SEED, early_stopping=True, max_iter=100, **p)),
        {"hidden_layer_sizes": [(128, 64), (256, 128, 64)]}),
}


def grid(param_grid):
    keys = list(param_grid)
    return [dict(zip(keys, v)) for v in itertools.product(*param_grid.values())]


def main():
    train, val = load_split("train"), load_split("val")
    classes = sorted(train[TYPE].unique())
    Xtr, ytr = split_xy(train, classes)
    Xva, yva = split_xy(val, classes)
    tests = {r: split_xy(load_split(f"test_{r}"), classes) for r in RATIOS}

    # optional: python -m src.run_baselines lightgbm   (re-run only some models)
    chosen = sys.argv[1:] or list(BASELINES)
    remove_models([f"baseline_{m}" for m in chosen])
    tuning_rows = []
    for name in chosen:
        build, param_grid = BASELINES[name]
        # 1. Tune on the validation set only (macro F1)
        best_p, best_f1 = None, -1
        for p in grid(param_grid):
            f1 = f1_score(yva, build(p, -1).fit(Xtr, ytr).predict(Xva), average="macro")
            tuning_rows.append({"model": name, "params": str(p), "val_macro_f1": f1})
            print(f"[tune] {name} {p} val macroF1={f1:.4f}", flush=True)
            if f1 > best_f1:
                best_p, best_f1 = p, f1
        print(f"[best] {name}: {best_p}", flush=True)

        # 2. Final model with the chosen settings, single-threaded; measure training energy
        make = lambda: build(best_p, 1).fit(Xtr, ytr)
        train_cost = measure_training(make)
        model = make()
        size_kb = model_size_kb(model)

        # 3. Evaluate and measure inference energy on each ratio test set
        for ratio, (Xte, yte) in tests.items():
            row = {"model": f"baseline_{name}", "settings": str(best_p), "ratio": ratio,
                   "stage1_miss_rate": np.nan, "model_size_kb": size_kb}
            row.update(detection_metrics(yte, model.predict(Xte), classes))
            row.update(measure_inference(model.predict, Xte))
            row.update({k: v for k, v in train_cost.items() if k != "n_repeats"})
            append_result(row)
            print(f"[done] {name} {ratio} macroF1={row['macro_f1']:.4f} "
                  f"J/1000={row['energy_j_per_1000']:.3f}", flush=True)
    # keep tuning rows of models that were not re-run
    path = RESULTS / "baseline_tuning.csv"
    new = pd.DataFrame(tuning_rows)
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old["model"].isin(chosen)], new], ignore_index=True)
    new.to_csv(path, index=False)


if __name__ == "__main__":
    main()
