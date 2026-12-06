"""Phase 4: ablation. Each component alone and together (proposal 6.2).

  none            = baseline_lightgbm      (phase 2: single stage, all features)
  FS only         = ablation_fs_only       (single-stage LightGBM, selected features)
  cascade only    = ablation_cascade_only  (two stages, all features)
  both            = cascade_fs_tree        (phase 3: two stages, selected features)

All three ratio test sets are used, so this also feeds the attack-ratio study (RQ3).
Run:  python -m src.run_ablation   (after phase 2 and phase 3)
"""
import ast
import sys
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from src.cascade import Cascade, lgbm_params, fit_stage2
from src.config import SEED, RATIOS, RESULTS, TYPE
from src.energy import measure_training
from src.features import get_ranking, top_k
from src.results import split_xy, log_model, remove_models
from src.split import load_split

np.random.seed(SEED)
MIN_RECALL = 0.99


class SelectedLGBM:
    """Wrapper so predict() takes the full feature array and keeps only the selected columns."""
    def __init__(self, model, idx):
        self.model, self.idx = model, idx

    def predict(self, X):
        return self.model.predict(X[:, self.idx])


def main():
    train, val = load_split("train"), load_split("val")
    classes = sorted(train[TYPE].unique())
    normal_idx = classes.index("normal")
    Xtr, ytr = split_xy(train, classes)
    Xva, yva = split_xy(val, classes)
    tests = {r: split_xy(load_split(f"test_{r}"), classes) for r in RATIOS}
    names = [c for c in train.columns if c not in ("label", TYPE)]
    params = lgbm_params()

    exp = pd.read_csv(RESULTS / "experiments.csv")
    k = int(exp[exp.model == "cascade_fs_tree"].iloc[0]["n_features"])
    depth = ast.literal_eval(exp[exp.model == "cascade_fs_tree"].iloc[0]["settings"])["depth"]
    idx = [names.index(f) for f in top_k(get_ranking(), k)]
    all_idx = list(range(len(names)))
    only = sys.argv[1] if len(sys.argv) > 1 else "all"      # "fs", "cascade" or "all"
    remove_models(["ablation_fs_only"] * (only in ("fs", "all"))
                  + ["ablation_cascade_only"] * (only in ("cascade", "all")))

    # --- feature selection only: one LightGBM on the k selected features
    def make_fs():
        return LGBMClassifier(random_state=SEED, n_jobs=1, verbose=-1, **params).fit(Xtr[:, idx], ytr)

    if only in ("fs", "all"):
        cost = measure_training(make_fs)
        log_model("ablation_fs_only", {"k": k, **params}, SelectedLGBM(make_fs(), idx), tests,
                  classes, cost, n_features=k)
    if only == "fs":
        return

    # --- cascade only: two stages on ALL features
    def make_cascade():
        return Cascade(all_idx, normal_idx, "tree", depth, None).fit(Xtr, ytr, params)

    cost = measure_training(make_cascade)
    c = make_cascade()
    thr = c.tune_threshold(Xva, yva, MIN_RECALL)
    log_model("ablation_cascade_only",
              {"stage1": "tree", "depth": depth, "k": len(names), "threshold": round(thr, 5),
               "min_recall_val": MIN_RECALL, "stage2": params},
              c, tests, classes, cost, n_features=len(names))


if __name__ == "__main__":
    main()
