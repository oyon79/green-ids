"""Phase 5: grid over Stage 1 threshold, number of features and Stage 1 tree depth (proposal 6.4).

Each configuration = one point of inference energy vs macro F1, measured on the 90:10 test set
(the most home-like ratio). The Stage 1 threshold is varied through the validation recall target:
the threshold is the largest value that still flags at least that share of validation attacks.
Run:  python -m src.run_pareto            (skips configurations already in experiments.csv)
      python -m src.run_pareto --fresh    (deletes old grid rows first)
"""
import sys
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from src.cascade import Cascade, lgbm_params, fit_stage2
from src.config import SEED, RESULTS, TYPE
from src.features import get_ranking, top_k
from src.results import split_xy, log_model, remove_models, EXPERIMENTS_CSV
from src.split import load_split

np.random.seed(SEED)
KS = (10, 12, 15)                         # number of selected features
DEPTHS = (4, 5, 6)                        # Stage 1 tree depth
RECALL_TARGETS = (0.80, 0.90, 0.95, 0.99, 0.999)
RATIO = "90_10"


def main():
    train, val = load_split("train"), load_split("val")
    classes = sorted(train[TYPE].unique())
    normal_idx = classes.index("normal")
    Xtr, ytr = split_xy(train, classes)
    Xva, yva = split_xy(val, classes)
    tests = {RATIO: split_xy(load_split(f"test_{RATIO}"), classes)}
    names = [c for c in train.columns if c not in ("label", TYPE)]
    ranking, params = get_ranking(), lgbm_params()

    # Reference model for paired measurements: the single-stage LightGBM baseline.
    ref_model = LGBMClassifier(random_state=SEED, n_jobs=1, verbose=-1, **params).fit(Xtr, ytr)
    exp = pd.read_csv(EXPERIMENTS_CSV)
    ref_nominal = exp[(exp.model == "baseline_lightgbm") & (exp.ratio == RATIO)].iloc[0].energy_j_per_1000
    ref = (ref_model.predict, tests[RATIO][0])

    if "--fresh" in sys.argv:
        remove_models(["grid_cascade"])
    done = set()
    if EXPERIMENTS_CSV.exists():
        old = pd.read_csv(EXPERIMENTS_CSV)
        done = set(old[old.model == "grid_cascade"]["settings"])

    for k in KS:
        idx = [names.index(f) for f in top_k(ranking, k)]
        stage2 = fit_stage2(Xtr[:, idx], ytr, normal_idx, params)      # one per k
        for depth in DEPTHS:
            c = Cascade(idx, normal_idx, "tree", depth, stage2).fit(Xtr, ytr)
            seen = set()
            for target in RECALL_TARGETS:
                thr = c.tune_threshold(Xva, yva, target)     # exact value is used by the model
                if round(thr, 6) in seen:    # different targets can give the same threshold: skip repeats
                    continue
                seen.add(round(thr, 6))
                settings = {"k": k, "depth": depth, "threshold": round(thr, 6), "recall_target_val": target}
                if str(settings) in done:
                    continue
                log_model("grid_cascade", settings, c, tests, classes, None, n_features=k,
                          ref=ref, ref_nominal=ref_nominal)


if __name__ == "__main__":
    main()
