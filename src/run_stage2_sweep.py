"""EXTENSION beyond the proposal: how small can the Stage 2 LightGBM get?

Stage 2 dominates the cascade's energy, so we shrink it (fewer trees, fewer leaves) and measure.
Everything else is the proposed cascade (12 features, depth-6 Stage 1 tree, 99% validation recall).
The "selected" size is the smallest Stage 2 whose VALIDATION macro F1 is within 0.01 of the best one.
Each point is measured with a paired reference model (see results.log_model) so readings stay
comparable even if the machine drifts.

Run:  python -m src.run_stage2_sweep
Rows are logged as ext_stage2_<trees>t_<leaves>l in results/experiments.csv.
"""
import ast
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score
from src.cascade import Cascade, fit_stage2, lgbm_params
from src.config import SEED, RATIOS, RESULTS, TYPE
from src.features import get_ranking, top_k
from src.results import split_xy, log_model, remove_models, EXPERIMENTS_CSV
from src.split import load_split

np.random.seed(SEED)
TREES = (10, 25, 50, 100)
LEAVES = (15, 31)
MIN_RECALL = 0.99
TOLERANCE = 0.01          # allowed validation macro-F1 loss when picking the smallest Stage 2


def main():
    train, val = load_split("train"), load_split("val")
    classes = sorted(train[TYPE].unique())
    normal_idx = classes.index("normal")
    Xtr, ytr = split_xy(train, classes)
    Xva, yva = split_xy(val, classes)
    tests = {r: split_xy(load_split(f"test_{r}"), classes) for r in RATIOS}
    names = [c for c in train.columns if c not in ("label", TYPE)]
    base = lgbm_params()

    exp = pd.read_csv(EXPERIMENTS_CSV)
    cas = exp[exp.model == "cascade_fs_tree"].iloc[0]
    k, depth = int(cas.n_features), ast.literal_eval(cas.settings)["depth"]
    idx = [names.index(f) for f in top_k(get_ranking(), k)]

    # reference model for paired energy readings = single-stage LightGBM baseline
    ref_model = LGBMClassifier(random_state=SEED, n_jobs=1, verbose=-1, **base).fit(Xtr, ytr)
    ref_nominal = exp[(exp.model == "baseline_lightgbm") & (exp.ratio == "90_10")].iloc[0].energy_j_per_1000
    ref = (ref_model.predict, tests["90_10"][0])

    # 1. build every size and score it on VALIDATION
    built = []
    for trees in TREES:
        for leaves in LEAVES:
            p = {**base, "n_estimators": trees, "num_leaves": leaves}
            c = Cascade(idx, normal_idx, "tree", depth,
                        fit_stage2(Xtr[:, idx], ytr, normal_idx, p)).fit(Xtr, ytr)
            thr = c.tune_threshold(Xva, yva, MIN_RECALL)
            f1 = f1_score(yva, c.predict(Xva), average="macro")
            built.append({"trees": trees, "leaves": leaves, "params": p, "model": c,
                          "val_macro_f1": f1, "threshold": thr})
            print(f"[tune] trees={trees} leaves={leaves} val macroF1={f1:.4f}", flush=True)

    best = max(b["val_macro_f1"] for b in built)
    ok = [b for b in built if b["val_macro_f1"] >= best - TOLERANCE]
    chosen = min(ok, key=lambda b: (b["trees"] * b["leaves"], -b["val_macro_f1"]))
    pd.DataFrame([{"trees": b["trees"], "leaves": b["leaves"], "val_macro_f1": b["val_macro_f1"],
                   "selected": b is chosen} for b in built]).to_csv(
        RESULTS / "stage2_sweep_tuning.csv", index=False)
    print(f"[selected] trees={chosen['trees']} leaves={chosen['leaves']}", flush=True)

    # 2. measure inference energy on the test sets (paired with the reference model)
    remove_models([f"ext_stage2_{b['trees']}t_{b['leaves']}l" for b in built])
    for b in built:
        settings = {"k": k, "depth": depth, "trees": b["trees"], "leaves": b["leaves"],
                    "selected": b is chosen, "threshold": round(b["threshold"], 5)}
        log_model(f"ext_stage2_{b['trees']}t_{b['leaves']}l", settings, b["model"], tests, classes,
                  None, n_features=k, ref=ref, ref_nominal=ref_nominal)


if __name__ == "__main__":
    main()
