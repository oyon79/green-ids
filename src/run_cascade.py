"""Phase 3: feature selection + the two-stage cascade (tree Stage 1 and Isolation Forest Stage 1).

Run:  python -m src.run_cascade
Depth of the Stage 1 tree (4, 5 or 6) is chosen on the VALIDATION set. The test sets are only
used for the final numbers.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from src.cascade import Cascade, lgbm_params, fit_stage2
from src.config import SEED, RATIOS, RESULTS, TYPE
from src.energy import measure_training
from src.features import get_ranking, top_k
from src.results import split_xy, log_model, remove_models
from src.split import load_split

np.random.seed(SEED)
K = 12              # features kept (proposal: 10 to 15)
MIN_RECALL = 0.99   # Stage 1 must flag at least 99% of attacks on validation


def main():
    train, val = load_split("train"), load_split("val")
    classes = sorted(train[TYPE].unique())
    normal_idx = classes.index("normal")
    Xtr, ytr = split_xy(train, classes)
    Xva, yva = split_xy(val, classes)
    tests = {r: split_xy(load_split(f"test_{r}"), classes) for r in RATIOS}

    names = [c for c in train.columns if c not in ("label", TYPE)]
    ranking = get_ranking()
    selected = top_k(ranking, K)
    idx = [names.index(f) for f in selected]
    print("selected features:", selected, flush=True)

    params = lgbm_params()
    stage2 = fit_stage2(Xtr[:, idx], ytr, normal_idx, params)   # shared by all depths

    # Choose the Stage 1 tree depth on validation: best full-cascade macro F1
    rows, best = [], None
    for depth in (4, 5, 6):
        c = Cascade(idx, normal_idx, "tree", depth, stage2).fit(Xtr, ytr)
        thr = c.tune_threshold(Xva, yva, MIN_RECALL)
        f1 = f1_score(yva, c.predict(Xva), average="macro")
        st = c.stats(Xva, yva)
        rows.append({"stage1": "tree", "depth": depth, "threshold": thr, "val_macro_f1": f1, **st})
        print(f"[tune] depth={depth} thr={thr:.4f} val macroF1={f1:.4f} {st}", flush=True)
        if best is None or f1 > best[0]:
            best = (f1, depth)
    depth = best[1]
    pd.DataFrame(rows).to_csv(RESULTS / "cascade_tuning.csv", index=False)

    remove_models(["cascade_fs_tree", "cascade_fs_iforest"])
    for kind in ("tree", "iforest"):
        def make():
            c = Cascade(idx, normal_idx, kind, depth, None).fit(Xtr, ytr, params)
            return c
        train_cost = measure_training(make)
        c = Cascade(idx, normal_idx, kind, depth, stage2).fit(Xtr, ytr)
        thr = c.tune_threshold(Xva, yva, MIN_RECALL)
        settings = {"stage1": kind, "depth": depth if kind == "tree" else None, "k": K,
                    "threshold": round(thr, 5), "min_recall_val": MIN_RECALL, "stage2": params}
        log_model(f"cascade_fs_{kind}", settings, c, tests, classes, train_cost, n_features=K)


if __name__ == "__main__":
    main()
