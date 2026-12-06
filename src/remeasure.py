"""Re-measure inference energy of ALL models in ONE session.

Why: CodeCarbon's estimate drifts between sessions (we saw the same LightGBM read 1.7 J and
2.2 J per 1,000 flows hours apart). Models must be compared inside the same session.
This script retrains every model with its saved settings (seeds make it identical), measures
inference for all of them back to back, and re-runs the Pareto grid in the same go.
A reference model (LightGBM) is measured at the start, middle and end -> results/drift_check.csv.
Training-energy columns from the first pass are kept.

Run:  python -m src.remeasure
"""
import ast
import sys
import numpy as np
import pandas as pd
from src.cascade import Cascade, lgbm_params, fit_stage2
from src.config import SEED, RATIOS, RESULTS, TYPE
from src.energy import measure_inference
from src.features import get_ranking, top_k
from src.results import split_xy, log_model, remove_models, EXPERIMENTS_CSV
from src.run_ablation import SelectedLGBM
from src.run_baselines import BASELINES
from src.split import load_split
import src.run_pareto as pareto

np.random.seed(SEED)
MIN_RECALL = 0.99


def main():
    train, val = load_split("train"), load_split("val")
    classes = sorted(train[TYPE].unique())
    normal_idx = classes.index("normal")
    Xtr, ytr = split_xy(train, classes)
    Xva, yva = split_xy(val, classes)
    tests = {r: split_xy(load_split(f"test_{r}"), classes) for r in RATIOS}
    names = [c for c in train.columns if c not in ("label", TYPE)]
    ranking, params = get_ranking(), lgbm_params()
    exp = pd.read_csv(EXPERIMENTS_CSV)

    def first(model):
        return exp[exp.model == model].iloc[0]

    def train_cost(model):
        r = first(model)
        return {k: r[k] for k in ("train_energy_j", "train_energy_j_std", "train_seconds", "train_co2_g")}

    # ---- rebuild every model from its saved settings
    models = {}
    for name, (build, _) in BASELINES.items():
        p = ast.literal_eval(first(f"baseline_{name}").settings)
        models[f"baseline_{name}"] = (build(p, 1).fit(Xtr, ytr), p, None)
    k = int(first("cascade_fs_tree").n_features)
    depth = ast.literal_eval(first("cascade_fs_tree").settings)["depth"]
    idx = [names.index(f) for f in top_k(ranking, k)]
    all_idx = list(range(len(names)))
    fs_lgbm = SelectedLGBM(__import__("lightgbm").LGBMClassifier(
        random_state=SEED, n_jobs=1, verbose=-1, **params).fit(Xtr[:, idx], ytr), idx)
    models["ablation_fs_only"] = (fs_lgbm, {"k": k, **params}, k)
    stage2_fs = fit_stage2(Xtr[:, idx], ytr, normal_idx, params)
    for name, kind, cols, st2 in [("ablation_cascade_only", "tree", all_idx, None),
                                  ("cascade_fs_tree", "tree", idx, stage2_fs),
                                  ("cascade_fs_iforest", "iforest", idx, stage2_fs)]:
        c = Cascade(cols, normal_idx, kind, depth, st2).fit(Xtr, ytr, params)
        thr = c.tune_threshold(Xva, yva, MIN_RECALL)
        models[name] = (c, ast.literal_eval(first(name).settings) | {"threshold": round(thr, 5)},
                        len(cols))

    ref = models["baseline_lightgbm"][0]
    drift = []

    def check(label):
        r = measure_inference(ref.predict, tests["90_10"][0], n_repeats=5)
        drift.append({"when": label, "energy_j_per_1000": r["energy_j_per_1000"],
                      "std": r["energy_j_per_1000_std"]})
        pd.DataFrame(drift).to_csv(RESULTS / "drift_check.csv", index=False)
        print(f"[drift] {label}: {r['energy_j_per_1000']:.3f} J/1000", flush=True)

    # ---- measure everything, back to back (drift checks in between)
    check("start")
    order = list(models)
    for i, name in enumerate(order):
        model, settings, nfeat = models[name]
        remove_models([name])
        log_model(name, settings, model, tests, classes, train_cost(name), n_features=nfeat)
        if i == len(order) // 2:
            check("middle")
    check("before grid")
    pareto.sys.argv = ["run_pareto", "--fresh"]
    pareto.main()
    check("end")


if __name__ == "__main__":
    main()
