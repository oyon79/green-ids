"""Metrics and the shared results log (results/experiments.csv). Used by every experiment."""
import io
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, recall_score
from src.config import RESULTS, LABEL, TYPE

EXPERIMENTS_CSV = RESULTS / "experiments.csv"
COLUMNS = ["model", "settings", "ratio", "accuracy", "precision", "recall", "macro_f1",
           "attack_recall", "stage1_miss_rate",
           "energy_j_per_1000", "energy_j_per_1000_std", "latency_ms_per_flow",
           "latency_ms_per_flow_std", "model_size_kb", "co2_g_per_1000", "co2_g_per_1000_std",
           "train_energy_j", "train_energy_j_std", "train_seconds", "train_co2_g",
           "share_to_stage2", "n_features", "ref_energy_j_per_1000", "energy_norm_j_per_1000"]


def split_xy(df, classes):
    """Return numpy features, integer type labels (index in `classes`)."""
    X = df.drop(columns=[LABEL, TYPE]).to_numpy(dtype=np.float64)
    y = df[TYPE].map({c: i for i, c in enumerate(classes)}).to_numpy()
    return X, y


def detection_metrics(y_true, y_pred, classes):
    """Multiclass accuracy and macro precision/recall/F1 over all attack types + normal.
    attack_recall = share of real attacks NOT predicted as normal (what RQ2 cares about)."""
    labels = list(range(len(classes)))
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                                 average="macro", zero_division=0)
    normal = classes.index("normal")
    attack = y_true != normal
    return {"accuracy": accuracy_score(y_true, y_pred), "precision": p, "recall": r,
            "macro_f1": f, "attack_recall": float((y_pred[attack] != normal).mean())}


def model_size_kb(model):
    """Size of the pickled model in KB."""
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return buf.tell() / 1024


def remove_models(models):
    """Delete old rows of these models (call once before a re-run to avoid duplicates)."""
    if EXPERIMENTS_CSV.exists():
        old = pd.read_csv(EXPERIMENTS_CSV)
        old[~old["model"].isin(models)].to_csv(EXPERIMENTS_CSV, index=False)


def append_result(row):
    """Append one experiment as one row of results/experiments.csv."""
    RESULTS.mkdir(exist_ok=True)
    new = pd.DataFrame([row]).reindex(columns=COLUMNS)
    if EXPERIMENTS_CSV.exists():
        old = pd.read_csv(EXPERIMENTS_CSV)
        if list(old.columns) != COLUMNS:       # older file with fewer columns: upgrade it
            old.reindex(columns=COLUMNS).to_csv(EXPERIMENTS_CSV, index=False)
    new.to_csv(EXPERIMENTS_CSV, mode="a", header=not EXPERIMENTS_CSV.exists(), index=False)


def log_model(name, settings, model, tests, classes, train_cost=None, n_features=None,
              ref=None, ref_nominal=None):
    """Evaluate a trained model on the ratio test sets, measure inference energy, log one row each.
    `model` needs .predict(X); if it also has .stats(X, y) (cascade) those columns are logged too."""
    from src.energy import measure_inference
    size_kb = model_size_kb(model)
    for ratio, (X, y) in tests.items():
        row = {"model": name, "settings": str(settings), "ratio": ratio,
               "model_size_kb": size_kb, "n_features": n_features}
        row.update(detection_metrics(y, model.predict(X), classes))
        row.update(model.stats(X, y) if hasattr(model, "stats") else {"stage1_miss_rate": np.nan})
        if ref is not None:
            # Paired reference: measure a fixed reference model right before and after, then rescale
            # so readings from different moments are comparable (the machine drifts over time).
            ref_fn, ref_X = ref
            r1 = measure_inference(ref_fn, ref_X, n_repeats=3, min_seconds=2.0)["energy_j_per_1000"]
            row.update(measure_inference(model.predict, X))
            r2 = measure_inference(ref_fn, ref_X, n_repeats=3, min_seconds=2.0)["energy_j_per_1000"]
            row["ref_energy_j_per_1000"] = (r1 + r2) / 2
            row["energy_norm_j_per_1000"] = row["energy_j_per_1000"] * ref_nominal / row["ref_energy_j_per_1000"]
        else:
            row.update(measure_inference(model.predict, X))
        if train_cost:
            row.update({k: v for k, v in train_cost.items() if k != "n_repeats"})
        append_result(row)
        print(f"[done] {name} {ratio} macroF1={row['macro_f1']:.4f} "
              f"J/1000={row['energy_j_per_1000']:.3f} share2={row.get('share_to_stage2')}", flush=True)
