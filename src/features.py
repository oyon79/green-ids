"""Feature selection (proposal 5.2 step 1): mutual information + Random Forest importance.
Both are computed on the TRAIN split only. Each feature gets a rank from each method; the
average rank decides which k features are kept (k is 10 to 15).

Run:  python -m src.features      (writes results/feature_ranking.csv)
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from src.config import SEED, RESULTS, LABEL, TYPE
from src.split import load_split

RANKING_CSV = RESULTS / "feature_ranking.csv"


def rank_features(train):
    names = [c for c in train.columns if c not in (LABEL, TYPE)]
    X = train[names].to_numpy(dtype=np.float64)
    y = train[TYPE].astype("category").cat.codes.to_numpy()

    # Mutual information on a 30k random sample (the kNN estimator is slow on all rows).
    # Columns with few whole-number values (encoded categories) are treated as discrete.
    idx = np.random.RandomState(SEED).choice(len(X), 30000, replace=False)
    discrete = [bool(X[:, j].max() < 50 and np.all(X[:, j] == X[:, j].astype(int)))
                for j in range(X.shape[1])]
    mi = mutual_info_classif(X[idx], y[idx], discrete_features=discrete, random_state=SEED)

    # Random Forest importance on all training rows
    rf = RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=-1,
                                random_state=SEED).fit(X, y)

    out = pd.DataFrame({"feature": names, "mutual_info": mi, "rf_importance": rf.feature_importances_})
    out["mi_rank"] = out["mutual_info"].rank(ascending=False)
    out["rf_rank"] = out["rf_importance"].rank(ascending=False)
    out["mean_rank"] = (out["mi_rank"] + out["rf_rank"]) / 2
    # best (lowest) mean rank first; RF importance breaks ties
    return out.sort_values(["mean_rank", "rf_importance"], ascending=[True, False]).reset_index(drop=True)


def top_k(ranking, k):
    """Names of the k best features."""
    return list(ranking["feature"].iloc[:k])


def get_ranking():
    """Load the saved ranking (compute it once if missing)."""
    if not RANKING_CSV.exists():
        RESULTS.mkdir(exist_ok=True)
        rank_features(load_split("train")).to_csv(RANKING_CSV, index=False)
    return pd.read_csv(RANKING_CSV)


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    r = rank_features(load_split("train"))
    r.to_csv(RANKING_CSV, index=False)
    print(r.round(4).to_string())
