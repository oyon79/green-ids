"""The two-stage cascade (proposal 5.2).

Stage 1: tiny binary model (shallow Decision Tree, or Isolation Forest) -> normal / suspicious.
         Its threshold is tuned on VALIDATION so that at least `min_recall` of attacks are flagged.
Stage 2: LightGBM multiclass trained ONLY on attack rows. It runs only on flagged flows.
Flows that Stage 1 passes as normal are final: an attack passed here is a "Stage 1 miss".
"""
import ast
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import IsolationForest
from sklearn.tree import DecisionTreeClassifier
from src.config import SEED, RESULTS


def lgbm_params():
    """Stage 2 uses the same LightGBM settings that won tuning for the baseline."""
    df = pd.read_csv(RESULTS / "experiments.csv")
    row = df[df["model"] == "baseline_lightgbm"].iloc[0]
    return ast.literal_eval(row["settings"])


def fit_stage2(X, y, normal_idx, params, n_jobs=1):
    """LightGBM on attack rows only. X must already contain just the chosen features."""
    attack = y != normal_idx
    return LGBMClassifier(random_state=SEED, n_jobs=n_jobs, verbose=-1, **params).fit(X[attack], y[attack])


class Cascade:
    def __init__(self, feat_idx, normal_idx, stage1="tree", depth=5, stage2=None):
        self.feat_idx = list(feat_idx)   # columns used (feature selection); all columns = no selection
        self.normal_idx = normal_idx
        self.kind = stage1
        self.depth = depth
        self.stage2 = stage2             # can be passed in already trained (saves time in grids)
        self.threshold = None

    def fit(self, X, y, params=None):
        Xs, is_attack = X[:, self.feat_idx], y != self.normal_idx
        if self.kind == "tree":
            self.stage1 = DecisionTreeClassifier(max_depth=self.depth, random_state=SEED).fit(Xs, is_attack)
        else:  # Isolation Forest sees only normal traffic (unsupervised alternative)
            self.stage1 = IsolationForest(n_estimators=100, random_state=SEED, n_jobs=1).fit(Xs[~is_attack])
        if self.stage2 is None:
            self.stage2 = fit_stage2(Xs, y, self.normal_idx, params)
        return self

    def score(self, Xs):
        """Higher = more suspicious."""
        if self.kind == "tree":
            return self.stage1.predict_proba(Xs)[:, 1]
        return -self.stage1.score_samples(Xs)

    def tune_threshold(self, X, y, min_recall=0.99):
        """Largest threshold that still flags at least `min_recall` of attacks (validation data)."""
        s = self.score(X[:, self.feat_idx])[y != self.normal_idx]
        self.threshold = float(np.quantile(s, 1 - min_recall, method="lower"))
        return self.threshold

    def flags(self, X):
        return self.score(X[:, self.feat_idx]) >= self.threshold

    def predict(self, X):
        flag = self.flags(X)
        out = np.full(len(X), self.normal_idx)
        if flag.any():                       # Stage 2 only sees the suspicious flows
            out[flag] = self.stage2.predict(X[flag][:, self.feat_idx])
        return out

    def stats(self, X, y):
        """Stage 1 miss rate (attacks passed as normal) and share of traffic sent to Stage 2."""
        flag = self.flags(X)
        attack = y != self.normal_idx
        return {"stage1_miss_rate": float((~flag[attack]).mean()), "share_to_stage2": float(flag.mean())}
