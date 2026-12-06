"""Build the result tables used to answer RQ1, RQ2 and RQ3 from results/experiments.csv.

Run:  python -m src.analyze      (writes results/rq*_table.csv and results/rq_tables.md)
"""
import ast
import numpy as np
import pandas as pd
from src.config import RESULTS

# display names, in the order used in tables
NAMES = {
    "baseline_mlp": "MLP", "baseline_random_forest": "Random Forest (large)",
    "baseline_lightgbm": "LightGBM (single stage)", "baseline_decision_tree": "Decision Tree",
    "ablation_fs_only": "Feature selection only", "ablation_cascade_only": "Cascade only",
    "cascade_fs_tree": "Cascade + FS (proposed)", "cascade_fs_iforest": "Cascade + FS, Isolation Forest",
}
REF = "baseline_lightgbm"      # single-stage LightGBM: the fair lightweight reference


def load():
    df = pd.read_csv(RESULTS / "experiments.csv")
    return df[df.model.isin(NAMES)].assign(name=lambda d: d.model.map(NAMES))


def table(df, ratios=("50_50", "90_10", "99_1")):
    """One table with energy, saving vs the reference, and detection numbers per model and ratio."""
    ref = df[df.model == REF].set_index("ratio")
    rows = []
    for m in NAMES:
        for r in ratios:
            g = df[(df.model == m) & (df.ratio == r)]
            if g.empty:
                continue
            x = g.iloc[0]
            e0 = ref.loc[r, "energy_j_per_1000"]
            rows.append({
                "model": NAMES[m], "ratio": r.replace("_", ":"),
                "J_per_1000_flows": x.energy_j_per_1000, "J_std": x.energy_j_per_1000_std,
                "saving_vs_lightgbm_%": 100 * (1 - x.energy_j_per_1000 / e0),
                "latency_ms": x.latency_ms_per_flow, "co2_g_per_1000": x.co2_g_per_1000,
                "macro_f1": x.macro_f1, "d_macro_f1_vs_lightgbm": x.macro_f1 - ref.loc[r, "macro_f1"],
                "attack_recall": x.attack_recall, "stage1_miss_rate": x.stage1_miss_rate,
                "share_to_stage2": x.share_to_stage2, "model_size_kb": x.model_size_kb,
                "train_energy_j": x.train_energy_j})
    return pd.DataFrame(rows)


def main():
    df = load()
    t = table(df)
    t.to_csv(RESULTS / "all_models_table.csv", index=False)

    ablation = t[t.model.isin([NAMES[m] for m in
                               ("baseline_lightgbm", "ablation_fs_only", "ablation_cascade_only", "cascade_fs_tree")])]
    ablation.to_csv(RESULTS / "rq1_rq2_ablation_table.csv", index=False)

    # RQ3: how the cascade's benefit changes with the attack share
    rq3 = []
    for r in ("50_50", "90_10", "99_1"):
        a = df[(df.ratio == r) & (df.model == REF)].iloc[0]
        b = df[(df.ratio == r) & (df.model == "cascade_fs_tree")].iloc[0]
        c = df[(df.ratio == r) & (df.model == "ablation_cascade_only")]
        rq3.append({"ratio": r.replace("_", ":"), "attack_share_%": {"50_50": 50, "90_10": 10, "99_1": 1}[r],
                    "share_to_stage2_%": 100 * b.share_to_stage2,
                    "single_stage_J": a.energy_j_per_1000, "cascade_J": b.energy_j_per_1000,
                    "saving_%": 100 * (1 - b.energy_j_per_1000 / a.energy_j_per_1000),
                    "cascade_only_saving_%": (100 * (1 - c.iloc[0].energy_j_per_1000 / a.energy_j_per_1000)
                                              if len(c) else np.nan),
                    "d_macro_f1": b.macro_f1 - a.macro_f1, "stage1_miss_rate": b.stage1_miss_rate})
    rq3 = pd.DataFrame(rq3)
    rq3.to_csv(RESULTS / "rq3_ratio_table.csv", index=False)

    # extension: Stage 2 size sweep (drift-corrected energy)
    full = pd.read_csv(RESULTS / "experiments.csv")
    ext = full[full.model.str.startswith("ext_stage2_")]
    if not ext.empty:
        tune = pd.read_csv(RESULTS / "stage2_sweep_tuning.csv")
        ext = ext.assign(trees=ext.settings.map(lambda s: ast.literal_eval(s)["trees"]),
                         leaves=ext.settings.map(lambda s: ast.literal_eval(s)["leaves"]),
                         selected=ext.settings.map(lambda s: ast.literal_eval(s)["selected"]))
        ext = ext.merge(tune[["trees", "leaves", "val_macro_f1"]], on=["trees", "leaves"])
        ext_t = ext[["trees", "leaves", "selected", "ratio", "val_macro_f1", "macro_f1", "attack_recall",
                     "stage1_miss_rate", "share_to_stage2", "energy_norm_j_per_1000", "energy_j_per_1000_std",
                     "model_size_kb"]].sort_values(["ratio", "trees", "leaves"])
        ext_t.to_csv(RESULTS / "ext_stage2_table.csv", index=False)

    with open(RESULTS / "rq_tables.md", "w") as f:
        f.write("## All models\n\n" + t.round(4).to_markdown(index=False))
        f.write("\n\n## Ablation (RQ1, RQ2)\n\n" + ablation.round(4).to_markdown(index=False))
        f.write("\n\n## Attack-ratio study (RQ3)\n\n" + rq3.round(4).to_markdown(index=False) + "\n")
        if not ext.empty:
            f.write("\n## Extension: smaller Stage 2\n\n" + ext_t.round(4).to_markdown(index=False) + "\n")
    print(rq3.round(4).to_string())
    print(ablation.round(4).to_string())


if __name__ == "__main__":
    main()
