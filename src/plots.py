"""Publication figures (Times New Roman, 300 dpi PNG + vector PDF) in figures/.

Run:  python -m src.plots
Figures: Pareto front (energy vs macro F1), attack-ratio study, ablation, Stage 2 share /
Stage 1 miss rate, feature ranking.
"""
import ast
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.analyze import NAMES
from src.config import FIGURES, RESULTS

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
    "font.size": 11, "axes.labelsize": 12, "axes.titlesize": 12, "legend.fontsize": 9,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
})
# Okabe-Ito colour-blind-safe palette
C = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
     "purple": "#CC79A7", "sky": "#56B4E9", "grey": "#666666", "black": "#000000"}
RATIO_LABELS = {"50_50": "50:50", "90_10": "90:10", "99_1": "99:1"}


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")
    fig.savefig(FIGURES / f"{name}.pdf")
    plt.close(fig)
    print("saved", name)


def pareto_mask(energy, f1):
    """True for points that no other point beats on both axes (lower energy AND higher F1)."""
    keep = np.ones(len(energy), bool)
    for i in range(len(energy)):
        better = (energy <= energy[i]) & (f1 >= f1[i]) & ((energy < energy[i]) | (f1 > f1[i]))
        keep[i] = not better.any()
    return keep


def fig_pareto(df):
    g = df[df.model == "grid_cascade"].copy()
    if g.empty:
        return
    g["k"] = g.settings.map(lambda s: ast.literal_eval(s)["k"])
    g["depth"] = g.settings.map(lambda s: ast.literal_eval(s)["depth"])
    g["energy"] = g["energy_norm_j_per_1000"]    # drift-corrected (paired with a reference model)
    e, f = g.energy.to_numpy(), g.macro_f1.to_numpy()
    g["pareto"] = pareto_mask(e, f)
    g.drop(columns=["name"], errors="ignore").to_csv(RESULTS / "pareto_points.csv", index=False)

    b = df[(df.ratio == "90_10") & df.model.str.startswith("baseline_")]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    colors = {10: C["blue"], 12: C["green"], 15: C["orange"]}
    marks = {4: "o", 5: "s", 6: "^"}
    for (k, d), s in g.groupby(["k", "depth"]):
        ax.scatter(s.energy, s.macro_f1, c=colors[k], marker=marks[d], s=34,
                   alpha=0.85, edgecolor="white", linewidth=0.5, zorder=3)
    p = g[g.pareto].sort_values("energy")
    ax.step(p.energy, p.macro_f1, where="post", color=C["red"], lw=1.6, zorder=2)
    ax.scatter(p.energy, p.macro_f1, facecolor="none", edgecolor=C["red"], s=90,
               linewidth=1.4, zorder=4)
    # extension: smaller Stage 2 models (drift-corrected energy), stars
    ext = df[(df.ratio == "90_10") & df.model.str.startswith("ext_stage2_")].copy()
    ext["energy"] = ext["energy_norm_j_per_1000"]
    if not ext.empty:
        ext["selected"] = ext.settings.map(lambda s: ast.literal_eval(s)["selected"])
        ax.scatter(ext.energy, ext.macro_f1, marker="*", s=95, c=C["purple"], edgecolor="white",
                   linewidth=0.5, zorder=6)
        for _, r in ext[ext.selected].iterrows():
            ax.annotate("selected small Stage 2", (r.energy, r.macro_f1), xytext=(-18, -17),
                        textcoords="offset points", fontsize=8.5, color=C["purple"])
    # single-stage baselines at the same ratio, for context
    for _, r in b.iterrows():
        ax.scatter(r.energy_j_per_1000, r.macro_f1, marker="D", c=C["black"], s=40, zorder=5)
        ax.annotate(NAMES[r.model].replace(" (single stage)", "").replace(" (large)", ""),
                    (r.energy_j_per_1000, r.macro_f1), xytext=(5, -10), textcoords="offset points",
                    fontsize=9)
    # overall front: grid configurations AND single-stage baselines together
    allp = pd.concat([g[["energy", "macro_f1"]], ext[["energy", "macro_f1"]],
                      b.rename(columns={"energy_j_per_1000": "energy"})[["energy", "macro_f1"]]],
                     ignore_index=True)
    o = allp[pareto_mask(allp.energy.to_numpy(), allp.macro_f1.to_numpy())].sort_values("energy")
    ax.step(o.energy, o.macro_f1, where="post", color=C["black"], lw=1.1, ls="--", zorder=1)
    ax.set_xscale("log")
    ax.set_xlabel("Inference energy (J per 1,000 flows, log scale)")
    ax.set_ylabel("Macro F1 (90:10 test set)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=colors[k], label=f"{k} features") for k in colors]
    handles += [plt.Line2D([], [], marker=marks[d], ls="", color=C["grey"], label=f"depth {d}") for d in marks]
    handles += [plt.Line2D([], [], marker="D", ls="", color="k", label="Baselines"),
                plt.Line2D([], [], marker="*", ls="", color=C["purple"], ms=9,
                           label="Extension: smaller Stage 2"),
                plt.Line2D([], [], color=C["red"], lw=1.6, label="Front, cascade configs"),
                plt.Line2D([], [], color="k", lw=1.1, ls="--", label="Front, all models")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4,
              frameon=False, fontsize=8.5)
    save(fig, "fig_pareto_energy_vs_f1")


def fig_ratio(df):
    models = ["baseline_mlp", "baseline_random_forest", "baseline_lightgbm", "baseline_decision_tree",
              "ablation_fs_only", "ablation_cascade_only", "cascade_fs_tree"]
    cols = [C["grey"], C["purple"], C["blue"], C["sky"], C["green"], C["orange"], C["red"]]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    x = np.arange(3)
    for m, c in zip(models, cols):
        g = df[df.model == m].set_index("ratio").reindex(list(RATIO_LABELS))
        if g.energy_j_per_1000.isna().all():
            continue
        ax.errorbar(x, g.energy_j_per_1000, yerr=g.energy_j_per_1000_std, marker="o", ms=5, lw=1.5,
                    capsize=3, color=c, label=NAMES[m])
    ax.set_yscale("log")
    ax.set_xticks(x, [RATIO_LABELS[r] + "\n(normal:attack)" for r in RATIO_LABELS])
    ax.set_ylabel("Inference energy (J per 1,000 flows)")
    ax.set_xlabel("Test-set ratio")
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, "fig_ratio_energy")


def fig_ablation(df):
    models = ["baseline_lightgbm", "ablation_fs_only", "ablation_cascade_only", "cascade_fs_tree"]
    labels = ["None\n(LightGBM)", "Feature\nselection", "Cascade", "Both"]
    cols = [C["grey"], C["green"], C["orange"], C["red"]]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6))
    w = 0.2
    for ai, (col, yl) in enumerate([("energy_j_per_1000", "Inference energy (J per 1,000 flows)"),
                                    ("macro_f1", "Macro F1")]):
        ax = axes[ai]
        for mi, (m, c, lab) in enumerate(zip(models, cols, labels)):
            g = df[df.model == m].set_index("ratio").reindex(list(RATIO_LABELS))
            ax.bar(np.arange(3) + (mi - 1.5) * w, g[col], w, color=c, label=lab.replace("\n", " "))
        ax.set_xticks(range(3), list(RATIO_LABELS.values()))
        ax.set_xlabel("Normal:attack ratio"); ax.set_ylabel(yl)
        ax.grid(axis="x", visible=False)
    axes[0].set_yscale("log")
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    save(fig, "fig_ablation")


def fig_cascade_stats(df):
    g = df[df.model == "cascade_fs_tree"].set_index("ratio").reindex(list(RATIO_LABELS))
    if g.share_to_stage2.isna().all():
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    x = np.arange(3)
    ax.bar(x - 0.18, 100 * g.share_to_stage2, 0.36, color=C["blue"], label="Traffic sent to Stage 2 (%)")
    ax.bar(x + 0.18, 100 * g.stage1_miss_rate, 0.36, color=C["red"], label="Stage 1 miss rate (%)")
    ax.set_xticks(x, list(RATIO_LABELS.values()))
    ax.set_xlabel("Normal:attack ratio"); ax.set_ylabel("Percent")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False)
    save(fig, "fig_stage2_share_miss_rate")


def fig_features():
    r = pd.read_csv(RESULTS / "feature_ranking.csv").head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.barh(r.feature, r.rf_importance, color=C["blue"])
    ax.set_xlabel("Random Forest importance (train set)")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_feature_ranking")


if __name__ == "__main__":
    d = pd.read_csv(RESULTS / "experiments.csv")
    fig_pareto(d)
    d = d[d.model.isin(NAMES)]
    fig_ratio(d); fig_ablation(d); fig_cascade_stats(d); fig_features()
