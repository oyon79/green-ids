"""Build results/baseline_summary.csv and .md from results/experiments.csv.
Run:  python -m src.summarize_baselines"""
import pandas as pd
from src.config import RESULTS

df = pd.read_csv(RESULTS / "experiments.csv")
df = df[df["model"].str.startswith("baseline_")]
rows = []
for (model, ratio), g in df.groupby(["model", "ratio"], sort=False):
    r = g.iloc[0]
    rows.append({
        "model": model.replace("baseline_", ""), "ratio": ratio, "settings": r["settings"],
        "macro_f1": round(r.macro_f1, 4), "attack_recall": round(r.attack_recall, 4),
        "accuracy": round(r.accuracy, 4),
        "J_per_1000 (mean±std)": f"{r.energy_j_per_1000:.3f} ± {r.energy_j_per_1000_std:.3f}",
        "latency_ms": f"{r.latency_ms_per_flow:.5f}",
        "size_KB": round(r.model_size_kb, 1), "CO2_g_per_1000": f"{r.co2_g_per_1000:.2e}",
        "train_J": round(r.train_energy_j, 1)})
out = pd.DataFrame(rows)
out.to_csv(RESULTS / "baseline_summary.csv", index=False)
(RESULTS / "baseline_summary.md").write_text(out.to_markdown(index=False))
print(out.to_markdown(index=False))
