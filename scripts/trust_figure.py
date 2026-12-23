"""Share of steps with an alarm by attack and detector: python scripts/trust_figure.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R = Path(__file__).resolve().parents[1]
fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), sharey=True, constrained_layout=True)
for ax, name, title in zip(axes, ("case14", "case118"), ("14-bus system", "118-bus system")):
    d = pd.read_csv(R / f"results/trust/detection_{name}.csv")
    f = pd.read_csv(R / f"results/trust/false_alarms_{name}.csv").set_index("detector").false_alarms
    t = d.pivot_table(index=["attack", "strength"], columns="detector", values="share_of_steps", sort=False)
    t.loc[("no attack", ""), :] = f[t.columns]
    ax.imshow(t.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i, row in enumerate(t.to_numpy()):
        for j, v in enumerate(row):
            ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > .55 else "black")
    ax.set_xticks(range(len(t.columns)), [c.replace(" (chi-square)", "").replace("largest normalised residual", "largest residual") for c in t.columns], rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(t)), [f"{a} {b}".strip() for a, b in t.index], fontsize=8)
    ax.set_title(f"{title}: steps with an alarm, %", loc="left", fontsize=10)
    ax.spines[:].set_visible(False); ax.tick_params(length=0)
fig.savefig(R / "figures/trust_detection.png", dpi=140)
