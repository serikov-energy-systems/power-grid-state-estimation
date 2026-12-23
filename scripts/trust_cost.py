"""Expected cost of the four modes when a missed overload costs 1 to 100 needless actions (monitored lines).

The 14-bus system with 10% more load is left out: it has two overloaded steps.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
ratio, rows = np.geomspace(1, 100, 41), []
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True, constrained_layout=True)
color = {"trust the estimate": "#7a7a7a", "J, then PMU": "#e6a23c", "combined, then PMU": "#2e6f95", "always PMU": "#c8553d"}
for ax, (name, size) in zip(axes, [("case14", .2), ("case118", .1), ("case118", .2)]):
    t = pd.read_csv(R / f"results/trust/operator_{name}.csv")
    g = t[(t.lines == "monitored lines") & (t.extra_load == size)].groupby("mode")[["steps", "missed", "needless"]].sum()
    cost = {m: 1000 * (ratio * g.missed[m] + g.needless[m]) / g.steps[m] for m in color}
    for m, c in cost.items():
        ax.plot(ratio, c / cost["trust the estimate"], color=color[m], lw=2, ls="--" if m.startswith("J") else "-", label=m)
        rows += [{"case": name, "extra_load": size, "mode": m, "ratio": a, "cost_per_1000_steps": b} for a, b in zip(ratio.round(3), c.round(3))]
    ax.set_xscale("log"); ax.set_ylim(0, 3); ax.set_title(f"{name[4:]} buses, load +{100 * size:.0f}%, {int(t[(t.lines == 'monitored lines') & (t.extra_load == size) & (t['mode'] == 'always PMU')].overloaded.sum())} overloads", loc="left", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False); ax.set_xlabel("cost of a miss / needless action", fontsize=8)
axes[0].set_ylabel("cost against trusting the estimate"); axes[1].legend(frameon=False, fontsize=8)
fig.savefig(R / "figures/trust_cost.png", dpi=140)
pd.DataFrame(rows).to_csv(R / "results/trust/operator_cost.csv", index=False)
t = pd.DataFrame(rows).pivot_table(index=["case", "extra_load", "ratio"], columns="mode", values="cost_per_1000_steps")
print(t.idxmin(axis=1).groupby(level=[0, 1]).apply(lambda s: s[s != s.shift()].droplevel([0, 1]).to_dict()).to_string())
print(t[t.index.get_level_values(2).isin([1, 10, 100])].round(0).to_string())
