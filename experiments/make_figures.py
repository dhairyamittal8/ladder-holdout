"""Draw README figures from results/*.json. Reads results only; invents nothing."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
res = root / "results"
figs = root / "figures"
figs.mkdir(exist_ok=True)

# Figure 1: plain holdout vs Ladder, published minus true error (synthetic).
d = json.loads((res / "overfit_demo.json").read_text())
ks = [r["k"] for r in d["rows"]]
fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.errorbar(ks, [r["plain_mean"] for r in d["rows"]], yerr=[r["plain_sd"] for r in d["rows"]],
            marker="o", label="plain holdout", capsize=3)
ax.errorbar(ks, [r["ladder_mean"] for r in d["rows"]], yerr=[r["ladder_sd"] for r in d["rows"]],
            marker="s", label=f"Ladder (step {d['step']:.3f})", capsize=3)
ax.axhline(0, color="grey", lw=0.8)
ax.set_xscale("log")
ax.set_xlabel("number of adaptive queries k")
ax.set_ylabel("published minus true error (0 = honest)")
ax.set_title(f"Adaptive overfitting, synthetic (n={d['n']}, {d['seeds']} seeds)")
ax.legend()
fig.tight_layout()
fig.savefig(figs / "overfit.png", dpi=160)
plt.close(fig)

# Figure 2: sequential search agent, claimed vs true gain (synthetic).
s = json.loads((res / "search_agent.json").read_text())
names = [r["policy"] for r in s["rows"]]
x = range(len(names))
fig, ax = plt.subplots(figsize=(6.4, 3.8))
w = 0.38
ax.bar([i - w / 2 for i in x], [r["claimed_gain_mean"] for r in s["rows"]], w, label="claimed by holdout")
ax.bar([i + w / 2 for i in x], [r["true_gain_mean"] for r in s["rows"]], w, label="true gain")
ax.set_xticks(list(x))
ax.set_xticklabels(names, fontsize=8)
ax.set_ylabel("cumulative gain (log-loss units)")
ax.set_title(f"Search agent, synthetic (n={s['n']}, {s['assumed']['k']} proposals)")
ax.legend()
fig.tight_layout()
fig.savefig(figs / "search_agent.png", dpi=160)
plt.close(fig)
print("wrote", sorted(p.name for p in figs.iterdir()))
