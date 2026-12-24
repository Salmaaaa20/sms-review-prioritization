"""Redraw Figs. 1-3 from the aggregate CSV/JSON files in results/ (no training)."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from corpora import R

F = R / "figures"


def fig1():
    s = pd.read_csv(R / "size.csv")
    g = s.groupby("train_n").agg(
        e=("errors", "mean"), e_lo=("errors", "min"), e_hi=("errors", "max"),
        r=("remaining", "mean"), r_lo=("remaining", "min"), r_hi=("remaining", "max"),
    )
    x = g.index.to_numpy()
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for col, lab, st in (("e", "All errors", "-o"), ("r", "Outside queue", "--s")):
        ax.errorbar(x, g[col], yerr=[g[col] - g[col + "_lo"], g[col + "_hi"] - g[col]],
                    fmt=st, ms=3, capsize=2, label=lab)
    ax.set_xscale("log")
    ax.set_xticks(x, [f"{v:,}" for v in x], fontsize=7)
    ax.set_xlabel("Training messages (log scale)")
    ax.set_ylabel(f"Errors on {int(s.n.iloc[0]):,} messages")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(F / "training.pdf")


def fig2():
    g = pd.read_json(R / "fig2_gains.json")
    models = [m for m in ["NB", "Word", "Char", "Frozen", "Tuned", "Blend"] if m in set(g.model)]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for k, (t, off) in enumerate((("Super", -0.15), ("ExAIS", 0.15))):
        sub = g[g.test == t].set_index("model").loc[models]
        y = np.arange(len(models)) + off
        lo = sub.G - sub.G_ci.map(lambda c: c[0])
        hi = sub.G_ci.map(lambda c: c[1]) - sub.G
        ax.errorbar(sub.G, y, xerr=[lo, hi], fmt="o" if k == 0 else "s", ms=3, capsize=2,
                    label="Super SMS" if t == "Super" else "ExAIS")
    ax.axvline(0, lw=0.6, color="grey")
    ax.set_yticks(range(len(models)), models)
    ax.invert_yaxis()
    ax.set_xlabel("Extra errors per 100 reviews over random sampling", fontsize=7)
    ax.legend(fontsize=7, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(F / "gain.pdf")


def fig3():
    c = pd.read_csv(R / "fig3_curve.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
    for ax, t, name in zip(axes, ("Super", "ExAIS"), ("(a) Super SMS", "(b) ExAIS")):
        d = c[c.test == t]
        x = 100 * d.fraction
        ax.plot(x, d.confidence_risk_pct, "-o", ms=3, label="Confidence")
        ax.plot(x, d.random_risk_pct, "--", label="Random (expected)")
        ax.plot(x, d.oracle_risk_pct, ":", label="Perfect ranking")
        ax.set_title(name, loc="left", fontsize=8)
        ax.set_xlabel("Messages sent to review (%)")
    axes[0].set_ylabel("Automated error rate (%)")
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(F / "workload.pdf")


if __name__ == "__main__":
    F.mkdir(parents=True, exist_ok=True)
    fig1()
    fig2()
    fig3()
    print("wrote", sorted(p.name for p in F.iterdir()))
