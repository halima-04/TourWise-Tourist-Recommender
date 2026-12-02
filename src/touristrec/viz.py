"""Plot helpers for EDA and results (matplotlib only)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAVY, TEAL = "#0B2545", "#13A89E"


def _finish(fig, save):
    fig.tight_layout()
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=140)
    return fig


def long_tail(items: pd.DataFrame, save=None):
    pop = np.sort(items["n_users"].to_numpy())[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].loglog(np.arange(1, len(pop) + 1), pop, color=NAVY)
    ax[0].set(xlabel="Attraction rank", ylabel="Unique visitors", title="Popularity long tail (log-log)")
    cum = np.cumsum(pop) / pop.sum()
    ax[1].plot(np.arange(1, len(pop) + 1) / len(pop), cum, color=TEAL)
    ax[1].set(xlabel="Share of attractions (most popular first)", ylabel="Share of interactions",
              title="Cumulative interaction share")
    return _finish(fig, save)


def user_activity(users: pd.DataFrame, save=None):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(users["n_items"], bins=np.arange(users["n_items"].min(), min(users["n_items"].max(), 60) + 2), color=NAVY)
    ax.set(xlabel="Distinct attractions per user", ylabel="Users", title="User activity")
    return _finish(fig, save)


def bar_counts(series: pd.Series, title: str, top: int = 15, save=None, horizontal=True):
    s = series.value_counts().head(top)[::-1] if horizontal else series.value_counts().head(top)
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(s) + 1.5))
    (ax.barh if horizontal else ax.bar)(s.index.astype(str), s.values, color=TEAL)
    ax.set_title(title)
    return _finish(fig, save)


def world_scatter(items: pd.DataFrame, save=None):
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.scatter(items["lon"], items["lat"], s=2 + np.log1p(items["n_users"]), alpha=0.35, color=NAVY)
    ax.set(xlim=(-180, 180), ylim=(-60, 80), xlabel="Longitude", ylabel="Latitude",
           title="Attractions in the dataset (size ~ visitors)")
    ax.grid(alpha=0.2)
    return _finish(fig, save)


def rating_hist(inter: pd.DataFrame, save=None):
    fig, ax = plt.subplots(figsize=(5, 3.5))
    inter["rating"].value_counts().sort_index().plot.bar(ax=ax, color=TEAL)
    ax.set(xlabel="Synthetic rating", ylabel="Interactions", title="Synthetic rating distribution")
    return _finish(fig, save)


def metric_bars(results: pd.DataFrame, metrics=("HR@10", "NDCG@10", "MRR@10"), save=None):
    ax = results[list(metrics)].plot.bar(figsize=(9, 4), color=[NAVY, TEAL, "#8D99AE"])
    ax.set_title("Accuracy: Top-10 ranking metrics (higher is better)")
    ax.set_xticklabels(results.index, rotation=25, ha="right")
    return _finish(ax.figure, save)


def accuracy_vs_beyond(results: pd.DataFrame, y="Novelty@10", x="NDCG@10", save=None):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter(results[x], results[y], color=NAVY)
    for name, r in results.iterrows():
        ax.annotate(name, (r[x], r[y]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set(xlabel=x, ylabel=y, title=f"Accuracy vs {y}")
    ax.grid(alpha=0.25)
    return _finish(fig, save)
