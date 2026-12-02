"""Top-N tables, explanations and a cold-start (new traveller) recommender."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

SHOW_COLS = ["label", "theme", "city", "country", "price_level", "entry_fee_usd", "avg_rating", "n_users"]


def top_n_table(model, user_idx: int, items: pd.DataFrame, k: int = 10, filters: dict | None = None,
                fetch: int = 300) -> pd.DataFrame:
    """Top-k recommendations for one user, optionally filtered by city/country/theme/max fee."""
    filters = filters or {}
    cand = model.recommend([user_idx], k=min(fetch, model.n_items))[0]
    df = items.iloc[cand].copy()
    df["rank_raw"] = np.arange(1, len(df) + 1)
    if filters.get("countries"):
        df = df[df["country"].isin(filters["countries"])]
    if filters.get("cities"):
        df = df[df["city"].isin(filters["cities"])]
    if filters.get("themes"):
        df = df[df["theme"].isin(filters["themes"])]
    if filters.get("max_fee") is not None and "entry_fee_usd" in df:
        df = df[df["entry_fee_usd"] <= filters["max_fee"]]
    df = df.head(k).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df[["rank"] + [c for c in SHOW_COLS if c in df.columns] + ["lat", "lon", "item_idx"]]


def explain(user_idx: int, item_idx: int, knn_model, content_model, items: pd.DataFrame, users: pd.DataFrame) -> str:
    """Short, human-readable reason for one recommendation."""
    reasons = []
    seen = knn_model.R[user_idx].indices
    if len(seen):
        col = knn_model.S[seen][:, item_idx].toarray().ravel()
        if col.max() > 0:
            j = seen[col.argmax()]
            reasons.append(f"travellers who visited “{items.at[j, 'label']}” also visit it")
    theme = items.at[item_idx, "theme"]
    row = users.loc[users["user_idx"] == user_idx]
    if len(row) and f"share_{theme}" in row and float(row[f"share_{theme}"].iloc[0]) >= 0.2:
        reasons.append(f"matches your interest in {theme} ({float(row[f'share_{theme}'].iloc[0]):.0%} of your visits)")
    if len(row) and items.at[item_idx, "country"] == row["home_country"].iloc[0]:
        reasons.append("in your home country")
    return "; ".join(reasons) if reasons else "similar to attractions you have visited"


class ColdStartRecommender:
    """New traveller with no history: match stated interests, budget and place; rank by quality + popularity.

    score = 0.5 * interest_match + 0.3 * bayesian_quality + 0.2 * popularity
    (uses the SYNTHETIC rating / fee fields for quality and budget).
    """

    def __init__(self, items: pd.DataFrame, prior_weight: float = 5.0):
        self.items = items.reset_index(drop=True)
        gm = self.items["avg_rating"].mean()
        n = self.items["n_users"].to_numpy()
        self.quality = ((n * self.items["avg_rating"].fillna(gm).to_numpy() + prior_weight * gm) / (n + prior_weight))
        self.quality = (self.quality - self.quality.min()) / (np.ptp(self.quality) + 1e-9)
        lp = np.log1p(n)
        self.pop = (lp - lp.min()) / (np.ptp(lp) + 1e-9)

    def recommend(self, interests: dict, k: int = 10, max_fee: float | None = None,
                  countries=None, cities=None) -> pd.DataFrame:
        it = self.items
        total = sum(interests.values()) or 1.0
        match = it["theme"].map(lambda t: interests.get(t, 0.0) / total).to_numpy()
        match = match / (match.max() + 1e-9)
        score = 0.5 * match + 0.3 * self.quality + 0.2 * self.pop
        mask = np.ones(len(it), bool)
        if max_fee is not None:
            mask &= it["entry_fee_usd"].to_numpy() <= max_fee
        if countries:
            mask &= it["country"].isin(countries).to_numpy()
        if cities:
            mask &= it["city"].isin(cities).to_numpy()
        score = np.where(mask, score, -np.inf)
        top = np.argsort(-score)[:k]
        top = top[np.isfinite(score[top])]
        df = it.iloc[top].copy()
        df.insert(0, "rank", np.arange(1, len(df) + 1))
        return df[["rank"] + [c for c in SHOW_COLS if c in df.columns] + ["lat", "lon", "item_idx"]]
