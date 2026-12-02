"""SYNTHETIC enrichment of the real Foursquare data.

The raw data has real users, venues, locations, categories and check-in times but NO
price, budget or rating. This module adds them, documented and reproducible (seeded).

Everything added here is prefixed/flagged as synthetic in docs/DATA_DICTIONARY.md:
    items : price_level, entry_fee_usd, visit_hours, avg_rating
    users : budget_level, max_entry_fee_usd
    interactions : rating   (1-5, synthetic explicit feedback)

Ranking evaluation (HR/NDCG/...) uses only the REAL held-out check-ins; the synthetic
rating is used only for the optional MAE/RMSE rating-prediction experiment and for
budget / quality filters in the demo. Illustrative assumptions, not official statistics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

# price level: 0 = free, 1 = low, 2 = medium, 3 = high. Probabilities per theme.
THEME_PRICE_PROBS = {
    "Nature & Outdoors": [0.72, 0.18, 0.08, 0.02],
    "Beaches & Water": [0.78, 0.12, 0.07, 0.03],
    "Landmarks & Views": [0.60, 0.15, 0.15, 0.10],
    "Culture & History": [0.20, 0.35, 0.33, 0.12],
    "Arts": [0.25, 0.35, 0.30, 0.10],
    "Religious & Spiritual": [0.65, 0.20, 0.10, 0.05],
    "Family & Fun": [0.03, 0.15, 0.42, 0.40],
}
LEVEL_FEE_USD = {0: 0.0, 1: 5.0, 2: 16.0, 3: 42.0}
THEME_VISIT_HOURS = {
    "Nature & Outdoors": 2.5, "Beaches & Water": 3.0, "Landmarks & Views": 1.0,
    "Culture & History": 2.0, "Arts": 1.5, "Religious & Spiritual": 1.0, "Family & Fun": 4.0,
}
HIGH_COST = {"CH", "NO", "IS", "JP", "US", "GB", "AU", "SG", "DK", "SE", "FI", "NZ", "CA", "AE", "LU", "IE", "HK", "QA"}
LOW_COST = {"IN", "ID", "TH", "VN", "PH", "EG", "MA", "TR", "MX", "BR", "CO", "PE", "AR", "ZA", "KE", "TZ", "PK", "BD",
            "LK", "NP", "KH", "UA", "RO", "BG", "MY", "CN", "JO", "TN", "KZ", "RU", "BY", "EC", "BO", "PY", "NG", "GH"}
BUDGET_MAX_FEE = {1: 10.0, 2: 30.0, 3: 100.0}


def _country_factor(cc: pd.Series) -> np.ndarray:
    return np.where(cc.isin(HIGH_COST), 1.4, np.where(cc.isin(LOW_COST), 0.55, 1.0))


def add_synthetic_items(items: pd.DataFrame, seed: int = config.SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    items = items.copy()
    lv = np.zeros(len(items), dtype=int)
    for theme, probs in THEME_PRICE_PROBS.items():
        m = (items["theme"] == theme).to_numpy()
        lv[m] = rng.choice(4, size=m.sum(), p=probs)
    items["price_level"] = lv
    base = pd.Series(lv).map(LEVEL_FEE_USD).to_numpy()
    fee = base * _country_factor(items["country_code"]) * rng.lognormal(0, 0.25, len(items))
    items["entry_fee_usd"] = np.round(fee, 0)
    items["visit_hours"] = items["theme"].map(THEME_VISIT_HOURS).fillna(1.5) * rng.lognormal(0, 0.2, len(items))
    items["visit_hours"] = items["visit_hours"].round(1)
    items["quality_latent"] = rng.normal(0, 1, len(items))   # internal, used to generate ratings
    return items


def add_synthetic_users(users: pd.DataFrame, items: pd.DataFrame, inter: pd.DataFrame,
                        seed: int = config.SEED) -> pd.DataFrame:
    """budget_level from the (synthetic) price level of venues each user visited, plus noise."""
    rng = np.random.default_rng(seed + 1)
    users = users.copy()
    mean_price = (inter.merge(items[["item_idx", "price_level"]], on="item_idx")
                       .groupby("user_idx")["price_level"].mean().reindex(users["user_idx"]).to_numpy())
    score = mean_price + rng.normal(0, 0.45, len(users))
    q1, q2 = np.quantile(score, [0.33, 0.8])
    users["budget_level"] = np.where(score <= q1, 1, np.where(score <= q2, 2, 3))
    users["max_entry_fee_usd"] = users["budget_level"].map(BUDGET_MAX_FEE)
    users["user_bias"] = rng.normal(0, 0.3, len(users))
    return users


def add_synthetic_ratings(inter: pd.DataFrame, items: pd.DataFrame, users: pd.DataFrame,
                          seed: int = config.SEED) -> pd.DataFrame:
    """Explicit 1-5 rating = item quality + user bias + interest affinity + repeat visits
    - budget mismatch + noise. Mixes real signals (themes visited, repeat check-ins) with
    random components so it is plausible but not perfectly recoverable."""
    rng = np.random.default_rng(seed + 2)
    df = inter.merge(items[["item_idx", "theme", "price_level", "quality_latent"]], on="item_idx")
    df = df.merge(users[["user_idx", "budget_level", "user_bias"] + [f"share_{t}" for t in config.THEMES]],
                  on="user_idx")
    share = np.zeros(len(df))
    for t in config.THEMES:
        m = (df["theme"] == t).to_numpy()
        share[m] = df.loc[m, f"share_{t}"].to_numpy()
    r = (3.3 + 0.5 * df["quality_latent"].to_numpy() + df["user_bias"].to_numpy()
         + 1.2 * (share - 0.25) + 0.35 * np.log(df["n_checkins"].to_numpy())
         - 0.4 * np.maximum(0, df["price_level"].to_numpy() - df["budget_level"].to_numpy())
         + rng.normal(0, 0.55, len(df)))
    out = inter.copy()
    out["rating"] = np.clip(np.rint(r), 1, 5).astype(int)
    return out


def enrich(inter: pd.DataFrame, items: pd.DataFrame, users: pd.DataFrame, seed: int = config.SEED):
    items = add_synthetic_items(items, seed)
    users = add_synthetic_users(users, items, inter, seed)
    inter = add_synthetic_ratings(inter, items, users, seed)
    items = items.merge(inter.groupby("item_idx")["rating"].mean().rename("avg_rating"),
                        left_on="item_idx", right_index=True, how="left")
    items["avg_rating"] = items["avg_rating"].round(2)
    return inter, items, users
