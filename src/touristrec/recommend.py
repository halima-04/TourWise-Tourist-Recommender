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


# ------------------------------------------------------------------ re-ranking and explanations
COMPONENT_LABELS = {"knn": "Collaborative (similar travellers)", "svd": "Latent taste factors (SVD)",
                    "content": "Content match (your interests)", "pop": "Popularity"}


def _minmax(a):
    a = np.asarray(a, dtype=float)
    return (a - a.min()) / (np.ptp(a) + 1e-9)


def rerank(model, user_idx: int, items: pd.DataFrame, F, item_pop: np.ndarray, k: int = 10,
           variety: float = 0.0, hidden_gems: float = 0.0, filters: dict | None = None,
           n_cand: int = 200) -> pd.DataFrame:
    """Re-rank a model's top candidates.

    hidden_gems (0-1): blend relevance with how *unpopular* the item is.
    variety (0-1): MMR penalty for similarity to items already chosen (content features F).
    """
    filters = filters or {}
    cand = model.recommend([user_idx], k=min(n_cand, model.n_items))[0]
    raw = np.asarray(model.score_users([user_idx]))[0][cand]
    rel = _minmax((raw - raw.mean()) / (raw.std() + 1e-9))
    nov = _minmax(-np.log1p(item_pop[cand]))
    base = (1 - hidden_gems) * rel + hidden_gems * nov
    mask = np.ones(len(cand), bool)
    if filters.get("countries"):
        mask &= items["country"].iloc[cand].isin(filters["countries"]).to_numpy()
    if filters.get("max_fee") is not None:
        mask &= (items["entry_fee_usd"].iloc[cand] <= filters["max_fee"]).to_numpy()
    cand, base = cand[mask], base[mask]
    if len(cand) == 0:
        return items.iloc[[]].assign(rank=[])[["rank"]]
    sim = (F[cand] @ F[cand].T).toarray()
    chosen, remaining = [], list(range(len(cand)))
    for _ in range(min(k, len(cand))):
        if chosen:
            score = (1 - variety) * base[remaining] - variety * sim[np.ix_(remaining, chosen)].max(axis=1)
        else:
            score = base[remaining]
        j = remaining[int(np.argmax(score))]
        chosen.append(j)
        remaining.remove(j)
    df = items.iloc[cand[chosen]].copy()
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df[["rank"] + [c for c in SHOW_COLS if c in df.columns] + ["lat", "lon", "item_idx"]]


def list_stats(item_idx, items: pd.DataFrame, F, item_pop: np.ndarray, n_users: int) -> dict:
    """Beyond-accuracy summary of one recommendation list."""
    idx = np.asarray(item_idx)
    pop = np.maximum(item_pop[idx], 1)
    k = len(idx)
    if k > 1:
        s = (F[idx] @ F[idx].T).toarray()
        ild = 1 - (s.sum() - np.trace(s)) / (k * (k - 1))
    else:
        ild = 0.0
    return {"Average popularity (visitors)": float(pop.mean()),
            "Novelty (higher = less popular)": float(np.mean(-np.log2(pop / n_users))),
            "Variety (feature diversity)": float(ild),
            "Countries in list": int(items["country"].iloc[idx].nunique()),
            "Themes in list": int(items["theme"].iloc[idx].nunique())}


def score_breakdown(models: dict, user_idx: int, item_idx) -> pd.DataFrame:
    """Weighted contribution of each signal to the hybrid score, for the given items."""
    from .models import _zscore_rows
    idx = np.asarray(item_idx)
    w = models["hybrid"].weights
    out = {}
    for key in ("knn", "svd", "content", "pop"):
        if w.get(key, 0):
            z = _zscore_rows(models[key].score_users([user_idx]))[0]
            out[COMPONENT_LABELS[key]] = w[key] * z[idx]
    return pd.DataFrame(out, index=idx)


def similar_items(models: dict, item_idx: int, items: pd.DataFrame, n: int = 10):
    """(collaborative, content) neighbour tables for one attraction."""
    S = models["knn"].S
    row = S[item_idx].toarray().ravel()
    top = np.argsort(-row)[:n]
    top = top[row[top] > 0]
    collab = items.iloc[top][["label", "theme", "city", "country"]].assign(similarity=row[top])
    F = models["content"].F
    cs = (F @ F[item_idx].T).toarray().ravel()
    cs[item_idx] = -1
    topc = np.argsort(-cs)[:n]
    cont = items.iloc[topc][["label", "theme", "city", "country"]].assign(similarity=cs[topc])
    return collab, cont


# ---------------------------------------------------------------------------- trip planner
def _haversine(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))


def plan_trip(cold: "ColdStartRecommender", interests: dict, days: int = 3, hours_per_day: float = 7.0,
              max_fee: float | None = None, countries=None, cities=None, per_day: int = 5):
    """Pack the best-ranked attractions into days (by visit hours and proximity).

    Returns (plan_df, summary_dict). plan_df has day, stop, label, theme, city, entry_fee_usd, visit_hours, lat, lon.
    """
    pool = cold.recommend(interests, k=days * per_day * 2, max_fee=max_fee, countries=countries, cities=cities)
    if pool.empty:
        return pool, {}
    it = cold.items
    pool = pool.assign(visit_hours=it.loc[pool["item_idx"].to_numpy(), "visit_hours"].to_numpy())
    pool = pool[pool["visit_hours"] <= hours_per_day].reset_index(drop=True)
    day_items = [[] for _ in range(days)]
    hours = np.zeros(days)
    for _, r in pool.iterrows():
        if sum(len(d) for d in day_items) >= days * per_day:
            break
        ok = [d for d in range(days) if hours[d] + r["visit_hours"] <= hours_per_day and len(day_items[d]) < per_day]
        if not ok:
            continue
        empty = [d for d in ok if not day_items[d]]
        if empty:
            d = empty[0]
        else:
            d = min(ok, key=lambda d: np.mean([_haversine(r["lat"], r["lon"], x["lat"], x["lon"]) for x in day_items[d]]))
        day_items[d].append(r)
        hours[d] += r["visit_hours"]
    rows = []
    for d, lst in enumerate(day_items):
        if not lst:
            continue
        order, left = [lst[0]], lst[1:]
        while left:                                       # nearest-neighbour route within the day
            last = order[-1]
            nxt = min(left, key=lambda x: _haversine(last["lat"], last["lon"], x["lat"], x["lon"]))
            order.append(nxt)
            left = [x for x in left if x["item_idx"] != nxt["item_idx"]]
        for s, r in enumerate(order, 1):
            rows.append({"day": d + 1, "stop": s, "label": r["label"], "theme": r["theme"], "city": r["city"],
                         "entry_fee_usd": r["entry_fee_usd"], "visit_hours": r["visit_hours"],
                         "avg_rating": r.get("avg_rating"), "lat": r["lat"], "lon": r["lon"]})
    plan = pd.DataFrame(rows)
    summary = {"stops": len(plan), "total_fee": float(plan["entry_fee_usd"].sum()) if len(plan) else 0.0,
               "total_hours": float(plan["visit_hours"].sum()) if len(plan) else 0.0}
    return plan, summary
