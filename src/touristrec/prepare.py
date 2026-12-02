"""Cleaning + interaction-matrix construction from the raw Foursquare files."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .data_loading import (assign_cities, classify_category, find_raw_files, load_checkins_for_venues,
                           load_cities, load_pois)


def iterative_core(df: pd.DataFrame, min_user: int, min_item: int, max_iter: int = 30) -> pd.DataFrame:
    """k-core filter on unique (user, venue) pairs."""
    for _ in range(max_iter):
        n0 = len(df)
        ic = df["venue_id"].value_counts()
        df = df[df["venue_id"].isin(ic[ic >= min_item].index)]
        uc = df["user_id"].value_counts()
        df = df[df["user_id"].isin(uc[uc >= min_user].index)]
        if len(df) == n0:
            break
    return df


def list_categories(raw_dir: Path | str, top: int = 60):
    """Helper for tuning THEME_PATTERNS: matched vs unmatched category counts."""
    files = find_raw_files(raw_dir)
    pois = load_pois(files["pois"])
    pois["theme"] = pois["category"].map(classify_category)
    counts = pois.groupby(["category", "theme"], dropna=False).size().reset_index(name="venues")
    return counts.sort_values("venues", ascending=False).head(top * 3)


def build_interactions(raw_dir=config.RAW_DIR, min_user_venues=config.MIN_USER_VENUES,
                       min_item_users=config.MIN_ITEM_USERS, max_users=config.MAX_USERS,
                       seed=config.SEED, verbose=True):
    """Raw files -> (interactions, items, users, report). All columns here are REAL data."""
    log = print if verbose else (lambda *a, **k: None)
    report: dict = {}
    files = find_raw_files(raw_dir)

    # 1. venues -> attraction filter
    pois = load_pois(files["pois"])
    report["raw_venues"] = int(len(pois))
    pois = pois.drop_duplicates("venue_id")
    pois["theme"] = pois["category"].map(classify_category)
    attractions = pois.dropna(subset=["theme"]).copy()
    report["attraction_venues"] = int(len(attractions))
    report["themes"] = attractions["theme"].value_counts().to_dict()
    log(f"[1] venues: {len(pois):,} -> attraction-type venues: {len(attractions):,}")

    # 2. check-ins for those venues (streamed)
    chk = load_checkins_for_venues(files["checkins"], attractions["venue_id"])
    report["attraction_checkins"] = int(len(chk))
    log(f"[2] attraction check-ins: {len(chk):,}")
    chk = chk.drop_duplicates(subset=["user_id", "venue_id", "ts"])
    report["checkins_after_dedupe"] = int(len(chk))

    # 3. aggregate to unique user-venue interactions (implicit feedback)
    inter = (chk.groupby(["user_id", "venue_id"])
                .agg(n_checkins=("ts", "size"), first_ts=("ts", "min"), last_ts=("ts", "max"))
                .reset_index())
    report["unique_pairs_before_core"] = int(len(inter))
    log(f"[3] unique user-venue pairs: {len(inter):,}")

    # 4. k-core + optional user cap
    inter = iterative_core(inter, min_user_venues, min_item_users)
    report["pairs_after_core"] = int(len(inter))
    if max_users and inter["user_id"].nunique() > max_users:
        rng = np.random.default_rng(seed)
        keep = rng.choice(inter["user_id"].unique(), size=max_users, replace=False)
        inter = inter[inter["user_id"].isin(keep)]
        inter = iterative_core(inter, min_user_venues, min_item_users)
        report["user_cap_applied"] = max_users
    log(f"[4] after k-core (>= {min_user_venues} venues/user, >= {min_item_users} users/venue): {len(inter):,}")

    # 5. index mapping
    inter = inter.reset_index(drop=True)
    inter["user_idx"] = pd.factorize(inter["user_id"])[0]
    inter["item_idx"] = pd.factorize(inter["venue_id"])[0]

    # 6. items (real attributes: location, category, theme, country, city)
    item_ids = inter.drop_duplicates("item_idx").sort_values("item_idx")["venue_id"]
    items = attractions.set_index("venue_id").loc[item_ids.to_numpy()].reset_index()
    items = assign_cities(items, load_cities(files["cities"]))
    items.insert(0, "item_idx", np.arange(len(items)))
    stats = inter.groupby("item_idx").agg(n_users=("user_idx", "nunique"), n_checkins=("n_checkins", "sum"))
    items = items.merge(stats, left_on="item_idx", right_index=True, how="left")

    # 7. users (real, behaviour-derived: home country, theme interests)
    inter = inter.merge(items[["item_idx", "theme", "country"]], on="item_idx", how="left")
    users = inter.groupby("user_idx").agg(
        user_id=("user_id", "first"), n_items=("item_idx", "nunique"), n_checkins=("n_checkins", "sum")
    )
    users["home_country"] = inter.groupby("user_idx")["country"].agg(lambda s: s.value_counts().index[0])
    shares = pd.crosstab(inter["user_idx"], inter["theme"], normalize="index")
    for t in config.THEMES:
        users[f"share_{t}"] = shares[t] if t in shares.columns else 0.0
    users["top_theme"] = users[[f"share_{t}" for t in config.THEMES]].idxmax(axis=1).str.replace("share_", "", regex=False)
    users = users.reset_index()
    inter = inter.drop(columns=["theme", "country"])

    report.update(n_users=int(len(users)), n_items=int(len(items)), n_interactions=int(len(inter)),
                  sparsity=float(1 - len(inter) / (len(users) * len(items))),
                  n_countries=int(items["country"].nunique()), n_cities=int(items["city"].nunique()))
    log(f"[done] users={len(users):,} items={len(items):,} interactions={len(inter):,} "
        f"countries={report['n_countries']} sparsity={report['sparsity']:.4%}")
    return inter, items, users, report


def save_processed(inter, items, users, report, out_dir=config.PROCESSED_DIR):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in (("interactions", inter), ("items", items), ("users", users)):
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
        df.to_csv(out_dir / f"{name}.csv.gz", index=False)   # fallback copy, no pyarrow needed to read
    (out_dir / "cleaning_report.json").write_text(json.dumps(report, indent=2))


_STR_COLS = {"interactions": ["user_id", "venue_id"],
             "items": ["venue_id", "category", "country_code", "theme", "city", "country", "name"],
             "users": ["user_id", "home_country", "top_theme"]}
_DATE_COLS = {"interactions": ["first_ts", "last_ts"], "items": [], "users": []}


def _read_table(d: Path, name: str) -> pd.DataFrame:
    """Read parquet if possible; fall back to the .csv.gz copy (for machines where the
    pyarrow parquet engine is blocked, e.g. by an Application Control policy)."""
    pq, csv_path = d / f"{name}.parquet", d / f"{name}.csv.gz"
    if pq.exists():
        try:
            return pd.read_parquet(pq)
        except Exception:
            if not csv_path.exists():
                raise
    if not csv_path.exists():
        raise FileNotFoundError(f"No processed data in {d}. Run scripts/01_build_dataset.py first.")
    head = pd.read_csv(csv_path, nrows=0).columns
    df = pd.read_csv(csv_path, dtype={c: str for c in _STR_COLS[name] if c in head},
                     keep_default_na=False, na_values=[""])
    for c in _DATE_COLS[name]:
        if c in df:
            df[c] = pd.to_datetime(df[c], utc=True)
    return df


def load_processed(processed_dir=config.PROCESSED_DIR):
    d = Path(processed_dir)
    inter = _read_table(d, "interactions")
    items = _read_table(d, "items")
    users = _read_table(d, "users")
    names = d / "item_names.csv"          # optional output of scripts/03_enrich_names.py
    if names.exists():
        nm = pd.read_csv(names, dtype=str)
        items = items.drop(columns=["name"], errors="ignore").merge(nm, on="venue_id", how="left")
    if "name" not in items.columns:
        items["name"] = np.nan
    items["label"] = make_labels(items)
    return inter, items, users


def make_labels(items: pd.DataFrame) -> pd.Series:
    fallback = items["category"].astype(str) + " · " + items["city"].astype(str) + ", " + items["country"].astype(str)
    named = items["name"].notna() & (items["name"].astype(str).str.len() > 0)
    return pd.Series(np.where(named, items["name"].astype(str) + " (" + items["city"].astype(str) + ")", fallback),
                     index=items.index)
