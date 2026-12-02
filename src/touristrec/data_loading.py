"""Load the RAW Foursquare global-scale check-in dataset (Yang et al., TIST 2015).

Expected tab-separated, header-less files (put them in data/raw/):

* ``dataset_TIST2015_Checkins.txt`` : user_id, venue_id, utc_time, tz_offset_minutes
* ``dataset_TIST2015_POIs.txt``     : venue_id, latitude, longitude, category, country_code
* ``dataset_TIST2015_Cities.txt``   : city, latitude, longitude, country_code, country, city_type
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

DOWNLOAD_HELP = """
Raw Foursquare files not found in: {raw_dir}

Download the "Global-scale Check-in Dataset" (about 775 MB zipped) from Dingqi Yang's page:
  https://sites.google.com/site/yangdingqi/home/foursquare-dataset
Unzip it so these files sit in the raw folder:
  dataset_TIST2015_Checkins.txt, dataset_TIST2015_POIs.txt, dataset_TIST2015_Cities.txt
(Dataset citation: Yang, Zhang, Chen, Qu. NationTelescope, JNCA 2015.)
"""

_EXCLUDE = re.compile(config.EXCLUDE_PATTERN, re.IGNORECASE)
_THEMES = {t: re.compile(p, re.IGNORECASE) for t, p in config.THEME_PATTERNS.items()}


def find_raw_files(raw_dir: Path | str) -> dict[str, Path]:
    raw_dir = Path(raw_dir)
    found = {}
    for key, pattern in {"checkins": "*Checkins*.txt", "pois": "*POIs*.txt", "cities": "*Cities*.txt"}.items():
        matches = sorted(raw_dir.glob(pattern)) if raw_dir.exists() else []
        if not matches:
            raise FileNotFoundError(DOWNLOAD_HELP.format(raw_dir=raw_dir))
        found[key] = matches[0]
    return found


def classify_category(name: str) -> str | None:
    """Map a Foursquare venue category to a tourism theme (None = not an attraction)."""
    if not isinstance(name, str) or _EXCLUDE.search(name):
        return None
    for theme, rx in _THEMES.items():
        if rx.search(name):
            return theme
    return None


def load_pois(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path, sep="\t", header=None, quoting=csv.QUOTE_NONE, encoding="utf-8",
        names=["venue_id", "lat", "lon", "category", "country_code"],
        dtype={"venue_id": str, "category": str, "country_code": str},
        on_bad_lines="skip", encoding_errors="replace",
    )
    df = df.dropna(subset=["venue_id", "lat", "lon", "category"])
    return df


def load_cities(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path, sep="\t", header=None, quoting=csv.QUOTE_NONE, encoding="utf-8",
        names=["city", "lat", "lon", "country_code", "country", "city_type"],
        dtype={"city": str, "country_code": str, "country": str, "city_type": str},
        on_bad_lines="skip", encoding_errors="replace",
    )
    return df.dropna(subset=["city", "lat", "lon"])


def load_checkins_for_venues(path: Path, venue_ids, chunksize: int = 2_000_000) -> pd.DataFrame:
    """Stream the (huge) check-in file and keep only rows for the given venues."""
    venue_set = pd.Index(venue_ids)
    parts = []
    reader = pd.read_csv(
        path, sep="\t", header=None, quoting=csv.QUOTE_NONE, chunksize=chunksize,
        names=["user_id", "venue_id", "utc_time", "tz_offset"],
        dtype={"user_id": str, "venue_id": str, "utc_time": str},
        on_bad_lines="skip", encoding_errors="replace",
    )
    for chunk in reader:
        parts.append(chunk[chunk["venue_id"].isin(venue_set)])
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["user_id", "venue_id", "utc_time", "tz_offset"])
    df["ts"] = pd.to_datetime(df["utc_time"], format="%a %b %d %H:%M:%S %z %Y", utc=True, errors="coerce")
    df = df.dropna(subset=["ts"]).drop(columns=["utc_time"])
    return df


def assign_cities(pois: pd.DataFrame, cities: pd.DataFrame, max_km: float = config.MAX_CITY_DISTANCE_KM):
    """Attach nearest major city (and country name) to each venue."""
    from sklearn.neighbors import BallTree

    earth_km = 6371.0088
    tree = BallTree(np.radians(cities[["lat", "lon"]].to_numpy()), metric="haversine")
    dist, idx = tree.query(np.radians(pois[["lat", "lon"]].to_numpy()), k=1)
    dist_km = dist[:, 0] * earth_km
    near = dist_km <= max_km
    out = pois.copy()
    out["city"] = np.where(near, cities["city"].to_numpy()[idx[:, 0]], "Other / unlisted area")
    cc2name = cities.drop_duplicates("country_code").set_index("country_code")["country"]
    out["country"] = out["country_code"].map(cc2name).fillna(out["country_code"]).fillna("Unknown")
    return out
