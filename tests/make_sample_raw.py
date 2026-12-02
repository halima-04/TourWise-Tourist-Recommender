"""Generate a SMALL FAKE dataset in the exact raw Foursquare TIST2015 file format.

For smoke-testing the pipeline only (CI, offline development). It is NOT the project
dataset and must never be reported as results. Usage:
    python tests/make_sample_raw.py data/sample_raw
"""
import sys
from pathlib import Path

import numpy as np

CITIES = [("Paris", 48.85, 2.35, "FR", "France"), ("Rome", 41.9, 12.5, "IT", "Italy"),
          ("Tokyo", 35.68, 139.69, "JP", "Japan"), ("New York", 40.71, -74.0, "US", "United States"),
          ("Istanbul", 41.01, 28.97, "TR", "Turkey"), ("Cairo", 30.04, 31.24, "EG", "Egypt"),
          ("Nairobi", -1.29, 36.82, "KE", "Kenya"), ("Rio de Janeiro", -22.9, -43.2, "BR", "Brazil"),
          ("Bangkok", 13.75, 100.5, "TH", "Thailand"), ("Sydney", -33.87, 151.2, "AU", "Australia")]
CATS = {"Museum": 2, "History Museum": 2, "Art Gallery": 3, "Castle": 2, "Historic Site": 2, "Monument / Landmark": 2,
        "Beach": 4, "Harbor / Marina": 4, "Park": 5, "Botanical Garden": 5, "Trail": 5, "Lake": 5, "Zoo": 0,
        "Aquarium": 0, "Theme Park": 0, "Temple": 1, "Church": 1, "Mosque": 1, "Plaza": 6, "Bridge": 6, "Scenic Lookout": 6}
THEME_OF = ["Family", "Religious", "Culture", "Arts", "Beach", "Nature", "Landmarks"]


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    cats = list(CATS)
    pois = []
    for c, (city, la, lo, cc, _) in enumerate(CITIES):
        for j in range(70):
            cat = cats[rng.integers(len(cats))]
            pois.append((f"v{c:02d}{j:03d}", la + rng.normal(0, 0.05), lo + rng.normal(0, 0.05), cat, cc, CATS[cat], c))
    pop = rng.pareto(1.2, len(pois)) + 1
    with open(out / "dataset_TIST2015_POIs.txt", "w") as f:
        for p in pois:
            f.write(f"{p[0]}\t{p[1]:.5f}\t{p[2]:.5f}\t{p[3]}\t{p[4]}\n")
    with open(out / "dataset_TIST2015_Cities.txt", "w") as f:
        for city, la, lo, cc, cn in CITIES:
            f.write(f"{city}\t{la}\t{lo}\t{cc}\t{cn}\tcity\n")
    kinds = np.array([p[5] for p in pois])
    cities_of = np.array([p[6] for p in pois])
    with open(out / "dataset_TIST2015_Checkins.txt", "w") as f:
        for u in range(1500):
            fav = rng.choice(7, 2, replace=False)
            home = rng.integers(len(CITIES))
            w = pop * np.where(np.isin(kinds, fav), 4.0, 1.0) * np.where(cities_of == home, 3.0, 1.0)
            w = w / w.sum()
            n = rng.integers(8, 40)
            for v in rng.choice(len(pois), n, p=w):
                day = rng.integers(1, 28)
                f.write(f"{u}\t{pois[v][0]}\tTue Apr {day:02d} {rng.integers(0,24):02d}:{rng.integers(0,60):02d}:00 +0000 2012\t0\n")
    print("sample raw data written to", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/sample_raw")
