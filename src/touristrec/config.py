"""Central configuration for the Tourist Attraction Recommender project."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Folders can be overridden with environment variables (handy in Google Colab
# when the raw data lives on Google Drive).
RAW_DIR = Path(os.environ.get("TOURISTREC_RAW_DIR", PROJECT_ROOT / "data" / "raw"))
PROCESSED_DIR = Path(os.environ.get("TOURISTREC_PROCESSED_DIR", PROJECT_ROOT / "data" / "processed"))
REPORTS_DIR = Path(os.environ.get("TOURISTREC_REPORTS_DIR", PROJECT_ROOT / "reports"))

SEED = 42

# ---------------------------------------------------------------- data prep
MIN_USER_VENUES = 5        # a user must have visited >= 5 distinct attractions
MIN_ITEM_USERS = 5         # an attraction must have >= 5 distinct visitors
MAX_USERS = 15000          # random cap (after k-core) to keep Colab fast; None = no cap
MAX_CITY_DISTANCE_KM = 100 # venue -> nearest "major city" assignment radius

# ----------------------------------------------------------------- modelling
K_VALUES = (5, 10, 20)
MAIN_K = 10

# --------------------------------------------- attraction category -> theme
# Foursquare venue categories are matched (case-insensitive regex) in this order;
# the first theme that matches wins. Edit freely and re-run 01_build_dataset.
EXCLUDE_PATTERN = (
    r"\b(parking|park & ride|dog|skate|bar|pub|restaurant|cafe|café|coffee|hotel|hostel|motel|"
    r"station|airport|school|university|college|office|store|shop|mall|gym|pool|playground|"
    r"stadium|field|court|track|bank|hospital|church school)\b"
)

THEME_PATTERNS = {
    "Family & Fun": r"\b(zoo|aquarium|theme park|water park|amusement|circus|children'?s museum|safari)\b",
    "Religious & Spiritual": (
        r"\b(temple|shrine|church|cathedral|basilica|mosque|synagogue|monastery|buddhist|hindu|"
        r"religious|spiritual|chapel|abbey|pagoda|gurdwara)\b"
    ),
    "Culture & History": (
        r"\b(museum|historic|monument|landmark|castle|palace|memorial|ruins|archaeolog\w*|fort|"
        r"fortress|heritage|planetarium)\b"
    ),
    "Arts": r"\b(art gallery|gallery|sculpture|public art|street art)\b",
    "Beaches & Water": r"\b(beach|waterfront|harbou?r|marina|pier|island|bay|boardwalk)\b",
    "Nature & Outdoors": (
        r"\b(park|garden|botanical|nature|forest|mountain|trail|hik\w*|lake|river|waterfall|canyon|"
        r"volcano|hot spring|campground|ski area|cave)\b"
    ),
    "Landmarks & Views": (
        r"\b(plaza|bridge|lookout|viewpoint|fountain|tower|square|pedestrian|skyscraper|observation)\b"
    ),
}
THEMES = list(THEME_PATTERNS)
