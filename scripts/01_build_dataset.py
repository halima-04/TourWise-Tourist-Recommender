"""Raw Foursquare files -> cleaned, enriched (real + synthetic) processed dataset.

Usage:  python scripts/01_build_dataset.py [--raw data/raw] [--out data/processed]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from touristrec import config  # noqa: E402
from touristrec.prepare import build_interactions, save_processed  # noqa: E402
from touristrec.synth import enrich  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(config.RAW_DIR))
    ap.add_argument("--out", default=str(config.PROCESSED_DIR))
    ap.add_argument("--min-user", type=int, default=config.MIN_USER_VENUES)
    ap.add_argument("--min-item", type=int, default=config.MIN_ITEM_USERS)
    ap.add_argument("--max-users", type=int, default=config.MAX_USERS, help="0 = no cap")
    a = ap.parse_args()

    inter, items, users, report = build_interactions(a.raw, a.min_user, a.min_item, a.max_users or None)
    inter, items, users = enrich(inter, items, users)
    report["synthetic_fields"] = {
        "items": ["price_level", "entry_fee_usd", "visit_hours", "avg_rating"],
        "users": ["budget_level", "max_entry_fee_usd"],
        "interactions": ["rating"],
    }
    save_processed(inter, items, users, report, a.out)
    print(json.dumps(report, indent=2, default=str))
    print(f"\nSaved to {a.out}")


if __name__ == "__main__":
    main()
