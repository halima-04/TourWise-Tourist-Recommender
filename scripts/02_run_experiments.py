"""Train, tune and evaluate all recommenders; write tables and figures to reports/.

Usage:  python scripts/02_run_experiments.py [--processed data/processed] [--reports reports]
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from touristrec import config, viz  # noqa: E402
from touristrec.pipeline import run_experiment  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default=str(config.PROCESSED_DIR))
    ap.add_argument("--reports", default=str(config.REPORTS_DIR))
    ap.add_argument("--max-eval-users", type=int, default=5000)
    a = ap.parse_args()

    out = run_experiment(a.processed, a.reports, a.max_eval_users)
    fig_dir = Path(a.reports) / "figures"
    viz.long_tail(out["items"], fig_dir / "long_tail.png")
    viz.user_activity(out["users"], fig_dir / "user_activity.png")
    viz.world_scatter(out["items"], fig_dir / "world_map.png")
    viz.bar_counts(out["items"]["theme"], "Attractions per theme", save=fig_dir / "themes.png")
    viz.bar_counts(out["items"]["country"], "Top countries (attractions)", save=fig_dir / "countries.png")
    viz.rating_hist(out["inter"], fig_dir / "rating_hist.png")
    viz.metric_bars(out["results"], save=fig_dir / "accuracy.png")
    viz.accuracy_vs_beyond(out["results"], save=fig_dir / "accuracy_vs_novelty.png")
    print(f"\nTables and figures written to {a.reports}")


if __name__ == "__main__":
    main()
