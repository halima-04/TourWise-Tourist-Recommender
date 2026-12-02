"""Extra analysis for the dashboard: bootstrap confidence intervals, HR@K curves,
segment (fairness) results and recommendation exposure.

Run AFTER scripts/01_build_dataset.py and scripts/02_run_experiments.py (it reuses the
tuned SVD size and hybrid weights saved in reports/).

Usage:  python scripts/03_extra_analysis.py [--processed data/processed] [--reports reports]

Writes to reports/: bootstrap_ci.csv, paired_differences.csv, hr_curve.csv,
segment_results.csv, exposure_country.csv, exposure_theme.csv, eval_sample.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from touristrec import config  # noqa: E402
from touristrec.evaluation import hit_curve, per_user_scores  # noqa: E402
from touristrec.pipeline import PRETTY, rebuild_final  # noqa: E402

POP, KNN, SVD, SVDD, HYB, CONTENT = (PRETTY["pop"], PRETTY["knn"], PRETTY["svd"], PRETTY["svd_debiased"],
                                     PRETTY["hybrid"], PRETTY["content"])
PAIRS = [(HYB, KNN), (HYB, POP), (KNN, POP), (SVD, POP), (CONTENT, POP), (HYB, SVD), (SVDD, SVD)]
METRICS = ("HR", "NDCG", "MRR")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default=str(config.PROCESSED_DIR))
    ap.add_argument("--reports", default=str(config.REPORTS_DIR))
    ap.add_argument("--max-eval-users", type=int, default=5000)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    reports = Path(a.reports)
    reports.mkdir(parents=True, exist_ok=True)

    out = rebuild_final(a.processed, reports)
    models, test, items, users, inter, R = (out[k] for k in ("models", "test", "items", "users", "inter", "R_trval"))

    # same evaluation sample as scripts/02_run_experiments.py
    t_users, t_items = test["user_idx"].to_numpy(), test["item_idx"].to_numpy()
    if len(t_users) > a.max_eval_users:
        sel = np.random.default_rng(config.SEED).choice(len(t_users), a.max_eval_users, replace=False)
        t_users, t_items = t_users[sel], t_items[sel]
    n = len(t_users)
    print(f"evaluating {n:,} test travellers")
    recs = {PRETTY[k]: m.recommend(t_users, k=50) for k, m in models.items()}
    scores = {name: per_user_scores(r, t_items, 10) for name, r in recs.items()}

    # --- 1. bootstrap confidence intervals (same resamples for every model => paired comparisons)
    rng = np.random.default_rng(config.SEED)
    idx = rng.integers(0, n, size=(a.boot, n))
    boot = {(m, k): np.array(scores[m][k])[idx].mean(axis=1) for m in scores for k in METRICS}
    rows = []
    for m in scores:
        for k in METRICS:
            lo, hi = np.percentile(boot[(m, k)], [2.5, 97.5])
            rows.append({"model": m, "metric": f"{k}@10", "mean": scores[m][k].mean(), "lo": lo, "hi": hi})
    pd.DataFrame(rows).to_csv(reports / "bootstrap_ci.csv", index=False)

    prow = []
    for m1, m2 in PAIRS:
        for k in METRICS:
            d = boot[(m1, k)] - boot[(m2, k)]
            lo, hi = np.percentile(d, [2.5, 97.5])
            prow.append({"model_a": m1, "model_b": m2, "metric": f"{k}@10",
                         "diff": scores[m1][k].mean() - scores[m2][k].mean(), "lo": lo, "hi": hi})
    pd.DataFrame(prow).to_csv(reports / "paired_differences.csv", index=False)

    # --- 2. HR@K curves
    curve = pd.DataFrame({name: hit_curve(r, t_items, 50) for name, r in recs.items()},
                         index=pd.Index(range(1, 51), name="K"))
    curve.to_csv(reports / "hr_curve.csv")

    # --- 3. segment results (fairness across kinds of travellers)
    hist = np.diff(R.indptr)[t_users]
    q1, q2 = np.quantile(hist, [1 / 3, 2 / 3])
    activity = np.select([hist <= q1, hist <= q2], [f"Light (<= {q1:.0f} visits)", f"Medium ({q1 + 1:.0f}-{q2:.0f} visits)"],
                         default=f"Heavy (> {q2:.0f} visits)")
    urow = users.set_index("user_idx").loc[t_users]
    budget = urow["budget_level"].map({1: "Budget level 1 (low)", 2: "Budget level 2 (medium)", 3: "Budget level 3 (high)"}).to_numpy()
    top_home = urow["home_country"].value_counts().head(8).index
    home = np.where(urow["home_country"].isin(top_home), urow["home_country"], "Other countries")
    segs = {"Activity level": activity, "Budget level": budget, "Home country": home,
            "Main interest": urow["top_theme"].to_numpy()}
    rows = []
    for stype, labels in segs.items():
        for val in pd.unique(labels):
            mask = labels == val
            if mask.sum() < 30:
                continue
            for m in scores:
                rows.append({"segment_type": stype, "segment": val, "n_users": int(mask.sum()), "model": m,
                             "HR@10": scores[m]["HR"][mask].mean(), "NDCG@10": scores[m]["NDCG"][mask].mean()})
    pd.DataFrame(rows).to_csv(reports / "segment_results.csv", index=False)

    # --- 4. exposure: who gets recommended (country and theme)
    for col, fname in (("country", "exposure_country.csv"), ("theme", "exposure_theme.csv")):
        cat = items[col].value_counts(normalize=True).rename("catalogue_share")
        inter_share = (inter.merge(items[["item_idx", col]], on="item_idx")[col].value_counts(normalize=True)
                       .rename("interaction_share"))
        tab = pd.concat([cat, inter_share], axis=1)
        for name, r in recs.items():
            shares = items[col].to_numpy()[r[:, :10].ravel()]
            tab[name] = pd.Series(shares).value_counts(normalize=True)
        tab = tab.fillna(0.0).rename_axis(col).reset_index().sort_values("interaction_share", ascending=False)
        tab.to_csv(reports / fname, index=False)

    (reports / "eval_sample.json").write_text(json.dumps({"n_eval_users": n, "n_bootstrap": a.boot}))
    print("Wrote bootstrap_ci, paired_differences, hr_curve, segment_results, exposure_country, exposure_theme to", reports)
    print("\nPaired differences on HR@10:")
    print(pd.DataFrame(prow).query("metric == 'HR@10'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
