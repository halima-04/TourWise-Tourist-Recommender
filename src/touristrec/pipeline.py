"""End-to-end experiment shared by the script, the notebooks and the Streamlit app."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .evaluation import evaluate_model, item_embeddings, ranking_metrics, rating_errors
from .models import (BiasedALSRatings, ContentBasedRecommender, HybridRecommender, ItemKNNRecommender,
                     PopularityRecommender, SVDRecommender)
from .prepare import load_processed
from .splits import temporal_leave_one_out, to_matrix


PRETTY = {"pop": "Popularity (baseline)", "content": "Content-based", "knn": "Item-kNN CF", "svd": "SVD (MF)",
          "svd_debiased": "SVD pop-discounted", "hybrid": "Hybrid (SVD+kNN+content)"}


def fit_models(R, items, n_factors: int = 64):
    """Fit all component models on matrix R. Returns an ordered dict (without the hybrid)."""
    models = {
        "pop": PopularityRecommender(),
        "content": ContentBasedRecommender(),
        "knn": ItemKNNRecommender(),
        "svd": SVDRecommender(n_factors=n_factors),
        "svd_debiased": SVDRecommender(n_factors=n_factors, alpha=0.4),
    }
    for m in models.values():
        m.fit(R, items)
    return models


def make_hybrid(models, R, weights):
    return HybridRecommender(models, weights).fit(R)


def run_experiment(processed_dir=config.PROCESSED_DIR, reports_dir=config.REPORTS_DIR,
                   max_eval_users: int = 5000, factor_grid=(8, 16, 32, 64, 128), seed: int = config.SEED,
                   verbose: bool = True):
    log = print if verbose else (lambda *a, **k: None)
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    inter, items, users = load_processed(processed_dir)
    n_users, n_items = len(users), len(items)

    train, val, test, info = temporal_leave_one_out(inter)
    log(f"split: train={len(train):,} val={len(val):,} test={len(test):,} {info}")
    R_train = to_matrix(train, n_users, n_items)
    R_trval = to_matrix(pd.concat([train, val]), n_users, n_items)

    # --- tune SVD latent dimension on validation NDCG@10 (models fitted on train only)
    v_users, v_items = val["user_idx"].to_numpy(), val["item_idx"].to_numpy()
    if len(v_users) > 3000:
        s = np.random.default_rng(seed).choice(len(v_users), 3000, replace=False)
        v_users, v_items = v_users[s], v_items[s]
    factor_rows = []
    for nf in factor_grid:
        rec = SVDRecommender(n_factors=nf).fit(R_train).recommend(v_users, k=config.MAIN_K)
        factor_rows.append({"n_factors": nf, **{k: v for k, v in ranking_metrics(rec, v_items, (config.MAIN_K,)).items()}})
    factor_table = pd.DataFrame(factor_rows)
    n_factors = int(factor_table.sort_values(f"NDCG@{config.MAIN_K}", ascending=False).iloc[0]["n_factors"])
    factor_table.to_csv(reports_dir / "svd_factor_tuning.csv", index=False)
    log(f"SVD factors chosen on validation: {n_factors}")

    # --- tune hybrid on validation (models fitted on train only)
    models_val = fit_models(R_train, items, n_factors)
    weights, tune_table = HybridRecommender.tune(
        {"svd": models_val["svd"], "knn": models_val["knn"], "content": models_val["content"], "pop": models_val["pop"]},
        R_train, val["user_idx"].to_numpy(), val["item_idx"].to_numpy(), seed=seed)
    log(f"hybrid weights: {weights}")
    tune_table.to_csv(reports_dir / "hybrid_tuning.csv", index=False)
    (reports_dir / "hybrid_weights.json").write_text(json.dumps(weights, indent=2))
    (reports_dir / "svd_factors.json").write_text(json.dumps({"n_factors": n_factors}))

    # --- final: refit on train+val, evaluate on test
    models = fit_models(R_trval, items, n_factors)
    models["hybrid"] = make_hybrid(models, R_trval, weights)
    pretty = PRETTY

    rng = np.random.default_rng(seed)
    t_users, t_items = test["user_idx"].to_numpy(), test["item_idx"].to_numpy()
    if len(t_users) > max_eval_users:
        sel = rng.choice(len(t_users), max_eval_users, replace=False)
        t_users, t_items = t_users[sel], t_items[sel]
    emb = item_embeddings(models["content"].F)
    country_idx = pd.factorize(items["country"])[0]
    item_pop = np.asarray(R_trval.sum(axis=0)).ravel()

    rows = {}
    for key, m in models.items():
        log(f"evaluating {pretty[key]} ...")
        rows[pretty[key]] = evaluate_model(m, t_users, t_items, item_pop, n_users, emb, country_idx)
    results = pd.DataFrame(rows).T
    results.to_csv(reports_dir / "results_ranking.csv")

    # --- rating prediction on SYNTHETIC ratings (supplementary)
    mf = BiasedALSRatings().fit(train["user_idx"], train["item_idx"], train["rating"], n_users, n_items)
    ytrue = test["rating"].to_numpy()
    tu, ti = test["user_idx"].to_numpy(), test["item_idx"].to_numpy()
    rating_rows = {
        "Global mean": rating_errors(ytrue, np.full(len(ytrue), train["rating"].mean())),
        "User+item bias baseline": rating_errors(ytrue, mf.predict(tu, ti, use_mf=False)),
        "Biased MF (ALS)": rating_errors(ytrue, mf.predict(tu, ti, use_mf=True)),
    }
    rating_results = pd.DataFrame(rating_rows).T
    rating_results.to_csv(reports_dir / "results_rating.csv")
    log("\n" + results.round(4).to_string() + "\n\n" + rating_results.round(4).to_string())

    return {"results": results, "rating_results": rating_results, "weights": weights, "tune_table": tune_table,
            "models": models, "R_trval": R_trval, "split_info": info,
            "splits": (train, val, test), "items": items, "users": users, "inter": inter}


def rebuild_final(processed_dir=config.PROCESSED_DIR, reports_dir=config.REPORTS_DIR):
    """Refit the final models (train + validation) using the tuned settings saved by run_experiment
    (reports/svd_factors.json and hybrid_weights.json), without repeating the tuning."""
    reports_dir = Path(reports_dir)
    inter, items, users = load_processed(processed_dir)
    n_users, n_items = len(users), len(items)
    train, val, test, info = temporal_leave_one_out(inter)
    R_trval = to_matrix(pd.concat([train, val]), n_users, n_items)
    sf, hw = reports_dir / "svd_factors.json", reports_dir / "hybrid_weights.json"
    n_factors = json.loads(sf.read_text())["n_factors"] if sf.exists() else 32
    weights = json.loads(hw.read_text()) if hw.exists() else {"svd": 1.0, "knn": 0.5, "content": 0.25, "pop": 0.0}
    models = fit_models(R_trval, items, n_factors)
    models["hybrid"] = make_hybrid(models, R_trval, weights)
    return {"models": models, "R_trval": R_trval, "test": test, "items": items, "users": users, "inter": inter}
