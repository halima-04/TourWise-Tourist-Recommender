"""Ranking metrics, beyond-accuracy measures and rating-prediction errors."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from . import config


def item_embeddings(F, dim: int = 32, seed: int = config.SEED) -> np.ndarray:
    """Dense unit-norm item vectors (from REAL content features) used for diversity (ILD)."""
    dim = max(2, min(dim, F.shape[1] - 1, F.shape[0] - 1))
    return normalize(TruncatedSVD(dim, random_state=seed).fit_transform(F))


def ranking_metrics(rec: np.ndarray, held: np.ndarray, ks=config.K_VALUES) -> dict:
    """Leave-one-out: one held-out item per user, so Recall@K == HitRate@K."""
    hits = rec == np.asarray(held)[:, None]
    out = {}
    for k in ks:
        h = hits[:, :k]
        any_hit = h.any(1)
        pos = h.argmax(1)
        out[f"HR@{k}"] = any_hit.mean()
        out[f"NDCG@{k}"] = np.where(any_hit, 1 / np.log2(pos + 2), 0).mean()
        out[f"MRR@{k}"] = np.where(any_hit, 1 / (pos + 1), 0).mean()
    return out


def beyond_accuracy(rec: np.ndarray, k: int, n_items: int, item_pop: np.ndarray, n_users_train: int,
                    emb: np.ndarray, country_idx: np.ndarray) -> dict:
    top = rec[:, :k]
    pop = np.maximum(item_pop, 1)
    counts = np.bincount(top.ravel(), minlength=n_items).astype(float)
    srt = np.sort(counts)
    n = len(srt)
    gini = (2 * np.sum((np.arange(1, n + 1)) * srt) / (n * srt.sum()) - (n + 1) / n) if srt.sum() else 0.0
    E = emb[top]                                           # (U, k, d)
    sims = np.einsum("ukd,ujd->ukj", E, E)
    off_diag = (sims.sum((1, 2)) - np.trace(sims, axis1=1, axis2=2)) / (k * (k - 1))
    head = item_pop >= np.quantile(item_pop, 0.8)
    s = np.sort(country_idx[top], axis=1)
    return {
        f"Coverage@{k}": len(np.unique(top)) / n_items,
        f"Novelty@{k}": float(np.mean(-np.log2(pop[top] / n_users_train))),
        f"ILD@{k}": float(np.mean(1 - off_diag)),
        f"AvgPop@{k}": float(item_pop[top].mean()),
        f"HeadShare@{k}": float(head[top].mean()),
        f"Gini@{k}": float(gini),
        f"Countries/list@{k}": float((1 + (np.diff(s, axis=1) != 0).sum(1)).mean()),
    }


def evaluate_model(model, users, held, item_pop, n_users_train, emb, country_idx,
                   ks=config.K_VALUES, main_k=config.MAIN_K) -> dict:
    users, held = np.asarray(users), np.asarray(held)
    rec = model.recommend(users, k=max(ks))
    return {**ranking_metrics(rec, held, ks),
            **beyond_accuracy(rec, main_k, model.n_items, item_pop, n_users_train, emb, country_idx)}


def rating_errors(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {"RMSE": float(np.sqrt(np.mean((y_true - y_pred) ** 2))), "MAE": float(np.mean(np.abs(y_true - y_pred)))}


# ---------------------------------------------------------------- extra analysis helpers
def per_user_scores(rec: np.ndarray, held: np.ndarray, k: int = config.MAIN_K) -> dict:
    """Per-user hit / NDCG / MRR at k (one held-out item per user)."""
    hits = rec[:, :k] == np.asarray(held)[:, None]
    any_hit = hits.any(1)
    pos = hits.argmax(1)
    return {"HR": any_hit.astype(float),
            "NDCG": np.where(any_hit, 1 / np.log2(pos + 2), 0.0),
            "MRR": np.where(any_hit, 1 / (pos + 1.0), 0.0)}


def hit_curve(rec: np.ndarray, held: np.ndarray, max_k: int = 50) -> np.ndarray:
    """HR@K for K = 1..max_k."""
    hits = rec[:, :max_k] == np.asarray(held)[:, None]
    pos = np.where(hits.any(1), hits.argmax(1), max_k + 1)
    return np.array([(pos < k).mean() for k in range(1, max_k + 1)])
