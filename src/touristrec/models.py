"""Recommender models: popularity baseline, content-based, item-kNN CF, SVD (latent factor),
hybrid, plus a biased-MF rating predictor. Every Top-N model exposes
``fit(R, items)``, ``score_users(user_idx) -> (n_users, n_items)`` and ``recommend``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.preprocessing import normalize

from . import config


# ----------------------------------------------------------------------------- base
class BaseRecommender:
    name = "base"

    def fit(self, R: csr_matrix, items: pd.DataFrame | None = None):
        self.R = R.tocsr()
        self.n_users, self.n_items = R.shape
        self._fit(self.R, items)
        return self

    def _fit(self, R, items):  # pragma: no cover
        raise NotImplementedError

    def score_users(self, users) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def recommend(self, users, k: int = 10, batch_size: int = 1024, exclude_seen: bool = True) -> np.ndarray:
        users = np.asarray(users)
        k = min(k, self.n_items)
        out = np.empty((len(users), k), dtype=np.int64)
        for s in range(0, len(users), batch_size):
            b = users[s:s + batch_size]
            sc = np.array(self.score_users(b), dtype=np.float32)       # always a writable copy
            if exclude_seen:
                rows, cols = self.R[b].nonzero()
                sc[rows, cols] = -np.inf
            part = np.argpartition(-sc, k - 1, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(sc, part, axis=1), axis=1)
            out[s:s + len(b)] = np.take_along_axis(part, order, axis=1)
        return out


# ------------------------------------------------------------------------ baseline
class PopularityRecommender(BaseRecommender):
    """Most-visited attractions (unique visitors), identical for everyone."""
    name = "Popularity"

    def _fit(self, R, items):
        self.pop = np.asarray(R.sum(axis=0)).ravel().astype(np.float32)

    def score_users(self, users):
        return np.broadcast_to(self.pop, (len(users), self.n_items))


# ------------------------------------------------------------------- content-based
def build_item_features(items: pd.DataFrame, weights: dict | None = None, use_price: bool = True):
    """Sparse, L2-normalised item feature matrix from categorical attributes.

    Real fields: theme, category, country, city.  Synthetic field: price level (optional).
    Each field is one-hot encoded, IDF-damped and multiplied by a field weight.
    """
    weights = weights or {"theme": 1.0, "category": 1.0, "city": 0.7, "country": 0.5}
    if use_price and "price_level" in items.columns:
        weights = {**weights, "price_level": 0.3}
    n = len(items)
    blocks = []
    for col, w in weights.items():
        if col not in items.columns:
            continue
        codes, uniques = pd.factorize(items[col].fillna("unk").astype(str))
        counts = np.bincount(codes, minlength=len(uniques))
        idf = np.log((n + 1) / (counts + 1)) + 1.0
        blocks.append(csr_matrix((w * idf[codes], (np.arange(n), codes)), shape=(n, len(uniques))))
    from scipy.sparse import hstack
    return normalize(hstack(blocks).tocsr())


class ContentBasedRecommender(BaseRecommender):
    """User profile = mean of the feature vectors of visited attractions; cosine to every item."""
    name = "Content-based"

    def __init__(self, use_price: bool = True, weights: dict | None = None):
        self.use_price, self.weights = use_price, weights

    def _fit(self, R, items):
        self.F = build_item_features(items, self.weights, self.use_price)

    def user_profiles(self, users):
        P = (self.R[users] @ self.F).toarray()
        return normalize(P)

    def score_users(self, users):
        return (self.F @ self.user_profiles(users).T).T


# ------------------------------------------------------- neighbourhood collaborative
class ItemKNNRecommender(BaseRecommender):
    """Item-based neighbourhood CF with shrunk cosine similarity on binary visits."""
    name = "Item-kNN CF"

    def __init__(self, k: int = 100, shrink: float = 10.0, block: int = 1000):
        self.k, self.shrink, self.block = k, shrink, block

    def _fit(self, R, items):
        Rb = R.copy()
        Rb.data[:] = 1.0
        Rb = Rb.astype(np.float32).tocsr()
        RT = Rb.T.tocsr()
        norms = np.sqrt(np.asarray(Rb.sum(axis=0)).ravel()) + 1e-9
        n = self.n_items
        k = min(self.k, n - 1)
        rows, cols, vals = [], [], []
        for start in range(0, n, self.block):
            end = min(start + self.block, n)
            C = (RT[start:end] @ Rb).toarray()
            sim = C / (norms[start:end, None] * norms[None, :] + self.shrink)
            sim[np.arange(end - start), np.arange(start, end)] = 0.0
            idx = np.argpartition(-sim, k - 1, axis=1)[:, :k]
            v = np.take_along_axis(sim, idx, axis=1)
            keep = v > 0
            rows.append(np.repeat(np.arange(start, end), k).reshape(-1, k)[keep])
            cols.append(idx[keep])
            vals.append(v[keep])
        self.S = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))

    def score_users(self, users):
        return (self.R[users] @ self.S).toarray()


# ------------------------------------------------------------- matrix factorization
class SVDRecommender(BaseRecommender):
    """PureSVD latent-factor model on the binary user-item matrix.

    ``alpha`` > 0 applies a popularity discount (score / pop**alpha) at ranking time to
    counter popularity bias (diversity / novelty knob).
    """

    def __init__(self, n_factors: int = 64, alpha: float = 0.0, seed: int = config.SEED):
        self.n_factors, self.alpha, self.seed = n_factors, alpha, seed
        self.name = "SVD" if alpha == 0 else f"SVD (pop-discount {alpha})"

    def _fit(self, R, items):
        Rb = R.copy()
        Rb.data[:] = 1.0
        Rb = Rb.astype(np.float64)
        k = max(2, min(self.n_factors, min(Rb.shape) - 1))
        rng = np.random.default_rng(self.seed)
        U, s, Vt = svds(Rb, k=k, v0=rng.normal(size=min(Rb.shape)))
        self.UF = (U * s).astype(np.float32)
        self.V = Vt.T.astype(np.float32)
        pop = np.asarray(Rb.sum(axis=0)).ravel() + 1.0
        self.discount = (pop ** (-self.alpha)).astype(np.float32)

    def score_users(self, users):
        return (self.UF[users] @ self.V.T) * self.discount


# --------------------------------------------------------------------------- hybrid
def _zscore_rows(a):
    a = np.asarray(a, dtype=np.float32)
    return (a - a.mean(axis=1, keepdims=True)) / (a.std(axis=1, keepdims=True) + 1e-9)


class HybridRecommender(BaseRecommender):
    """Weighted blend of z-scored component scores (SVD + item-kNN + content + popularity)."""
    name = "Hybrid"

    def __init__(self, components: dict, weights: dict):
        self.components, self.weights = components, weights

    def fit(self, R, items=None):  # components are fitted by the caller
        self.R = R.tocsr()
        self.n_users, self.n_items = R.shape
        return self

    def score_users(self, users):
        total = 0.0
        for key, w in self.weights.items():
            if w:
                total = total + w * _zscore_rows(self.components[key].score_users(users))
        return total

    @staticmethod
    def tune(components: dict, R_train, val_users, val_items, grid=None, max_users: int = 1500,
             k: int = config.MAIN_K, seed: int = config.SEED):
        """Pick blend weights maximising validation NDCG@k. Returns (weights, table)."""
        import itertools
        rng = np.random.default_rng(seed)
        val_users, val_items = np.asarray(val_users), np.asarray(val_items)
        if len(val_users) > max_users:
            sel = rng.choice(len(val_users), max_users, replace=False)
            val_users, val_items = val_users[sel], val_items[sel]
        grid = grid or {"svd": [0, 0.5, 1.0], "knn": [0, 0.5, 1.0], "content": [0, 0.25, 0.5], "pop": [0, 0.15]}
        cache = {key: _zscore_rows(components[key].score_users(val_users)) for key in grid}
        seen_rows, seen_cols = R_train[val_users].nonzero()
        rows = []
        for combo in itertools.product(*grid.values()):
            if not any(combo):
                continue
            sc = sum(w * cache[key] for key, w in zip(grid, combo) if w)
            sc[seen_rows, seen_cols] = -np.inf
            top = np.argpartition(-sc, k - 1, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(sc, top, axis=1), axis=1)
            top = np.take_along_axis(top, order, axis=1)
            hit = top == val_items[:, None]
            pos = hit.argmax(1)
            ndcg = np.where(hit.any(1), 1 / np.log2(pos + 2), 0).mean()
            rows.append({**dict(zip(grid, combo)), f"val_NDCG@{k}": ndcg})
        table = pd.DataFrame(rows).sort_values(f"val_NDCG@{k}", ascending=False).reset_index(drop=True)
        best = {key: float(table.loc[0, key]) for key in grid}
        return best, table


# ------------------------------------------------------- explicit rating prediction
class BiasedALSRatings:
    """Biased matrix factorisation fitted with ALS on (synthetic) 1-5 ratings."""

    def __init__(self, n_factors: int = 24, reg: float = 8.0, n_iter: int = 8, bias_reg: float = 5.0,
                 seed: int = config.SEED):
        self.k, self.reg, self.n_iter, self.bias_reg, self.seed = n_factors, reg, n_iter, bias_reg, seed

    @staticmethod
    def _group(keys, n):
        order = np.argsort(keys, kind="stable")
        ptr = np.searchsorted(keys[order], np.arange(n + 1))
        return order, ptr

    def _als(self, order, ptr, other_idx, vals, other_factors, n_rows):
        k = self.k
        out = np.zeros((n_rows, k), dtype=np.float64)
        eye = self.reg * np.eye(k)
        for r in range(n_rows):
            s, e = ptr[r], ptr[r + 1]
            if e == s:
                continue
            sel = order[s:e]
            X = other_factors[other_idx[sel]]
            out[r] = np.linalg.solve(X.T @ X + eye, X.T @ vals[sel])
        return out

    def fit(self, u, i, r, n_users, n_items):
        u, i, r = np.asarray(u), np.asarray(i), np.asarray(r, dtype=np.float64)
        self.mu = r.mean()
        bu, bi = np.zeros(n_users), np.zeros(n_items)
        for _ in range(4):
            bi = np.bincount(i, r - self.mu - bu[u], n_items) / (np.bincount(i, minlength=n_items) + self.bias_reg)
            bu = np.bincount(u, r - self.mu - bi[i], n_users) / (np.bincount(u, minlength=n_users) + self.bias_reg)
        self.bu, self.bi = bu, bi
        res = r - self.mu - bu[u] - bi[i]
        rng = np.random.default_rng(self.seed)
        P = rng.normal(0, 0.1, (n_users, self.k))
        Q = rng.normal(0, 0.1, (n_items, self.k))
        ou, pu = self._group(u, n_users)
        oi, pi = self._group(i, n_items)
        for _ in range(self.n_iter):
            P = self._als(ou, pu, i, res, Q, n_users)
            Q = self._als(oi, pi, u, res, P, n_items)
        self.P, self.Q = P, Q
        return self

    def predict(self, u, i, use_mf: bool = True):
        u, i = np.asarray(u), np.asarray(i)
        pred = self.mu + self.bu[u] + self.bi[i]
        if use_mf:
            pred = pred + (self.P[u] * self.Q[i]).sum(axis=1)
        return np.clip(pred, 1, 5)
