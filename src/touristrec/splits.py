"""Temporal leave-one-out split + sparse matrix helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def temporal_leave_one_out(inter: pd.DataFrame):
    """Per user: last visited venue (by first visit time) -> test, the one before -> validation.

    Held-out venues that never appear in the training data are dropped (warm-item evaluation);
    the number dropped is returned in the info dict.
    """
    df = inter.sort_values(["user_idx", "first_ts", "item_idx"]).copy()
    df["rank_from_end"] = df.groupby("user_idx").cumcount(ascending=False)
    test = df[df["rank_from_end"] == 0]
    val = df[df["rank_from_end"] == 1]
    train = df[df["rank_from_end"] >= 2]
    train_items = set(train["item_idx"].unique())
    info = {"val_dropped_cold_items": int((~val["item_idx"].isin(train_items)).sum()),
            "test_dropped_cold_items": int((~test["item_idx"].isin(train_items)).sum())}
    val = val[val["item_idx"].isin(train_items)]
    test = test[test["item_idx"].isin(train_items)]
    return train.drop(columns="rank_from_end"), val.drop(columns="rank_from_end"), test.drop(columns="rank_from_end"), info


def to_matrix(df: pd.DataFrame, n_users: int, n_items: int, binary: bool = True) -> csr_matrix:
    vals = np.ones(len(df), dtype=np.float32) if binary else df["rating"].to_numpy(np.float32)
    return csr_matrix((vals, (df["user_idx"].to_numpy(), df["item_idx"].to_numpy())), shape=(n_users, n_items))
