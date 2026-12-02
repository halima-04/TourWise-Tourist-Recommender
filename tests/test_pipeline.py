import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from make_sample_raw import main as make_raw  # noqa: E402
from touristrec.evaluation import ranking_metrics  # noqa: E402
from touristrec.models import ItemKNNRecommender, PopularityRecommender, SVDRecommender  # noqa: E402
from touristrec.prepare import build_interactions  # noqa: E402
from touristrec.splits import temporal_leave_one_out, to_matrix  # noqa: E402
from touristrec.synth import enrich  # noqa: E402


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    raw = tmp_path_factory.mktemp("raw")
    make_raw(raw)
    inter, items, users, rep = build_interactions(raw, verbose=False)
    return enrich(inter, items, users)


def test_requirements_met(data):
    inter, items, users = data
    assert len(inter) >= 10_000 and len(users) >= 500 and len(items) >= 500


def test_synthetic_fields(data):
    inter, items, users = data
    assert inter["rating"].between(1, 5).all()
    assert items["price_level"].isin([0, 1, 2, 3]).all() and users["budget_level"].isin([1, 2, 3]).all()


def test_split_no_leakage(data):
    inter, items, users = data
    tr, va, te, _ = temporal_leave_one_out(inter)
    assert len(set(zip(tr.user_idx, tr.item_idx)) & set(zip(te.user_idx, te.item_idx))) == 0


def test_models_exclude_seen_and_metrics(data):
    inter, items, users = data
    tr, va, te, _ = temporal_leave_one_out(inter)
    R = to_matrix(tr, len(users), len(items))
    for m in (PopularityRecommender(), ItemKNNRecommender(), SVDRecommender(8)):
        m.fit(R, items)
        u = te.user_idx.to_numpy()[:50]
        rec = m.recommend(u, k=10)
        assert rec.shape == (50, 10)
        assert not any(R[uu, i] for uu, row in zip(u, rec) for i in row)
    mm = ranking_metrics(np.array([[1, 2, 3]]), np.array([2]), (3,))
    assert mm["HR@3"] == 1 and abs(mm["NDCG@3"] - 1 / np.log2(3)) < 1e-9
