"""阶段 4 排名测试：余弦语义、排除规则与并列稳定性。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src.podcast.recommend.rank import (
    COSINE_DEFINITION,
    apply_exclusions,
    dedupe_show_titles,
    rank_candidates,
)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "doc_id": np.arange(6, dtype=np.int64),
            "episode_uri": ["ep0", "ep1", "ep2", "ep3", "ep4", "ep5"],
            "show_uri": ["sA", "sA", "sB", "sC", "sD", "sE"],
            "show_name": ["A", "A", "B", "C", "D", "E"],
            "episode_name": [
                "Seed episode",
                "Seed episode",          # 同 show 同标题的不同单集
                "Other topic",
                "Seed Episode!",         # 规范化后与种子相同
                "Unique one",
                "Unique two",
            ],
            "release_date": pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-01",
                                           "2026-04-01", "2026-05-01", "2026-06-01"]).date,
            "description_clean": ["d0", "d1", "d2", "d3", "d4", "d5"],
            "n_chart_rows": [1] * 6,
        }
    )


def test_cosine_similarity_not_dot_product_for_l1_rows():
    """L1 行直接点积会得到 1.0；余弦应给出 0.7071。"""
    rows = np.asarray([[1.0, 0.0], [0.5, 0.5]], dtype=np.float64)
    out = rank_candidates(rows, seed_row=0, candidate_ids=np.array([1]), top_k=1)
    np.testing.assert_allclose(out["score"].to_numpy(), [0.70710678], atol=1e-6)
    assert COSINE_DEFINITION == "sklearn.metrics.pairwise.cosine_similarity"


def test_rank_orders_by_score_then_doc_id():
    rows = np.asarray([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    out = rank_candidates(rows, seed_row=0, candidate_ids=np.array([1, 2]), top_k=2)
    assert list(out["candidate_id"]) == [1, 2]
    np.testing.assert_allclose(out["score"].to_numpy(), [1.0, 0.0], atol=1e-6)


def test_rank_truncates_to_available_candidates():
    rows = np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    out = rank_candidates(rows, seed_row=0, candidate_ids=np.array([1]), top_k=10)
    assert len(out) == 1


def test_rank_works_with_sparse_tfidf():
    tfidf = sparse.csr_matrix(np.asarray([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]]))
    out = rank_candidates(tfidf, seed_row=0, candidate_ids=np.array([1, 2]), top_k=2)
    assert list(out["candidate_id"]) == [2, 1]


# --- 排除规则 -------------------------------------------------------------


def test_apply_exclusions_drops_self_show_and_normalized_title_duplicates():
    frame = _frame()
    keep, report = apply_exclusions(frame, seed_doc_id=0, return_report=True)
    # 排除：自身 0；同 show 1；规范化标题相同 3
    assert 0 not in keep
    assert 1 not in keep
    assert 3 not in keep
    assert set(keep) == {2, 4, 5}
    assert report["self"] == 1
    assert report["same_show"] == 1
    assert report["title_duplicate"] == 1


def test_dedupe_show_titles_keeps_latest_release_date():
    frame = pd.DataFrame(
        {
            "doc_id": [0, 1, 2],
            "episode_uri": ["a", "b", "c"],
            "show_uri": ["s", "s", "s"],
            "episode_name": ["Same Title", "same title!", "Other"],
            "release_date": pd.to_datetime(["2026-01-01", "2026-05-01", "2026-02-01"]).date,
            "first_seen": pd.to_datetime(["2026-01-02"] * 3).date,
        }
    )
    kept, report = dedupe_show_titles(frame, return_report=True)
    assert sorted(kept) == [1, 2]
    assert report["dropped"] == 1


def test_dedupe_show_titles_falls_back_to_first_seen():
    frame = pd.DataFrame(
        {
            "doc_id": [0, 1],
            "episode_uri": ["a", "b"],
            "show_uri": ["s", "s"],
            "episode_name": ["Same", "Same"],
            "release_date": [None, None],
            "first_seen": pd.to_datetime(["2026-01-01", "2026-03-01"]).date,
        }
    )
    kept = dedupe_show_titles(frame)
    assert kept == [1]


def test_apply_exclusions_never_drops_whole_pool_when_seed_isolated():
    # 无重复标题的干净池：只排除种子本身自己
    frame = pd.DataFrame(
        {
            "doc_id": np.arange(4, dtype=np.int64),
            "episode_uri": ["ep0", "ep1", "ep2", "ep3"],
            "show_uri": ["sA", "sB", "sC", "sD"],
            "episode_name": ["Alpha", "Beta", "Gamma", "Delta"],
            "release_date": pd.to_datetime(["2026-01-01"] * 4).date,
            "first_seen": pd.to_datetime(["2026-01-02"] * 4).date,
        }
    )
    keep = apply_exclusions(frame, seed_doc_id=2)
    assert 2 not in keep
    assert sorted(keep) == [0, 1, 3]
