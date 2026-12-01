"""阶段 4 指标测试：P@10、池内 NDCG、覆盖率、多样性与汇总。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.podcast.evaluate.metrics import (
    aggregate,
    coverage,
    diversity,
    ndcg_at_k,
    precision_at_k,
    relevance_counts,
)


def test_precision_at_k_denominator_is_min_of_k_and_list():
    rels = [2, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    assert precision_at_k(rels, k=10) == pytest.approx(0.2)
    assert precision_at_k([2, 1, 0], k=10) == pytest.approx(2 / 3)


def test_precision_at_k_empty_list_is_zero():
    assert precision_at_k([], k=10) == 0.0


def test_precision_at_k_rejects_bad_values():
    with pytest.raises(ValueError):
        precision_at_k([0, 3], k=10)
    with pytest.raises(ValueError):
        precision_at_k([0, 1], k=0)


def test_ndcg_matches_hand_computation():
    rels = [2, 0, 1]
    # DCG  = 3/1 + 0/log2(3) + 1/log2(4) = 3.5
    # IDCG = 3/1 + 1/log2(3) + 0/log2(4) = 3.6309...
    expected = 3.5 / (3.0 + 1.0 / np.log2(3))
    assert ndcg_at_k(rels, k=10) == pytest.approx(expected)
    assert ndcg_at_k([2, 0, 1], k=10, ideal_from=rels) == pytest.approx(expected)


def test_ndcg_of_ideal_order_is_one():
    assert ndcg_at_k([2, 1, 0], k=10) == pytest.approx(1.0)


def test_ndcg_all_zero_returns_none():
    assert ndcg_at_k([0, 0, 0], k=10) is None
    assert ndcg_at_k([], k=10) is None


def test_ndcg_ideal_is_pool_wide_not_list_only():
    """池内 NDCG：IDCG 用该种子已评分候选池（可能比 Top10 长）。"""
    rels = [1, 1, 0, 0]
    pool = [2, 2, 1, 1, 1, 0, 0]
    dcg = 1.0 / 1.0 + 1.0 / np.log2(3)
    ideal = (3.0 / 1.0 + 3.0 / np.log2(3) + 1.0 / np.log2(4) + 1.0 / np.log2(5)
             + 1.0 / np.log2(6))
    assert ndcg_at_k(rels, k=10, ideal_from=pool) == pytest.approx(dcg / ideal)


def test_relevance_counts():
    counts = relevance_counts([2, 2, 1, 0, 0, 1])
    assert counts == {"0": 2, "1": 2, "2": 2}


def test_coverage_union_over_pool_size():
    top = {"S01": [1, 2, 3], "S02": [3, 4, 5]}
    assert coverage(top, n_pool=10) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        coverage(top, n_pool=0)


def test_diversity_is_symmetric_and_in_unit_interval():
    x = np.asarray([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    value = diversity([0, 1, 2], x)
    assert 0.0 <= value <= 1.0
    x2 = np.asarray([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    assert diversity([0, 1, 2], x2) == pytest.approx(0.0)


def test_diversity_single_item_is_zero():
    x = np.asarray([[1.0, 0.0]], dtype=np.float64)
    assert diversity([0], x) == 0.0


def test_aggregate_shapes():
    per_seed = pd.DataFrame(
        {
            "scheme": ["A", "A", "B"],
            "seed_id": ["S01", "S02", "S01"],
            "rel_0": [1, 2, 0],
            "rel_1": [2, 1, 1],
            "rel_2": [7, 7, 9],
            "p10": [0.3, 0.3, 0.1],
            "ndcg": [0.5, None, 0.2],
            "diversity": [0.8, 0.7, 0.6],
        }
    )
    out = aggregate(per_seed)
    a = out["A"]
    assert a["p10_mean"] == pytest.approx(0.3)
    assert a["ndcg_mean"] == pytest.approx(0.5)
    assert a["ndcg_missing"] == 1
    assert a["counts"] == {"0": 3, "1": 3, "2": 14}
