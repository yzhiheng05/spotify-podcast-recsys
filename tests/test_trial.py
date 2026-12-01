"""阶段 4 试标抽样测试：跨方案一致性分层。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.podcast.recommend.trial import (
    classify_candidate,
    cross_scheme_ranks,
    pick_stratified,
    stratify_pool,
)


def _ranked(ids: list[int]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "candidate_id": ids,
            "score": [1.0 - 0.01 * i for i in range(len(ids))],
        }
    )


def _schemes(a: list[int], b: list[int], c: list[int]) -> dict[str, pd.DataFrame]:
    return {"A": _ranked(a), "B": _ranked(b), "C": _ranked(c)}


def test_cross_scheme_ranks_records_position_per_scheme():
    schemes = _schemes([10, 20, 30], [20, 10, 40], [30, 50, 10])
    ranks = cross_scheme_ranks(schemes, depth=10)
    assert ranks[10] == {"A": 1, "B": 2, "C": 3}
    assert ranks[20] == {"A": 2, "B": 1}
    assert ranks[50] == {"C": 2}


def test_cross_scheme_ranks_ignores_beyond_depth():
    schemes = _schemes([10], [20], [30])
    ranks = cross_scheme_ranks(schemes, depth=1)
    assert set(ranks) == {10, 20, 30}
    assert cross_scheme_ranks(schemes, depth=100)[10] == {"A": 1}


def test_classify_consensus_when_in_two_top10s():
    assert classify_candidate({"A": 3, "B": 7}) == "consensus"
    assert classify_candidate({"A": 1, "B": 2, "C": 9}) == "consensus"


def test_classify_mixed_when_one_top10_but_visible_elsewhere():
    assert classify_candidate({"B": 4, "A": 30}) == "mixed"
    assert classify_candidate({"C": 9, "A": 22, "B": 41}) == "mixed"


def test_classify_outlier_when_only_one_scheme_sees_it():
    assert classify_candidate({"B": 2}) == "outlier"
    assert classify_candidate({"B": 2, "A": 60, "C": 80}) == "outlier"


def test_classify_rejects_empty():
    with pytest.raises(ValueError):
        classify_candidate({})


def test_stratify_pool_groups_by_label():
    # 4 进 B 前10，同时被 A 排在第 20（visible 内）→ mixed
    # 6 只进 C 前10，其余方案看不见 → outlier
    schemes = {
        "A": _ranked([1, 2, 3] + list(range(100, 118)) + [4]),
        "B": _ranked([1, 4, 5]),
        "C": _ranked([1, 6, 7]),
    }
    pools = stratify_pool(schemes, depth=10)
    assert 1 in pools["consensus"]
    assert 4 in pools["mixed"]
    assert 6 in pools["outlier"]


def test_pick_stratified_respects_quota_and_is_deterministic():
    rng = np.random.default_rng(7)
    pools = {
        "consensus": [1, 2, 3],
        "mixed": [4, 5],
        "outlier": [6, 7, 8],
    }
    quota = {"consensus": 2, "mixed": 2, "outlier": 1}
    first = pick_stratified(pools, quota, rng)
    second = pick_stratified(pools, quota, np.random.default_rng(7))
    assert first == second
    assert len(first) == 5
    assert sum(1 for x in first if x in pools["consensus"]) == 2


def test_pick_stratified_backfills_when_stratum_is_short():
    rng = np.random.default_rng(7)
    pools = {"consensus": [1], "mixed": [], "outlier": [6, 7, 8, 9]}
    quota = {"consensus": 2, "mixed": 2, "outlier": 1}
    picked = pick_stratified(pools, quota, rng)
    assert len(picked) == 5
    assert 1 in picked


def test_pick_stratified_dedupes_across_strata():
    rng = np.random.default_rng(7)
    pools = {"consensus": [1, 2], "mixed": [2, 3], "outlier": [1, 4]}
    quota = {"consensus": 1, "mixed": 1, "outlier": 1}
    picked = pick_stratified(pools, quota, rng)
    assert len(picked) == 3
    assert len(set(picked)) == 3
