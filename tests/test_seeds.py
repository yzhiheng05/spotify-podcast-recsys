"""阶段 4 种子抽样测试：名次档、市场并列、日期回退、确定性与约束修复。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.podcast.recommend.seeds import (
    attach_ranks,
    normalize_seed_date,
    rank_tier,
    sample_seeds,
    tier_quotas,
)

TIERS = ("1-20", "21-50", "51-100", "101-200")


def _history(rows: list[tuple[str, str, int]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "episode_uri": [r[0] for r in rows],
            "region": [r[1] for r in rows],
            "observable_days": [1] * len(rows),
            "max_run": [1] * len(rows),
            "n_runs": [1] * len(rows),
            "best_rank": [r[2] for r in rows],
            "mean_rank": [float(r[2]) for r in rows],
            "first_seen": ["2026-01-01"] * len(rows),
            "last_seen": ["2026-01-02"] * len(rows),
        }
    )


def _corpus(uris: list[str], topics: list[int], shows: list[str] | None = None) -> pd.DataFrame:
    n = len(uris)
    return pd.DataFrame(
        {
            "doc_id": np.arange(n, dtype=np.int64),
            "episode_uri": uris,
            "show_uri": shows if shows is not None else [f"sh{i}" for i in range(n)],
            "episode_name": [f"Episode {u}" for u in uris],
            "release_date": pd.to_datetime(["2026-01-01"] * n).date,
            "n_chart_rows": [1] * n,
            "n_tokens_kept": [8] * n,
            "dominant_topic_id": topics,
        }
    )


# --- 名次档 ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("rank", "expected"),
    [
        (1, "1-20"), (20, "1-20"),
        (21, "21-50"), (50, "21-50"),
        (51, "51-100"), (100, "51-100"),
        (101, "101-200"), (200, "101-200"),
    ],
)
def test_rank_tier_boundaries(rank, expected):
    assert rank_tier(rank) == expected


def test_rank_tier_rejects_out_of_range():
    for bad in (0, 201, -1):
        with pytest.raises(ValueError):
            rank_tier(bad)


# --- 市场与名次关联 -------------------------------------------------------


def test_attach_ranks_picks_best_rank_market_with_lexicographic_tiebreak():
    history = _history(
        [
            ("e1", "us", 5),
            ("e1", "au", 5),   # 与 us 并列，字典序 au 更小
            ("e1", "gb", 9),
            ("e2", "nz", 30),
            ("e2", "ca", 40),
        ]
    )
    out = attach_ranks(history, ["e1", "e2", "e3"])
    got = out.set_index("episode_uri")
    assert got.loc["e1", "market"] == "au"
    assert got.loc["e1", "best_rank"] == 5
    assert got.loc["e2", "market"] == "nz"
    assert got.loc["e2", "best_rank"] == 30
    # 无历史的单集保留 NaN，不静默丢行
    assert pd.isna(got.loc["e3", "best_rank"])


def test_attach_ranks_reports_missing_count():
    history = _history([("e1", "us", 5)])
    out, report = attach_ranks(history, ["e1", "e2"], return_report=True)
    assert report["matched"] == 1
    assert report["unmatched"] == 1
    assert sorted(report["unmatched_uris"]) == ["e2"]


# --- 日期回退 -------------------------------------------------------------


def test_normalize_seed_date_prefers_release_date():
    value = normalize_seed_date(pd.Timestamp("2026-03-01").date(), pd.Timestamp("2026-01-01").date())
    assert value == pd.Timestamp("2026-03-01").date()


def test_normalize_seed_date_falls_back_to_first_seen():
    value = normalize_seed_date(None, pd.Timestamp("2026-01-01").date())
    assert value == pd.Timestamp("2026-01-01").date()


def test_normalize_seed_date_final_fallback():
    value, fell_back = normalize_seed_date(None, None, return_report=True)
    assert value == pd.Timestamp("1970-01-01").date()
    assert fell_back is True


# --- 配额 ----------------------------------------------------------------


def test_tier_quotas_min_two_each_and_sum_ten():
    quotas = tier_quotas({"1-20": 1000, "21-50": 1000, "51-100": 1000, "101-200": 1000}, total=10)
    assert sum(quotas.values()) == 10
    assert all(quotas[t] >= 2 for t in TIERS)
    assert sorted(quotas.values()) == [2, 2, 3, 3]


def test_tier_quotas_gives_remainder_to_shallower_tier_on_tie():
    quotas = tier_quotas({"1-20": 10, "21-50": 10, "51-100": 10, "101-200": 10}, total=10)
    assert quotas["1-20"] == 3
    assert quotas["21-50"] == 3


def test_tier_quotas_rejects_too_few_total():
    with pytest.raises(ValueError):
        tier_quotas({"1-20": 10, "21-50": 10, "51-100": 10, "101-200": 10}, total=7)


def test_tier_quotas_respects_small_pools():
    quotas = tier_quotas({"1-20": 3, "21-50": 3, "51-100": 3, "101-200": 3}, total=10)
    assert sum(quotas.values()) == 10
    assert all(quotas[t] <= 3 for t in TIERS)


# --- 抽样 ----------------------------------------------------------------


def _sample_ready(n: int = 200) -> pd.DataFrame:
    """每档 50 条，市场与主题均匀铺开，确保约束可满足。"""
    ranks = []
    for tier_lo in (1, 21, 51, 101):
        ranks.extend(range(tier_lo, tier_lo + 50))
    ranks = ranks[:n]
    markets = [("au", "ca", "gb", "ie", "nz", "us")[i % 6] for i in range(n)]
    topics = [i % 6 for i in range(n)]
    frame = _corpus(
        [f"ep{i:03d}" for i in range(n)],
        topics=topics,
    )
    frame["market"] = markets
    frame["best_rank"] = ranks
    frame["rank_tier"] = [rank_tier(r) for r in ranks]
    return frame


def test_sample_seeds_is_deterministic_and_satisfies_constraints():
    frame = _sample_ready()
    first, report = sample_seeds(frame, total=10, seed=20261201, return_report=True)
    second = sample_seeds(frame, total=10, seed=20261201)
    assert list(first["episode_uri"]) == list(second["episode_uri"])
    assert len(first) == 10
    assert first["market"].nunique() >= 4
    assert first["dominant_topic"].nunique() >= 5
    for tier in TIERS:
        assert (first["rank_tier"] == tier).sum() >= 2
    assert report["attempt"] >= 0


def test_sample_seeds_ids_ordered_by_tier_then_rank():
    frame = _sample_ready()
    seeds = sample_seeds(frame, total=10, seed=20261201)
    assert list(seeds["seed_id"]) == [f"S{i:02d}" for i in range(1, 11)]
    order = {t: i for i, t in enumerate(TIERS)}
    keys = list(zip(seeds["rank_tier"].map(order), seeds["best_rank"]))
    assert keys == sorted(keys)


def test_sample_seeds_refuses_when_constraints_impossible():
    frame = _sample_ready()
    frame["market"] = "us"          # 只有一个市场，必须失败
    with pytest.raises(RuntimeError):
        sample_seeds(frame, total=10, seed=20261201)
