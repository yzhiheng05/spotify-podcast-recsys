"""阶段 4 盲评表测试：列契约、隐藏方案、BOM、洗牌确定性与上限。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.podcast.recommend.sheet import (
    SCORING_COLUMNS,
    build_scoring_sheet,
    merge_top10,
)


def _corpus() -> pd.DataFrame:
    uris = ["ep0", "ep1", "ep2", "ep3", "ep4", "ep5"]
    return pd.DataFrame(
        {
            "doc_id": np.arange(len(uris), dtype=np.int64),
            "episode_uri": uris,
            "episode_name": [f"Title {u}" for u in uris],
            "description_clean": [f"Desc {u}" for u in uris],
        }
    )


def _top10(scheme: str, seed_id: str, ids: list[int]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "seed_id": seed_id,
            "rank": np.arange(1, len(ids) + 1),
            "candidate_id": ids,
            "candidate_uri": [f"ep{i}" for i in ids],
            "score": [1.0 - 0.01 * i for i in range(len(ids))],
            "scheme": scheme,
        }
    )


def test_merge_top10_dedupes_across_schemes():
    a = _top10("A", "S01", [1, 2, 3])
    b = _top10("B", "S01", [2, 3, 4])
    c = _top10("C", "S01", [1, 5])
    merged = merge_top10([a, b, c])
    assert sorted(merged) == [1, 2, 3, 4, 5]


def test_merge_top10_respects_cap():
    a = _top10("A", "S01", list(range(20)))
    b = _top10("B", "S01", list(range(20, 40)))
    c = _top10("C", "S01", list(range(40, 60)))
    merged = merge_top10([a, b, c], cap=30)
    assert len(merged) == 30
    # 截断按方案顺序 A→B→C 进行，A 的 20 条必须全在
    assert set(range(20)).issubset(set(merged))


def test_scoring_sheet_columns_exact_and_no_scheme_leak():
    corpus = _corpus()
    sheets = {
        "S01": merge_top10(
            [
                _top10("A", "S01", [1, 2]),
                _top10("B", "S01", [3]),
                _top10("C", "S01", [4]),
            ]
        )
    }
    seeds = pd.DataFrame(
        {"seed_id": ["S01"], "episode_uri": ["ep0"], "best_rank": [5], "market": ["us"]}
    )
    out = build_scoring_sheet(corpus, seeds, sheets, seed=20261201)
    assert tuple(out.columns) == SCORING_COLUMNS
    assert not {"scheme", "score", "rank"} & set(out.columns)
    assert set(out["seed_id"]) == {"S01"}
    assert out["rel"].isna().all()
    assert len(out) == 4


def test_scoring_sheet_pair_ids_shuffled_and_unique():
    corpus = _corpus()
    sheets = {
        "S01": [1, 2, 3],
        "S02": [4, 5],
    }
    seeds = pd.DataFrame(
        {
            "seed_id": ["S01", "S02"],
            "episode_uri": ["ep0", "ep1"],
            "best_rank": [5, 9],
            "market": ["us", "gb"],
        }
    )
    out = build_scoring_sheet(corpus, seeds, sheets, seed=20261201)
    assert out["pair_id"].is_unique
    assert list(out["pair_id"]) == [f"P{i:03d}" for i in range(1, len(out) + 1)]
    # 洗牌后同一种子的条目不应连续成块（允许极小概率，这里用固定 seed 断言）
    assert out["seed_id"].tolist() != sorted(out["seed_id"].tolist())


def test_scoring_sheet_is_deterministic():
    corpus = _corpus()
    sheets = {"S01": [1, 2, 3], "S02": [4, 5]}
    seeds = pd.DataFrame(
        {
            "seed_id": ["S01", "S02"],
            "episode_uri": ["ep0", "ep1"],
            "best_rank": [5, 9],
            "market": ["us", "gb"],
        }
    )
    first = build_scoring_sheet(corpus, seeds, sheets, seed=20261201)
    second = build_scoring_sheet(corpus, seeds, sheets, seed=20261201)
    pd.testing.assert_frame_equal(first, second)


def test_scoring_sheet_written_with_utf8_bom(tmp_path):
    from src.podcast.recommend.sheet import write_sheet

    frame = pd.DataFrame(
        {c: ["x"] for c in SCORING_COLUMNS}
    ).assign(pair_id=["P001"])
    path = tmp_path / "sheet.csv"
    write_sheet(frame, path)
    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")


def test_scoring_sheet_truncates_long_description():
    corpus = _corpus()
    corpus.loc[corpus["doc_id"] == 1, "description_clean"] = "x" * 5000
    sheets = {"S01": [1]}
    seeds = pd.DataFrame(
        {"seed_id": ["S01"], "episode_uri": ["ep0"], "best_rank": [5], "market": ["us"]}
    )
    out = build_scoring_sheet(corpus, seeds, sheets, seed=20261201, max_desc_chars=1500)
    assert len(out.iloc[0]["candidate_description"]) <= 1501


def test_build_scoring_sheet_rejects_unknown_seed():
    corpus = _corpus()
    seeds = pd.DataFrame({"seed_id": ["S01"], "episode_uri": ["ep0"]})
    with pytest.raises(RuntimeError):
        build_scoring_sheet(corpus, seeds, {"S99": [1]}, seed=20261201)
