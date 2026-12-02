"""阶段 5 装载层纯函数测试（离线，不连 MySQL）。"""

from __future__ import annotations

import numpy as np
import pytest

from src.podcast.load_stage5 import (
    LoadValidationError,
    build_eval_metric_rows,
    build_eval_pairs,
    build_eval_per_seed_rows,
    build_eval_stability_rows,
    build_market_concentration_rows,
    build_recommendation_rows,
    build_scheme_masks,
    build_seed_rows,
    episode_topics_row_count,
    iter_episode_topic_rows,
    parse_dominant_topic,
)


def test_parse_dominant_topic() -> None:
    assert parse_dominant_topic("LDA-T10") == 10
    assert parse_dominant_topic("LDA-T00") == 0
    with pytest.raises(LoadValidationError):
        parse_dominant_topic("NMF-T03")
    with pytest.raises(LoadValidationError):
        parse_dominant_topic("LDA-T15")
    with pytest.raises(LoadValidationError):
        parse_dominant_topic("LDA-Tx")


def test_build_scheme_masks() -> None:
    top10 = {
        "A": [
            {"seed_id": "S01", "candidate_uri": "x"},
            {"seed_id": "S01", "candidate_uri": "y"},
        ],
        "B": [
            {"seed_id": "S01", "candidate_uri": "x"},
            {"seed_id": "S01", "candidate_uri": "y"},
        ],
        "C": [
            {"seed_id": "S01", "candidate_uri": "y"},
            {"seed_id": "S01", "candidate_uri": "z"},
        ],
    }
    masks = build_scheme_masks(top10)
    assert masks[("S01", "x")] == "AB"
    assert masks[("S01", "y")] == "ABC"
    assert masks[("S01", "z")] == "C"


def _review_rows(rels: dict[str, int]) -> list[dict[str, str]]:
    return [
        {"pair_id": pair_id, "seed_id": "S01", "rel": str(rel), "note": ""}
        for pair_id, rel in rels.items()
    ]


def test_build_eval_pairs() -> None:
    doc_ids = ["u0", "u1", "u2", "u3", "u4"]
    pair_map = [
        {"pair_id": "P1", "seed_id": "S01", "candidate_id": "0"},
        {"pair_id": "P2", "seed_id": "S01", "candidate_id": "1"},
    ]
    masks = {("S01", "u0"): "A", ("S01", "u1"): "ABC"}
    student = _review_rows({"P1": 2, "P2": 0})
    reviewer = _review_rows({"P1": 1, "P2": 0})
    student[0]["note"] = "切题"
    out = build_eval_pairs(pair_map, doc_ids, masks, student, reviewer)
    assert out[0]["candidate_uri"] == "u0"
    assert out[0]["scheme_mask"] == "A"
    assert out[0]["rel_student"] == 2
    assert out[0]["rel_reviewer"] == 1
    assert out[0]["note"] == "切题"
    assert out[1]["candidate_uri"] == "u1"
    assert out[1]["scheme_mask"] == "ABC"


def test_build_eval_pairs_rejects_missing_or_duplicate() -> None:
    doc_ids = ["u0", "u1"]
    masks = {("S01", "u0"): "A"}
    pair_map = [{"pair_id": "P1", "seed_id": "S01", "candidate_id": "0"}]
    with pytest.raises(LoadValidationError):
        build_eval_pairs(
            pair_map,
            doc_ids,
            masks,
            _review_rows({"P1": 1, "P2": 1}),
            _review_rows({"P1": 1}),
        )
    with pytest.raises(LoadValidationError):
        build_eval_pairs(
            pair_map + pair_map,
            doc_ids,
            masks,
            _review_rows({"P1": 1}),
            _review_rows({"P1": 1}),
        )
    with pytest.raises(LoadValidationError):
        build_eval_pairs(
            pair_map,
            doc_ids,
            {},
            _review_rows({"P1": 1}),
            _review_rows({"P1": 1}),
        )


def test_iter_episode_topic_rows_nonzero_and_full() -> None:
    matrix = np.zeros((2, 35), dtype=np.float32)
    matrix[0, 0] = 0.5
    matrix[0, 14] = 0.25
    matrix[0, 15] = 0.75
    matrix[1, 34] = 1.0
    doc_ids = ["u0", "u1"]

    nonzero = list(iter_episode_topic_rows(matrix, doc_ids, mode="nonzero"))
    assert len(nonzero) == 4
    assert ("lda", 15, "u0", 0, pytest.approx(0.5)) in nonzero
    assert ("lda", 15, "u0", 14, pytest.approx(0.25)) in nonzero
    assert ("nmf", 20, "u0", 0, pytest.approx(0.75)) in nonzero
    assert ("nmf", 20, "u1", 19, pytest.approx(1.0)) in nonzero

    full = list(iter_episode_topic_rows(matrix, doc_ids, mode="full"))
    assert len(full) == 70
    assert episode_topics_row_count(matrix, "nonzero") == 4
    assert episode_topics_row_count(matrix, "full") == 70


def test_iter_episode_topic_rows_rejects_bad_shape() -> None:
    with pytest.raises(LoadValidationError):
        list(iter_episode_topic_rows(np.zeros((2, 34)), ["u0", "u1"]))
    with pytest.raises(LoadValidationError):
        list(iter_episode_topic_rows(np.zeros((2, 35)), ["u0"]))
    with pytest.raises(LoadValidationError):
        list(iter_episode_topic_rows(np.zeros((2, 35)), ["u0", "u1"], mode="top5"))


def test_build_seed_rows() -> None:
    rows = [
        {
            "seed_id": "S01",
            "episode_uri": "u0",
            "market": "au",
            "best_rank": "2",
            "rank_tier": "1-20",
            "dominant_topic": "LDA-T10",
            "rationale": "名次档 1-20",
        }
    ]
    out = build_seed_rows(rows, "run")
    assert out == [("run", "S01", "u0", "1-20", "au", 2, 10, "名次档 1-20")]


def test_build_recommendation_rows_sorted() -> None:
    top10 = {
        "B": [{"seed_id": "S02", "rank": "1", "candidate_uri": "b1", "score": "0.9"}],
        "A": [
            {"seed_id": "S01", "rank": "2", "candidate_uri": "a2", "score": "0.2"},
            {"seed_id": "S01", "rank": "1", "candidate_uri": "a1", "score": "0.3"},
        ],
        "C": [],
    }
    out = build_recommendation_rows(top10, "run")
    assert [row[1] for row in out] == ["A", "A", "B"]
    assert [row[3] for row in out[:2]] == [1, 2]
    assert out[0][4] == "a1"


def test_build_eval_rows() -> None:
    metrics = {
        "coverage": {"A": 0.1, "B": 0.1, "C": 0.1},
        "metrics": {
            scheme: {
                "n_seeds": 10,
                "counts": {"0": 1, "1": 2, "2": 7},
                "p10_mean": 0.8,
                "ndcg_mean": 0.5,
                "ndcg_missing": 0,
                "diversity_mean": 0.7,
            }
            for scheme in "ABC"
        },
        "per_seed": [
            {
                "scheme": "A",
                "seed_id": "S01",
                "n_scored": 10,
                "p10": 1.0,
                "ndcg": 0.9,
                "diversity": 0.8,
                "rel_0": 0,
                "rel_1": 1,
                "rel_2": 9,
            }
        ],
    }
    metric_rows = build_eval_metric_rows(metrics, "run")
    assert len(metric_rows) == 27
    assert ("run", "A", "p10_mean", 10, 0.8) in metric_rows
    assert ("run", "C", "coverage", 0, 0.1) in metric_rows
    assert ("run", "B", "rel_2", 10, 7.0) in metric_rows

    per_seed = build_eval_per_seed_rows(metrics, "run")
    assert per_seed == [("run", "A", "S01", 10, 1.0, 0.9, 0.8, 0, 1, 9)]


def test_build_eval_stability_rows() -> None:
    stability = {
        "rounds": {
            "R1": {
                "A": {"p10": 0.7, "ndcg": 0.8, "counts": {"0": 1, "1": 2, "2": 3}},
            }
        }
    }
    out = build_eval_stability_rows(stability, "run")
    assert out == [("run", "R1", "A", 0.7, 0.8, 1, 2, 3)]


def test_build_market_concentration_merges_full_window() -> None:
    rows = [
        {
            "region": "us",
            "n_dates": "260",
            "mean_hhi": "88.0",
            "median_hhi": "88.0",
            "min_hhi": "77.0",
            "max_hhi": "97.0",
            "mean_cr10": "0.15",
            "mean_top1_share": "0.015",
            "mean_n_shows": "140.0",
        }
    ]
    analysis = {
        "concentration": {
            "full_window_hhi": {"us": 68.92},
            "full_window_cr10": {"us": 0.1429},
        }
    }
    out = build_market_concentration_rows(rows, analysis)
    assert out[0][0] == "us"
    assert out[0][-2] == pytest.approx(68.92)
    assert out[0][-1] == pytest.approx(0.1429)
