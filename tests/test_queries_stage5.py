"""阶段 5 查询层离线测试。"""

from __future__ import annotations

from datetime import date

import pytest

from src.podcast.api import queries
from stage5_fakes import (
    FakeCandidate,
    FakeConnection,
    FakeSimilarityResult,
    FakeSimilarityService,
)


def _overview_responses() -> list[tuple[str, list[str], list[tuple]]]:
    return [
        (
            "AS recommendable_episodes",
            [
                "shows",
                "episodes",
                "chart_rows",
                "english_episodes",
                "recommendable_episodes",
                "n_dates",
                "n_markets",
                "first_date",
                "last_date",
            ],
            [(1980, 62270, 312000, 60701, 59183, 260, 6, date(2025, 10, 11), date(2026, 7, 27))],
        ),
        ("AS frozen_seeds", ["frozen_seeds", "eval_pairs", "topic_terms"], [(10, 297, 700)]),
        (
            "FROM eval_metrics",
            ["scheme", "metric", "value"],
            [
                ("A", "ndcg_mean", 0.88),
                ("B", "ndcg_mean", 0.35),
                ("C", "ndcg_mean", 0.35),
                ("A", "p10_mean", 0.8),
                ("B", "p10_mean", 0.73),
                ("C", "p10_mean", 0.66),
            ],
        ),
        (
            "FROM stage5_meta",
            ["meta_key", "meta_value"],
            [
                ("stage1_run_id", "stage1"),
                ("stage3_run_id", "stage3"),
                ("loaded_at", "2026-12-02T12:00:00"),
            ],
        ),
    ]


def test_get_overview_shape() -> None:
    conn = FakeConnection(_overview_responses())
    out = queries.get_overview(conn)
    assert out["counts"]["shows"] == 1980
    assert out["counts"]["chart_rows"] == 312000
    assert out["counts"]["recommendable_episodes"] == 59183
    assert out["window"]["calendar_days"] == 290
    assert out["window"]["missing_dates"] == 30
    assert out["evaluation_lite"]["ndcg"]["A"] == 0.88
    assert out["provenance"]["stage3_run_id"] == "stage3"


def test_chart_filters_lists_missing_dates() -> None:
    responses = [
        (
            "SELECT DISTINCT chart_date",
            ["chart_date"],
            [(date(2025, 10, 11),), (date(2025, 10, 12),)],
        )
    ]
    out = queries.get_chart_filters(FakeConnection(responses))
    assert out["window"]["calendar_days"] == 290
    assert out["window"]["available_days"] == 2
    assert out["window"]["missing_days"] == 288
    assert out["default"]["date"] == "2025-10-12"
    assert out["default"]["market"] == "us"


def test_chart_ranking_pagination() -> None:
    responses = [
        ("COUNT(*) AS n", ["n"], [(200,)]),
        (
            "ORDER BY c.`rank`",
            [
                "rank",
                "episode_uri",
                "episode_name",
                "show_uri",
                "show_name",
                "duration_ms",
                "rank_move",
            ],
            [(1, "u1", "Ep 1", "sh1", "Show 1", 600000, "UP")],
        ),
    ]
    out = queries.get_chart_ranking(FakeConnection(responses), "2025-10-11", "us", 1, 25)
    assert out["found"] is True
    assert out["total"] == 200
    assert out["total_pages"] == 8
    assert out["items"][0]["duration_min"] == 10.0
    assert out["items"][0]["rank"] == 1


def test_chart_ranking_missing_date() -> None:
    responses = [("COUNT(*) AS n", ["n"], [(0,)])]
    out = queries.get_chart_ranking(FakeConnection(responses), "2025-11-16", "us")
    assert out["found"] is False
    assert out["reason"] == "no_chart_for_date"


def test_chart_ranking_validates_params() -> None:
    conn = FakeConnection([])
    with pytest.raises(queries.QueryParamError):
        queries.get_chart_ranking(conn, "2025-10-11", "xx")
    with pytest.raises(queries.QueryParamError):
        queries.get_chart_ranking(conn, "2024-01-01", "us")
    with pytest.raises(queries.QueryParamError):
        queries.get_chart_ranking(conn, "2025-10-11", "us", page=0)
    with pytest.raises(queries.QueryParamError):
        queries.get_chart_ranking(conn, "2025-10-11", "us", page_size=101)


def test_chart_ranking_parameterizes_values() -> None:
    responses = [
        ("COUNT(*) AS n", ["n"], [(0,)]),
    ]
    conn = FakeConnection(responses)
    queries.get_chart_ranking(conn, "2025-10-11", "us")
    sql, params = conn.cursor().calls[0]
    assert "2025-10-11" not in sql
    assert params == ("2025-10-11", "us")


def _episode_responses(
    seed: bool = True,
    is_english: int = 1,
    is_recommendable: int = 1,
    text_tokens: int = 100,
) -> list[tuple[str, list[str], list[tuple]]]:
    episode_cols = [
        "episode_uri",
        "episode_name",
        "show_uri",
        "show_name",
        "publisher",
        "description",
        "description_length",
        "release_date",
        "duration_ms",
        "canonical_date",
        "canonical_region",
        "first_seen",
        "last_seen",
        "n_dates",
        "n_regions",
        "n_chart_rows",
        "is_english",
        "is_recommendable",
        "text_tokens",
    ]
    history_cols = [
        "episode_uri",
        "observable_days",
        "max_run",
        "n_runs",
        "n_markets",
        "best_rank",
        "mean_rank",
        "first_seen",
        "last_seen",
    ]
    market_cols = [
        "episode_uri",
        "region",
        "observable_days",
        "max_run",
        "n_runs",
        "best_rank",
        "mean_rank",
        "first_seen",
        "last_seen",
    ]
    responses = [
        (
            "LEFT(e.description_clean",
            episode_cols,
            [
                (
                    "u1",
                    "Title",
                    "sh1",
                    "Show",
                    "Publisher",
                    "desc",
                    4,
                    date(2026, 1, 1),
                    600000,
                    date(2026, 7, 1),
                    "us",
                    date(2026, 1, 1),
                    date(2026, 7, 1),
                    3,
                    2,
                    5,
                    is_english,
                    is_recommendable,
                    text_tokens,
                )
            ],
        ),
        ("FROM episode_history", history_cols, [("u1", 3, 2, 1, 2, 4, 5.0, None, None)]),
        ("FROM episode_market_history", market_cols, []),
        ("COUNT(*) AS n FROM chart_entries WHERE episode_uri", ["n"], [(2,)]),
        (
            "FROM chart_entries WHERE episode_uri",
            ["chart_date", "region", "rank", "rank_move"],
            [(date(2026, 1, 1), "us", 4, "NEW"), (date(2026, 1, 2), "us", 3, "UP")],
        ),
        ("FROM stage5_meta", ["meta_key", "meta_value"], [("stage3_run_id", "run")]),
        (
            "FROM eval_seeds WHERE run_id",
            [
                "run_id",
                "seed_id",
                "episode_uri",
                "rank_tier",
                "region",
                "best_rank",
                "dominant_topic",
                "rationale",
            ],
            [("run", "S01", "u1", "1-20", "us", 1, 10, "理由")] if seed else [],
        ),
        (
            "FROM episode_topics",
            ["model", "topic_id", "weight"],
            [("lda", 10, 0.3), ("nmf", 2, 0.4)],
        ),
        (
            "FROM topic_summary",
            ["model", "topic_id", "top_terms"],
            [("lda", 10, "a, b"), ("nmf", 2, "c, d")],
        ),
    ]
    return responses


def test_episode_detail_with_seed_and_topics() -> None:
    out = queries.get_episode_detail(FakeConnection(_episode_responses(seed=True)), "u1")
    assert out["recommendation_status"] == "frozen_seed"
    assert out["frozen_seed"]["seed_id"] == "S01"
    assert out["frozen_seed"]["dominant_topic_label"] == "LDA-T10"
    assert len(out["topics"]["lda"]["distribution"]) == 15
    assert len(out["topics"]["nmf"]["distribution"]) == 20
    assert out["topics"]["lda"]["distribution"][10]["weight"] == 0.3
    assert out["topics"]["lda"]["distribution"][0]["weight"] == 0.0
    assert out["topics"]["nmf"]["dominant"]["topic_id"] == 2
    assert out["chart_history"]["total"] == 2


def test_episode_detail_non_seed_and_not_found() -> None:
    out = queries.get_episode_detail(FakeConnection(_episode_responses(seed=False)), "u1")
    assert out["recommendation_status"] == "recommendable"
    assert out["frozen_seed"] is None
    assert out["recommendable"] is True
    assert out["recommendability_reason"] is None
    assert out["similar_endpoint"].startswith("/api/similar?episode_uri=")
    assert "演示" in out["recommendation_message"]
    assert queries.get_episode_detail(FakeConnection([]), "missing") is None


def test_episode_detail_not_recommendable_reasons() -> None:
    not_english = queries.get_episode_detail(
        FakeConnection(_episode_responses(seed=False, is_english=0, is_recommendable=0)),
        "u1",
    )
    assert not_english["recommendation_status"] == "not_recommendable"
    assert not_english["recommendability_reason"] == "not_english"
    assert not_english["similar_endpoint"] is None

    short_text = queries.get_episode_detail(
        FakeConnection(
            _episode_responses(seed=False, is_english=1, is_recommendable=0, text_tokens=5)
        ),
        "u1",
    )
    assert short_text["recommendation_status"] == "not_recommendable"
    assert short_text["recommendability_reason"] == "insufficient_text"
    assert "8 个词" in short_text["recommendation_message"]


def test_recommendations() -> None:
    responses = [
        (
            "FROM eval_seeds s",
            [
                "run_id",
                "seed_id",
                "episode_uri",
                "rank_tier",
                "region",
                "best_rank",
                "dominant_topic",
                "rationale",
                "episode_name",
                "show_name",
            ],
            [("run", "S01", "u1", "1-20", "us", 1, 10, "理由", "Seed title", "Seed show")],
        ),
        (
            "FROM recommendation_items",
            [
                "scheme",
                "rank",
                "score",
                "candidate_uri",
                "episode_name",
                "duration_ms",
                "show_name",
                "pair_id",
                "scheme_mask",
                "rel_student",
                "rel_reviewer",
                "note",
            ],
            [
                ("A", 1, 0.9, "c1", "Cand 1", 600000, "Show", "P1", "AB", 2, 1, None),
                ("B", 1, 0.8, "c1", "Cand 1", 600000, "Show", "P1", "AB", 2, 1, None),
            ],
        ),
        (
            "FROM eval_metrics",
            ["scheme", "metric", "value"],
            [("A", "p10_mean", 0.8), ("A", "ndcg_mean", 0.88)],
        ),
    ]
    out = queries.get_recommendations(FakeConnection(responses), "S01")
    assert out["seed"]["seed_id"] == "S01"
    assert len(out["items"]["A"]) == 1
    assert out["items"]["A"][0]["rel_student"] == 2
    assert out["items"]["A"][0]["scheme_mask"] == "AB"
    assert out["items"]["C"] == []
    assert out["evaluation"]["A"]["ndcg"] == 0.88


def test_recommendations_rejects_bad_seed_and_missing_seed() -> None:
    with pytest.raises(queries.QueryParamError):
        queries.get_recommendations(FakeConnection([]), "S1")
    with pytest.raises(queries.QueryParamError):
        queries.get_recommendations(FakeConnection([]), "S01", scheme="D")
    assert queries.get_recommendations(FakeConnection([]), "S01") is None


def test_topic_detail_share() -> None:
    responses = [
        (
            "FROM topic_summary WHERE model",
            [
                "model",
                "k",
                "topic_id",
                "doc_share",
                "mean_weight",
                "top_terms",
                "top_episode_1",
                "top_episode_2",
                "top_episode_3",
            ],
            [("lda", 15, 0, 0.1, 0.05, "a, b", "e1", "e2", "e3")],
        ),
        (
            "FROM topic_terms",
            ["rank", "term", "weight"],
            [(1, "a", 2.0), (2, "b", 1.0)],
        ),
        (
            "FROM topic_representatives",
            ["rank", "doc_id", "episode_uri", "episode_name", "show_name", "weight"],
            [(1, 1, "u1", "Ep", "Show", 0.9)],
        ),
    ]
    out = queries.get_topic_detail(FakeConnection(responses), "lda", 0)
    assert out["label"] == "LDA-T00"
    assert out["terms"][0]["share_within_topic"] == pytest.approx(2 / 3)
    assert len(out["representatives"]) == 1
    with pytest.raises(queries.QueryParamError):
        queries.get_topic_detail(FakeConnection([]), "lda", 15)


def test_evaluation_pivot() -> None:
    responses = [
        ("FROM stage5_meta", ["meta_key", "meta_value"], [("stage3_run_id", "run")]),
        (
            "FROM eval_runs",
            [
                "run_id",
                "created_at",
                "random_state",
                "n_pool",
                "n_seeds",
                "n_pairs",
                "primary_source",
                "reviewer_source",
                "source_manifest_json",
                "loaded_at",
            ],
            [
                (
                    "run",
                    None,
                    20261201,
                    59183,
                    10,
                    297,
                    "student.csv",
                    "reviewer.csv",
                    "{}",
                    None,
                )
            ],
        ),
        (
            "FROM eval_metrics WHERE run_id",
            ["scheme", "metric", "k", "value"],
            [
                ("A", "ndcg_mean", 10, 0.88),
                ("A", "rel_0", 10, 20),
                ("A", "rel_1", 10, 18),
                ("A", "rel_2", 10, 62),
                ("A", "coverage", 0, 0.0017),
            ],
        ),
        (
            "FROM eval_per_seed",
            ["scheme", "seed_id", "n_scored", "p10", "ndcg", "diversity", "rel_0", "rel_1", "rel_2"],
            [("A", "S01", 10, 1.0, 0.9, 0.8, 0, 1, 9)],
        ),
        ("FROM eval_agreement", ["n_overlap", "exact_rate", "kappa"], [(297, 0.606, 0.361)]),
        (
            "FROM eval_stability",
            ["round_id", "scheme", "p10", "ndcg", "rel_0", "rel_1", "rel_2"],
            [("R3", "A", 0.8, 0.88, 20, 18, 62)],
        ),
        (
            "FROM eval_metrics_reviewer",
            ["scheme", "metric", "value"],
            [("A", "ndcg_mean", 0.76)],
        ),
    ]
    out = queries.get_evaluation(FakeConnection(responses))
    assert out["found"] is True
    assert out["schemes"]["A"]["counts"] == {"0": 20, "1": 18, "2": 62}
    assert out["schemes"]["A"]["ndcg_mean"] == 0.88
    assert out["agreement"]["kappa"] == 0.361
    assert out["stability"]["R3"]["A"]["p10"] == 0.8
    assert out["reviewer_only"]["schemes"]["A"]["ndcg_mean"] == 0.76


def test_evaluation_missing_returns_found_false() -> None:
    responses = [
        ("FROM stage5_meta", ["meta_key", "meta_value"], []),
        ("FROM eval_runs", ["run_id"], []),
    ]
    out = queries.get_evaluation(FakeConnection(responses))
    assert out["found"] is False
    assert "load_stage5" in out["message"]


def _similar_episode_responses(
    *,
    is_english: int = 1,
    is_recommendable: int = 1,
    seed: tuple | None = None,
) -> list[tuple[str, list[str], list[tuple]]]:
    return [
        (
            "FROM episodes WHERE episode_uri = %s",
            ["episode_uri", "episode_name", "show_uri", "is_english", "is_recommendable"],
            [("u1", "Title", "sh1", is_english, is_recommendable)],
        ),
        ("FROM stage5_meta", ["meta_key", "meta_value"], [("stage3_run_id", "run")]),
        (
            "FROM eval_seeds",
            ["run_id", "seed_id", "episode_uri"],
            [seed] if seed else [],
        ),
    ]


def test_similar_unknown_uri_returns_none() -> None:
    assert queries.get_similar_episodes(FakeConnection([]), "missing") is None


def test_similar_not_recommendable_does_not_call_service() -> None:
    service = FakeSimilarityService(result=None)
    out = queries.get_similar_episodes(
        FakeConnection(_similar_episode_responses(is_english=0, is_recommendable=0)),
        "u1",
        service=service,
    )
    assert out["available"] is False
    assert out["reason"] == "not_english"
    assert out["items"] == []
    assert service.calls == []


def test_similar_seed_uses_frozen_items_and_never_calls_service() -> None:
    responses = _similar_episode_responses(seed=("run", "S01", "u1"))
    responses.append(
        (
            "FROM recommendation_items",
            [
                "scheme",
                "rank",
                "score",
                "candidate_uri",
                "episode_name",
                "show_uri",
                "duration_ms",
                "release_date",
                "show_name",
                "publisher",
                "pair_id",
                "scheme_mask",
                "rel_student",
                "rel_reviewer",
            ],
            [
                ("A", 1, 0.9, "c1", "C1", "s1", 600000, date(2026, 1, 1), "Show1", "Pub", "P1", "A", 2, 1),
                ("A", 2, 0.8, "c2", "C2", "s2", 1200000, date(2026, 1, 2), "Show2", "Pub", "P2", "A", 0, 0),
            ],
        )
    )
    service = FakeSimilarityService(error=AssertionError("service must not be called"))
    out = queries.get_similar_episodes(
        FakeConnection(responses), "u1", scheme="A", service=service
    )
    assert out["basis"] == "frozen_seed"
    assert out["human_evaluated"] is True
    assert out["seed_id"] == "S01"
    assert [item["candidate_uri"] for item in out["items"]] == ["c1", "c2"]
    assert out["items"][0]["rel_student"] == 2
    assert service.calls == []


def test_similar_computed_preserves_service_order() -> None:
    responses = _similar_episode_responses(is_english=1, is_recommendable=1)
    responses.append(
        (
            "WHERE e.episode_uri IN",
            [
                "episode_uri",
                "episode_name",
                "show_uri",
                "duration_ms",
                "release_date",
                "show_name",
                "publisher",
            ],
            [
                ("c1", "C1", "s1", 600000, date(2026, 1, 1), "Show1", "Pub1"),
                ("c2", "C2", "s2", 1200000, date(2026, 1, 2), "Show2", "Pub2"),
                ("c3", "C3", "s3", 1800000, date(2026, 1, 3), "Show3", "Pub3"),
            ],
        )
    )
    result = FakeSimilarityResult(
        candidates=(
            FakeCandidate(3, "c3", 0.9),
            FakeCandidate(1, "c1", 0.8),
            FakeCandidate(2, "c2", 0.7),
        )
    )
    out = queries.get_similar_episodes(
        FakeConnection(responses), "u1", scheme="A", service=FakeSimilarityService(result=result)
    )
    assert out["available"] is True
    assert out["basis"] == "computed_demo"
    assert out["human_evaluated"] is False
    assert [item["candidate_uri"] for item in out["items"]] == ["c3", "c1", "c2"]
    assert [item["rank"] for item in out["items"]] == [1, 2, 3]
    assert out["items"][0]["duration_min"] == 30.0
    assert out["items"][0]["rel_student"] is None


def test_similar_not_in_corpus_and_zero_vector() -> None:
    not_in_corpus = queries.get_similar_episodes(
        FakeConnection(_similar_episode_responses()),
        "u1",
        service=FakeSimilarityService(result=None),
    )
    assert not_in_corpus["available"] is False
    assert not_in_corpus["reason"] == "not_in_corpus"

    zero = queries.get_similar_episodes(
        FakeConnection(_similar_episode_responses()),
        "u1",
        service=FakeSimilarityService(result=FakeSimilarityResult(zero_vector=True)),
    )
    assert zero["available"] is False
    assert zero["reason"] == "no_vector"


def test_similar_unavailable_propagates() -> None:
    from src.podcast.api.similarity import SimilarityUnavailable

    service = FakeSimilarityService(error=SimilarityUnavailable("missing artifacts"))
    with pytest.raises(SimilarityUnavailable):
        queries.get_similar_episodes(
            FakeConnection(_similar_episode_responses()), "u1", service=service
        )


def test_similar_validation() -> None:
    conn = FakeConnection([])
    with pytest.raises(queries.QueryParamError):
        queries.get_similar_episodes(conn, None)
    with pytest.raises(queries.QueryParamError):
        queries.get_similar_episodes(
            conn, "u1", scheme="D", service=FakeSimilarityService()
        )
    with pytest.raises(queries.QueryParamError):
        queries.get_similar_episodes(
            conn, "u1", top_k=0, service=FakeSimilarityService()
        )
    with pytest.raises(queries.QueryParamError):
        queries.get_similar_episodes(
            conn, "u1", top_k=51, service=FakeSimilarityService()
        )


def test_similar_queries_are_parameterized() -> None:
    responses = _similar_episode_responses(is_english=0, is_recommendable=0)
    conn = FakeConnection(responses)
    queries.get_similar_episodes(conn, "u1", service=FakeSimilarityService())
    sql, params = conn.cursor().calls[0]
    assert "u1" not in sql
    assert params == ("u1",)


def test_shared_topics_prefers_lda_and_uses_min_weight() -> None:
    seed = {"lda": {3: 0.4, 5: 0.2}, "nmf": {1: 0.5}}
    cand = {"lda": {3: 0.3, 5: 0.6}, "nmf": {1: 0.4}}
    lookup = {("lda", 3): ["a", "b", "c", "d"], ("lda", 5): ["e"], ("nmf", 1): ["f"]}
    out = queries._shared_topics(seed, cand, lookup)
    assert len(out) == 1
    assert out[0]["label"] == "LDA-T03"
    assert out[0]["strength"] == pytest.approx(0.3)
    assert out[0]["top_terms"] == ["a", "b", "c"]


def test_shared_topics_falls_back_to_nmf() -> None:
    seed = {"lda": {3: 0.4}, "nmf": {1: 0.5, 2: 0.1}}
    cand = {"lda": {4: 0.3}, "nmf": {1: 0.4}}
    lookup = {("nmf", 1): ["x", "y"]}
    out = queries._shared_topics(seed, cand, lookup)
    assert out[0]["model"] == "nmf"
    assert out[0]["label"] == "NMF-T01"


def test_attach_explanations_adds_fields_and_keeps_order() -> None:
    responses = [
        (
            "FROM episode_topics",
            ["episode_uri", "model", "topic_id", "weight"],
            [
                ("u1", "lda", 10, 0.5),
                ("c1", "lda", 10, 0.4),
                ("c2", "lda", 10, 0.2),
            ],
        ),
        (
            "FROM topic_summary",
            ["model", "topic_id", "top_terms"],
            [("lda", 10, "labor, housing, voter")],
        ),
    ]
    items = [
        {"candidate_uri": "c1", "score": 0.9},
        {"candidate_uri": "c2", "score": 0.8},
    ]
    service = FakeSimilarityService(
        explanations={
            "c1": [
                {
                    "term": "labor",
                    "seed_weight": 0.2,
                    "candidate_weight": 0.1,
                    "score": 0.02,
                }
            ]
        }
    )
    ok = queries._attach_explanations(FakeConnection(responses), service, "u1", items)
    assert ok is True
    assert [item["candidate_uri"] for item in items] == ["c1", "c2"]
    assert [item["score"] for item in items] == [0.9, 0.8]
    assert items[0]["explain"]["keywords"][0]["term"] == "labor"
    assert items[0]["explain"]["topics"][0]["label"] == "LDA-T10"
    assert "labor" in items[0]["explain"]["summary"]
    assert items[1]["explain"]["keywords"] == []
    assert items[1]["explain"]["topics"][0]["label"] == "LDA-T10"


def test_attach_explanations_degrades_without_data() -> None:
    items = [{"candidate_uri": "c1", "score": 0.9}]
    ok = queries._attach_explanations(
        FakeConnection([]), FakeSimilarityService(), "u1", items
    )
    assert ok is False
    assert items[0]["explain"] == {
        "keywords": [],
        "topics": [],
        "summary": "未找到明显共同词或主题",
    }


def test_similar_seed_response_includes_explanation_fields() -> None:
    responses = _similar_episode_responses(seed=("run", "S01", "u1"))
    responses.extend(
        [
            (
                "FROM recommendation_items",
                [
                    "scheme",
                    "rank",
                    "score",
                    "candidate_uri",
                    "episode_name",
                    "show_uri",
                    "duration_ms",
                    "release_date",
                    "show_name",
                    "publisher",
                    "pair_id",
                    "scheme_mask",
                    "rel_student",
                    "rel_reviewer",
                ],
                [
                    (
                        "A",
                        1,
                        0.9,
                        "c1",
                        "C1",
                        "s1",
                        600000,
                        date(2026, 1, 1),
                        "Show1",
                        "Pub",
                        "P1",
                        "A",
                        2,
                        1,
                    )
                ],
            ),
            (
                "FROM episode_topics",
                ["episode_uri", "model", "topic_id", "weight"],
                [("u1", "lda", 10, 0.5), ("c1", "lda", 10, 0.4)],
            ),
            (
                "FROM topic_summary",
                ["model", "topic_id", "top_terms"],
                [("lda", 10, "a, b, c")],
            ),
        ]
    )
    service = FakeSimilarityService()
    out = queries.get_similar_episodes(
        FakeConnection(responses), "u1", scheme="A", service=service
    )
    assert out["basis"] == "frozen_seed"
    assert out["explain_available"] is True
    assert out["items"][0]["score"] == 0.9
    assert out["items"][0]["explain"]["topics"][0]["label"] == "LDA-T10"
    assert service.calls == []
