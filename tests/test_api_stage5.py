"""阶段 5 Flask API 离线测试（test client + 假连接）。"""

from __future__ import annotations

from datetime import date

import pymysql

from src.podcast.api.app import create_app
from stage5_fakes import FakeConnection


class BrokenCursor:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, *args, **kwargs):
        raise pymysql.err.OperationalError(2003, "Can't connect to MySQL server")


class BrokenConnection:
    def cursor(self):
        return BrokenCursor()

    def close(self):
        return None


def _client(responses):
    return create_app(connect_fn=lambda: FakeConnection(responses)).test_client()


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
            [("A", "ndcg_mean", 0.88), ("B", "ndcg_mean", 0.35), ("C", "ndcg_mean", 0.35)],
        ),
        (
            "FROM stage5_meta",
            ["meta_key", "meta_value"],
            [("stage1_run_id", "stage1"), ("stage3_run_id", "stage3")],
        ),
    ]


def test_health_envelope() -> None:
    responses = [
        ("SELECT VERSION()", ["version"], [("26.10.0",)]),
        ("AS episodes", ["episodes", "chart_rows", "eval_seeds"], [(62270, 312000, 10)]),
        ("FROM stage5_meta", ["meta_key", "meta_value"], [("stage3_run_id", "run")]),
    ]
    response = _client(responses).get("/api/health")
    assert response.status_code == 200
    body = response.get_json()
    assert body["ok"] is True
    assert body["data"]["status"] == "ok"
    assert body["data"]["counts"]["episodes"] == 62270


def test_root_route_is_api_index() -> None:
    response = _client([]).get("/")
    assert response.status_code == 200
    body = response.get_json()
    assert body["ok"] is True
    assert body["data"]["api_base"] == "/api"
    assert body["data"]["health"] == "/api/health"
    assert "5173" in body["data"]["frontend"]
    assert "/api/overview" in body["data"]["endpoints"]


def test_overview_envelope() -> None:
    response = _client(_overview_responses()).get("/api/overview")
    assert response.status_code == 200
    body = response.get_json()
    assert body["ok"] is True
    assert body["data"]["counts"]["recommendable_episodes"] == 59183
    assert body["data"]["window"]["missing_dates"] == 30


def test_charts_valid_and_missing() -> None:
    valid = [
        ("COUNT(*) AS n", ["n"], [(200,)]),
        (
            "ORDER BY c.`rank`",
            ["rank", "episode_uri", "episode_name", "show_uri", "show_name", "duration_ms", "rank_move"],
            [(1, "u1", "Ep", "sh", "Show", 600000, "UP")],
        ),
    ]
    response = _client(valid).get("/api/charts?date=2025-10-11&market=us&page_size=5")
    assert response.status_code == 200
    body = response.get_json()
    assert body["data"]["found"] is True
    assert body["data"]["items"][0]["rank"] == 1

    missing = _client([("COUNT(*) AS n", ["n"], [(0,)])]).get(
        "/api/charts?date=2025-11-16&market=us"
    )
    assert missing.status_code == 200
    assert missing.get_json()["data"]["found"] is False


def test_charts_invalid_params_return_400() -> None:
    client = _client([])
    for url in (
        "/api/charts?date=2025-10-11&market=zz",
        "/api/charts?market=us",
        "/api/charts?date=2024-01-01&market=us",
        "/api/charts?date=2025-10-11&market=us&page=0",
    ):
        response = client.get(url)
        assert response.status_code == 400, url
        body = response.get_json()
        assert body["ok"] is False
        assert body["error"]["code"] == "bad_request"


def test_episode_missing_returns_404() -> None:
    response = _client([]).get("/api/episodes/nope")
    assert response.status_code == 404
    body = response.get_json()
    assert body["ok"] is False
    assert body["error"]["code"] == "not_found"


def test_recommend_validation_and_missing() -> None:
    client = _client([])
    bad = client.get("/api/recommend?seed_id=BAD")
    assert bad.status_code == 400
    missing = client.get("/api/recommend?seed_id=S99")
    assert missing.status_code == 404


def test_recommend_success_shape() -> None:
    responses = [
        ("FROM stage5_meta", ["meta_key", "meta_value"], [("stage3_run_id", "run")]),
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
            [("run", "S01", "u1", "1-20", "us", 1, 10, "理由", "Seed", "Show")],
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
            [("A", 1, 0.9, "c1", "Cand", 600000, "Show", "P1", "A", 2, 1, None)],
        ),
        (
            "FROM eval_metrics",
            ["scheme", "metric", "value"],
            [("A", "p10_mean", 0.8), ("A", "ndcg_mean", 0.88)],
        ),
    ]
    response = _client(responses).get("/api/recommend?seed_id=S01&scheme=A")
    assert response.status_code == 200
    body = response.get_json()
    assert body["data"]["selected_scheme"] == "A"
    assert body["data"]["items"]["A"][0]["rel_student"] == 2


def test_evaluation_missing_is_200_found_false() -> None:
    responses = [
        ("FROM stage5_meta", ["meta_key", "meta_value"], []),
        ("FROM eval_runs", ["run_id"], []),
    ]
    response = _client(responses).get("/api/evaluation")
    assert response.status_code == 200
    body = response.get_json()
    assert body["data"]["found"] is False
    assert "load_stage5" in body["data"]["message"]


def test_db_failure_returns_503() -> None:
    app = create_app(connect_fn=lambda: BrokenConnection())
    response = app.test_client().get("/api/health")
    assert response.status_code == 503
    body = response.get_json()
    assert body["ok"] is False
    assert body["error"]["code"] == "db_unavailable"


def test_unknown_route_and_method_are_json() -> None:
    client = _client([])
    not_found = client.get("/api/nope")
    assert not_found.status_code == 404
    assert not_found.get_json()["error"]["code"] == "not_found"

    method = client.post("/api/overview")
    assert method.status_code == 405
    assert method.get_json()["error"]["code"] == "method_not_allowed"
