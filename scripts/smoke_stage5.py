#!/usr/bin/env python
"""阶段 5 集成验收：只读 MySQL + Flask test client，核对冻结数字。"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="阶段 5 集成 smoke（只读）")
    parser.add_argument("--run-id", default="20261201-stage3-3809e04")
    parser.add_argument("--stage1-run-id", default="20261201-stage1-136d6ea")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--env-file", default=None)
    parser.add_argument(
        "--skip-episode-topics",
        action="store_true",
        help="不检查 episode_topics（用于 --skip-episode-topics 装载后的前端联调）",
    )
    parser.add_argument(
        "--skip-similar",
        action="store_true",
        help="不检查任意单集相似推荐（不加载 similarity artifacts）",
    )
    return parser.parse_args(argv)


class Checker:
    def __init__(self) -> None:
        self.total = 0
        self.failed = 0

    def check(self, name: str, condition: bool, detail: str = "") -> None:
        self.total += 1
        if condition:
            print(f"  ✓ {name}")
        else:
            self.failed += 1
            suffix = f"（{detail}）" if detail else ""
            print(f"  ✗ {name}{suffix}")

    def close(self, value: float, expected: float, tolerance: float = 1e-6) -> bool:
        return abs(float(value) - float(expected)) <= tolerance


def table_count(conn, table: str) -> int:
    with conn.cursor() as cur:
        cur.execute(f"SELECT COUNT(*) FROM `{table}`")
        return int(cur.fetchone()[0])


def run_count(conn, table: str, run_id: str) -> int:
    with conn.cursor() as cur:
        cur.execute(f"SELECT COUNT(*) FROM `{table}` WHERE run_id = %s", (run_id,))
        return int(cur.fetchone()[0])


def get_meta(conn) -> dict[str, str]:
    with conn.cursor() as cur:
        cur.execute("SELECT meta_key, meta_value FROM stage5_meta")
        return {row[0]: row[1] for row in cur.fetchall()}


def metric_value(conn, table: str, run_id: str, scheme: str, metric: str) -> float:
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT value FROM `{table}` WHERE run_id = %s AND scheme = %s AND metric = %s",
            (run_id, scheme, metric),
        )
        row = cur.fetchone()
        if row is None:
            raise AssertionError(f"{table} 缺少 {scheme}/{metric}")
        return float(row[0])


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.env_file:
        from dotenv import load_dotenv

        load_dotenv(args.env_file, override=True)

    from src.podcast.api.app import create_app
    from src.podcast.db import connect

    checker = Checker()
    conn = connect()
    try:
        meta = get_meta(conn)
        print("[1] 基础表与覆盖范围")
        checker.check("shows = 1,980", table_count(conn, "shows") == 1980)
        checker.check("episodes = 62,270", table_count(conn, "episodes") == 62270)
        checker.check("chart_entries = 312,000", table_count(conn, "chart_entries") == 312000)
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM episodes WHERE is_english = 1")
            checker.check("宽口径英文 = 60,701", int(cur.fetchone()[0]) == 60701)
            cur.execute("SELECT COUNT(*) FROM episodes WHERE is_recommendable = 1")
            checker.check("可推荐 = 59,183", int(cur.fetchone()[0]) == 59183)
            cur.execute("SELECT COUNT(DISTINCT chart_date), COUNT(DISTINCT region) FROM chart_entries")
            dates, markets = cur.fetchone()
            checker.check("有效日期 = 260", int(dates) == 260)
            checker.check("市场 = 6", int(markets) == 6)

        print("[2] 阶段 1 汇总表")
        expected_summaries = {
            "market_overlap": 15,
            "market_concentration": 6,
            "market_concentration_daily": 1560,
            "market_top_shows": 120,
            "market_duration": 6,
            "market_rank_move": 6,
            "duration_summary": 2,
            "episode_history": 62270,
            "episode_market_history": 111232,
        }
        for table, expected in expected_summaries.items():
            actual = table_count(conn, table)
            checker.check(f"{table} = {expected:,}", actual == expected, f"实际 {actual:,}")

        print("[3] 主题表")
        checker.check("topic_terms = 700", table_count(conn, "topic_terms") == 700)
        checker.check("topic_summary = 35", table_count(conn, "topic_summary") == 35)
        checker.check(
            "topic_representatives = 105", table_count(conn, "topic_representatives") == 105
        )
        mode = meta.get("episode_topics_mode", "nonzero")
        if args.skip_episode_topics:
            print("  - 跳过 episode_topics 检查（--skip-episode-topics）")
        else:
            expected_rows = 2071405 if mode == "full" else 1455866
            actual_rows = table_count(conn, "episode_topics")
            checker.check(
                f"episode_topics({mode}) = {expected_rows:,}",
                actual_rows == expected_rows,
                f"实际 {actual_rows:,}",
            )
            with conn.cursor() as cur:
                cur.execute("SELECT model, COUNT(*) FROM episode_topics GROUP BY model")
                by_model = dict(cur.fetchall())
            if mode == "nonzero":
                checker.check("episode_topics LDA = 887,745", by_model.get("lda") == 887745)
                checker.check("episode_topics NMF = 568,121", by_model.get("nmf") == 568121)

        print("[4] 推荐与评测表")
        expected_run_tables = {
            "recommendation_items": 300,
            "eval_seeds": 10,
            "eval_pairs": 297,
            "eval_per_seed": 30,
            "eval_agreement": 1,
            "eval_stability": 9,
            "eval_metrics": 27,
            "eval_metrics_reviewer": 27,
        }
        for table, expected in expected_run_tables.items():
            actual = run_count(conn, table, args.run_id)
            checker.check(f"{table} = {expected}", actual == expected, f"实际 {actual}")

        print("[5] 冻结指标")
        ndcg_expected = {"A": 0.8799884612437566, "B": 0.3528162135648269, "C": 0.3507032665772025}
        for scheme, expected in ndcg_expected.items():
            actual = metric_value(conn, "eval_metrics", args.run_id, scheme, "ndcg_mean")
            checker.check(
                f"正式 NDCG@{scheme} = {expected:.6f}",
                checker.close(actual, expected),
                f"实际 {actual}",
            )
        reviewer_expected = {
            "A": 0.760875480106154,
            "B": 0.4256393107419081,
            "C": 0.4807659500662271,
        }
        for scheme, expected in reviewer_expected.items():
            actual = metric_value(
                conn, "eval_metrics_reviewer", args.run_id, scheme, "ndcg_mean"
            )
            checker.check(
                f"复核 NDCG@{scheme} = {expected:.6f}",
                checker.close(actual, expected),
                f"实际 {actual}",
            )
        with conn.cursor() as cur:
            cur.execute(
                "SELECT n_overlap, exact_rate, kappa FROM eval_agreement WHERE run_id = %s",
                (args.run_id,),
            )
            n_overlap, exact_rate, kappa = cur.fetchone()
        checker.check("一致性样本 = 297", int(n_overlap) == 297)
        checker.check("完全一致率 = 0.606061", checker.close(exact_rate, 0.6060606060606061))
        checker.check("Cohen's kappa = 0.361443", checker.close(kappa, 0.3614429049211659))

        print("[6] Flask API（test client）")
        from src.podcast.api.similarity import SimilarityService

        similar_service = None
        if not args.skip_similar:
            similar_service = SimilarityService(artifacts_dir=args.artifacts_dir)
        client = create_app(similarity_service=similar_service).test_client()
        response = client.get("/api/overview")
        body = response.get_json()
        checker.check("GET /api/overview 200", response.status_code == 200)
        checker.check(
            "overview 可推荐 = 59,183",
            body.get("data", {}).get("counts", {}).get("recommendable_episodes") == 59183,
        )

        response = client.get(
            "/api/charts?date=2025-10-11&market=us&page=1&page_size=5"
        )
        body = response.get_json()
        checker.check("GET /api/charts 200", response.status_code == 200)
        checker.check("榜单 total = 200", body.get("data", {}).get("total") == 200)
        checker.check("榜单每页 5 条", len(body.get("data", {}).get("items", [])) == 5)

        response = client.get("/api/charts?date=2025-11-16&market=us")
        body = response.get_json()
        checker.check(
            "缺档日期 found=false",
            body.get("data", {}).get("found") is False,
        )

        response = client.get("/api/seeds")
        seeds = response.get_json().get("data", {}).get("items", [])
        checker.check("GET /api/seeds = 10", len(seeds) == 10)
        seed_uri = seeds[0]["episode_uri"]
        response = client.get(f"/api/episodes/{seed_uri}")
        body = response.get_json().get("data", {})
        checker.check(
            "种子单集 recommendation_status=frozen_seed",
            body.get("recommendation_status") == "frozen_seed",
        )

        response = client.get("/api/recommend?seed_id=S01")
        body = response.get_json().get("data", {})
        checker.check(
            "S01 A/B/C 各 10 条",
            all(len(body.get("items", {}).get(scheme, [])) == 10 for scheme in "ABC"),
        )

        response = client.get("/api/evaluation")
        body = response.get_json().get("data", {})
        checker.check(
            "评价接口 NDCG A = 0.879988",
            checker.close(body.get("schemes", {}).get("A", {}).get("ndcg_mean", 0), 0.8799884612437566),
        )

        response = client.get("/api/topics/lda/0")
        body = response.get_json().get("data", {})
        checker.check("主题 lda/0 有 20 个词", len(body.get("terms", [])) == 20)
        checker.check("主题 lda/0 有 3 个代表单集", len(body.get("representatives", [])) == 3)

        print("[7] 任意单集相似推荐")
        if args.skip_similar:
            print("  - 跳过（--skip-similar）")
        else:
            index = similar_service.load()
            checker.check("相似度索引 doc_ids = 59,183", len(index.doc_ids) == 59183)
            checker.check("同 show 标题去重 = 419", index.dedup_dropped == 419)
            checker.check(
                "A/B/C 零向量 = 0",
                all(int(values.sum()) == 0 for values in index.zero_vector.values()),
            )

            with conn.cursor() as cur:
                cur.execute(
                    "SELECT seed_id, episode_uri FROM eval_seeds WHERE run_id = %s ORDER BY seed_id",
                    (args.run_id,),
                )
                seed_rows = cur.fetchall()

            mismatches = []
            for seed_id, seed_uri in seed_rows:
                for scheme in "ABC":
                    result = similar_service.similar(seed_uri, scheme, 10)
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            SELECT candidate_uri, score FROM recommendation_items
                            WHERE run_id = %s AND seed_id = %s AND scheme = %s
                            ORDER BY `rank`
                            """,
                            (args.run_id, seed_id, scheme),
                        )
                        expected = cur.fetchall()
                    candidates = result.candidates if result else ()
                    got_uris = [item.episode_uri for item in candidates]
                    exp_uris = [row[0] for row in expected]
                    scores_ok = (
                        result is not None
                        and len(candidates) == len(expected)
                        and all(
                            abs(item.score - float(row[1])) <= 1e-12
                            for item, row in zip(candidates, expected)
                        )
                    )
                    if got_uris != exp_uris or not scores_ok:
                        mismatches.append((seed_id, scheme))
            checker.check(
                "10 种子 × A/B/C 与冻结 Top10 完全一致",
                not mismatches,
                str(mismatches[:3]),
            )

            response = client.get(
                f"/api/similar?episode_uri={seed_rows[0][1]}&scheme=A&top_k=10"
            )
            body = response.get_json().get("data", {})
            checker.check("种子 /api/similar basis=frozen_seed", body.get("basis") == "frozen_seed")
            checker.check("种子 /api/similar 10 条", len(body.get("items", [])) == 10)
            checker.check(
                "种子 items 含 explain 字段",
                all("explain" in item for item in body.get("items", [])),
            )
            checker.check(
                "种子 explain_available",
                body.get("explain_available") is True,
            )

            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT episode_uri FROM episodes
                    WHERE is_recommendable = 1
                      AND episode_uri NOT IN (
                          SELECT episode_uri FROM eval_seeds WHERE run_id = %s
                      )
                    LIMIT 1
                    """,
                    (args.run_id,),
                )
                nonseed_uri = cur.fetchone()[0]
                cur.execute(
                    "SELECT show_uri FROM episodes WHERE episode_uri = %s", (nonseed_uri,)
                )
                nonseed_show = cur.fetchone()[0]

            response = client.get(
                f"/api/similar?episode_uri={nonseed_uri}&scheme=A&top_k=10"
            )
            body = response.get_json().get("data", {})
            items = body.get("items", [])
            checker.check("非种子 /api/similar available", body.get("available") is True)
            checker.check("非种子 basis=computed_demo", body.get("basis") == "computed_demo")
            checker.check("非种子 human_evaluated=false", body.get("human_evaluated") is False)
            checker.check("非种子 10 条", len(items) == 10)
            checker.check(
                "非种子 items 含 explain 字段",
                all("explain" in item for item in items),
            )
            checker.check(
                "非种子首条有共同词或主题",
                bool(items)
                and (
                    bool(items[0].get("explain", {}).get("keywords"))
                    or bool(items[0].get("explain", {}).get("topics"))
                ),
            )
            checker.check(
                "非种子无自身",
                all(item["candidate_uri"] != nonseed_uri for item in items),
            )
            checker.check(
                "非种子 ranks 1..10",
                [item["rank"] for item in items] == list(range(1, len(items) + 1)),
            )
            scores = [item["score"] for item in items]
            checker.check(
                "非种子分数非增",
                all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1)),
            )
            if items:
                with conn.cursor() as cur:
                    placeholders = ",".join(["%s"] * len(items))
                    cur.execute(
                        f"SELECT episode_uri, show_uri FROM episodes WHERE episode_uri IN ({placeholders})",
                        tuple(item["candidate_uri"] for item in items),
                    )
                    candidate_shows = dict(cur.fetchall())
                checker.check(
                    "非种子无同 show",
                    all(
                        candidate_shows.get(item["candidate_uri"]) != nonseed_show
                        for item in items
                    ),
                )

            with conn.cursor() as cur:
                cur.execute("SELECT episode_uri FROM episodes WHERE is_english = 0 LIMIT 1")
                not_english_uri = cur.fetchone()[0]
                cur.execute(
                    "SELECT episode_uri FROM episodes WHERE is_english = 1 AND is_recommendable = 0 LIMIT 1"
                )
                short_uri = cur.fetchone()[0]
            response = client.get(f"/api/similar?episode_uri={not_english_uri}")
            checker.check(
                "非英文 reason=not_english",
                response.get_json().get("data", {}).get("reason") == "not_english",
            )
            response = client.get(f"/api/similar?episode_uri={short_uri}")
            checker.check(
                "文本不足 reason=insufficient_text",
                response.get_json().get("data", {}).get("reason") == "insufficient_text",
            )
    except Exception:
        traceback.print_exc()
        conn.close()
        return 1
    finally:
        try:
            conn.close()
        except Exception:
            pass

    print(f"\n检查项 {checker.total} 个，失败 {checker.failed} 个")
    if checker.failed:
        return 1
    print("✓ 阶段 5 集成 smoke 全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
