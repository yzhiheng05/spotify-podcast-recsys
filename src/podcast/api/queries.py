"""阶段 5 查询层：纯函数 + 参数化 SQL。

约定：
- 非法参数抛 ``QueryParamError``（API 层转 400）。
- 合法实体不存在返回 ``None``（API 层转 404）。
- 合法日期但没有榜单返回 ``found=False``，不伪造空列表。
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any, Iterable
from urllib.parse import quote

from ..config import (
    MARKETS,
    SCHEMES,
    STAGE3_RUN_ID,
    TOPIC_MODEL_K,
    WINDOW_END,
    WINDOW_START,
)

SCHEME_ORDER = {scheme: index for index, scheme in enumerate(SCHEMES)}
TOPIC_MODEL_K = dict(TOPIC_MODEL_K)

SCHEME_LABELS = {
    "A": "TF-IDF 词项余弦",
    "B": "LDA 主题向量余弦",
    "C": "NMF 主题向量余弦",
}

SIMILAR_NOTE = "分数只在同一方案内用于排序，不能跨方案比较。"
EXPLAIN_NOTE = "相似原因仅用于解释，不参与排序；冻结 Top10 与分数不受影响。"

# 常见广告/模板残留词：只用于解释展示过滤，不影响向量和排序。
EXPLAIN_NOISE_TERMS = {
    "adchoices",
    "bitta",
    "hayley",
    "lil",
    "newsletter",
    "patreon",
    "perplexity",
    "promo",
    "promocode",
    "sponsor",
    "sponsored",
    "sponsors",
    "subscribe",
    "anything",
    "something",
    "everything",
    "nothing",
}


class QueryParamError(ValueError):
    """查询参数不合法。"""


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------


def _fetch_all(conn, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(sql, params)
        columns = [item[0] for item in (cur.description or [])]
        return [dict(zip(columns, row)) for row in cur.fetchall()]


def _fetch_one(conn, sql: str, params: tuple = ()) -> dict[str, Any] | None:
    rows = _fetch_all(conn, sql, params)
    return rows[0] if rows else None


def _iso(value: Any) -> Any:
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def _serialize_row(row: dict[str, Any]) -> dict[str, Any]:
    return {key: _iso(value) for key, value in row.items()}


def _validate_date(value: str | None) -> str:
    if not value:
        raise QueryParamError("缺少 date 参数（格式 YYYY-MM-DD）")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise QueryParamError(f"date 格式应为 YYYY-MM-DD：{value!r}") from exc
    start = date.fromisoformat(WINDOW_START)
    end = date.fromisoformat(WINDOW_END)
    if not start <= parsed <= end:
        raise QueryParamError(f"date 超出研究窗口 {WINDOW_START}..{WINDOW_END}")
    return parsed.isoformat()


def _validate_market(value: str | None) -> str:
    if not value:
        raise QueryParamError("缺少 market 参数")
    market = value.strip().lower()
    if market not in MARKETS:
        raise QueryParamError(f"未知市场：{value!r}")
    return market


def _validate_model(value: str | None) -> str | None:
    if value is None or value == "":
        return None
    model = value.strip().lower()
    if model not in TOPIC_MODEL_K:
        raise QueryParamError(f"model 只能是 lda 或 nmf：{value!r}")
    return model


def _validate_scheme(value: str | None) -> str | None:
    if value is None or value == "":
        return None
    scheme = value.strip().upper()
    if scheme not in SCHEMES:
        raise QueryParamError(f"scheme 只能是 A/B/C：{value!r}")
    return scheme


def _validate_seed_id(value: str | None) -> str:
    if not value:
        raise QueryParamError("缺少 seed_id 参数")
    seed_id = value.strip().upper()
    if len(seed_id) != 3 or not seed_id.startswith("S") or not seed_id[1:].isdigit():
        raise QueryParamError(f"seed_id 格式应为 S01…S10：{value!r}")
    return seed_id


def _validate_page(value: int | str | None, default: int = 1, maximum: int | None = None) -> int:
    try:
        number = int(value if value not in (None, "") else default)
    except (TypeError, ValueError) as exc:
        raise QueryParamError(f"分页参数应为整数：{value!r}") from exc
    if number < 1:
        raise QueryParamError("分页参数必须 >= 1")
    if maximum is not None and number > maximum:
        raise QueryParamError(f"分页参数不能超过 {maximum}")
    return number


def _resolve_run_id(conn, requested: str | None = None) -> str:
    if requested:
        return requested
    row = _fetch_one(conn, "SELECT meta_value FROM stage5_meta WHERE meta_key = %s", ("stage3_run_id",))
    if row and row.get("meta_value"):
        return str(row["meta_value"])
    row = _fetch_one(conn, "SELECT run_id FROM eval_runs ORDER BY loaded_at DESC LIMIT 1")
    if row and row.get("run_id"):
        return str(row["run_id"])
    return STAGE3_RUN_ID


def _topic_label(model: str, topic_id: int) -> str:
    return f"{model.upper()}-T{int(topic_id):02d}"


def _pivot_metrics(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        out.setdefault(str(row["scheme"]), {})[str(row["metric"])] = row["value"]
    return out


def _min_or_none(value: int | None) -> float | None:
    return None if value is None else round(float(value) / 60000.0, 1)


# ---------------------------------------------------------------------------
# 数据集元信息与总览
# ---------------------------------------------------------------------------


def get_dataset_meta(conn) -> dict:
    rows = _fetch_all(conn, "SELECT meta_key, meta_value FROM stage5_meta")
    meta = {row["meta_key"]: row["meta_value"] for row in rows}
    return {
        "run_id": meta.get("stage3_run_id") or STAGE3_RUN_ID,
        "stage1_run_id": meta.get("stage1_run_id"),
        "loaded_at": meta.get("loaded_at"),
        "episode_topics_mode": meta.get("episode_topics_mode"),
        "episode_topics_rows": meta.get("episode_topics_rows"),
        "meta": meta,
    }


def get_overview(conn) -> dict:
    counts = _fetch_one(
        conn,
        """
        SELECT
            (SELECT COUNT(*) FROM shows) AS shows,
            (SELECT COUNT(*) FROM episodes) AS episodes,
            (SELECT COUNT(*) FROM chart_entries) AS chart_rows,
            (SELECT COUNT(*) FROM episodes WHERE is_english = 1) AS english_episodes,
            (SELECT COUNT(*) FROM episodes WHERE is_recommendable = 1) AS recommendable_episodes,
            (SELECT COUNT(DISTINCT chart_date) FROM chart_entries) AS n_dates,
            (SELECT COUNT(DISTINCT region) FROM chart_entries) AS n_markets,
            (SELECT MIN(chart_date) FROM chart_entries) AS first_date,
            (SELECT MAX(chart_date) FROM chart_entries) AS last_date
        """,
    ) or {}
    run_id = _resolve_run_id(conn)
    eval_counts = _fetch_one(
        conn,
        """
        SELECT
            (SELECT COUNT(*) FROM eval_seeds WHERE run_id = %s) AS frozen_seeds,
            (SELECT COUNT(*) FROM eval_pairs WHERE run_id = %s) AS eval_pairs,
            (SELECT COUNT(*) FROM topic_terms) AS topic_terms
        """,
        (run_id, run_id),
    ) or {}
    metrics = _pivot_metrics(
        _fetch_all(
            conn,
            """
            SELECT scheme, metric, value FROM eval_metrics
            WHERE run_id = %s AND metric IN ('ndcg_mean', 'p10_mean', 'coverage')
            """,
            (run_id,),
        )
    )
    start = date.fromisoformat(WINDOW_START)
    end = date.fromisoformat(WINDOW_END)
    calendar_days = (end - start).days + 1
    n_dates = int(counts.get("n_dates") or 0)
    meta = get_dataset_meta(conn)
    return {
        "counts": {
            "shows": int(counts.get("shows") or 0),
            "episodes": int(counts.get("episodes") or 0),
            "chart_rows": int(counts.get("chart_rows") or 0),
            "dates": n_dates,
            "markets": int(counts.get("n_markets") or 0),
            "english_episodes": int(counts.get("english_episodes") or 0),
            "recommendable_episodes": int(counts.get("recommendable_episodes") or 0),
            "frozen_seeds": int(eval_counts.get("frozen_seeds") or 0),
            "eval_pairs": int(eval_counts.get("eval_pairs") or 0),
            "topic_terms": int(eval_counts.get("topic_terms") or 0),
        },
        "window": {
            "start": WINDOW_START,
            "end": WINDOW_END,
            "calendar_days": calendar_days,
            "missing_dates": calendar_days - n_dates,
            "markets": list(MARKETS),
            "first_chart_date": _iso(counts.get("first_date")),
            "last_chart_date": _iso(counts.get("last_date")),
        },
        "provenance": {
            "stage1_run_id": meta.get("stage1_run_id"),
            "stage3_run_id": meta.get("run_id"),
            "loaded_at": meta.get("loaded_at"),
        },
        "evaluation_lite": {
            "schemes": list(SCHEMES),
            "ndcg": {scheme: metrics.get(scheme, {}).get("ndcg_mean") for scheme in SCHEMES},
            "p10": {scheme: metrics.get(scheme, {}).get("p10_mean") for scheme in SCHEMES},
            "coverage": {
                scheme: metrics.get(scheme, {}).get("coverage") for scheme in SCHEMES
            },
            "n_pairs": int(eval_counts.get("eval_pairs") or 0),
        },
    }


def get_chart_filters(conn) -> dict:
    rows = _fetch_all(
        conn, "SELECT DISTINCT chart_date FROM chart_entries ORDER BY chart_date"
    )
    available = {row["chart_date"] for row in rows}
    start = date.fromisoformat(WINDOW_START)
    end = date.fromisoformat(WINDOW_END)
    all_dates = [start + timedelta(days=offset) for offset in range((end - start).days + 1)]
    missing = [item.isoformat() for item in all_dates if item not in available]
    dates = [item.isoformat() for item in sorted(available)]
    return {
        "markets": list(MARKETS),
        "dates": dates,
        "missing_dates": missing,
        "window": {
            "start": WINDOW_START,
            "end": WINDOW_END,
            "calendar_days": len(all_dates),
            "available_days": len(dates),
            "missing_days": len(missing),
        },
        "default": {
            "date": dates[-1] if dates else WINDOW_END,
            "market": "us",
        },
        "note": "缺档日期不是加载失败：数据集当天没有榜单记录，分析时不插值、不补零。",
    }


def get_chart_ranking(
    conn,
    chart_date: str | None,
    region: str | None,
    page: int | str | None = 1,
    page_size: int | str | None = 25,
) -> dict:
    day = _validate_date(chart_date)
    market = _validate_market(region)
    page_no = _validate_page(page, default=1)
    size = _validate_page(page_size, default=25, maximum=100)

    total_row = _fetch_one(
        conn,
        "SELECT COUNT(*) AS n FROM chart_entries WHERE chart_date = %s AND region = %s",
        (day, market),
    )
    total = int((total_row or {}).get("n") or 0)
    if total == 0:
        other = _fetch_one(
            conn, "SELECT COUNT(*) AS n FROM chart_entries WHERE chart_date = %s", (day,)
        )
        reason = "no_market_data" if int((other or {}).get("n") or 0) else "no_chart_for_date"
        return {
            "date": day,
            "market": market,
            "found": False,
            "reason": reason,
            "message": "该日期在该市场没有榜单记录（数据集缺档），不是加载失败。",
        }

    offset = (page_no - 1) * size
    rows = _fetch_all(
        conn,
        """
        SELECT c.`rank` AS `rank`, c.episode_uri, e.episode_name, e.show_uri,
               s.show_name, c.duration_ms, c.rank_move
        FROM chart_entries c
        LEFT JOIN episodes e ON e.episode_uri = c.episode_uri
        LEFT JOIN shows s ON s.show_uri = c.show_uri
        WHERE c.chart_date = %s AND c.region = %s
        ORDER BY c.`rank`
        LIMIT %s OFFSET %s
        """,
        (day, market, size, offset),
    )
    items = []
    for row in rows:
        item = _serialize_row(row)
        item["duration_min"] = _min_or_none(row.get("duration_ms"))
        items.append(item)
    total_pages = (total + size - 1) // size
    return {
        "date": day,
        "market": market,
        "found": True,
        "total": total,
        "page": page_no,
        "page_size": size,
        "total_pages": total_pages,
        "items": items,
    }


# ---------------------------------------------------------------------------
# 市场对比
# ---------------------------------------------------------------------------


def get_market_overview(conn) -> dict:
    concentration = _fetch_all(
        conn,
        """
        SELECT region, n_dates, mean_hhi, median_hhi, min_hhi, max_hhi,
               mean_cr10, mean_top1_share, mean_n_shows,
               full_window_hhi, full_window_cr10
        FROM market_concentration ORDER BY region
        """,
    )
    duration = _fetch_all(
        conn,
        """
        SELECT region, chart_rows, valid_rows, mean_min, median_min,
               p05_min, p25_min, p75_min, p95_min, p99_min, max_min
        FROM market_duration ORDER BY region
        """,
    )
    rank_move = _fetch_all(
        conn,
        """
        SELECT region, `DOWN` AS down_n, `NEW` AS new_n,
               `UNCHANGED` AS unchanged_n, `UNKNOWN_GAP` AS unknown_gap_n,
               `UP` AS up_n
        FROM market_rank_move ORDER BY region
        """,
    )
    overlap = _fetch_all(
        conn,
        """
        SELECT region_a, region_b, n_dates, mean_intersection, mean_jaccard,
               median_jaccard, std_jaccard, min_jaccard, max_jaccard
        FROM market_overlap ORDER BY region_a, region_b
        """,
    )
    duration_summary = _fetch_all(
        conn,
        """
        SELECT scope, n, mean, median, p90, p95, p99, max, min, mean_min, median_min
        FROM duration_summary ORDER BY scope
        """,
    )
    return {
        "concentration": concentration,
        "duration": duration,
        "duration_summary": duration_summary,
        "rank_move": rank_move,
        "overlap": overlap,
        "notes": {
            "hhi": (
                "HHI 先按市场-日计算再对 260 个有效日期取均值；"
                "另列全窗口累计口径，两者分母不同，不能混用。"
            ),
            "overlap": "同日 Top200 集合的 Jaccard 相似度，仅在两个市场当天都有数据时计算。",
            "rank_move": (
                "采用数据集 chartRankMove；前一日历日缺档记为 UNKNOWN_GAP，不解释变化；"
                "NEW 包含重新上榜。"
            ),
            "duration": "榜单行与唯一单集两个口径；榜单行会被长节目重复计入。",
        },
    }


def get_market_detail(conn, region: str | None, top_show_limit: int | str | None = 20) -> dict | None:
    market = _validate_market(region)
    limit = _validate_page(top_show_limit, default=20, maximum=100)
    concentration = _fetch_one(
        conn,
        """
        SELECT region, n_dates, mean_hhi, median_hhi, min_hhi, max_hhi,
               mean_cr10, mean_top1_share, mean_n_shows,
               full_window_hhi, full_window_cr10
        FROM market_concentration WHERE region = %s
        """,
        (market,),
    )
    if concentration is None:
        return None
    duration = _fetch_one(
        conn,
        """
        SELECT region, chart_rows, valid_rows, mean_min, median_min,
               p05_min, p25_min, p75_min, p95_min, p99_min, max_min
        FROM market_duration WHERE region = %s
        """,
        (market,),
    )
    rank_move = _fetch_one(
        conn,
        """
        SELECT region, `DOWN` AS down_n, `NEW` AS new_n,
               `UNCHANGED` AS unchanged_n, `UNKNOWN_GAP` AS unknown_gap_n,
               `UP` AS up_n
        FROM market_rank_move WHERE region = %s
        """,
        (market,),
    )
    overlap = _fetch_all(
        conn,
        """
        SELECT region_a, region_b, n_dates, mean_intersection, mean_jaccard,
               median_jaccard, std_jaccard, min_jaccard, max_jaccard
        FROM market_overlap
        WHERE region_a = %s OR region_b = %s
        ORDER BY mean_jaccard DESC
        """,
        (market, market),
    )
    top_shows = _fetch_all(
        conn,
        """
        SELECT region, show_uri, chart_rows, share_pct, show_name
        FROM market_top_shows
        WHERE region = %s
        ORDER BY chart_rows DESC, show_uri
        LIMIT %s
        """,
        (market, limit),
    )
    trend = _fetch_all(
        conn,
        """
        SELECT chart_date, region, hhi, top1_share, n_shows, cr10
        FROM market_concentration_daily
        WHERE region = %s
        ORDER BY chart_date
        """,
        (market,),
    )
    return {
        "market": market,
        "found": True,
        "concentration": concentration,
        "duration": duration,
        "rank_move": rank_move,
        "overlap": overlap,
        "top_shows": top_shows,
        "trend": [_serialize_row(row) for row in trend],
    }


# ---------------------------------------------------------------------------
# 单集详情与主题
# ---------------------------------------------------------------------------


def _topic_distributions(conn, episode_uri: str) -> dict:
    rows = _fetch_all(
        conn,
        """
        SELECT model, topic_id, weight FROM episode_topics
        WHERE episode_uri = %s
        """,
        (episode_uri,),
    )
    summaries = _fetch_all(
        conn, "SELECT model, topic_id, top_terms FROM topic_summary"
    )
    terms = {
        (row["model"], int(row["topic_id"])): row.get("top_terms") for row in summaries
    }
    stored: dict[str, dict[int, float]] = {"lda": {}, "nmf": {}}
    for row in rows:
        model = str(row["model"])
        if model in stored:
            stored[model][int(row["topic_id"])] = float(row["weight"])
    out: dict[str, dict] = {}
    for model, k in TOPIC_MODEL_K.items():
        distribution = []
        for topic_id in range(k):
            weight = stored[model].get(topic_id, 0.0)
            distribution.append(
                {
                    "topic_id": topic_id,
                    "label": _topic_label(model, topic_id),
                    "weight": weight,
                    "top_terms": terms.get((model, topic_id)),
                }
            )
        available = bool(stored[model])
        dominant = max(distribution, key=lambda item: item["weight"]) if available else None
        out[model] = {
            "k": k,
            "available": available,
            "distribution": distribution,
            "dominant": dominant,
        }
    return out


def _validate_top_k(value: int | str | None, default: int = 10, maximum: int = 50) -> int:
    try:
        number = int(value if value not in (None, "") else default)
    except (TypeError, ValueError) as exc:
        raise QueryParamError(f"top_k 应为 1–{maximum} 的整数：{value!r}") from exc
    if not 1 <= number <= maximum:
        raise QueryParamError(f"top_k 应为 1–{maximum} 的整数：{value!r}")
    return number


def _recommendability_reason(is_english: int, is_recommendable: int) -> str | None:
    if not is_english:
        return "not_english"
    if not is_recommendable:
        return "insufficient_text"
    return None


def _not_recommendable_message(reason: str) -> str:
    if reason == "not_english":
        return "该单集不是英文内容，未进入 59,183 条可推荐语料。"
    if reason == "insufficient_text":
        return "该单集清洗后可建模文本少于 8 个词，未进入 59,183 条可推荐语料。"
    return "该单集未进入 59,183 条可推荐语料，无法生成相似推荐。"


def _candidate_metadata(conn, uris: list[str]) -> dict[str, dict]:
    if not uris:
        return {}
    placeholders = ", ".join(["%s"] * len(uris))
    rows = _fetch_all(
        conn,
        f"""
        SELECT e.episode_uri, e.episode_name, e.show_uri, e.duration_ms,
               e.release_date, sh.show_name, sh.publisher
        FROM episodes e
        LEFT JOIN shows sh ON sh.show_uri = e.show_uri
        WHERE e.episode_uri IN ({placeholders})
        """,
        tuple(uris),
    )
    return {str(row["episode_uri"]): _serialize_row(row) for row in rows}


def _frozen_similar_items(
    conn, run_id: str, seed_id: str, scheme: str, top_k: int
) -> list[dict]:
    rows = _fetch_all(
        conn,
        """
        SELECT r.scheme, r.`rank` AS `rank`, r.score, r.candidate_uri,
               e.episode_name, e.show_uri, e.duration_ms, e.release_date,
               sh.show_name, sh.publisher,
               p.pair_id, p.scheme_mask, p.rel_student, p.rel_reviewer
        FROM recommendation_items r
        LEFT JOIN episodes e ON e.episode_uri = r.candidate_uri
        LEFT JOIN shows sh ON sh.show_uri = e.show_uri
        LEFT JOIN eval_pairs p
          ON p.run_id = r.run_id
         AND p.seed_id = r.seed_id
         AND p.candidate_uri = r.candidate_uri
        WHERE r.run_id = %s AND r.seed_id = %s AND r.scheme = %s
        ORDER BY r.`rank`
        LIMIT %s
        """,
        (run_id, seed_id, scheme, top_k),
    )
    items = []
    for row in rows:
        item = _serialize_row(row)
        item["rank"] = int(item["rank"])
        item["duration_min"] = _min_or_none(item.get("duration_ms"))
        items.append(item)
    return items


def _topic_summary_terms(conn) -> dict[tuple[str, int], list[str]]:
    rows = _fetch_all(conn, "SELECT model, topic_id, top_terms FROM topic_summary")
    out: dict[tuple[str, int], list[str]] = {}
    for row in rows:
        terms = [term.strip() for term in str(row.get("top_terms") or "").split(",") if term.strip()]
        out[(str(row["model"]), int(row["topic_id"]))] = terms
    return out


def _shared_topics(
    seed_topics: dict[str, dict[int, float]],
    candidate_topics: dict[str, dict[int, float]],
    term_lookup: dict[tuple[str, int], list[str]],
    top_n: int = 1,
) -> list[dict]:
    """同一模型内共享的正权重主题；按 min(seed, cand) 降序。"""
    out: list[dict] = []
    for model in ("lda", "nmf"):
        seed_weights = seed_topics.get(model, {})
        cand_weights = candidate_topics.get(model, {})
        shared = [
            (topic_id, min(seed_weights[topic_id], cand_weights[topic_id]))
            for topic_id in seed_weights
            if topic_id in cand_weights
            and seed_weights[topic_id] > 0
            and cand_weights[topic_id] > 0
            and len(term_lookup.get((model, topic_id), [])) > 0
        ]
        if not shared:
            continue
        shared.sort(key=lambda item: (-item[1], item[0]))
        for topic_id, strength in shared[:top_n]:
            out.append(
                {
                    "model": model,
                    "topic_id": topic_id,
                    "label": _topic_label(model, topic_id),
                    "top_terms": term_lookup.get((model, topic_id), [])[:3],
                    "strength": round(float(strength), 4),
                }
            )
        if out:
            break
    return out


def _attach_explanations(conn, service, seed_uri: str, items: list[dict]) -> bool:
    """给推荐条目加 explain 字段；失败时降级为空解释，不影响主结果。"""
    for item in items:
        item["explain"] = {"keywords": [], "topics": [], "summary": "未找到明显共同词或主题"}
    explain_fn = getattr(service, "explain_pair", None) or getattr(service, "shared_terms", None)
    if not items or explain_fn is None:
        return False
    try:
        term_lookup = _topic_summary_terms(conn)
        seed_topics = _episode_topic_map(conn, [seed_uri]).get(seed_uri, {})
        candidate_uris = [item["candidate_uri"] for item in items]
        candidate_topics = _episode_topic_map(conn, candidate_uris)
        any_explanation = False
        for item in items:
            keywords = explain_fn(seed_uri, item["candidate_uri"], 12)
            keywords = _clean_keywords(keywords)
            topics = _shared_topics(
                seed_topics, candidate_topics.get(item["candidate_uri"], {}), term_lookup
            )
            item["explain"] = {
                "keywords": keywords,
                "topics": topics,
                "summary": _explain_summary(keywords, topics),
            }
            any_explanation = any_explanation or bool(keywords or topics)
        return any_explanation
    except Exception:
        for item in items:
            item["explain"] = {"keywords": [], "topics": [], "summary": "未找到明显共同词或主题"}
        return False


def _episode_topic_map(conn, uris: list[str]) -> dict[str, dict[str, dict[int, float]]]:
    if not uris:
        return {}
    placeholders = ", ".join(["%s"] * len(uris))
    rows = _fetch_all(
        conn,
        f"""
        SELECT episode_uri, model, topic_id, weight FROM episode_topics
        WHERE episode_uri IN ({placeholders})
        """,
        tuple(uris),
    )
    out: dict[str, dict[str, dict[int, float]]] = {}
    for row in rows:
        uri = str(row["episode_uri"])
        model = str(row["model"])
        out.setdefault(uri, {}).setdefault(model, {})[int(row["topic_id"])] = float(row["weight"])
    return out


def _clean_keywords(keywords: list[dict]) -> list[dict]:
    """过滤单字符噪声与已知广告/模板词，最多保留 4 个；不改变排序。"""
    filtered = [
        item
        for item in keywords
        if len(str(item.get("term", ""))) >= 2
        and str(item.get("term", "")).lower() not in EXPLAIN_NOISE_TERMS
    ]
    return filtered[:4]


def _explain_summary(keywords: list[dict], topics: list[dict]) -> str:
    parts = []
    if keywords:
        parts.append("共同关键词 " + "、".join(item["term"] for item in keywords[:3]))
    if topics:
        parts.append("共同主题 " + "、".join(item["label"] for item in topics[:2]))
    return "；".join(parts) if parts else "未找到明显共同词或主题"


def get_episode_detail(conn, episode_uri: str) -> dict | None:
    if not episode_uri:
        raise QueryParamError("缺少 episode_uri")
    episode = _fetch_one(
        conn,
        """
        SELECT e.episode_uri, e.episode_name, e.show_uri, s.show_name, s.publisher,
               LEFT(e.description_clean, 6000) AS description,
               CHAR_LENGTH(e.description_clean) AS description_length,
               e.release_date, e.duration_ms, e.canonical_date, e.canonical_region,
               e.first_seen, e.last_seen, e.n_dates, e.n_regions, e.n_chart_rows,
               e.is_english, e.is_recommendable, e.text_tokens
        FROM episodes e
        LEFT JOIN shows s ON s.show_uri = e.show_uri
        WHERE e.episode_uri = %s
        """,
        (episode_uri,),
    )
    if episode is None:
        return None
    episode = _serialize_row(episode)
    episode["duration_min"] = _min_or_none(episode.get("duration_ms"))
    episode["description_truncated"] = int(episode.get("description_length") or 0) > 6000

    history = _fetch_one(
        conn,
        """
        SELECT episode_uri, observable_days, max_run, n_runs, n_markets,
               best_rank, mean_rank, first_seen, last_seen
        FROM episode_history WHERE episode_uri = %s
        """,
        (episode_uri,),
    )
    market_history = _fetch_all(
        conn,
        """
        SELECT episode_uri, region, observable_days, max_run, n_runs,
               best_rank, mean_rank, first_seen, last_seen
        FROM episode_market_history WHERE episode_uri = %s
        ORDER BY region
        """,
        (episode_uri,),
    )
    total_history = _fetch_one(
        conn,
        "SELECT COUNT(*) AS n FROM chart_entries WHERE episode_uri = %s",
        (episode_uri,),
    )
    total = int((total_history or {}).get("n") or 0)
    chart_rows = _fetch_all(
        conn,
        """
        SELECT chart_date, region, `rank` AS `rank`, rank_move
        FROM chart_entries WHERE episode_uri = %s
        ORDER BY chart_date, region
        LIMIT 2000
        """,
        (episode_uri,),
    )
    run_id = _resolve_run_id(conn)
    seed = _fetch_one(
        conn,
        """
        SELECT run_id, seed_id, episode_uri, rank_tier, region, best_rank,
               dominant_topic, rationale
        FROM eval_seeds WHERE run_id = %s AND episode_uri = %s
        """,
        (run_id, episode_uri),
    )
    recommendable = bool(int(episode.get("is_recommendable") or 0))
    english = bool(int(episode.get("is_english") or 0))
    reason = _recommendability_reason(int(english), int(recommendable))
    similar_endpoint = (
        f"/api/similar?episode_uri={quote(episode_uri, safe='')}" if recommendable else None
    )

    if seed is not None:
        seed = _serialize_row(seed)
        seed["dominant_topic_label"] = _topic_label("lda", int(seed["dominant_topic"]))
        seed["recommendation_endpoint"] = f"/api/recommend?seed_id={seed['seed_id']}"
        status = "frozen_seed"
        message = (
            "该单集是 10 个冻结种子之一；A/B/C 列表为冻结实验的 Top10 结果，"
            "人工评分只覆盖这些候选对。"
        )
    elif recommendable:
        status = "recommendable"
        message = (
            "该单集不是 10 个冻结种子之一；可按内容相似度生成演示 Top10，"
            "结果未参与人工评测。"
        )
    else:
        status = "not_recommendable"
        message = _not_recommendable_message(reason or "not_in_corpus")

    return {
        "episode": episode,
        "history": _serialize_row(history) if history else None,
        "market_history": [_serialize_row(row) for row in market_history],
        "topics": _topic_distributions(conn, episode_uri),
        "chart_history": {
            "items": [_serialize_row(row) for row in chart_rows],
            "total": total,
            "truncated": total > len(chart_rows),
        },
        "frozen_seed": seed,
        "recommendation_status": status,
        "recommendation_message": message,
        "recommendable": recommendable,
        "recommendability_reason": None if recommendable else reason,
        "similar_endpoint": similar_endpoint,
    }


def get_topics(conn, model: str | None = None) -> dict:
    selected = _validate_model(model)
    params: tuple = ()
    where = ""
    if selected:
        where = "WHERE model = %s"
        params = (selected,)
    rows = _fetch_all(
        conn,
        f"""
        SELECT model, k, topic_id, doc_share, mean_weight, top_terms,
               top_episode_1, top_episode_2, top_episode_3
        FROM topic_summary
        {where}
        ORDER BY model, topic_id
        """,
        params,
    )
    items = []
    for row in rows:
        item = _serialize_row(row)
        item["label"] = _topic_label(str(item["model"]), int(item["topic_id"]))
        item["top_episodes"] = [
            item.pop("top_episode_1"),
            item.pop("top_episode_2"),
            item.pop("top_episode_3"),
        ]
        items.append(item)
    return {"model": selected, "items": items}


def get_topic_detail(conn, model: str, topic_id: int) -> dict | None:
    selected = _validate_model(model)
    if selected is None:
        raise QueryParamError("缺少 model 参数")
    if topic_id < 0 or topic_id >= TOPIC_MODEL_K[selected]:
        raise QueryParamError(f"topic_id 超出范围：{topic_id}")
    summary = _fetch_one(
        conn,
        """
        SELECT model, k, topic_id, doc_share, mean_weight, top_terms,
               top_episode_1, top_episode_2, top_episode_3
        FROM topic_summary WHERE model = %s AND topic_id = %s
        """,
        (selected, topic_id),
    )
    if summary is None:
        return None
    terms = _fetch_all(
        conn,
        """
        SELECT `rank` AS `rank`, term, weight FROM topic_terms
        WHERE model = %s AND topic_id = %s
        ORDER BY `rank`
        """,
        (selected, topic_id),
    )
    total_weight = sum(float(row.get("weight") or 0.0) for row in terms) or 1.0
    term_items = [
        {
            "rank": row.get("rank"),
            "term": row.get("term"),
            "weight": row.get("weight"),
            "share_within_topic": float(row.get("weight") or 0.0) / total_weight,
        }
        for row in terms
    ]
    representatives = _fetch_all(
        conn,
        """
        SELECT `rank` AS `rank`, doc_id, episode_uri, episode_name, show_name, weight
        FROM topic_representatives
        WHERE model = %s AND topic_id = %s
        ORDER BY `rank`
        """,
        (selected, topic_id),
    )
    item = _serialize_row(summary)
    item["label"] = _topic_label(selected, topic_id)
    item["top_episodes"] = [
        item.pop("top_episode_1"),
        item.pop("top_episode_2"),
        item.pop("top_episode_3"),
    ]
    item["terms"] = term_items
    item["representatives"] = [_serialize_row(row) for row in representatives]
    item["share_note"] = "share_within_topic 为主题内按 20 个词权重重新计算的占比，不是 artifacts 的 weight_share。"
    return item


# ---------------------------------------------------------------------------
# 冻结种子、推荐与评测
# ---------------------------------------------------------------------------


def get_seeds(conn, run_id: str | None = None) -> dict:
    resolved = _resolve_run_id(conn, run_id)
    rows = _fetch_all(
        conn,
        """
        SELECT s.run_id, s.seed_id, s.episode_uri, s.rank_tier, s.region,
               s.best_rank, s.dominant_topic, s.rationale,
               e.episode_name, sh.show_name
        FROM eval_seeds s
        LEFT JOIN episodes e ON e.episode_uri = s.episode_uri
        LEFT JOIN shows sh ON sh.show_uri = e.show_uri
        WHERE s.run_id = %s
        ORDER BY s.seed_id
        """,
        (resolved,),
    )
    items = []
    for row in rows:
        item = _serialize_row(row)
        item["dominant_topic_label"] = _topic_label("lda", int(item["dominant_topic"]))
        item["recommendation_endpoint"] = f"/api/recommend?seed_id={item['seed_id']}"
        items.append(item)
    return {"run_id": resolved, "items": items}


def get_recommendations(
    conn, seed_id: str | None, scheme: str | None = None, run_id: str | None = None
) -> dict | None:
    seed = _validate_seed_id(seed_id)
    selected_scheme = _validate_scheme(scheme)
    resolved = _resolve_run_id(conn, run_id)
    seed_row = _fetch_one(
        conn,
        """
        SELECT s.run_id, s.seed_id, s.episode_uri, s.rank_tier, s.region,
               s.best_rank, s.dominant_topic, s.rationale,
               e.episode_name, sh.show_name
        FROM eval_seeds s
        LEFT JOIN episodes e ON e.episode_uri = s.episode_uri
        LEFT JOIN shows sh ON sh.show_uri = e.show_uri
        WHERE s.run_id = %s AND s.seed_id = %s
        """,
        (resolved, seed),
    )
    if seed_row is None:
        return None
    seed_row = _serialize_row(seed_row)
    seed_row["dominant_topic_label"] = _topic_label("lda", int(seed_row["dominant_topic"]))

    rows = _fetch_all(
        conn,
        """
        SELECT r.scheme, r.`rank` AS `rank`, r.score, r.candidate_uri,
               e.episode_name, e.duration_ms, sh.show_name,
               p.pair_id, p.scheme_mask, p.rel_student, p.rel_reviewer, p.note
        FROM recommendation_items r
        LEFT JOIN episodes e ON e.episode_uri = r.candidate_uri
        LEFT JOIN shows sh ON sh.show_uri = e.show_uri
        LEFT JOIN eval_pairs p
          ON p.run_id = r.run_id
         AND p.seed_id = r.seed_id
         AND p.candidate_uri = r.candidate_uri
        WHERE r.run_id = %s AND r.seed_id = %s
        ORDER BY r.scheme, r.`rank`
        """,
        (resolved, seed),
    )
    items: dict[str, list[dict]] = {scheme_name: [] for scheme_name in SCHEMES}
    for row in rows:
        item = _serialize_row(row)
        item["duration_min"] = _min_or_none(item.get("duration_ms"))
        items.setdefault(str(item["scheme"]), []).append(item)
    metrics = _pivot_metrics(
        _fetch_all(
            conn,
            """
            SELECT scheme, metric, value FROM eval_metrics
            WHERE run_id = %s AND metric IN ('p10_mean', 'ndcg_mean', 'diversity_mean')
            """,
            (resolved,),
        )
    )
    return {
        "run_id": resolved,
        "seed": seed_row,
        "schemes": list(SCHEMES),
        "selected_scheme": selected_scheme,
        "items": items,
        "evaluation": {
            scheme_name: {
                "p10": metrics.get(scheme_name, {}).get("p10_mean"),
                "ndcg": metrics.get(scheme_name, {}).get("ndcg_mean"),
                "diversity": metrics.get(scheme_name, {}).get("diversity_mean"),
            }
            for scheme_name in SCHEMES
        },
        "note": "仅 10 个冻结种子有 A/B/C 推荐结果；人工评分只覆盖抽样候选对。",
    }


def get_similar_episodes(
    conn,
    episode_uri: str | None,
    scheme: str | None = None,
    top_k: int | str | None = 10,
    service=None,
    run_id: str | None = None,
) -> dict | None:
    """任意可推荐单集的相似 Top10；种子走冻结结果，非种子现算。"""
    if not episode_uri:
        raise QueryParamError("缺少 episode_uri 参数")
    selected = _validate_scheme(scheme) or "A"
    limit = _validate_top_k(top_k)

    episode = _fetch_one(
        conn,
        """
        SELECT episode_uri, episode_name, show_uri, is_english, is_recommendable
        FROM episodes WHERE episode_uri = %s
        """,
        (episode_uri,),
    )
    if episode is None:
        return None

    resolved = _resolve_run_id(conn, run_id)
    base = {
        "episode_uri": episode_uri,
        "episode_name": episode.get("episode_name"),
        "scheme": selected,
        "scheme_label": SCHEME_LABELS[selected],
        "top_k": limit,
        "run_id": resolved,
        "available": False,
        "basis": None,
        "human_evaluated": False,
        "seed_id": None,
        "label": "",
        "message": "",
        "note": SIMILAR_NOTE,
        "explain_note": EXPLAIN_NOTE,
        "explain_available": False,
        "items": [],
    }

    seed = _fetch_one(
        conn,
        """
        SELECT run_id, seed_id, episode_uri FROM eval_seeds
        WHERE run_id = %s AND episode_uri = %s
        """,
        (resolved, episode_uri),
    )
    if seed is not None:
        items = _frozen_similar_items(conn, resolved, seed["seed_id"], selected, limit)
        if not items:
            base.update(
                {
                    "reason": "frozen_items_missing",
                    "label": "不提供相似推荐",
                    "message": "冻结实验中没有该种子在该方案下的记录。",
                }
            )
            return base
        base.update(
            {
                "available": True,
                "basis": "frozen_seed",
                "human_evaluated": True,
                "seed_id": seed["seed_id"],
                "label": "冻结种子推荐（参与人工评测）",
                "message": (
                    "该单集是 10 个冻结种子之一；列表为冻结实验的 Top10 结果，"
                    "不是现场重算。"
                ),
                "items": items,
            }
        )
        base["explain_available"] = _attach_explanations(conn, service, episode_uri, items)
        return base

    reason = _recommendability_reason(
        int(episode.get("is_english") or 0),
        int(episode.get("is_recommendable") or 0),
    )
    if reason is not None:
        base.update(
            {
                "reason": reason,
                "label": "不提供相似推荐",
                "message": _not_recommendable_message(reason),
            }
        )
        return base

    if service is None:
        raise RuntimeError("相似推荐服务未配置")
    result = service.similar(episode_uri, scheme=selected, top_k=limit)
    if result is None:
        base.update(
            {
                "reason": "not_in_corpus",
                "label": "不提供相似推荐",
                "message": (
                    "数据库标记为可推荐，但冻结语料中没有对应向量；"
                    "请检查 artifacts 与数据库是否来自同一 run_id。"
                ),
            }
        )
        return base
    if getattr(result, "zero_vector", False):
        base.update(
            {
                "reason": "no_vector",
                "label": "不提供相似推荐",
                "message": "该单集在所选方案的冻结矩阵中为零向量，无法计算余弦相似度。",
            }
        )
        return base

    candidates = list(getattr(result, "candidates", ()))
    if not candidates:
        base.update(
            {
                "reason": "no_candidates",
                "label": "不提供相似推荐",
                "message": "排除自身、同节目与重复标题后没有可用候选。",
            }
        )
        return base

    metadata = _candidate_metadata(conn, [candidate.episode_uri for candidate in candidates])
    items = []
    for rank, candidate in enumerate(candidates, 1):
        meta = metadata.get(candidate.episode_uri, {})
        items.append(
            {
                "rank": rank,
                "candidate_uri": candidate.episode_uri,
                "episode_name": meta.get("episode_name"),
                "show_uri": meta.get("show_uri"),
                "show_name": meta.get("show_name"),
                "publisher": meta.get("publisher"),
                "release_date": meta.get("release_date"),
                "duration_ms": meta.get("duration_ms"),
                "duration_min": _min_or_none(meta.get("duration_ms")),
                "score": float(candidate.score),
                "rel_student": None,
                "rel_reviewer": None,
            }
        )
    base.update(
        {
            "available": True,
            "basis": "computed_demo",
            "human_evaluated": False,
            "seed_id": None,
            "label": "演示推荐，未参与人工评测",
            "message": (
                "演示推荐（未参与人工评测）：基于冻结内容表示现算 Top10；"
                "该单集不是冻结种子。"
            ),
            "items": items,
        }
    )
    base["explain_available"] = _attach_explanations(conn, service, episode_uri, items)
    return base


def get_evaluation(conn, run_id: str | None = None) -> dict:
    resolved = _resolve_run_id(conn, run_id)
    run = _fetch_one(conn, "SELECT * FROM eval_runs WHERE run_id = %s", (resolved,))
    if run is None:
        return {
            "found": False,
            "run_id": resolved,
            "message": "未找到评测数据；请先运行 scripts/load_stage5.py。",
        }
    metric_rows = _fetch_all(
        conn,
        "SELECT scheme, metric, k, value FROM eval_metrics WHERE run_id = %s",
        (resolved,),
    )
    by_scheme: dict[str, dict[str, Any]] = {scheme: {} for scheme in SCHEMES}
    for row in metric_rows:
        by_scheme.setdefault(str(row["scheme"]), {})[str(row["metric"])] = row["value"]

    schemes = {}
    for scheme_name in SCHEMES:
        values = by_scheme.get(scheme_name, {})
        schemes[scheme_name] = {
            "counts": {
                "0": int(values.get("rel_0") or 0),
                "1": int(values.get("rel_1") or 0),
                "2": int(values.get("rel_2") or 0),
            },
            "p10_mean": values.get("p10_mean"),
            "ndcg_mean": values.get("ndcg_mean"),
            "ndcg_missing": values.get("ndcg_missing"),
            "diversity_mean": values.get("diversity_mean"),
            "coverage": values.get("coverage"),
            "n_seeds": values.get("n_seeds"),
        }

    per_seed = [
        _serialize_row(row)
        for row in _fetch_all(
            conn,
            """
            SELECT scheme, seed_id, n_scored, p10, ndcg, diversity,
                   rel_0, rel_1, rel_2
            FROM eval_per_seed WHERE run_id = %s
            ORDER BY scheme, seed_id
            """,
            (resolved,),
        )
    ]
    agreement = _fetch_one(
        conn,
        "SELECT n_overlap, exact_rate, kappa FROM eval_agreement WHERE run_id = %s",
        (resolved,),
    )
    stability_rows = _fetch_all(
        conn,
        """
        SELECT round_id, scheme, p10, ndcg, rel_0, rel_1, rel_2
        FROM eval_stability WHERE run_id = %s
        ORDER BY round_id, scheme
        """,
        (resolved,),
    )
    stability: dict[str, dict[str, Any]] = {}
    for row in stability_rows:
        stability.setdefault(str(row["round_id"]), {})[str(row["scheme"])] = {
            "p10": row.get("p10"),
            "ndcg": row.get("ndcg"),
            "counts": {
                "0": int(row.get("rel_0") or 0),
                "1": int(row.get("rel_1") or 0),
                "2": int(row.get("rel_2") or 0),
            },
        }

    reviewer_rows = _fetch_all(
        conn,
        "SELECT scheme, metric, value FROM eval_metrics_reviewer WHERE run_id = %s",
        (resolved,),
    )
    reviewer = _pivot_metrics(reviewer_rows)
    reviewer_only = {
        scheme_name: {
            "p10_mean": reviewer.get(scheme_name, {}).get("p10_mean"),
            "ndcg_mean": reviewer.get(scheme_name, {}).get("ndcg_mean"),
            "diversity_mean": reviewer.get(scheme_name, {}).get("diversity_mean"),
        }
        for scheme_name in SCHEMES
    }
    return {
        "found": True,
        "run_id": resolved,
        "meta": {
            "created_at": _iso(run.get("created_at")),
            "random_state": run.get("random_state"),
            "n_pool": run.get("n_pool"),
            "n_seeds": run.get("n_seeds"),
            "n_pairs": run.get("n_pairs"),
            "primary_source": run.get("primary_source"),
            "reviewer_source": run.get("reviewer_source"),
        },
        "schemes": schemes,
        "per_seed": per_seed,
        "agreement": _serialize_row(agreement) if agreement else None,
        "stability": stability,
        "reviewer_only": {
            "note": "仅敏感性分析，不作为主结果。",
            "schemes": reviewer_only,
        },
    }


def get_health(conn) -> dict:
    version = _fetch_one(conn, "SELECT VERSION() AS version") or {}
    counts = _fetch_one(
        conn,
        """
        SELECT
            (SELECT COUNT(*) FROM episodes) AS episodes,
            (SELECT COUNT(*) FROM chart_entries) AS chart_rows,
            (SELECT COUNT(*) FROM eval_seeds) AS eval_seeds
        """,
    ) or {}
    meta = get_dataset_meta(conn)
    return {
        "status": "ok",
        "db": True,
        "mysql_version": version.get("version"),
        "run_id": meta.get("run_id"),
        "counts": counts,
    }
