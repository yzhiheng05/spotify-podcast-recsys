"""阶段 5：把已冻结的 artifacts 幂等装载进 MySQL。

本模块只读 artifacts，不新建 run_id、不覆盖旧产物。
纯函数部分（哈希校验、eval pair 映射、主题行迭代等）与数据库写入分开，
便于离线测试。
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from .config import (
    EXPECTED_BASE_COUNTS,
    EXPECTED_ENGLISH_EPISODES,
    EXPECTED_RECOMMENDABLE_DOCS,
    PROJECT_ROOT,
    SCHEMES,
    STAGE1_RUN_ID,
    STAGE3_RUN_ID,
    TOPIC_MODEL_K,
)

LOADER_VERSION = "stage5-loader-1"

# 装载前必须核对的行数（冻结产物）
EXPECTED_ROWS = {
    "seeds": 10,
    "top10_each": 100,
    "pair_map": 297,
    "student_review": 297,
    "reviewer_review": 297,
    "topic_terms": 700,
    "topic_summary": 35,
    "topic_representatives": 105,
    "overlap_summary": 15,
    "concentration_by_market": 6,
    "concentration_by_date": 1560,
    "top_shows_by_market": 120,
    "episode_market_history": 111232,
    "episode_history": 62270,
    "duration_by_market": 6,
    "rank_move_by_market": 6,
    "doc_ids": 59183,
}


class LoadValidationError(RuntimeError):
    """装载前的口径校验失败。"""


# ---------------------------------------------------------------------------
# 基础读取与哈希
# ---------------------------------------------------------------------------


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def read_json(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _int(value: str | int | None) -> int | None:
    if value is None or value == "":
        return None
    return int(float(value))


def _float(value: str | float | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _date(value: str | None) -> str | None:
    return value or None


def _chunks(rows: Iterable[tuple], size: int) -> Iterator[list[tuple]]:
    batch: list[tuple] = []
    for row in rows:
        batch.append(row)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


# ---------------------------------------------------------------------------
# 纯函数：解析与映射（离线可测）
# ---------------------------------------------------------------------------


def parse_dominant_topic(value: str) -> int:
    """把 ``LDA-T10`` 解析成 10；只接受 LDA 主题。"""
    text = (value or "").strip()
    if not text.startswith("LDA-T"):
        raise LoadValidationError(f"无法解析主导主题：{value!r}")
    suffix = text[len("LDA-T") :]
    if not suffix.isdigit():
        raise LoadValidationError(f"无法解析主导主题：{value!r}")
    topic_id = int(suffix)
    if not 0 <= topic_id < TOPIC_MODEL_K["lda"]:
        raise LoadValidationError(f"主导主题越界：{value!r}")
    return topic_id


def build_scheme_masks(
    top10_by_scheme: dict[str, list[dict[str, str]]],
) -> dict[tuple[str, str], str]:
    """由 A/B/C Top10 构建 ``(seed_id, candidate_uri) -> scheme_mask``。

    scheme_mask 按字母排序，例如 ``A``、``AB``、``ABC``。
    """
    marks: dict[tuple[str, str], set[str]] = {}
    for scheme in SCHEMES:
        for row in top10_by_scheme.get(scheme, []):
            key = (row["seed_id"], row["candidate_uri"])
            marks.setdefault(key, set()).add(scheme)
    return {key: "".join(sorted(value)) for key, value in marks.items()}


def build_eval_pairs(
    pair_map_rows: list[dict[str, str]],
    doc_ids: list[str],
    scheme_masks: dict[tuple[str, str], str],
    student_rows: list[dict[str, str]],
    reviewer_rows: list[dict[str, str]],
) -> list[dict]:
    """把 pair_map + 两份 canonical 评分合并成 eval_pairs 行。

    ``pair_map.candidate_id`` 是 doc_ids 的位置下标，不是 Top10 名次。
    """
    student = {row["pair_id"]: row for row in student_rows}
    reviewer = {row["pair_id"]: row for row in reviewer_rows}
    pair_ids = [row["pair_id"] for row in pair_map_rows]

    if len(pair_ids) != len(set(pair_ids)):
        raise LoadValidationError("pair_map 存在重复 pair_id")
    if set(pair_ids) != set(student):
        missing = sorted(set(pair_ids) - set(student))
        extra = sorted(set(student) - set(pair_ids))
        raise LoadValidationError(f"学生评分 pair_id 不一致：缺失 {missing[:5]}，多出 {extra[:5]}")
    if set(pair_ids) != set(reviewer):
        missing = sorted(set(pair_ids) - set(reviewer))
        extra = sorted(set(reviewer) - set(pair_ids))
        raise LoadValidationError(f"复核评分 pair_id 不一致：缺失 {missing[:5]}，多出 {extra[:5]}")

    out: list[dict] = []
    for row in pair_map_rows:
        pair_id = row["pair_id"]
        seed_id = row["seed_id"]
        candidate_id = int(row["candidate_id"])
        if not 0 <= candidate_id < len(doc_ids):
            raise LoadValidationError(f"pair {pair_id} 的 candidate_id 越界：{candidate_id}")
        candidate_uri = doc_ids[candidate_id]
        mask = scheme_masks.get((seed_id, candidate_uri))
        if not mask:
            raise LoadValidationError(
                f"pair {pair_id} 的候选不在 A/B/C Top10 中：{candidate_uri}"
            )
        rel_student = int(student[pair_id]["rel"])
        rel_reviewer = int(reviewer[pair_id]["rel"])
        if rel_student not in (0, 1, 2) or rel_reviewer not in (0, 1, 2):
            raise LoadValidationError(f"pair {pair_id} 的评分不在 0/1/2：{rel_student}/{rel_reviewer}")
        out.append(
            {
                "pair_id": pair_id,
                "seed_id": seed_id,
                "candidate_uri": candidate_uri,
                "scheme_mask": mask,
                "rel_student": rel_student,
                "rel_reviewer": rel_reviewer,
                "note": student[pair_id].get("note") or None,
            }
        )
    return out


def build_seed_rows(seed_rows: list[dict[str, str]], run_id: str) -> list[tuple]:
    out = []
    for row in seed_rows:
        out.append(
            (
                run_id,
                row["seed_id"],
                row["episode_uri"],
                row.get("rank_tier") or None,
                row.get("market") or None,
                _int(row.get("best_rank")),
                parse_dominant_topic(row.get("dominant_topic", "")),
                row.get("rationale") or None,
            )
        )
    return out


def build_recommendation_rows(
    top10_by_scheme: dict[str, list[dict[str, str]]], run_id: str
) -> list[tuple]:
    out = []
    for scheme in SCHEMES:
        for row in top10_by_scheme.get(scheme, []):
            out.append(
                (
                    run_id,
                    scheme,
                    row["seed_id"],
                    int(row["rank"]),
                    row["candidate_uri"],
                    _float(row.get("score")),
                )
            )
    out.sort(key=lambda r: (r[1], r[2], r[3]))
    return out


def build_eval_metric_rows(metrics: dict, run_id: str) -> list[tuple]:
    """正式汇总指标 -> eval_metrics 行。"""
    out: list[tuple] = []
    for scheme in SCHEMES:
        item = metrics["metrics"][scheme]
        counts = item.get("counts", {})
        out.extend(
            [
                (run_id, scheme, "n_seeds", 10, float(item["n_seeds"])),
                (run_id, scheme, "p10_mean", 10, _float(item.get("p10_mean"))),
                (run_id, scheme, "ndcg_mean", 10, _float(item.get("ndcg_mean"))),
                (run_id, scheme, "ndcg_missing", 10, _float(item.get("ndcg_missing"))),
                (run_id, scheme, "diversity_mean", 10, _float(item.get("diversity_mean"))),
                (run_id, scheme, "rel_0", 10, _float(counts.get("0"))),
                (run_id, scheme, "rel_1", 10, _float(counts.get("1"))),
                (run_id, scheme, "rel_2", 10, _float(counts.get("2"))),
                (run_id, scheme, "coverage", 0, _float(metrics.get("coverage", {}).get(scheme))),
            ]
        )
    return out


def build_eval_per_seed_rows(metrics: dict, run_id: str) -> list[tuple]:
    return [
        (
            run_id,
            row["scheme"],
            row["seed_id"],
            _int(row.get("n_scored")),
            _float(row.get("p10")),
            _float(row.get("ndcg")),
            _float(row.get("diversity")),
            _int(row.get("rel_0")),
            _int(row.get("rel_1")),
            _int(row.get("rel_2")),
        )
        for row in metrics.get("per_seed", [])
    ]


def build_eval_stability_rows(stability: dict, run_id: str) -> list[tuple]:
    out = []
    for round_id, schemes in stability.get("rounds", {}).items():
        for scheme in SCHEMES:
            if scheme not in schemes:
                continue
            item = schemes[scheme]
            counts = item.get("counts", {})
            out.append(
                (
                    run_id,
                    round_id,
                    scheme,
                    _float(item.get("p10")),
                    _float(item.get("ndcg")),
                    _int(counts.get("0")),
                    _int(counts.get("1")),
                    _int(counts.get("2")),
                )
            )
    return out


def iter_episode_topic_rows(
    matrix: np.ndarray,
    doc_ids: list[str],
    *,
    mode: str = "nonzero",
) -> Iterator[tuple[str, int, str, int, float]]:
    """把 ``episode_topics.npy`` 展开为长表行。

    列 0–14 为 LDA（K=15），15–34 为 NMF（K=20）。
    ``mode="nonzero"`` 只产出正权重，零权重由查询层按 K 补回。
    """
    if mode not in {"nonzero", "full"}:
        raise LoadValidationError(f"未知 episode_topics 模式：{mode}")
    n_rows, n_cols = matrix.shape
    if len(doc_ids) != n_rows:
        raise LoadValidationError(f"doc_ids 与矩阵行数不一致：{len(doc_ids)} vs {n_rows}")
    expected_cols = sum(TOPIC_MODEL_K.values())
    if n_cols != expected_cols:
        raise LoadValidationError(f"主题矩阵列数应为 {expected_cols}，实际 {n_cols}")

    if mode == "nonzero":
        rows, cols = np.nonzero(matrix)
        for row, col in zip(rows.tolist(), cols.tolist()):
            model, k, topic_id = _topic_column(col)
            yield (model, k, doc_ids[row], topic_id, float(matrix[row, col]))
        return

    for row in range(n_rows):
        for col in range(n_cols):
            model, k, topic_id = _topic_column(col)
            yield (model, k, doc_ids[row], topic_id, float(matrix[row, col]))


def _topic_column(col: int) -> tuple[str, int, int]:
    if col < TOPIC_MODEL_K["lda"]:
        return ("lda", TOPIC_MODEL_K["lda"], col)
    return ("nmf", TOPIC_MODEL_K["nmf"], col - TOPIC_MODEL_K["lda"])


# ---------------------------------------------------------------------------
# 装载前校验
# ---------------------------------------------------------------------------


def validate_artifacts(
    artifacts_dir: str | Path,
    run_id: str = STAGE3_RUN_ID,
    stage1_run_id: str = STAGE1_RUN_ID,
) -> dict:
    artifacts = Path(artifacts_dir)
    stage3 = artifacts / run_id
    stage1 = artifacts / stage1_run_id
    if not stage3.is_dir():
        raise LoadValidationError(f"阶段 3 产物不存在：{stage3}")
    if not stage1.is_dir():
        raise LoadValidationError(f"阶段 1 产物不存在：{stage1}")

    stats = read_json(stage3 / "corpus" / "stats.json")
    freeze = read_json(stage3 / "recommend" / "freeze.json")
    metrics = read_json(stage3 / "eval" / "metrics.json")
    reviewer_metrics = read_json(stage3 / "eval" / "metrics_reviewer_only.json")
    stability = read_json(stage3 / "eval" / "scoring_stability.json")
    analysis = read_json(stage1 / "analysis" / "analysis_summary.json")

    for name, obj, expected in [
        ("corpus/stats.json", stats, run_id),
        ("recommend/freeze.json", freeze, run_id),
        ("eval/metrics.json", metrics, run_id),
        ("metrics_reviewer_only.json", reviewer_metrics, run_id),
        ("analysis_summary.json", analysis, stage1_run_id),
    ]:
        if obj.get("run_id") != expected:
            raise LoadValidationError(
                f"{name} 的 run_id 为 {obj.get('run_id')!r}，期望 {expected!r}"
            )

    seeds_path = stage3 / "recommend" / "seeds.csv"
    top10_paths = {s: stage3 / "recommend" / f"{s}_top10.csv" for s in SCHEMES}
    student_path = stage3 / "eval" / "review_round2_student.csv"
    reviewer_path = stage3 / "eval" / "review_round2_reviewer.csv"
    pair_map_path = stage3 / "eval" / "pair_map.csv"

    seeds = read_csv(seeds_path)
    top10 = {s: read_csv(path) for s, path in top10_paths.items()}
    pair_map = read_csv(pair_map_path)
    student = read_csv(student_path)
    reviewer = read_csv(reviewer_path)
    doc_ids = read_json(stage3 / "corpus" / "doc_ids.json")
    topic_terms = read_csv(stage3 / "models" / "topic_terms.csv")
    topic_summary = read_csv(stage3 / "models" / "topic_summary.csv")
    representatives = read_csv(stage3 / "models" / "topic_representatives.csv")

    overlap = read_csv(stage1 / "analysis" / "overlap_summary.csv")
    concentration = read_csv(stage1 / "analysis" / "concentration_by_market.csv")
    concentration_daily = read_csv(stage1 / "analysis" / "concentration_by_date.csv")
    top_shows = read_csv(stage1 / "analysis" / "top_shows_by_market.csv")
    episode_market_history = read_csv(stage1 / "analysis" / "episode_market_history.csv")
    episode_history = read_csv(stage1 / "analysis" / "episode_history.csv")
    duration_by_market = read_csv(stage1 / "analysis" / "duration_by_market.csv")
    rank_move_by_market = read_csv(stage1 / "analysis" / "rank_move_by_market.csv")
    duration_summary = read_json(stage1 / "analysis" / "duration_summary.json")

    checks = {
        "seeds": len(seeds),
        "pair_map": len(pair_map),
        "student_review": len(student),
        "reviewer_review": len(reviewer),
        "topic_terms": len(topic_terms),
        "topic_summary": len(topic_summary),
        "topic_representatives": len(representatives),
        "overlap_summary": len(overlap),
        "concentration_by_market": len(concentration),
        "concentration_by_date": len(concentration_daily),
        "top_shows_by_market": len(top_shows),
        "episode_market_history": len(episode_market_history),
        "episode_history": len(episode_history),
        "duration_by_market": len(duration_by_market),
        "rank_move_by_market": len(rank_move_by_market),
        "doc_ids": len(doc_ids),
    }
    for key, expected in EXPECTED_ROWS.items():
        if key in checks and checks[key] != expected:
            raise LoadValidationError(f"{key} 行数应为 {expected}，实际 {checks[key]}")
    for scheme, rows in top10.items():
        if len(rows) != EXPECTED_ROWS["top10_each"]:
            raise LoadValidationError(
                f"{scheme}_top10 行数应为 {EXPECTED_ROWS['top10_each']}，实际 {len(rows)}"
            )

    if stats.get("actual_docs") != EXPECTED_ROWS["doc_ids"]:
        raise LoadValidationError(f"语料文档数异常：{stats.get('actual_docs')}")

    # 哈希校验：确保读的是冻结版本，而不是事故后覆盖的文件
    expected_hashes = {
        "seeds": freeze["seeds"]["seeds_sha256"],
        "A_top10": freeze["outputs"]["A_top10_sha256"],
        "B_top10": freeze["outputs"]["B_top10_sha256"],
        "C_top10": freeze["outputs"]["C_top10_sha256"],
    }
    actual_hashes = {
        "seeds": sha256_file(seeds_path),
        "A_top10": sha256_file(top10_paths["A"]),
        "B_top10": sha256_file(top10_paths["B"]),
        "C_top10": sha256_file(top10_paths["C"]),
    }
    for key, expected in expected_hashes.items():
        if actual_hashes[key] != expected:
            raise LoadValidationError(f"{key} 哈希与 freeze.json 不一致")

    if metrics.get("inputs", {}).get("seeds_sha256") != expected_hashes["seeds"]:
        raise LoadValidationError("metrics.json 的 seeds_sha256 与 seeds.csv 不一致")
    if metrics.get("inputs", {}).get("scores_sha256") != sha256_file(student_path):
        raise LoadValidationError("metrics.json 的 scores_sha256 与 review_round2_student.csv 不一致")
    if reviewer_metrics.get("inputs", {}).get("scores_sha256") != sha256_file(reviewer_path):
        raise LoadValidationError(
            "metrics_reviewer_only.json 的 scores_sha256 与 review_round2_reviewer.csv 不一致"
        )

    matrix = np.load(stage3 / "models" / "episode_topics.npy", mmap_mode="r")
    if matrix.shape != (EXPECTED_ROWS["doc_ids"], sum(TOPIC_MODEL_K.values())):
        raise LoadValidationError(f"episode_topics.npy 形状异常：{matrix.shape}")

    return {
        "run_id": run_id,
        "stage1_run_id": stage1_run_id,
        "stats": stats,
        "freeze": freeze,
        "metrics": metrics,
        "reviewer_metrics": reviewer_metrics,
        "stability": stability,
        "analysis": analysis,
        "seeds": seeds,
        "top10": top10,
        "pair_map": pair_map,
        "student": student,
        "reviewer": reviewer,
        "doc_ids": doc_ids,
        "topic_terms": topic_terms,
        "topic_summary": topic_summary,
        "representatives": representatives,
        "overlap": overlap,
        "concentration": concentration,
        "concentration_daily": concentration_daily,
        "top_shows": top_shows,
        "episode_market_history": episode_market_history,
        "episode_history": episode_history,
        "duration_by_market": duration_by_market,
        "rank_move_by_market": rank_move_by_market,
        "duration_summary": duration_summary,
        "matrix": matrix,
        "hashes": {
            **actual_hashes,
            "corpus_parquet": freeze["inputs"]["corpus_parquet_sha256"],
            "doc_ids": freeze["inputs"]["doc_ids_json_sha256"],
            "metrics": sha256_file(stage3 / "eval" / "metrics.json"),
            "student_review": sha256_file(student_path),
            "reviewer_review": sha256_file(reviewer_path),
            "pair_map": sha256_file(pair_map_path),
        },
    }


def validate_base_counts(conn) -> dict:
    """基础表必须是冻结状态，否则拒绝写入。"""
    from .db import table_counts

    counts = table_counts(conn, list(EXPECTED_BASE_COUNTS))
    for table, expected in EXPECTED_BASE_COUNTS.items():
        if counts.get(table) != expected:
            raise LoadValidationError(f"基础表 {table} 应有 {expected} 行，实际 {counts.get(table)}")
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM episodes WHERE is_english = 1")
        english = int(cur.fetchone()[0])
        cur.execute("SELECT COUNT(*) FROM episodes WHERE is_recommendable = 1")
        recommendable = int(cur.fetchone()[0])
    if english != EXPECTED_ENGLISH_EPISODES:
        raise LoadValidationError(f"英文单集应为 {EXPECTED_ENGLISH_EPISODES}，实际 {english}")
    if recommendable != EXPECTED_RECOMMENDABLE_DOCS:
        raise LoadValidationError(
            f"可推荐单集应为 {EXPECTED_RECOMMENDABLE_DOCS}，实际 {recommendable}"
        )
    return {"counts": counts, "english": english, "recommendable": recommendable}


# ---------------------------------------------------------------------------
# 行构建
# ---------------------------------------------------------------------------


def build_market_overlap_rows(rows: list[dict[str, str]]) -> list[tuple]:
    return [
        (
            r["region_a"],
            r["region_b"],
            _int(r["n_dates"]),
            _float(r.get("mean_intersection")),
            _float(r.get("mean_jaccard")),
            _float(r.get("median_jaccard")),
            _float(r.get("std_jaccard")),
            _float(r.get("min_jaccard")),
            _float(r.get("max_jaccard")),
        )
        for r in rows
    ]


def build_market_concentration_rows(
    rows: list[dict[str, str]], analysis: dict
) -> list[tuple]:
    full_hhi = analysis.get("concentration", {}).get("full_window_hhi", {})
    full_cr10 = analysis.get("concentration", {}).get("full_window_cr10", {})
    out = []
    for r in rows:
        region = r["region"]
        out.append(
            (
                region,
                _int(r["n_dates"]),
                _float(r.get("mean_hhi")),
                _float(r.get("median_hhi")),
                _float(r.get("min_hhi")),
                _float(r.get("max_hhi")),
                _float(r.get("mean_cr10")),
                _float(r.get("mean_top1_share")),
                _float(r.get("mean_n_shows")),
                _float(full_hhi.get(region)),
                _float(full_cr10.get(region)),
            )
        )
    return out


def build_market_concentration_daily_rows(rows: list[dict[str, str]]) -> list[tuple]:
    return [
        (
            r["chart_date"],
            r["region"],
            _float(r.get("hhi")),
            _float(r.get("top1_share")),
            _int(r.get("n_shows")),
            _float(r.get("cr10")),
        )
        for r in rows
    ]


def build_market_top_shows_rows(rows: list[dict[str, str]]) -> list[tuple]:
    return [
        (
            r["region"],
            r["show_uri"],
            _int(r["chart_rows"]),
            _float(r.get("share_pct")),
            r.get("show_name") or None,
        )
        for r in rows
    ]


def build_market_duration_rows(rows: list[dict[str, str]]) -> list[tuple]:
    keys = (
        "chart_rows",
        "valid_rows",
        "mean_min",
        "median_min",
        "p05_min",
        "p25_min",
        "p75_min",
        "p95_min",
        "p99_min",
        "max_min",
    )
    out = []
    for r in rows:
        out.append((r["region"], *[_float(r.get(k)) for k in keys]))
    return out


def build_duration_summary_rows(summary: dict) -> list[tuple]:
    out = []
    for scope in ("chart_rows", "unique_episodes"):
        item = summary.get(scope, {})
        out.append(
            (
                scope,
                _int(item.get("n")),
                _float(item.get("mean")),
                _float(item.get("median")),
                _float(item.get("p90")),
                _float(item.get("p95")),
                _float(item.get("p99")),
                _float(item.get("max")),
                _float(item.get("min")),
                _float(item.get("mean_min")),
                _float(item.get("median_min")),
            )
        )
    return out


def build_market_rank_move_rows(rows: list[dict[str, str]]) -> list[tuple]:
    return [
        (
            r["region"],
            _int(r.get("DOWN")),
            _int(r.get("NEW")),
            _int(r.get("UNCHANGED")),
            _int(r.get("UNKNOWN_GAP")),
            _int(r.get("UP")),
        )
        for r in rows
    ]


def build_episode_history_rows(rows: list[dict[str, str]]) -> list[tuple]:
    return [
        (
            r["episode_uri"],
            _int(r.get("observable_days")),
            _int(r.get("max_run")),
            _int(r.get("n_runs")),
            _int(r.get("n_markets")),
            _int(r.get("best_rank")),
            _float(r.get("mean_rank")),
            _date(r.get("first_seen")),
            _date(r.get("last_seen")),
        )
        for r in rows
    ]


def build_episode_market_history_rows(rows: list[dict[str, str]]) -> list[tuple]:
    return [
        (
            r["episode_uri"],
            r["region"],
            _int(r.get("observable_days")),
            _int(r.get("max_run")),
            _int(r.get("n_runs")),
            _int(r.get("best_rank")),
            _float(r.get("mean_rank")),
            _date(r.get("first_seen")),
            _date(r.get("last_seen")),
        )
        for r in rows
    ]


def build_topic_term_rows(rows: list[dict[str, str]]) -> list[tuple]:
    return [
        (
            r["model"],
            _int(r["k"]),
            _int(r["topic_id"]),
            _int(r["rank"]),
            r["term"],
            _float(r["weight"]),
        )
        for r in rows
    ]


def build_topic_summary_rows(rows: list[dict[str, str]]) -> list[tuple]:
    return [
        (
            r["model"],
            _int(r["k"]),
            _int(r["topic_id"]),
            _float(r.get("doc_share")),
            _float(r.get("mean_weight")),
            r.get("top_terms") or None,
            r.get("top_episode_1") or None,
            r.get("top_episode_2") or None,
            r.get("top_episode_3") or None,
        )
        for r in rows
    ]


def build_topic_representative_rows(rows: list[dict[str, str]]) -> list[tuple]:
    return [
        (
            r["model"],
            TOPIC_MODEL_K[r["model"]],
            _int(r["topic_id"]),
            _int(r["rank"]),
            _int(r["doc_id"]),
            r["episode_uri"],
            r.get("episode_name") or None,
            r.get("show_name") or None,
            _float(r.get("weight")),
        )
        for r in rows
    ]


# ---------------------------------------------------------------------------
# 数据库写入
# ---------------------------------------------------------------------------

TRUNCATE_TABLES = (
    "market_overlap",
    "market_concentration",
    "market_concentration_daily",
    "market_top_shows",
    "market_duration",
    "duration_summary",
    "market_rank_move",
    "episode_history",
    "episode_market_history",
    "topic_terms",
    "topic_summary",
    "topic_representatives",
)

RUN_SCOPED_TABLES = (
    "recommendation_items",
    "eval_seeds",
    "eval_pairs",
    "eval_metrics",
    "eval_per_seed",
    "eval_agreement",
    "eval_stability",
    "eval_metrics_reviewer",
)

INSERT_SQL = {
    "market_overlap": """
        INSERT INTO market_overlap
            (region_a, region_b, n_dates, mean_intersection, mean_jaccard,
             median_jaccard, std_jaccard, min_jaccard, max_jaccard)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
    """,
    "market_concentration": """
        INSERT INTO market_concentration
            (region, n_dates, mean_hhi, median_hhi, min_hhi, max_hhi,
             mean_cr10, mean_top1_share, mean_n_shows,
             full_window_hhi, full_window_cr10)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """,
    "market_concentration_daily": """
        INSERT INTO market_concentration_daily
            (chart_date, region, hhi, top1_share, n_shows, cr10)
        VALUES (%s, %s, %s, %s, %s, %s)
    """,
    "market_top_shows": """
        INSERT INTO market_top_shows (region, show_uri, chart_rows, share_pct, show_name)
        VALUES (%s, %s, %s, %s, %s)
    """,
    "market_duration": """
        INSERT INTO market_duration
            (region, chart_rows, valid_rows, mean_min, median_min,
             p05_min, p25_min, p75_min, p95_min, p99_min, max_min)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """,
    "duration_summary": """
        INSERT INTO duration_summary
            (scope, n, mean, median, p90, p95, p99, max, min, mean_min, median_min)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """,
    "market_rank_move": """
        INSERT INTO market_rank_move
            (region, `DOWN`, `NEW`, `UNCHANGED`, `UNKNOWN_GAP`, `UP`)
        VALUES (%s, %s, %s, %s, %s, %s)
    """,
    "episode_history": """
        INSERT INTO episode_history
            (episode_uri, observable_days, max_run, n_runs, n_markets,
             best_rank, mean_rank, first_seen, last_seen)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
    """,
    "episode_market_history": """
        INSERT INTO episode_market_history
            (episode_uri, region, observable_days, max_run, n_runs,
             best_rank, mean_rank, first_seen, last_seen)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
    """,
    "topic_terms": """
        INSERT INTO topic_terms (model, k, topic_id, `rank`, term, weight)
        VALUES (%s, %s, %s, %s, %s, %s)
    """,
    "topic_summary": """
        INSERT INTO topic_summary
            (model, k, topic_id, doc_share, mean_weight, top_terms,
             top_episode_1, top_episode_2, top_episode_3)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
    """,
    "topic_representatives": """
        INSERT INTO topic_representatives
            (model, k, topic_id, `rank`, doc_id, episode_uri,
             episode_name, show_name, weight)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
    """,
    "recommendation_items": """
        INSERT INTO recommendation_items
            (run_id, scheme, seed_id, `rank`, candidate_uri, score)
        VALUES (%s, %s, %s, %s, %s, %s)
    """,
    "eval_seeds": """
        INSERT INTO eval_seeds
            (run_id, seed_id, episode_uri, rank_tier, region,
             best_rank, dominant_topic, rationale)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
    """,
    "eval_pairs": """
        INSERT INTO eval_pairs
            (run_id, pair_id, seed_id, candidate_uri, scheme_mask,
             rel_student, rel_reviewer, note)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
    """,
    "eval_metrics": """
        INSERT INTO eval_metrics (run_id, scheme, metric, k, value)
        VALUES (%s, %s, %s, %s, %s)
    """,
    "eval_per_seed": """
        INSERT INTO eval_per_seed
            (run_id, scheme, seed_id, n_scored, p10, ndcg, diversity,
             rel_0, rel_1, rel_2)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """,
    "eval_agreement": """
        INSERT INTO eval_agreement (run_id, n_overlap, exact_rate, kappa)
        VALUES (%s, %s, %s, %s)
    """,
    "eval_stability": """
        INSERT INTO eval_stability
            (run_id, round_id, scheme, p10, ndcg, rel_0, rel_1, rel_2)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
    """,
    "eval_metrics_reviewer": """
        INSERT INTO eval_metrics_reviewer (run_id, scheme, metric, k, value)
        VALUES (%s, %s, %s, %s, %s)
    """,
    "episode_topics": """
        INSERT INTO episode_topics (model, k, episode_uri, topic_id, weight)
        VALUES (%s, %s, %s, %s, %s)
    """,
}

EVAL_RUNS_SQL = """
    INSERT INTO eval_runs
        (run_id, created_at, random_state, n_pool, n_seeds, n_pairs,
         primary_source, reviewer_source, source_manifest_json)
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
    ON DUPLICATE KEY UPDATE
        created_at = VALUES(created_at),
        random_state = VALUES(random_state),
        n_pool = VALUES(n_pool),
        n_seeds = VALUES(n_seeds),
        n_pairs = VALUES(n_pairs),
        primary_source = VALUES(primary_source),
        reviewer_source = VALUES(reviewer_source),
        source_manifest_json = VALUES(source_manifest_json)
"""

META_SQL = """
    INSERT INTO stage5_meta (meta_key, meta_value)
    VALUES (%s, %s)
    ON DUPLICATE KEY UPDATE meta_value = VALUES(meta_value)
"""


def _insert_rows(
    conn,
    table: str,
    rows: Iterable[tuple],
    batch_size: int,
    *,
    log=print,
) -> int:
    sql = INSERT_SQL[table]
    total = 0
    started = time.time()
    with conn.cursor() as cur:
        for batch in _chunks(rows, batch_size):
            cur.executemany(sql, batch)
            conn.commit()
            total += len(batch)
    log(f"  写入 {table}: {total:,} 行（{time.time() - started:.1f}s）")
    return total


def _truncate_tables(conn, tables: Iterable[str]) -> None:
    with conn.cursor() as cur:
        for table in tables:
            cur.execute(f"TRUNCATE TABLE `{table}`")
    conn.commit()


def _delete_run_rows(conn, run_id: str) -> None:
    with conn.cursor() as cur:
        for table in RUN_SCOPED_TABLES:
            cur.execute(f"DELETE FROM `{table}` WHERE run_id = %s", (run_id,))
    conn.commit()


def _upsert_meta(conn, values: dict[str, object]) -> None:
    with conn.cursor() as cur:
        for key, value in values.items():
            if value is None:
                text = None
            elif isinstance(value, (dict, list)):
                text = json.dumps(value, ensure_ascii=False, sort_keys=True)
            else:
                text = str(value)
            cur.execute(META_SQL, (key, text))
    conn.commit()


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def load_stage5(
    conn,
    *,
    artifacts_dir: str | Path = "artifacts",
    run_id: str = STAGE3_RUN_ID,
    stage1_run_id: str = STAGE1_RUN_ID,
    batch_size: int = 5000,
    episode_topics_mode: str = "nonzero",
    skip_episode_topics: bool = False,
    check_only: bool = False,
    dry_run: bool = False,
    log=print,
) -> dict:
    """执行阶段 5 装载；返回行数与耗时摘要。"""
    started = time.time()
    log(f"[1/6] 校验 artifacts：{artifacts_dir}")
    data = validate_artifacts(artifacts_dir, run_id, stage1_run_id)
    log("[2/6] 校验基础表计数")
    base = validate_base_counts(conn)

    scheme_masks = build_scheme_masks(data["top10"])
    eval_pairs = build_eval_pairs(
        data["pair_map"],
        data["doc_ids"],
        scheme_masks,
        data["student"],
        data["reviewer"],
    )
    seed_rows = build_seed_rows(data["seeds"], run_id)
    recommendation_rows = build_recommendation_rows(data["top10"], run_id)
    metric_rows = build_eval_metric_rows(data["metrics"], run_id)
    per_seed_rows = build_eval_per_seed_rows(data["metrics"], run_id)
    stability_rows = build_eval_stability_rows(data["stability"], run_id)
    reviewer_rows = build_eval_metric_rows(data["reviewer_metrics"], run_id)

    plan = {
        "seeds": len(seed_rows),
        "eval_pairs": len(eval_pairs),
        "recommendation_items": len(recommendation_rows),
        "eval_metrics": len(metric_rows),
        "eval_per_seed": len(per_seed_rows),
        "eval_stability": len(stability_rows),
        "eval_metrics_reviewer": len(reviewer_rows),
        "market_overlap": len(data["overlap"]),
        "market_concentration": len(data["concentration"]),
        "market_concentration_daily": len(data["concentration_daily"]),
        "market_top_shows": len(data["top_shows"]),
        "episode_history": len(data["episode_history"]),
        "episode_market_history": len(data["episode_market_history"]),
        "topic_terms": len(data["topic_terms"]),
        "topic_summary": len(data["topic_summary"]),
        "topic_representatives": len(data["representatives"]),
        "episode_topics": "skipped"
        if skip_episode_topics
        else episode_topics_row_count(data["matrix"], episode_topics_mode),
    }
    log(f"[3/6] 装载计划：{json.dumps(plan, ensure_ascii=False)}")

    if check_only:
        log("[check-only] 校验通过，未写数据库")
        return {"check_only": True, "plan": plan, "base": base}
    if dry_run:
        log("[dry-run] 未写数据库")
        return {"dry_run": True, "plan": plan, "base": base}

    log("[4/6] 建表并写入汇总/主题/评价数据")
    from .db import execute_sql_file

    execute_sql_file(conn, PROJECT_ROOT / "src" / "podcast" / "schema.sql")
    _truncate_tables(conn, TRUNCATE_TABLES)
    _delete_run_rows(conn, run_id)

    _insert_rows(
        conn,
        "market_overlap",
        build_market_overlap_rows(data["overlap"]),
        batch_size,
        log=log,
    )
    _insert_rows(
        conn,
        "market_concentration",
        build_market_concentration_rows(data["concentration"], data["analysis"]),
        batch_size,
        log=log,
    )
    _insert_rows(
        conn,
        "market_concentration_daily",
        build_market_concentration_daily_rows(data["concentration_daily"]),
        batch_size,
        log=log,
    )
    _insert_rows(
        conn,
        "market_top_shows",
        build_market_top_shows_rows(data["top_shows"]),
        batch_size,
        log=log,
    )
    _insert_rows(
        conn,
        "market_duration",
        build_market_duration_rows(data["duration_by_market"]),
        batch_size,
        log=log,
    )
    _insert_rows(
        conn,
        "duration_summary",
        build_duration_summary_rows(data["duration_summary"]),
        batch_size,
        log=log,
    )
    _insert_rows(
        conn,
        "market_rank_move",
        build_market_rank_move_rows(data["rank_move_by_market"]),
        batch_size,
        log=log,
    )
    _insert_rows(
        conn,
        "episode_history",
        build_episode_history_rows(data["episode_history"]),
        batch_size,
        log=log,
    )
    _insert_rows(
        conn,
        "episode_market_history",
        build_episode_market_history_rows(data["episode_market_history"]),
        batch_size,
        log=log,
    )
    _insert_rows(
        conn,
        "topic_terms",
        build_topic_term_rows(data["topic_terms"]),
        batch_size,
        log=log,
    )
    _insert_rows(
        conn,
        "topic_summary",
        build_topic_summary_rows(data["topic_summary"]),
        batch_size,
        log=log,
    )
    _insert_rows(
        conn,
        "topic_representatives",
        build_topic_representative_rows(data["representatives"]),
        batch_size,
        log=log,
    )
    _insert_rows(conn, "recommendation_items", recommendation_rows, batch_size, log=log)
    _insert_rows(conn, "eval_seeds", seed_rows, batch_size, log=log)
    _insert_rows(
        conn,
        "eval_pairs",
        [
            (
                run_id,
                row["pair_id"],
                row["seed_id"],
                row["candidate_uri"],
                row["scheme_mask"],
                row["rel_student"],
                row["rel_reviewer"],
                row["note"],
            )
            for row in eval_pairs
        ],
        batch_size,
        log=log,
    )
    _insert_rows(conn, "eval_metrics", metric_rows, batch_size, log=log)
    _insert_rows(conn, "eval_per_seed", per_seed_rows, batch_size, log=log)
    _insert_rows(
        conn,
        "eval_agreement",
        [
            (
                run_id,
                _int(data["metrics"].get("agreement", {}).get("n_overlap")),
                _float(data["metrics"].get("agreement", {}).get("exact_rate")),
                _float(data["metrics"].get("agreement", {}).get("kappa")),
            )
        ],
        batch_size,
        log=log,
    )
    _insert_rows(conn, "eval_stability", stability_rows, batch_size, log=log)
    _insert_rows(conn, "eval_metrics_reviewer", reviewer_rows, batch_size, log=log)

    created_at = data["metrics"].get("created_at")
    created_dt = None
    if created_at:
        try:
            created_dt = datetime.fromisoformat(created_at)
        except ValueError:
            created_dt = None
    with conn.cursor() as cur:
        cur.execute(
            EVAL_RUNS_SQL,
            (
                run_id,
                created_dt,
                data["metrics"].get("random_state"),
                data["metrics"].get("n_pool"),
                data["metrics"].get("n_seeds"),
                data["metrics"].get("n_pairs"),
                "review_round2_student.csv",
                "review_round2_reviewer.csv",
                json.dumps(data["hashes"], ensure_ascii=False, sort_keys=True),
            ),
        )
    conn.commit()

    episode_topic_count = 0
    if skip_episode_topics:
        log("[5/6] 跳过 episode_topics（保留旧表内容）")
    else:
        log(f"[5/6] 写入 episode_topics（{episode_topics_mode}）")
        _truncate_tables(conn, ("episode_topics",))
        episode_topic_count = _insert_rows(
            conn,
            "episode_topics",
            iter_episode_topic_rows(data["matrix"], data["doc_ids"], mode=episode_topics_mode),
            batch_size,
            log=log,
        )

    meta = {
        "stage1_run_id": stage1_run_id,
        "stage3_run_id": run_id,
        "loaded_at": datetime.now().isoformat(timespec="seconds"),
        "loader_version": LOADER_VERSION,
        "episode_topics_mode": episode_topics_mode,
        "episode_topics_rows": episode_topic_count if not skip_episode_topics else "skipped",
        "duration_excluded_json": data["duration_summary"].get("excluded", {}),
        "rank_move_global_json": {
            k: v for k, v in data["analysis"].get("rank_move", {}).items() if k != "by_market"
        },
        "candidates_json": data["freeze"].get("candidates", {}),
        **{f"hash_{key}": value for key, value in data["hashes"].items()},
    }
    _upsert_meta(conn, meta)

    log("[6/6] 事后行数校验")
    post = post_load_counts(conn, run_id, skip_episode_topics)
    elapsed = time.time() - started
    report = {
        "run_id": run_id,
        "stage1_run_id": stage1_run_id,
        "loaded_at": meta["loaded_at"],
        "elapsed_seconds": round(elapsed, 1),
        "episode_topics_mode": episode_topics_mode,
        "skip_episode_topics": skip_episode_topics,
        "plan": plan,
        "post_counts": post,
        "hashes": data["hashes"],
    }
    report_path = PROJECT_ROOT / "data" / "processed" / "stage5_load_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"完成：{elapsed:.1f}s；报告 {report_path}")
    return report


def episode_topics_row_count(matrix: np.ndarray, mode: str) -> int:
    if mode == "nonzero":
        return int(np.count_nonzero(matrix))
    if mode == "full":
        return int(matrix.size)
    raise LoadValidationError(f"未知 episode_topics 模式：{mode}")


def post_load_counts(conn, run_id: str, skip_episode_topics: bool) -> dict:
    from .db import table_counts

    plain_tables = [
        "market_overlap",
        "market_concentration",
        "market_concentration_daily",
        "market_top_shows",
        "market_duration",
        "duration_summary",
        "market_rank_move",
        "episode_history",
        "episode_market_history",
        "topic_terms",
        "topic_summary",
        "topic_representatives",
    ]
    counts = table_counts(conn, plain_tables)
    with conn.cursor() as cur:
        for table in RUN_SCOPED_TABLES:
            cur.execute(f"SELECT COUNT(*) FROM `{table}` WHERE run_id = %s", (run_id,))
            counts[table] = int(cur.fetchone()[0])
        if not skip_episode_topics:
            cur.execute("SELECT COUNT(*) FROM episode_topics")
            counts["episode_topics"] = int(cur.fetchone()[0])
    return counts
