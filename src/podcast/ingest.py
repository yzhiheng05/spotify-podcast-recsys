"""数据入库：CSV → DuckDB 视图 → 清洗后的单集目录 → MySQL。

用法：
    python -m src.podcast.ingest --csv data/raw/top_podcasts.csv
    python -m src.podcast.ingest --limit 2000 --skip-db   # 竖切调试

只保留六市场、研究窗口内的榜单记录；同一 episodeUri 取窗口内最晚日期，
同日按市场代码字典序取最后一条；文本取最晚非空值。
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from tqdm import tqdm

from .config import (
    DATA_PROCESSED,
    DATA_RAW,
    MARKETS,
    WINDOW_END,
    WINDOW_START,
    new_run_id,
    run_dir,
)
from .db import connect, table_counts
from .text.clean import (
    build_model_text,
    clean_description,
    is_english,
    parse_languages,
    primary_language,
    remove_frequent_sentences,
    token_count,
)


def _sql_str(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def build_views(con: duckdb.DuckDBPyConnection, csv_path: Path) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE VIEW win AS
        SELECT
            CAST("date" AS DATE)                  AS chart_date,
            CAST("rank" AS INTEGER)               AS rank,
            region,
            chartRankMove                         AS rank_move,
            episodeUri                            AS episode_uri,
            showUri                               AS show_uri,
            episodeName                           AS episode_name,
            description,
            "show.name"                           AS show_name,
            "show.publisher"                      AS publisher,
            CAST(duration_ms AS DOUBLE)           AS duration_ms,
            explicit,
            languages,
            CAST(release_date AS DATE)            AS release_date,
            "show.media_type"                     AS media_type,
            CAST("show.total_episodes" AS DOUBLE) AS total_episodes
        FROM read_csv_auto({_sql_str(csv_path)}, header=true, sample_size=200000)
        WHERE region IN ({",".join(_sql_str(m) for m in MARKETS)})
          AND TRY_CAST("date" AS DATE) BETWEEN DATE {_sql_str(WINDOW_START)}
                                           AND DATE {_sql_str(WINDOW_END)}
        """
    )


SHOWS_SQL = """
SELECT
    show_uri,
    arg_max(show_name, chart_date) FILTER (WHERE show_name IS NOT NULL) AS show_name,
    arg_max(publisher, chart_date) FILTER (WHERE publisher IS NOT NULL) AS publisher,
    arg_max(media_type, chart_date) FILTER (WHERE media_type IS NOT NULL) AS media_type,
    arg_max(total_episodes, chart_date) AS total_episodes,
    MIN(chart_date) AS first_seen,
    MAX(chart_date) AS last_seen
FROM win
GROUP BY show_uri
ORDER BY show_uri
"""

CATALOG_SQL = """
WITH ranked AS (
    SELECT
        episode_uri,
        chart_date,
        region,
        ROW_NUMBER() OVER (
            PARTITION BY episode_uri
            ORDER BY chart_date DESC, region DESC
        ) AS rn
    FROM win
),
canon AS (
    SELECT episode_uri, chart_date AS canonical_date, region AS canonical_region
    FROM ranked
    WHERE rn = 1
),
base AS (
    SELECT
        episode_uri,
        arg_max(episode_name, chart_date) FILTER (
            WHERE episode_name IS NOT NULL AND trim(episode_name) <> ''
        ) AS episode_name,
        arg_max(description, chart_date) FILTER (
            WHERE description IS NOT NULL AND trim(description) <> ''
        ) AS description_raw,
        arg_max(languages, chart_date) FILTER (WHERE languages IS NOT NULL) AS languages_raw,
        arg_max(show_uri, chart_date) AS show_uri,
        arg_max(show_name, chart_date) AS show_name,
        arg_max(duration_ms, chart_date) AS duration_ms,
        arg_max(explicit, chart_date) AS explicit,
        arg_max(release_date, chart_date) AS release_date,
        MIN(chart_date) AS first_seen,
        MAX(chart_date) AS last_seen,
        COUNT(DISTINCT chart_date) AS n_dates,
        COUNT(DISTINCT region) AS n_regions,
        COUNT(*) AS n_chart_rows
    FROM win
    GROUP BY episode_uri
)
SELECT b.*, c.canonical_date, c.canonical_region
FROM base b
JOIN canon c USING (episode_uri)
ORDER BY b.episode_uri
{limit}
"""

CHART_SQL = """
SELECT chart_date, region, rank, rank_move, episode_uri, show_uri, duration_ms
FROM win
ORDER BY chart_date, region, rank
"""

CONFLICT_SQL = """
SELECT episode_uri, field, n_distinct, n_rows, values_preview
FROM (
    SELECT
        episode_uri,
        'episode_name' AS field,
        COUNT(DISTINCT episode_name) AS n_distinct,
        COUNT(*) AS n_rows,
        left(array_to_string(list(DISTINCT episode_name), ' || '), 2000) AS values_preview
    FROM win
    WHERE episode_name IS NOT NULL
    GROUP BY episode_uri
    HAVING COUNT(DISTINCT episode_name) > 1
    UNION ALL
    SELECT
        episode_uri,
        'description' AS field,
        COUNT(DISTINCT description) AS n_distinct,
        COUNT(*) AS n_rows,
        left(array_to_string(list(DISTINCT description), ' || '), 2000) AS values_preview
    FROM win
    WHERE description IS NOT NULL
    GROUP BY episode_uri
    HAVING COUNT(DISTINCT description) > 1
)
ORDER BY episode_uri, field
"""


def write_conflicts(con: duckdb.DuckDBPyConnection, path: Path) -> int:
    """导出同一单集的标题/简介版本冲突，供复核。"""
    import csv

    cur = con.execute(CONFLICT_SQL)
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        writer.writerows(rows)
    return len(rows)


def _rows(con: duckdb.DuckDBPyConnection, sql: str) -> list[dict[str, Any]]:
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def process_catalog(
    rows: list[dict[str, Any]], template_min_count: int = 50
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cleaned = [clean_description(row.get("description_raw")) for row in rows]
    cleaned, template_stats = remove_frequent_sentences(cleaned, template_min_count)

    out: list[dict[str, Any]] = []
    for row, description_clean in tqdm(
        zip(rows, cleaned), total=len(rows), desc="清洗单集文本", unit="集"
    ):
        title = row.get("episode_name") or ""
        tags = parse_languages(row.get("languages_raw"))
        english = is_english(tags)
        model_text = build_model_text(title, description_clean)
        tokens = token_count(model_text)
        out.append(
            {
                "episode_uri": row["episode_uri"],
                "show_uri": row["show_uri"],
                "show_name": row.get("show_name"),
                "episode_name": title,
                "description_raw": row.get("description_raw"),
                "description_clean": description_clean,
                "model_text": model_text,
                "languages_raw": row.get("languages_raw"),
                "language_primary": primary_language(tags),
                "is_english": int(english),
                "is_recommendable": int(english and tokens >= 8),
                "release_date": row.get("release_date"),
                "duration_ms": row.get("duration_ms"),
                "explicit": int(bool(row.get("explicit"))) if row.get("explicit") is not None else None,
                "text_tokens": tokens,
                "canonical_date": row["canonical_date"],
                "canonical_region": row["canonical_region"],
                "first_seen": row["first_seen"],
                "last_seen": row["last_seen"],
                "n_dates": row["n_dates"],
                "n_regions": row["n_regions"],
                "n_chart_rows": row["n_chart_rows"],
            }
        )

    tokens = np.array([r["text_tokens"] for r in out], dtype=float)
    stats = {
        "template": template_stats,
        "episodes": len(out),
        "english": int(sum(r["is_english"] for r in out)),
        "recommendable": int(sum(r["is_recommendable"] for r in out)),
        "empty_after_clean": int(sum(1 for r in out if not r["description_clean"])),
        "token_quantiles": {
            "p05": float(np.percentile(tokens, 5)),
            "p25": float(np.percentile(tokens, 25)),
            "p50": float(np.percentile(tokens, 50)),
            "p75": float(np.percentile(tokens, 75)),
            "p95": float(np.percentile(tokens, 95)),
        },
    }
    return out, stats


SHOW_INSERT = """
INSERT INTO shows
    (show_uri, show_name, publisher, media_type, total_episodes, first_seen, last_seen)
VALUES (%s, %s, %s, %s, %s, %s, %s)
ON DUPLICATE KEY UPDATE
    show_name=VALUES(show_name), publisher=VALUES(publisher),
    media_type=VALUES(media_type), total_episodes=VALUES(total_episodes),
    first_seen=VALUES(first_seen), last_seen=VALUES(last_seen)
"""

EPISODE_INSERT = """
INSERT INTO episodes
    (episode_uri, show_uri, episode_name, description_raw, description_clean,
     languages_raw, language_primary, is_english, is_recommendable,
     release_date, duration_ms, explicit, text_tokens,
     canonical_date, canonical_region, first_seen, last_seen,
     n_dates, n_regions, n_chart_rows)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON DUPLICATE KEY UPDATE
    show_uri=VALUES(show_uri), episode_name=VALUES(episode_name),
    description_raw=VALUES(description_raw), description_clean=VALUES(description_clean),
    languages_raw=VALUES(languages_raw), language_primary=VALUES(language_primary),
    is_english=VALUES(is_english), is_recommendable=VALUES(is_recommendable),
    release_date=VALUES(release_date), duration_ms=VALUES(duration_ms),
    explicit=VALUES(explicit), text_tokens=VALUES(text_tokens),
    canonical_date=VALUES(canonical_date), canonical_region=VALUES(canonical_region),
    first_seen=VALUES(first_seen), last_seen=VALUES(last_seen),
    n_dates=VALUES(n_dates), n_regions=VALUES(n_regions), n_chart_rows=VALUES(n_chart_rows)
"""

CHART_INSERT = """
INSERT INTO chart_entries
    (chart_date, region, `rank`, rank_move, episode_uri, show_uri, duration_ms)
VALUES (%s, %s, %s, %s, %s, %s, %s)
ON DUPLICATE KEY UPDATE
    `rank`=VALUES(`rank`), rank_move=VALUES(rank_move), duration_ms=VALUES(duration_ms)
"""


def insert_many(
    conn, sql: str, rows: list[tuple], batch_size: int, label: str
) -> None:
    if not rows:
        return
    with conn.cursor() as cur:
        for start in tqdm(
            range(0, len(rows), batch_size),
            desc=f"写入 {label}",
            unit="批",
        ):
            cur.executemany(sql, rows[start : start + batch_size])
            conn.commit()


def main() -> None:
    parser = argparse.ArgumentParser(description="数据入库")
    parser.add_argument("--csv", type=Path, default=DATA_RAW)
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 个单集，用于竖切")
    parser.add_argument("--skip-db", action="store_true", help="只写 parquet，不写 MySQL")
    parser.add_argument("--template-min-count", type=int, default=50)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    if not args.csv.exists():
        raise SystemExit(f"找不到数据文件：{args.csv}")

    run_id = args.run_id or new_run_id()
    out_dir = run_dir(run_id)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute("SET threads TO 4")
    build_views(con, args.csv)

    show_rows = _rows(con, SHOWS_SQL)
    catalog_sql = CATALOG_SQL.format(limit=f"LIMIT {int(args.limit)}" if args.limit else "")
    catalog_rows = _rows(con, catalog_sql)
    chart_rows = _rows(con, CHART_SQL)
    conflict_path = DATA_PROCESSED / "version_conflicts.csv"
    conflict_count = write_conflicts(con, conflict_path)

    episodes, stats = process_catalog(catalog_rows, args.template_min_count)

    allowed = {r["episode_uri"] for r in episodes}
    chart_rows = [r for r in chart_rows if r["episode_uri"] in allowed]

    parquet_path = DATA_PROCESSED / "episodes_clean.parquet"
    pd.DataFrame(episodes).to_parquet(parquet_path, index=False)

    report = {
        "run_id": run_id,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": str(args.csv),
        "limit": args.limit,
        "shows": len(show_rows),
        "episodes": stats["episodes"],
        "chart_rows": len(chart_rows),
        "version_conflicts": conflict_count,
        "cleaning": stats,
        "parquet": str(parquet_path),
        "conflicts_csv": str(conflict_path),
    }

    if not args.skip_db:
        conn = connect()
        show_tuples = [
            (
                r["show_uri"],
                r.get("show_name"),
                r.get("publisher"),
                r.get("media_type"),
                r.get("total_episodes"),
                r.get("first_seen"),
                r.get("last_seen"),
            )
            for r in show_rows
        ]
        episode_tuples = [
            (
                r["episode_uri"],
                r["show_uri"],
                r["episode_name"],
                r["description_raw"],
                r["description_clean"],
                r["languages_raw"],
                r["language_primary"],
                r["is_english"],
                r["is_recommendable"],
                r["release_date"],
                r["duration_ms"],
                r["explicit"],
                r["text_tokens"],
                r["canonical_date"],
                r["canonical_region"],
                r["first_seen"],
                r["last_seen"],
                r["n_dates"],
                r["n_regions"],
                r["n_chart_rows"],
            )
            for r in episodes
        ]
        chart_tuples = [
            (
                r["chart_date"],
                r["region"],
                r["rank"],
                r.get("rank_move"),
                r["episode_uri"],
                r.get("show_uri"),
                r.get("duration_ms"),
            )
            for r in chart_rows
        ]

        insert_many(conn, SHOW_INSERT, show_tuples, 1000, "shows")
        insert_many(conn, EPISODE_INSERT, episode_tuples, 2000, "episodes")
        insert_many(conn, CHART_INSERT, chart_tuples, 5000, "chart_entries")

        counts = table_counts(conn, ["shows", "episodes", "chart_entries"])
        conn.close()
        report["db_counts"] = counts
        print(f"DB 行数：{counts}")

    (out_dir / "ingest_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    print(f"run_id: {run_id}")
    print(f"parquet: {parquet_path}")
    print(f"报告: {out_dir / 'ingest_report.json'}")
    print(
        f"单集 {stats['episodes']:,} / 英文 {stats['english']:,} / "
        f"可推荐 {stats['recommendable']:,} / 榜单 {len(chart_rows):,}"
    )
    print(
        f"清洗后空简介 {stats['empty_after_clean']:,}；"
        f"模板句 {stats['template']['template_sentences']:,}"
    )


if __name__ == "__main__":
    main()
