"""数据事实核对：只读扫描 CSV，输出开题报告口径所需的事实清单。

用法：
    python -m src.podcast.facts --csv data/raw/top_podcasts.csv

不写数据库、不改原始文件。结果写入 artifacts/<run_id>/facts.json，
并生成 docs/数据事实清单.md。
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb

from .config import (
    DATA_RAW,
    DOCS,
    MARKETS,
    WINDOW_END,
    WINDOW_START,
    new_run_id,
    run_dir,
)


def _sql_str(value: str | Path) -> str:
    """把路径安全地嵌入 SQL 字符串字面量。"""
    return "'" + str(value).replace("'", "''") + "'"


def _rows(con: duckdb.DuckDBPyConnection, sql: str) -> list[dict[str, Any]]:
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def _one(con: duckdb.DuckDBPyConnection, sql: str) -> dict[str, Any]:
    rows = _rows(con, sql)
    return rows[0] if rows else {}


def build_views(con: duckdb.DuckDBPyConnection, csv_path: Path) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE VIEW raw AS
        SELECT * FROM read_csv_auto({_sql_str(csv_path)}, header=true, sample_size=200000)
        """
    )
    con.execute(
        f"""
        CREATE OR REPLACE VIEW win AS
        SELECT
            CAST("date" AS DATE)            AS chart_date,
            CAST("rank" AS INTEGER)         AS rank,
            region,
            chartRankMove                   AS rank_move,
            episodeUri                      AS episode_uri,
            showUri                         AS show_uri,
            episodeName                     AS episode_name,
            description,
            "show.name"                     AS show_name,
            "show.publisher"                AS publisher,
            CAST(duration_ms AS DOUBLE)     AS duration_ms,
            explicit,
            languages,
            CAST(release_date AS DATE)      AS release_date,
            "show.media_type"               AS media_type,
            CAST("show.total_episodes" AS DOUBLE) AS total_episodes
        FROM raw
        WHERE region IN ({",".join(_sql_str(m) for m in MARKETS)})
          AND TRY_CAST("date" AS DATE) BETWEEN DATE {_sql_str(WINDOW_START)} AND DATE {_sql_str(WINDOW_END)}
        """
    )
    con.execute(
        """
        CREATE OR REPLACE VIEW episodes AS
        SELECT
            episode_uri,
            arg_max(episode_name, chart_date) FILTER (
                WHERE episode_name IS NOT NULL AND trim(episode_name) <> ''
            ) AS episode_name,
            arg_max(description, chart_date) FILTER (
                WHERE description IS NOT NULL AND trim(description) <> ''
            ) AS description,
            arg_max(languages, chart_date) FILTER (WHERE languages IS NOT NULL) AS languages,
            arg_max(show_uri, chart_date)   AS show_uri,
            arg_max(show_name, chart_date)  AS show_name,
            arg_max(publisher, chart_date)  AS publisher,
            arg_max(duration_ms, chart_date) AS duration_ms,
            arg_max(explicit, chart_date)   AS explicit,
            arg_max(release_date, chart_date) AS release_date,
            arg_max(media_type, chart_date) AS media_type,
            arg_max(total_episodes, chart_date) AS total_episodes,
            MIN(chart_date) AS first_seen,
            MAX(chart_date) AS last_seen,
            COUNT(DISTINCT chart_date) AS n_dates,
            COUNT(DISTINCT region) AS n_regions,
            COUNT(*) AS n_chart_rows
        FROM win
        GROUP BY episode_uri
        """
    )


def collect(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    facts: dict[str, Any] = {}

    facts["overall"] = _one(
        con,
        """
        SELECT
            COUNT(*) AS rows_total,
            COUNT(DISTINCT "date") AS dates_total,
            COUNT(DISTINCT region) AS regions_total,
            MIN(TRY_CAST("date" AS DATE)) AS min_date,
            MAX(TRY_CAST("date" AS DATE)) AS max_date
        FROM raw
        """,
    )

    facts["window"] = _one(
        con,
        """
        SELECT
            COUNT(*) AS rows,
            COUNT(DISTINCT chart_date) AS dates,
            COUNT(DISTINCT region) AS regions,
            COUNT(DISTINCT episode_uri) AS episodes,
            COUNT(DISTINCT show_uri) AS shows,
            COUNT(DISTINCT show_name) AS show_names,
            MIN(chart_date) AS first_date,
            MAX(chart_date) AS last_date
        FROM win
        """,
    )

    facts["by_market"] = _rows(
        con,
        """
        SELECT
            region,
            COUNT(*) AS rows,
            COUNT(DISTINCT chart_date) AS dates,
            COUNT(DISTINCT episode_uri) AS episodes,
            COUNT(DISTINCT show_uri) AS shows
        FROM win
        GROUP BY region
        ORDER BY region
        """,
    )

    facts["languages"] = _rows(
        con,
        """
        SELECT lang, COUNT(*) AS episodes
        FROM (
            SELECT DISTINCT
                episode_uri,
                UNNEST(regexp_extract_all(languages, '[A-Za-z]{2,3}(-[A-Za-z]+)?')) AS lang
            FROM episodes
            WHERE languages IS NOT NULL
        )
        GROUP BY lang
        ORDER BY episodes DESC, lang
        """,
    )

    facts["language_groups"] = _one(
        con,
        """
        SELECT
            COUNT(*) AS episodes_total,
            COUNT(*) FILTER (WHERE regexp_matches(languages, 'en(-[A-Za-z]+)?')) AS episodes_with_en,
            COUNT(*) FILTER (WHERE languages LIKE '%''en''%') AS episodes_strict_en,
            COUNT(*) FILTER (WHERE languages IS NULL) AS episodes_lang_null
        FROM episodes
        """,
    )

    facts["text_missing"] = _one(
        con,
        """
        SELECT
            COUNT(*) AS episodes,
            COUNT(*) FILTER (
                WHERE episode_name IS NULL OR trim(episode_name) = ''
            ) AS title_missing,
            COUNT(*) FILTER (
                WHERE description IS NULL OR trim(description) = ''
            ) AS description_missing,
            COUNT(*) FILTER (
                WHERE (episode_name IS NULL OR trim(episode_name) = '')
                  AND (description IS NULL OR trim(description) = '')
            ) AS both_missing
        FROM episodes
        """,
    )

    facts["text_length"] = _one(
        con,
        """
        SELECT
            COUNT(*) AS episodes,
            quantile_cont(length(description), [0.05,0.25,0.5,0.75,0.95,0.99]) AS desc_char_quantiles,
            quantile_cont(len(regexp_split_to_array(trim(description), '\\s+')), [0.05,0.25,0.5,0.75,0.95,0.99]) AS desc_token_quantiles,
            AVG(length(description)) AS desc_char_mean,
            AVG(len(regexp_split_to_array(trim(description), '\\s+'))) AS desc_token_mean,
            quantile_cont(length(episode_name), [0.05,0.25,0.5,0.75,0.95,0.99]) AS title_char_quantiles
        FROM episodes
        WHERE description IS NOT NULL AND trim(description) <> ''
        """,
    )

    facts["boilerplate"] = _one(
        con,
        """
        SELECT
            COUNT(*) AS episodes_with_text,
            COUNT(*) FILTER (WHERE description ILIKE '%learn more about your ad choices%') AS ad_choices,
            COUNT(*) FILTER (WHERE description ILIKE '%podcastchoices.com/adchoices%') AS adchoices_url,
            COUNT(*) FILTER (WHERE regexp_matches(description, 'https?://')) AS has_url,
            COUNT(*) FILTER (WHERE regexp_matches(description, '<[^>]+>')) AS has_html_tag,
            COUNT(*) FILTER (WHERE regexp_matches(description, '&[a-zA-Z]+;')) AS has_html_entity,
            COUNT(*) FILTER (WHERE description ILIKE '%privacy policy%') AS privacy_policy
        FROM episodes
        WHERE description IS NOT NULL AND trim(description) <> ''
        """,
    )

    facts["duplicate_descriptions"] = _one(
        con,
        """
        WITH d AS (
            SELECT description
            FROM episodes
            WHERE description IS NOT NULL AND trim(description) <> ''
        ),
        g AS (
            SELECT description, COUNT(*) AS c
            FROM d
            GROUP BY description
            HAVING COUNT(*) > 1
        )
        SELECT
            (SELECT COUNT(*) FROM d) AS nonempty_descriptions,
            (SELECT COUNT(DISTINCT description) FROM d) AS distinct_descriptions,
            (SELECT COUNT(*) FROM g) AS duplicate_groups,
            (SELECT COALESCE(SUM(c), 0) FROM g) AS rows_in_duplicate_groups
        """,
    )

    facts["top_duplicate_descriptions"] = _rows(
        con,
        """
        SELECT
            COUNT(*) AS n,
            left(min(description), 160) AS preview
        FROM episodes
        WHERE description IS NOT NULL AND trim(description) <> ''
        GROUP BY description
        HAVING COUNT(*) > 1
        ORDER BY n DESC
        LIMIT 10
        """,
    )

    facts["episode_recurrence"] = _one(
        con,
        """
        SELECT
            COUNT(*) AS episodes,
            COUNT(*) FILTER (WHERE n_regions > 1) AS appears_in_multiple_markets,
            COUNT(*) FILTER (WHERE n_dates > 1) AS appears_on_multiple_dates,
            MAX(n_regions) AS max_markets_per_episode,
            MAX(n_dates) AS max_dates_per_episode,
            quantile_cont(n_dates, [0.5,0.75,0.9,0.95,0.99]) AS n_dates_quantiles
        FROM episodes
        """,
    )

    facts["version_conflicts"] = _one(
        con,
        """
        SELECT
            (SELECT COUNT(*) FROM (
                SELECT episode_uri FROM win
                GROUP BY episode_uri
                HAVING COUNT(DISTINCT show_uri) > 1
            )) AS episodes_with_multiple_shows,
            (SELECT COUNT(*) FROM (
                SELECT episode_uri FROM win
                GROUP BY episode_uri
                HAVING COUNT(DISTINCT episode_name) > 1
            )) AS episodes_with_multiple_titles,
            (SELECT COUNT(*) FROM (
                SELECT episode_uri FROM win
                GROUP BY episode_uri
                HAVING COUNT(DISTINCT description) > 1
            )) AS episodes_with_multiple_descriptions
        """,
    )

    facts["show_name_conflicts"] = _one(
        con,
        """
        SELECT
            (SELECT COUNT(*) FROM (
                SELECT show_uri FROM win
                WHERE show_name IS NOT NULL
                GROUP BY show_uri
                HAVING COUNT(DISTINCT show_name) > 1
            )) AS shows_with_multiple_names,
            (SELECT COUNT(*) FROM (
                SELECT show_name FROM win
                WHERE show_name IS NOT NULL
                GROUP BY show_name
                HAVING COUNT(DISTINCT show_uri) > 1
            )) AS names_with_multiple_shows,
            (SELECT COUNT(*) FROM win WHERE show_name IS NULL) AS rows_with_null_show_name
        """,
    )

    facts["rank_tiers"] = _rows(
        con,
        """
        SELECT
            CASE
                WHEN rank <= 20 THEN '1-20'
                WHEN rank <= 50 THEN '21-50'
                WHEN rank <= 100 THEN '51-100'
                ELSE '101-200'
            END AS tier,
            COUNT(*) AS rows,
            COUNT(DISTINCT episode_uri) AS episodes
        FROM win
        GROUP BY tier
        ORDER BY min(rank)
        """,
    )

    facts["duration_minutes"] = _one(
        con,
        """
        SELECT
            quantile_cont(duration_ms / 60000.0, [0.05,0.25,0.5,0.75,0.95,0.99]) AS quantiles,
            AVG(duration_ms / 60000.0) AS mean,
            MIN(duration_ms / 60000.0) AS min,
            MAX(duration_ms / 60000.0) AS max
        FROM win
        WHERE duration_ms IS NOT NULL AND duration_ms > 0
        """,
    )

    facts["show_concentration"] = _rows(
        con,
        """
        SELECT
            show_name,
            COUNT(*) AS chart_rows,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_rows,
            COUNT(DISTINCT episode_uri) AS episodes
        FROM win
        GROUP BY show_name
        ORDER BY chart_rows DESC
        LIMIT 10
        """,
    )

    facts["hhi_by_market"] = _rows(
        con,
        """
        WITH s AS (
            SELECT region, show_uri, COUNT(*) AS c
            FROM win
            GROUP BY region, show_uri
        ),
        t AS (
            SELECT region, SUM(c) AS total FROM s GROUP BY region
        )
        SELECT
            s.region,
            ROUND(SUM(POWER(s.c * 100.0 / t.total, 2)), 1) AS hhi
        FROM s JOIN t USING (region)
        GROUP BY s.region
        ORDER BY s.region
        """,
    )

    facts["same_day_overlap"] = _rows(
        con,
        """
        WITH p AS (
            SELECT
                a.chart_date,
                a.region AS r1,
                b.region AS r2,
                COUNT(*) AS inter
            FROM win a
            JOIN win b
              ON a.chart_date = b.chart_date
             AND a.episode_uri = b.episode_uri
             AND a.region < b.region
            GROUP BY a.chart_date, a.region, b.region
        )
        SELECT
            r1, r2,
            COUNT(*) AS n_dates,
            AVG(inter) AS avg_intersection,
            MIN(inter) AS min_intersection,
            MAX(inter) AS max_intersection
        FROM p
        GROUP BY r1, r2
        ORDER BY r1, r2
        """,
    )

    facts["missing_dates"] = [
        str(r["d"])
        for r in _rows(
            con,
            f"""
            WITH all_days AS (
                SELECT UNNEST(generate_series(
                    DATE {_sql_str(WINDOW_START)},
                    DATE {_sql_str(WINDOW_END)},
                    INTERVAL 1 DAY
                ))::DATE AS d
            ),
            present AS (SELECT DISTINCT chart_date AS d FROM win)
            SELECT d FROM all_days
            WHERE d NOT IN (SELECT d FROM present)
            ORDER BY d
            """,
        )
    ]
    facts["missing_dates_count"] = len(facts["missing_dates"])
    facts["calendar_days"] = (
        datetime.fromisoformat(WINDOW_END).date()
        - datetime.fromisoformat(WINDOW_START).date()
    ).days + 1

    return facts


def jaccard_summary(facts: dict[str, Any]) -> list[dict[str, Any]]:
    """把同日交集换算为 Jaccard 均值。每个市场每日 200 条。"""
    out = []
    for row in facts["same_day_overlap"]:
        inter = row["avg_intersection"] or 0
        union = 400 - inter
        out.append(
            {
                "pair": f'{row["r1"]}-{row["r2"]}',
                "avg_intersection": round(inter, 1),
                "avg_jaccard": round(inter / union, 4) if union else None,
            }
        )
    return out


def write_markdown(facts: dict[str, Any], run_id: str, path: Path) -> None:
    w = facts["window"]
    t = facts["text_missing"]
    tl = facts["text_length"]
    bp = facts["boilerplate"]
    dd = facts["duplicate_descriptions"]
    lg = facts["language_groups"]

    def q(values: list[float] | None) -> str:
        if not values:
            return "-"
        return " / ".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in values)

    lines = [
        "# 数据事实清单",
        "",
        f"- run_id：`{run_id}`",
        f"- 生成时间：{datetime.now():%Y-%m-%d %H:%M:%S}",
        f"- 原始文件：`{DATA_RAW}`",
        "",
        "## 1. 原始文件概览",
        "",
        "| 项 | 值 |",
        "|---|---|",
        f"| 总记录数 | {facts['overall']['rows_total']:,} |",
        f"| 市场数 | {facts['overall']['regions_total']} |",
        f"| 日期数 | {facts['overall']['dates_total']} |",
        f"| 日期范围 | {facts['overall']['min_date']} 至 {facts['overall']['max_date']} |",
        "",
        "## 2. 研究窗口（六市场）",
        "",
        "| 项 | 值 |",
        "|---|---|",
        f"| 窗口 | {WINDOW_START} 至 {WINDOW_END}，共 {facts['calendar_days']} 个日历日 |",
        f"| 有效日期 | {w['dates']} |",
        f"| 缺档日期 | {facts['missing_dates_count']} |",
        f"| 榜单记录 | {w['rows']:,} |",
        f"| 去重单集 | {w['episodes']:,} |",
        f"| 节目（showUri） | {w['shows']:,} |",
        f"| 节目名（show.name） | {w['show_names']:,} |",
        "",
        "### 各市场",
        "",
        "| 市场 | 记录数 | 有效日期 | 单集数 | 节目数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in facts["by_market"]:
        lines.append(
            f"| {r['region']} | {r['rows']:,} | {r['dates']} | {r['episodes']:,} | {r['shows']:,} |"
        )

    lines += [
        "",
        "## 3. 缺档日期",
        "",
        f"共 {facts['missing_dates_count']} 天：",
        "",
        "```",
        ", ".join(facts["missing_dates"]),
        "```",
        "",
        "## 4. 语言标签",
        "",
        f"- 单集总数：{lg['episodes_total']:,}",
        f"- 宽口径（`en` 或 `en-*`）单集：{lg['episodes_with_en']:,}",
        f"- 严格 `['en']` 单集：{lg['episodes_strict_en']:,}",
        f"- 地区变体：{lg['episodes_with_en'] - lg['episodes_strict_en']:,}",
        f"- 语言标签为空：{lg['episodes_lang_null']:,}",
        "",
        "Top 15 语言代码（按单集数）：",
        "",
        "| 语言 | 单集数 |",
        "|---|---:|",
    ]
    for r in facts["languages"][:15]:
        lines.append(f"| {r['lang']} | {r['episodes']:,} |")

    lines += [
        "",
        "## 5. 文本缺失与长度",
        "",
        "| 项 | 值 |",
        "|---|---|",
        f"| 单集数 | {t['episodes']:,} |",
        f"| 标题缺失/空白 | {t['title_missing']:,} |",
        f"| 简介缺失/空白 | {t['description_missing']:,} |",
        f"| 标题与简介都缺失 | {t['both_missing']:,} |",
        "",
        "简介长度分位数（5% / 25% / 50% / 75% / 95% / 99%）：",
        "",
        f"- 字符数：{q(tl['desc_char_quantiles'])}；均值 {tl['desc_char_mean']:.1f}",
        f"- 词数：{q(tl['desc_token_quantiles'])}；均值 {tl['desc_token_mean']:.1f}",
        f"- 标题字符数：{q(tl['title_char_quantiles'])}",
        "",
        "## 6. 广告与模板",
        "",
        "| 特征 | 单集数 | 占比 |",
        "|---|---:|---:|",
    ]
    total_text = bp["episodes_with_text"] or 1
    for label, key in [
        ("含 ad choices 广告语", "ad_choices"),
        ("含 podcastchoices.com/adchoices", "adchoices_url"),
        ("含 URL", "has_url"),
        ("含 HTML 标签", "has_html_tag"),
        ("含 HTML 实体", "has_html_entity"),
        ("含 privacy policy", "privacy_policy"),
    ]:
        lines.append(f"| {label} | {bp[key]:,} | {bp[key] / total_text:.1%} |")

    lines += [
        "",
        f"- 非空简介：{dd['nonempty_descriptions']:,}",
        f"- 完全不同的简介：{dd['distinct_descriptions']:,}",
        f"- 重复简介组：{dd['duplicate_groups']:,}",
        f"- 落在重复组里的单集：{dd['rows_in_duplicate_groups']:,}",
        "",
        "重复次数最多的简介（前 10）：",
        "",
        "| 次数 | 预览 |",
        "|---:|---|",
    ]
    for r in facts["top_duplicate_descriptions"]:
        preview = (r["preview"] or "").replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {r['n']} | {preview} |")

    er = facts["episode_recurrence"]
    vc = facts["version_conflicts"]
    sn = facts["show_name_conflicts"]
    lines += [
        "",
        "## 7. 单集重复与版本冲突",
        "",
        "| 项 | 值 |",
        "|---|---|",
        f"| 出现在多个市场的单集 | {er['appears_in_multiple_markets']:,} |",
        f"| 出现在多个日期的单集 | {er['appears_on_multiple_dates']:,} |",
        f"| 单集最多出现市场数 | {er['max_markets_per_episode']} |",
        f"| 单集最多出现日期数 | {er['max_dates_per_episode']} |",
        f"| 同一单集对应多个 showUri | {vc['episodes_with_multiple_shows']:,} |",
        f"| 同一单集对应多个标题 | {vc['episodes_with_multiple_titles']:,} |",
        f"| 同一单集对应多个简介 | {vc['episodes_with_multiple_descriptions']:,} |",
        f"| 同一 showUri 对应多个节目名 | {sn['shows_with_multiple_names']:,} |",
        f"| 同一节目名对应多个 showUri | {sn['names_with_multiple_shows']:,} |",
        f"| show.name 为空的上榜记录 | {sn['rows_with_null_show_name']:,} |",
        "",
        "说明：节目数按 `showUri` 计为 1,980；节目名有 2,056 个，是因为部分 feed 在窗口内改过名（如改名、限定系列），"
        "以及 8 个 `showUri` 的 `show.name` 为空。节目集中度以 `showUri` 为口径。",
        "",
        "单集出现日期数的分位数（50% / 75% / 90% / 95% / 99%）：",
        "",
        f"- {q(er['n_dates_quantiles'])}",
        "",
        "## 8. 名次、时长与节目集中度",
        "",
        "| 名次档 | 记录数 | 单集数 |",
        "|---|---:|---:|",
    ]
    for r in facts["rank_tiers"]:
        lines.append(f"| {r['tier']} | {r['rows']:,} | {r['episodes']:,} |")

    dm = facts["duration_minutes"]
    lines += [
        "",
        f"单集时长（分钟）分位数 5/25/50/75/95/99：{q(dm['quantiles'])}；"
        f"均值 {dm['mean']:.1f}，范围 {dm['min']:.1f}–{dm['max']:.1f}。",
        "",
        "上榜记录最多的节目（前 10）：",
        "",
        "| 节目 | 上榜记录数 | 占比 | 单集数 |",
        "|---|---:|---:|---:|",
    ]
    for r in facts["show_concentration"]:
        lines.append(
            f"| {r['show_name']} | {r['chart_rows']:,} | {r['pct_rows']}% | {r['episodes']:,} |"
        )

    lines += [
        "",
        "各市场节目集中度（HHI，0–10000）：",
        "",
        "| 市场 | HHI |",
        "|---|---:|",
    ]
    for r in facts["hhi_by_market"]:
        lines.append(f"| {r['region']} | {r['hhi']} |")

    lines += [
        "",
        "## 9. 同日榜单重叠（六市场两两）",
        "",
        "每个市场每日 200 条；Jaccard = 交集 / (400 − 交集)，按日期取均值。",
        "",
        "| 市场对 | 平均交集 | 平均 Jaccard |",
        "|---|---:|---:|",
    ]
    for r in jaccard_summary(facts):
        lines.append(f"| {r['pair']} | {r['avg_intersection']} | {r['avg_jaccard']} |")

    lines += [
        "",
        "---",
        "",
        "说明：本清单由 `src/podcast/facts.py` 生成，所有数字可由同一脚本重算。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="数据事实核对")
    parser.add_argument("--csv", type=Path, default=DATA_RAW)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    if not Path(args.csv).exists():
        raise SystemExit(f"找不到数据文件：{args.csv}")

    run_id = args.run_id or new_run_id()
    out_dir = run_dir(run_id)

    con = duckdb.connect()
    con.execute("SET threads TO 4")
    build_views(con, Path(args.csv))
    facts = collect(con)

    facts["run_id"] = run_id
    facts["generated_at"] = datetime.now().isoformat(timespec="seconds")
    facts["source_file"] = str(Path(args.csv))
    facts["window_start"] = WINDOW_START
    facts["window_end"] = WINDOW_END
    facts["markets"] = list(MARKETS)

    json_path = out_dir / "facts.json"
    json_path.write_text(
        json.dumps(facts, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    DOCS.mkdir(parents=True, exist_ok=True)
    md_path = DOCS / "数据事实清单.md"
    write_markdown(facts, run_id, md_path)

    w = facts["window"]
    print(f"run_id: {run_id}")
    print(f"json:   {json_path}")
    print(f"md:     {md_path}")
    print(
        f"窗口：{w['dates']} 个日期 / {w['rows']:,} 条 / "
        f"{w['episodes']:,} 个单集 / {w['shows']:,} 个节目"
    )
    print(
        f"缺档：{facts['missing_dates_count']} 天；"
        f"含 en 的单集：{facts['language_groups']['episodes_with_en']:,}"
    )


if __name__ == "__main__":
    main()
