"""榜单结构分析：同日重叠、节目集中度、在榜天数与连续段、时长、排名变化。

所有函数只依赖内存中的 chart DataFrame，便于测试与复算。
口径见 docs/实验协议.md 第 1、2 节。
"""

from __future__ import annotations

import json
from datetime import timedelta
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import MARKETS


CHART_SQL = """
SELECT
    c.chart_date,
    c.region,
    c.`rank`,
    c.rank_move,
    c.episode_uri,
    c.show_uri,
    s.show_name,
    e.episode_name,
    c.duration_ms
FROM chart_entries c
JOIN episodes e ON e.episode_uri = c.episode_uri
LEFT JOIN shows s ON s.show_uri = c.show_uri
"""


def load_chart(conn) -> pd.DataFrame:
    cur = conn.cursor()
    cur.execute(CHART_SQL)
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()
    df = pd.DataFrame(rows, columns=cols)
    df["chart_date"] = pd.to_datetime(df["chart_date"]).dt.date
    df["rank"] = df["rank"].astype(int)
    df["duration_ms"] = df["duration_ms"].astype(float)
    return df


def dump_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def _dist(series: pd.Series) -> dict[str, Any]:
    arr = np.asarray(series, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return {"n": 0}
    return {
        "n": int(len(arr)),
        "mean": round(float(arr.mean()), 4),
        "median": round(float(np.median(arr)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
        "max": round(float(arr.max()), 4),
        "min": round(float(arr.min()), 4),
    }


# ---------------------------------------------------------------------------
# 1. 同日榜单重叠
# ---------------------------------------------------------------------------
def market_overlap(chart: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rows: list[dict[str, Any]] = []
    for date, group in chart.groupby("chart_date", sort=True):
        sets = {
            market: set(group.loc[group["region"] == market, "episode_uri"])
            for market in MARKETS
        }
        for a, b in combinations(MARKETS, 2):
            inter = len(sets[a] & sets[b])
            union = len(sets[a] | sets[b])
            rows.append(
                {
                    "chart_date": date,
                    "region_a": a,
                    "region_b": b,
                    "n_a": len(sets[a]),
                    "n_b": len(sets[b]),
                    "intersection": inter,
                    "jaccard": round(inter / union, 6) if union else None,
                }
            )
    pairs = pd.DataFrame(rows)

    summary = (
        pairs.groupby(["region_a", "region_b"])
        .agg(
            n_dates=("jaccard", "size"),
            mean_intersection=("intersection", "mean"),
            mean_jaccard=("jaccard", "mean"),
            median_jaccard=("jaccard", "median"),
            std_jaccard=("jaccard", "std"),
            min_jaccard=("jaccard", "min"),
            max_jaccard=("jaccard", "max"),
        )
        .reset_index()
    )
    for col in [
        "mean_intersection",
        "mean_jaccard",
        "median_jaccard",
        "std_jaccard",
        "min_jaccard",
        "max_jaccard",
    ]:
        summary[col] = summary[col].round(4)

    overall = {
        "n_dates": int(pairs["chart_date"].nunique()),
        "n_pairs": int(len(summary)),
        "mean_jaccard": round(float(pairs["jaccard"].mean()), 4),
        "pairs": summary.to_dict(orient="records"),
    }
    return pairs, summary, overall


# ---------------------------------------------------------------------------
# 2. 节目集中度
# ---------------------------------------------------------------------------
def show_concentration(
    chart: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    counts = (
        chart.groupby(["chart_date", "region", "show_uri"], dropna=False)
        .size()
        .reset_index(name="rows")
    )
    totals = counts.groupby(["chart_date", "region"])["rows"].transform("sum")
    counts["share"] = counts["rows"] / totals

    hhi = (
        counts.groupby(["chart_date", "region"])["share"]
        .apply(lambda s: float((s**2).sum() * 10000))
        .rename("hhi")
        .reset_index()
    )
    top1 = (
        counts.groupby(["chart_date", "region"])["share"]
        .max()
        .rename("top1_share")
        .reset_index()
    )
    n_shows = (
        counts.groupby(["chart_date", "region"])["show_uri"]
        .nunique()
        .rename("n_shows")
        .reset_index()
    )
    cr10 = (
        counts.sort_values(["chart_date", "region", "share"], ascending=[True, True, False])
        .groupby(["chart_date", "region"])
        .head(10)
        .groupby(["chart_date", "region"])["share"]
        .sum()
        .rename("cr10")
        .reset_index()
    )
    by_date = (
        hhi.merge(top1, on=["chart_date", "region"])
        .merge(n_shows, on=["chart_date", "region"])
        .merge(cr10, on=["chart_date", "region"])
    )

    by_market = (
        by_date.groupby("region")
        .agg(
            n_dates=("hhi", "size"),
            mean_hhi=("hhi", "mean"),
            median_hhi=("hhi", "median"),
            min_hhi=("hhi", "min"),
            max_hhi=("hhi", "max"),
            mean_cr10=("cr10", "mean"),
            mean_top1_share=("top1_share", "mean"),
            mean_n_shows=("n_shows", "mean"),
        )
        .reset_index()
    )
    for col in [c for c in by_market.columns if c not in ("region", "n_dates")]:
        by_market[col] = by_market[col].round(4)

    show_rows = (
        counts.groupby(["region", "show_uri"])["rows"].sum().reset_index(name="chart_rows")
    )
    show_rows["share_pct"] = (
        show_rows["chart_rows"]
        / show_rows.groupby("region")["chart_rows"].transform("sum")
        * 100
    ).round(2)
    names = (
        chart.dropna(subset=["show_name"])
        .groupby("show_uri")["show_name"]
        .first()
        .rename("show_name")
    )
    show_rows = show_rows.merge(names, left_on="show_uri", right_index=True, how="left")
    top_shows = (
        show_rows.sort_values(["region", "chart_rows"], ascending=[True, False])
        .groupby("region")
        .head(20)
        .reset_index(drop=True)
    )

    full = (
        counts.groupby(["region", "show_uri"])["rows"]
        .sum()
        .reset_index(name="chart_rows")
    )
    full["share"] = full["chart_rows"] / full.groupby("region")["chart_rows"].transform("sum")
    full_hhi = full.groupby("region")["share"].apply(
        lambda s: round(float((s**2).sum() * 10000), 2)
    )
    full_cr10 = (
        full.sort_values(["region", "share"], ascending=[True, False])
        .groupby("region")
        .head(10)
        .groupby("region")["share"]
        .sum()
        .round(4)
    )

    overall = {
        "definition": "HHI/CR10 先按市场-日计算，再对 260 个有效日期取均值；全窗口口径另列。",
        "n_market_dates": int(len(by_date)),
        "mean_hhi": round(float(by_date["hhi"].mean()), 2),
        "mean_cr10": round(float(by_date["cr10"].mean()), 4),
        "mean_top1_share": round(float(by_date["top1_share"].mean()), 4),
        "full_window_hhi": full_hhi.to_dict(),
        "full_window_cr10": full_cr10.to_dict(),
        "by_market": by_market.to_dict(orient="records"),
    }
    return by_market, by_date, top_shows, overall


# ---------------------------------------------------------------------------
# 3. 可观察在榜天数与连续在榜段
# ---------------------------------------------------------------------------
def _run_lengths(dates: list, present: set) -> list[int]:
    if not dates:
        return []
    runs: list[int] = []
    current = 1
    for prev, curr in zip(dates, dates[1:]):
        if (prev + timedelta(days=1)) in present and curr == prev + timedelta(days=1):
            current += 1
        else:
            runs.append(current)
            current = 1
    runs.append(current)
    return runs


def chart_runs(chart: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    present = {
        region: set(group["chart_date"].unique())
        for region, group in chart.groupby("region")
    }
    present_any = set(chart["chart_date"].unique())

    market_rows: list[dict[str, Any]] = []
    for (episode_uri, region), group in chart.groupby(
        ["episode_uri", "region"], sort=False
    ):
        dates = sorted(group["chart_date"].unique())
        runs = _run_lengths(dates, present[region])
        market_rows.append(
            {
                "episode_uri": episode_uri,
                "region": region,
                "observable_days": len(dates),
                "max_run": max(runs),
                "n_runs": len(runs),
                "best_rank": int(group["rank"].min()),
                "mean_rank": round(float(group["rank"].mean()), 2),
                "first_seen": dates[0],
                "last_seen": dates[-1],
            }
        )
    by_market = pd.DataFrame(market_rows)

    overall_rows: list[dict[str, Any]] = []
    for episode_uri, group in chart.groupby("episode_uri", sort=False):
        dates = sorted(group["chart_date"].unique())
        runs = _run_lengths(dates, present_any)
        overall_rows.append(
            {
                "episode_uri": episode_uri,
                "observable_days": len(dates),
                "max_run": max(runs),
                "n_runs": len(runs),
                "n_markets": int(group["region"].nunique()),
                "best_rank": int(group["rank"].min()),
                "mean_rank": round(float(group["rank"].mean()), 2),
                "first_seen": dates[0],
                "last_seen": dates[-1],
            }
        )
    overall_df = pd.DataFrame(overall_rows)

    def summarize(df: pd.DataFrame, label: str) -> dict[str, Any]:
        days = df["observable_days"]
        return {
            "unit": label,
            "n": int(len(df)),
            "observable_days": _dist(days),
            "max_run": _dist(df["max_run"]),
            "n_runs": _dist(df["n_runs"]),
            "share_1_day": round(float((days == 1).mean()), 4),
            "share_ge_7_days": round(float((days >= 7).mean()), 4),
            "share_ge_30_days": round(float((days >= 30).mean()), 4),
            "max_observable_days": int(days.max()),
            "max_run_observed": int(df["max_run"].max()),
        }

    summary = {
        "episode_market": summarize(by_market, "episode-market"),
        "episode": summarize(overall_df, "episode"),
    }
    return by_market, overall_df, summary


# ---------------------------------------------------------------------------
# 4. 时长
# ---------------------------------------------------------------------------
def duration_stats(chart: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows: list[dict[str, Any]] = []
    for market, group in chart.groupby("region"):
        minutes = group.loc[group["duration_ms"] > 0, "duration_ms"] / 60000.0
        rows.append(
            {
                "region": market,
                "chart_rows": int(len(group)),
                "valid_rows": int(len(minutes)),
                "mean_min": round(float(minutes.mean()), 2),
                "median_min": round(float(minutes.median()), 2),
                "p05_min": round(float(np.percentile(minutes, 5)), 2),
                "p25_min": round(float(np.percentile(minutes, 25)), 2),
                "p75_min": round(float(np.percentile(minutes, 75)), 2),
                "p95_min": round(float(np.percentile(minutes, 95)), 2),
                "p99_min": round(float(np.percentile(minutes, 99)), 2),
                "max_min": round(float(minutes.max()), 2),
            }
        )
    by_market = pd.DataFrame(rows)

    unique = chart.groupby("episode_uri")["duration_ms"].first()
    unique_valid = unique[unique > 0] / 60000.0
    chart_valid = chart.loc[chart["duration_ms"] > 0, "duration_ms"] / 60000.0
    summary = {
        "chart_rows": {
            **_dist(chart_valid),
            "mean_min": round(float(chart_valid.mean()), 2),
            "median_min": round(float(chart_valid.median()), 2),
        },
        "unique_episodes": {
            **_dist(unique_valid),
            "mean_min": round(float(unique_valid.mean()), 2),
            "median_min": round(float(unique_valid.median()), 2),
        },
        "excluded": {
            "null_duration_rows": int(chart["duration_ms"].isna().sum()),
            "nonpositive_rows": int((chart["duration_ms"] <= 0).sum()),
            "under_1min_rows": int((chart["duration_ms"] < 60000).sum()),
            "over_24h_rows": int((chart["duration_ms"] > 86400000).sum()),
        },
    }
    return by_market, summary


# ---------------------------------------------------------------------------
# 5. 排名变化
# ---------------------------------------------------------------------------
def rank_movement(chart: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """排名变化。

    采用数据集的 chartRankMove 标签；若前一日历日在该市场缺档，
    则该行记为 UNKNOWN_GAP，不解释排名变化。
    另统计数据集 NEW 中“前一日仍在榜”的情况（重新上榜口径）。
    """
    present = {
        region: set(group["chart_date"].unique())
        for region, group in chart.groupby("region")
    }
    rows: list[dict[str, Any]] = []
    for (episode_uri, region), group in chart.groupby(
        ["episode_uri", "region"], sort=False
    ):
        dates = sorted(group["chart_date"].unique())
        rank_by_date = group.set_index("chart_date")["rank"].to_dict()
        move_by_date = group.set_index("chart_date")["rank_move"].to_dict()
        for date in dates:
            prev_day = date - timedelta(days=1)
            gap = prev_day not in present[region]
            prev_present = (not gap) and (prev_day in rank_by_date)
            delta = (
                rank_by_date[prev_day] - rank_by_date[date] if prev_present else None
            )
            rows.append(
                {
                    "region": region,
                    "dataset_move": move_by_date[date],
                    "computed_move": "UNKNOWN_GAP" if gap else move_by_date[date],
                    "gap": gap,
                    "prev_episode_present": prev_present,
                    "rank_delta": delta,
                }
            )
    df = pd.DataFrame(rows)
    by_market = (
        pd.crosstab(df["region"], df["computed_move"])
        .reindex(index=list(MARKETS), fill_value=0)
        .reset_index()
    )

    non_gap = df[~df["gap"]]
    sub = non_gap[
        non_gap["prev_episode_present"]
        & non_gap["dataset_move"].isin(["UP", "DOWN", "UNCHANGED"])
    ].copy()
    sub["delta_move"] = np.where(
        sub["rank_delta"] > 0, "UP", np.where(sub["rank_delta"] < 0, "DOWN", "UNCHANGED")
    )
    label_delta_mismatch = int((sub["dataset_move"] != sub["delta_move"]).sum())

    new_prev_present = int(
        (non_gap["dataset_move"].eq("NEW") & non_gap["prev_episode_present"]).sum()
    )
    new_prev_absent = int(
        (non_gap["dataset_move"].eq("NEW") & ~non_gap["prev_episode_present"]).sum()
    )

    summary = {
        "definition": "采用数据集 chartRankMove；前一日历日缺档记为 UNKNOWN_GAP；NEW 包含重新上榜。",
        "rows": int(len(df)),
        "unknown_gap_rows": int(df["gap"].sum()),
        "dataset_move_counts": df["dataset_move"].value_counts().to_dict(),
        "new_with_prev_episode_present": new_prev_present,
        "new_with_prev_episode_absent": new_prev_absent,
        "label_vs_rank_delta_mismatch_rows": label_delta_mismatch,
        "label_vs_rank_delta_mismatch_share": round(
            float(label_delta_mismatch / len(sub)), 4
        )
        if len(sub)
        else None,
        "by_market": by_market.to_dict(orient="records"),
    }
    return by_market, summary
