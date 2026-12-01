"""榜单结构分析：重叠度、集中度、在榜天数、时长、排名变化。

用法：
    .venv/bin/python scripts/analyze.py --run-id 20261201-stage1-136d6ea
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.podcast.analysis.core import (  # noqa: E402
    chart_runs,
    duration_stats,
    dump_json,
    load_chart,
    market_overlap,
    rank_movement,
    show_concentration,
)
from src.podcast.config import new_run_id, run_dir  # noqa: E402
from src.podcast.db import connect  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    run_id = args.run_id or new_run_id()
    out = run_dir(run_id) / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    conn = connect()
    chart = load_chart(conn)
    conn.close()

    pairs, pair_summary, overlap = market_overlap(chart)
    conc_market, conc_date, top_shows, concentration = show_concentration(chart)
    runs_market, runs_overall, runs = chart_runs(chart)
    dur_market, duration = duration_stats(chart)
    rank_market, rank = rank_movement(chart)

    pairs.to_csv(out / "overlap_pairs.csv", index=False, encoding="utf-8")
    pair_summary.to_csv(out / "overlap_summary.csv", index=False, encoding="utf-8")
    conc_market.to_csv(out / "concentration_by_market.csv", index=False, encoding="utf-8")
    conc_date.to_csv(out / "concentration_by_date.csv", index=False, encoding="utf-8")
    top_shows.to_csv(out / "top_shows_by_market.csv", index=False, encoding="utf-8")
    runs_market.to_csv(out / "episode_market_history.csv", index=False, encoding="utf-8")
    runs_overall.to_csv(out / "episode_history.csv", index=False, encoding="utf-8")
    dur_market.to_csv(out / "duration_by_market.csv", index=False, encoding="utf-8")
    rank_market.to_csv(out / "rank_move_by_market.csv", index=False, encoding="utf-8")

    dump_json(out / "overlap_summary.json", overlap)
    dump_json(out / "concentration_summary.json", concentration)
    dump_json(out / "runs_summary.json", runs)
    dump_json(out / "duration_summary.json", duration)
    dump_json(out / "rank_move_summary.json", rank)

    summary = {
        "run_id": run_id,
        "chart_rows": int(len(chart)),
        "dates": int(chart["chart_date"].nunique()),
        "markets": sorted(chart["region"].unique().tolist()),
        "overlap": overlap,
        "concentration": concentration,
        "runs": runs,
        "duration": duration,
        "rank_move": rank,
    }
    dump_json(out / "analysis_summary.json", summary)

    print(f"run_id: {run_id}")
    print(f"输出目录: {out}")
    print(f"榜单 {len(chart):,} 行 / {chart['chart_date'].nunique()} 个日期")
    print(f"同日重叠平均 Jaccard：{overlap['mean_jaccard']}")
    print("各市场 HHI：" + ", ".join(
        f"{r['region']}={r['mean_hhi']}" for r in concentration["by_market"]
    ))
    print(
        "单集在榜天数中位数："
        f"{runs['episode']['observable_days']['median']}，"
        f"最大连续段中位数 {runs['episode']['max_run']['median']}，"
        f"只出现 1 天的比例 {runs['episode']['share_1_day']}"
    )
    print(
        "时长中位数（分钟）："
        f"{duration['unique_episodes']['median_min']}（唯一单集） / "
        f"{duration['chart_rows']['median_min']}（榜单行）"
    )
    print(
        f"排名变化：前一日缺档 {rank['unknown_gap_rows']:,} 行；"
        f"数据集 NEW 中前一日仍在榜 {rank['new_with_prev_episode_present']:,} 行（重新上榜）"
    )


if __name__ == "__main__":
    main()
