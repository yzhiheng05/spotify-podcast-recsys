"""生成论文第 4 章图表（英文坐标轴，中文图注在论文中写）。

复用 scripts/make_figures.py 的 rcParams、配色与六个绘图函数，但输出到
artifacts/<run_id>/figures_ch4/，不覆盖已冻结的 artifacts/<run_id>/figures/；
正文构建脚本负责把图片复制到 thesis/figures/。

用法：
    .venv/bin/python scripts/make_figures_ch4.py --run-id 20261201-stage1-136d6ea
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import make_figures as base  # noqa: E402
from src.podcast.config import DATA_PROCESSED, PROJECT_ROOT  # noqa: E402

RUN_ID_DEFAULT = "20261201-stage1-136d6ea"
FIGURE_NAMES = (
    "fig4_1_overlap_heatmap.png",
    "fig4_2_overlap_timeseries.png",
    "fig4_3_concentration.png",
    "fig4_4_observable_days.png",
    "fig4_5_duration.png",
    "fig4_6_rank_move.png",
)


def artifact_dir(run_id: str) -> Path:
    path = PROJECT_ROOT / "artifacts" / run_id
    if not path.is_dir():
        raise SystemExit(f"找不到 artifacts 运行目录：{path}")
    return path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="生成第 4 章图表")
    parser.add_argument("--run-id", default=RUN_ID_DEFAULT)
    args = parser.parse_args()

    analysis = artifact_dir(args.run_id) / "analysis"
    out = artifact_dir(args.run_id) / "figures_ch4"
    out.mkdir(parents=True, exist_ok=True)

    pairs_daily = pd.read_csv(analysis / "overlap_pairs.csv")
    pairs_summary = pd.read_csv(analysis / "overlap_summary.csv")
    concentration = pd.read_csv(analysis / "concentration_by_market.csv")
    history = pd.read_csv(analysis / "episode_history.csv")
    rank = pd.read_csv(analysis / "rank_move_by_market.csv")

    print(f"输出目录: {out}")
    base.overlap_heatmap(pairs_summary, out)
    base.overlap_timeseries(pairs_daily, out)
    base.concentration(concentration, out)
    base.observable_days(history, out)
    base.duration(out)
    base.rank_move(rank, out)

    missing = [name for name in FIGURE_NAMES if not (out / name).is_file()]
    if missing:
        raise SystemExit(f"图表生成失败，缺少：{missing}")

    parquet = DATA_PROCESSED / "episodes_clean.parquet"
    duration = pd.read_parquet(parquet, columns=["duration_ms"])["duration_ms"]
    valid = duration[duration > 0]
    truncated = valid[valid <= 240 * 60_000]
    meta = {
        "run_id": args.run_id,
        "inputs": {
            "analysis_dir": str(analysis),
            "episodes_parquet": str(parquet),
            "episodes_parquet_sha256": sha256(parquet),
        },
        "duration": {
            "unique_n": int(len(valid)),
            "unique_median_min": float((valid / 60_000).median()),
            "truncate_min": 240,
            "truncated_median_min": float((truncated / 60_000).median()),
        },
        "figures": {name: sha256(out / name) for name in FIGURE_NAMES},
    }
    (out / "figures_ch4.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"  figures_ch4.json -> {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
