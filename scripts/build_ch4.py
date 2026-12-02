"""生成第 4 章正文：把模板里的表格占位符替换为从 artifacts 直接生成的 Markdown 表格。

为什么要有这一步：论文要求数字不得手抄。表格里的数值全部从 analysis/ 下的 JSON 与 CSV
现算现取，避免转录错误；模板只写正文文字。

用法：
    .venv/bin/python scripts/build_ch4.py --run-id 20261201-stage1-136d6ea

输入：thesis/_第4章模板.md（可编辑的正文源文件）
输出：thesis/第4章_榜单格局与内容特征分析.md（生成物，每次运行覆盖）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.podcast.config import DATA_PROCESSED, MARKETS, PROJECT_ROOT  # noqa: E402

RUN_ID_DEFAULT = "20261201-stage1-136d6ea"
MARKET_ORDER = tuple(MARKETS)
FIGURE_NAMES = (
    "fig4_1_overlap_heatmap.png",
    "fig4_2_overlap_timeseries.png",
    "fig4_3_concentration.png",
    "fig4_4_observable_days.png",
    "fig4_5_duration.png",
    "fig4_6_rank_move.png",
)


def artifact_dir(run_id: str) -> Path:
    """返回已存在的 artifacts 运行目录；不使用 config.run_dir()，避免静默 mkdir。"""
    path = PROJECT_ROOT / "artifacts" / run_id
    if not path.is_dir():
        raise SystemExit(f"找不到 artifacts 运行目录：{path}")
    return path


def fmt(value: float, digits: int = 2) -> str:
    """四舍五入（ROUND_HALF_UP），避免 88.675 被 Python 格式化成 88.67。"""
    quant = Decimal(1).scaleb(-digits)
    return str(Decimal(str(value)).quantize(quant, rounding=ROUND_HALF_UP))


def pair_label(region_a: str, region_b: str) -> str:
    order = {market: index for index, market in enumerate(MARKET_ORDER)}
    first, second = sorted((region_a, region_b), key=order.__getitem__)
    return f"{first}-{second}"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table_4_1() -> str:
    rows = [
        (
            "同日榜单重叠",
            "两市场当日 Top200 集合的交集除以并集（Jaccard）",
            "260 个有效日期逐日计算后取均值；只在该日两市场都有数据时计算",
        ),
        (
            "Jaccard 离散度",
            "逐日 Jaccard 的样本标准差（ddof=1）",
            "按 15 个市场对分别报告，见表13",
        ),
        (
            "节目集中度 HHI",
            "各 `showUri` 占当日 200 个榜单位份额的平方和乘以 10,000",
            "市场-日口径为主；全窗口累计口径只作对照",
        ),
        (
            "头部节目份额 CR10",
            "份额最大的 10 个节目合计占比",
            "市场-日口径：先按日计算，再对 260 个有效日期取均值；另报全窗口口径",
        ),
        (
            "可观察在榜天数",
            "单集在窗口内出现过的有效日期数",
            "分别按 `episodeUri × 市场` 与 `episodeUri` 汇总",
        ),
        (
            "最长连续段",
            "日历相邻且前一日该市场有数据的连续天数",
            "缺档处截断，但截断不等于下榜",
        ),
        (
            "单集时长",
            "`duration_ms` 换算为分钟，排除为空或非正的记录",
            "榜单行与唯一单集两个分母，分别报告；小于 1 分钟保留并单独计数",
        ),
        (
            "排名变化",
            "数据集自带的 `chartRankMove` 标签",
            "前一日历日缺档时记为 UNKNOWN_GAP，不解释变化",
        ),
    ]
    lines = ["| 指标 | 定义 | 本章采用的口径 |", "|---|---|---|"]
    lines.extend(f"| {name} | {definition} | {caliber} |" for name, definition, caliber in rows)
    return "\n".join(lines)


def table_4_2(pairs: pd.DataFrame) -> str:
    ordered = pairs.copy()
    ordered["pair"] = [
        pair_label(a, b) for a, b in zip(ordered["region_a"], ordered["region_b"])
    ]
    ordered = ordered.sort_values("mean_jaccard", ascending=False)
    lines = [
        "| 市场对 | 平均交集 | 平均 Jaccard | 标准差 | 中位数 | 最小值 | 最大值 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ordered.itertuples():
        lines.append(
            f"| {row.pair} | {row.mean_intersection:.1f} | "
            f"{row.mean_jaccard:.4f} | {row.std_jaccard:.4f} | "
            f"{row.median_jaccard:.4f} | {row.min_jaccard:.4f} | {row.max_jaccard:.4f} |"
        )
    return "\n".join(lines)


def table_4_3(concentration: pd.DataFrame, summary: dict) -> str:
    full_hhi = summary["concentration"]["full_window_hhi"]
    full_cr10 = summary["concentration"]["full_window_cr10"]
    by_market = concentration.set_index("region")
    lines = [
        "| 市场 | HHI（市场-日） | 中位数 | 最小值 | 最大值 | CR10（市场-日） | HHI（全窗口） | CR10（全窗口） |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for market in MARKET_ORDER:
        row = by_market.loc[market]
        lines.append(
            f"| {market} | {fmt(row['mean_hhi'])} | {fmt(row['median_hhi'])} | "
            f"{fmt(row['min_hhi'])} | {fmt(row['max_hhi'])} | "
            f"{fmt(row['mean_cr10'] * 100)}% | {fmt(full_hhi[market])} | "
            f"{fmt(full_cr10[market] * 100)}% |"
        )
    return "\n".join(lines)


def table_4_4(summary: dict) -> str:
    em = summary["runs"]["episode_market"]
    ep = summary["runs"]["episode"]

    def share(value: float) -> str:
        return f"{value * 100:.2f}%"

    rows = [
        ("单位数", f"{em['n']:,}", f"{ep['n']:,}"),
        ("均值（天）", f"{em['observable_days']['mean']:.2f}", f"{ep['observable_days']['mean']:.2f}"),
        ("中位数（天）", f"{em['observable_days']['median']:.0f}", f"{ep['observable_days']['median']:.0f}"),
        ("第 90 百分位", f"{em['observable_days']['p90']:.0f}", f"{ep['observable_days']['p90']:.0f}"),
        ("第 95 百分位", f"{em['observable_days']['p95']:.0f}", f"{ep['observable_days']['p95']:.0f}"),
        ("第 99 百分位", f"{em['observable_days']['p99']:.0f}", f"{ep['observable_days']['p99']:.0f}"),
        ("最大值", f"{em['observable_days']['max']:.0f}", f"{ep['observable_days']['max']:.0f}"),
        ("只出现 1 天", share(em["share_1_day"]), share(ep["share_1_day"])),
        ("在榜 ≥ 7 天", share(em["share_ge_7_days"]), share(ep["share_ge_7_days"])),
        ("在榜 ≥ 30 天", share(em["share_ge_30_days"]), share(ep["share_ge_30_days"])),
        ("最长连续段（天）", f"{em['max_run_observed']:.0f}", f"{ep['max_run_observed']:.0f}"),
    ]
    lines = ["| 指标 | 单集×市场 | 单集 |", "|---|---:|---:|"]
    lines.extend(f"| {name} | {a} | {b} |" for name, a, b in rows)
    return "\n".join(lines)


def table_4_5(
    summary: dict,
    unique_duration: dict,
    total_rows: int,
    total_episodes: int,
) -> str:
    rows_data = summary["duration"]["chart_rows"]
    unique = summary["duration"]["unique_episodes"]
    excluded = summary["duration"]["excluded"]
    rows = [
        ("原始记录数", f"{total_rows:,}", f"{total_episodes:,}"),
        ("有效记录数", f"{rows_data['n']:,}", f"{unique['n']:,}"),
        ("`duration_ms` 为空（排除）", f"{excluded['null_duration_rows']}", f"{unique_duration['null']}"),
        ("小于 1 分钟（保留，单独计数）", f"{excluded['under_1min_rows']}", f"{unique_duration['under_1min']}"),
        ("均值（分钟）", fmt(rows_data["mean_min"]), fmt(unique["mean_min"])),
        ("中位数（分钟）", fmt(rows_data["median_min"]), fmt(unique["median_min"])),
        ("第 90 百分位", fmt(rows_data["p90"]), fmt(unique["p90"])),
        ("第 95 百分位", fmt(rows_data["p95"]), fmt(unique["p95"])),
        ("第 99 百分位", fmt(rows_data["p99"]), fmt(unique["p99"])),
        ("最大值", fmt(rows_data["max"]), fmt(unique["max"])),
    ]
    lines = ["| 统计量 | 榜单行 | 唯一单集 |", "|---|---:|---:|"]
    lines.extend(f"| {name} | {a} | {b} |" for name, a, b in rows)
    return "\n".join(lines)


def table_4_6(rank_move: pd.DataFrame, total_rows: int) -> str:
    by_market = rank_move.set_index("region")
    columns = ("DOWN", "NEW", "UP", "UNCHANGED", "UNKNOWN_GAP")
    lines = [
        "| 市场 | DOWN | NEW | UP | UNCHANGED | UNKNOWN_GAP | 合计 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    totals = {col: 0 for col in columns}
    for market in MARKET_ORDER:
        row = by_market.loc[market]
        values = [int(row[col]) for col in columns]
        for col, value in zip(columns, values):
            totals[col] += value
        lines.append(f"| {market} | " + " | ".join(f"{v:,}" for v in values) + f" | {sum(values):,} |")
    lines.append(
        "| 合计 | "
        + " | ".join(f"{totals[col]:,}" for col in columns)
        + f" | {sum(totals.values()):,} |"
    )
    shares = [fmt(totals[col] / total_rows * 100) + "%" for col in columns]
    lines.append("| 占比 | " + " | ".join(shares) + " | 100.00% |")
    return "\n".join(lines)


def order_share(pairs_daily: pd.DataFrame) -> dict:
    """四个代表市场对在多少个日期保持 us-ca >= au-nz >= gb-ie >= us-ie。"""
    daily = pairs_daily.copy()
    daily["pair"] = [pair_label(a, b) for a, b in zip(daily["region_a"], daily["region_b"])]
    pivot = daily.pivot(index="chart_date", columns="pair", values="jaccard").sort_index()
    representative = ["us-ca", "au-nz", "gb-ie", "us-ie"]
    sub = pivot[representative].dropna()
    ordered = (
        (sub["us-ca"] >= sub["au-nz"])
        & (sub["au-nz"] >= sub["gb-ie"])
        & (sub["gb-ie"] >= sub["us-ie"])
    )
    n_dates = int(len(sub))
    n_ordered = int(ordered.sum())
    return {"n_dates": n_dates, "n_ordered": n_ordered, "share": n_ordered / n_dates}


def rank_breakdown(rank_summary: dict) -> dict:
    raw = rank_summary["dataset_move_counts"]
    new_non_gap = rank_summary["new_with_prev_episode_present"] + rank_summary["new_with_prev_episode_absent"]
    new_gap = raw["NEW"] - new_non_gap
    unknown_gap = rank_summary["unknown_gap_rows"]
    gap_udc = unknown_gap - new_gap
    non_gap_udc = (raw["DOWN"] + raw["UP"] + raw["UNCHANGED"]) - gap_udc
    return {
        "raw": raw,
        "new_non_gap": new_non_gap,
        "new_gap": new_gap,
        "unknown_gap": unknown_gap,
        "gap_udc": gap_udc,
        "non_gap_udc": non_gap_udc,
    }


def unique_duration_counts(parquet: Path) -> dict:
    if not parquet.is_file():
        raise SystemExit(f"找不到清洗后的单集目录：{parquet}")
    frame = pd.read_parquet(parquet, columns=["duration_ms"])
    duration = frame["duration_ms"]
    valid = duration[duration > 0]
    return {
        "n": int(len(frame)),
        "null": int(duration.isna().sum()),
        "valid": int((duration > 0).sum()),
        "under_1min": int((duration < 60_000).sum()),
        "median_min": float((valid / 60_000).median()),
    }


def load_inputs(run_id: str) -> dict:
    analysis = artifact_dir(run_id) / "analysis"
    required = (
        "analysis_summary.json",
        "overlap_summary.csv",
        "overlap_pairs.csv",
        "concentration_by_market.csv",
        "rank_move_by_market.csv",
        "rank_move_summary.json",
    )
    for name in required:
        if not (analysis / name).is_file():
            raise SystemExit(f"缺少分析产物：{analysis / name}")

    summary = json.loads((analysis / "analysis_summary.json").read_text(encoding="utf-8"))
    rank_summary = json.loads((analysis / "rank_move_summary.json").read_text(encoding="utf-8"))
    pairs = pd.read_csv(analysis / "overlap_summary.csv")
    pairs_daily = pd.read_csv(analysis / "overlap_pairs.csv")
    concentration = pd.read_csv(analysis / "concentration_by_market.csv")
    rank_move = pd.read_csv(analysis / "rank_move_by_market.csv")
    unique_duration = unique_duration_counts(DATA_PROCESSED / "episodes_clean.parquet")

    if summary["chart_rows"] != 312_000:
        raise SystemExit(f"榜单记录数不符：{summary['chart_rows']}")
    if summary["overlap"]["n_pairs"] != 15 or summary["overlap"]["n_dates"] != 260:
        raise SystemExit("重叠汇总的市场对数或日期数不符")
    if len(pairs) != 15 or len(pairs_daily) != 3_900:
        raise SystemExit(f"重叠明细行数不符：summary {len(pairs)}，daily {len(pairs_daily)}")
    if set(pairs["region_a"]) | set(pairs["region_b"]) != set(MARKET_ORDER):
        raise SystemExit("重叠明细的市场集合与六市场不符")
    if unique_duration["valid"] != summary["duration"]["unique_episodes"]["n"]:
        raise SystemExit(
            f"唯一单集有效时长数不符：{unique_duration['valid']} "
            f"vs {summary['duration']['unique_episodes']['n']}"
        )

    return {
        "run_id": run_id,
        "summary": summary,
        "rank_summary": rank_summary,
        "pairs": pairs,
        "pairs_daily": pairs_daily,
        "concentration": concentration,
        "rank_move": rank_move,
        "unique_duration": unique_duration,
    }


def build_blocks(inputs: dict) -> dict[str, str]:
    summary = inputs["summary"]
    total_rows = summary["chart_rows"]
    total_episodes = summary["runs"]["episode"]["n"]
    return {
        "{{TABLE_4_1}}": table_4_1(),
        "{{TABLE_4_2}}": table_4_2(inputs["pairs"]),
        "{{TABLE_4_3}}": table_4_3(inputs["concentration"], summary),
        "{{TABLE_4_4}}": table_4_4(summary),
        "{{TABLE_4_5}}": table_4_5(
            summary, inputs["unique_duration"], total_rows, total_episodes
        ),
        "{{TABLE_4_6}}": table_4_6(inputs["rank_move"], total_rows),
    }


def build_scalars(inputs: dict) -> dict[str, str]:
    order = order_share(inputs["pairs_daily"])
    return {
        "{{ORDER_SHARE}}": f"{order['share'] * 100:.1f}%（{order['n_ordered']}/{order['n_dates']}）",
    }


def copy_figures(src_dir: Path, dst_dir: Path) -> list[Path]:
    missing = [name for name in FIGURE_NAMES if not (src_dir / name).is_file()]
    if missing:
        raise SystemExit(f"缺少第 4 章图片：{missing}；请先运行 make_figures_ch4.py")
    too_small = [name for name in FIGURE_NAMES if (src_dir / name).stat().st_size < 10_000]
    if too_small:
        raise SystemExit(f"第 4 章图片过小，疑似生成失败：{too_small}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in FIGURE_NAMES:
        source = src_dir / name
        target = dst_dir / name
        target.write_bytes(source.read_bytes())
        if sha256(source) != sha256(target):
            raise SystemExit(f"图片复制后哈希不一致：{name}")
        copied.append(target)
    return copied


def main() -> None:
    parser = argparse.ArgumentParser(description="生成第 4 章正文（表格由 artifacts 现算）")
    parser.add_argument("--run-id", default=RUN_ID_DEFAULT)
    args = parser.parse_args()

    inputs = load_inputs(args.run_id)
    blocks = build_blocks(inputs)
    scalars = build_scalars(inputs)

    template = PROJECT_ROOT / "thesis" / "_第4章模板.md"
    if not template.exists():
        raise SystemExit(f"找不到模板：{template}")
    text = template.read_text(encoding="utf-8")
    text = re.sub(r"<!--BUILD_NOTE-->.*?<!--/BUILD_NOTE-->\n*", "", text, flags=re.S)

    expected = {**blocks, **scalars}
    missing = [key for key in expected if key not in text]
    if missing:
        raise SystemExit(f"模板缺少占位符：{missing}")
    for key, value in expected.items():
        text = text.replace(key, value)

    remaining = [p for p in re.findall(r"\{\{[^}]+\}\}", text) if not p.startswith("{{EQ:")]
    if remaining:
        raise SystemExit(f"生成后仍有未替换的占位符：{remaining}")

    out = PROJECT_ROOT / "thesis" / "第4章_榜单格局与内容特征分析.md"
    out.write_text(text, encoding="utf-8")
    print(f"已生成 {out}")
    for key, block in blocks.items():
        print(f"  {key} -> {len(block.splitlines())} 行")
    for key, value in scalars.items():
        print(f"  {key} -> {value}")

    copied = copy_figures(
        artifact_dir(args.run_id) / "figures_ch4", PROJECT_ROOT / "thesis" / "figures"
    )
    for path in copied:
        print(f"  图片 -> {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
