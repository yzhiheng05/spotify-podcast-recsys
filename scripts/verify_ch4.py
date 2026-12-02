"""核对第 4 章正文里的数字与 artifacts 是否一致。

两类检查：
1. 表格完整性：用与 build_ch4.py 相同的 build_blocks 重新生成六张表，逐字确认文中表格与现算结果一致。
2. 正文断言：把正文中会出现的数字写成带上下文的断言，每条都从 artifacts 现场取值比对；
   断言前先去掉表格行，避免「表里对、正文错」被表格里的同一个数字掩盖。

用法：
    .venv/bin/python scripts/verify_ch4.py --run-id 20261201-stage1-136d6ea
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_ch4 import (  # noqa: E402
    FIGURE_NAMES,
    RUN_ID_DEFAULT,
    build_blocks,
    build_scalars,
    fmt,
    load_inputs,
    order_share,
    pair_label,
    rank_breakdown,
    sha256,
)
from src.podcast.config import DATA_PROCESSED, PROJECT_ROOT  # noqa: E402

CH = PROJECT_ROOT / "thesis" / "第4章_榜单格局与内容特征分析.md"
FIG_DIR = PROJECT_ROOT / "thesis" / "figures"


def prose_only(markdown: str) -> str:
    """去掉 Markdown 表格行，只保留正文。"""
    return "\n".join(
        line for line in markdown.splitlines() if not line.lstrip().startswith("|")
    )


def data_rows(block: str) -> int:
    lines = [line for line in block.splitlines() if line.startswith("|")]
    return len(lines) - 2


def main() -> None:
    parser = argparse.ArgumentParser(description="核对第 4 章正文")
    parser.add_argument("--run-id", default=RUN_ID_DEFAULT)
    args = parser.parse_args()

    inputs = load_inputs(args.run_id)
    summary = inputs["summary"]
    rank_summary = inputs["rank_summary"]
    pairs = inputs["pairs"]
    pairs_daily = inputs["pairs_daily"]
    concentration = inputs["concentration"]
    rank_move = inputs["rank_move"]
    unique_duration = inputs["unique_duration"]

    text = CH.read_text(encoding="utf-8")
    prose = prose_only(text)
    failures: list[str] = []
    checks = 0

    def expect(label: str, needle: str, haystack: str = prose) -> None:
        nonlocal checks
        checks += 1
        if needle not in haystack:
            failures.append(f"{label}：正文未出现 {needle!r}")

    def expect_absent(label: str, needle: str, haystack: str = prose) -> None:
        nonlocal checks
        checks += 1
        if needle in haystack:
            failures.append(f"{label}：正文不应出现 {needle!r}")

    # ---------- 1. 表格完整性 ----------
    blocks = build_blocks(inputs)
    for key, block in blocks.items():
        checks += 1
        if block not in text:
            failures.append(f"{key}：文中表格与现算结果不一致（可能被手改过）")
    for key, value in build_scalars(inputs).items():
        checks += 1
        if value not in prose:
            failures.append(f"{key}：正文未出现派生值 {value!r}")
    for name, wanted in (
        ("{{TABLE_4_2}}", 15),
        ("{{TABLE_4_3}}", 6),
        ("{{TABLE_4_4}}", 11),
        ("{{TABLE_4_5}}", 10),
        ("{{TABLE_4_6}}", 8),
    ):
        checks += 1
        if data_rows(blocks[name]) != wanted:
            failures.append(f"{name}：应有 {wanted} 个数据行，实际 {data_rows(blocks[name])}")

    # ---------- 2. 结构与图 ----------
    for section in range(1, 10):
        expect(f"4.{section} 标题", f"## 4.{section} ")
    for table in range(1, 7):
        # 全文连续编号：第 4 章表 1–6 对应表 12–17
        expect(f"表{11 + table} 标题", f"表{11 + table} ")
    for index, name in enumerate(FIGURE_NAMES, start=1):
        # 全文连续编号：第 4 章图 1–6 对应图 4–9
        expect(f"图{3 + index} 引用", f"figures/{name}")
        checks += 1
        path = FIG_DIR / name
        if not path.is_file():
            failures.append(f"缺少图片：{path}")
        elif path.stat().st_size < 10_000:
            failures.append(f"图片过小：{path}（{path.stat().st_size} B）")
    expect("图4 图题", "图4 六市场同日榜单重叠的平均 Jaccard 系数")
    expect("图5 图题", "图5 四个代表市场对的逐日 Jaccard 曲线（缺档日折线断开）")
    expect("图6 图题", "图6 各市场的 HHI 与 CR10（市场-日口径）")
    expect("图7 图题", "图7 单集的可观察在榜天数与最长连续段分布（纵轴为对数刻度）")
    expect("图8 图题", "图8 唯一单集的时长分布（截断在 240 分钟）")
    expect("图9 图题", "图9 各市场排名变化标签的构成")

    # ---------- 3. 重叠 ----------
    overlap = summary["overlap"]
    expect("有效日期", f"{overlap['n_dates']} 个有效日期")
    expect("市场对数", f"{overlap['n_pairs']} 个市场对")
    expect("平均 Jaccard", f"{overlap['mean_jaccard']:.3f}")
    ordered = pairs.copy()
    ordered["pair"] = [
        pair_label(a, b) for a, b in zip(ordered["region_a"], ordered["region_b"])
    ]
    ordered = ordered.sort_values("mean_jaccard", ascending=False)
    for row in ordered.head(3).itertuples():
        expect("最高市场对", f"{row.pair}（{row.mean_jaccard:.3f}）")
    for row in ordered.tail(3).sort_values("mean_jaccard").itertuples():
        expect("最低市场对", f"{row.pair}（{row.mean_jaccard:.3f}）")
    order = order_share(pairs_daily)
    expect("代表次序稳定", f"{order['share'] * 100:.1f}%（{order['n_ordered']}/{order['n_dates']}）")
    expect("缺档断线", "缺档日折线断开")

    # ---------- 4. 集中度 ----------
    conc = summary["concentration"]
    hhi_min = fmt(concentration["mean_hhi"].min())
    hhi_max = fmt(concentration["mean_hhi"].max())
    expect("HHI 市场均值区间", f"{hhi_min} 至 {hhi_max}")
    expect("HHI 均值", f"{conc['mean_hhi']:.2f}")
    expect(
        "单市场-日 HHI 区间",
        f"{concentration['min_hhi'].min():.1f} 至 {concentration['max_hhi'].max():.1f}",
    )
    expect("CR10 均值", f"{fmt(conc['mean_cr10'] * 100)}%")
    expect(
        "CR10 市场区间",
        f"{fmt(concentration['mean_cr10'].min() * 100)}% 至 {fmt(concentration['mean_cr10'].max() * 100)}%",
    )
    expect(
        "全窗口 HHI 区间",
        f"{fmt(min(conc['full_window_hhi'].values()))} 至 {fmt(max(conc['full_window_hhi'].values()))}",
    )
    expect(
        "全窗口 CR10 区间",
        f"{fmt(min(conc['full_window_cr10'].values()) * 100)}% 至 "
        f"{fmt(max(conc['full_window_cr10'].values()) * 100)}%",
    )
    expect("Top1 份额", f"{fmt(conc['mean_top1_share'] * 100, 1)}%")
    expect(
        "日均节目数",
        f"{concentration['mean_n_shows'].min():.0f} 至 {concentration['mean_n_shows'].max():.0f}",
    )

    # ---------- 5. 在榜天数 ----------
    em = summary["runs"]["episode_market"]
    ep = summary["runs"]["episode"]
    expect("单集×市场单位数", f"{em['n']:,}")
    expect("单集单位数", f"{ep['n']:,}")
    expect("单集中位", f"{ep['observable_days']['median']:.0f} 天")
    expect("单集均值", f"{ep['observable_days']['mean']:.2f} 天")
    expect("单集 p90", f"{ep['observable_days']['p90']:.0f} 天")
    expect("单集 p95", f"{ep['observable_days']['p95']:.0f} 天")
    expect("单集最长", f"{ep['observable_days']['max']:.0f} 天")
    expect("单集 1 天", f"{ep['share_1_day'] * 100:.2f}%")
    expect("单集 ≥7 天", f"{ep['share_ge_7_days'] * 100:.2f}%")
    expect("单集 ≥30 天", f"{ep['share_ge_30_days'] * 100:.2f}%")
    expect("单集最长连续段", f"{ep['max_run_observed']:.0f} 天")
    expect("单集×市场 1 天", f"{em['share_1_day'] * 100:.2f}%")
    expect("单集×市场最长连续段", f"{em['max_run_observed']:.0f} 天")

    # ---------- 6. 时长 ----------
    chart = summary["duration"]["chart_rows"]
    unique = summary["duration"]["unique_episodes"]
    excluded = summary["duration"]["excluded"]
    expect("榜单行中位", f"{fmt(chart['median_min'])} 分钟")
    expect("榜单行均值", f"{fmt(chart['mean_min'])} 分钟")
    expect("唯一单集中位", f"{fmt(unique['median_min'])} 分钟")
    expect("唯一单集均值", f"{fmt(unique['mean_min'])} 分钟")
    diff = chart["median_min"] - unique["median_min"]
    expect("两口径差", f"{fmt(diff)} 分钟")
    rel = diff / chart["median_min"] * 100
    expect("相对差", f"{fmt(rel, 1)}%")
    expect_absent("旧相对差", "23.6%")
    expect("榜单行空值", f"按榜单行计 {excluded['null_duration_rows']} 条为空")
    expect("唯一单集空值", f"按唯一单集计 {unique_duration['null']} 个")
    expect(
        "小于 1 分钟",
        f"榜单行 {excluded['under_1min_rows']} 条、唯一单集 {unique_duration['under_1min']} 个",
    )
    expect("p99 区间", "192 至 218")
    expect("最长时长", f"{fmt(chart['max'])} 分钟")
    expect("图8 截断中位", "图内中位数为 46.1")
    expect("图8 全样本中位", "表16 的 46.20 是全样本中位数")

    # ---------- 7. 排名变化 ----------
    columns = ("DOWN", "NEW", "UP", "UNCHANGED", "UNKNOWN_GAP")
    totals = rank_move[list(columns)].sum()
    for col in columns:
        expect(f"{col} 计数", f"{col} {totals[col]:,} 条")
        expect(f"{col} 占比", f"{totals[col] / summary['chart_rows'] * 100:.2f}%")
    raw = rank_summary["dataset_move_counts"]
    for col in ("DOWN", "NEW", "UP", "UNCHANGED"):
        expect(f"{col} 原始标签", f"{raw[col]:,}")
    breakdown = rank_breakdown(rank_summary)
    expect("非缺档 NEW", f"{breakdown['new_non_gap']:,}")
    expect("缺档 NEW", f"{breakdown['new_gap']:,}")
    expect("真新", f"{rank_summary['new_with_prev_episode_absent']:,}")
    expect("重新上榜", f"{rank_summary['new_with_prev_episode_present']} 行")
    expect("缺档行", f"{breakdown['unknown_gap']:,}")
    expect("缺档日期数", "10 个“前一日无数据”的日期")
    expect("窗口首日", "1,200 行是窗口首日边界")
    expect("缺档段后", "10,800 行")
    expect("标签不一致", f"{rank_summary['label_vs_rank_delta_mismatch_rows']} 行")
    expect("标签不一致占比", f"{rank_summary['label_vs_rank_delta_mismatch_share'] * 100:.2f}%")
    expect("可比行说明", "占可比行（非缺档、前一日该单集在榜、原始标签为 UP/DOWN/UNCHANGED）")

    # ---------- 8. 4.9 方法边界 ----------
    expect("4.9 标题", "## 4.9 本章的方法边界")
    expect("描述性", "本章的结论是描述性的")
    expect("不是播放量", "不是播放量")
    expect("不插值", "不插值、不补零")
    expect("HHI 两口径", "HHI 与 CR10 的市场-日口径和全窗口口径分母不同")
    expect("240 分钟", "截断在 240 分钟")
    expect("NEW 含重新上榜", "NEW 包含重新上榜")
    expect("不做因果", "不做跨市场的因果解释")

    # ---------- 9. 图元数据 ----------
    meta_path = PROJECT_ROOT / "artifacts" / args.run_id / "figures_ch4" / "figures_ch4.json"
    checks += 1
    if not meta_path.is_file():
        failures.append(f"缺少图元数据：{meta_path}")
    else:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        checks += 1
        if meta.get("run_id") != args.run_id:
            failures.append(f"图元数据 run_id 不符：{meta.get('run_id')}")
        checks += 1
        if set(meta.get("figures", {})) != set(FIGURE_NAMES):
            failures.append("图元数据的图片清单不完整")
        parquet = DATA_PROCESSED / "episodes_clean.parquet"
        checks += 1
        if meta.get("inputs", {}).get("episodes_parquet_sha256") != sha256(parquet):
            failures.append("图元数据记录的 parquet SHA-256 不一致")
        checks += 1
        if meta.get("duration", {}).get("unique_n") != unique["n"]:
            failures.append(f"图元数据唯一单集数不符：{meta['duration'].get('unique_n')}")
        checks += 1
        if abs(meta.get("duration", {}).get("unique_median_min", 0) - unique["median_min"]) > 0.01:
            failures.append("图元数据唯一单集中位数与 duration_summary 不一致")
        checks += 1
        if f"{meta.get('duration', {}).get('truncated_median_min', 0):.1f}" != "46.1":
            failures.append(
                f"图元数据截断中位数应为 46.1，实际 {meta['duration'].get('truncated_median_min')}"
            )
        for name in FIGURE_NAMES:
            checks += 1
            source = PROJECT_ROOT / "artifacts" / args.run_id / "figures_ch4" / name
            thesis = FIG_DIR / name
            wanted = meta["figures"].get(name)
            if not source.is_file() or not thesis.is_file():
                failures.append(f"图片缺失：{name}")
            elif sha256(source) != wanted or sha256(thesis) != wanted:
                failures.append(f"图片哈希与元数据不一致：{name}")

    # ---------- 10. 构建卫生 ----------
    checks += 1
    remaining = [p for p in re.findall(r"\{\{[^}]+\}\}", text) if not p.startswith("{{EQ:")]
    if remaining:
        failures.append(f"生成稿仍有未替换的占位符：{remaining}")
    checks += 1
    if "<!--BUILD_NOTE-->" in text or "<!--/BUILD_NOTE-->" in text:
        failures.append("生成稿仍含 BUILD_NOTE 块")

    # ---------- 结果 ----------
    print(f"检查项 {checks} 个，失败 {len(failures)} 个")
    for item in failures:
        print(f"  ✗ {item}")
    if failures:
        raise SystemExit(1)
    print("全部通过")


if __name__ == "__main__":
    main()
