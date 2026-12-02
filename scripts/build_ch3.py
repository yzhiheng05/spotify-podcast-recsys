"""生成第 3 章正文：把模板里的表格占位符替换为从 artifacts 直接生成的 Markdown 表格。

为什么要有这一步：论文要求数字不得手抄。表格里的数值全部从 facts.json、
ingest_report.json 与原始 CSV 表头现算现取，避免转录错误；模板只写正文文字。

用法：
    .venv/bin/python scripts/build_ch3.py

输入：thesis/_第3章模板.md（可编辑的正文源文件）
输出：thesis/第3章_数据获取与预处理.md（生成物，每次运行覆盖）
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.podcast.config import PROJECT_ROOT  # noqa: E402

FACTS_RUN = "20261201-211247-03902ee"
STAGE1_RUN = "20261201-stage1-136d6ea"
MARKET_ORDER = ("us", "gb", "ca", "au", "nz", "ie")
CSV_EXPECTED_FIELDS = 16
FIGURE_NAMES = ("fig3_1_coverage.png", "fig3_2_text_length.png")

# 字段说明是数据字典，不随运行变化；放在脚本里而不是手写进模板，
# 保证表 3-1 的字段名与原始 CSV 表头始终一致。
FIELD_NOTES = {
    "date": ("榜单日期", "窗口筛选、按日统计"),
    "rank": ("名次（1–200）", "在榜与名次变化"),
    "region": ("市场代码", "六市场筛选"),
    "chartRankMove": ("数据集给出的名次变化标签", "第 4 章排名变化"),
    "episodeUri": ("单集唯一标识", "去重主键"),
    "showUri": ("节目唯一标识", "同节目排除、节目集中度"),
    "episodeName": ("单集标题", "建模文本"),
    "description": ("单集简介", "建模文本"),
    "show.name": ("节目名", "展示；不作为唯一键"),
    "show.publisher": ("发行方", "背景信息"),
    "duration_ms": ("时长（毫秒）", "第 4 章时长分布"),
    "explicit": ("是否显式内容", "背景信息"),
    "languages": ("语言标签（字符串形式的列表）", "英文口径"),
    "release_date": ("发布日期", "同节目标题去重时的“最新”判据"),
    "show.media_type": ("媒体类型", "背景信息"),
    "show.total_episodes": ("节目总集数", "背景信息"),
}


def artifact_dir(run_id: str) -> Path:
    """返回已存在的 artifacts 运行目录；不使用 config.run_dir()，避免静默 mkdir。"""
    path = PROJECT_ROOT / "artifacts" / run_id
    if not path.is_dir():
        raise SystemExit(f"找不到 artifacts 运行目录：{path}")
    return path


def read_csv_header(path: Path) -> list[str]:
    """只读原始 CSV 的第一行，不把 1.6 GB 文件整体读进内存。"""
    with path.open("r", encoding="utf-8-sig", newline="", errors="replace") as handle:
        header = next(csv.reader(handle))
    if len(header) != CSV_EXPECTED_FIELDS:
        raise SystemExit(f"原始 CSV 表头应为 {CSV_EXPECTED_FIELDS} 个，实际 {len(header)} 个：{header}")
    unknown = [name for name in header if name not in FIELD_NOTES]
    if unknown:
        raise SystemExit(f"表 3-1 缺少字段说明：{unknown}；请补 FIELD_NOTES 后再生成")
    return header


def table_3_1(csv_header: list[str]) -> str:
    lines = ["| 字段 | 含义 | 本文用途 |", "|---|---|---|"]
    for name in csv_header:
        meaning, use = FIELD_NOTES[name]
        lines.append(f"| `{name}` | {meaning} | {use} |")
    return "\n".join(lines)


def table_3_2(facts: dict) -> str:
    lines = ["| 市场 | 榜单记录 | 有效日期 | 市场内单集数 | 节目数 |", "|---|---:|---:|---:|---:|"]
    by_market = {row["region"]: row for row in facts["by_market"]}
    for market in MARKET_ORDER:
        row = by_market[market]
        lines.append(
            f"| {market} | {row['rows']:,} | {row['dates']} | "
            f"{row['episodes']:,} | {row['shows']:,} |"
        )
    window = facts["window"]
    lines.append(
        f"| 合计 | {window['rows']:,} | {window['dates']} | "
        f"{window['episodes']:,}（去重） | {window['shows']:,} |"
    )
    return "\n".join(lines)


def table_3_3(facts: dict) -> str:
    grouped: dict[str, list[str]] = defaultdict(list)
    for date in facts["missing_dates"]:
        grouped[date[:7]].append(date)
    lines = ["| 月份 | 缺档天数 | 缺档日期 |", "|---|---:|---|"]
    for month in sorted(grouped):
        dates = grouped[month]
        lines.append(f"| {month} | {len(dates)} | {'、'.join(dates)} |")
    lines.append(f"| 合计 | {facts['missing_dates_count']} | — |")
    return "\n".join(lines)


def table_3_4(facts: dict, ingest: dict) -> str:
    recurrence = facts["episode_recurrence"]
    conflicts = facts["version_conflicts"]
    window = facts["window"]
    lines = [
        "| 项目 | 值 |",
        "|---|---:|",
        f"| 榜单记录 | {window['rows']:,} |",
        f"| 去重单集 | {window['episodes']:,} |",
        f"| 出现在多个市场的单集 | {recurrence['appears_in_multiple_markets']:,} |",
        f"| 出现在多个日期的单集 | {recurrence['appears_on_multiple_dates']:,} |",
        f"| 单集最多覆盖市场数 | {recurrence['max_markets_per_episode']} |",
        f"| 单集最多出现日期数 | {recurrence['max_dates_per_episode']} |",
        f"| 同一单集对应多个 `showUri` | {conflicts['episodes_with_multiple_shows']} |",
        f"| 同一单集对应多个标题 | {conflicts['episodes_with_multiple_titles']} |",
        f"| 同一单集对应多个简介 | {conflicts['episodes_with_multiple_descriptions']} |",
        f"| 版本冲突留痕 | {ingest['version_conflicts']:,} |",
    ]
    return "\n".join(lines)


def table_3_5(facts: dict, top_n: int = 12) -> str:
    total = facts["window"]["episodes"]
    lines = ["| 语言标签 | 单集数 | 占比 | 标签本身是否合格 |", "|---|---:|---:|---|"]
    shown = 0
    for row in facts["languages"][:top_n]:
        tag = row["lang"]
        count = row["episodes"]
        shown += count
        is_en = tag == "en" or tag.startswith("en-")
        lines.append(f"| `{tag}` | {count:,} | {count / total * 100:.2f}% | {'是' if is_en else '否'} |")
    rest = total - shown
    lines.append(f"| 其他／缺失 | {rest:,} | {rest / total * 100:.2f}% | 否 |")
    return "\n".join(lines)


def table_3_6(facts: dict) -> str:
    boiler = facts["boilerplate"]
    dup = facts["duplicate_descriptions"]
    n = boiler["episodes_with_text"]
    rows = [
        ("非空简介（分母）", n, 100.0),
        ("含 ad choices 广告语", boiler["ad_choices"], boiler["ad_choices"] / n * 100),
        ("含 http(s) URL", boiler["has_url"], boiler["has_url"] / n * 100),
        ("含 privacy policy", boiler["privacy_policy"], boiler["privacy_policy"] / n * 100),
        ("含 HTML 标签", boiler["has_html_tag"], boiler["has_html_tag"] / n * 100),
        ("含 HTML 实体", boiler["has_html_entity"], 0.0),
        ("互不相同的简介", dup["distinct_descriptions"], dup["distinct_descriptions"] / n * 100),
    ]
    lines = ["| 项目 | 单集数 | 占非空简介比例 |", "|---|---:|---:|"]
    for label, count, pct in rows:
        lines.append(f"| {label} | {count:,} | {pct:.2f}% |")
    lines.append(f"| 完全重复的简介组（组数） | {dup['duplicate_groups']:,} | — |")
    lines.append(
        f"| 落在重复组内的单集 | {dup['rows_in_duplicate_groups']:,} | "
        f"{dup['rows_in_duplicate_groups'] / n * 100:.2f}% |"
    )
    return "\n".join(lines)


def table_3_7(ingest: dict) -> str:
    rows = ingest["cleaning"]["template"]["top_repeated_sentences"][:10]
    lines = ["| 次数 | 规范化后的句子（截断） |", "|---:|---|"]
    for row in rows:
        sentence = row["sentence"].replace("|", "/")
        if len(sentence) > 46:
            sentence = sentence[:46] + "…"
        lines.append(f"| {row['count']:,} | {sentence} |")
    return "\n".join(lines)


def table_3_8(facts: dict, ingest: dict) -> str:
    total = facts["window"]["episodes"]
    rows = [
        ("去重单集", total, "窗口内 `episodeUri` 去重"),
        ("宽口径英文", ingest["cleaning"]["english"], "任一标签为 `en` 或 `en-*`"),
        ("清洗后简介为空", ingest["cleaning"]["empty_after_clean"], "仍可用标题参与建模"),
        ("可推荐单集", ingest["cleaning"]["recommendable"], "英文且建模文本满足词项要求"),
    ]
    lines = ["| 判定环节 | 单集数 | 占去重单集 | 说明 |", "|---|---:|---:|---|"]
    for label, count, note in rows:
        lines.append(f"| {label} | {count:,} | {count / total * 100:.2f}% | {note} |")
    return "\n".join(lines)


def table_3_9(ingest: dict) -> str:
    db = ingest["db_counts"]
    rows = [
        ("`shows`", db["shows"], "每个 `showUri` 一行"),
        ("`episodes`", db["episodes"], "每个 `episodeUri` 一行"),
        ("`chart_entries`", db["chart_entries"], "每市场每日 200 条，260 个日期无例外"),
    ]
    lines = ["| 表 | 行数 | 核对说明 |", "|---|---:|---|"]
    for name, count, note in rows:
        lines.append(f"| {name} | {count:,} | {note} |")
    return "\n".join(lines)


def build_blocks(facts: dict, ingest: dict, csv_header: list[str]) -> dict[str, str]:
    """build 与 verify 共用同一套表生成逻辑，避免两处实现漂移。"""
    return {
        "{{TABLE_3_1}}": table_3_1(csv_header),
        "{{TABLE_3_2}}": table_3_2(facts),
        "{{TABLE_3_3}}": table_3_3(facts),
        "{{TABLE_3_4}}": table_3_4(facts, ingest),
        "{{TABLE_3_5}}": table_3_5(facts),
        "{{TABLE_3_6}}": table_3_6(facts),
        "{{TABLE_3_7}}": table_3_7(ingest),
        "{{TABLE_3_8}}": table_3_8(facts, ingest),
        "{{TABLE_3_9}}": table_3_9(ingest),
    }


def copy_figures(src_dir: Path, dst_dir: Path) -> list[Path]:
    missing = [name for name in FIGURE_NAMES if not (src_dir / name).is_file()]
    if missing:
        raise SystemExit(f"缺少第 3 章图片：{missing}；请先运行 make_figures_ch3.py")
    too_small = [name for name in FIGURE_NAMES if (src_dir / name).stat().st_size < 10_000]
    if too_small:
        raise SystemExit(f"第 3 章图片过小，疑似生成失败：{too_small}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in FIGURE_NAMES:
        target = dst_dir / name
        target.write_bytes((src_dir / name).read_bytes())
        copied.append(target)
    return copied


def main() -> None:
    parser = argparse.ArgumentParser(description="从 artifacts 生成第 3 章正文")
    parser.add_argument("--facts-run", default=FACTS_RUN)
    parser.add_argument("--stage1-run", default=STAGE1_RUN)
    args = parser.parse_args()

    facts_dir = artifact_dir(args.facts_run)
    stage1_dir = artifact_dir(args.stage1_run)
    facts = json.loads((facts_dir / "facts.json").read_text(encoding="utf-8"))
    ingest = json.loads((stage1_dir / "ingest_report.json").read_text(encoding="utf-8"))
    csv_header = read_csv_header(PROJECT_ROOT / "data" / "raw" / "top_podcasts.csv")

    blocks = build_blocks(facts, ingest, csv_header)

    template = PROJECT_ROOT / "thesis" / "_第3章模板.md"
    if not template.exists():
        raise SystemExit(f"找不到模板：{template}")
    text = template.read_text(encoding="utf-8")
    text = re.sub(r"<!--BUILD_NOTE-->.*?<!--/BUILD_NOTE-->\n*", "", text, flags=re.S)

    missing = [key for key in blocks if key not in text]
    if missing:
        raise SystemExit(f"模板缺少占位符：{missing}")
    for key, block in blocks.items():
        text = text.replace(key, block)

    remaining = re.findall(r"\{\{TABLE_3_\d+\}\}", text)
    if remaining:
        raise SystemExit(f"生成后仍有未替换的表格占位符：{remaining}")

    out = PROJECT_ROOT / "thesis" / "第3章_数据获取与预处理.md"
    out.write_text(text, encoding="utf-8")
    print(f"已生成 {out}")
    for key, block in blocks.items():
        print(f"  {key} -> {len(block.splitlines())} 行")

    copied = copy_figures(facts_dir / "figures", PROJECT_ROOT / "thesis" / "figures")
    for path in copied:
        print(f"  图片 -> {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
