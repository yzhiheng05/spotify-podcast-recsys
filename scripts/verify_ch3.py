"""核对第 3 章正文里的数字与 artifacts 是否一致。

两类检查：
1. 表格完整性：用与 build_ch3.py 相同的 build_blocks 重新生成九张表，逐字确认文中表格与现算结果一致。
2. 正文断言：把正文中会出现的数字写成带上下文的断言，每条都从 artifacts 现场取值比对；
   断言前先去掉表格行，避免「表里对、正文错」被表格里的同一个数字掩盖。

用法：
    .venv/bin/python scripts/verify_ch3.py
"""

from __future__ import annotations

import datetime
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_ch3 import (  # noqa: E402
    FACTS_RUN,
    STAGE1_RUN,
    artifact_dir,
    build_blocks,
    read_csv_header,
)
from src.podcast.config import PROJECT_ROOT  # noqa: E402

CH = PROJECT_ROOT / "thesis" / "第3章_数据获取与预处理.md"
FIG_DIR = PROJECT_ROOT / "thesis" / "figures"
FIGURES = ("fig3_1_coverage.png", "fig3_2_text_length.png")


def prose_only(markdown: str) -> str:
    """去掉 Markdown 表格行，只保留正文，避免正文错误被表格里的正确数字掩盖。"""
    return "\n".join(
        line for line in markdown.splitlines() if not line.lstrip().startswith("|")
    )


def longest_run(dates: list[str]) -> tuple[str, str, int]:
    days = sorted(datetime.date.fromisoformat(item) for item in dates)
    runs = []
    start = prev = days[0]
    for day in days[1:]:
        if (day - prev).days == 1:
            prev = day
        else:
            runs.append((start, prev))
            start = prev = day
    runs.append((start, prev))
    begin, end = max(runs, key=lambda pair: (pair[1] - pair[0]).days)
    return begin.isoformat(), end.isoformat(), (end - begin).days + 1


def main() -> None:
    facts_dir = artifact_dir(FACTS_RUN)
    stage1_dir = artifact_dir(STAGE1_RUN)
    facts = json.loads((facts_dir / "facts.json").read_text(encoding="utf-8"))
    ingest = json.loads((stage1_dir / "ingest_report.json").read_text(encoding="utf-8"))
    csv_header = read_csv_header(PROJECT_ROOT / "data" / "raw" / "top_podcasts.csv")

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
    blocks = build_blocks(facts, ingest, csv_header)
    for key, block in blocks.items():
        checks += 1
        if block not in text:
            failures.append(f"{key}：文中表格与现算结果不一致（可能被手改过）")
    checks += 1
    table_3_1_rows = sum(1 for line in blocks["{{TABLE_3_1}}"].splitlines() if line.startswith("| `"))
    if table_3_1_rows != 16:
        failures.append(f"表3：应有 16 个字段行，实际 {table_3_1_rows}")

    # ---------- 2. 正文数字断言 ----------
    overall = facts["overall"]
    window = facts["window"]
    lang = facts["language_groups"]
    boiler = facts["boilerplate"]
    dup = facts["duplicate_descriptions"]
    rec = facts["episode_recurrence"]
    conf = facts["version_conflicts"]
    show_conf = facts["show_name_conflicts"]
    cleaning = ingest["cleaning"]
    template = cleaning["template"]
    tokens = cleaning["token_quantiles"]
    db = ingest["db_counts"]

    episodes = window["episodes"]
    english = cleaning["english"]
    recommendable = cleaning["recommendable"]
    variants = lang["episodes_with_en"] - lang["episodes_strict_en"]
    missing = facts["missing_dates_count"]
    run_start, run_end, run_days = longest_run(facts["missing_dates"])
    und = next(row["episodes"] for row in facts["languages"] if row["lang"] == "und")
    lang_rows = sum(row["episodes"] for row in facts["languages"])
    lang_null = lang["episodes_lang_null"]

    # 原始文件
    expect("原始记录", f"共 {overall['rows_total']:,} 条记录")
    expect("物理行数", "物理行数是 1,377,238")
    expect("物理行差", f"多 {1_377_238 - overall['rows_total']} 行")
    expect("市场日期数", f"覆盖 {overall['regions_total']} 个市场、{overall['dates_total']} 个日期")
    expect("原始日期范围", f"日期范围 {overall['min_date']} 至 {overall['max_date']}")

    # 窗口与规模
    expect("窗口", f"时间窗口取 {facts['window_start']} 至 {facts['window_end']}（含首尾），共 {facts['calendar_days']} 个日历日")
    expect("有效日期与缺档", f"共有 {window['dates']} 个有效日期，缺档 {missing} 天")
    expect("榜单记录乘法", f"260 × 6 × 200 = {window['rows']:,} 条榜单记录")
    expect("去重单集", f"各市场单集数相加会大于 {episodes:,}")
    expect("节目数", f"节目数按 `showUri` 计，共 {window['shows']:,} 个")
    expect("节目名数", f"`show.name` 有 {window['show_names']:,} 个")
    expect("节目名为空", f"窗口内 {show_conf['rows_with_null_show_name']} 条上榜记录的 `show.name` 为空")
    expect("最长缺档", f"其中 {run_start} 至 {run_end} 连续缺档 {run_days} 天")

    # 去重与冲突
    expect("折叠", f"{window['rows']:,} 条榜单记录折叠为 {episodes:,} 个单集")
    expect("多市场多日期", f"其中 {rec['appears_in_multiple_markets']:,} 个单集出现在多个市场，{rec['appears_on_multiple_dates']:,} 个出现在多个日期")
    expect("最多覆盖", f"最多覆盖 {rec['max_markets_per_episode']} 个市场、{rec['max_dates_per_episode']} 个日期")
    expect("冲突总数", f"版本冲突共 {ingest['version_conflicts']:,} 条")
    expect("标题简介冲突", f"标题冲突 {conf['episodes_with_multiple_titles']} 个、简介冲突 {conf['episodes_with_multiple_descriptions']} 个")
    expect("多 showUri", f"同一单集对应多个 `showUri` 的情况为 {conf['episodes_with_multiple_shows']}")

    # 语言与文本
    expect("英文宽口径", f"有 {lang['episodes_with_en']:,} 个英文单集，占 {lang['episodes_with_en'] / episodes * 100:.2f}%")
    expect("单标签等价", f"窗口内 {episodes:,} 个单集都只带一个语言标签")
    expect("含 en 与变体", f"其中标签为 `en` 的 {lang['episodes_strict_en']:,} 个，标签为 `en-*` 地区变体的 {variants:,} 个")
    expect("语言单标签", "按每个单集的主语言标签统计，一个单集只计一次，各行互斥")
    expect(
        "语言行合计",
        f"{episodes:,} 个单集中，{lang_rows:,} 个有语言标签，{lang_null} 个标签为空，后者并入“其他／缺失”一行",
    )
    expect("地区变体占比", f"地区变体占英文单集的 {variants / lang['episodes_with_en'] * 100:.2f}%（{variants:,} / {lang['episodes_with_en']:,}）")
    expect("空语言与 und", f"语言标签为空 {lang['episodes_lang_null']} 个、und {und} 个")
    expect("开题报告 60,700", "开题报告写英文单集 60,700 个")
    expect("实测 60,701", f"本次实测宽口径为 {lang['episodes_with_en']:,} 个，相差 1 条")
    expect("简介缺失", f"简介缺失或空白 {facts['text_missing']['description_missing']} 个（{facts['text_missing']['description_missing'] / episodes * 100:.2f}%）")
    desc_char = facts["text_length"]["desc_char_quantiles"]
    desc_token = facts["text_length"]["desc_token_quantiles"]
    expect("原始长度中位", f"原始简介长度的中位数为 {desc_char[2]:,.0f} 个字符、{desc_token[2]:,.0f} 个词")
    expect("原始长度 p95", f"第 95 百分位为 {desc_char[4]:,.0f} 个字符、{desc_token[4]:,.0f} 个词")

    # 清洗
    nonempty = boiler["episodes_with_text"]
    expect("非空简介", f"{nonempty:,} 条中有 {dup['distinct_descriptions']:,} 条互不相同")
    expect("URL 占比", f"{boiler['has_url'] / nonempty * 100:.2f}% 的简介含 http(s) URL")
    expect("ad choices 占比", f"{boiler['ad_choices'] / nonempty * 100:.2f}% 含 “ad choices” 广告语")
    expect("privacy 占比", f"{boiler['privacy_policy'] / nonempty * 100:.2f}% 含 privacy policy")
    expect("HTML", f"HTML 标签只剩 {boiler['has_html_tag']} 条，HTML 实体已为 {boiler['has_html_entity']}")
    expect("重复简介", f"仍有 {dup['duplicate_groups']:,} 个完全重复的简介组、涉及 {dup['rows_in_duplicate_groups']:,} 个单集")
    expect("模板句条件", f"出现不少于 {template['min_count']} 次、且归一化后长度不少于 {template['min_len']} 字符")
    expect("模板句类型", f"共识别出 {template['template_sentences']} 类模板句")
    expect("清洗后为空", f"清洗后简介为空的单集有 {cleaning['empty_after_clean']:,} 个，占 {cleaning['empty_after_clean'] / episodes * 100:.2f}%")
    expect("词项分位", f"词项数中位数为 {tokens['p50']:.0f}，第 5 百分位 {tokens['p05']:.0f}，第 95 百分位 {tokens['p95']:.0f}")

    # 可推荐
    expect("8 词项门槛", "至少 8 个词项")
    expect("含停用词", "词项计数使用与清洗阶段相同的分词规则，包含停用词")
    expect("可推荐数", f"满足这两个条件的单集共 {recommendable:,} 个")
    expect("英文与可推荐差", f"宽口径英文 {english:,} 个，可推荐 {recommendable:,} 个，两者相差 {english - recommendable:,} 个")
    expect("英文未达标", f"英文单集中有 {english - recommendable:,} 个未达到建模文本的词项要求")
    expect("未可推荐构成", f"未可推荐的 {episodes - recommendable:,} 个由 {episodes - english:,} 个非英文单集与上述 {english - recommendable:,} 个英文单集组成")
    expect("不能直接相减", f"不能把 {english:,} 减去 {cleaning['empty_after_clean']:,} 得到 {recommendable:,}")
    checks += 1
    if (episodes - recommendable) != (episodes - english) + (english - recommendable):
        failures.append("算术关系不成立：未可推荐 ≠ 非英文 + 英文未达标")
    expect_absent("旧的非停用词表述", "且至少含 1 个非停用词")
    expect_absent("旧的严格 en 标签", "严格 `['en']`")

    # 入库
    expect("入库三表", f"`shows` {db['shows']:,}、`episodes` {db['episodes']:,}、`chart_entries` {db['chart_entries']:,}")
    expect("每日 200", f"每个市场每个有效日期恰好 200 条，{window['dates']} 个日期无例外")
    expect("幂等性", "连续执行两次入库，三张表行数不变")
    expect("幂等证据", "没有单独落盘为 JSON 产物")

    # 3.10 口径说明
    expect("口径一", "可推荐判定在代码中实际执行为“英文且建模文本至少 8 个词项”，词项计数包含停用词")
    expect("口径一未实现", "协议中“至少含 1 个非停用词”的条件没有单独实现")
    expect("口径二", "模板句去重除频次门槛外，还要求句子长度不少于 20 字符")
    expect("口径三", "“语言列表中含 `en` 代码”与“标签为 `en`”在本数据上等价")
    expect("口径三多标签", "未出现 `['en','es']` 这类多标签记录")
    expect("入库方式", "入库采用主键冲突时更新的写入方式")

    # ---------- 3. 图与构建卫生 ----------
    for name in FIGURES:
        path = FIG_DIR / name
        checks += 1
        if not path.is_file():
            failures.append(f"缺少图片：{path}")
        elif path.stat().st_size < 10_000:
            failures.append(f"图片过小：{path}（{path.stat().st_size} B）")
    expect("图2 引用", "figures/fig3_1_coverage.png")
    expect("图3 引用", "figures/fig3_2_text_length.png")
    expect("图2 图题", "图2 六个市场在研究窗口内的数据覆盖与缺档")
    expect("图3 图题", "图3 清洗前后的简介长度与建模文本词项数")

    meta_path = facts_dir / "figures" / "figures_ch3.json"
    checks += 1
    if not meta_path.is_file():
        failures.append(f"缺少图元数据：{meta_path}")
    else:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cov = meta.get("coverage", {})
        tl = meta.get("text_length", {})
        for label, actual, wanted in (
            ("日历日", cov.get("calendar_days"), facts["calendar_days"]),
            ("观测日", cov.get("observed_days"), window["dates"]),
            ("缺档日", cov.get("missing_days"), missing),
            ("配对样本", tl.get("paired_n"), nonempty),
            ("原始缺失", tl.get("raw_missing"), facts["text_missing"]["description_missing"]),
            ("清洗后配对空串", tl.get("clean_empty_paired"), tl.get("clean_empty_all", 0) - facts["text_missing"]["description_missing"]),
            ("建模词项样本", tl.get("tokens_n"), episodes),
            ("词项中位", round(tl.get("tokens_median", -1)), round(tokens["p50"])),
            ("词项 p95", round(tl.get("tokens_p95", -1)), round(tokens["p95"])),
            ("零词项", tl.get("tokens_zero"), 4),
        ):
            checks += 1
            if actual != wanted:
                failures.append(f"图元数据 {label}：{actual!r} ≠ {wanted!r}")

    checks += 1
    if re.search(r"\{\{TABLE_3_\d+\}\}", text):
        failures.append("生成稿仍有未替换的表格占位符")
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
