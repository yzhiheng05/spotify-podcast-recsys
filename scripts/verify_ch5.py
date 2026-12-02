"""核对第 5 章正文里的数字与 artifacts 是否一致。

两类检查：
1. **表格完整性**：用与 build_ch5.py 相同的逻辑重新生成四张表，逐字确认文中表格与现算结果一致。
2. **正文断言**：把正文中会出现的数字写成断言，每条都从 artifacts 现场取值比对。

用法：
    .venv/bin/python scripts/verify_ch5.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_ch5 import table_5_2, table_5_3, table_topics  # noqa: E402
from src.podcast.config import PROJECT_ROOT, run_dir  # noqa: E402

CH = PROJECT_ROOT / "thesis" / "第5章_文本挖掘与内容表示.md"


def main() -> None:
    base = run_dir("20261201-stage3-3809e04")
    stats = json.loads((base / "corpus" / "stats.json").read_text(encoding="utf-8"))
    selection = json.loads((base / "models" / "selection.json").read_text(encoding="utf-8"))
    verification = json.loads((base / "models" / "verification.json").read_text(encoding="utf-8"))
    k = pd.read_csv(base / "models" / "k_selection.csv", encoding="utf-8-sig")
    summary = pd.read_csv(base / "models" / "topic_summary.csv", encoding="utf-8-sig")

    text = CH.read_text(encoding="utf-8")
    failures: list[str] = []
    checks = 0

    def expect(token: str, label: str) -> None:
        nonlocal checks
        checks += 1
        if token not in text:
            failures.append(f"{label}：期望出现 {token!r}，正文中没有或数值不符")

    # ---------- 1. 表格完整性 ----------
    for name, block in {
        "表5-2": table_5_2(stats),
        "表5-3": table_5_3(k),
        "表5-4": table_topics(summary, "lda"),
        "表5-5": table_topics(summary, "nmf"),
    }.items():
        checks += 1
        if block not in text:
            failures.append(f"{name}：文中表格与现算结果不一致（可能被手改过）")

    # ---------- 2. 语料与矩阵 ----------
    expect(f"{stats['n_docs']:,}", "语料文档数")
    expect(f"{stats['vocabulary']['size']:,}", "词表规模")
    expect(f"{stats['matrices']['counts']['nnz']:,}", "非零元素数")
    expect(str(stats["matrices"]["tfidf"]["zero_rows"]), "TF-IDF 零行数")
    expect(f"{stats['timing_seconds']['preprocess']:.2f}", "预处理耗时")
    expect(f"{stats['preprocessing']['stopword_count']}", "停用词数量")
    expect(f"{stats['token_stats']['total_tokens']:,}", "词项总数")
    expect(f"{stats['token_stats']['mean']:.2f}", "平均词项数")
    expect(f"{stats['token_stats']['p90']:.0f}", "第 90 百分位")
    expect(f"{stats['token_stats']['max']:,}", "最长文档词项数")

    # ---------- 3. 主题数选择 ----------
    lda = k[k["model"] == "lda"].set_index("k")
    nmf = k[k["model"] == "nmf"].set_index("k")
    expect(f"{lda.loc[15, 'coherence']:.4f}", "LDA K=15 的一致性")
    expect(f"{lda.loc[30, 'coherence']:.4f}", "LDA K=30 的一致性")
    expect(f"{nmf.loc[20, 'coherence']:.4f}", "NMF K=20 的一致性")
    expect(f"{nmf.loc[25, 'coherence']:.4f}", "NMF K=25 的一致性")
    expect(f"{nmf.loc[15, 'reconstruction_error']:.2f}", "NMF K=15 重构误差")
    expect(f"{nmf.loc[20, 'reconstruction_error']:.2f}", "NMF K=20 重构误差")
    expect(f"{nmf.loc[20, 'topic_diversity']:.3f}", "NMF K=20 主题多样性")

    # 一致性增量 0.013
    checks += 1
    delta = lda.loc[20, "coherence"] - lda.loc[15, "coherence"]
    if f"{delta:.3f}" != "0.013":
        failures.append(f"LDA 一致性增量现算为 {delta:.4f}，正文写 0.013")

    # ---------- 4. 主题占比 ----------
    lda_share = summary[summary["model"] == "lda"].set_index("topic_id")["doc_share"]
    nmf_share = summary[summary["model"] == "nmf"].set_index("topic_id")["doc_share"]
    expect(f"{lda_share[9] * 100:.1f}%", "LDA T09 占比")
    expect(f"{lda_share[2] * 100:.1f}%", "LDA T02 占比")
    expect(f"{lda_share[3] * 100:.1f}%", "LDA T03 占比")
    expect(f"{lda_share[6] * 100:.1f}%", "LDA T06 占比")
    expect(f"{lda_share[10] * 100:.1f}%", "LDA T10 占比")
    expect(f"{nmf_share[0] * 100:.1f}%", "NMF T00 占比")
    expect(f"{nmf_share[17] * 100:.1f}%", "NMF T17 占比")
    expect(f"{nmf_share[18] * 100:.1f}%", "NMF T18 占比")
    # 清洗残留主题
    for topic, label in ((3, "T03"), (15, "T15"), (5, "T05"), (4, "T04"), (10, "T10")):
        expect(f"占 {nmf_share[topic] * 100:.1f}%", f"NMF {label} 残留主题占比")

    # ---------- 5. 验证产物 ----------
    checks += 1
    if f"{verification['lda']['row_sum_max_abs_error']:.1e}" == "4.4e-16":
        pass  # 正文未引用该值，仅作存在性检查
    expect(f"{verification['nmf']['n_iter']}", "NMF 迭代次数")

    # LDA / NMF 的 K
    checks += 1
    if not (selection["lda"]["k"] == 15 and selection["nmf"]["k"] == 20):
        failures.append("selection.json 的 K 与正文写的 15 / 20 不符")

    # ---------- 结果 ----------
    print(f"检查项 {checks} 个，失败 {len(failures)} 个")
    for item in failures:
        print(f"  ✗ {item}")
    if failures:
        raise SystemExit(1)
    print("全部通过")


if __name__ == "__main__":
    main()
