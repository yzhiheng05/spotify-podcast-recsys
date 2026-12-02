"""生成第 5 章正文：把模板里的表格占位符替换为从 artifacts 直接生成的 Markdown 表格。

为什么要有这一步：论文要求数字不得手抄。表格里的词表规模、矩阵统计、K 扫描指标、
主题代表词全部从 artifacts 现算现取，避免转录错误；模板只写正文文字。

用法：
    .venv/bin/python scripts/build_ch5.py --run-id 20261201-stage3-3809e04

输入：thesis/_第5章模板.md（可编辑的正文源文件）
输出：thesis/第5章_文本挖掘与内容表示.md（生成物，每次运行覆盖）
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.podcast.config import PROJECT_ROOT, run_dir  # noqa: E402

N_TOP_TERMS = 8


def table_5_2(stats: dict) -> str:
    """语料与矩阵统计。"""
    counts = stats["matrices"]["counts"]
    tfidf = stats["matrices"]["tfidf"]
    checks = stats["checks"]["matrices"]
    rows = [
        ("语料文档数", f"{stats['n_docs']:,}"),
        ("输入行数 / 可推荐行数", f"{stats['input']['input_rows']:,} / {stats['input']['recommendable_rows']:,}"),
        ("词表规模", f"{stats['vocabulary']['size']:,}"),
        ("词表参数", f"min_df={stats['vocabulary']['min_df']}，max_df={stats['vocabulary']['max_df']}，"
                     f"ngram=({stats['vocabulary']['ngram_range'][0]},{stats['vocabulary']['ngram_range'][1]})"),
        ("Count 矩阵形状", f"{counts['shape'][0]:,} × {counts['shape'][1]:,}"),
        ("非零元素（Count / TF-IDF）", f"{counts['nnz']:,} / {tfidf['nnz']:,}"),
        ("TF-IDF 零行数", str(tfidf["zero_rows"])),
        ("TF-IDF 行范数最大绝对误差", f"{checks['tfidf_row_norm_max_abs_error']:.1e}"),
        ("预处理耗时", f"{stats['timing_seconds']['preprocess']:.2f} 秒"),
    ]
    lines = ["| 项目 | 值 |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in rows]
    return "\n".join(lines)


def table_5_3(k: pd.DataFrame) -> str:
    """K 扫描结果，12 行。"""
    lines = [
        "| 模型 | K | c_v 一致性 | 困惑度 | 重构误差 | 主题多样性 | 拟合耗时（秒） |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    order = {"lda": 0, "nmf": 1}
    for row in k.assign(_o=k["model"].map(order)).sort_values(["_o", "k"]).itertuples():
        perp = "—" if pd.isna(row.perplexity) else f"{row.perplexity:.2f}"
        recon = "—" if pd.isna(row.reconstruction_error) else f"{row.reconstruction_error:.2f}"
        lines.append(
            f"| {row.model.upper()} | {row.k} | {row.coherence:.4f} | {perp} | {recon} | "
            f"{row.topic_diversity:.3f} | {row.fit_seconds:.2f} |"
        )
    return "\n".join(lines)


def table_topics(summary: pd.DataFrame, model: str) -> str:
    """某模型全部主题的 Top 词与文档占比。"""
    frame = summary[summary["model"] == model].sort_values("topic_id")
    lines = [
        f"| 主题 | 文档占比 | Top {N_TOP_TERMS} 词（按权重降序） |",
        "|---|---:|---|",
    ]
    for row in frame.itertuples():
        terms = "/".join(str(row.top_terms).split(", ")[:N_TOP_TERMS])
        lines.append(f"| T{int(row.topic_id):02d} | {row.doc_share:.3f} | {terms} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="生成第 5 章正文（表格由 artifacts 现算）")
    parser.add_argument("--run-id", default="20261201-stage3-3809e04")
    args = parser.parse_args()

    base = run_dir(args.run_id)
    stats = json.loads((base / "corpus" / "stats.json").read_text(encoding="utf-8"))
    k = pd.read_csv(base / "models" / "k_selection.csv", encoding="utf-8-sig")
    summary = pd.read_csv(base / "models" / "topic_summary.csv", encoding="utf-8-sig")

    blocks = {
        "{{TABLE_5_2}}": table_5_2(stats),
        "{{TABLE_5_3}}": table_5_3(k),
        "{{TABLE_5_4}}": table_topics(summary, "lda"),
        "{{TABLE_5_5}}": table_topics(summary, "nmf"),
    }

    template = PROJECT_ROOT / "thesis" / "_第5章模板.md"
    if not template.exists():
        raise SystemExit(f"找不到模板：{template}")
    text = template.read_text(encoding="utf-8")
    text = re.sub(r"<!--BUILD_NOTE-->.*?<!--/BUILD_NOTE-->\n*", "", text, flags=re.S)

    missing = [key for key in blocks if key not in text]
    if missing:
        raise SystemExit(f"模板缺少占位符：{missing}")
    for key, block in blocks.items():
        text = text.replace(key, block)

    out = PROJECT_ROOT / "thesis" / "第5章_文本挖掘与内容表示.md"
    out.write_text(text, encoding="utf-8")
    print(f"已生成 {out}")
    for key in blocks:
        print(f"  {key} -> {len(blocks[key].splitlines())} 行")

    fig_src = base / "figures"
    fig_dst = PROJECT_ROOT / "thesis" / "figures"
    fig_dst.mkdir(parents=True, exist_ok=True)
    for png in sorted(fig_src.glob("fig5_*.png")):
        target = fig_dst / png.name
        target.write_bytes(png.read_bytes())
        print(f"  图片 -> {target.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
