"""校验第 2 章：结构、篇幅、术语、表题、引用与禁用措辞。"""

from __future__ import annotations

import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CH = PROJECT_ROOT / "thesis" / "第2章_关键技术概述.md"

HEADINGS = [
    "# 第 2 章 关键技术概述",
    "## 2.1 问题的提出与本章安排",
    "## 2.2 基于内容的推荐",
    "## 2.3 文本表示与 TF-IDF",
    "## 2.4 主题模型",
    "### 2.4.1 潜在狄利克雷分配",
    "### 2.4.2 非负矩阵分解",
    "### 2.4.3 两种主题表示的差异",
    "## 2.5 相似度与 Top-N 推荐",
    "## 2.6 推荐评价指标",
    "## 2.7 系统开发技术",
    "## 2.8 本章小结",
    "## 2.9 本章的方法边界",
]

REQUIRED = [
    "TF-IDF",
    "LDA",
    "NMF",
    "余弦",
    "P@10",
    "NDCG@10",
    "覆盖率",
    "多样性",
    "Cohen's kappa",
    "MySQL",
    "Flask",
    "Vue3",
    "ECharts",
    "CRISP-DM",
    "0/1/2",
    "2^rel",
    "c_v",
    "表2-1",
    "表2-2",
]

FORBIDDEN_VALUES = [
    "60,700",
    "15 个种子",
    "15个种子",
    "3 名标注者",
    "三名标注者",
    "450 对",
    "450对",
]

FORBIDDEN_PHRASES = [
    "显著",
    "最受欢迎",
    "播放最多",
    "精准",
    "首次",
    "填补空白",
    "大幅",
    "最优",
    "证明了",
]


def chinese_char_count(text: str) -> int:
    return len(re.findall(r"[一-鿿]", text))


def table_lines(text: str, title: str) -> list[str]:
    index = text.find(title)
    if index < 0:
        return []
    lines = text[index:].splitlines()[1:]
    block = []
    for line in lines:
        if line.startswith("|"):
            block.append(line)
        elif block:
            break
    return block


def main() -> int:
    failures: list[str] = []
    checks = 0

    def expect(label: str, condition: bool) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            failures.append(label)

    expect("缺少第 2 章生成稿", CH.is_file())
    if not CH.is_file():
        print(f"检查项 {checks} 个，失败 {len(failures)} 个")
        for item in failures:
            print(f"  ✗ {item}")
        return 1
    text = CH.read_text(encoding="utf-8")
    count = chinese_char_count(text)
    expect(f"中文字符数 {count} 不在 3,500–5,500", 3_500 <= count <= 5_500)

    for heading in HEADINGS:
        expect(f"缺少标题：{heading}", heading in text)
    for value in REQUIRED:
        expect(f"缺少术语/表题：{value}", value in text)
    for value in FORBIDDEN_VALUES:
        expect(f"出现旧口径：{value}", value not in text)
    for phrase in FORBIDDEN_PHRASES:
        expect(f"出现禁用措辞：{phrase}", phrase not in text)

    expect("残留 {{CITE:", "{{CITE:" not in text)
    expect("残留 {{TABLE_", "{{TABLE_" not in text)
    expect("正文没有上标引用", "<sup>[" in text)
    citations = re.findall(r"<sup>\[[0-9,\-]+\]</sup>", text)
    expect(f"上标引用数量过少：{len(citations)}", len(citations) >= 8)

    table_2_1 = table_lines(text, "表2-1 本文使用的推荐评价指标")
    table_2_2 = table_lines(text, "表2-2 系统技术栈")
    expect("表2-1 行数不足", len(table_2_1) >= 6)
    expect("表2-1 列数不是 4", all(len(line.split("|")) == 6 for line in table_2_1))
    expect("表2-2 行数不足", len(table_2_2) >= 7)
    expect("表2-2 列数不是 3", all(len(line.split("|")) == 5 for line in table_2_2))

    print(f"中文字符数：{count}")
    print(f"检查项 {checks} 个，失败 {len(failures)} 个")
    for item in failures:
        print(f"  ✗ {item}")
    if failures:
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
