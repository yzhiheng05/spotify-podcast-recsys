"""校验第 1 章：结构、篇幅、关键数字、禁用值/措辞、图与引用。"""

from __future__ import annotations

import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CH = PROJECT_ROOT / "thesis" / "第1章_绪论.md"
BIB = PROJECT_ROOT / "thesis" / "参考文献.md"
FIG = PROJECT_ROOT / "thesis" / "figures" / "fig1_1_technical_route.png"

HEADINGS = [
    "# 第 1 章 绪论",
    "## 1.1 研究背景与意义",
    "### 1.1.1 研究背景",
    "### 1.1.2 研究意义",
    "## 1.2 国内外研究现状",
    "### 1.2.1 国外研究现状",
    "### 1.2.2 国内研究现状",
    "### 1.2.3 国内外研究述评",
    "## 1.3 研究内容与论文组织",
    "### 1.3.1 研究内容",
    "### 1.3.2 论文组织结构",
    "## 1.4 研究创新点",
    "## 1.5 本章小结",
]

REQUIRED = [
    "1,377,200",
    "312,000",
    "62,270",
    "1,980",
    "60,701",
    "59,183",
    "10 个种子",
    "297 对",
    "两名评分人",
    "0.880",
    "0.353",
    "0.351",
    "94%",
    "10/94",
    "不是播放量",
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


def main() -> int:
    failures: list[str] = []
    checks = 0

    def expect(label: str, condition: bool) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            failures.append(label)

    expect("缺少第 1 章生成稿", CH.is_file())
    if not CH.is_file():
        print(f"检查项 {checks} 个，失败 {len(failures)} 个")
        for item in failures:
            print(f"  ✗ {item}")
        return 1
    text = CH.read_text(encoding="utf-8")
    count = chinese_char_count(text)
    expect(f"中文字符数 {count} 不在 4,800–7,000", 4_800 <= count <= 7_000)

    for heading in HEADINGS:
        expect(f"缺少标题：{heading}", heading in text)
    for value in REQUIRED:
        expect(f"缺少关键数字/表述：{value}", value in text)
    for value in FORBIDDEN_VALUES:
        expect(f"出现旧口径：{value}", value not in text)
    for phrase in FORBIDDEN_PHRASES:
        expect(f"出现禁用措辞：{phrase}", phrase not in text)

    expect("残留 {{CITE:", "{{CITE:" not in text)
    expect("残留 {{TABLE_", "{{TABLE_" not in text)
    expect("出现表1-1", "表1-1" not in text)
    expect("缺少图1-1 图片引用", "figures/fig1_1_technical_route.png" in text)
    expect("缺少图1-1 图题", "图1-1 本文技术路线" in text)
    expect("图1-1 文件不存在", FIG.is_file())
    if FIG.is_file():
        expect(f"图1-1 过小：{FIG.stat().st_size} B", FIG.stat().st_size >= 50_000)
    expect("缺少参考文献表", BIB.is_file())
    expect("正文没有上标引用", "<sup>[" in text)
    citations = re.findall(r"<sup>\[[0-9,\-]+\]</sup>", text)
    expect(f"上标引用数量过少：{len(citations)}", len(citations) >= 10)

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
