"""校验第 8 章：结构、篇幅、关键数字、禁用值/措辞与数字溯源。"""

from __future__ import annotations

import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_ch8 import chinese_char_count  # noqa: E402

CH = PROJECT_ROOT / "thesis" / "第8章_总结与展望.md"
CHAPTERS = [
    PROJECT_ROOT / "thesis" / name
    for name in (
        "第1章_绪论.md",
        "第2章_关键技术概述.md",
        "第3章_数据获取与预处理.md",
        "第4章_榜单格局与内容特征分析.md",
        "第5章_文本挖掘与内容表示.md",
        "第6章_内容推荐方案对比实验.md",
        "第7章_系统实现与测试.md",
    )
]

HEADINGS = [
    "# 第 8 章 总结与展望",
    "## 8.1 全文工作总结",
    "## 8.2 主要结论",
    "## 8.3 方法与实践贡献",
    "## 8.4 研究局限",
    "## 8.5 未来工作",
]

REQUIRED = [
    "1,377,200",
    "312,000",
    "62,270",
    "1,980",
    "60,701",
    "59,183",
    "260 个有效日期",
    "30 天缺档",
    "0.217",
    "86.43",
    "2 天",
    "40.07%",
    "57.12",
    "46.20",
    "50,328",
    "3,404,541",
    "K=15",
    "K=20",
    "10 个种子",
    "297 对",
    "0.800",
    "0.730",
    "0.660",
    "0.880",
    "0.353",
    "0.351",
    "62 条",
    "10 条",
    "13 条",
    "94 条",
    "0.361",
    "60.6%",
    "26 张",
    "13 个",
    "7 个",
    "165 项",
    "71 项",
    "不是播放量",
    "不是人工题材标签",
    "仅使用单集标题与清洗后的简介",
    "同语料、同种子、同候选池",
]

TRACEABLE = [
    "1,377,200",
    "312,000",
    "62,270",
    "1,980",
    "60,701",
    "59,183",
    "50,328",
    "3,404,541",
    "297",
    "0.880",
    "0.353",
    "0.351",
    "0.800",
    "0.730",
    "0.660",
    "0.361",
    "60.6%",
    "0.217",
    "86.43",
    "40.07%",
    "57.12",
    "46.20",
    "165",
    "71",
]

FORBIDDEN_VALUES = [
    "60,700",
    "15 个种子",
    "15个种子",
    "450 对",
    "450对",
    "300 对",
    "0.879988",
    "0.352816",
    "0.350703",
    "81/133/83",
    "80/186/31",
    "103/182/12",
    "严格英文",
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
    "证明",
    "B 优于 C",
    "C 优于 B",
]


def main() -> int:
    failures: list[str] = []
    checks = 0

    def expect(label: str, condition: bool) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            failures.append(label)

    expect("缺少第 8 章生成稿", CH.is_file())
    if not CH.is_file():
        print(f"检查项 {checks} 个，失败 {len(failures)} 个")
        for item in failures:
            print(f"  ✗ {item}")
        return 1
    text = CH.read_text(encoding="utf-8")
    count = chinese_char_count(text)
    expect(f"中文字符数 {count} 不在 3,300–4,300", 3_300 <= count <= 4_300)

    for heading in HEADINGS:
        expect(f"缺少标题：{heading}", heading in text)
    for value in REQUIRED:
        expect(f"缺少关键数字/表述：{value}", value in text)
    for value in FORBIDDEN_VALUES:
        expect(f"出现旧口径或逐评分人分布：{value}", value not in text)
    for phrase in FORBIDDEN_PHRASES:
        expect(f"出现禁用措辞：{phrase}", phrase not in text)

    expect("残留 {{CITE:", "{{CITE:" not in text)
    expect("残留 {{TABLE_", "{{TABLE_" not in text)
    expect("残留 {{...}} 占位符", not re.search(r"\{\{[^}]+\}\}", text))
    expect("残留 BUILD_NOTE", "<!--BUILD_NOTE-->" not in text and "<!--/BUILD_NOTE-->" not in text)
    expect("出现 Markdown 表格行", not re.search(r"^\s*\|", text, flags=re.M))
    expect("出现表8- 表题", "表8-" not in text)
    expect("出现插图引用", "![" not in text)
    expect("出现图8- 图题", "图8-" not in text)
    expect("出现上标引用", "<sup>[" not in text)
    expect("出现手写数字引用", not re.search(r"\[\d+\]", text))

    level2 = [line for line in text.splitlines() if line.startswith("## ")]
    expect(f"二级标题数量为 {len(level2)}，不是 5", len(level2) == 5)
    expect("二级标题不全是 8.x", all(line.startswith("## 8.") for line in level2))
    expect("出现三级标题", "### " not in text)
    expect("首行不是章标题", text.splitlines()[0] == HEADINGS[0])
    expect("出现 YAML front matter", not text.startswith("---"))

    for chapter in CHAPTERS:
        expect(f"缺少来源章节：{chapter.name}", chapter.is_file())
    source_text = "\n".join(
        chapter.read_text(encoding="utf-8") for chapter in CHAPTERS if chapter.is_file()
    )
    for token in TRACEABLE:
        expect(f"数字无法在第 1–7 章溯源：{token}", token in source_text)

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
