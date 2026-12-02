"""生成第 8 章正文：哈希守卫、剥离 BUILD_NOTE、拒绝占位符，写入最终 Markdown。"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_refs import (  # noqa: E402
    REFS_DIR,
    THESIS,
    load_json,
    sha256_file,
)

TEMPLATE = THESIS / "_第8章模板.md"
OUTPUT = THESIS / "第8章_总结与展望.md"


def strip_build_note(text: str) -> str:
    return re.sub(r"<!--BUILD_NOTE-->.*?<!--/BUILD_NOTE-->\n*", "", text, flags=re.S)


def chinese_char_count(text: str) -> int:
    return len(re.findall(r"[一-鿿]", text))


def main() -> int:
    parser = argparse.ArgumentParser(description="生成第 8 章正文")
    parser.add_argument("--order", default=str(REFS_DIR / "citation_order.json"))
    parser.add_argument("--template", default=str(TEMPLATE))
    parser.add_argument("--out", default=str(OUTPUT))
    args = parser.parse_args()

    template = Path(args.template)
    output = Path(args.out)
    if not template.is_file():
        raise SystemExit(f"找不到模板：{template}")

    payload = load_json(Path(args.order))
    expected = next(
        (chapter["sha256"] for chapter in payload.get("chapters", []) if chapter["no"] == 8),
        None,
    )
    if expected is None:
        raise SystemExit("citation_order.json 中没有第 8 章记录；先运行 build_refs.py --frozen")
    if sha256_file(template) != expected:
        raise SystemExit(
            "模板在编号之后被修改；先运行 build_refs.py --frozen 重新编号，再生成正文"
        )

    text = strip_build_note(template.read_text(encoding="utf-8"))
    if "{{CITE:" in text:
        raise SystemExit("第 8 章不应包含引用键")
    if "{{TABLE_" in text:
        raise SystemExit("第 8 章不应包含表格占位符")
    if re.search(r"\{\{[^}]+\}\}", text):
        raise SystemExit("仍有未替换的占位符")
    if "<!--BUILD_NOTE-->" in text or "<!--/BUILD_NOTE-->" in text:
        raise SystemExit("BUILD_NOTE 未剥离")
    if re.search(r"^\s*\|", text, flags=re.M):
        raise SystemExit("第 8 章不应包含 Markdown 表格")
    if "![" in text or "figures/fig8" in text:
        raise SystemExit("第 8 章不应包含插图")
    if "<sup>[" in text:
        raise SystemExit("第 8 章不应包含上标引用")
    if re.search(r"\[\d+\]", text):
        raise SystemExit("第 8 章不应包含手写数字引用")

    output.write_text(text, encoding="utf-8")
    print(f"已生成 {output}")
    print(f"  中文字符 {chinese_char_count(text)}；无引用、无表格、无插图")
    return 0


if __name__ == "__main__":
    sys.exit(main())
