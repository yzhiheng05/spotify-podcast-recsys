"""生成第 2 章正文：替换引用键并写入最终 Markdown。"""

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
    render_citations,
    sha256_file,
)

TEMPLATE = THESIS / "_第2章模板.md"
OUTPUT = THESIS / "第2章_关键技术概述.md"


def strip_build_note(text: str) -> str:
    return re.sub(r"<!--BUILD_NOTE-->.*?<!--/BUILD_NOTE-->\n*", "", text, flags=re.S)


def main() -> int:
    parser = argparse.ArgumentParser(description="生成第 2 章正文")
    parser.add_argument("--style", choices=("sup", "plain"), default="sup")
    parser.add_argument("--order", default=str(REFS_DIR / "citation_order.json"))
    args = parser.parse_args()

    if not TEMPLATE.is_file():
        raise SystemExit(f"找不到模板：{TEMPLATE}")
    order_payload = load_json(Path(args.order))
    expected_hash = None
    for chapter in order_payload.get("chapters", []):
        if chapter["no"] == 2:
            expected_hash = chapter["sha256"]
            break
    if expected_hash is None:
        raise SystemExit("citation_order.json 中没有第 2 章记录；先运行 build_refs.py --frozen")
    if sha256_file(TEMPLATE) != expected_hash:
        raise SystemExit("模板在编号之后被修改；先运行 build_refs.py --frozen 重新编号")

    order = {row["key"]: row["n"] for row in order_payload["order"]}
    text = strip_build_note(TEMPLATE.read_text(encoding="utf-8"))
    rendered = render_citations(text, order, style=args.style)
    if "{{CITE:" in rendered:
        raise SystemExit("仍有未替换的引用键")
    if "{{TABLE_" in rendered:
        raise SystemExit("第 2 章表格是静态表，不应包含表格占位符")
    OUTPUT.write_text(rendered, encoding="utf-8")
    print(f"已生成 {OUTPUT}")
    print(f"  引用 {len(order)} 条；样式 {args.style}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
