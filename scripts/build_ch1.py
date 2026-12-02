"""生成第 1 章正文：替换引用键并写入最终 Markdown。"""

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

TEMPLATE = THESIS / "_第1章模板.md"
OUTPUT = THESIS / "第1章_绪论.md"
FIGURE = THESIS / "figures" / "fig1_1_technical_route.png"


def strip_build_note(text: str) -> str:
    return re.sub(r"<!--BUILD_NOTE-->.*?<!--/BUILD_NOTE-->\n*", "", text, flags=re.S)


def main() -> int:
    parser = argparse.ArgumentParser(description="生成第 1 章正文")
    parser.add_argument("--style", choices=("sup", "plain"), default="sup")
    parser.add_argument("--order", default=str(REFS_DIR / "citation_order.json"))
    args = parser.parse_args()

    if not TEMPLATE.is_file():
        raise SystemExit(f"找不到模板：{TEMPLATE}")
    order_payload = load_json(Path(args.order))
    expected_hash = None
    for chapter in order_payload.get("chapters", []):
        if chapter["no"] == 1:
            expected_hash = chapter["sha256"]
            break
    if expected_hash is None:
        raise SystemExit("citation_order.json 中没有第 1 章记录；先运行 build_refs.py --init-order")
    actual_hash = sha256_file(TEMPLATE)
    if actual_hash != expected_hash:
        raise SystemExit(
            "模板在编号之后被修改；先运行 build_refs.py --frozen 重新编号，再生成正文"
        )

    order = {row["key"]: row["n"] for row in order_payload["order"]}
    text = strip_build_note(TEMPLATE.read_text(encoding="utf-8"))
    rendered = render_citations(text, order, style=args.style)
    if "{{CITE:" in rendered:
        raise SystemExit("仍有未替换的引用键")
    if "{{TABLE_" in rendered:
        raise SystemExit("第 1 章不应包含表格占位符")
    OUTPUT.write_text(rendered, encoding="utf-8")
    print(f"已生成 {OUTPUT}")
    print(f"  引用 {len(order)} 条；样式 {args.style}")
    if not FIGURE.is_file():
        raise SystemExit(f"缺少图1-1：{FIGURE}；先运行 make_figures_ch1.py")
    if FIGURE.stat().st_size < 50_000:
        raise SystemExit(f"图1-1 过小：{FIGURE}（{FIGURE.stat().st_size} B）")
    print(f"  图1-1 -> {FIGURE.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
