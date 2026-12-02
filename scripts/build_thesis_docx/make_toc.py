"""从预览 PDF 计算三级标题的实际页码，生成 toc_entries.json。

用法：
    python make_toc.py --pdf 毕业论文_合稿.pdf

说明：build.js 会读取同目录的 toc_entries.json，把页码写进目录的缓存条目。
目录同时保留 Word 的 TOC 域；在 Word 中改稿后，右键目录选择“更新域”即可重算。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

try:
    import pymupdf
except ImportError:  # pragma: no cover
    sys.exit("缺少 pymupdf：python -m pip install pymupdf")

BASE = Path(__file__).resolve().parent
DATA = json.loads((BASE / "thesis_content.json").read_text(encoding="utf-8"))


def norm(text: str) -> str:
    return re.sub(r"\s+", "", text)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", default="毕业论文_合稿.pdf")
    args = parser.parse_args()

    doc = pymupdf.open(args.pdf)
    pages = [page.get_text() for page in doc]
    abstract_idx = next(
        (i for i, text in enumerate(pages) if "数字音频消费的增长使播客" in text), None
    )
    if abstract_idx is None:
        raise SystemExit("找不到中文摘要页；请确认 PDF 由合稿 docx 生成")

    entries = [{"title": "摘  要", "level": 1}, {"title": "ABSTRACT", "level": 1}]
    for chapter in DATA["chapters"]:
        for block in chapter["blocks"]:
            if block["type"] == "heading" and block["level"] <= 3:
                entries.append({"title": block["text"], "level": block["level"]})
    entries += [{"title": "参考文献", "level": 1}, {"title": "致  谢", "level": 1}]

    start = abstract_idx
    out = []
    missing = []
    for entry in entries:
        target = norm(entry["title"])
        found = None
        for page_index in range(start, len(pages)):
            if any(
                norm(line).startswith(target)
                for line in pages[page_index].splitlines()
            ):
                found = page_index
                break
        if found is None:
            missing.append(entry["title"])
            out.append({**entry, "page": None})
        else:
            out.append({**entry, "page": found - abstract_idx + 1})
            start = found

    (BASE / "toc_entries.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"pages={doc.page_count} abstract_pdf_page={abstract_idx + 1} entries={len(out)} missing={len(missing)}")
    for title in missing:
        print("  未找到标题：", title)
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
