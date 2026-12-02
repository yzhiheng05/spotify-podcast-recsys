"""Parse the Markdown thesis into a JSON structure for the docx generator."""
from __future__ import annotations

import json
import re
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
THESIS = ROOT / "thesis"
OUT = Path(__file__).resolve().parent / "thesis_content.json"

CHAPTERS = [
    "第1章_绪论.md",
    "第2章_关键技术概述.md",
    "第3章_数据获取与预处理.md",
    "第4章_榜单格局与内容特征分析.md",
    "第5章_文本挖掘与内容表示.md",
    "第6章_内容推荐方案对比实验.md",
    "第7章_系统实现与测试.md",
    "第8章_总结与展望.md",
]

SUP_RE = re.compile(r"<sup>(.*?)</sup>")
TABLE_CAPTION_RE = re.compile(r"^表(\d+)\s+(.+)$")
FIG_CAPTION_RE = re.compile(r"^图(\d+)\s+(.+)$")
IMG_RE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)$")
EQ_RE = re.compile(r"^\{\{EQ:(\d+-\d+)\}\}$")


def parse_code_plain(text: str) -> list[dict]:
    runs = []
    for index, part in enumerate(text.split("`")):
        if not part:
            continue
        runs.append({"text": part, "code": index % 2 == 1})
    return runs


def parse_inline(text: str) -> list[dict]:
    runs: list[dict] = []
    pos = 0
    for match in SUP_RE.finditer(text):
        runs.extend(parse_code_plain(text[pos : match.start()]))
        runs.append({"text": match.group(1), "sup": True})
        pos = match.end()
    runs.extend(parse_code_plain(text[pos:]))
    return runs


def parse_inline_bold(text: str) -> list[dict]:
    runs: list[dict] = []
    for index, part in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if not part:
            continue
        if index % 2 == 1:
            runs.append({"text": part, "bold": True})
        else:
            runs.extend(parse_code_plain(part))
    return runs


def split_table_row(line: str) -> list[str]:
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    return cells


def parse_table(lines: list[str], start: int) -> tuple[dict, int]:
    rows = []
    i = start
    while i < len(lines) and lines[i].lstrip().startswith("|"):
        rows.append(split_table_row(lines[i]))
        i += 1
    if not rows:
        return {"type": "table", "header": [], "rows": [], "align": []}, i
    header = rows[0]
    sep = rows[1] if len(rows) > 1 and re.fullmatch(r"[\s:\-\|]+", lines[start + 1].strip()) else None
    align = []
    body_start = 1
    if sep is not None:
        for cell in rows[1]:
            left = cell.startswith(":")
            right = cell.endswith(":")
            align.append("center" if left and right else ("right" if right else "left"))
        body_start = 2
    else:
        align = ["left"] * len(header)
    body = rows[body_start:]
    width = len(header)
    normalized = []
    for row in body:
        row = row[:width] + [""] * max(0, width - len(row))
        normalized.append([parse_inline(cell) for cell in row])
    return {
        "type": "table",
        "header": [parse_inline(cell) for cell in header],
        "rows": normalized,
        "align": align[:width] + ["left"] * max(0, width - len(align)),
    }, i


def image_block(path: Path, alt: str) -> dict:
    with Image.open(path) as img:
        width, height = img.size
    max_w, max_h = 580, 720
    scale = min(max_w / width, max_h / height, 1.0)
    return {
        "type": "image",
        "path": str(path.relative_to(ROOT)),
        "width": round(width * scale),
        "height": round(height * scale),
        "alt": alt,
    }


def parse_chapter(filename: str) -> dict:
    path = THESIS / filename
    lines = path.read_text(encoding="utf-8").splitlines()
    blocks: list[dict] = []
    title = None
    i = 0
    while i < len(lines):
        raw = lines[i]
        line = raw.strip()
        if not line:
            i += 1
            continue
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            text = line.lstrip("#").strip()
            if level == 1:
                text = re.sub(r"^第\s*(\d+)\s*章\s*", r"第\1章 ", text)
                title = text
            blocks.append({"type": "heading", "level": level, "text": text})
            i += 1
            continue
        m = IMG_RE.match(line)
        if m:
            alt, rel = m.group(1), m.group(2)
            blocks.append(image_block(THESIS / rel, alt))
            i += 1
            j = i
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and FIG_CAPTION_RE.match(lines[j].strip()):
                blocks.append({"type": "caption", "text": lines[j].strip()})
                i = j + 1
            continue
        if TABLE_CAPTION_RE.match(line):
            # caption only if the next non-empty line starts a pipe table
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].lstrip().startswith("|"):
                blocks.append({"type": "caption", "text": line})
                i = j
                table, i = parse_table(lines, i)
                blocks.append(table)
                continue
        if line.startswith("|"):
            table, i = parse_table(lines, i)
            blocks.append(table)
            continue
        m = EQ_RE.match(line)
        if m:
            blocks.append({"type": "formula", "id": m.group(1)})
            i += 1
            continue
        # paragraph: collect consecutive non-block lines
        para = [line]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if not nxt or nxt.startswith("#") or nxt.startswith("|") or nxt.startswith("![") or TABLE_CAPTION_RE.match(nxt):
                break
            para.append(nxt)
            i += 1
        blocks.append({"type": "paragraph", "runs": parse_inline(" ".join(para))})
    return {"file": filename, "title": title, "blocks": blocks}


def parse_abstract() -> tuple[dict, dict]:
    text = (THESIS / "摘要.md").read_text(encoding="utf-8")
    zh_part = text.split("# 摘  要", 1)[1].split("# ABSTRACT", 1)[0]
    en_part = text.split("# ABSTRACT", 1)[1]
    zh_body, zh_kw = zh_part.split("**关键词：**", 1)
    en_body, en_kw = en_part.split("**Key words:**", 1)
    zh = {
        "heading": "摘  要",
        "paragraphs": [parse_inline_bold(p.strip()) for p in zh_body.strip().split("\n\n") if p.strip()],
        "keywords": [k.strip() for k in zh_kw.strip().split("；") if k.strip()],
    }
    en = {
        "heading": "ABSTRACT",
        "paragraphs": [parse_inline_bold(p.strip()) for p in en_body.strip().split("\n\n") if p.strip()],
        "keywords": [k.strip() for k in en_kw.strip().split(",") if k.strip()],
    }
    return zh, en


def parse_references() -> list[dict]:
    lines = (THESIS / "参考文献.md").read_text(encoding="utf-8").splitlines()
    entries = []
    for line in lines:
        m = re.match(r"^\[(\d+)\]\s+(.+)$", line.strip())
        if m:
            entries.append({"n": int(m.group(1)), "text": m.group(2)})
    return entries


def parse_meta() -> dict:
    return json.loads((Path(__file__).resolve().parent / "meta.json").read_text(encoding="utf-8"))


def main() -> None:
    meta = parse_meta()
    zh, en = parse_abstract()
    chapters = [parse_chapter(f) for f in CHAPTERS]
    refs = parse_references()
    ack = [
        f"本论文是在指导教师{meta['advisor']}老师的悉心指导下完成的。从选题、研究方案设计到论文撰写，老师都给予了耐心指导和细致修改，在此表示衷心感谢。",
        "感谢在数据整理、人工评分与系统测试中提供帮助的同学，他们的复核意见使我能够检查评分口径的一致性。",
        "感谢家人一直以来的理解与支持。",
        f"最后，感谢{meta['department']}各位老师在本科阶段的教导。",
    ]
    payload = {
        "meta": meta,
        "abstract_zh": zh,
        "abstract_en": en,
        "chapters": chapters,
        "references": refs,
        "acknowledgment": ack,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    print("meta:", {k: v for k, v in meta.items() if k != "name"})
    print("chapters:", [(c["title"], len(c["blocks"])) for c in chapters])
    print("refs:", len(refs), "abstract zh/en paragraphs:", len(zh["paragraphs"]), len(en["paragraphs"]))


if __name__ == "__main__":
    main()
