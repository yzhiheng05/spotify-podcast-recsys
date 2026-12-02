"""参考文献池、引用编号与参考文献表生成。

子命令：
    --extract        从最终版开题报告 docx 抽取 18 条参考文献
    --build-pool     合并抽取结果与 refs/additions.json，写 refs/refs.json
    --check-pool     校验文献池并打印统计
    --init-order     首次按全文首次出现顺序编号
    --frozen         只追加新 key，已冻结编号不重排
    --renumber       忽略冻结，按首次出现重新编号
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFS_DIR = PROJECT_ROOT / "refs"
THESIS = PROJECT_ROOT / "thesis"
RECENT_WINDOW = (2022, 2026)
WORD_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
CITE_RE = re.compile(r"\{\{CITE:([^}]+)\}\}")
KEY_RE = re.compile(r"^[a-z][a-z0-9_]{2,40}$")
TEMPLATES = [(no, THESIS / f"_第{no}章模板.md") for no in range(1, 9)]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def write_json(path: Path, data: dict | list) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def find_docx(pattern: str) -> Path:
    matches = sorted(glob.glob(pattern))
    if len(matches) != 1:
        raise SystemExit(f"docx glob 应恰好匹配 1 个文件，实际 {len(matches)} 个：{pattern}")
    return Path(matches[0])


def read_docx_paragraphs(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
    paragraphs = []
    for paragraph in root.findall(".//w:p", WORD_NS):
        parts = []
        for element in paragraph.iter():
            tag = element.tag.split("}")[-1]
            if tag == "t":
                parts.append(element.text or "")
            elif tag == "tab":
                parts.append("\t")
            elif tag == "br":
                parts.append("\n")
        paragraphs.append("".join(parts))
    return paragraphs


def extract_reference_block(paragraphs: list[str]) -> list[str]:
    start = None
    for index, text in enumerate(paragraphs):
        if "主要参考文献" in text:
            start = index + 1
            break
    if start is None:
        raise SystemExit("docx 中没有找到「主要参考文献」段落")
    entries = []
    for text in paragraphs[start:]:
        stripped = text.strip()
        if not stripped:
            continue
        if "指导教师" in stripped:
            break
        match = re.match(r"^\[(\d+)\]\s*(.+)$", stripped)
        if not match:
            if entries:
                break
            continue
        entries.append(f"[{match.group(1)}] {match.group(2)}")
    return entries


def parse_reference(raw: str, legacy_no: int) -> dict:
    match = re.match(r"^\[(\d+)\]\s*(.+)$", raw)
    if not match:
        raise SystemExit(f"无法解析参考文献条目：legacy {legacy_no}")
    body = match.group(2)
    lang = "zh" if re.search(r"[一-鿿]", body) else "en"
    type_match = re.search(r"\[([A-Z/]+)\]", body)
    type_code = type_match.group(1) if type_match else "J"
    years = re.findall(r"(?<!\d)((?:19|20)\d{2})(?!\d)", body)
    year = int(years[-1]) if years else 0
    return {
        "legacy_no": legacy_no,
        "lang": lang,
        "type": type_code,
        "year": year,
        "raw": raw,
        "gbt_body": body,
        "is_foreign": lang == "en",
        "is_recent": RECENT_WINDOW[0] <= year <= RECENT_WINDOW[1],
        "source_kind": "docx",
        "verification": {
            "status": "verified_bibliographic",
            "checked_on": "2026-12-02",
            "sources": ["/Users/yzh/thesis/参考文献核查报告-附件3.html"],
            "boundary": "按开题报告核查报告的引用边界执行；不把计划口径写成实验结果。",
        },
        "citation_note": None,
    }


def format_school(body: str, lang: str) -> str:
    """按学校《写作与排版打印规范》的著录标点排版。

    - 中文条目：字段分隔用全角「．」，年卷期用「，」「（）」，页码前用「：」，
      页码范围用「～」；末尾保留半角「.」。
    - 外文条目：保留英文半角标点；只把页码范围改为「～」。
    - 论文集：学校格式不用 GB/T 7714 的「//」，改为「[C]. 文集名」。

    只改标点与论文集分隔符，不改文献内容、编号与文献类型标识。
    """
    text = body.strip()
    text = re.sub(r"\[C\]\s*//\s*", "[C]. ", text)
    if lang == "zh":
        core = text[:-1] if text.endswith(".") else text
        core = core.replace(".", "．")
        core = core.replace(",", "，")
        core = core.replace(":", "：")
        core = core.replace("(", "（").replace(")", "）")
        core = re.sub(r"(?<=\d)-(?=\d)", "～", core)
        return core + "."
    text = re.sub(r":\s*(\d+)\s*-\s*(\d+)(?=\.)", r": \1～\2", text)
    return text


def build_pool(extracted: list[str], additions: list[dict], key_map: dict[str, str]) -> dict:
    entries = []
    for raw in extracted:
        match = re.match(r"^\[(\d+)\]", raw)
        if not match:
            raise SystemExit(f"抽取条目缺少编号：{raw[:20]}...")
        legacy = int(match.group(1))
        key = key_map.get(str(legacy))
        if not key:
            raise SystemExit(f"旧编号 {legacy} 缺少 key 映射")
        entry = parse_reference(raw, legacy)
        entry["key"] = key
        entry["gbt_body"] = format_school(entry["gbt_body"], entry["lang"])
        entries.append(entry)
    for addition in additions:
        entry = dict(addition)
        entry.setdefault("legacy_no", None)
        entry.setdefault("raw", entry["gbt_body"])
        entry.setdefault("source_kind", "manual")
        entry["gbt_body"] = format_school(entry["gbt_body"], entry["lang"])
        entries.append(entry)
    pool = {
        "schema_version": 1,
        "source": {
            "docx_glob": "/Users/yzh/thesis/旧/1122修改稿/附件3开题报告-2302520302028-*.docx",
            "count_from_docx": len(extracted),
        },
        "policy": {
            "recent_window": list(RECENT_WINDOW),
            "min_total": 15,
            "min_foreign": 2,
            "numbering": "first_appearance_append_only",
        },
        "entries": entries,
    }
    return pool


def pool_stats(pool: dict) -> dict:
    entries = pool["entries"]
    total = len(entries)
    foreign = sum(1 for entry in entries if entry.get("is_foreign"))
    recent = sum(1 for entry in entries if entry.get("is_recent"))
    verified = sum(1 for entry in entries if entry.get("verification", {}).get("status") != "pending")
    return {
        "total": total,
        "foreign": foreign,
        "chinese": total - foreign,
        "recent": recent,
        "recent_ratio": recent / total if total else 0.0,
        "verified": verified,
        "pending": total - verified,
        "recent_window": list(RECENT_WINDOW),
    }


def validate_pool(pool: dict, strict: bool = False) -> list[str]:
    errors = []
    entries = pool.get("entries", [])
    keys = [entry.get("key", "") for entry in entries]
    if len(entries) != 23:
        errors.append(f"文献池应为 23 条，实际 {len(entries)} 条")
    if len(set(keys)) != len(keys):
        errors.append("存在重复 key")
    for entry in entries:
        key = entry.get("key", "")
        if not KEY_RE.match(key):
            errors.append(f"key 格式不合法：{key!r}")
        for field in ("gbt_body", "year", "lang", "type"):
            if not entry.get(field):
                errors.append(f"{key} 缺少字段 {field}")
    stats = pool_stats(pool)
    if stats["total"] < pool.get("policy", {}).get("min_total", 15):
        errors.append("文献总数少于 15")
    if stats["foreign"] < pool.get("policy", {}).get("min_foreign", 2):
        errors.append("外文文献少于 2 篇")
    if strict and stats["pending"]:
        errors.append(f"仍有 {stats['pending']} 条文献未核验")
    return errors


def load_pool(path: Path = REFS_DIR / "refs.json") -> dict:
    if not path.is_file():
        raise SystemExit(f"找不到文献池：{path}；先运行 --build-pool")
    return load_json(path)


def scan_citations(text: str, chapter_no: int, chapter_file: str) -> list[dict]:
    hits = []
    for match in CITE_RE.finditer(text):
        keys = [item.strip() for item in match.group(1).split(",") if item.strip()]
        if not keys:
            continue
        for key in keys:
            if not KEY_RE.match(key):
                raise SystemExit(f"引用 key 格式不合法：{key!r}（{chapter_file}）")
            hits.append(
                {
                    "key": key,
                    "chapter_no": chapter_no,
                    "chapter_file": chapter_file,
                    "offset": match.start(),
                }
            )
    return hits


def assign_numbers(
    hits: list[dict],
    pool: dict,
    frozen: dict[str, int] | None = None,
    append_only: bool = False,
) -> tuple[dict[str, int], list[str]]:
    pool_keys = {entry["key"] for entry in pool["entries"]}
    errors = []
    order: dict[str, int] = {}
    if append_only and frozen:
        order.update(frozen)
        next_n = max(frozen.values(), default=0) + 1
    else:
        next_n = 1
    for hit in hits:
        key = hit["key"]
        if key not in pool_keys:
            errors.append(f"引用 key 不在文献池中：{key}")
            continue
        if key not in order:
            order[key] = next_n
            next_n += 1
    if append_only and frozen:
        missing = [key for key in frozen if key not in {hit['key'] for hit in hits}]
        for key in missing:
            errors.append(f"已冻结的 key 不再被引用：{key}")
    return order, errors


def format_citation_numbers(numbers: list[int]) -> str:
    unique = sorted(set(numbers))
    if not unique:
        return ""
    parts = []
    start = prev = unique[0]
    for number in unique[1:]:
        if number == prev + 1:
            prev = number
            continue
        parts.append(f"{start}-{prev}" if prev - start >= 2 else
                     (f"{start},{prev}" if prev != start else str(start)))
        start = prev = number
    parts.append(f"{start}-{prev}" if prev - start >= 2 else
                 (f"{start},{prev}" if prev != start else str(start)))
    return ",".join(parts)


def render_citations(text: str, order: dict[str, int], style: str = "sup") -> str:
    def replace(match: re.Match) -> str:
        keys = [item.strip() for item in match.group(1).split(",") if item.strip()]
        numbers = [order[key] for key in keys]
        rendered = f"[{format_citation_numbers(numbers)}]"
        return f"<sup>{rendered}</sup>" if style == "sup" else rendered

    return CITE_RE.sub(replace, text)


def format_bibliography(pool: dict, order: dict[str, int]) -> str:
    entries = sorted(pool["entries"], key=lambda entry: order.get(entry["key"], 10**9))
    lines = ["# 参考文献", ""]
    for entry in entries:
        number = order.get(entry["key"])
        if number is None:
            raise SystemExit(f"文献未被引用：{entry['key']}")
        lines.append(f"[{number}] {entry['gbt_body']}")
    return "\n".join(lines) + "\n"


def chapter_manifest() -> list[tuple[int, Path]]:
    return [(no, path) for no, path in TEMPLATES if path.is_file()]


def order_payload(
    pool: dict,
    order: dict[str, int],
    hits: list[dict],
    manifest: list[tuple[int, Path]],
) -> dict:
    counts = Counter(hit["key"] for hit in hits)
    first = {}
    for hit in hits:
        first.setdefault(hit["key"], hit)
    order_rows = []
    for key, number in sorted(order.items(), key=lambda item: item[1]):
        hit = first[key]
        order_rows.append(
            {
                "n": number,
                "key": key,
                "first_chapter": hit["chapter_no"],
                "first_offset": hit["offset"],
                "count": counts[key],
            }
        )
    chapters = [
        {"no": no, "file": str(path.relative_to(PROJECT_ROOT)), "sha256": sha256_file(path)}
        for no, path in manifest
    ]
    payload = {
        "schema_version": 1,
        "policy": {
            "mode": "append_only",
            "style": "sup",
            "compress_ranges": True,
            "recent_window": list(RECENT_WINDOW),
        },
        "pool_sha256": sha256_file(REFS_DIR / "refs.json"),
        "stats": pool_stats(pool),
        "chapters": chapters,
        "order": order_rows,
    }
    payload["hash"] = sha256_bytes(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
    )
    return payload


def cmd_extract(args: argparse.Namespace) -> None:
    docx = find_docx(args.docx_glob)
    paragraphs = read_docx_paragraphs(docx)
    entries = extract_reference_block(paragraphs)
    if len(entries) != 18:
        raise SystemExit(f"应抽取 18 条参考文献，实际 {len(entries)} 条")
    legacy = [int(re.match(r"^\[(\d+)\]", entry).group(1)) for entry in entries]
    if legacy != list(range(1, 19)):
        raise SystemExit(f"参考文献编号不连续：{legacy}")
    output = REFS_DIR / "refs_extracted.json"
    write_json(
        output,
        {
            "source_docx": str(docx),
            "source_sha256": sha256_file(docx),
            "count": len(entries),
            "entries": entries,
        },
    )
    print(f"已抽取 {len(entries)} 条 -> {output}")
    print(f"docx SHA-256: {sha256_file(docx)}")


def cmd_build_pool(_: argparse.Namespace) -> None:
    extracted_path = REFS_DIR / "refs_extracted.json"
    if not extracted_path.is_file():
        raise SystemExit("先运行 --extract")
    extracted = load_json(extracted_path)["entries"]
    additions = load_json(REFS_DIR / "additions.json")
    key_map = load_json(REFS_DIR / "ref_keys.json")
    pool = build_pool(extracted, additions, key_map)
    errors = validate_pool(pool, strict=False)
    if errors:
        raise SystemExit("文献池校验失败：\n" + "\n".join(f"  ✗ {item}" for item in errors))
    write_json(REFS_DIR / "refs.json", pool)
    stats = pool_stats(pool)
    print(f"已生成 {REFS_DIR / 'refs.json'}")
    print(
        f"总数 {stats['total']}；外文 {stats['foreign']}；中文 {stats['chinese']}；"
        f"近五年 {stats['recent']}/{stats['total']} = {stats['recent_ratio'] * 100:.1f}%"
    )


def cmd_check_pool(args: argparse.Namespace) -> None:
    pool = load_pool()
    errors = validate_pool(pool, strict=args.strict)
    stats = pool_stats(pool)
    print(
        f"总数 {stats['total']}；外文 {stats['foreign']}；中文 {stats['chinese']}；"
        f"近五年 {stats['recent']}/{stats['total']} = {stats['recent_ratio'] * 100:.1f}%；"
        f"待核验 {stats['pending']}"
    )
    if errors:
        for item in errors:
            print(f"  ✗ {item}")
        raise SystemExit(1)
    print("文献池校验通过")


def cmd_number(args: argparse.Namespace) -> None:
    pool = load_pool()
    errors = validate_pool(pool, strict=False)
    if errors:
        raise SystemExit("文献池校验失败：\n" + "\n".join(f"  ✗ {item}" for item in errors))
    manifest = chapter_manifest()
    if not manifest:
        raise SystemExit("没有找到任何章节模板")
    hits = []
    for no, path in manifest:
        hits.extend(scan_citations(path.read_text(encoding="utf-8"), no, str(path.relative_to(PROJECT_ROOT))))
    frozen = None
    append_only = False
    order_path = REFS_DIR / "citation_order.json"
    if args.frozen:
        if not order_path.is_file():
            raise SystemExit("没有 citation_order.json；先运行 --init-order")
        frozen = {row["key"]: row["n"] for row in load_json(order_path)["order"]}
        append_only = True
    order, assign_errors = assign_numbers(hits, pool, frozen=frozen, append_only=append_only)
    if assign_errors:
        raise SystemExit("编号失败：\n" + "\n".join(f"  ✗ {item}" for item in assign_errors))
    payload = order_payload(pool, order, hits, manifest)
    write_json(order_path, payload)
    bibliography = format_bibliography(pool, order)
    (THESIS / "参考文献.md").write_text(bibliography, encoding="utf-8")
    print(f"已生成 {order_path} 与 thesis/参考文献.md")
    for row in payload["order"]:
        print(f"  [{row['n']}] {row['key']} (第 {row['first_chapter']} 章, {row['count']} 次)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="参考文献池与引用编号")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--extract", action="store_true")
    group.add_argument("--build-pool", action="store_true")
    group.add_argument("--check-pool", action="store_true")
    group.add_argument("--init-order", action="store_true")
    group.add_argument("--frozen", action="store_true")
    group.add_argument("--renumber", action="store_true")
    parser.add_argument(
        "--docx-glob",
        default="/Users/yzh/thesis/旧/1122修改稿/附件3开题报告-2302520302028-*.docx",
    )
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args(argv)

    if args.extract:
        cmd_extract(args)
    elif args.build_pool:
        cmd_build_pool(args)
    elif args.check_pool:
        cmd_check_pool(args)
    elif args.init_order:
        cmd_number(args)
    elif args.frozen:
        cmd_number(args)
    elif args.renumber:
        cmd_number(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
