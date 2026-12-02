"""参考文献池、引用编号与参考文献表校验。"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_refs import (  # noqa: E402
    CITE_RE,
    REFS_DIR,
    THESIS,
    chapter_manifest,
    extract_reference_block,
    find_docx,
    load_json,
    load_pool,
    pool_stats,
    read_docx_paragraphs,
    scan_citations,
    validate_pool,
)

BIB = THESIS / "参考文献.md"
GENERATED = {
    1: "第1章_绪论.md",
    2: "第2章_关键技术概述.md",
    3: "第3章_数据获取与预处理.md",
    4: "第4章_榜单格局与内容特征分析.md",
    5: "第5章_文本挖掘与内容表示.md",
    6: "第6章_内容推荐方案对比实验.md",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="校验参考文献池与引用编号")
    parser.add_argument("--recent-window", nargs=2, type=int, default=[2022, 2026])
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--frozen", action="store_true")
    parser.add_argument("--recheck-docx", action="store_true")
    parser.add_argument(
        "--docx-glob",
        default="/Users/yzh/thesis/旧/1122修改稿/附件3开题报告-2302520302028-*.docx",
    )
    args = parser.parse_args()

    failures: list[str] = []
    checks = 0

    def expect(label: str, condition: bool) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            failures.append(label)

    pool = load_pool()
    checks += 1
    for item in validate_pool(pool, strict=args.strict):
        failures.append(item)

    order_path = REFS_DIR / "citation_order.json"
    expect("缺少 refs/citation_order.json", order_path.is_file())
    if not order_path.is_file():
        print(f"检查项 {checks} 个，失败 {len(failures)} 个")
        for item in failures:
            print(f"  ✗ {item}")
        return 1
    order_payload = load_json(order_path)
    order = {row["key"]: row["n"] for row in order_payload["order"]}
    pool_keys = {entry["key"] for entry in pool["entries"]}

    expect("编号不是从 1 连续排列", sorted(order.values()) == list(range(1, len(order) + 1)))
    expect("文献池存在未被引用的条目", set(order) == pool_keys)
    expect("引用编号指向不存在的文献", all(key in pool_keys for key in order))

    # 模板：key 必须存在；不得手写 [n]
    hits = []
    for no, path in chapter_manifest():
        text = path.read_text(encoding="utf-8")
        expect(f"模板不存在：{path.name}", path.is_file())
        hits.extend(scan_citations(text, no, str(path.relative_to(PROJECT_ROOT))))
        manual = re.findall(r"\[\d+\]", CITE_RE.sub("", text))
        expect(f"{path.name} 存在手写数字引用：{manual[:5]}", not manual)

    hit_keys = {hit["key"] for hit in hits}
    expect("存在未写入模板的池条目", hit_keys == pool_keys)
    for key in hit_keys:
        expect(f"模板引用了池外 key：{key}", key in pool_keys)

    # 参考文献表
    expect("缺少 thesis/参考文献.md", BIB.is_file())
    if BIB.is_file():
        lines = [line for line in BIB.read_text(encoding="utf-8").splitlines() if line.startswith("[")]
        expect(f"参考文献表行数应为 {len(pool_keys)}，实际 {len(lines)}", len(lines) == len(pool_keys))
        parsed = []
        for line in lines:
            match = re.match(r"^\[(\d+)\]\s+(.+)$", line)
            expect(f"参考文献表行格式不合法：{line[:30]}", bool(match))
            if match:
                parsed.append((int(match.group(1)), match.group(2)))
        expect("参考文献表编号不连续", [n for n, _ in parsed] == list(range(1, len(parsed) + 1)))
        by_n = {n: body for n, body in parsed}
        for entry in pool["entries"]:
            number = order.get(entry["key"])
            expect(f"参考文献表与编号不一致：{entry['key']}", by_n.get(number) == entry["gbt_body"])

    # 生成稿不得残留 CITE
    for no, template in chapter_manifest():
        generated = THESIS / GENERATED.get(no, "")
        if generated.is_file():
            expect(f"{generated.name} 残留 {{{{CITE:}}}}", "{{CITE:" not in generated.read_text(encoding="utf-8"))

    # 统计
    stats = pool_stats(pool)
    expect(f"文献总数少于 15：{stats['total']}", stats["total"] >= 15)
    expect(f"外文文献少于 2：{stats['foreign']}", stats["foreign"] >= 2)
    if args.strict:
        expect(f"仍有 {stats['pending']} 条文献未核验", stats["pending"] == 0)

    if args.recheck_docx:
        docx = find_docx(args.docx_glob)
        extracted = extract_reference_block(read_docx_paragraphs(docx))
        by_legacy = {
            entry["legacy_no"]: entry
            for entry in pool["entries"]
            if entry.get("legacy_no") is not None
        }
        expect(f"docx 抽取条数应为 18，实际 {len(extracted)}", len(extracted) == 18)
        for raw in extracted:
            match = re.match(r"^\[(\d+)\]", raw)
            if not match:
                continue
            legacy = int(match.group(1))
            expect(f"docx 第 {legacy} 条与 refs.json 不一致", by_legacy.get(legacy, {}).get("raw") == raw)

    print(
        f"文献池：总数 {stats['total']}，外文 {stats['foreign']}，中文 {stats['chinese']}，"
        f"近五年 {stats['recent']}/{stats['total']} = {stats['recent_ratio'] * 100:.1f}%，"
        f"待核验 {stats['pending']}"
    )
    print(f"检查项 {checks} 个，失败 {len(failures)} 个")
    for item in failures:
        print(f"  ✗ {item}")
    if failures:
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
