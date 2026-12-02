"""核对第 7 章正文里的表格、数字、图与测试证据。

两类检查：
1. **表格完整性**：用与 build_ch7.py 相同的逻辑重新生成七张表，逐字确认文中表格与现算结果一致。
2. **正文断言**：把正文中会出现的数字写成断言，每条都从 artifacts、源码或证据现场取值比对。
   这不是替代人工复核，而是防止手抄错误。

用法：
    .venv/bin/python scripts/verify_ch7.py --artifacts-dir <artifacts>          # 只核对
    .venv/bin/python scripts/verify_ch7.py --refresh --artifacts-dir <artifacts> --env-file <env>  # 先重跑证据与 build
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_ch7 import (  # noqa: E402
    FIGURES,
    RUN_ID_DEFAULT,
    STAGE1_RUN_ID_DEFAULT,
    build_blocks,
    load_inputs,
)

CH = PROJECT_ROOT / "thesis" / "第7章_系统实现与测试.md"
FIG_DIR = PROJECT_ROOT / "thesis" / "figures"
FORBIDDEN_PHRASES = (
    "显著优于",
    "最受欢迎",
    "播放最多",
    "最优",
    "证明",
    "首次",
    "填补空白",
    "大幅",
    "精准",
)
CAPTIONS = {
    "fig7_1_system_architecture.png": "图14 系统总体架构与数据流",
    "fig7_2_overview_page.png": "图15 系统总览页",
    "fig7_3_markets_page.png": "图16 市场对比页",
    "fig7_4_episode_similar_page.png": "图17 冻结种子单集页与相似推荐",
    "fig7_5_evaluation_page.png": "图18 实验评测页",
}


def prose_only(markdown: str) -> str:
    """去掉 Markdown 表格行，只保留正文。"""
    return "\n".join(
        line for line in markdown.splitlines() if not line.lstrip().startswith("|")
    )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refresh(args: argparse.Namespace) -> None:
    collect_cmd = [
        args.python,
        "scripts/collect_ch7_evidence.py",
        "--artifacts-dir",
        str(Path(args.artifacts_dir).expanduser().resolve()),
        "--run-id",
        args.run_id,
        "--out",
        str(Path(args.evidence).resolve()),
    ]
    if args.env_file:
        collect_cmd += ["--env-file", args.env_file]
    subprocess.run(collect_cmd, cwd=PROJECT_ROOT, check=True)

    build_cmd = [
        args.python,
        "scripts/build_ch7.py",
        "--run-id",
        args.run_id,
        "--stage1-run-id",
        args.stage1_run_id,
        "--artifacts-dir",
        str(Path(args.artifacts_dir).expanduser().resolve()),
        "--evidence",
        str(Path(args.evidence).resolve()),
        "--out",
        str(CH),
    ]
    subprocess.run(build_cmd, cwd=PROJECT_ROOT, check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="核对第 7 章正文")
    parser.add_argument("--run-id", default=RUN_ID_DEFAULT)
    parser.add_argument("--stage1-run-id", default=STAGE1_RUN_ID_DEFAULT)
    parser.add_argument("--artifacts-dir", default=str(PROJECT_ROOT / "artifacts"))
    parser.add_argument("--evidence", default=str(PROJECT_ROOT / "thesis" / "ch7_evidence.json"))
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--refresh", action="store_true", help="先重跑证据与 build，再核对")
    args = parser.parse_args(argv)

    if args.refresh:
        refresh(args)

    inputs = load_inputs(args)
    text = CH.read_text(encoding="utf-8")
    prose = prose_only(text)
    failures: list[str] = []
    checks = 0

    def expect(label: str, needle: str, haystack: str = prose) -> None:
        nonlocal checks
        checks += 1
        if needle not in haystack:
            failures.append(f"{label}：正文未出现 {needle!r}")

    def expect_absent(label: str, needle: str, haystack: str = prose) -> None:
        nonlocal checks
        checks += 1
        if needle in haystack:
            failures.append(f"{label}：正文不应出现 {needle!r}")

    # ---------- 1. 表格完整性 ----------
    blocks = build_blocks(inputs)
    for key, block in blocks.items():
        checks += 1
        if block not in text:
            failures.append(f"{key}：文中表格与现算结果不一致（可能被手改过）")

    # ---------- 2. 结构 ----------
    for section in range(1, 10):
        expect(f"7.{section} 标题", f"## 7.{section} ")
    expect_absent("不应出现第 6 章标题", "## 6.")
    for table in range(1, 8):
        # 全文连续编号：第 7 章表 1–7 对应表 29–35
        expect(f"表{28 + table} 标题", f"表{28 + table} ")
    checks += 1
    if len(re.findall(r"^### 7\.", text, flags=re.M)) != 15:
        failures.append("三级标题数量不为 15")
    checks += 1
    if re.search(r"^## (?!7\.)", text, flags=re.M):
        failures.append("存在非 7.x 的二级标题")

    # ---------- 3. 图 ----------
    manifest_path = FIG_DIR / "figures_ch7.json"
    checks += 1
    if not manifest_path.is_file():
        failures.append(f"缺少图清单：{manifest_path}")
        manifest = {}
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("figures", {})
    checks += 1
    if set(entries) != set(FIGURES):
        failures.append(f"图清单与预期不一致：{sorted(entries)}")
    for name, caption in CAPTIONS.items():
        expect(f"{caption} 引用", f"figures/{name}")
        expect(f"{caption} 图题", caption)
        checks += 1
        path = FIG_DIR / name
        if not path.is_file():
            failures.append(f"缺少图片：{path}")
        elif path.stat().st_size < FIGURES[name]:
            failures.append(f"图片过小：{path}（{path.stat().st_size} B）")
        elif entries.get(name, {}).get("sha256") != sha256(path):
            failures.append(f"图片哈希与清单不一致：{name}")

    # ---------- 4. 数据库与装载 ----------
    corpus = inputs["corpus"]
    ingest = inputs["ingest"]
    topics = inputs["topic_rows"]
    expect("基础计数-榜单", f"{ingest['chart_rows']:,}")
    expect("基础计数-单集", f"{ingest['episodes']:,}")
    expect("基础计数-节目", f"{ingest['shows']:,}")
    expect("宽口径英文", f"{ingest['cleaning']['english']:,}")
    expect("可推荐单集", f"{ingest['cleaning']['recommendable']:,}")
    expect("语料文档数", f"{corpus['n_docs']:,}")
    expect("表总数", "26 张表")
    expect("基础表数", "基础 8 张")
    expect("阶段 5 表数", "阶段 5 追加 18 张")
    expect("主题非零总行", f"{topics['total']:,}")
    expect("LDA 非零行", f"{topics['lda']:,}")
    expect("NMF 非零行", f"{topics['nmf']:,}")
    expect("主题完整行", f"{topics['full']:,}")
    checks += 1
    if inputs["load_report"]["elapsed_seconds"] != 19.0:
        failures.append("装载耗时证据不是 19.0 秒")
    expect("装载耗时", "约 19 秒")

    # ---------- 5. API 与前端 ----------
    expect("API 端点数", "13 个")
    expect("前端路由数", "7 个")
    expect("前端导航数", "5 个")

    # ---------- 6. 评测与测试 ----------
    metrics = inputs["metrics"]
    agreement = metrics["agreement"]
    pytest = inputs["evidence"]["pytest"]
    smoke = inputs["evidence"]["smoke"]
    expect("种子数", f"{metrics['n_seeds']} 个")
    expect("评分对数", f"{metrics['n_pairs']} 对")
    for scheme in "ABC":
        expect(f"NDCG（{scheme}）", f"{metrics['metrics'][scheme]['ndcg_mean']:.6f}")
    expect("kappa", f"{agreement['kappa']:.6f}")
    expect("完全一致率", f"{agreement['exact_rate']:.6f}")
    expect("pytest 项数", f"{pytest['passed']} 项")
    expect("pytest 文件数", f"{pytest['files']} 个测试文件")
    expect("pytest def 数", f"{pytest['def_tests']} 个 `def test_`")
    expect("阶段 5 测试数", f"阶段 5 新增 4 个文件、{pytest['stage5_collected']} 项")
    expect("smoke 项数", f"集成 smoke 共 {smoke['checks']} 项")
    expect("Top10 组数", f"{metrics['n_seeds'] * 3} 组")
    expect(
        "Top10 逐字一致",
        f"{metrics['n_seeds'] * 3} 组逐字一致",
        haystack=blocks["{{TABLE_7_7}}"],
    )

    # ---------- 7. 构建卫生与字数 ----------
    checks += 1
    if re.search(r"\{\{[^}]+\}\}", text):
        failures.append("生成稿仍有未替换的占位符")
    checks += 1
    if "<!--BUILD_NOTE-->" in text or "<!--/BUILD_NOTE-->" in text:
        failures.append("生成稿仍含 BUILD_NOTE 块")
    checks += 1
    chinese = len(re.findall(r"[一-鿿]", prose))
    if not (4_800 <= chinese <= 6_300):
        failures.append(f"正文中文字符数 {chinese} 不在 4,800–6,300 之间")
    for phrase in FORBIDDEN_PHRASES:
        expect_absent(f"禁用措辞 {phrase}", phrase)

    # ---------- 结果 ----------
    print(f"检查项 {checks} 个，失败 {len(failures)} 个（正文中文字符 {chinese}）")
    for item in failures:
        print(f"  ✗ {item}")
    if failures:
        raise SystemExit(1)
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
