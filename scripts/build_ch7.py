"""生成第 7 章正文：把模板里的表格占位符替换为从 artifacts、源码与证据生成的 Markdown 表格。

为什么要有这一步：论文要求数字不得手抄。表格里的计数、指标、表名、端点与路由
全部从冻结 artifacts、schema.sql、app.py、router.js 与 thesis/ch7_evidence.json
现算现取；模板只写正文文字。

用法（在 worktree 根目录）：
    MAIN=/Users/yzh/thesis/podcast_system
    $MAIN/.venv/bin/python scripts/build_ch7.py \
        --artifacts-dir "$MAIN/artifacts" --evidence thesis/ch7_evidence.json

输入：thesis/_第7章模板.md（可编辑的正文源文件）
输出：thesis/第7章_系统实现与测试.md（生成物，每次运行覆盖）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_ID_DEFAULT = "20261201-stage3-3809e04"
STAGE1_RUN_ID_DEFAULT = "20261201-stage1-136d6ea"

FIGURES = {
    "fig7_1_system_architecture.png": 50_000,
    "fig7_2_overview_page.png": 100_000,
    "fig7_3_markets_page.png": 100_000,
    "fig7_4_episode_similar_page.png": 100_000,
    "fig7_5_evaluation_page.png": 100_000,
}

BASE_TABLES = (
    "shows",
    "episodes",
    "chart_entries",
    "topic_terms",
    "episode_topics",
    "eval_seeds",
    "eval_pairs",
    "eval_metrics",
)
STAGE5_TABLES = (
    "stage5_meta",
    "market_overlap",
    "market_concentration",
    "market_concentration_daily",
    "market_top_shows",
    "market_duration",
    "duration_summary",
    "market_rank_move",
    "episode_history",
    "episode_market_history",
    "topic_summary",
    "topic_representatives",
    "recommendation_items",
    "eval_runs",
    "eval_per_seed",
    "eval_agreement",
    "eval_stability",
    "eval_metrics_reviewer",
)

# 表7-2：类别 -> (表名, 用途, 作用域)
TABLE_GROUPS = (
    ("基础：节目与单集", ("shows", "episodes"), "节目元数据、单集文本与可推荐标记", "全局"),
    ("基础：榜单", ("chart_entries",), "日期 × 市场 × 名次的 312,000 行榜单", "全局"),
    ("基础：主题", ("topic_terms", "episode_topics"), "主题词与单集主题权重", "全局"),
    ("基础：评测", ("eval_seeds", "eval_pairs", "eval_metrics"), "10 个种子、297 对评分与汇总指标", "run"),
    (
        "阶段 5：榜单分析",
        (
            "market_overlap",
            "market_concentration",
            "market_concentration_daily",
            "market_top_shows",
            "market_duration",
            "duration_summary",
            "market_rank_move",
        ),
        "市场重叠、集中度、Top 节目、时长与排名变化",
        "全局",
    ),
    ("阶段 5：单集历史", ("episode_history", "episode_market_history"), "跨市场与分市场的在榜汇总", "全局"),
    ("阶段 5：主题摘要", ("topic_summary", "topic_representatives"), "主题占比、Top 词与代表单集", "全局"),
    (
        "阶段 5：推荐与评测",
        (
            "recommendation_items",
            "eval_runs",
            "eval_per_seed",
            "eval_agreement",
            "eval_stability",
            "eval_metrics_reviewer",
        ),
        "冻结 Top10、逐种子指标、一致性与复核敏感性",
        "run",
    ),
    ("阶段 5：元信息", ("stage5_meta",), "run_id、装载时间、哈希与行数", "全局"),
)

# 表7-4：路径 -> (用途, 主要参数, 错误语义)
API_SPECS = {
    "/api/health": ("健康检查与关键计数", "无", "DB 异常 503"),
    "/api/overview": ("总览 KPI 与指标摘要", "无", "—"),
    "/api/charts/filters": ("可用日期、市场与缺档日期", "无", "—"),
    "/api/charts": ("指定日期与市场的 Top200", "date, market, page, page_size", "400；缺档 200 found=false"),
    "/api/markets": ("市场重叠、集中度、时长与排名变化", "无", "—"),
    "/api/markets/<region>": ("单市场汇总、Top 节目与 HHI 趋势", "region, limit", "400；404"),
    "/api/episodes/<episode_uri>": ("单集详情、主题分布与榜单历史", "episode_uri", "404"),
    "/api/topics": ("LDA 或 NMF 主题列表", "model", "400"),
    "/api/topics/<model>/<topic_id>": ("主题词与代表单集", "model, topic_id", "400；404"),
    "/api/seeds": ("10 个冻结种子", "run_id", "空列表 200"),
    "/api/recommend": ("种子的 A/B/C 冻结 Top10", "seed_id, scheme, run_id", "400；404"),
    "/api/similar": ("任意可推荐单集的相似 Top10", "episode_uri, scheme, top_k", "400；404；available=false；503"),
    "/api/evaluation": ("正式指标、逐种子、一致性与稳定性", "run_id", "未装载 200 found=false"),
}

# 表7-5：路径 -> (页面, 主要内容, 主要接口)
ROUTE_SPECS = {
    "/": ("总览", "8 个 KPI、三方案指标、10 个种子", "overview, seeds"),
    "/charts": ("榜单总览", "日期/市场筛选、Top200 表与分页", "charts/filters, charts"),
    "/markets": ("市场对比", "重叠热力图、HHI/CR10、时长与排名变化", "markets, markets/<region>"),
    "/episodes/:uri": ("单集详情", "详情、相似推荐、实验模式、主题分布、榜单历史", "episodes/<uri>, similar, recommend"),
    "/topics": ("主题分布", "LDA/NMF 切换、文档占比与主题卡片", "topics"),
    "/topics/:model/:topicId": ("主题详情", "20 个主题词与代表单集", "topics/<model>/<id>"),
    "/evaluation": ("实验评测", "三方案指标、三轮 NDCG、一致性与逐种子表", "evaluation"),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifact_dir(artifacts_dir: Path, run_id: str) -> Path:
    path = artifacts_dir / run_id
    if not path.is_dir():
        raise SystemExit(
            f"找不到 artifacts 运行目录：{path}；worktree 中请指向主检出 artifacts，例如 "
            "--artifacts-dir /Users/yzh/thesis/podcast_system/artifacts"
        )
    return path


def schema_tables(schema_path: Path) -> list[str]:
    text = schema_path.read_text(encoding="utf-8")
    return re.findall(r"CREATE TABLE IF NOT EXISTS\s+`?(\w+)`?\s*\(", text)


def api_paths(app_path: Path) -> list[str]:
    text = app_path.read_text(encoding="utf-8")
    # Blueprint 的 url_prefix 是 /api，路由装饰器里写的是相对路径。
    # 表格里不展示 Flask 的 <int:...> 转换器，统一写成 <topic_id>。
    paths = re.findall(r'@api_bp\.get\("([^"]+)"\)', text)
    return [f"/api{path.replace('<int:', '<')}" for path in paths]


def route_paths(router_path: Path) -> list[str]:
    text = router_path.read_text(encoding="utf-8")
    paths = re.findall(r"path:\s*'([^']+)'", text)
    return [path for path in paths if not path.startswith("/:pathMatch")]


def fmt(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}"


def load_inputs(args: argparse.Namespace) -> dict:
    artifacts_dir = Path(args.artifacts_dir).expanduser().resolve()
    if not artifacts_dir.is_dir():
        raise SystemExit(f"找不到 artifacts 根目录：{artifacts_dir}")

    base = artifact_dir(artifacts_dir, args.run_id)
    stage1 = artifact_dir(artifacts_dir, args.stage1_run_id)
    evidence_path = Path(args.evidence)
    if not evidence_path.is_absolute():
        evidence_path = PROJECT_ROOT / evidence_path
    if not evidence_path.is_file():
        raise SystemExit(f"找不到测试证据：{evidence_path}；请先运行 collect_ch7_evidence.py")

    required = (
        base / "corpus" / "stats.json",
        base / "recommend" / "candidates.json",
        base / "recommend" / "freeze.json",
        base / "recommend" / "seeds.csv",
        base / "eval" / "metrics.json",
        base / "models" / "episode_topics.npy",
        stage1 / "ingest_report.json",
        PROJECT_ROOT / "src" / "podcast" / "schema.sql",
        PROJECT_ROOT / "src" / "podcast" / "api" / "app.py",
        PROJECT_ROOT / "frontend" / "src" / "router.js",
    )
    for path in required:
        if not path.is_file():
            raise SystemExit(f"缺少输入：{path}")

    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    if not evidence.get("ok"):
        raise SystemExit(
            "测试证据不完整或未通过；请重新运行：\n"
            "  .venv/bin/python scripts/collect_ch7_evidence.py "
            "--artifacts-dir <artifacts> --env-file <env>"
        )
    pytest = evidence.get("pytest", {})
    smoke = evidence.get("smoke", {})
    npm_build = evidence.get("npm_build", {})
    load_report = evidence.get("load_report") or {}
    if pytest.get("passed") != 165 or smoke.get("checks") != 71 or not npm_build.get("ok"):
        raise SystemExit("证据中的 pytest / smoke / 前端构建数值不符合预期")
    if not load_report.get("elapsed_seconds"):
        raise SystemExit("证据缺少装载耗时；请把 --load-report 指向 stage5_load_report.json")

    ingest = json.loads((stage1 / "ingest_report.json").read_text(encoding="utf-8"))
    corpus = json.loads((base / "corpus" / "stats.json").read_text(encoding="utf-8"))
    candidates = json.loads((base / "recommend" / "candidates.json").read_text(encoding="utf-8"))
    freeze = json.loads((base / "recommend" / "freeze.json").read_text(encoding="utf-8"))
    metrics = json.loads((base / "eval" / "metrics.json").read_text(encoding="utf-8"))

    checks = {
        "shows": ingest["shows"],
        "episodes": ingest["episodes"],
        "chart_rows": ingest["chart_rows"],
        "english": ingest["cleaning"]["english"],
        "recommendable": ingest["cleaning"]["recommendable"],
    }
    expected = {
        "shows": 1_980,
        "episodes": 62_270,
        "chart_rows": 312_000,
        "english": 60_701,
        "recommendable": 59_183,
    }
    if checks != expected:
        raise SystemExit(f"基础计数不符：{checks}")
    if corpus.get("n_docs") != 59_183 or corpus.get("actual_docs") != 59_183:
        raise SystemExit(f"语料计数不符：{corpus.get('n_docs')} / {corpus.get('actual_docs')}")
    if candidates.get("n_pool") != 59_183:
        raise SystemExit(f"候选池大小不符：{candidates.get('n_pool')}")
    if metrics.get("n_seeds") != 10 or metrics.get("n_pairs") != 297:
        raise SystemExit("评测种子数或评分对不符")

    topics = np.load(base / "models" / "episode_topics.npy")
    if topics.shape != (59_183, 35):
        raise SystemExit(f"episode_topics 形状不符：{topics.shape}")
    nonzero = {
        "lda": int(np.count_nonzero(topics[:, :15])),
        "nmf": int(np.count_nonzero(topics[:, 15:])),
        "total": int(np.count_nonzero(topics)),
        "full": int(topics.size),
    }
    if nonzero["lda"] != 887_745 or nonzero["nmf"] != 568_121 or nonzero["total"] != 1_455_866:
        raise SystemExit(f"主题非零行数不符：{nonzero}")

    return {
        "base": base,
        "stage1": stage1,
        "ingest": ingest,
        "corpus": corpus,
        "candidates": candidates,
        "freeze": freeze,
        "metrics": metrics,
        "evidence": evidence,
        "load_report": load_report,
        "topic_rows": nonzero,
        "schema_tables": schema_tables(PROJECT_ROOT / "src" / "podcast" / "schema.sql"),
        "api_paths": api_paths(PROJECT_ROOT / "src" / "podcast" / "api" / "app.py"),
        "route_paths": route_paths(PROJECT_ROOT / "frontend" / "src" / "router.js"),
    }


def table_7_1() -> str:
    rows = (
        ("数据装载", "读取冻结 artifacts、校验行数与哈希、幂等写入 MySQL", "`scripts/load_stage5.py`"),
        ("榜单分析", "日期/市场 Top200、重叠、集中度、时长与排名变化", "`/charts`、`/markets`"),
        ("主题浏览", "LDA/NMF 主题词、文档占比与代表单集", "`/topics`、`/topics/:model/:topicId`"),
        ("单集与推荐", "单集详情、主题分布、榜单历史、相似 Top10 与相似原因", "`/episodes/:uri`、`/api/similar`"),
        ("冻结实验", "10 个种子的 A/B/C Top10、P@10、NDCG 与一致性", "`/evaluation`、`/api/recommend`"),
        ("查询与运维", "健康检查、筛选值、分页与统一错误信封", "`/api/health`、`/api/overview`"),
    )
    lines = ["| 模块 | 主要功能 | 对应页面或接口 |", "|---|---|---|"]
    lines.extend(f"| {a} | {b} | {c} |" for a, b, c in rows)
    return "\n".join(lines)


def table_7_2(inputs: dict) -> str:
    schema = inputs["schema_tables"]
    if schema != list(BASE_TABLES) + list(STAGE5_TABLES):
        raise SystemExit(f"schema.sql 的表清单与预期不符：{schema}")
    lines = ["| 类别 | 表名 | 用途 | 作用域 |", "|---|---|---|---|"]
    for label, names, purpose, scope in TABLE_GROUPS:
        lines.append(f"| {label} | {'、'.join(f'`{n}`' for n in names)} | {purpose} | {scope} |")
    return "\n".join(lines)


def table_7_3() -> str:
    rows = (
        ("run_id", "5 个 JSON 的 run_id 与目标 run 一致", "拒绝写库"),
        (
            "行数",
            "种子 10、每方案 Top10 100、pair_map 与评分 297、topic_terms 700、"
            "topic_summary 35、代表单集 105、overlap 15、按日集中度 1,560、"
            "单集历史 62,270、分市场历史 111,232",
            "拒绝写库",
        ),
        ("语料与矩阵", "`actual_docs = 59,183`；`episode_topics.npy` 形状 (59,183, 35)", "拒绝写库"),
        (
            "基础表",
            "`shows = 1,980`、`episodes = 62,270`、`chart_entries = 312,000`、"
            "英文 60,701、可推荐 59,183",
            "拒绝写库",
        ),
        ("种子与 Top10 哈希", "`freeze.json` 声明的 seeds 与 A/B/C Top10 哈希", "拒绝写库"),
        (
            "评分哈希",
            "`metrics.json` 与 `metrics_reviewer_only.json` 声明的学生/复核 CSV 哈希",
            "拒绝写库",
        ),
    )
    lines = ["| 校验对象 | 校验内容 | 失败行为 |", "|---|---|---|"]
    lines.extend(f"| {a} | {b} | {c} |" for a, b, c in rows)
    return "\n".join(lines)


def table_7_4(inputs: dict) -> str:
    parsed = inputs["api_paths"]
    if sorted(parsed) != sorted(API_SPECS):
        raise SystemExit(f"app.py 的端点清单与预期不符：{parsed}")
    lines = ["| 方法 | 路径 | 用途 | 主要参数 | 错误语义 |", "|---|---|---|---|---|"]
    for path in parsed:
        purpose, params, errors = API_SPECS[path]
        lines.append(f"| GET | `{path}` | {purpose} | {params} | {errors} |")
    return "\n".join(lines)


def table_7_5(inputs: dict) -> str:
    parsed = inputs["route_paths"]
    if sorted(parsed) != sorted(ROUTE_SPECS):
        raise SystemExit(f"router.js 的路由清单与预期不符：{parsed}")
    lines = ["| 路径 | 页面 | 主要内容 | 主要接口 |", "|---|---|---|---|"]
    for path in parsed:
        page, content, api = ROUTE_SPECS[path]
        lines.append(f"| `{path}` | {page} | {content} | {api} |")
    return "\n".join(lines)


def table_7_6(inputs: dict) -> str:
    pytest = inputs["evidence"]["pytest"]
    smoke = inputs["evidence"]["smoke"]
    rows = (
        (
            "离线单元测试",
            "装载纯函数、查询层与 API、相似度与排除、排序、指标",
            f"{pytest['passed']} 项（{pytest['files']} 个文件；阶段 5 新增 {pytest['stage5_collected']} 项）",
            "无 MySQL 与真实 artifacts",
        ),
        (
            "集成 smoke",
            "基础表、汇总表、主题、推荐评测、冻结指标、API 与相似推荐",
            f"{smoke['checks']} 项",
            "真实 MySQL 与 artifacts",
        ),
        ("前端构建", "Vite 生产构建", "1 次", "Node 与 npm"),
        ("浏览器验证", "7 个路由、缺档、窄屏与折叠区", "逐页", "API 5001 与 Vite 5173"),
    )
    lines = ["| 层次 | 范围 | 数量 | 依赖 |", "|---|---|---|---|"]
    lines.extend(f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows)
    return "\n".join(lines)


def table_7_7(inputs: dict) -> str:
    metrics = inputs["metrics"]
    agreement = metrics["agreement"]
    pytest = inputs["evidence"]["pytest"]
    smoke = inputs["evidence"]["smoke"]
    elapsed = inputs["load_report"]["elapsed_seconds"]
    scheme = metrics["metrics"]
    top_groups = metrics["n_seeds"] * len(scheme)
    rows = (
        ("榜单记录", "312,000", f"{inputs['ingest']['chart_rows']:,}", "`chart_entries`"),
        ("去重单集", "62,270", f"{inputs['ingest']['episodes']:,}", "`episodes`"),
        ("节目", "1,980", f"{inputs['ingest']['shows']:,}", "`shows`"),
        ("宽口径英文", "60,701", f"{inputs['ingest']['cleaning']['english']:,}", "`episodes`"),
        ("可推荐单集", "59,183", f"{inputs['ingest']['cleaning']['recommendable']:,}", "`episodes`"),
        (
            "冻结种子 / 评分对",
            "10 / 297",
            f"{metrics['n_seeds']} / {metrics['n_pairs']}",
            "`eval_seeds` / `eval_pairs`",
        ),
        (
            "NDCG@10（A/B/C）",
            "0.879988 / 0.352816 / 0.350703",
            " / ".join(fmt(scheme[s]["ndcg_mean"]) for s in "ABC"),
            "`eval/metrics.json`",
        ),
        (
            "κ / 完全一致率",
            "0.361443 / 0.606061",
            f"{fmt(agreement['kappa'])} / {fmt(agreement['exact_rate'])}",
            "`eval/metrics.json`",
        ),
        (
            "冻结 Top10 复现",
            f"{top_groups} 组逐字一致",
            f"{top_groups} 组一致" if smoke.get("ok") else "未通过",
            "集成 smoke",
        ),
        (
            "离线 / 集成测试",
            "165 / 71",
            f"{pytest['passed']} / {smoke['checks']}",
            "`thesis/ch7_evidence.json`",
        ),
        ("装载耗时", "约 19 秒", f"{elapsed:.1f} 秒", "`stage5_load_report.json`"),
    )
    lines = ["| 项目 | 期望 | 实测 | 来源 |", "|---|---|---|---|"]
    lines.extend(f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows)
    return "\n".join(lines)


def build_blocks(inputs: dict) -> dict[str, str]:
    return {
        "{{TABLE_7_1}}": table_7_1(),
        "{{TABLE_7_2}}": table_7_2(inputs),
        "{{TABLE_7_3}}": table_7_3(),
        "{{TABLE_7_4}}": table_7_4(inputs),
        "{{TABLE_7_5}}": table_7_5(inputs),
        "{{TABLE_7_6}}": table_7_6(inputs),
        "{{TABLE_7_7}}": table_7_7(inputs),
    }


def check_figures(figures_dir: Path) -> None:
    manifest_path = figures_dir / "figures_ch7.json"
    if not manifest_path.is_file():
        raise SystemExit(f"缺少图清单：{manifest_path}；请先生成架构图与页面截图")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("figures", {})
    missing = [name for name in FIGURES if name not in entries]
    if missing:
        raise SystemExit(f"图清单缺少：{missing}")
    for name, minimum in FIGURES.items():
        path = figures_dir / name
        if not path.is_file():
            raise SystemExit(f"缺少图片：{path}")
        if path.stat().st_size < minimum:
            raise SystemExit(f"图片过小：{path}（{path.stat().st_size} B）")
        wanted = entries[name].get("sha256")
        if wanted != sha256(path):
            raise SystemExit(f"图片哈希与清单不一致：{name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成第 7 章正文（表格由 artifacts、源码与证据现算）")
    parser.add_argument("--run-id", default=RUN_ID_DEFAULT)
    parser.add_argument("--stage1-run-id", default=STAGE1_RUN_ID_DEFAULT)
    parser.add_argument(
        "--artifacts-dir",
        default=os.environ.get("PODCAST_ARTIFACTS_DIR", str(PROJECT_ROOT / "artifacts")),
    )
    parser.add_argument("--evidence", default="thesis/ch7_evidence.json")
    parser.add_argument("--template", default=str(PROJECT_ROOT / "thesis" / "_第7章模板.md"))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "thesis" / "第7章_系统实现与测试.md"))
    parser.add_argument("--figures-dir", default=str(PROJECT_ROOT / "thesis" / "figures"))
    args = parser.parse_args(argv)

    inputs = load_inputs(args)
    blocks = build_blocks(inputs)

    template = Path(args.template)
    if not template.exists():
        raise SystemExit(f"找不到模板：{template}")
    text = template.read_text(encoding="utf-8")
    text = re.sub(r"<!--BUILD_NOTE-->.*?<!--/BUILD_NOTE-->\n*", "", text, flags=re.S)

    missing = [key for key in blocks if key not in text]
    if missing:
        raise SystemExit(f"模板缺少占位符：{missing}")
    for key, block in blocks.items():
        text = text.replace(key, block)

    remaining = re.findall(r"\{\{[^}]+\}\}", text)
    if remaining:
        raise SystemExit(f"生成后仍有未替换的占位符：{remaining}")

    figures_dir = Path(args.figures_dir)
    check_figures(figures_dir)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"已生成 {out}")
    for key, block in blocks.items():
        print(f"  {key} -> {len(block.splitlines())} 行")
    print(f"  图片 -> {len(FIGURES)} 张（哈希与清单一致）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
