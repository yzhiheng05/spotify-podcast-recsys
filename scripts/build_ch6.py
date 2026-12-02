"""生成第 6 章正文：把模板里的表格占位符替换为从 artifacts 直接生成的 Markdown 表格。

为什么要有这一步：论文要求数字不得手抄。表格里的数值、节目标题、主题代表词
全部从 artifacts 现算现取，避免转录错误；模板只写正文文字。

用法：
    .venv/bin/python scripts/build_ch6.py --run-id 20261201-stage3-3809e04

输入：thesis/_第6章模板.md（可编辑的正文源文件）
输出：thesis/第6章_内容推荐方案对比实验.md（生成物，每次运行覆盖）
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.podcast.config import PROJECT_ROOT, run_dir  # noqa: E402

TIER_ORDER = ("1-20", "21-50", "51-100", "101-200")
SCHEMES = ("A", "B", "C")
SCHEME_NAMES = {"A": "A（TF-IDF 词项）", "B": "B（LDA 主题）", "C": "C（NMF 主题）"}


def _fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def table_6_1(seeds: pd.DataFrame, corpus: pd.DataFrame) -> str:
    title_of = dict(zip(corpus["episode_uri"], corpus["episode_name"]))
    lines = [
        "| 种子 | 市场 | 最佳名次 | 名次档 | 主导主题 | 节目标题（截断） |",
        "|---|---|---:|---|---|---|",
    ]
    for row in seeds.itertuples():
        title = str(title_of.get(row.episode_uri, "")).replace("|", "/")
        if len(title) > 46:
            title = title[:46] + "…"
        lines.append(
            f"| {row.seed_id} | {row.market} | {row.best_rank} | {row.rank_tier} | "
            f"{row.dominant_topic} | {title} |"
        )
    return "\n".join(lines)


def table_6_2(stability: dict) -> str:
    label = {"R1": "第 1 轮", "R2": "第 2 轮", "R3": "第 3 轮（正式）"}
    lines = [
        "| 轮次 | P@10（A / B / C） | NDCG@10（A / B / C） | 强相关数（A / B / C） |",
        "|---|---|---|---|",
    ]
    for key in ("R1", "R2", "R3"):
        rounds = stability["rounds"][key]
        p10 = " / ".join(_fmt(rounds[s]["p10"]) for s in SCHEMES)
        ndcg = " / ".join(_fmt(rounds[s]["ndcg"]) for s in SCHEMES)
        twos = " / ".join(str(rounds[s]["counts"]["2"]) for s in SCHEMES)
        lines.append(f"| {label[key]} | {p10} | {ndcg} | {twos} |")
    return "\n".join(lines)


def table_6_3(metrics: dict) -> str:
    lines = [
        "| 方案 | 表示 | P@10 | NDCG@10 | 覆盖率 | 列表内多样性 | 0 / 1 / 2 计数 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for scheme in SCHEMES:
        m = metrics["metrics"][scheme]
        counts = m["counts"]
        lines.append(
            f"| {scheme} | {SCHEME_NAMES[scheme].split('（')[1].rstrip('）')} | "
            f"{_fmt(m['p10_mean'])} | {_fmt(m['ndcg_mean'])} | "
            f"{metrics['coverage'][scheme] * 100:.3f}% | {_fmt(m['diversity_mean'])} | "
            f"{counts['0']} / {counts['1']} / {counts['2']} |"
        )
    return "\n".join(lines)


def table_per_seed(metrics: dict, seeds: pd.DataFrame, metric: str) -> str:
    per_seed = pd.DataFrame(metrics["per_seed"])
    pivot = per_seed.pivot(index="seed_id", columns="scheme", values=metric)
    tier_of = dict(zip(seeds["seed_id"], seeds["rank_tier"]))
    order = sorted(pivot.index, key=lambda s: (TIER_ORDER.index(tier_of[s]), s))
    lines = ["| 种子 | 名次档 | A | B | C |", "|---|---|---:|---:|---:|"]
    for seed_id in order:
        lines.append(
            f"| {seed_id} | {tier_of[seed_id]} | "
            + " | ".join(_fmt(pivot.loc[seed_id, s]) for s in SCHEMES)
            + " |"
        )
    return "\n".join(lines)


def table_6_6(
    seeds: pd.DataFrame,
    tops_b: pd.DataFrame,
    pair_map: pd.DataFrame,
    scores: pd.DataFrame,
    theta: np.ndarray,
    topic_terms: pd.DataFrame,
    corpus: pd.DataFrame,
) -> str:
    rel_by_pair = dict(zip(scores["pair_id"], scores["rel"].astype(int)))
    uri_to_doc = dict(zip(corpus["episode_uri"], corpus["doc_id"].astype(int)))
    seed_doc = {sid: uri_to_doc[u] for sid, u in zip(seeds["seed_id"], seeds["episode_uri"])}

    rows = []
    for row in tops_b.itertuples():
        cand = uri_to_doc[row.candidate_uri]
        pair = pair_map.loc[
            (pair_map["seed_id"] == row.seed_id) & (pair_map["candidate_id"] == cand),
            "pair_id",
        ]
        rows.append(
            {
                "seed_topic": int(np.argmax(theta[seed_doc[row.seed_id]])),
                "rel": rel_by_pair[pair.iloc[0]],
            }
        )
    detail = pd.DataFrame(rows)
    agg = detail.groupby("seed_topic").agg(
        n=("rel", "size"),
        mean_rel=("rel", "mean"),
        twos=("rel", lambda x: int((x == 2).sum())),
    )

    lda_terms = topic_terms[topic_terms["model"] == "lda"]
    lines = ["| 主导主题 | 代表词（前 6） | 候选数 | 平均相关度 | 强相关数 |", "|---|---|---:|---:|---:|"]
    for topic_id, row in agg.sort_index().iterrows():
        terms = (
            lda_terms[lda_terms["topic_id"] == topic_id]
            .sort_values("rank")
            .head(6)["term"]
            .tolist()
        )
        lines.append(
            f"| T{topic_id:02d} | {'/'.join(terms)} | {int(row['n'])} | "
            f"{_fmt(row['mean_rel'], 2)} | {int(row['twos'])} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="生成第 6 章正文（表格由 artifacts 现算）")
    parser.add_argument("--run-id", default="20261201-stage3-3809e04")
    args = parser.parse_args()

    base = run_dir(args.run_id)
    eval_dir = base / "eval"
    rec_dir = base / "recommend"

    metrics = json.loads((eval_dir / "metrics.json").read_text(encoding="utf-8"))
    stability = json.loads((eval_dir / "scoring_stability.json").read_text(encoding="utf-8"))
    seeds = pd.read_csv(rec_dir / "seeds.csv", encoding="utf-8-sig")
    corpus = pd.read_parquet(base / "corpus" / "corpus.parquet", columns=["doc_id", "episode_uri", "episode_name"])
    topic_terms = pd.read_csv(base / "models" / "topic_terms.csv", encoding="utf-8-sig")
    theta = np.load(base / "models" / "lda_theta.npy").astype(np.float64)
    tops_b = pd.read_csv(rec_dir / "B_top10.csv", encoding="utf-8-sig")
    pair_map = pd.read_csv(eval_dir / "pair_map.csv", encoding="utf-8-sig")
    scores = pd.read_csv(eval_dir / "review_round2_student.csv", encoding="utf-8-sig")

    blocks = {
        "{{TABLE_6_1}}": table_6_1(seeds, corpus),
        "{{TABLE_6_2}}": table_6_2(stability),
        "{{TABLE_6_3}}": table_6_3(metrics),
        "{{TABLE_6_4}}": table_per_seed(metrics, seeds, "p10"),
        "{{TABLE_6_5}}": table_per_seed(metrics, seeds, "ndcg"),
        "{{TABLE_6_6}}": table_6_6(seeds, tops_b, pair_map, scores, theta, topic_terms, corpus),
    }

    template = PROJECT_ROOT / "thesis" / "_第6章模板.md"
    if not template.exists():
        raise SystemExit(f"找不到模板：{template}")
    text = template.read_text(encoding="utf-8")
    # 去掉只给源文件看的说明块（不进入生成物）
    text = re.sub(r"<!--BUILD_NOTE-->.*?<!--/BUILD_NOTE-->\n*", "", text, flags=re.S)

    missing = [key for key in blocks if key not in text]
    if missing:
        raise SystemExit(f"模板缺少占位符：{missing}")
    for key, block in blocks.items():
        text = text.replace(key, block)

    out = PROJECT_ROOT / "thesis" / "第6章_内容推荐方案对比实验.md"
    out.write_text(text, encoding="utf-8")
    print(f"已生成 {out}")
    for key in blocks:
        print(f"  {key} -> {len(blocks[key].splitlines())} 行")

    # 图片随正文一起进 thesis/figures/（artifacts/ 不入 git，图片需要有版本）
    fig_src = base / "figures"
    fig_dst = PROJECT_ROOT / "thesis" / "figures"
    fig_dst.mkdir(parents=True, exist_ok=True)
    for png in sorted(fig_src.glob("fig6_*.png")):
        target = fig_dst / png.name
        target.write_bytes(png.read_bytes())
        print(f"  图片 -> {target.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
