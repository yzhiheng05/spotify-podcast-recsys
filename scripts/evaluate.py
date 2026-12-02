"""阶段 4 评测：校验评分表、计算三方案指标并生成报告。

用法（项目根目录）：
    # 只校验评分表结构（不计算）
    .venv/bin/python scripts/evaluate.py --run-id 20261201-stage3-3809e04 \
        --scores artifacts/.../eval/scoring_sheet.csv --check-only

    # 正式计算（学生评分；可选复核评分）
    .venv/bin/python scripts/evaluate.py --run-id 20261201-stage3-3809e04 \
        --scores eval/scores_student.csv [--reviewer eval/scores_reviewer.csv]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.podcast.config import RANDOM_SEED, git_state  # noqa: E402
from src.podcast.evaluate.metrics import (  # noqa: E402
    aggregate,
    coverage,
    diversity,
    ndcg_at_k,
    precision_at_k,
    relevance_counts,
)
from src.podcast.text.checks import sha256_file  # noqa: E402

SCHEMES = ("A", "B", "C")
SCHEME_NAMES = {
    "A": "TF-IDF 词项向量余弦",
    "B": "LDA 主题向量余弦",
    "C": "NMF 主题向量余弦",
}
REQUIRED_COLUMNS = ("pair_id", "rel")


def load_scored(path: Path) -> pd.DataFrame:
    """读取评分表并校验：列齐全、pair_id 唯一、rel ∈ {0,1,2} 且无空值。"""
    frame = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    missing = set(REQUIRED_COLUMNS) - set(frame.columns)
    if missing:
        raise SystemExit(f"评分表缺少列：{sorted(missing)}")
    frame["pair_id"] = frame["pair_id"].astype(str).str.strip()
    if not frame["pair_id"].is_unique:
        raise SystemExit("评分表 pair_id 存在重复")
    raw = frame["rel"].astype(str).str.strip()
    bad = sorted(set(raw) - {"0", "1", "2"})
    if bad:
        raise SystemExit(f"rel 只能填 0/1/2，发现：{bad[:10]}（未评分请先补全）")
    frame["rel"] = raw.astype(int)
    keep = ["pair_id", "seed_id", "rel"] + (["note"] if "note" in frame.columns else [])
    return frame.loc[:, keep]


def evaluate_scheme(
    scheme: str,
    seeds: pd.DataFrame,
    tops: pd.DataFrame,
    rel_by_pair: dict[str, int],
    pair_map: pd.DataFrame,
    uri_to_doc: dict[str, int],
    tfidf,
) -> pd.DataFrame:
    """逐种子计算 P@10、池内 NDCG@10 与列表内多样性。

    所有候选对都已评分（main 中保证），因此：
    - Top10 的 rel 直接来自 pair_map（经 candidate_uri → doc_id 映射）；
    - IDCG 的候选池 = 该种子在盲评表中的全部候选（即合并去重后的 ≤30 条）。
    """
    rows: list[dict] = []
    for seed_id in seeds["seed_id"]:
        top = tops.loc[tops["seed_id"] == seed_id].sort_values("rank")
        seed_pairs = pair_map.loc[pair_map["seed_id"] == seed_id]
        pair_of = dict(zip(seed_pairs["candidate_id"].astype(int), seed_pairs["pair_id"]))
        pool_rels = [rel_by_pair[pid] for pid in seed_pairs["pair_id"] if pid in rel_by_pair]
        top_ids = [
            uri_to_doc[uri]
            for uri in top["candidate_uri"].astype(str).tolist()[:10]
        ]
        rels = [rel_by_pair[pair_of[c]] for c in top_ids if c in pair_of]

        counts = relevance_counts(rels)
        rows.append(
            {
                "scheme": scheme,
                "seed_id": seed_id,
                "n_scored": len(rels),
                "p10": precision_at_k(rels, k=10),
                "ndcg": ndcg_at_k(rels, k=10, ideal_from=pool_rels),
                "diversity": diversity(top_ids, tfidf),
                "rel_0": counts["0"],
                "rel_1": counts["1"],
                "rel_2": counts["2"],
            }
        )
    return pd.DataFrame(rows)


def cohen_kappa(a: pd.Series, b: pd.Series) -> float | None:
    """两评分人对齐后的 Cohen's kappa；类别少于 2 时返回 None。"""
    joined = pd.DataFrame({"a": a, "b": b}).dropna()
    if len(joined) < 2:
        return None
    categories = sorted(set(joined["a"]) | set(joined["b"]))
    k = len(categories)
    if k < 2:
        return None
    matrix = np.zeros((k, k), dtype=np.float64)
    index = {c: i for i, c in enumerate(categories)}
    for x, y in zip(joined["a"], joined["b"]):
        matrix[index[x], index[y]] += 1
    total = matrix.sum()
    po = np.trace(matrix) / total
    pe = float((matrix.sum(axis=0) * matrix.sum(axis=1)).sum() / (total ** 2))
    if np.isclose(pe, 1.0):
        return None
    return float((po - pe) / (1.0 - pe))


def write_report(path: Path, payload: dict, seeds: pd.DataFrame) -> None:
    metrics = payload["metrics"]
    lines = [
        "# 阶段 4 三方案推荐评测报告",
        "",
        f"- run_id：`{payload['run_id']}`",
        f"- 生成时间：{payload['created_at']}",
        f"- 候选池 N：{payload['n_pool']:,}",
        f"- 种子数：{payload['n_seeds']}；盲评对数：{payload['n_pairs']}",
        "",
        "> 结论限定在 10 个种子的抽样范围；仅作描述，不做显著性结论，不写“显著优于”。",
        "",
        "## 汇总",
        "",
        "| 方案 | 说明 | P@10 均值 | NDCG@10 均值（缺失） | 覆盖率 | 列表内多样性 | 0/1/2 计数 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for scheme in SCHEMES:
        m = metrics[scheme]
        c = m["counts"]
        ndcg = "—" if m["ndcg_mean"] is None else f"{m['ndcg_mean']:.3f}"
        lines.append(
            f"| {scheme} | {SCHEME_NAMES[scheme]} | {m['p10_mean']:.3f} | {ndcg}（"
            f"{m['ndcg_missing']}） | {payload['coverage'][scheme]:.4%} | "
            f"{m['diversity_mean']:.3f} | {c['0']}/{c['1']}/{c['2']} |"
        )

    title_map = dict(zip(seeds["seed_id"], seeds["episode_uri"]))
    lines += [
        "",
        "## 逐种子 P@10",
        "",
        "| 种子 | 名次档 | A | B | C |",
        "|---|---|---:|---:|---:|",
    ]
    tier_of = dict(zip(seeds["seed_id"], seeds["rank_tier"]))
    for seed_id in seeds["seed_id"]:
        lines.append(
            f"| {seed_id} | {tier_of.get(seed_id, '')} | "
            + " | ".join(f"{metrics[s]['p10_per_seed'][seed_id]:.3f}" for s in SCHEMES)
            + " |"
        )
    lines += ["", "## 逐种子 NDCG@10", "", "| 种子 | A | B | C |", "|---|---:|---:|---:|"]
    for seed_id in seeds["seed_id"]:
        cells = []
        for scheme in SCHEMES:
            value = metrics[scheme]["ndcg_per_seed"].get(seed_id)
            cells.append("—" if value is None else f"{value:.3f}")
        lines.append(f"| {seed_id} | " + " | ".join(cells) + " |")

    if payload.get("agreement"):
        ag = payload["agreement"]
        kappa = "样本不足" if ag["kappa"] is None else f"{ag['kappa']:.3f}"
        lines += [
            "",
            "## 评分一致性（学生 vs 复核）",
            "",
            f"- 对齐对数：{ag['n_overlap']}",
            f"- 完全一致率：{ag['exact_rate']:.3f}",
            f"- Cohen's kappa：{kappa}",
        ]
    lines += [
        "",
        "## 边界声明",
        "",
        "1. 人工评分是抽样评价，样本量小，结论限于 10 个种子的抽样范围。",
        "2. 榜单名次不是播放量；三种方案的差异不外推到其他语料或平台。",
        "3. 主题向量是模型表示，不等同于人工题材标签。",
        "4. 候选池为全窗口，不做时间可用性过滤；这不是时间序列推荐。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="阶段 4：评分校验与指标计算")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--reviewer", type=Path, default=None)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    run_dir = Path("artifacts") / args.run_id
    eval_dir = run_dir / "eval"
    recommend_dir = run_dir / "recommend"
    freeze = json.loads((recommend_dir / "freeze.json").read_text(encoding="utf-8"))

    print(f"校验评分表 {args.scores} …")
    scored = load_scored(args.scores)
    sheet = pd.read_csv(
        eval_dir / "scoring_sheet.csv", encoding="utf-8-sig", keep_default_na=False
    )
    missing = set(sheet["pair_id"].astype(str)) - set(scored["pair_id"])
    unknown = set(scored["pair_id"]) - set(sheet["pair_id"].astype(str))
    if unknown:
        raise SystemExit(f"评分表包含盲评表之外的 pair_id：{sorted(unknown)[:5]}")
    print(f"已评分 {len(scored)} / {len(sheet)} 对；未评分 {len(missing)} 对")
    if args.check_only:
        print("校验通过（--check-only，不计算指标）")
        return
    if missing:
        raise SystemExit(
            f"正式计算要求 {len(sheet)} 对全部评分，当前缺 {len(missing)} 对；请补全后重跑"
        )

    reviewer = load_scored(args.reviewer) if args.reviewer else None
    # 只读输入，不再回写 scores_student.csv / scores_reviewer.csv。
    # 曾经的 bug：把 --scores 传进来的文件无条件复制成 scores_student.csv，
    # 导致用复核文件做敏感性分析时会覆盖掉学生原始评分（2026-12-02 事故）。
    # 现在所有落盘产物都带角色前缀；输入文件原样保留。
    scored.to_csv(eval_dir / "scores_used_student.csv", index=False, encoding="utf-8-sig")
    if reviewer is not None:
        reviewer.to_csv(
            eval_dir / "scores_used_reviewer.csv", index=False, encoding="utf-8-sig"
        )

    # 输入文件被改动时会在这里被抓住，避免“同一路径既是输入又是输出”
    for path in filter(None, [args.scores, args.reviewer]):
        if Path(path).resolve() in {
            (eval_dir / "scores_student.csv").resolve(),
            (eval_dir / "scores_reviewer.csv").resolve(),
            (eval_dir / "scores_used_student.csv").resolve(),
            (eval_dir / "scores_used_reviewer.csv").resolve(),
        }:
            raise SystemExit(
                f"输入文件 {path} 位于评测输出目录内，可能被误覆盖；"
                "请先把原始评分复制到 eval/ 之外再运行"
            )

    pair_map = pd.read_csv(
        eval_dir / "pair_map.csv", encoding="utf-8-sig", keep_default_na=False
    )
    pair_map["pair_id"] = pair_map["pair_id"].astype(str).str.strip()
    seeds = pd.read_csv(recommend_dir / "seeds.csv", encoding="utf-8-sig")
    tops = {
        s: pd.read_csv(recommend_dir / f"{s}_top10.csv", encoding="utf-8-sig")
        for s in SCHEMES
    }
    tfidf = sparse.load_npz(run_dir / "corpus" / "tfidf.npz").tocsr()
    frame = pd.read_parquet(run_dir / "corpus" / "corpus.parquet")
    uri_to_doc = dict(zip(frame["episode_uri"].astype(str), frame["doc_id"].astype(int)))
    n_pool = int(freeze["candidates"]["n_pool"])
    rel_by_pair = dict(zip(scored["pair_id"], scored["rel"]))

    per_seed = pd.concat(
        [
            evaluate_scheme(s, seeds, tops[s], rel_by_pair, pair_map, uri_to_doc, tfidf)
            for s in SCHEMES
        ],
        ignore_index=True,
    )
    metrics = aggregate(per_seed)
    cov = {
        s: coverage(
            {
                seed_id: [
                    uri_to_doc[uri]
                    for uri in tops[s]
                    .loc[tops[s]["seed_id"] == seed_id, "candidate_uri"]
                    .astype(str)
                    .tolist()[:10]
                ]
                for seed_id in seeds["seed_id"]
            },
            n_pool=n_pool,
        )
        for s in SCHEMES
    }

    agreement = None
    if reviewer is not None:
        merged = scored.merge(reviewer, on="pair_id", suffixes=("_s", "_r"))
        agreement = {
            "n_overlap": int(len(merged)),
            "exact_rate": float((merged["rel_s"] == merged["rel_r"]).mean())
            if len(merged)
            else 0.0,
            "kappa": cohen_kappa(merged["rel_s"], merged["rel_r"]),
        }

    payload = {
        "schema_version": 1,
        "run_id": args.run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "random_state": RANDOM_SEED,
        "git": git_state(),
        "n_pool": n_pool,
        "n_seeds": int(len(seeds)),
        "n_pairs": int(len(sheet)),
        "coverage": cov,
        "metrics": metrics,
        "per_seed": per_seed.to_dict(orient="records"),
        "agreement": agreement,
        "inputs": {
            "scores_sha256": sha256_file(args.scores),
            "scoring_sheet_sha256": sha256_file(eval_dir / "scoring_sheet.csv"),
            "seeds_sha256": freeze["seeds"]["seeds_sha256"],
        },
    }
    (eval_dir / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_report(eval_dir / "report.md", payload, seeds)
    print(per_seed.to_string(index=False))
    print(f"metrics：{eval_dir / 'metrics.json'}")
    print(f"report：{eval_dir / 'report.md'}")


if __name__ == "__main__":
    main()
