"""阶段 4：候选池、种子抽样、三方案 Top10 与盲评表。

用法（项目根目录）：
    .venv/bin/python scripts/build_recommend.py --run-id 20261201-stage3-3809e04

产物写入 ``artifacts/<run_id>/recommend/`` 与 ``artifacts/<run_id>/eval/``，
不重算、不覆盖阶段 3 的任何文件。已存在 ``recommend/freeze.json`` 时拒绝重跑，
除非显式 ``--force``。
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

from src.podcast.config import DOCS, RANDOM_SEED, git_state  # noqa: E402
from src.podcast.recommend.pool import (  # noqa: E402
    build_candidate_pool,
    verify_frozen_inputs,
)
from src.podcast.recommend.rank import apply_exclusions, rank_candidates  # noqa: E402
from src.podcast.recommend.seeds import (  # noqa: E402
    SEEDS_SCHEMA,
    attach_ranks,
    normalize_seed_date,
    rank_tier,
    sample_seeds,
)
from src.podcast.recommend.sheet import (  # noqa: E402
    build_scoring_sheet,
    build_scoring_sheet_with_map,
    merge_top10,
    write_sheet,
)
from src.podcast.recommend.trial import (  # noqa: E402
    LABELS,
    pick_stratified,
    stratify_pool,
)
from src.podcast.text.checks import sha256_file  # noqa: E402

SCHEMES = ("A", "B", "C")
SCHEME_NAMES = {
    "A": "TF-IDF 词项余弦",
    "B": "LDA 主题向量余弦",
    "C": "NMF 主题向量余弦",
}
TOP_K = 10
SCORING_CAP = 30
TRIAL_SEEDS = 2
TRIAL_PAIRS = 5


def load_run(run_dir: Path) -> dict:
    corpus_dir = run_dir / "corpus"
    model_dir = run_dir / "models"
    return {
        "frame": pd.read_parquet(corpus_dir / "corpus.parquet"),
        "doc_ids": json.loads((corpus_dir / "doc_ids.json").read_text(encoding="utf-8")),
        "tfidf": sparse.load_npz(corpus_dir / "tfidf.npz").tocsr(),
        "theta": np.load(model_dir / "lda_theta.npy").astype(np.float64),
        "w": np.load(model_dir / "nmf_W.npy").astype(np.float64),
        "stats": json.loads((corpus_dir / "stats.json").read_text(encoding="utf-8")),
        "selection": json.loads(
            (model_dir / "selection.json").read_text(encoding="utf-8")
        ),
    }


def attach_dominant_topic(frame: pd.DataFrame, theta: np.ndarray) -> pd.DataFrame:
    """主导主题用 LDA（K=15）argmax；列名 ``dominant_topic_id``。"""
    out = frame.copy()
    out["dominant_topic_id"] = np.argmax(theta, axis=1).astype(int)
    return out


def build_rank_history(frame: pd.DataFrame, run_dir: Path, market_history_path: Path):
    """关联代表市场与名次，并把关联摘要写进 freeze 用的字典。"""
    history = pd.read_csv(market_history_path)
    ranks, report = attach_ranks(
        history, frame["episode_uri"].tolist(), return_report=True
    )
    frame = frame.copy()
    frame["market"] = ranks["market"].to_numpy()
    frame["best_rank"] = ranks["best_rank"].to_numpy()
    report["source_file"] = str(market_history_path.relative_to(run_dir.parents[1]))
    report["source_sha256"] = sha256_file(market_history_path)
    return frame, report


def run_schemes(
    frame: pd.DataFrame,
    representations: dict[str, object],
    seeds: pd.DataFrame,
    *,
    top_k: int = TOP_K,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict]]:
    """对每个种子、每种方案在排除后的候选池内取余弦 Top10。"""
    results = {scheme: [] for scheme in SCHEMES}
    exclusion_report: dict[str, dict] = {}

    for row in seeds.itertuples():
        seed_doc = int(frame.index[frame["episode_uri"] == row.episode_uri][0])
        keep_ids, report = apply_exclusions(
            frame, seed_doc_id=seed_doc, return_report=True
        )
        exclusion_report[row.seed_id] = report
        candidate_ids = np.asarray(keep_ids, dtype=np.int64)
        uri_by_id = frame["episode_uri"].to_dict()

        for scheme in SCHEMES:
            ranked = rank_candidates(
                representations[scheme],
                seed_row=seed_doc,
                candidate_ids=candidate_ids,
                top_k=top_k,
            )
            ranked = ranked.assign(
                seed_id=row.seed_id,
                rank=np.arange(1, len(ranked) + 1),
                scheme=scheme,
            )
            ranked["candidate_uri"] = ranked["candidate_id"].map(uri_by_id)
            results[scheme].append(
                ranked.loc[
                    :, ["seed_id", "rank", "candidate_id", "candidate_uri", "score"]
                ]
            )

    return {s: pd.concat(parts, ignore_index=True) for s, parts in results.items()}, exclusion_report


def pick_trial_seeds(
    frame: pd.DataFrame,
    seeds: pd.DataFrame,
    representations: dict[str, object],
    *,
    seed: int,
    n: int = TRIAL_SEEDS,
    min_consensus: int = 2,
) -> list[int]:
    """抽试标种子：非种子、非同一 show，且三方案至少 ``min_consensus`` 条共识候选。

    协议 §8.3 只要求“试标用非种子单集”；额外要求有共识候选，是因为
    试标表的目的是校准 rel 的 2/1/0 三档。若种子本身三方案各说各话
    （实测约一半的种子如此），分层池里没有 consensus 可抽，校准就落空。
    """
    blocked = set(seeds["episode_uri"]) | set(
        frame.loc[frame["episode_uri"].isin(seeds["episode_uri"]), "show_uri"]
    )
    eligible = frame.loc[
        ~frame["show_uri"].isin(blocked) & frame["best_rank"].notna()
    ].sort_values("episode_uri", kind="stable")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(eligible))
    picked: list[int] = []
    for i in order:
        if len(picked) >= n:
            break
        doc_id = int(eligible.iloc[i]["doc_id"])
        keep_ids = np.asarray(
            apply_exclusions(frame, seed_doc_id=doc_id), dtype=np.int64
        )
        ranked = {
            scheme: rank_candidates(
                representations[scheme],
                seed_row=doc_id,
                candidate_ids=keep_ids,
                top_k=TRIAL_VISIBLE,
            )
            for scheme in SCHEMES
        }
        if len(stratify_pool(ranked)["consensus"]) >= min_consensus:
            picked.append(doc_id)

    if len(picked) < n:
        raise RuntimeError(
            f"满足 ≥{min_consensus} 条共识候选的非种子单集不足（找到 {len(picked)} 个）"
        )
    return picked


# 试标表的分层抽法：按跨方案一致性分档，使 5 对覆盖 rel ≈ 2/1/0。
# 只用合并后的前几条会全部落在高相似区，校准不了 rel=1 的边界；
# 而 LDA 的高名次本身不保证相关（T09 通用语主题可使无关节目余弦达 0.996）。
TRIAL_VISIBLE = 50


def build_trial_pairs(
    frame: pd.DataFrame,
    representations: dict[str, object],
    trial_doc_ids: list[int],
    *,
    top_k: int,
    seed: int,
) -> tuple[dict[str, list[int]], dict[str, dict]]:
    """按跨方案一致性为每个试标种子抽取候选。

    合计 ``TRIAL_PAIRS`` 对：名额按种子数尽量均分（多出来的给前面的种子），
    每种子内按 consensus → mixed 的顺序各取一条，使三档都有代表。
    """
    pools: dict[str, list[int]] = {}
    audit: dict[str, dict] = {}
    n_seeds = max(1, len(trial_doc_ids))
    base, extra = divmod(TRIAL_PAIRS, n_seeds)
    slots_per_seed = [base + (1 if i < extra else 0) for i in range(n_seeds)]
    # 每种子内按档轮流取，保证小配额也能覆盖多档
    rotation = ("consensus", "mixed", "outlier")

    for t_index, doc_id in enumerate(trial_doc_ids):
        t_id = f"T{t_index + 1:02d}"
        keep_ids = np.asarray(
            apply_exclusions(frame, seed_doc_id=int(doc_id)), dtype=np.int64
        )
        ranked_by_scheme = {
            scheme: rank_candidates(
                representations[scheme],
                seed_row=int(doc_id),
                candidate_ids=keep_ids,
                top_k=max(top_k, TRIAL_VISIBLE),
            )
            for scheme in SCHEMES
        }
        strata = stratify_pool(ranked_by_scheme)
        rng = np.random.default_rng(seed + t_index)

        quota = {label: 0 for label in LABELS}
        for slot in range(slots_per_seed[t_index]):
            quota[rotation[slot % len(rotation)]] += 1
        picked = pick_stratified(strata, quota, rng)
        pools[t_id] = picked[: slots_per_seed[t_index]]
        audit[t_id] = {
            "seed_doc_id": int(doc_id),
            "stratum_sizes": {label: len(v) for label, v in strata.items()},
            "quota": {k: v for k, v in quota.items() if v},
            "picked": [
                {
                    "candidate_id": c,
                    "stratum": next(label for label in LABELS if c in strata[label]),
                }
                for c in pools[t_id]
            ],
        }

    return pools, audit


def main() -> None:
    parser = argparse.ArgumentParser(description="阶段 4：候选池、种子、三方案 Top10 与盲评表")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--market-history", type=Path, default=None)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    run_dir = Path("artifacts") / args.run_id
    if not (run_dir / "corpus" / "corpus.parquet").exists():
        raise SystemExit(f"找不到阶段 3 语料：{run_dir / 'corpus'}")
    recommend_dir = run_dir / "recommend"
    eval_dir = run_dir / "eval"
    freeze_path = recommend_dir / "freeze.json"
    if freeze_path.exists() and not args.force:
        raise SystemExit(f"{freeze_path} 已存在；如需重跑请加 --force")

    state = git_state()
    if state["dirty_tracked"] and not args.allow_dirty:
        raise SystemExit("工作区存在未提交修改；请先提交，或显式加 --allow-dirty")

    print("校验冻结输入（协议与语料哈希）…")
    input_hashes = verify_frozen_inputs(run_dir, DOCS / "实验协议.md")

    print("加载阶段 3 产物…")
    data = load_run(run_dir)
    frame = data["frame"]
    doc_ids = data["doc_ids"]
    if frame["episode_uri"].tolist() != doc_ids:
        raise SystemExit("doc_ids.json 与 corpus.parquet 顺序不一致")

    print("计算候选池…")
    candidates = build_candidate_pool(
        frame=frame,
        doc_ids=doc_ids,
        tfidf=data["tfidf"],
        theta=data["theta"],
        w=data["w"],
    )
    print(
        f"候选池 N = {candidates['n_pool']:,} / {candidates['n_docs']:,}"
        f"（三表示零行：{candidates['zero_rows']}）"
    )

    frame = attach_dominant_topic(frame, data["theta"])

    market_history = args.market_history or (
        Path("artifacts") / "20261201-stage1-136d6ea" / "analysis" / "episode_market_history.csv"
    )
    if not market_history.exists():
        raise SystemExit(f"找不到名次历史：{market_history}")
    frame, rank_report = build_rank_history(frame, run_dir, market_history)
    print(
        f"名次关联：matched={rank_report['matched']:,} unmatched={rank_report['unmatched']:,}"
    )

    frame["seed_date"] = [
        normalize_seed_date(r, f)
        for r, f in zip(frame["release_date"], frame["first_seen"])
    ]

    print("抽样种子…")
    eligible = frame.loc[
        frame["best_rank"].notna() & (frame["n_tokens_kept"] > 0)
    ].copy()
    seeds, seed_report = sample_seeds(
        eligible, total=10, seed=RANDOM_SEED, return_report=True
    )
    print(seeds.to_string(index=False))
    print(f"分层：{seed_report['tier_quota']}；市场 {seed_report['markets']}；主题 {seed_report['topics']}")

    print("计算三方案 Top10…")
    representations = {"A": data["tfidf"], "B": data["theta"], "C": data["w"]}
    tops, exclusions = run_schemes(frame, representations, seeds, top_k=args.top_k)

    # 逐种子合并去重（A→B→C），上限 30
    per_seed: dict[str, list[int]] = {}
    for seed_id in seeds["seed_id"]:
        frames = [tops[s][tops[s]["seed_id"] == seed_id] for s in SCHEMES]
        per_seed[seed_id] = merge_top10(frames, cap=SCORING_CAP)
    total_pairs = sum(len(v) for v in per_seed.values())
    if total_pairs > 300:
        raise SystemExit(f"盲评对 {total_pairs} 超过协议上限 300")

    print("生成盲评表…")
    corpus = frame[["doc_id", "episode_uri", "episode_name", "description_clean"]]
    sheet, pair_map = build_scoring_sheet_with_map(
        corpus, seeds, per_seed, seed=RANDOM_SEED + 1
    )

    trial_ids = pick_trial_seeds(
        frame, seeds, representations, seed=RANDOM_SEED + 100
    )
    trial_seeds = seeds.iloc[:TRIAL_SEEDS].copy()
    trial_seeds["seed_id"] = [f"T{i:02d}" for i in range(1, len(trial_seeds) + 1)]
    trial_seeds["episode_uri"] = [frame.loc[i, "episode_uri"] for i in trial_ids]
    trial_pool, trial_audit = build_trial_pairs(
        frame, representations, trial_ids, top_k=args.top_k, seed=RANDOM_SEED + 100
    )
    trial_sheet = build_scoring_sheet(
        corpus, trial_seeds, trial_pool, seed=RANDOM_SEED + 1
    )

    print("写入产物…")
    recommend_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    (recommend_dir / "candidates.json").write_text(
        json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    seeds_path = recommend_dir / "seeds.csv"
    seeds.loc[:, list(SEEDS_SCHEMA)].to_csv(
        seeds_path, index=False, encoding="utf-8-sig"
    )
    for scheme in SCHEMES:
        tops[scheme].loc[
            :, ["seed_id", "rank", "candidate_uri", "score"]
        ].to_csv(
            recommend_dir / f"{scheme}_top10.csv",
            index=False,
            encoding="utf-8-sig",
        )
    write_sheet(sheet, eval_dir / "scoring_sheet.csv")
    write_sheet(trial_sheet, eval_dir / "trial_sheet.csv")
    pair_map.to_csv(eval_dir / "pair_map.csv", index=False, encoding="utf-8-sig")

    sheet_meta = {
        "scoring_sheet": "eval/scoring_sheet.csv",
        "trial_sheet": "eval/trial_sheet.csv",
        "pair_map": "eval/pair_map.csv（仅评测用，不发给评分人）",
        "n_pairs": int(len(sheet)),
        "n_pairs_per_seed": {k: len(v) for k, v in per_seed.items()},
        "merge_order": "A→B→C，按 candidate_id 去重，上限 30",
        "shuffle_rng_seed": RANDOM_SEED + 1,
        "trial_rng_seed": RANDOM_SEED + 100,
        "trial_seed_doc_ids": [int(i) for i in trial_ids],
        "trial_sampling": (
            "跨方案一致性分层：consensus 2 / mixed 2 / outlier 1；"
            "consensus=≥2 个方案进前 10，mixed=进 1 个且另一方案在前 50，outlier=其余"
        ),
        "trial_audit": trial_audit,
        "max_description_chars": 1500,
        "rel_instructions": "0=无关 1=有明确话题联系但重点不同 2=核心议题高度相近；只填 0/1/2",
    }
    (eval_dir / "sheet_meta.json").write_text(
        json.dumps(sheet_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    freeze = {
        "schema_version": 1,
        "run_id": args.run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "git": state,
        "inputs": input_hashes,
        "market_history": {
            "path": rank_report["source_file"],
            "sha256": rank_report["source_sha256"],
            "matched": rank_report["matched"],
            "unmatched": rank_report["unmatched"],
            "definition": "代表市场 = best_rank 最小的市场；并列取市场代码字典序最小",
        },
        "candidates": candidates,
        "seeds": {
            "random_state": RANDOM_SEED,
            "total": int(len(seeds)),
            "dominant_topic_source": "lda",
            "dominant_topic_rule": "argmax over LDA theta (K=15)；NMF 主题含清洗残留，不作分层标签",
            "date_rule": "release_date；空值回退 first_seen；再回退 1970-01-01",
            "tier_quota": seed_report["tier_quota"],
            "attempt": seed_report["attempt"],
            "n_markets": seed_report["n_markets"],
            "n_topics": seed_report["n_topics"],
            "markets": seed_report["markets"],
            "topics": seed_report["topics"],
            "seeds_sha256": sha256_file(seeds_path),
        },
        "exclusions": exclusions,
        "schemes": {
            "A": {"name": SCHEME_NAMES["A"], "matrix": "corpus/tfidf.npz"},
            "B": {"name": SCHEME_NAMES["B"], "matrix": "models/lda_theta.npy", "k": 15},
            "C": {"name": SCHEME_NAMES["C"], "matrix": "models/nmf_W.npy", "k": 20},
            "cosine": "sklearn.metrics.pairwise.cosine_similarity（B/C 为 L1 行，禁止直接点积）",
            "top_k": args.top_k,
        },
        "outputs": {
            "A_top10": "recommend/A_top10.csv",
            "B_top10": "recommend/B_top10.csv",
            "C_top10": "recommend/C_top10.csv",
            "scoring_sheet": "eval/scoring_sheet.csv",
            "trial_sheet": "eval/trial_sheet.csv",
            **{f"{s}_top10_sha256": sha256_file(recommend_dir / f"{s}_top10.csv") for s in SCHEMES},
            "scoring_sheet_sha256": sha256_file(eval_dir / "scoring_sheet.csv"),
        },
        "protocol_sha256": input_hashes["protocol_sha256"],
    }
    freeze_path.write_text(
        json.dumps(freeze, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"freeze：{freeze_path}")
    print(f"盲评表 {len(sheet)} 对；试标表 {len(trial_sheet)} 对；方案各 {args.top_k} 条 × 10 种子")


if __name__ == "__main__":
    main()
