"""生成论文第 6 章图表（英文坐标轴，中文图注在论文中写）。

图12 三方案逐种子 NDCG@10 分组柱状图
图13 主题对齐与强相关的断裂（左：各方案 rel=2 占比；右：B 方案按 LDA 主题的均分与 2 分计数）

用法：
    .venv/bin/python scripts/make_figures_ch6.py --run-id 20261201-stage3-3809e04
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.podcast.config import run_dir  # noqa: E402

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    }
)

# 与第 4 章一致的三色
COLORS = {"A": "#1f4e79", "B": "#c55a11", "C": "#548235"}
LABELS = {"A": "A: TF-IDF", "B": "B: LDA", "C": "C: NMF"}
TIER_ORDER = ("1-20", "21-50", "51-100", "101-200")


def save(fig, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {path.name}")


def per_seed_ndcg(metrics: dict, seeds: pd.DataFrame, out: Path) -> None:
    """图12：逐种子 NDCG@10 分组柱状图，按名次档分组。"""
    per_seed = pd.DataFrame(metrics["per_seed"])
    pivot = per_seed.pivot(index="seed_id", columns="scheme", values="ndcg")
    tier_of = dict(zip(seeds["seed_id"], seeds["rank_tier"]))
    order = sorted(pivot.index, key=lambda s: (TIER_ORDER.index(tier_of[s]), s))
    pivot = pivot.loc[order]

    fig, ax = plt.subplots(figsize=(7.8, 3.4))
    x = np.arange(len(order))
    width = 0.27
    for offset, scheme in zip((-width, 0.0, width), ("A", "B", "C")):
        values = pivot[scheme].to_numpy()
        bars = ax.bar(
            x + offset,
            values,
            width=width,
            color=COLORS[scheme],
            label=LABELS[scheme],
        )
        # NDCG=0 的柱高为零、肉眼不可见，逐个标注以免被误读为缺失数据
        for bar, value in zip(bars, values):
            if value == 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    0.02,
                    "0",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    color="#7f7f7f",
                )
    ax.set_xticks(x, order)
    ax.set_ylabel("NDCG@10")
    ax.set_ylim(0, 1.05)
    ax.set_title("NDCG@10 by seed and scheme")

    # 名次档分隔：在档边界画竖虚线并标注档名
    boundaries: list[tuple[int, str]] = []
    for tier in TIER_ORDER:
        idx = [i for i, s in enumerate(order) if tier_of[s] == tier]
        if idx:
            boundaries.append((idx[0], tier))
            ax.axvline(idx[0] - 0.5, color="#c9ced6", lw=0.8, ls="--", zorder=0)
    for start, tier in boundaries:
        ax.text(start - 0.4, 1.0, tier, fontsize=7, color="#7f7f7f", va="bottom", ha="left")

    ax.legend(ncol=3, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    save(fig, out / "fig6_1_per_seed_ndcg.png")


def topic_breakdown(
    metrics: dict,
    seeds: pd.DataFrame,
    tops_b: pd.DataFrame,
    pair_map: pd.DataFrame,
    scores: pd.DataFrame,
    theta: np.ndarray,
    topic_terms: pd.DataFrame,
    corpus: pd.DataFrame,
    out: Path,
) -> None:
    """图13：左=各方案 rel=2 占比；右=B 方案按 LDA 主导主题的均分与 2 分计数。"""
    rel_by_pair = dict(zip(scores["pair_id"], scores["rel"].astype(int)))
    uri_to_doc = dict(zip(corpus["episode_uri"], corpus["doc_id"].astype(int)))
    seed_doc = {
        sid: uri_to_doc[uri] for sid, uri in zip(seeds["seed_id"], seeds["episode_uri"])
    }

    rows = []
    for row in tops_b.itertuples():
        cand = uri_to_doc[row.candidate_uri]
        seed = seed_doc[row.seed_id]
        pair = pair_map.loc[
            (pair_map["seed_id"] == row.seed_id) & (pair_map["candidate_id"] == cand),
            "pair_id",
        ]
        rel = rel_by_pair[pair.iloc[0]]
        rows.append(
            {
                "seed_topic": int(np.argmax(theta[seed])),
                "same_topic": int(np.argmax(theta[seed]) == np.argmax(theta[cand])),
                "rel": rel,
            }
        )
    detail = pd.DataFrame(rows)
    by_topic = (
        detail.groupby("seed_topic")
        .agg(n=("rel", "size"), mean_rel=("rel", "mean"), twos=("rel", lambda x: (x == 2).sum()))
        .sort_index()
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.5), gridspec_kw={"width_ratios": [1, 1.6]})

    # 左：各方案 2 分占比
    share = [
        metrics["metrics"][s]["counts"]["2"] / sum(metrics["metrics"][s]["counts"].values())
        for s in ("A", "B", "C")
    ]
    bars = ax1.bar(list("ABC"), [v * 100 for v in share], color=[COLORS[s] for s in "ABC"], width=0.6)
    for bar, v in zip(bars, share):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{v:.0%}",
                 ha="center", fontsize=8)
    ax1.set_ylabel("Share rated rel=2 (%)")
    ax1.set_ylim(0, 80)
    ax1.set_title("Strong matches per scheme")

    # 右：B 方案按 LDA 主题
    topics = list(by_topic.index)
    xs = np.arange(len(topics))
    ax2.bar(xs, by_topic["mean_rel"].to_numpy(), color="#c55a11", width=0.6)
    for i, (tid, row) in enumerate(by_topic.iterrows()):
        ax2.text(
            i,
            row["mean_rel"] + 0.05,
            f"{int(row['twos'])}/{int(row['n'])}",
            ha="center",
            fontsize=7,
            color="#404040",
        )
    ax2.set_xticks(xs, [f"T{t:02d}" for t in topics])
    ax2.set_ylabel("Mean relevance (B scheme)")
    ax2.set_ylim(0, 1.6)
    ax2.set_title("B scheme by seed's dominant LDA topic (labels: episodes rated 2 / total)")

    fig.tight_layout()
    save(fig, out / "fig6_2_topic_alignment.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    base = run_dir(args.run_id)
    out = base / "figures"
    out.mkdir(parents=True, exist_ok=True)

    metrics = json.loads((base / "eval" / "metrics.json").read_text(encoding="utf-8"))
    seeds = pd.read_csv(base / "recommend" / "seeds.csv", encoding="utf-8-sig")
    tops_b = pd.read_csv(base / "recommend" / "B_top10.csv", encoding="utf-8-sig")
    pair_map = pd.read_csv(base / "eval" / "pair_map.csv", encoding="utf-8-sig")
    scores = pd.read_csv(base / "eval" / "review_round2_student.csv", encoding="utf-8-sig")
    theta = np.load(base / "models" / "lda_theta.npy").astype(np.float64)
    topic_terms = pd.read_csv(base / "models" / "topic_terms.csv", encoding="utf-8-sig")
    corpus = pd.read_parquet(base / "corpus" / "corpus.parquet", columns=["doc_id", "episode_uri"])

    print(f"输出目录: {out}")
    per_seed_ndcg(metrics, seeds, out)
    topic_breakdown(metrics, seeds, tops_b, pair_map, scores, theta, topic_terms, corpus, out)

    meta = {"run_id": args.run_id, "figures": sorted(p.name for p in out.glob("*.png"))}
    (out / "figures.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
