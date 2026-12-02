"""生成论文第 5 章图表（英文坐标轴，中文图注在论文中写）。

图5-1 主题数扫描：左 LDA（困惑度 + c_v 一致性），右 NMF（重构误差 + c_v 一致性）
图5-2 主题规模分布：LDA 15 个主题与 NMF 20 个主题的文档占比

用法：
    .venv/bin/python scripts/make_figures_ch5.py --run-id 20261201-stage3-3809e04
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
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

NAVY = "#1f4e79"
ORANGE = "#c55a11"
GREEN = "#548235"


def save(fig, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {path.name}")


def k_scan(k: pd.DataFrame, out: Path) -> None:
    """图5-1：K 扫描曲线，双纵轴；竖虚线标出选定 K。"""
    lda = k[k["model"] == "lda"].sort_values("k")
    nmf = k[k["model"] == "nmf"].sort_values("k")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.4))

    # 左：LDA 困惑度（越小越好）与一致性（越大越好）
    ax1.plot(lda["k"], lda["perplexity"], marker="o", ms=4, color=NAVY, label="Perplexity")
    ax1.set_xlabel("Number of topics K")
    ax1.set_ylabel("Perplexity", color=NAVY)
    ax1.tick_params(axis="y", labelcolor=NAVY)

    ax1b = ax1.twinx()
    ax1b.plot(lda["k"], lda["coherence"], marker="s", ms=4, color=ORANGE, label="c_v coherence")
    ax1b.set_ylabel("c_v coherence", color=ORANGE)
    ax1b.tick_params(axis="y", labelcolor=ORANGE)
    ax1b.spines["top"].set_visible(False)

    ax1.axvline(15, color="#a6a6a6", ls="--", lw=0.9)
    ax1.text(15, ax1.get_ylim()[0], " K=15", fontsize=8, color="#7f7f7f", va="bottom")
    ax1.set_title("LDA: perplexity and coherence")

    # 右：NMF 重构误差与一致性
    ax2.plot(nmf["k"], nmf["reconstruction_error"], marker="o", ms=4, color=NAVY,
             label="Reconstruction error")
    ax2.set_xlabel("Number of topics K")
    ax2.set_ylabel("Reconstruction error", color=NAVY)
    ax2.tick_params(axis="y", labelcolor=NAVY)

    ax2b = ax2.twinx()
    ax2b.plot(nmf["k"], nmf["coherence"], marker="s", ms=4, color=GREEN, label="c_v coherence")
    ax2b.set_ylabel("c_v coherence", color=GREEN)
    ax2b.tick_params(axis="y", labelcolor=GREEN)
    ax2b.spines["top"].set_visible(False)

    ax2.axvline(20, color="#a6a6a6", ls="--", lw=0.9)
    ax2.text(20, ax2.get_ylim()[0], " K=20", fontsize=8, color="#7f7f7f", va="bottom")
    ax2.set_title("NMF: reconstruction error and coherence")

    # 给两条纵轴留 5% 余量，避免端点贴边被裁切
    for ax in (ax1, ax2, ax1b, ax2b):
        low, high = ax.get_ylim()
        pad = (high - low) * 0.05
        ax.set_ylim(low - pad, high + pad)

    fig.tight_layout()
    save(fig, out / "fig5_1_k_scan.png")


def topic_shares(summary: pd.DataFrame, out: Path) -> None:
    """图5-2：各主题的文档占比（按占比降序）。"""
    lda = summary[summary["model"] == "lda"].sort_values("doc_share", ascending=False)
    nmf = summary[summary["model"] == "nmf"].sort_values("doc_share", ascending=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6))

    for ax, frame, color, title in (
        (ax1, lda, NAVY, "LDA (K=15)"),
        (ax2, nmf, ORANGE, "NMF (K=20)"),
    ):
        labels = [f"T{int(t):02d}" for t in frame["topic_id"]]
        ax.bar(labels, frame["doc_share"], color=color, width=0.65)
        ax.set_ylabel("Share of documents")
        ax.set_xlabel("Topic")
        ax.set_title(title)
        ax.tick_params(axis="x", labelrotation=90, labelsize=7)

    fig.tight_layout()
    save(fig, out / "fig5_2_topic_shares.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    base = run_dir(args.run_id)
    out = base / "figures"
    out.mkdir(parents=True, exist_ok=True)

    k = pd.read_csv(base / "models" / "k_selection.csv", encoding="utf-8-sig")
    summary = pd.read_csv(base / "models" / "topic_summary.csv", encoding="utf-8-sig")

    print(f"输出目录: {out}")
    k_scan(k, out)
    topic_shares(summary, out)

    meta = {"run_id": args.run_id, "figures": sorted(p.name for p in out.glob("fig5_*.png"))}
    (out / "figures_ch5.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
