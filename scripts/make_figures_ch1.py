"""生成第 1 章图1-1：技术路线图（图内英文，图题在论文中写）。"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT = PROJECT_ROOT / "thesis" / "figures"
FIGURE = OUT / "fig1_1_technical_route.png"
META = OUT / "figures_ch1.json"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "figure.facecolor": "white",
    }
)

NAVY = "#1f4e79"
ORANGE = "#c55a11"
GREEN = "#548235"
GREY = "#7f7f7f"

NODES = [
    ("Data source", "Kaggle Top Spotify Podcast Episodes\nsix English markets; 2025-10-11 to 2026-07-27", NAVY, "#EAF1F8"),
    ("Cleaning, deduplication, MySQL", "1,377,200 raw rows → 312,000 chart rows\n62,270 episodes; 1,980 shows", NAVY, "#EAF1F8"),
    ("Chart analysis", "Jaccard overlap; HHI concentration\non-chart days; duration; rank moves", NAVY, "#EAF1F8"),
    ("Text preprocessing", "title + description; HTML/URL/\nad-template removal; 50,328 terms", ORANGE, "#FBE9DD"),
    ("Representation and topic models", "Count / TF-IDF\nLDA K=15; NMF K=20", ORANGE, "#FBE9DD"),
    ("Three-scheme recommendation", "A TF-IDF; B LDA; C NMF\nsame corpus, seeds, pool; cosine Top10", ORANGE, "#FBE9DD"),
    ("System and evaluation", "Flask + Vue3 + ECharts + MySQL\n10 seeds; 297 pairs; 2 raters", GREEN, "#EAF2E4"),
]


def draw_box(ax, x: float, y: float, width: float, height: float, title: str, subtitle: str, edge: str, face: str) -> None:
    box = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.35,rounding_size=1.0",
        linewidth=1.0,
        edgecolor=edge,
        facecolor=face,
        zorder=2,
    )
    ax.add_patch(box)
    ax.text(x + 2.0, y + height - 2.6, title, fontsize=9, fontweight="bold", va="top", ha="left", zorder=3)
    ax.text(x + 2.0, y + height - 5.4, subtitle, fontsize=7.2, va="top", ha="left", color="#333333", linespacing=1.35, zorder=3)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 9.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    x, width, height = 14, 64, 9.2
    top = 92.0
    gap = 3.2
    centers = []
    for index, (title, subtitle, edge, face) in enumerate(NODES):
        y = top - index * (height + gap) - height
        draw_box(ax, x, y, width, height, title, subtitle, edge, face)
        centers.append((x + width / 2, y, y + height))
        if index:
            prev_bottom = top - (index - 1) * (height + gap) - height
            ax.add_patch(
                FancyArrowPatch(
                    (x + width / 2, prev_bottom),
                    (x + width / 2, y + height),
                    arrowstyle="-|>",
                    mutation_scale=10,
                    linewidth=1.0,
                    color="#555555",
                    zorder=1,
                )
            )

    # 反馈：榜单名次用于种子分层；人工评分反馈到方案比较
    chart_y = centers[2][2] - 1.5
    rec_top = centers[5][2] - 1.5
    system_top = centers[6][2] - 1.5
    ax.add_patch(
        FancyArrowPatch(
            (x + width, chart_y),
            (x + width + 1.5, rec_top),
            connectionstyle="arc3,rad=-0.45",
            arrowstyle="-|>",
            mutation_scale=8,
            linewidth=0.9,
            linestyle=(0, (3, 2)),
            color=GREY,
            zorder=1,
        )
    )
    ax.text(91.5, (chart_y + rec_top) / 2, "rank-stratified\nseeds", fontsize=7, color=GREY, ha="left", va="center")
    ax.add_patch(
        FancyArrowPatch(
            (x + width, system_top),
            (x + width + 1.0, rec_top - 2.0),
            connectionstyle="arc3,rad=0.35",
            arrowstyle="-|>",
            mutation_scale=8,
            linewidth=0.9,
            linestyle=(0, (3, 2)),
            color=GREY,
            zorder=1,
        )
    )
    ax.text(91.5, (system_top + rec_top - 2.0) / 2, "relevance\nlabels", fontsize=7, color=GREY, ha="left", va="center")

    fig.savefig(FIGURE, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)

    meta = {
        "figure": FIGURE.name,
        "sha256": hashlib.sha256(FIGURE.read_bytes()).hexdigest(),
        "dpi": 300,
        "figsize_inches": [7.0, 9.2],
        "font": "DejaVu Sans (English labels)",
        "nodes": [node[0] for node in NODES],
    }
    META.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已生成 {FIGURE}")
    print(f"  {FIGURE.stat().st_size} B; 元数据 -> {META}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
