"""生成第 7 章图7-1：系统总体架构图（图内英文，图题在论文中写）。

复用第 1 章技术路线图的 matplotlib 画法（FancyBboxPatch + FancyArrowPatch），
但改为三层横向布局：浏览器 / Flask API / MySQL，另加冻结 artifacts 的装载链路。
输出 thesis/figures/fig7_1_system_architecture.png 与 figures_ch7.json。
"""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT = PROJECT_ROOT / "thesis" / "figures"
FIGURE = OUT / "fig7_1_system_architecture.png"
META = OUT / "figures_ch7.json"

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

NODES = (
    (
        "Browser: Vue 3 + ECharts",
        3,
        58,
        24,
        26,
        "overview / charts / markets\nepisodes / topics / evaluation\n7 routes, 5 top-level entries",
        NAVY,
        "#EAF1F8",
    ),
    (
        "Vite dev server",
        30,
        58,
        17,
        26,
        "port 5173\nproxies /api to\n127.0.0.1:5001",
        NAVY,
        "#EAF1F8",
    ),
    (
        "Flask JSON API",
        50,
        58,
        22,
        26,
        "13 endpoints\n{ok, data} / {ok, error}\n400 / 404 / 503",
        ORANGE,
        "#FBE9DD",
    ),
    (
        "MySQL",
        75,
        58,
        22,
        26,
        "26 tables: 8 base +\n18 stage-5 summaries\nparameterized SQL",
        GREEN,
        "#EAF2E4",
    ),
    (
        "Frozen artifacts",
        3,
        10,
        31,
        24,
        "stage 3: 20261201-stage3-3809e04\nstage 1: 20261201-stage1-136d6ea\nCSV / JSON / NPY, read-only",
        GREEN,
        "#EAF2E4",
    ),
    (
        "load_stage5.py",
        38,
        10,
        25,
        24,
        "validate run_id, rows,\nshapes and SHA-256\nidempotent load (~19 s)",
        ORANGE,
        "#FBE9DD",
    ),
)


def draw_box(ax, x, y, width, height, title, subtitle, edge, face) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.35,rounding_size=1.0",
            linewidth=1.0,
            edgecolor=edge,
            facecolor=face,
            zorder=2,
        )
    )
    ax.text(x + 1.6, y + height - 2.4, title, fontsize=8.2, fontweight="bold", va="top", ha="left", zorder=3)
    ax.text(
        x + 1.6,
        y + height - 5.4,
        subtitle,
        fontsize=7.0,
        va="top",
        ha="left",
        color="#333333",
        linespacing=1.35,
        zorder=3,
    )


def arrow(ax, start, end, label=None, dashed=False, color="#555555", rad=0.0, label_offset=(0, 1.5)) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=10,
            linewidth=1.0,
            color=color,
            linestyle=(0, (3, 2)) if dashed else "solid",
            connectionstyle=f"arc3,rad={rad}",
            zorder=1,
        )
    )
    if label:
        mx = (start[0] + end[0]) / 2 + label_offset[0]
        my = (start[1] + end[1]) / 2 + label_offset[1]
        ax.text(mx, my, label, fontsize=6.8, color=color, ha="center", va="center", zorder=4)


def png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise SystemExit(f"不是 PNG：{path}")
    return struct.unpack(">II", data[16:24])


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    for node in NODES:
        title, x, y, width, height, subtitle, edge, face = node
        draw_box(ax, x, y, width, height, title, subtitle, edge, face)

    # 浏览器 -> Vite -> Flask -> MySQL（标签写在副标题里，避免窄间隙重叠）
    arrow(ax, (27.0, 71.0), (30.0, 71.0))
    arrow(ax, (47.0, 71.0), (50.0, 71.0))
    arrow(ax, (72.0, 71.0), (75.0, 71.0))

    # artifacts -> loader -> MySQL
    arrow(ax, (34.0, 22.0), (38.0, 22.0), "read", label_offset=(0, 1.6))
    arrow(ax, (63.0, 34.0), (86.0, 58.0), "batch write", rad=-0.15, label_offset=(4.0, 0.0))

    # Flask 读取冻结矩阵做相似推荐（只读，虚线）
    arrow(ax, (61.0, 58.0), (20.0, 34.0), "similarity index\n(read-only)", dashed=True, color=GREY, rad=0.12, label_offset=(5.0, 1.0))

    ax.text(3.0, 90.0, "Client", fontsize=9, color=NAVY, fontweight="bold")
    ax.text(50.0, 90.0, "Backend", fontsize=9, color=ORANGE, fontweight="bold")
    ax.text(75.0, 90.0, "Data", fontsize=9, color=GREEN, fontweight="bold")

    fig.savefig(FIGURE, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)

    width, height = png_size(FIGURE)
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:
        commit = "nogit"

    entry = {
        "sha256": hashlib.sha256(FIGURE.read_bytes()).hexdigest(),
        "kind": "matplotlib",
        "width": width,
        "height": height,
        "dpi": 300,
        "figsize_inches": [9.2, 4.8],
        "font": "DejaVu Sans (English labels)",
        "nodes": [node[0] for node in NODES],
        "edges": [
            "Browser -> Vite (HTTP)",
            "Vite -> Flask (proxy /api)",
            "Flask -> MySQL (SQL)",
            "Frozen artifacts -> load_stage5.py (read)",
            "load_stage5.py -> MySQL (batch write)",
            "Flask -> Frozen artifacts (similarity index, read-only)",
        ],
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit,
    }
    existing = {}
    if META.is_file():
        existing = json.loads(META.read_text(encoding="utf-8"))
    figures = existing.get("figures", {})
    figures[FIGURE.name] = entry
    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "figures": figures,
    }
    META.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"已生成 {FIGURE}（{width}×{height}, {FIGURE.stat().st_size} B）")
    print(f"图清单 -> {META}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
