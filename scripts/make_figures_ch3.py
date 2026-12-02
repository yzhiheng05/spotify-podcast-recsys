"""生成第 3 章的两张图：数据覆盖与缺档、清洗前后文本长度。

图内文字一律英文，中文图题写在论文 Markdown 中。rcParams 与配色沿用第 4/5/6 章。

用法：
    .venv/bin/python scripts/make_figures_ch3.py --facts-run 20261201-211247-03902ee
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
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.podcast.config import DATA_PROCESSED, PROJECT_ROOT  # noqa: E402

FACTS_RUN = "20261201-211247-03902ee"
MARKETS = ("us", "gb", "ca", "au", "nz", "ie")

NAVY = "#1f4e79"
ORANGE = "#c55a11"
GREEN = "#548235"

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


def artifact_dir(run_id: str) -> Path:
    """返回已存在的 artifacts 运行目录；不使用 config.run_dir()，避免静默 mkdir。"""
    path = PROJECT_ROOT / "artifacts" / run_id
    if not path.is_dir():
        raise SystemExit(f"找不到 artifacts 运行目录：{path}")
    return path


def save(fig, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {path.name}")


def coverage(facts: dict, out: Path) -> dict:
    dates = pd.date_range(facts["window_start"], facts["window_end"], freq="D")
    if len(dates) != facts["calendar_days"] or len(dates) != 290:
        raise SystemExit(f"日历日数量不符：{len(dates)} vs facts {facts['calendar_days']}")

    missing = set(facts["missing_dates"])
    if len(missing) != facts["missing_dates_count"] or len(missing) != 30:
        raise SystemExit(f"缺档天数不符：{len(missing)} vs facts {facts['missing_dates_count']}")

    if any(row["dates"] != facts["window"]["dates"] for row in facts["by_market"]):
        raise SystemExit("各市场的有效日期数不一致，无法画同一覆盖矩阵")

    observed = np.array(
        [date.strftime("%Y-%m-%d") not in missing for date in dates], dtype=int
    )
    matrix = np.tile(observed, (len(MARKETS), 1))
    if matrix.shape != (6, 290) or int((matrix == 0).sum()) != 6 * 30:
        raise SystemExit("覆盖矩阵形状或缺档格数不符")

    fig, ax = plt.subplots(figsize=(10.0, 2.8))
    ax.imshow(
        matrix,
        aspect="auto",
        interpolation="nearest",
        cmap=ListedColormap([ORANGE, NAVY]),
        vmin=0,
        vmax=1,
    )
    ax.set_yticks(range(len(MARKETS)), [market.upper() for market in MARKETS])
    ax.set_ylabel("Market")

    positions, labels = [0], [dates[0].strftime("%Y-%m")]
    for index, date in enumerate(dates):
        if date.day == 1 and index != 0:
            positions.append(index)
            labels.append(date.strftime("%Y-%m"))
    ax.set_xticks(positions, labels, rotation=45, ha="right")
    ax.set_xlabel("Calendar day")
    ax.set_title("Chart coverage of six markets, 2025-10-11 to 2026-07-27")

    handles = [
        Patch(color=NAVY, label="Observed (260 days)"),
        Patch(color=ORANGE, label="Missing (30 days)"),
    ]
    ax.legend(handles=handles, ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.20))
    ax.text(
        0.0,
        -0.52,
        "Each row is one market; all six markets share the same collection gaps.",
        transform=ax.transAxes,
        fontsize=8,
        color="#555555",
        ha="left",
    )
    save(fig, out / "fig3_1_coverage.png")

    return {
        "calendar_days": int(len(dates)),
        "observed_days": int(observed.sum()),
        "missing_days": int((observed == 0).sum()),
    }


def text_length(out: Path) -> dict:
    path = DATA_PROCESSED / "episodes_clean.parquet"
    if not path.is_file():
        raise SystemExit(f"找不到清洗后的单集目录：{path}")
    frame = pd.read_parquet(
        path, columns=["description_raw", "description_clean", "text_tokens"]
    )

    raw = frame["description_raw"].fillna("").astype(str)
    clean = frame["description_clean"].fillna("").astype(str)
    raw_len = raw.str.len()
    clean_len = clean.str.len()

    paired = raw_len > 0
    raw_paired = raw_len[paired]
    clean_paired = clean_len[paired]
    clean_empty_paired = int((clean_paired == 0).sum())

    tokens = frame["text_tokens"].fillna(0).astype(int)
    tokens_zero = int((tokens == 0).sum())

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))

    ax = axes[0]
    max_chars = int(max(raw_paired.max(), clean_paired.max(), 1))
    bins = np.logspace(0, np.log10(max_chars + 1), 50)
    ax.hist(
        raw_paired[raw_paired > 0],
        bins=bins,
        density=True,
        histtype="step",
        linewidth=1.6,
        color=NAVY,
        label=f"Raw (median {raw_paired.median():.0f})",
    )
    ax.hist(
        clean_paired[clean_paired > 0],
        bins=bins,
        density=True,
        histtype="step",
        linewidth=1.6,
        color=ORANGE,
        label=f"Cleaned (median {clean_paired.median():.0f})",
    )
    ax.set_xscale("log")
    ax.set_xlabel("Characters per description (log scale)")
    ax.set_ylabel("Density (log-spaced bins)")
    ax.set_title("Description length before and after cleaning")
    ax.legend(frameon=False, loc="upper right")
    ax.text(
        0.0,
        -0.32,
        f"Paired N = {int(paired.sum()):,}; {clean_empty_paired:,} become empty after cleaning (not shown); "
        f"{int((~paired).sum())} raw descriptions missing.",
        transform=ax.transAxes,
        fontsize=7.5,
        color="#555555",
        ha="left",
    )

    ax = axes[1]
    max_tokens = int(tokens.max())
    token_bins = np.logspace(0, np.log10(max_tokens + 1), 50)
    ax.hist(
        tokens[tokens > 0],
        bins=token_bins,
        density=True,
        color=GREEN,
        alpha=0.75,
    )
    ax.axvline(8, color=ORANGE, linestyle="--", linewidth=1.2, label="Threshold = 8 tokens")
    ax.set_xscale("log")
    ax.set_xlabel("Tokens in modeling text (log scale)")
    ax.set_ylabel("Density (log-spaced bins)")
    ax.set_title("Modeling text length (title + cleaned description)")
    ax.legend(frameon=False, loc="upper right")
    ax.text(
        0.0,
        -0.32,
        f"N = {len(tokens):,}; median {tokens.median():.0f}, p95 {tokens.quantile(0.95):.0f}; "
        f"{tokens_zero} episodes with 0 tokens (not shown).",
        transform=ax.transAxes,
        fontsize=7.5,
        color="#555555",
        ha="left",
    )

    fig.tight_layout()
    save(fig, out / "fig3_2_text_length.png")

    return {
        "paired_n": int(paired.sum()),
        "raw_missing": int((~paired).sum()),
        "raw_median": float(raw_paired.median()),
        "clean_median_paired": float(clean_paired.median()),
        "clean_empty_paired": clean_empty_paired,
        "clean_empty_all": int((clean_len == 0).sum()),
        "tokens_n": int(len(tokens)),
        "tokens_median": float(tokens.median()),
        "tokens_p95": float(tokens.quantile(0.95)),
        "tokens_zero": tokens_zero,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="生成第 3 章图表")
    parser.add_argument("--facts-run", default=FACTS_RUN)
    args = parser.parse_args()

    facts_dir = artifact_dir(args.facts_run)
    out = facts_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)

    facts = json.loads((facts_dir / "facts.json").read_text(encoding="utf-8"))
    coverage_meta = coverage(facts, out)
    text_meta = text_length(out)

    meta = {
        "run_id": args.facts_run,
        "inputs": {
            "facts": str(facts_dir / "facts.json"),
            "parquet": str(DATA_PROCESSED / "episodes_clean.parquet"),
        },
        "coverage": coverage_meta,
        "text_length": text_meta,
        "figures": ["fig3_1_coverage.png", "fig3_2_text_length.png"],
    }
    (out / "figures_ch3.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"  figures_ch3.json -> {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
