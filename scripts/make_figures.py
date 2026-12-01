"""生成论文第 4 章图表（英文坐标轴，中文图注在论文中写）。

用法：
    .venv/bin/python scripts/make_figures.py --run-id 20261201-stage1-136d6ea
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.podcast.config import DATA_PROCESSED, MARKETS, run_dir  # noqa: E402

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


def save(fig, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {path.name}")


def overlap_heatmap(pairs: pd.DataFrame, out: Path) -> None:
    mat = pd.DataFrame(np.nan, index=list(MARKETS), columns=list(MARKETS))
    for _, row in pairs.iterrows():
        mat.loc[row["region_a"], row["region_b"]] = row["mean_jaccard"]
        mat.loc[row["region_b"], row["region_a"]] = row["mean_jaccard"]
    for m in MARKETS:
        mat.loc[m, m] = 1.0

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(mat.values, cmap="Blues", vmin=0, vmax=0.6)
    ax.set_xticks(range(len(MARKETS)), MARKETS)
    ax.set_yticks(range(len(MARKETS)), MARKETS)
    for i in range(len(MARKETS)):
        for j in range(len(MARKETS)):
            val = mat.values[i, j]
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if val > 0.35 else "black",
            )
    ax.set_title("Mean same-day Jaccard overlap (260 valid dates)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Jaccard")
    save(fig, out / "fig4_1_overlap_heatmap.png")


def overlap_timeseries(pairs: pd.DataFrame, out: Path) -> None:
    df = pairs.copy()
    df["pair"] = df["region_a"] + "-" + df["region_b"]
    pivot = df.pivot(index="chart_date", columns="pair", values="jaccard").sort_index()
    pivot.index = pd.to_datetime(pivot.index)
    # 插入完整日历日，缺档处为 NaN，折线自然断开，不做插值
    full_dates = pd.date_range(pivot.index.min(), pivot.index.max(), freq="D")
    pivot = pivot.reindex(full_dates)

    highlight = {
        "us-ca": "US-CA",
        "au-nz": "AU-NZ",
        "gb-ie": "GB-IE",
        "us-ie": "US-IE",
    }
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for col in pivot.columns:
        if col not in highlight:
            ax.plot(pivot.index, pivot[col], color="#c9ced6", linewidth=0.7, zorder=1)
    colors = {"us-ca": "#1f4e79", "au-nz": "#c55a11", "gb-ie": "#548235", "us-ie": "#7f3f98"}
    for col, label in highlight.items():
        ax.plot(
            pivot.index,
            pivot[col],
            label=label,
            color=colors[col],
            linewidth=1.4,
            zorder=2,
        )
    ax.set_ylabel("Jaccard overlap")
    ax.set_title("Daily same-day overlap (missing dates not interpolated)")
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.6)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.tick_params(axis="x", rotation=30)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    save(fig, out / "fig4_2_overlap_timeseries.png")


def concentration(conc: pd.DataFrame, out: Path) -> None:
    df = conc.set_index("region").loc[list(MARKETS)].reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2))

    axes[0].bar(df["region"], df["mean_hhi"], color="#1f4e79")
    axes[0].set_title("Show concentration: HHI (market-day mean)")
    axes[0].set_ylabel("HHI (0-10000)")
    for x, v in zip(df["region"], df["mean_hhi"]):
        axes[0].text(x, v + 1.5, f"{v:.0f}", ha="center", fontsize=8)

    axes[1].bar(df["region"], df["mean_cr10"] * 100, color="#548235")
    axes[1].set_title("Top-10 show share of chart slots")
    axes[1].set_ylabel("CR10 (%)")
    for x, v in zip(df["region"], df["mean_cr10"] * 100):
        axes[1].text(x, v + 0.4, f"{v:.1f}", ha="center", fontsize=8)

    fig.tight_layout()
    save(fig, out / "fig4_3_concentration.png")


def observable_days(history: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.2))
    bins = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100, 160]

    axes[0].hist(history["observable_days"], bins=bins, color="#1f4e79", edgecolor="white")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Observable days on chart")
    axes[0].set_ylabel("Episodes (log scale)")
    axes[0].set_title("Observable days per episode")
    axes[0].axvline(
        history["observable_days"].median(),
        color="#c55a11",
        linestyle="--",
        linewidth=1,
    )

    axes[1].hist(history["max_run"], bins=bins, color="#548235", edgecolor="white")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Longest consecutive run (days)")
    axes[1].set_ylabel("Episodes (log scale)")
    axes[1].set_title("Longest consecutive run")
    axes[1].axvline(
        history["max_run"].median(),
        color="#c55a11",
        linestyle="--",
        linewidth=1,
    )
    fig.tight_layout()
    save(fig, out / "fig4_4_observable_days.png")


def duration(out: Path) -> None:
    df = pd.read_parquet(DATA_PROCESSED / "episodes_clean.parquet", columns=["duration_ms"])
    minutes = df.loc[df["duration_ms"] > 0, "duration_ms"].astype(float) / 60000.0
    minutes = minutes[minutes <= 240]

    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    ax.hist(minutes, bins=np.arange(0, 242, 5), color="#7f7f7f", edgecolor="white")
    ax.axvline(minutes.median(), color="#c55a11", linestyle="--", linewidth=1.2)
    ax.text(
        minutes.median() + 3,
        ax.get_ylim()[1] * 0.9,
        f"median = {minutes.median():.1f} min",
        color="#c55a11",
        fontsize=8,
    )
    ax.set_xlabel("Episode duration (minutes, truncated at 240)")
    ax.set_ylabel("Episodes")
    ax.set_title("Episode duration distribution")
    save(fig, out / "fig4_5_duration.png")


def rank_move(rank: pd.DataFrame, out: Path) -> None:
    df = rank.set_index("region").loc[list(MARKETS)].reset_index()
    cols = [c for c in ["UP", "DOWN", "UNCHANGED", "NEW", "UNKNOWN_GAP"] if c in df.columns]
    palette = {
        "UP": "#548235",
        "DOWN": "#c55a11",
        "UNCHANGED": "#a6a6a6",
        "NEW": "#1f4e79",
        "UNKNOWN_GAP": "#d9d9d9",
    }
    bottom = np.zeros(len(df))
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    for col in cols:
        ax.bar(df["region"], df[col], bottom=bottom, label=col, color=palette[col])
        bottom += df[col].to_numpy()
    ax.set_ylabel("Chart rows")
    ax.set_title("Rank movement labels by market")
    ax.legend(ncol=5, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    save(fig, out / "fig4_6_rank_move.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    base = run_dir(args.run_id) / "analysis"
    out = run_dir(args.run_id) / "figures"
    out.mkdir(parents=True, exist_ok=True)

    pairs_daily = pd.read_csv(base / "overlap_pairs.csv")
    pairs_summary = pd.read_csv(base / "overlap_summary.csv")
    conc = pd.read_csv(base / "concentration_by_market.csv")
    history = pd.read_csv(base / "episode_history.csv")
    rank = pd.read_csv(base / "rank_move_by_market.csv")

    print(f"输出目录: {out}")
    overlap_heatmap(pairs_summary, out)
    overlap_timeseries(pairs_daily, out)
    concentration(conc, out)
    observable_days(history, out)
    duration(out)
    rank_move(rank, out)

    meta = {"run_id": args.run_id, "figures": sorted(p.name for p in out.glob("*.png"))}
    (out / "figures.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
