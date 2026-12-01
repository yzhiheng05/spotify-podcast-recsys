"""全局配置：路径、研究窗口、市场与随机种子。"""

from __future__ import annotations

import subprocess
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_RAW = PROJECT_ROOT / "data" / "raw" / "top_podcasts.csv"
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
ARTIFACTS = PROJECT_ROOT / "artifacts"
DOCS = PROJECT_ROOT / "docs"
THESIS = PROJECT_ROOT / "thesis"

# 研究窗口（含首尾）
WINDOW_START = "2025-10-11"
WINDOW_END = "2026-07-27"

# 六个英语市场
MARKETS = ("us", "gb", "ca", "au", "nz", "ie")

# 固定随机种子，保证抽样与实验可复现
RANDOM_SEED = 20261201

# 文本建模的语言口径
LANGUAGE_PREFIX = "en"


def git_short_hash() -> str:
    """返回当前 git 短哈希；没有提交时返回 nogit。"""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip() or "nogit"
    except Exception:
        return "nogit"


def new_run_id() -> str:
    """生成 run_id：YYYYMMDD-HHMMSS-<git短哈希>。"""
    return f"{datetime.now():%Y%m%d-%H%M%S}-{git_short_hash()}"


def run_dir(run_id: str) -> Path:
    """返回并创建某次运行的产物目录。"""
    path = ARTIFACTS / run_id
    path.mkdir(parents=True, exist_ok=True)
    return path
