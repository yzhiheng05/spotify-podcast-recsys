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

# 阶段 3 全量语料应包含的可推荐单集数（冻结口径）
EXPECTED_RECOMMENDABLE_DOCS = 59_183

# 阶段 5 读取的已冻结 run_id（只读，不新建产物）
STAGE1_RUN_ID = "20261201-stage1-136d6ea"
STAGE3_RUN_ID = "20261201-stage3-3809e04"

# 主题模型列映射：lda 15 个主题，nmf 20 个主题
TOPIC_MODEL_K = {"lda": 15, "nmf": 20}

# 三方案
SCHEMES = ("A", "B", "C")

# 阶段 5 装载前必须满足的基础表计数
EXPECTED_BASE_COUNTS = {
    "shows": 1_980,
    "episodes": 62_270,
    "chart_entries": 312_000,
}
EXPECTED_ENGLISH_EPISODES = 60_701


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


def git_state() -> dict:
    """记录 HEAD、分支与已跟踪文件是否被修改。

    未跟踪文件故意忽略：artifacts/、data/、.venv/、.claude/ 在正常运行中
    本来就会存在，不应阻塞全量实验。
    """

    def run(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", *args],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )

    try:
        head = run("rev-parse", "HEAD")
        if head.returncode != 0:
            raise RuntimeError(head.stderr)
        short = run("rev-parse", "--short", "HEAD")
        branch = run("rev-parse", "--abbrev-ref", "HEAD")
        status = run("status", "--porcelain", "--untracked-files=no")
        return {
            "head": head.stdout.strip(),
            "short": short.stdout.strip(),
            "branch": branch.stdout.strip(),
            "dirty_tracked": bool(status.stdout.strip()),
        }
    except Exception:
        return {
            "head": "nogit",
            "short": "nogit",
            "branch": "nogit",
            "dirty_tracked": None,
        }


def new_run_id() -> str:
    """生成 run_id：YYYYMMDD-HHMMSS-<git短哈希>。"""
    return f"{datetime.now():%Y%m%d-%H%M%S}-{git_short_hash()}"


def run_dir(run_id: str) -> Path:
    """返回并创建某次运行的产物目录。"""
    path = ARTIFACTS / run_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def prepare_run_dir(run_id: str, force: bool = False) -> Path:
    """创建新的 run 目录；默认拒绝覆盖已有非空目录。"""
    path = ARTIFACTS / run_id
    if path.exists() and any(path.iterdir()) and not force:
        raise FileExistsError(
            f"run_id 已存在且非空：{path}；如需在同一 run_id 重试请显式加 --force"
        )
    path.mkdir(parents=True, exist_ok=True)
    return path
