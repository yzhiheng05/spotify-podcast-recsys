#!/usr/bin/env python
"""阶段 5：把冻结 artifacts 幂等装载进 MySQL。

用法示例：
    .venv/bin/python scripts/load_stage5.py --check-only
    .venv/bin/python scripts/load_stage5.py --skip-episode-topics
    .venv/bin/python scripts/load_stage5.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="阶段 5：装载冻结 artifacts 到 MySQL")
    parser.add_argument(
        "--run-id",
        default="20261201-stage3-3809e04",
        help="阶段 3 run_id（默认取冻结值，不新建 run_id）",
    )
    parser.add_argument(
        "--stage1-run-id",
        default="20261201-stage1-136d6ea",
        help="阶段 1 run_id（榜单分析产物）",
    )
    parser.add_argument(
        "--artifacts-dir",
        default="artifacts",
        help="artifacts 根目录（worktree 中请指向主检出）",
    )
    parser.add_argument(
        "--env-file",
        default=None,
        help="可选 .env 路径；worktree 中请指向主检出的 .env",
    )
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument(
        "--episode-topics-mode",
        choices=("nonzero", "full"),
        default="nonzero",
        help="nonzero 只写正权重（默认，约 146 万行）；full 写完整矩阵（约 207 万行）",
    )
    parser.add_argument(
        "--skip-episode-topics",
        action="store_true",
        help="跳过 episode_topics，便于快速起前端；保留旧表内容",
    )
    parser.add_argument("--check-only", action="store_true", help="只校验，不写库")
    parser.add_argument("--dry-run", action="store_true", help="校验并打印计划，不写库")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.batch_size <= 0:
        print("✗ --batch-size 必须为正整数")
        return 2

    if args.env_file:
        from dotenv import load_dotenv

        load_dotenv(args.env_file, override=True)

    from src.podcast.db import connect
    from src.podcast.load_stage5 import LoadValidationError, load_stage5

    conn = connect()
    try:
        result = load_stage5(
            conn,
            artifacts_dir=args.artifacts_dir,
            run_id=args.run_id,
            stage1_run_id=args.stage1_run_id,
            batch_size=args.batch_size,
            episode_topics_mode=args.episode_topics_mode,
            skip_episode_topics=args.skip_episode_topics,
            check_only=args.check_only,
            dry_run=args.dry_run,
        )
    except LoadValidationError as exc:
        print(f"✗ 装载校验失败：{exc}")
        return 1
    finally:
        conn.close()

    if isinstance(result, dict) and result.get("check_only"):
        print("✓ check-only 通过")
    elif isinstance(result, dict) and result.get("dry_run"):
        print("✓ dry-run 通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
