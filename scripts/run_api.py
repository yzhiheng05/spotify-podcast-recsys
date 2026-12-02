#!/usr/bin/env python
"""启动阶段 5 Flask API（默认 127.0.0.1:5001）。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="启动阶段 5 Flask API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5001)
    parser.add_argument("--env-file", default=None, help="可选 .env 路径")
    parser.add_argument(
        "--artifacts-dir",
        default=None,
        help="artifacts 根目录（含 <run_id>/）或某个 run 目录；worktree 中请指向主检出",
    )
    parser.add_argument(
        "--warm-similarity",
        action="store_true",
        help="启动时预加载相似推荐索引（约 0.5 秒）",
    )
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.env_file:
        from dotenv import load_dotenv

        load_dotenv(args.env_file, override=True)
    from src.podcast.api.app import create_app

    app = create_app(artifacts_dir=args.artifacts_dir)
    if args.warm_similarity:
        try:
            app.config["SIMILARITY_SERVICE"].load()
            print("✓ 相似推荐索引已预加载")
        except Exception as exc:
            print(f"[warn] 相似推荐索引未加载：{exc}")
    app.run(host=args.host, port=args.port, debug=args.debug, use_reloader=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
