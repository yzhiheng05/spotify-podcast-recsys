"""截取第 7 章所需的 4 张系统页面图，并写入 thesis/figures/figures_ch7.json。

依赖 Playwright。项目 venv 不装 Playwright，建议用临时环境运行：
    uv run --with playwright python scripts/capture_ch7_screenshots.py \
        --base-url http://127.0.0.1:5173

前提：MySQL、API（127.0.0.1:5001）与前端（127.0.0.1:5173）已启动。
截图仅用于说明界面，不作为数字证据；图清单记录 URL、视口、时间与 SHA-256。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import struct
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# worktree 中没有 artifacts，默认指向主检出；也可用 --seeds 覆盖。
DEFAULT_SEEDS = (
    PROJECT_ROOT.parents[2]
    / "artifacts"
    / "20261201-stage3-3809e04"
    / "recommend"
    / "seeds.csv"
)

SCREENSHOTS = {
    "overview": {
        "file": "fig7_2_overview_page.png",
        "url": "/",
        "ready_text": "Spotify 播客榜单分析与内容推荐",
        "ready_selector": ".kpi-grid .kpi",
        "min_nodes": 8,
        "scroll_to": None,
    },
    "markets": {
        "file": "fig7_3_markets_page.png",
        "url": "/markets",
        "ready_text": "市场对比",
        "ready_selector": "canvas",
        "min_nodes": 5,
        "scroll_to": None,
    },
    "episode": {
        "file": "fig7_4_episode_similar_page.png",
        "url": None,  # 由 --episode-uri 填充
        "ready_text": "相似播客推荐",
        "ready_selector": "canvas",
        "min_nodes": 2,
        "scroll_to": "相似播客推荐",
    },
    "evaluation": {
        "file": "fig7_5_evaluation_page.png",
        "url": "/evaluation",
        "ready_text": "实验评测：A/B/C 方案对比",
        "ready_selector": "canvas",
        "min_nodes": 1,
        "scroll_to": None,
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise SystemExit(f"不是 PNG：{path}")
    return struct.unpack(">II", data[16:24])


def read_seed_uri(seeds_path: Path, seed_id: str = "S01") -> str:
    with seeds_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("seed_id") == seed_id:
                return row["episode_uri"]
    raise SystemExit(f"在 {seeds_path} 中找不到种子 {seed_id}")


def merge_manifest(manifest_path: Path, name: str, entry: dict) -> None:
    existing = {}
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    figures = existing.get("figures", {})
    figures[name] = entry
    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "figures": figures,
    }
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="截取第 7 章页面截图")
    parser.add_argument("--base-url", default="http://127.0.0.1:5173")
    parser.add_argument("--seeds", default=str(DEFAULT_SEEDS))
    parser.add_argument("--seed-id", default="S01")
    parser.add_argument("--episode-uri", default=None)
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "thesis" / "figures"))
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--height", type=int, default=1000)
    parser.add_argument("--scale", type=float, default=2.0)
    parser.add_argument("--only", nargs="*", choices=sorted(SCREENSHOTS), default=None)
    args = parser.parse_args(argv)

    episode_uri = args.episode_uri
    if episode_uri is None:
        seeds_path = Path(args.seeds)
        if not seeds_path.is_file():
            raise SystemExit(f"找不到种子文件：{seeds_path}；请用 --episode-uri 指定单集")
        episode_uri = read_seed_uri(seeds_path, args.seed_id)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.manifest) if args.manifest else out_dir / "figures_ch7.json"

    from playwright.sync_api import sync_playwright

    selected = args.only or list(SCREENSHOTS)
    results = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": args.width, "height": args.height},
            device_scale_factor=args.scale,
        )
        page = context.new_page()

        for key in selected:
            spec = dict(SCREENSHOTS[key])
            url = spec["url"] or f"/episodes/{episode_uri}"
            page.goto(args.base_url.rstrip("/") + url, wait_until="networkidle", timeout=60000)
            page.add_style_tag(content="::-webkit-scrollbar { display: none; } html { scrollbar-width: none; }")
            page.wait_for_timeout(900)
            page.get_by_text(spec["ready_text"], exact=False).first.wait_for(timeout=30000)
            page.wait_for_function(
                "([selector, minimum]) => document.querySelectorAll(selector).length >= minimum",
                arg=[spec["ready_selector"], spec["min_nodes"]],
                timeout=30000,
            )
            if page.locator(".notice.error").count():
                raise SystemExit(f"{key}: 页面出现错误横幅：{page.locator('.notice.error').inner_text()}")
            if spec["scroll_to"]:
                page.get_by_text(spec["scroll_to"], exact=True).first.scroll_into_view_if_needed()
                page.wait_for_timeout(500)

            target = out_dir / spec["file"]
            page.screenshot(path=str(target), full_page=False)
            width, height = png_size(target)
            entry = {
                "sha256": sha256(target),
                "kind": "screenshot",
                "width": width,
                "height": height,
                "url": args.base_url.rstrip("/") + url,
                "viewport": [args.width, args.height],
                "device_scale_factor": args.scale,
                "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "capture": "playwright chromium headless",
            }
            merge_manifest(manifest_path, target.name, entry)
            results.append((key, target, width, height))
            print(f"已截图 {key}: {target}（{width}×{height}）")

        browser.close()

    print(f"图清单 -> {manifest_path}")
    return 0 if results else 1


if __name__ == "__main__":
    raise SystemExit(main())
