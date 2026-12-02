"""收集第 7 章所需的现场测试证据，写入 thesis/ch7_evidence.json。

为什么要有这一步：第 7 章要引用 pytest 与集成 smoke 的通过项数。这些数字不能手抄，
而 build_ch7.py 又不应该依赖 MySQL 才能生成正文。因此让本脚本现场跑一遍测试，
把命令、退出码、耗时与解析后的数量写成 JSON；build/verify 读取这份证据。

用法（在 worktree 根目录）：
    MAIN=/Users/yzh/thesis/podcast_system
    $MAIN/.venv/bin/python scripts/collect_ch7_evidence.py \
        --artifacts-dir "$MAIN/artifacts" --env-file "$MAIN/.env"

说明：
- pytest 离线，不连 MySQL；smoke 只读真实 MySQL 与冻结 artifacts。
- 不写 artifacts/ 或 data/；只写 thesis/ch7_evidence.json。
- --skip-smoke / --skip-build 仅用于排错；缺项时 build_ch7.py 会拒绝生成正文。
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = PROJECT_ROOT / "tests"
STAGE5_TEST_FILES = (
    "test_api_stage5.py",
    "test_load_stage5.py",
    "test_queries_stage5.py",
    "test_similarity.py",
)
EXPECTED_PYTEST_PASSED = 165
EXPECTED_PYTEST_DEF_TESTS = 155
EXPECTED_PYTEST_FILES = 14
EXPECTED_STAGE5_COLLECTED = 68
EXPECTED_SMOKE_CHECKS = 71


def _tail(text: str, limit: int = 3000) -> str:
    text = text.strip()
    return text[-limit:] if len(text) > limit else text


def run_command(name: str, cmd: list[str], cwd: Path, timeout: float) -> dict:
    started = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        duration = time.perf_counter() - started
        return {
            "name": name,
            "command": " ".join(cmd),
            "returncode": proc.returncode,
            "duration_seconds": round(duration, 3),
            "stdout_tail": _tail(proc.stdout),
            "stderr_tail": _tail(proc.stderr),
            "_stdout_full": proc.stdout,
        }
    except subprocess.TimeoutExpired as exc:
        duration = time.perf_counter() - started
        stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        return {
            "name": name,
            "command": " ".join(cmd),
            "returncode": None,
            "duration_seconds": round(duration, 3),
            "stdout_tail": _tail(stdout),
            "stderr_tail": f"timeout after {timeout}s",
            "_stdout_full": stdout,
        }


def public_run(run: dict) -> dict:
    """去掉只用于解析的完整 stdout，避免 evidence 文件过大。"""
    return {key: value for key, value in run.items() if not key.startswith("_")}


def git_state() -> dict:
    def run(*args: str) -> str:
        try:
            proc = subprocess.run(
                ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=20
            )
            return proc.stdout.strip() if proc.returncode == 0 else ""
        except Exception:
            return ""

    return {
        "commit": run("rev-parse", "HEAD"),
        "short": run("rev-parse", "--short", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty_tracked": bool(run("status", "--porcelain", "--untracked-files=no")),
    }


def count_test_functions() -> dict:
    per_file: dict[str, int] = {}
    for pattern in ("tests/test_*.py", "tests/*_test.py"):
        for name in sorted(glob.glob(str(PROJECT_ROOT / pattern))):
            path = Path(name)
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
            except SyntaxError:
                continue
            per_file[path.name] = sum(
                1
                for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name.startswith("test_")
            )
    return {
        "files": len(per_file),
        "def_tests": sum(per_file.values()),
        "per_file": per_file,
        "stage5_def_tests": sum(per_file.get(name, 0) for name in STAGE5_TEST_FILES),
    }


def parse_pytest(output: str) -> dict:
    passed = re.search(r"(\d+) passed", output)
    failed = re.search(r"(\d+) failed", output)
    errors = re.search(r"(\d+) error", output)
    return {
        "passed": int(passed.group(1)) if passed else 0,
        "failed": int(failed.group(1)) if failed else 0,
        "errors": int(errors.group(1)) if errors else 0,
    }


def parse_collect(output: str) -> dict:
    node_ids = [
        line.strip()
        for line in output.splitlines()
        if "::" in line and not line.lstrip().startswith("=")
    ]
    files = sorted({line.split("::", 1)[0] for line in node_ids})
    stage5 = [line for line in node_ids if Path(line.split("::", 1)[0]).name in STAGE5_TEST_FILES]
    return {
        "collected": len(node_ids),
        "files": len(files),
        "stage5_collected": len(stage5),
    }


def parse_smoke(output: str) -> dict:
    match = re.search(r"检查项\s*(\d+)\s*个，失败\s*(\d+)\s*个", output)
    if not match:
        return {"checks": 0, "failed": None}
    return {"checks": int(match.group(1)), "failed": int(match.group(2))}


def load_load_report(path: Path | None) -> dict | None:
    if path is None or not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "run_id": data.get("run_id"),
        "stage1_run_id": data.get("stage1_run_id"),
        "elapsed_seconds": data.get("elapsed_seconds"),
        "episode_topics_mode": data.get("episode_topics_mode"),
        "post_counts": data.get("post_counts") or {},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="收集第 7 章测试证据")
    parser.add_argument("--python", default=sys.executable, help="用于运行 pytest/smoke 的 Python")
    parser.add_argument("--artifacts-dir", default=os.environ.get("PODCAST_ARTIFACTS_DIR", "artifacts"))
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--run-id", default="20261201-stage3-3809e04")
    parser.add_argument(
        "--load-report",
        default=str(PROJECT_ROOT / "data" / "processed" / "stage5_load_report.json"),
    )
    parser.add_argument("--out", default=str(PROJECT_ROOT / "thesis" / "ch7_evidence.json"))
    parser.add_argument("--skip-smoke", action="store_true", help="仅排错用；会缺少 smoke 证据")
    parser.add_argument("--skip-build", action="store_true", help="仅排错用；会缺少前端构建证据")
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args(argv)

    artifacts_dir = Path(args.artifacts_dir).expanduser().resolve()
    if not artifacts_dir.is_dir():
        raise SystemExit(f"找不到 artifacts 目录：{artifacts_dir}")

    evidence: dict = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(),
        "python": {
            "version": platform.python_version(),
            "executable": Path(args.python).name,
            "platform": platform.platform(),
        },
        "node_version": None,
        "run_id": args.run_id,
        "artifacts_dir": artifacts_dir.name,
        "commands": [],
        "pytest": {},
        "smoke": {"skipped": args.skip_smoke},
        "npm_build": {"skipped": args.skip_build},
        "load_report": load_load_report(Path(args.load_report)),
        "ok": False,
    }

    node = subprocess.run(["node", "--version"], capture_output=True, text=True)
    if node.returncode == 0:
        evidence["node_version"] = node.stdout.strip()

    # 1) pytest 实际运行
    pytest_cmd = [args.python, "-m", "pytest", "-q"]
    pytest_run = run_command("pytest", pytest_cmd, PROJECT_ROOT, args.timeout)
    evidence["commands"].append(public_run(pytest_run))
    pytest_parsed = parse_pytest(pytest_run["_stdout_full"])
    ast_counts = count_test_functions()

    # 2) pytest 收集信息（文件数与阶段 5 用例数）
    collect_run = run_command(
        "pytest-collect", [args.python, "-m", "pytest", "--collect-only", "-q"],
        PROJECT_ROOT, args.timeout,
    )
    evidence["commands"].append(public_run(collect_run))
    collect_parsed = parse_collect(collect_run["_stdout_full"])

    evidence["pytest"] = {
        "files": collect_parsed["files"] or ast_counts["files"],
        "def_tests": ast_counts["def_tests"],
        "collected": collect_parsed["collected"],
        "stage5_collected": collect_parsed["stage5_collected"],
        "stage5_def_tests": ast_counts["stage5_def_tests"],
        **pytest_parsed,
        "duration_seconds": pytest_run["duration_seconds"],
        "ok": (
            pytest_run["returncode"] == 0
            and pytest_parsed["passed"] == EXPECTED_PYTEST_PASSED
            and pytest_parsed["failed"] == 0
            and collect_parsed["collected"] == EXPECTED_PYTEST_PASSED
            and ast_counts["def_tests"] == EXPECTED_PYTEST_DEF_TESTS
            and ast_counts["files"] == EXPECTED_PYTEST_FILES
            and collect_parsed["stage5_collected"] == EXPECTED_STAGE5_COLLECTED
        ),
    }

    # 3) 集成 smoke
    if not args.skip_smoke:
        smoke_cmd = [
            args.python,
            "scripts/smoke_stage5.py",
            "--artifacts-dir",
            str(artifacts_dir),
            "--run-id",
            args.run_id,
        ]
        if args.env_file:
            smoke_cmd += ["--env-file", args.env_file]
        smoke_run = run_command("smoke", smoke_cmd, PROJECT_ROOT, args.timeout)
        evidence["commands"].append(public_run(smoke_run))
        smoke_parsed = parse_smoke(
            smoke_run["_stdout_full"] + "\n" + smoke_run.get("stderr_tail", "")
        )
        evidence["smoke"] = {
            "skipped": False,
            "checks": smoke_parsed["checks"],
            "failed": smoke_parsed["failed"],
            "duration_seconds": smoke_run["duration_seconds"],
            "returncode": smoke_run["returncode"],
            "ok": (
                smoke_run["returncode"] == 0
                and smoke_parsed["checks"] == EXPECTED_SMOKE_CHECKS
                and smoke_parsed["failed"] == 0
            ),
        }

    # 4) 前端生产构建
    if not args.skip_build:
        build_run = run_command("npm-build", ["npm", "run", "build"], PROJECT_ROOT / "frontend", args.timeout)
        evidence["commands"].append(public_run(build_run))
        evidence["npm_build"] = {
            "skipped": False,
            "ok": build_run["returncode"] == 0,
            "returncode": build_run["returncode"],
            "duration_seconds": build_run["duration_seconds"],
        }

    evidence["ok"] = bool(
        evidence["pytest"].get("ok")
        and evidence["smoke"].get("ok")
        and evidence["npm_build"].get("ok")
        and evidence["load_report"]
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"已写入 {out}")
    print(
        "pytest: "
        f"{evidence['pytest'].get('passed')} passed / "
        f"{evidence['pytest'].get('failed')} failed / "
        f"{evidence['pytest'].get('collected')} collected"
    )
    if args.skip_smoke:
        print("smoke: skipped")
    else:
        print(f"smoke: {evidence['smoke'].get('checks')} checks / {evidence['smoke'].get('failed')} failed")
    if args.skip_build:
        print("npm build: skipped")
    else:
        print(f"npm build: {'ok' if evidence['npm_build'].get('ok') else 'failed'}")
    print(f"load_report: {'ok' if evidence['load_report'] else 'missing'}")
    print(f"evidence ok: {evidence['ok']}")

    if not evidence["ok"]:
        print("证据不完整或测试未通过；build_ch7.py 将拒绝生成正文。", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
