"""下载阶段 3 预处理所需的一次性 NLTK 数据。

用法（项目根目录）：
    .venv/bin/python scripts/setup_nltk.py
"""

from __future__ import annotations

import sys

import nltk

PACKAGES = [
    "stopwords",
    "wordnet",
    "omw-1.4",
    "averaged_perceptron_tagger_eng",
]


def main() -> int:
    for package in PACKAGES:
        if not nltk.download(package, quiet=False):
            print(f"NLTK 数据下载失败：{package}", file=sys.stderr)
            return 1
    print("NLTK 数据目录：", nltk.data.path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
