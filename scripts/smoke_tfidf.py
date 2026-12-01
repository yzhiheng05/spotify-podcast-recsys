"""最小竖切：清洗语料 → TF-IDF → 余弦 → Top10。

用法：
    .venv/bin/python scripts/smoke_tfidf.py --limit 2000
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.podcast.config import DATA_PROCESSED, new_run_id, run_dir  # noqa: E402


def pick_seed(df: pd.DataFrame) -> int:
    """优先选一个有足够文本、且节目知名的单集，便于人工检查。"""
    candidates = df.index[df["text_tokens"] >= 50].tolist()
    if not candidates:
        return 0
    for name in ("The Daily", "The Joe Rogan Experience", "The Rest Is History"):
        hits = df.index[df["show_name"].fillna("").str.contains(name, case=False)].tolist()
        for idx in hits:
            if idx in candidates:
                return int(idx)
    return int(candidates[0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, default=DATA_PROCESSED / "episodes_clean.parquet")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    df = pd.read_parquet(args.parquet)
    df = df[df["is_recommendable"] == 1].reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit).reset_index(drop=True)
    if len(df) < 20:
        raise SystemExit(f"可推荐单集太少：{len(df)}")

    vectorizer = TfidfVectorizer(
        stop_words="english",
        min_df=2,
        max_df=0.5,
        sublinear_tf=True,
        norm="l2",
        ngram_range=(1, 1),
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]+\b",
    )
    matrix = vectorizer.fit_transform(df["model_text"])
    seed_idx = pick_seed(df)
    sims = cosine_similarity(matrix[seed_idx], matrix).ravel()

    seed_show = df.iloc[seed_idx]["show_uri"]
    order = np.argsort(-sims)
    picked = [
        int(i)
        for i in order
        if int(i) != seed_idx and df.iloc[int(i)]["show_uri"] != seed_show
    ][: args.top_k]

    terms = vectorizer.get_feature_names_out()
    seed_row = matrix[seed_idx].toarray().ravel()

    results = []
    for rank, idx in enumerate(picked, start=1):
        row = matrix[idx].toarray().ravel()
        shared_idx = np.flatnonzero((seed_row > 0) & (row > 0))
        shared = sorted(
            ((float(seed_row[j] * row[j]), str(terms[j])) for j in shared_idx),
            reverse=True,
        )[:8]
        results.append(
            {
                "rank": rank,
                "episode_uri": df.iloc[idx]["episode_uri"],
                "title": df.iloc[idx]["episode_name"],
                "show": df.iloc[idx]["show_name"],
                "score": round(float(sims[idx]), 4),
                "shared_terms": [t for _, t in shared],
            }
        )

    run_id = args.run_id or new_run_id()
    out_dir = run_dir(run_id) / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "corpus_size": int(len(df)),
        "vocab_size": int(len(terms)),
        "seed": {
            "episode_uri": df.iloc[seed_idx]["episode_uri"],
            "title": df.iloc[seed_idx]["episode_name"],
            "show": df.iloc[seed_idx]["show_name"],
            "tokens": int(df.iloc[seed_idx]["text_tokens"]),
        },
        "results": results,
    }
    (out_dir / "top10.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"语料 {len(df):,} 集 / 词表 {len(terms):,}")
    print(f"种子：{payload['seed']['title']}（{payload['seed']['show']}）")
    print("-" * 80)
    for r in results:
        print(f"{r['rank']:>2}. {r['score']:.4f}  {r['title'][:60]}")
        print(f"    {r['show']} | 共同词：{', '.join(r['shared_terms'][:6])}")
    print(f"\nJSON: {out_dir / 'top10.json'}")


if __name__ == "__main__":
    main()
