"""阶段 3：构建并冻结建模语料，扫描 LDA/NMF 的主题数 K。

用法（项目根目录）：
    .venv/bin/python scripts/build_corpus.py --run-id 20261201-stage3-<hash> --skip-scan
    .venv/bin/python scripts/build_corpus.py --run-id 20261201-stage3-<hash> --scan-only
    .venv/bin/python scripts/build_corpus.py --run-id smoke-stage3 --limit 5000 --skip-scan

产物写入 ``artifacts/<run_id>/``：
    corpus/doc_ids.json, vocab.json, counts.npz, tfidf.npz, corpus.parquet, stats.json
    models/scan/<model>_k<K>_topics.csv, <model>_k<K>_representatives.csv
    models/scan/scan_config.json
    models/k_selection.csv
    protocol.sha256
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.podcast.config import (  # noqa: E402
    ARTIFACTS,
    DATA_PROCESSED,
    DOCS,
    EXPECTED_RECOMMENDABLE_DOCS,
    RANDOM_SEED,
    git_state,
    prepare_run_dir,
)
from src.podcast.text.checks import (  # noqa: E402
    assert_corpus_frame,
    assert_matrices,
    sha256_file,
    validate_corpus_stats,
)
from src.podcast.text.preprocess import (  # noqa: E402
    STOPWORDS_EXTRA,
    TOKEN_PATTERN,
    analyze_texts,
    get_stopwords,
)
from src.podcast.text.topics import (  # noqa: E402
    WEIGHT_SHARE_DEFINITION,
    build_dictionary,
    compute_coherence,
    fit_lda,
    fit_nmf,
    lda_document_vectors,
    nmf_document_vectors,
    top_documents,
    top_term_rows,
    top_topic_words,
    topic_diversity,
)
from src.podcast.text.vectorize import build_matrices, row_norms  # noqa: E402


def package_version(name: str) -> str:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:  # pragma: no cover
        return "unknown"


def parse_k_grid(raw: str) -> list[int]:
    return [int(x) for x in raw.replace(" ", "").split(",") if x]


def build_corpus_frame(
    parquet: Path,
    limit: int | None,
    *,
    expected_docs: int = EXPECTED_RECOMMENDABLE_DOCS,
) -> tuple[pd.DataFrame, dict]:
    """读取、筛选、校验并固定文档顺序；返回语料表与校验记录。"""
    if limit is not None and limit <= 0:
        raise SystemExit("--limit 必须是正整数；不做冒烟时请不要传 --limit")
    raw = pd.read_parquet(parquet)
    input_rows = int(len(raw))
    rec = raw[raw["is_recommendable"] == 1].copy()
    recommendable_rows = int(len(rec))
    # 校验在截断前、在完整的可推荐集合上做
    checks = assert_corpus_frame(rec, limit=None, expected_docs=expected_docs)
    # 固定文档顺序：按 episodeUri 字典序升序，保证跨机器可复现
    rec = rec.sort_values("episode_uri", kind="mergesort").reset_index(drop=True)
    if limit is not None:
        rec = rec.head(limit).reset_index(drop=True)
    rec.insert(0, "doc_id", np.arange(len(rec), dtype=np.int64))
    checks = assert_corpus_frame(rec, limit=limit, expected_docs=expected_docs)
    checks.update(
        {
            "input_rows": input_rows,
            "recommendable_rows": recommendable_rows,
        }
    )
    return rec, checks


def matrix_summary(matrix: sparse.spmatrix) -> dict:
    norms = row_norms(matrix)
    return {
        "shape": [int(matrix.shape[0]), int(matrix.shape[1])],
        "nnz": int(matrix.nnz),
        "dtype": str(matrix.dtype),
        "row_norm_min": float(norms.min()),
        "row_norm_max": float(norms.max()),
        "row_norm_mean": float(norms.mean()),
        "zero_rows": int((norms == 0).sum()),
    }


def write_scan_tables(
    model_name: str,
    k: int,
    topics_words: list[list[str]],
    weights: np.ndarray,
    components: np.ndarray,
    terms: np.ndarray,
    reps: list[list[tuple[int, float]]],
    df: pd.DataFrame,
    scan_dir: Path,
    n_top_words: int,
    n_top_docs: int,
) -> None:
    scan_dir.mkdir(parents=True, exist_ok=True)

    topic_rows = top_term_rows(model_name, k, components, terms, n_top_words)
    pd.DataFrame(topic_rows).to_csv(
        scan_dir / f"{model_name}_k{k}_topics.csv", index=False, encoding="utf-8-sig"
    )

    rep_rows = []
    for topic_id, docs in enumerate(reps):
        for rank, (doc_id, weight) in enumerate(docs[:n_top_docs], start=1):
            row = df.iloc[doc_id]
            rep_rows.append(
                {
                    "model": model_name,
                    "k": k,
                    "topic_id": topic_id,
                    "rank": rank,
                    "doc_id": int(doc_id),
                    "episode_uri": row["episode_uri"],
                    "episode_name": row["episode_name"],
                    "show_name": row["show_name"],
                    "weight": float(weight),
                    "top_terms": ", ".join(topics_words[topic_id][:8]),
                }
            )
    pd.DataFrame(rep_rows).to_csv(
        scan_dir / f"{model_name}_k{k}_representatives.csv",
        index=False,
        encoding="utf-8-sig",
    )


def scan_topics(
    args,
    df: pd.DataFrame,
    tokenized: list[list[str]],
    counts: sparse.csr_matrix,
    tfidf: sparse.csr_matrix,
    terms: np.ndarray,
    out_dir: Path,
) -> None:
    scan_dir = out_dir / "models" / "scan"
    scan_dir.mkdir(parents=True, exist_ok=True)
    (scan_dir / "scan_config.json").write_text(
        json.dumps(
            {
                "k_grid": list(args.k_grid),
                "coherence": args.coherence,
                "coherence_sample": args.coherence_sample,
                "n_top_words": args.n_top_words,
                "n_top_docs": args.n_top_docs,
                "lda_max_iter": args.lda_max_iter,
                "nmf_max_iter": args.nmf_max_iter,
                "random_seed": RANDOM_SEED,
                "dictionary_vocab_size": int(len(terms)),
                "weight_share_definition": WEIGHT_SHARE_DEFINITION,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 一致性只统计矩阵词表中的词项，与建模矩阵保持同一词表
    vocab_set = set(map(str, terms))
    filtered = [[w for w in doc if w in vocab_set] for doc in tokenized]
    coherence_texts = filtered
    if args.coherence_sample and args.coherence_sample < len(filtered):
        rng = np.random.default_rng(RANDOM_SEED)
        idx = np.sort(rng.choice(len(filtered), args.coherence_sample, replace=False))
        coherence_texts = [filtered[i] for i in idx]
    coherence_dictionary = build_dictionary(coherence_texts)

    rows: list[dict] = []
    for model_name in ("lda", "nmf"):
        for k in args.k_grid:
            t0 = time.time()
            if model_name == "lda":
                model = fit_lda(counts, k, RANDOM_SEED, max_iter=args.lda_max_iter)
                weights = lda_document_vectors(model, counts)
                perplexity = float(model.perplexity(counts))
                recon = np.nan
            else:
                model = fit_nmf(tfidf, k, RANDOM_SEED, max_iter=args.nmf_max_iter)
                weights = nmf_document_vectors(model, tfidf)
                perplexity = np.nan
                recon = float(model.reconstruction_err_)

            topics_words = top_topic_words(model.components_, terms, args.n_top_words)
            coherence_value = compute_coherence(
                topics_words,
                coherence_texts,
                coherence=args.coherence,
                dictionary=coherence_dictionary,
            )
            diversity = topic_diversity(topics_words, n_top=10)
            reps = top_documents(weights, n_top=args.n_top_docs)

            write_scan_tables(
                model_name,
                k,
                topics_words,
                weights,
                model.components_,
                terms,
                reps,
                df,
                scan_dir,
                args.n_top_words,
                args.n_top_docs,
            )

            row = {
                "model": model_name,
                "k": k,
                "coherence": coherence_value,
                "perplexity": perplexity,
                "reconstruction_error": recon,
                "topic_diversity": diversity,
                "fit_seconds": round(time.time() - t0, 2),
                "top_words": " | ".join(
                    f"T{i}: " + ", ".join(words[:8])
                    for i, words in enumerate(topics_words)
                ),
            }
            rows.append(row)
            pd.DataFrame(rows).to_csv(
                out_dir / "models" / "k_selection.csv",
                index=False,
                encoding="utf-8-sig",
            )
            print(
                f"[{model_name} K={k:>2}] coherence={coherence_value:.4f} "
                f"perplexity={perplexity:.2f} recon={recon:.4f} "
                f"diversity={diversity:.3f} ({row['fit_seconds']}s)"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, default=DATA_PROCESSED / "episodes_clean.parquet")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--limit", type=int, default=None, help="小样本冒烟时使用")
    parser.add_argument("--k-grid", default="5,10,15,20,25,30")
    parser.add_argument("--coherence", default="c_v", choices=["c_v", "c_npmi"])
    parser.add_argument(
        "--coherence-sample",
        type=int,
        default=0,
        help=">0 时对固定随机子样本计算一致性，0 表示全语料",
    )
    parser.add_argument("--n-top-words", type=int, default=15)
    parser.add_argument("--n-top-docs", type=int, default=3)
    parser.add_argument("--lda-max-iter", type=int, default=20)
    parser.add_argument("--nmf-max-iter", type=int, default=500)
    parser.add_argument("--skip-scan", action="store_true")
    parser.add_argument(
        "--scan-only",
        action="store_true",
        help="只读取已冻结的 corpus/ 做 K 扫描，不重建语料",
    )
    parser.add_argument("--force", action="store_true", help="允许覆盖已有产物")
    parser.add_argument("--allow-dirty", action="store_true", help="允许已跟踪文件有未提交修改")
    args = parser.parse_args()

    args.k_grid = parse_k_grid(args.k_grid)
    parquet = args.parquet.resolve()
    if not parquet.exists():
        parser.error(f"找不到 parquet：{parquet}")
    state = git_state()

    if args.scan_only:
        out_dir = ARTIFACTS / args.run_id
        corpus_dir = out_dir / "corpus"
        stats_path = corpus_dir / "stats.json"
        if not stats_path.exists():
            parser.error(f"找不到已冻结语料：{stats_path}")
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        validate_corpus_stats(
            stats,
            allow_partial=args.limit is not None,
            expected_run_id=args.run_id,
        )
        k_sel = out_dir / "models" / "k_selection.csv"
        if k_sel.exists() and not args.force:
            parser.error(f"{k_sel} 已存在；如需重扫请加 --force")

        df = pd.read_parquet(corpus_dir / "corpus.parquet")
        tokenized = [str(t).split() for t in df["tokens"]]
        counts = sparse.load_npz(corpus_dir / "counts.npz").tocsr()
        tfidf = sparse.load_npz(corpus_dir / "tfidf.npz").tocsr()
        vocab = json.loads((corpus_dir / "vocab.json").read_text(encoding="utf-8"))
        terms = np.asarray(
            [t for t, _ in sorted(vocab["vocabulary"].items(), key=lambda x: x[1])]
        )
        print(f"扫描模式：加载 {len(df):,} 文档 / 词表 {len(terms):,}")
        scan_topics(args, df, tokenized, counts, tfidf, terms, out_dir)
        print(f"K 扫描完成：{k_sel}")
        return

    if args.limit is None and state["dirty_tracked"] and not args.allow_dirty:
        parser.error(
            "全量运行要求工作区已跟踪文件无修改；请先提交，或显式加 --allow-dirty"
        )

    # 先读数据并校验，失败时不留下空 run 目录
    df, corpus_checks = build_corpus_frame(parquet, args.limit)
    partial = args.limit is not None
    print(
        f"文档数：{len(df):,}（partial={partial}；期望 {EXPECTED_RECOMMENDABLE_DOCS:,}）"
    )

    out_dir = prepare_run_dir(args.run_id, force=args.force)
    corpus_dir = out_dir / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    tokenized = analyze_texts(df["model_text"].tolist())
    preprocess_seconds = time.time() - t0
    n_kept = np.array([len(t) for t in tokenized], dtype=np.int64)
    empty_docs = int((n_kept == 0).sum())
    print(
        f"预处理完成：{preprocess_seconds:.1f}s；词项均值 {n_kept.mean():.1f}；"
        f"空文档 {empty_docs}"
    )

    matrices = build_matrices(tokenized)
    terms = matrices.terms
    print(
        f"词表 {len(terms):,}；counts nnz {matrices.counts.nnz:,}；"
        f"tfidf nnz {matrices.tfidf.nnz:,}"
    )
    matrix_checks = assert_matrices(matrices.counts, matrices.tfidf, terms, len(df))

    # ---- 冻结文件 ----
    doc_ids = df["episode_uri"].tolist()
    (corpus_dir / "doc_ids.json").write_text(
        json.dumps(doc_ids, ensure_ascii=False), encoding="utf-8"
    )

    vocab_payload = {
        "size": int(len(terms)),
        "token_pattern": TOKEN_PATTERN,
        "min_df": 2,
        "max_df": 0.5,
        "ngram_range": [1, 1],
        "vocabulary": {str(t): int(i) for i, t in enumerate(terms)},
    }
    (corpus_dir / "vocab.json").write_text(
        json.dumps(vocab_payload, ensure_ascii=False), encoding="utf-8"
    )

    sparse.save_npz(corpus_dir / "counts.npz", matrices.counts)
    sparse.save_npz(corpus_dir / "tfidf.npz", matrices.tfidf)

    frozen_df = df[
        [
            "doc_id",
            "episode_uri",
            "show_uri",
            "show_name",
            "episode_name",
            "model_text",
            "description_clean",
            "release_date",
            "duration_ms",
            "canonical_region",
            "first_seen",
            "last_seen",
            "n_chart_rows",
            "text_tokens",
        ]
    ].copy()
    frozen_df["n_tokens_kept"] = n_kept
    frozen_df["tokens"] = [" ".join(tokens) for tokens in tokenized]
    frozen_df.to_parquet(corpus_dir / "corpus.parquet", index=False)

    # 协议哈希：记录本次运行使用的协议版本
    protocol_path = DOCS / "实验协议.md"
    protocol_sha = sha256_file(protocol_path)
    (out_dir / "protocol.sha256").write_text(protocol_sha + "\n", encoding="utf-8")

    stats = {
        "schema_version": 2,
        "run_id": args.run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "partial": partial,
        "limit": args.limit,
        "expected_docs": int(EXPECTED_RECOMMENDABLE_DOCS),
        "actual_docs": int(len(df)),
        "n_docs": int(len(df)),
        "input": {
            "input_rows": int(corpus_checks["input_rows"]),
            "recommendable_rows": int(corpus_checks["recommendable_rows"]),
        },
        "source_parquet": str(parquet),
        "git": state,
        "flags": {
            "force": bool(args.force),
            "allow_dirty": bool(args.allow_dirty),
            "skip_scan": bool(args.skip_scan),
            "scan_only": False,
        },
        "preprocessing": {
            "pipeline": [
                "regex_tokenize_original_case",
                "nltk_pos_tag_original_case",
                "lowercase",
                "stopword_filter",
                "wordnet_lemmatize_pos_mapped",
            ],
            "lowercase": True,
            "stopword_source": "nltk.corpus.stopwords.words('english')",
            "stopwords_extra": sorted(STOPWORDS_EXTRA),
            "stopword_count": int(len(get_stopwords())),
            "lemmatizer": "nltk.stem.WordNetLemmatizer",
            "lemmatizer_mode": "pos_aware",
            "non_wordnet_pos": "keep_lowercase_surface",
            "short_lemma_rule": "len(lemma) >= 2 else lowercase_surface",
            "token_pattern": TOKEN_PATTERN,
            "empty_docs": empty_docs,
        },
        "vocabulary": {
            "size": int(len(terms)),
            "min_df": 2,
            "max_df": 0.5,
            "ngram_range": [1, 1],
        },
        "matrices": {
            "counts": matrix_summary(matrices.counts),
            "tfidf": matrix_summary(matrices.tfidf),
        },
        "checks": {"corpus": corpus_checks, "matrices": matrix_checks},
        "token_stats": {
            "total_tokens": int(n_kept.sum()),
            "mean": float(n_kept.mean()),
            "median": float(np.median(n_kept)),
            "min": int(n_kept.min()),
            "max": int(n_kept.max()),
            "p10": float(np.percentile(n_kept, 10)),
            "p90": float(np.percentile(n_kept, 90)),
        },
        "timing_seconds": {"preprocess": round(preprocess_seconds, 2)},
        "versions": {
            "python": sys.version.split()[0],
            "scikit-learn": package_version("scikit-learn"),
            "scipy": package_version("scipy"),
            "numpy": package_version("numpy"),
            "pandas": package_version("pandas"),
            "gensim": package_version("gensim"),
            "nltk": package_version("nltk"),
        },
        "hashes": {
            "corpus_parquet": sha256_file(corpus_dir / "corpus.parquet"),
            "doc_ids_json": sha256_file(corpus_dir / "doc_ids.json"),
            "vocab_json": sha256_file(corpus_dir / "vocab.json"),
            "counts_npz": sha256_file(corpus_dir / "counts.npz"),
            "tfidf_npz": sha256_file(corpus_dir / "tfidf.npz"),
            "protocol_sha256": protocol_sha,
        },
        "frozen": not partial,
    }
    (corpus_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"语料已写入：{corpus_dir}")
    if not partial:
        print(f"corpus.parquet SHA-256 = {stats['hashes']['corpus_parquet']}")

    if not args.skip_scan:
        scan_topics(args, df, tokenized, matrices.counts, matrices.tfidf, terms, out_dir)
        print(f"K 扫描完成：{out_dir / 'models' / 'k_selection.csv'}")


if __name__ == "__main__":
    main()
