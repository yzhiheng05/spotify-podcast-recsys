"""阶段 3：按选定的 K 训练最终 LDA/NMF，导出主题词表、文档主题向量与模型。

用法（项目根目录）：
    .venv/bin/python scripts/finalize_topics.py --run-id <run_id> \
        --lda-k 15 --nmf-k 15 --lda-note "..." --nmf-note "..."

依赖 ``build_corpus.py`` 已生成的 ``corpus/`` 与 ``models/k_selection.csv``。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.podcast.config import (  # noqa: E402
    ARTIFACTS,
    DOCS,
    EXPECTED_RECOMMENDABLE_DOCS,
    RANDOM_SEED,
    git_state,
)
from src.podcast.text.checks import (  # noqa: E402
    assert_matrices,
    isclose_metric,
    sha256_file,
    validate_corpus_stats,
    verify_lda,
    verify_nmf,
)
from src.podcast.text.topics import (  # noqa: E402
    WEIGHT_SHARE_DEFINITION,
    fit_lda,
    fit_nmf,
    lda_document_vectors,
    nmf_document_vectors,
    save_episode_topics,
    top_documents,
    top_term_rows,
    top_topic_words,
)


def load_terms(vocab_path: Path) -> np.ndarray:
    payload = json.loads(vocab_path.read_text(encoding="utf-8"))
    vocab = payload["vocabulary"]
    return np.asarray([t for t, _ in sorted(vocab.items(), key=lambda x: x[1])])


def topic_summary(
    model_name: str,
    k: int,
    weights: np.ndarray,
    topics_words: list[list[str]],
    reps: list[list[tuple[int, float]]],
    df: pd.DataFrame,
) -> pd.DataFrame:
    dominant = np.argmax(weights, axis=1)
    rows = []
    for topic_id in range(k):
        top_titles = [df.iloc[doc_id]["episode_name"] for doc_id, _ in reps[topic_id][:3]]
        rows.append(
            {
                "model": model_name,
                "k": k,
                "topic_id": topic_id,
                "doc_share": float((dominant == topic_id).mean()),
                "mean_weight": float(weights[:, topic_id].mean()),
                "top_terms": ", ".join(topics_words[topic_id][:10]),
                "top_episode_1": top_titles[0] if len(top_titles) > 0 else "",
                "top_episode_2": top_titles[1] if len(top_titles) > 1 else "",
                "top_episode_3": top_titles[2] if len(top_titles) > 2 else "",
            }
        )
    return pd.DataFrame(rows)


def scan_metric(run_path: Path, model_name: str, k: int) -> dict:
    path = run_path / "models" / "k_selection.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    hit = df[(df["model"] == model_name) & (df["k"] == k)]
    return {} if hit.empty else hit.iloc[0].to_dict()


FINALIZE_OUTPUTS = (
    "verification.json",
    "selection.json",
    "topic_terms.csv",
    "topic_summary.csv",
    "topic_representatives.csv",
    "episode_topics.npy",
    "episode_topics.npz",
    "episode_topics_columns.json",
    "lda.pkl",
    "nmf.pkl",
    "lda_theta.npy",
    "nmf_W.npy",
    "nmf_H.npy",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--lda-k", type=int, required=True)
    parser.add_argument("--nmf-k", type=int, required=True)
    parser.add_argument("--n-top-words", type=int, default=20)
    parser.add_argument("--n-top-docs", type=int, default=3)
    parser.add_argument("--lda-max-iter", type=int, default=20)
    parser.add_argument("--nmf-max-iter", type=int, default=500)
    parser.add_argument("--lda-note", default="")
    parser.add_argument("--nmf-note", default="")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    out_dir = ARTIFACTS / args.run_id
    corpus_dir = out_dir / "corpus"
    model_dir = out_dir / "models"
    stats_path = corpus_dir / "stats.json"
    if not stats_path.exists() or not (corpus_dir / "corpus.parquet").exists():
        raise SystemExit(f"找不到已冻结语料：{corpus_dir}")

    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    stats_checks = validate_corpus_stats(
        stats,
        allow_partial=args.allow_partial,
        expected_docs=EXPECTED_RECOMMENDABLE_DOCS,
        expected_run_id=args.run_id,
    )

    state = git_state()
    if state["dirty_tracked"] and not args.allow_dirty:
        raise SystemExit("工作区存在未提交修改；请先提交，或显式加 --allow-dirty")

    if not args.force:
        existing = [name for name in FINALIZE_OUTPUTS if (model_dir / name).exists()]
        if existing:
            raise SystemExit(
                f"finalize 产物已存在：{', '.join(existing)}；如需覆盖请加 --force"
            )

    # ---- 冻结完整性校验 ----
    protocol_sha = (out_dir / "protocol.sha256").read_text(encoding="utf-8").strip()
    current_protocol_sha = sha256_file(DOCS / "实验协议.md")
    if current_protocol_sha != protocol_sha:
        raise SystemExit(
            f"实验协议已变更：运行记录 {protocol_sha}，当前 {current_protocol_sha}；"
            "冻结后不应改动协议，请新建 run_id"
        )

    df = pd.read_parquet(corpus_dir / "corpus.parquet")
    counts = sparse.load_npz(corpus_dir / "counts.npz").tocsr()
    tfidf = sparse.load_npz(corpus_dir / "tfidf.npz").tocsr()
    terms = load_terms(corpus_dir / "vocab.json")
    doc_ids = json.loads((corpus_dir / "doc_ids.json").read_text(encoding="utf-8"))

    corpus_sha_now = sha256_file(corpus_dir / "corpus.parquet")
    if corpus_sha_now != stats["hashes"]["corpus_parquet"]:
        raise SystemExit("corpus.parquet 的 SHA-256 与 stats.json 记录不一致")
    if len(df) != stats["n_docs"] or len(doc_ids) != len(df):
        raise SystemExit("语料行数与 stats.json / doc_ids.json 不一致")
    if df["episode_uri"].tolist() != doc_ids:
        raise SystemExit("corpus.parquet 的 episode_uri 顺序与 doc_ids.json 不一致")
    if not args.allow_partial and len(df) != EXPECTED_RECOMMENDABLE_DOCS:
        raise SystemExit(
            f"语料文档数 {len(df):,} 与全量 {EXPECTED_RECOMMENDABLE_DOCS:,} 不符"
        )
    matrix_checks = assert_matrices(counts, tfidf, terms, len(df))

    scan_lda = scan_metric(out_dir, "lda", args.lda_k)
    scan_nmf = scan_metric(out_dir, "nmf", args.nmf_k)
    if not scan_lda or not scan_nmf:
        raise SystemExit("所选 K 未出现在 k_selection.csv；K 必须先经过扫描")

    model_dir.mkdir(parents=True, exist_ok=True)

    print(f"训练最终 LDA：K={args.lda_k}")
    lda = fit_lda(counts, args.lda_k, RANDOM_SEED, max_iter=args.lda_max_iter)
    theta = lda_document_vectors(lda, counts)
    lda_verify = verify_lda(theta, args.lda_k, len(df))
    perplexity = float(lda.perplexity(counts))
    if not isclose_metric(perplexity, scan_lda.get("perplexity")):
        raise SystemExit(
            f"最终 LDA 困惑度 {perplexity:.6f} 与扫描值 {scan_lda.get('perplexity')} 不一致；"
            "请排查确定性后重跑，不要用 --force 越过"
        )

    print(f"训练最终 NMF：K={args.nmf_k}")
    nmf = fit_nmf(tfidf, args.nmf_k, RANDOM_SEED, max_iter=args.nmf_max_iter)
    w_mat = nmf_document_vectors(nmf, tfidf)
    h_mat = np.asarray(nmf.components_, dtype=np.float64)
    nmf_verify = verify_nmf(w_mat, h_mat, args.nmf_k, len(df), len(terms))
    if not isclose_metric(nmf.reconstruction_err_, scan_nmf.get("reconstruction_error")):
        raise SystemExit(
            f"最终 NMF 重构误差 {nmf.reconstruction_err_:.6f} 与扫描值 "
            f"{scan_nmf.get('reconstruction_error')} 不一致；请排查确定性后重跑"
        )

    lda_words = top_topic_words(lda.components_, terms, args.n_top_words)
    nmf_words = top_topic_words(h_mat, terms, args.n_top_words)
    lda_reps = top_documents(theta, n_top=args.n_top_docs)
    nmf_reps = top_documents(w_mat, n_top=args.n_top_docs)

    joblib.dump(lda, model_dir / "lda.pkl", compress=3)
    joblib.dump(nmf, model_dir / "nmf.pkl", compress=3)
    np.save(model_dir / "lda_theta.npy", theta.astype(np.float32))
    np.save(model_dir / "nmf_W.npy", w_mat.astype(np.float32))
    np.save(model_dir / "nmf_H.npy", h_mat.astype(np.float32))
    episode_columns = save_episode_topics(
        model_dir, theta, w_mat, doc_ids, args.lda_k, args.nmf_k
    )

    topic_terms = pd.DataFrame(
        top_term_rows("lda", args.lda_k, lda.components_, terms, args.n_top_words)
        + top_term_rows("nmf", args.nmf_k, h_mat, terms, args.n_top_words)
    )
    topic_terms.to_csv(model_dir / "topic_terms.csv", index=False, encoding="utf-8-sig")

    summaries = pd.concat(
        [
            topic_summary("lda", args.lda_k, theta, lda_words, lda_reps, df),
            topic_summary("nmf", args.nmf_k, w_mat, nmf_words, nmf_reps, df),
        ],
        ignore_index=True,
    )
    summaries.to_csv(model_dir / "topic_summary.csv", index=False, encoding="utf-8-sig")

    # 代表性单集明细
    rep_rows = []
    for model_name, reps in (("lda", lda_reps), ("nmf", nmf_reps)):
        for topic_id, docs in enumerate(reps):
            for rank, (doc_id, weight) in enumerate(docs, start=1):
                row = df.iloc[doc_id]
                rep_rows.append(
                    {
                        "model": model_name,
                        "topic_id": topic_id,
                        "rank": rank,
                        "doc_id": int(doc_id),
                        "episode_uri": row["episode_uri"],
                        "episode_name": row["episode_name"],
                        "show_name": row["show_name"],
                        "weight": float(weight),
                    }
                )
    pd.DataFrame(rep_rows).to_csv(
        model_dir / "topic_representatives.csv", index=False, encoding="utf-8-sig"
    )

    npz = np.load(model_dir / "episode_topics.npz", allow_pickle=False)
    doc_share_sums = summaries.groupby("model")["doc_share"].sum().to_dict()
    verification = {
        "schema_version": 2,
        "run_id": args.run_id,
        "n_docs": int(len(df)),
        "expected_docs": int(EXPECTED_RECOMMENDABLE_DOCS),
        "stats_partial": stats_checks["partial"],
        "allow_partial": bool(args.allow_partial),
        "corpus": {
            "stats_run_id_matches": stats_checks["run_id_matches"],
            "corpus_parquet_sha256_matches_stats": True,
            "doc_ids_count": int(len(doc_ids)),
            "doc_ids_match_parquet": True,
            "vocab_size": int(len(terms)),
            "matrix_columns_match_vocab": True,
            "tfidf_row_norm_max_abs_error": matrix_checks["tfidf_row_norm_max_abs_error"],
            "tfidf_zero_rows": matrix_checks["tfidf_zero_rows"],
            "counts_nonnegative": matrix_checks["counts_nonnegative"],
        },
        "lda": {
            **lda_verify,
            "perplexity": perplexity,
            "perplexity_matches_scan": True,
        },
        "nmf": {
            **nmf_verify,
            "reconstruction_err": float(nmf.reconstruction_err_),
            "reconstruction_err_matches_scan": True,
            "reconstruction_error_definition": (
                "sklearn NMF.reconstruction_err_ from fit() on the full TF-IDF matrix; "
                "exported document vectors use model.transform(tfidf) then L1 normalization"
            ),
            "document_vector_source": "model.transform(tfidf); l1_normalize",
            "n_iter": int(nmf.n_iter_),
        },
        "artifacts": {
            "episode_topics_npy_shape": [int(x) for x in np.load(model_dir / "episode_topics.npy").shape],
            "episode_topics_columns": episode_columns,
            "npz_loadable_without_pickle": True,
            "npz_doc_ids_count": int(npz["doc_ids"].shape[0]),
            "topic_terms_rows": int(len(topic_terms)),
            "doc_share_sums": {k: float(v) for k, v in doc_share_sums.items()},
        },
        "weight_share_definition": WEIGHT_SHARE_DEFINITION,
        "protocol_sha256": protocol_sha,
        "git": state,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    (model_dir / "verification.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    selection = {
        "run_id": args.run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "random_state": RANDOM_SEED,
        "corpus": {"run_id": stats["run_id"], "n_docs": int(stats["n_docs"])},
        "git": state,
        "weight_share_definition": WEIGHT_SHARE_DEFINITION,
        "reconstruction_error_definition": verification["nmf"]["reconstruction_error_definition"],
        "criteria": {
            "lda": "困惑度 + c_v 一致性 + 代表单集可解释性；不以困惑度单独定 K",
            "nmf": "重构误差 + c_v 一致性 + 代表单集可解释性",
            "no_cross_model_loss_comparison": True,
        },
        "lda": {
            "k": args.lda_k,
            "scan_metrics": scan_lda,
            "rationale": args.lda_note,
        },
        "nmf": {
            "k": args.nmf_k,
            "scan_metrics": scan_nmf,
            "rationale": args.nmf_note,
        },
    }
    (model_dir / "selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("校验：", json.dumps(verification, ensure_ascii=False))
    print(f"模型与主题产物：{model_dir}")


if __name__ == "__main__":
    main()
