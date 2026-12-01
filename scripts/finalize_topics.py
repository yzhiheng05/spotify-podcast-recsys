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

from src.podcast.config import RANDOM_SEED, run_dir  # noqa: E402
from src.podcast.text.topics import (  # noqa: E402
    fit_lda,
    fit_nmf,
    lda_document_vectors,
    nmf_document_vectors,
    top_documents,
    top_topic_words,
)


def load_terms(vocab_path: Path) -> np.ndarray:
    payload = json.loads(vocab_path.read_text(encoding="utf-8"))
    vocab = payload["vocabulary"]
    return np.asarray([t for t, _ in sorted(vocab.items(), key=lambda x: x[1])])


def long_topic_terms(
    model_name: str, k: int, components: np.ndarray, terms: np.ndarray, n_top: int
) -> pd.DataFrame:
    rows = []
    for topic_id in range(components.shape[0]):
        row = np.asarray(components[topic_id], dtype=np.float64)
        order = np.argsort(-row)[:n_top]
        total = float(row.sum()) or 1.0
        for rank, idx in enumerate(order, start=1):
            rows.append(
                {
                    "model": model_name,
                    "k": k,
                    "topic_id": topic_id,
                    "rank": rank,
                    "term": str(terms[idx]),
                    "weight": float(row[idx]),
                    "weight_share": float(row[idx]) / total,
                }
            )
    return pd.DataFrame(rows)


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
    args = parser.parse_args()

    out_dir = run_dir(args.run_id)
    corpus_dir = out_dir / "corpus"
    model_dir = out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    protocol_sha = (out_dir / "protocol.sha256").read_text(encoding="utf-8").strip()

    df = pd.read_parquet(corpus_dir / "corpus.parquet")
    counts = sparse.load_npz(corpus_dir / "counts.npz").tocsr()
    tfidf = sparse.load_npz(corpus_dir / "tfidf.npz").tocsr()
    terms = load_terms(corpus_dir / "vocab.json")
    if counts.shape[0] != len(df) or tfidf.shape[0] != len(df):
        raise RuntimeError("语料行数与矩阵行数不一致")

    print(f"训练最终 LDA：K={args.lda_k}")
    lda = fit_lda(counts, args.lda_k, RANDOM_SEED, max_iter=args.lda_max_iter)
    theta = lda_document_vectors(lda, counts)

    print(f"训练最终 NMF：K={args.nmf_k}")
    nmf = fit_nmf(tfidf, args.nmf_k, RANDOM_SEED, max_iter=args.nmf_max_iter)
    w_mat = nmf_document_vectors(nmf, tfidf)
    h_mat = np.asarray(nmf.components_, dtype=np.float64)

    lda_words = top_topic_words(lda.components_, terms, args.n_top_words)
    nmf_words = top_topic_words(h_mat, terms, args.n_top_words)
    lda_reps = top_documents(theta, n_top=args.n_top_docs)
    nmf_reps = top_documents(w_mat, n_top=args.n_top_docs)

    joblib.dump(lda, model_dir / "lda.pkl", compress=3)
    joblib.dump(nmf, model_dir / "nmf.pkl", compress=3)
    np.save(model_dir / "lda_theta.npy", theta.astype(np.float32))
    np.save(model_dir / "nmf_W.npy", w_mat.astype(np.float32))
    np.save(model_dir / "nmf_H.npy", h_mat.astype(np.float32))
    np.savez_compressed(
        model_dir / "episode_topics.npz",
        lda_theta=theta.astype(np.float32),
        nmf_W=w_mat.astype(np.float32),
        doc_ids=np.asarray(df["episode_uri"].tolist(), dtype=object),
    )

    topic_terms = pd.concat(
        [
            long_topic_terms("lda", args.lda_k, lda.components_, terms, args.n_top_words),
            long_topic_terms("nmf", args.nmf_k, h_mat, terms, args.n_top_words),
        ],
        ignore_index=True,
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

    verification = {
        "n_docs": int(len(df)),
        "lda_k": args.lda_k,
        "nmf_k": args.nmf_k,
        "lda": {
            "theta_shape": list(theta.shape),
            "row_sum_max_abs_error": float(np.abs(theta.sum(axis=1) - 1).max()),
            "min_value": float(theta.min()),
            "nonnegative": bool((theta >= 0).all()),
        },
        "nmf": {
            "W_shape": list(w_mat.shape),
            "H_shape": list(h_mat.shape),
            "row_sum_max_abs_error": float(np.abs(w_mat.sum(axis=1) - 1).max()),
            "W_min": float(w_mat.min()),
            "H_min": float(h_mat.min()),
            "nonnegative": bool((w_mat >= 0).all() and (h_mat >= 0).all()),
            "reconstruction_err": float(nmf.reconstruction_err_),
            "n_iter": int(nmf.n_iter_),
        },
        "topic_terms_rows": int(len(topic_terms)),
        "protocol_sha256": protocol_sha,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    (model_dir / "verification.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    selection = {
        "run_id": args.run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "random_state": RANDOM_SEED,
        "criteria": {
            "lda": "困惑度 + c_v 一致性 + 代表单集可解释性；不以困惑度单独定 K",
            "nmf": "重构误差 + c_v 一致性 + 代表单集可解释性",
            "no_cross_model_loss_comparison": True,
        },
        "lda": {
            "k": args.lda_k,
            "scan_metrics": scan_metric(out_dir, "lda", args.lda_k),
            "rationale": args.lda_note,
        },
        "nmf": {
            "k": args.nmf_k,
            "scan_metrics": scan_metric(out_dir, "nmf", args.nmf_k),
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
