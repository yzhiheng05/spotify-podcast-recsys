"""阶段 4 候选池：三表示非零范数交集与语料对齐校验。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from ..text.checks import sha256_file
from ..text.vectorize import row_norms

CANDIDATE_RULE = "intersection of documents with nonzero norm in TF-IDF, LDA theta and NMF W"


def candidate_mask(
    tfidf: sparse.spmatrix,
    theta: np.ndarray,
    w: np.ndarray,
) -> np.ndarray:
    """返回三表示行范数均非零的布尔掩码；形状不一致直接报错。"""
    n_docs = tfidf.shape[0]
    theta = np.asarray(theta)
    w = np.asarray(w)
    if theta.shape[0] != n_docs or w.shape[0] != n_docs:
        raise RuntimeError(
            f"表示行数不一致：tfidf={n_docs}, theta={theta.shape[0]}, W={w.shape[0]}"
        )
    tfidf_nonzero = row_norms(tfidf) > 0
    theta_nonzero = np.abs(theta).sum(axis=1) > 0
    w_nonzero = np.abs(w).sum(axis=1) > 0
    return tfidf_nonzero & theta_nonzero & w_nonzero


def build_candidate_pool(
    *,
    frame: pd.DataFrame,
    doc_ids: list[str],
    tfidf: sparse.spmatrix,
    theta: np.ndarray,
    w: np.ndarray,
) -> dict:
    """计算候选池并返回可写入 ``candidates.json`` 的字典。

    不硬编码池大小：全量语料下预期恰好等于 ``len(doc_ids)``，但若出现零行，
    这里如实报告 ``excluded`` 计数，由调用方决定是否继续。
    """
    if len(doc_ids) != len(frame):
        raise RuntimeError(f"doc_ids 数 {len(doc_ids)} 与语料行数 {len(frame)} 不一致")
    if frame["episode_uri"].tolist() != list(doc_ids):
        raise RuntimeError("corpus.parquet 的 episode_uri 顺序与 doc_ids.json 不一致")

    mask = candidate_mask(tfidf, theta, w)
    tfidf_nonzero = row_norms(tfidf) > 0
    theta_nonzero = np.abs(np.asarray(theta)).sum(axis=1) > 0
    w_nonzero = np.abs(np.asarray(w)).sum(axis=1) > 0

    n_docs = len(doc_ids)
    n_pool = int(mask.sum())
    return {
        "rule": CANDIDATE_RULE,
        "n_docs": n_docs,
        "n_pool": n_pool,
        "excluded": n_docs - n_pool,
        "fully_covers_corpus": bool(n_pool == n_docs),
        "zero_rows": {
            "tfidf": int((~tfidf_nonzero).sum()),
            "lda_theta": int((~theta_nonzero).sum()),
            "nmf_W": int((~w_nonzero).sum()),
        },
        "candidate_order": "corpus/doc_ids.json",
        "eligible_doc_ids_sha256": _hash_uris([u for u, keep in zip(doc_ids, mask) if keep]),
    }


def _hash_uris(uris: list[str]) -> str:
    import hashlib

    digest = hashlib.sha256()
    for uri in uris:
        digest.update(uri.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def verify_frozen_inputs(run_dir, protocol_path) -> dict:
    """校验协议与语料哈希未变；返回可写入 freeze.json 的哈希字典。"""
    import json
    from pathlib import Path

    run_dir = Path(run_dir)
    protocol_sha_recorded = (run_dir / "protocol.sha256").read_text(encoding="utf-8").strip()
    protocol_sha_now = sha256_file(protocol_path)
    if protocol_sha_now != protocol_sha_recorded:
        raise SystemExit(
            f"实验协议已变更：记录 {protocol_sha_recorded}，当前 {protocol_sha_now}；"
            "阶段 4 不允许改动协议，请新建 run_id"
        )

    stats = json.loads((run_dir / "corpus" / "stats.json").read_text(encoding="utf-8"))
    corpus_sha_now = sha256_file(run_dir / "corpus" / "corpus.parquet")
    if corpus_sha_now != stats["hashes"]["corpus_parquet"]:
        raise SystemExit("corpus.parquet 的 SHA-256 与 stats.json 记录不一致")

    return {
        "protocol_sha256": protocol_sha_now,
        "corpus_parquet_sha256": corpus_sha_now,
        "doc_ids_json_sha256": sha256_file(run_dir / "corpus" / "doc_ids.json"),
        "tfidf_npz_sha256": sha256_file(run_dir / "corpus" / "tfidf.npz"),
        "lda_theta_npy_sha256": sha256_file(run_dir / "models" / "lda_theta.npy"),
        "nmf_W_npy_sha256": sha256_file(run_dir / "models" / "nmf_W.npy"),
    }
