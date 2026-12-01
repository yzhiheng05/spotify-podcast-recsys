"""阶段 4 候选池测试：三表示非零交集与对齐断言。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src.podcast.recommend.pool import build_candidate_pool, candidate_mask


def _sparse(rows: list[list[float]]) -> sparse.csr_matrix:
    return sparse.csr_matrix(np.asarray(rows, dtype=np.float64))


def test_candidate_mask_requires_all_three_representations():
    # 行 0 三表示都非零；行 1 LDA 全零；行 2 NMF 全零；行 3 TF-IDF 全零
    tfidf = _sparse([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    theta = np.asarray([[0.5, 0.5], [0.0, 0.0], [0.4, 0.6], [0.3, 0.7]])
    w = np.asarray([[0.3, 0.7], [0.6, 0.4], [0.0, 0.0], [0.2, 0.8]])
    mask = candidate_mask(tfidf, theta, w)
    assert mask.tolist() == [True, False, False, False]


def test_candidate_mask_all_rows_kept_when_no_zero_rows():
    tfidf = _sparse([[1.0, 0.0], [0.0, 1.0]])
    theta = np.asarray([[1.0, 0.0], [0.0, 1.0]])
    w = np.asarray([[1.0, 0.0], [0.0, 1.0]])
    assert candidate_mask(tfidf, theta, w).tolist() == [True, True]


def test_candidate_mask_rejects_shape_mismatch():
    tfidf = _sparse([[1.0, 0.0], [1.0, 0.0]])
    theta = np.asarray([[1.0], [1.0], [1.0]])
    w = np.asarray([[1.0], [1.0]])
    with pytest.raises(RuntimeError):
        candidate_mask(tfidf, theta, w)


def _stage3_like(tmp_path, n_docs: int = 4):
    """构造一个最小的 stage-3 风格目录，供 build_candidate_pool 测试。"""
    corpus_dir = tmp_path / "corpus"
    models_dir = tmp_path / "models"
    corpus_dir.mkdir()
    models_dir.mkdir()
    frame = pd.DataFrame(
        {
            "doc_id": np.arange(n_docs, dtype=np.int64),
            "episode_uri": [f"ep{i}" for i in range(n_docs)],
            "show_uri": [f"sh{i}" for i in range(n_docs)],
            "show_name": [f"Show {i}" for i in range(n_docs)],
            "episode_name": [f"Episode {i}" for i in range(n_docs)],
            "model_text": [f"text {i}" for i in range(n_docs)],
            "description_clean": [f"desc {i}" for i in range(n_docs)],
            "release_date": pd.to_datetime(["2026-01-01"] * n_docs).date,
            "canonical_region": ["us"] * n_docs,
            "first_seen": pd.to_datetime(["2026-01-02"] * n_docs).date,
            "last_seen": pd.to_datetime(["2026-01-03"] * n_docs).date,
            "n_chart_rows": [1] * n_docs,
            "text_tokens": [10] * n_docs,
            "n_tokens_kept": [8] * n_docs,
            "tokens": ["a b c"] * n_docs,
        }
    )
    frame.to_parquet(corpus_dir / "corpus.parquet", index=False)
    (corpus_dir / "doc_ids.json").write_text(
        '["ep0", "ep1", "ep2", "ep3"]', encoding="utf-8"
    )
    sparse.save_npz(corpus_dir / "tfidf.npz", _sparse([[1.0, 0.0]] * n_docs))
    np.save(models_dir / "lda_theta.npy", np.eye(2, dtype=np.float32)[:1].repeat(n_docs, 0))
    np.save(models_dir / "nmf_W.npy", np.eye(2, dtype=np.float32)[:1].repeat(n_docs, 0))
    return frame, corpus_dir, models_dir


def test_build_candidate_pool_reports_counts(tmp_path):
    _stage3_like(tmp_path)
    result = build_candidate_pool(
        frame=pd.read_parquet(tmp_path / "corpus" / "corpus.parquet"),
        doc_ids=[f"ep{i}" for i in range(4)],
        tfidf=sparse.load_npz(tmp_path / "corpus" / "tfidf.npz"),
        theta=np.load(tmp_path / "models" / "lda_theta.npy"),
        w=np.load(tmp_path / "models" / "nmf_W.npy"),
    )
    assert result["n_pool"] == 4
    assert result["n_docs"] == 4
    assert result["fully_covers_corpus"] is True
    assert result["zero_rows"]["tfidf"] == 0


def test_build_candidate_pool_rejects_uri_order_mismatch(tmp_path):
    _stage3_like(tmp_path)
    with pytest.raises(RuntimeError):
        build_candidate_pool(
            frame=pd.read_parquet(tmp_path / "corpus" / "corpus.parquet"),
            doc_ids=["ep3", "ep2", "ep1", "ep0"],
            tfidf=sparse.load_npz(tmp_path / "corpus" / "tfidf.npz"),
            theta=np.load(tmp_path / "models" / "lda_theta.npy"),
            w=np.load(tmp_path / "models" / "nmf_W.npy"),
        )
