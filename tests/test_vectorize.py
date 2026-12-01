"""阶段 3 向量化口径测试：共享词表、L2 范数与 L1 归一化。"""

from __future__ import annotations

import numpy as np

from src.podcast.text.vectorize import build_matrices, l1_normalize, row_norms


def test_matrices_share_vocabulary_and_l2_norm():
    tokenized = [
        ["alpha", "beta"],
        ["alpha", "gamma"],
        ["alpha", "beta", "gamma"],
    ]
    matrices = build_matrices(tokenized, min_df=1, max_df=1.0)
    assert matrices.counts.shape == matrices.tfidf.shape == (3, 3)
    assert matrices.counts.shape[1] == len(matrices.vocabulary)
    assert np.allclose(row_norms(matrices.tfidf), 1.0)
    assert matrices.terms.tolist() == ["alpha", "beta", "gamma"]


def test_l1_normalize_rows_sum_to_one():
    arr = np.array([[1.0, 1.0], [0.0, 0.0], [2.0, 6.0]])
    out = l1_normalize(arr)
    assert np.allclose(out.sum(axis=1), [1.0, 0.0, 1.0])
    assert (out >= 0).all()
