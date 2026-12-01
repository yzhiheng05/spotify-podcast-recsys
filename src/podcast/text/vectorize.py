"""阶段 3 向量化：在已预处理词项上构建 Count 与 TF-IDF 矩阵。

三种表示（A = TF-IDF，B = LDA，C = NMF）共用同一词表与同一文档顺序：
- Count 矩阵用于训练 LDA；
- TF-IDF 矩阵用于方案 A 与训练 NMF。

词表参数固定为 ``min_df=2``、``max_df=0.5``、``ngram_range=(1, 1)``、L2 归一化。
由于词项已在 ``preprocess.py`` 中完成小写、停用词与词形还原，这里用恒等
analyzer 直接接收词项列表（等价于只取 unigram）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from .preprocess import TOKEN_PATTERN

MIN_DF = 2
MAX_DF = 0.5
NGRAM_RANGE = (1, 1)


def identity_analyzer(tokens: Sequence[str]) -> list[str]:
    """把已预处理词项列表原样作为特征序列。"""
    return list(tokens)


@dataclass
class Matrices:
    counts: sparse.csr_matrix
    tfidf: sparse.csr_matrix
    vocabulary: dict[str, int]

    @property
    def terms(self) -> np.ndarray:
        return np.asarray(
            [t for t, _ in sorted(self.vocabulary.items(), key=lambda x: x[1])]
        )


def build_matrices(
    tokenized: Sequence[Sequence[str]],
    min_df: int = MIN_DF,
    max_df: float = MAX_DF,
) -> Matrices:
    """构建 Count 与 TF-IDF 矩阵，二者共享词表与文档顺序。"""
    count_vectorizer = CountVectorizer(
        analyzer=identity_analyzer,
        min_df=min_df,
        max_df=max_df,
        ngram_range=NGRAM_RANGE,
        dtype=np.int32,
    )
    counts = count_vectorizer.fit_transform(tokenized).tocsr()

    tfidf_vectorizer = TfidfVectorizer(
        analyzer=identity_analyzer,
        vocabulary=count_vectorizer.vocabulary_,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float64,
    )
    tfidf = tfidf_vectorizer.fit_transform(tokenized).tocsr()

    if counts.shape != tfidf.shape:
        raise RuntimeError(f"矩阵形状不一致：counts={counts.shape}, tfidf={tfidf.shape}")
    if len(count_vectorizer.vocabulary_) != counts.shape[1]:
        raise RuntimeError("词表大小与矩阵列数不一致")

    return Matrices(
        counts=counts,
        tfidf=tfidf,
        vocabulary=dict(count_vectorizer.vocabulary_),
    )


def row_norms(matrix: sparse.spmatrix) -> np.ndarray:
    """返回每行 L2 范数。"""
    return np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())


def l1_normalize(matrix: np.ndarray) -> np.ndarray:
    """按行做 L1 归一化；全零行保持为 0。"""
    arr = np.asarray(matrix, dtype=np.float64)
    sums = arr.sum(axis=1, keepdims=True)
    sums[sums == 0] = 1.0
    return arr / sums
