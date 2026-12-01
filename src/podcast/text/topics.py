"""阶段 3 主题模型：LDA 与 NMF 的训练、扫描指标与代表单集。

纪律（见实验协议 5.5）：
- LDA 与 NMF 各自独立选 K；
- 不直接比较困惑度与重构误差（量纲与含义不同）；
- 主题名只由高权重词与代表单集给出，不当作人工题材标签。
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import sparse
from sklearn.decomposition import NMF, LatentDirichletAllocation

from .vectorize import l1_normalize


def fit_lda(
    counts: sparse.spmatrix,
    k: int,
    random_state: int,
    max_iter: int = 20,
) -> LatentDirichletAllocation:
    """在原始词频矩阵上训练 LDA（batch 变分推断）。"""
    model = LatentDirichletAllocation(
        n_components=k,
        learning_method="batch",
        max_iter=max_iter,
        random_state=random_state,
        evaluate_every=-1,
        n_jobs=1,
    )
    model.fit(counts)
    return model


def fit_nmf(
    tfidf: sparse.spmatrix,
    k: int,
    random_state: int,
    max_iter: int = 500,
) -> NMF:
    """在非负 TF-IDF 矩阵上训练 NMF。"""
    model = NMF(
        n_components=k,
        init="nndsvda",
        max_iter=max_iter,
        random_state=random_state,
        solver="cd",
        beta_loss="frobenius",
        tol=1e-4,
    )
    model.fit(tfidf)
    return model


def top_topic_words(
    components: np.ndarray, terms: Sequence[str], n_top: int = 15
) -> list[list[str]]:
    """每个主题按权重降序取前 n_top 个词。"""
    terms_arr = np.asarray(terms)
    topics: list[list[str]] = []
    for row in np.asarray(components):
        order = np.argsort(-row)[:n_top]
        topics.append([str(terms_arr[i]) for i in order])
    return topics


def topic_diversity(topics: list[list[str]], n_top: int = 10) -> float:
    """前 n_top 个词中不重复词数 / (K × n_top)；越低说明主题词越重合。"""
    if not topics:
        return 0.0
    seen = set()
    total = 0
    for words in topics:
        head = words[:n_top]
        seen.update(head)
        total += len(head)
    return len(seen) / total if total else 0.0


def build_dictionary(tokenized: Sequence[Sequence[str]]):
    """由同一分词语料构建 gensim 词典（一致性计算需要）。"""
    from gensim.corpora import Dictionary

    return Dictionary(list(tokenized))


def compute_coherence(
    topics_words: list[list[str]],
    tokenized: Sequence[Sequence[str]],
    coherence: str = "c_v",
    processes: int = 1,
    dictionary=None,
) -> float:
    """用 gensim 计算主题一致性；coherence 取 ``c_v`` 或 ``c_npmi``。"""
    from gensim.models.coherencemodel import CoherenceModel

    if dictionary is None:
        dictionary = build_dictionary(tokenized)
    model = CoherenceModel(
        topics=topics_words,
        texts=list(tokenized),
        dictionary=dictionary,
        coherence=coherence,
        processes=processes,
    )
    return float(model.get_coherence())


def top_documents(
    weights: np.ndarray, n_top: int = 3, min_value: float = 1e-8
) -> list[list[tuple[int, float]]]:
    """每个主题按文档权重降序取前 n_top 个代表单集。"""
    arr = np.asarray(weights)
    out: list[list[tuple[int, float]]] = []
    for topic in range(arr.shape[1]):
        col = arr[:, topic]
        k = min(n_top, col.shape[0])
        idx = np.argpartition(-col, k - 1)[:k]
        idx = idx[np.argsort(-col[idx])]
        out.append(
            [
                (int(i), float(col[i]))
                for i in idx
                if col[i] >= min_value
            ]
        )
    return out


def lda_document_vectors(model: LatentDirichletAllocation, counts: sparse.spmatrix) -> np.ndarray:
    """LDA 文档-主题分布，按行 L1 归一化（sklearn 已归一，仍显式校验）。"""
    return l1_normalize(model.transform(counts))


def nmf_document_vectors(model: NMF, tfidf: sparse.spmatrix) -> np.ndarray:
    """NMF 的 W 矩阵，按行 L1 归一化。"""
    return l1_normalize(model.transform(tfidf))
