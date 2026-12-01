"""阶段 3 主题模型：LDA 与 NMF 的训练、扫描指标与代表单集。

纪律（见实验协议 5.5）：
- LDA 与 NMF 各自独立选 K；
- 不直接比较困惑度与重构误差（量纲与含义不同）；
- 主题名只由高权重词与代表单集给出，不当作人工题材标签。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy import sparse
from sklearn.decomposition import NMF, LatentDirichletAllocation

from .vectorize import l1_normalize

# topic_terms.csv 与扫描主题表统一使用的权重占比定义
WEIGHT_SHARE_DEFINITION = "weight / full component row sum"

# 协议允许的主题一致性度量；u_mass 需要额外的 bag-of-words corpus，不在此实现
ALLOWED_COHERENCE = ("c_v", "c_npmi")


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


def build_dictionary(tokenized: Sequence[Sequence[str]], vocabulary=None):
    """由同一分词语料构建 gensim 词典（一致性计算需要）。

    传入 ``vocabulary`` 时只保留矩阵词表中的词项，使一致性计算的语料
    与建模矩阵使用同一词表。
    """
    from gensim.corpora import Dictionary

    dictionary = Dictionary(list(tokenized))
    if vocabulary is not None:
        keep = {str(t) for t in vocabulary}
        keep_ids = [idx for idx, token in dictionary.items() if token in keep]
        dictionary.filter_tokens(good_ids=keep_ids)
        dictionary.compactify()
    return dictionary


def compute_coherence(
    topics_words: list[list[str]],
    tokenized: Sequence[Sequence[str]],
    coherence: str = "c_v",
    processes: int = 1,
    dictionary=None,
) -> float:
    """用 gensim 计算主题一致性；只允许 ``c_v`` 或 ``c_npmi``。"""
    from gensim.models.coherencemodel import CoherenceModel

    if coherence not in ("c_v", "c_npmi"):
        raise ValueError("coherence 只允许 c_v 或 c_npmi")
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
    """NMF 文档向量：``model.transform(tfidf)`` 后按行 L1 归一化。

    注意：这是重新求解的 W，不是 fit 阶段的 W；``model.reconstruction_err_``
    是 fit 阶段在完整 TF-IDF 矩阵上的重构误差，不对应本函数导出的向量。
    """
    return l1_normalize(model.transform(tfidf))


def top_term_rows(
    model_name: str,
    k: int,
    components: np.ndarray,
    terms: Sequence[str],
    n_top: int,
) -> list[dict]:
    """导出每个主题的前 n_top 个词项。

    ``weight_share`` 统一为 ``weight / 该主题全部词权重之和``，扫描表与
    ``topic_terms.csv`` 使用同一分母，不在 top-N 内重新归一化。
    """
    terms_arr = np.asarray(terms)
    rows: list[dict] = []
    for topic_id, row in enumerate(np.asarray(components, dtype=np.float64)):
        total = float(row.sum()) or 1.0
        order = np.argsort(-row)[:n_top]
        for rank, idx in enumerate(order, start=1):
            rows.append(
                {
                    "model": model_name,
                    "k": k,
                    "topic_id": topic_id,
                    "rank": rank,
                    "term": str(terms_arr[idx]),
                    "weight": float(row[idx]),
                    "weight_share": float(row[idx]) / total,
                }
            )
    return rows


def save_episode_topics(
    model_dir: Path,
    theta: np.ndarray,
    w: np.ndarray,
    doc_ids: Sequence[str],
    lda_k: int,
    nmf_k: int,
) -> dict:
    """写文档-主题矩阵的冻结产物。

    - ``episode_topics.npy``：float32，形状 ``(N, lda_k + nmf_k)``，LDA 列在前；
    - ``episode_topics_columns.json``：列切片与行序说明；
    - ``episode_topics.npz``：分模型数组，``doc_ids`` 为 unicode 数组，
      可 ``allow_pickle=False`` 加载。
    """
    from pathlib import Path

    model_dir = Path(model_dir)
    combined = np.hstack(
        [
            np.asarray(theta, dtype=np.float32),
            np.asarray(w, dtype=np.float32),
        ]
    )
    if combined.shape != (len(doc_ids), lda_k + nmf_k):
        raise RuntimeError(
            f"episode_topics 形状不符：{combined.shape} != ({len(doc_ids)}, {lda_k + nmf_k})"
        )
    np.save(model_dir / "episode_topics.npy", combined)
    columns = {
        "lda": {"start": 0, "stop": int(lda_k)},
        "nmf": {"start": int(lda_k), "stop": int(lda_k + nmf_k)},
        "n_rows": int(combined.shape[0]),
        "doc_order": "corpus/doc_ids.json",
        "dtype": "float32",
    }
    (model_dir / "episode_topics_columns.json").write_text(
        json.dumps(columns, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    doc_ids_arr = np.asarray([str(x) for x in doc_ids])
    np.savez_compressed(
        model_dir / "episode_topics.npz",
        lda_theta=np.asarray(theta, dtype=np.float32),
        nmf_W=np.asarray(w, dtype=np.float32),
        doc_ids=doc_ids_arr,
        lda_k=np.asarray(int(lda_k)),
        nmf_k=np.asarray(int(nmf_k)),
    )
    return columns
