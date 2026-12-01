"""阶段 4 指标：P@10、池内 NDCG@10、覆盖率、列表内多样性与汇总。

口径（协议 §9）：
- P@10 分母为 ``min(10, |L|)``；
- 增益 ``2^rel − 1``；IDCG 只由该种子**已评分候选池**构成；
- IDCG = 0 时 NDCG 记缺失，不计入均值；
- 覆盖率分母为候选池大小 N；
- 多样性在固定 TF-IDF 空间内计算，1 − 余弦，两两平均。
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

RELEVANCE_VALUES = (0, 1, 2)


def _check_relevance(values: Sequence[int]) -> None:
    for value in values:
        if int(value) not in RELEVANCE_VALUES:
            raise ValueError(f"相关度必须是 0/1/2：{value!r}")


def gain(rel: int) -> float:
    return float(2 ** int(rel) - 1)


def _dcg(rels: Sequence[int]) -> float:
    return sum(gain(r) / math.log2(i + 2) for i, r in enumerate(rels))


def precision_at_k(rels: Sequence[int], k: int = 10) -> float:
    """|{rel ≥ 1}| / min(k, |L|)。"""
    if k <= 0:
        raise ValueError("k 必须为正整数")
    rels = [int(r) for r in rels]
    _check_relevance(rels)
    if not rels:
        return 0.0
    hits = sum(1 for r in rels[:k] if r >= 1)
    return hits / min(k, len(rels))


def ndcg_at_k(
    rels: Sequence[int],
    k: int = 10,
    *,
    ideal_from: Sequence[int] | None = None,
) -> float | None:
    """池内 NDCG@k；IDCG 由 ``ideal_from``（默认同 ``rels``）降序构造。

    返回 ``None`` 表示 IDCG = 0（该种子所有候选均为 0 分），由调用方记缺失。
    """
    rels = [int(r) for r in rels[:k]]
    _check_relevance(rels)
    ideal_pool = [int(r) for r in (ideal_from if ideal_from is not None else rels)]
    _check_relevance(ideal_pool)

    ideal_sorted = sorted(ideal_pool, reverse=True)[:k]
    idcg = _dcg(ideal_sorted)
    if idcg == 0:
        return None
    return _dcg(rels) / idcg


def relevance_counts(rels: Iterable[int]) -> dict[str, int]:
    """0/1/2 的计数分布。"""
    counts = {str(v): 0 for v in RELEVANCE_VALUES}
    for r in rels:
        counts[str(int(r))] += 1
    return counts


def coverage(top_by_seed: dict[str, Sequence[int]], n_pool: int) -> float:
    """推荐结果覆盖的候选数 / N。"""
    if n_pool <= 0:
        raise ValueError("候选池大小 N 必须为正")
    seen: set[int] = set()
    for ids in top_by_seed.values():
        seen.update(int(i) for i in ids)
    return len(seen) / n_pool


def diversity(ids: Sequence[int], tfidf_l2) -> float:
    """同一列表内两两 ``1 − cos`` 的均值；TF-IDF 行已是单位 L2，可直接点积。"""
    index = [int(i) for i in ids]
    if len(index) < 2:
        return 0.0
    sub = tfidf_l2[index]
    if hasattr(sub, "toarray"):
        sub = sub.toarray()
    sub = np.asarray(sub, dtype=np.float64)
    norms = np.linalg.norm(sub, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    unit = sub / norms
    sims = unit @ unit.T
    n = len(index)
    total = 0.0
    pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += 1.0 - float(sims[i, j])
            pairs += 1
    return total / pairs if pairs else 0.0


def aggregate(per_seed) -> dict:
    """按方案汇总逐种子表。

    ``per_seed`` 需含列 ``scheme, seed_id, rel_0, rel_1, rel_2, p10, ndcg, diversity``。
    ``ndcg`` 允许为空（IDCG = 0 的种子）。
    """
    import pandas as pd

    frame = per_seed if isinstance(per_seed, pd.DataFrame) else pd.DataFrame(per_seed)
    out: dict[str, dict] = {}
    for scheme, group in frame.groupby("scheme", sort=True):
        ndcg_values = group["ndcg"].dropna()
        out[str(scheme)] = {
            "n_seeds": int(len(group)),
            "counts": {
                str(v): int(group[f"rel_{v}"].sum()) for v in RELEVANCE_VALUES
            },
            "p10_mean": float(group["p10"].mean()),
            "p10_per_seed": {
                str(s): float(v) for s, v in zip(group["seed_id"], group["p10"])
            },
            "ndcg_mean": float(ndcg_values.mean()) if len(ndcg_values) else None,
            "ndcg_missing": int(group["ndcg"].isna().sum()),
            "ndcg_per_seed": {
                str(s): (None if pd.isna(v) else float(v))
                for s, v in zip(group["seed_id"], group["ndcg"])
            },
            "diversity_mean": float(group["diversity"].mean()),
            "diversity_per_seed": {
                str(s): float(v) for s, v in zip(group["seed_id"], group["diversity"])
            },
        }
    return out
