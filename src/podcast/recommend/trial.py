"""阶段 4 试标抽样：按跨方案一致性分层，使 5 对覆盖 rel 的 2/1/0 三档。

动机（2026-12-01 记录）：按方案内名次取候选会失真——
- 只取各方案前几名时，试标对几乎全是高相似，校准不到 rel=1；
- 取到名次靠后时又几乎全是 0；
- 而 LDA/NMF 的高名次本身不保证相关：LDA 的 T09
  （``get/episode/listen/podcast/week/producer``）是节目通用语主题，
  两个无关节目在该主题上都高，余弦可达 0.996，但实际无关。

因此改用**跨方案一致性**作为相关性先验：
- ``consensus``：至少两个方案把它排进前 ``depth``，大概率真相关（预期 rel=2）；
- ``mixed``：只进一个前 ``depth``，但在另一个方案里仍可见（``visible`` 内），预期 rel=1；
- ``outlier``：只有一个方案看见、其余方案完全排不上，预期 rel=0。

这是**抽样先验**，不是评分结果；人工评分仍然是唯一的相关性来源。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CONSENSUS = "consensus"
MIXED = "mixed"
OUTLIER = "outlier"
LABELS = (CONSENSUS, MIXED, OUTLIER)

DEFAULT_DEPTH = 10
DEFAULT_VISIBLE = 50


def cross_scheme_ranks(
    schemes: dict[str, pd.DataFrame], *, depth: int = DEFAULT_VISIBLE
) -> dict[int, dict[str, int]]:
    """记录每个候选在各方案中的名次（1 起）；超过 ``depth`` 的不记。"""
    ranks: dict[int, dict[str, int]] = {}
    for scheme, table in schemes.items():
        for position, candidate in enumerate(table["candidate_id"].astype(int), start=1):
            if position > depth:
                break
            ranks.setdefault(int(candidate), {})[scheme] = position
    return ranks


def classify_candidate(
    positions: dict[str, int],
    *,
    depth: int = DEFAULT_DEPTH,
    visible: int = DEFAULT_VISIBLE,
) -> str:
    """按跨方案名次把候选分成 consensus / mixed / outlier。"""
    if not positions:
        raise ValueError("positions 不能为空")
    in_top = [s for s, r in positions.items() if r <= depth]
    seen = [s for s, r in positions.items() if r <= visible]

    if len(in_top) >= 2:
        return CONSENSUS
    if len(in_top) == 1 and len(seen) >= 2:
        return MIXED
    return OUTLIER


def stratify_pool(
    schemes: dict[str, pd.DataFrame],
    *,
    depth: int = DEFAULT_DEPTH,
    visible: int = DEFAULT_VISIBLE,
) -> dict[str, list[int]]:
    """把三方案候选池按三档分组；组内保持方案顺序，便于复现。"""
    ranks = cross_scheme_ranks(schemes, depth=visible)
    pools: dict[str, list[int]] = {label: [] for label in LABELS}
    for candidate, positions in ranks.items():
        pools[classify_candidate(positions, depth=depth, visible=visible)].append(candidate)
    return pools


def pick_stratified(
    pools: dict[str, list[int]],
    quota: dict[str, int],
    rng: np.random.Generator,
) -> list[int]:
    """按配额从各档抽取；档内不足时从其他档补足，保证总数不减。

    档内先排序再洗牌，保证同 seed 下结果可复现。
    """
    picked: list[int] = []
    leftover = 0

    for label in LABELS:
        want = int(quota.get(label, 0))
        available = [c for c in pools.get(label, []) if c not in picked]
        if not available:
            leftover += want
            continue
        order = rng.permutation(len(sorted(available)))
        take = min(want, len(available))
        chosen = [sorted(available)[i] for i in order[:take]]
        picked.extend(chosen)
        leftover += want - take

    if leftover > 0:
        remaining = [
            c for label in LABELS for c in pools.get(label, []) if c not in picked
        ]
        if remaining:
            order = rng.permutation(len(sorted(remaining)))
            needed = min(leftover, len(remaining))
            picked.extend(sorted(remaining)[i] for i in order[:needed])

    return picked
