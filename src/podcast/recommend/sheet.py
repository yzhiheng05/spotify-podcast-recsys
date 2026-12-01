"""阶段 4 盲评表：三方案 Top10 合并去重、洗牌与 UTF-8 BOM 输出。

协议 §8.1：列固定为 ``pair_id, seed_id, seed_title, seed_description,
candidate_title, candidate_description, rel, note``；不得出现方案名、方案内排名、
相似度分数；行序按 pair_id 打乱。

``pair_id → candidate`` 的映射单独落盘为 ``eval/pair_map.csv``，不进入交给
评分人的表，只在计算指标时用于还原评分归属。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SCORING_COLUMNS = (
    "pair_id",
    "seed_id",
    "seed_title",
    "seed_description",
    "candidate_title",
    "candidate_description",
    "rel",
    "note",
)

DEFAULT_MAX_DESC_CHARS = 1500


def merge_top10(frames: list[pd.DataFrame], cap: int = 30) -> list[int]:
    """按方案顺序合并候选 doc_id，去重后截断到 ``cap``。

    A→B→C 的顺序即协议里“合并三方案 Top10”的自然顺序；截断只会在
    超过 30 条时发生（现实中三方案各 10 条、完全不相交时恰好 30）。
    """
    seen: list[int] = []
    for frame in frames:
        for doc_id in frame["candidate_id"].astype(int).tolist():
            if doc_id not in seen:
                seen.append(doc_id)
    return seen[:cap]


def _clip(text, max_chars: int) -> str:
    value = " ".join(str(text or "").split())
    if len(value) > max_chars:
        return value[:max_chars] + "…"
    return value


def _lookup(by_doc: pd.DataFrame, uri: str | None, doc_id: int | None = None) -> pd.Series:
    if doc_id is not None:
        if doc_id not in by_doc.index:
            raise RuntimeError(f"候选 doc_id {doc_id} 不在语料表中")
        return by_doc.loc[doc_id]
    hits = by_doc[by_doc["episode_uri"] == uri]
    if hits.empty:
        raise RuntimeError(f"种子 {uri!r} 不在语料表中")
    return hits.iloc[0]


def build_scoring_sheet(
    corpus: pd.DataFrame,
    seeds: pd.DataFrame,
    per_seed_ids: dict[str, list[int]],
    *,
    seed: int,
    max_desc_chars: int = DEFAULT_MAX_DESC_CHARS,
) -> pd.DataFrame:
    """构造一份打乱后的盲评表（只含协议规定的 8 列）。

    ``per_seed_ids`` 的键必须是 ``seeds.seed_id`` 的子集；行级元数据从
    ``corpus`` 按 doc_id 取。所有种子合并后再整体洗牌，避免同一方案条目连续出现。
    """
    sheet, _ = build_scoring_sheet_with_map(
        corpus,
        seeds,
        per_seed_ids,
        seed=seed,
        max_desc_chars=max_desc_chars,
    )
    return sheet


def build_scoring_sheet_with_map(
    corpus: pd.DataFrame,
    seeds: pd.DataFrame,
    per_seed_ids: dict[str, list[int]],
    *,
    seed: int,
    max_desc_chars: int = DEFAULT_MAX_DESC_CHARS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """同 ``build_scoring_sheet``，另返回 ``pair_id, seed_id, candidate_id`` 映射。"""
    seed_ids = set(seeds["seed_id"])
    unknown = set(per_seed_ids) - seed_ids
    if unknown:
        raise RuntimeError(f"盲评表包含种子表之外的 seed_id：{sorted(unknown)}")

    by_doc = corpus.set_index("doc_id", drop=False)
    seed_info = seeds.set_index("seed_id")

    rows: list[dict] = []
    for seed_id in sorted(per_seed_ids):
        info = seed_info.loc[seed_id]
        seed_doc = _lookup(by_doc, info["episode_uri"])
        for doc_id in per_seed_ids[seed_id]:
            cand = _lookup(by_doc, None, doc_id=doc_id)
            rows.append(
                {
                    "seed_id": seed_id,
                    "_candidate_id": int(doc_id),
                    "seed_title": _clip(seed_doc["episode_name"], max_desc_chars),
                    "seed_description": _clip(seed_doc["description_clean"], max_desc_chars),
                    "candidate_title": _clip(cand["episode_name"], max_desc_chars),
                    "candidate_description": _clip(cand["description_clean"], max_desc_chars),
                }
            )

    if not rows:
        empty = pd.DataFrame(columns=list(SCORING_COLUMNS))
        pair_map = pd.DataFrame(columns=["pair_id", "seed_id", "candidate_id"])
        return empty, pair_map

    frame = pd.DataFrame(rows)
    rng = np.random.default_rng(seed)
    frame = frame.iloc[rng.permutation(len(frame))].reset_index(drop=True)
    frame.insert(0, "pair_id", [f"P{i:03d}" for i in range(1, len(frame) + 1)])
    frame["rel"] = pd.NA
    frame["note"] = ""

    pair_map = frame.loc[:, ["pair_id", "seed_id", "_candidate_id"]].rename(
        columns={"_candidate_id": "candidate_id"}
    )
    return frame.loc[:, list(SCORING_COLUMNS)], pair_map


def write_sheet(frame: pd.DataFrame, path: Path) -> None:
    """UTF-8 BOM CSV，Excel 直接双击不乱码；与阶段 3 的 utf-8-sig 一致。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
