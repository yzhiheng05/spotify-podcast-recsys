"""阶段 4 推荐排序：余弦 Top10 与协议 §6.1 的候选排除规则。

关键陷阱：LDA θ 与 NMF W 是行 L1 归一化的，直接点积等于“共享主题质量”，
不是余弦。三种表示统一走 ``sklearn.metrics.pairwise.cosine_similarity``。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

from ..text.clean import normalize_title

COSINE_DEFINITION = "sklearn.metrics.pairwise.cosine_similarity"


def _as_matrix(rows):
    if sparse.issparse(rows):
        return rows.astype(np.float64)
    return np.asarray(rows, dtype=np.float64)


def rank_candidates(
    rows,
    *,
    seed_row: int,
    candidate_ids: np.ndarray,
    top_k: int = 10,
) -> pd.DataFrame:
    """在候选行内按余弦降序排序；并列按 doc_id 升序，保证确定性。"""
    matrix = _as_matrix(rows)
    candidate_ids = np.asarray(candidate_ids, dtype=np.int64)
    if candidate_ids.size == 0:
        return pd.DataFrame({"candidate_id": [], "score": []})

    query = matrix[seed_row]
    if not sparse.issparse(query):
        query = np.asarray(query, dtype=np.float64).reshape(1, -1)
    sims = cosine_similarity(query, matrix[candidate_ids]).ravel()
    order = np.lexsort((candidate_ids, -sims))[:top_k]
    return pd.DataFrame(
        {
            "candidate_id": candidate_ids[order],
            "score": sims[order],
        }
    )


def _key(frame: pd.DataFrame) -> pd.DataFrame:
    """为每一行补上规范化标题，供重复判断。"""
    out = frame.copy()
    out["_title_key"] = out["episode_name"].map(normalize_title)
    return out


def dedupe_show_titles(frame: pd.DataFrame, *, return_report: bool = False):
    """同一 ``show_uri`` 内规范化标题重复的，只保留 release_date 最新的一条。

    日期口径：release_date 为空回退 first_seen，再为空回退 1970-01-01；
    日期并列时保留 episode_uri 字典序最小者，保证确定性。
    """
    from .seeds import normalize_seed_date

    work = _key(frame)
    release = work["release_date"] if "release_date" in work.columns else [None] * len(work)
    first = work["first_seen"] if "first_seen" in work.columns else [None] * len(work)
    work["_date"] = [normalize_seed_date(r, f) for r, f in zip(release, first)]
    work = work.sort_values(["_date", "episode_uri"], kind="stable")
    kept = work.drop_duplicates(subset=["show_uri", "_title_key"], keep="last")
    kept_ids = sorted(int(i) for i in kept["doc_id"])
    if not return_report:
        return kept_ids

    report = {
        "before": int(len(work)),
        "after": int(len(kept)),
        "dropped": int(len(work) - len(kept)),
    }
    return kept_ids, report


def apply_exclusions(frame: pd.DataFrame, *, seed_doc_id: int, return_report: bool = False):
    """协议 §6.1：排除种子自身、同 show、规范化标题与种子相同、同 show 内重复标题。

    输入 ``frame`` 为候选池全表（行顺序即 doc_id 顺序）。返回可参与排序的 doc_id 列表。
    """
    seed = frame.loc[frame["doc_id"] == seed_doc_id]
    if seed.empty:
        raise RuntimeError(f"种子 doc_id {seed_doc_id} 不在候选池中")
    seed = seed.iloc[0]
    seed_show = seed["show_uri"]
    seed_title = normalize_title(seed["episode_name"])

    is_self = frame["doc_id"] == seed_doc_id
    is_other_self = frame["doc_id"] != seed_doc_id
    same_show = (frame["show_uri"] == seed_show) & is_other_self
    same_title = (frame["episode_name"].map(normalize_title) == seed_title) & is_other_self

    # 先做同 show 内标题去重，再应用种子级三条规则
    dedup_kept = set(dedupe_show_titles(frame))
    after_dedup = frame[frame["doc_id"].isin(dedup_kept)]

    keep = after_dedup[
        ~(after_dedup["doc_id"] == seed_doc_id)
        & (after_dedup["show_uri"] != seed_show)
        & (after_dedup["episode_name"].map(normalize_title) != seed_title)
    ]
    keep_ids = keep["doc_id"].astype(int).tolist()

    if not return_report:
        return keep_ids

    report = {
        "pool_before": int(len(frame)),
        "self": int(is_self.sum()),
        "same_show": int(same_show.sum()),
        "title_duplicate": int((same_title & ~same_show).sum()),
        "show_title_dedup_dropped": int(len(frame) - len(dedup_kept)),
        "pool_after": int(len(keep_ids)),
    }
    return keep_ids, report
