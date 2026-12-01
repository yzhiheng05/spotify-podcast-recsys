"""阶段 4 种子抽样：名次关联、分层配额、约束修复与确定性抽样。

口径（已冻结，见 docs/阶段4运行说明.md）：
- 名次档 1–20 / 21–50 / 51–100 / 101–200，每档至少 2 个；
- ``market`` 与 ``best_rank`` 取该单集 best_rank 最小的市场，并列取市场代码字典序最小；
- 主导主题用 LDA（K=15）argmax，``dominant_topic`` 写成 ``LDA-T03``；
- “日期最新”用 ``release_date``，为空回退 ``first_seen``，再为空回退 1970-01-01；
- 10 个种子覆盖 ≥4 个市场、≥5 个主导主题，``random_state = 20261201``。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TIERS = ("1-20", "21-50", "51-100", "101-200")
_EPOCH = pd.Timestamp("1970-01-01").date()

SEEDS_SCHEMA = (
    "seed_id",
    "episode_uri",
    "market",
    "best_rank",
    "rank_tier",
    "dominant_topic",
    "rationale",
)


def rank_tier(best_rank: int) -> str:
    """把名次映射到协议 §6.2 的四档。"""
    rank = int(best_rank)
    if 1 <= rank <= 20:
        return "1-20"
    if 21 <= rank <= 50:
        return "21-50"
    if 51 <= rank <= 100:
        return "51-100"
    if 101 <= rank <= 200:
        return "101-200"
    raise ValueError(f"名次超出 1–200：{best_rank}")


def normalize_seed_date(release_date, first_seen, *, return_report: bool = False):
    """返回用于“同 show 内保留最新”的日期；报告是否发生回退。"""
    release = None if pd.isna(release_date) else pd.Timestamp(release_date).date()
    first = None if pd.isna(first_seen) else pd.Timestamp(first_seen).date()
    fell_back = False
    value = release
    if value is None:
        value = first
        fell_back = True
    if value is None:
        value = _EPOCH
        fell_back = True
    return (value, fell_back) if return_report else value


def attach_ranks(history: pd.DataFrame, uris: list[str], *, return_report: bool = False):
    """按 (best_rank 最小, 市场字典序) 关联每个单集的代表市场与名次。

    返回与 ``uris`` 同序的表，列含 ``market`` / ``best_rank``；无历史的行保留 NaN。
    """
    ordered = history.sort_values(
        ["episode_uri", "best_rank", "region"], kind="stable"
    )
    picked = ordered.drop_duplicates("episode_uri", keep="first").set_index("episode_uri")
    out = pd.DataFrame({"episode_uri": list(uris)})
    out["market"] = out["episode_uri"].map(picked["region"])
    out["best_rank"] = out["episode_uri"].map(picked["best_rank"])
    if not return_report:
        return out

    matched = int(out["best_rank"].notna().sum())
    missing = out.loc[out["best_rank"].isna(), "episode_uri"].tolist()
    report = {"matched": matched, "unmatched": len(missing), "unmatched_uris": missing}
    return out, report


def tier_quotas(tier_sizes: dict[str, int], total: int = 10) -> dict[str, int]:
    """在每档 ≥2 的前提下，按各档可抽样人数比例分配剩余名额（最大余数法）。

    并列时把名额给名次更靠前的档。
    """
    if total < 2 * len(TIERS):
        raise ValueError(f"总名额 {total} 不足以每档保底 2 个")
    for tier in TIERS:
        if tier_sizes.get(tier, 0) < 1:
            raise ValueError(f"档 {tier} 没有可抽样单集")

    quotas = {tier: 2 for tier in TIERS}
    remaining = total - 2 * len(TIERS)

    # 已被保底 2 个占满的档不再分剩余名额
    while remaining > 0:
        active = [t for t in TIERS if quotas[t] < tier_sizes[t]]
        if not active:
            raise ValueError("可抽样单集不足以填满分档配额")
        weights = {t: tier_sizes[t] - quotas[t] for t in active}
        weight_sum = sum(weights.values())
        shares = {t: remaining * weights[t] / weight_sum for t in active}
        base = {t: int(np.floor(shares[t])) for t in active}
        for tier, extra in base.items():
            quotas[tier] += extra
        remaining -= sum(base.values())
        if remaining == 0:
            break
        # 最大余数法：并列时 TIERS 顺序靠前者优先
        by_remainder = sorted(
            active, key=lambda t: (-(shares[t] - base[t]), TIERS.index(t))
        )
        for tier in by_remainder[:remaining]:
            quotas[tier] += 1
        remaining = 0

    return quotas


def sample_seeds(
    frame: pd.DataFrame,
    total: int = 10,
    seed: int = 20261201,
    *,
    min_markets: int = 4,
    min_topics: int = 5,
    max_attempts: int = 200,
    return_report: bool = False,
) -> pd.DataFrame:
    """按分层配额抽样，直到满足市场/主题覆盖约束；同一 seed 结果可复现。"""
    pool = frame.dropna(subset=["best_rank", "market"]).copy()
    pool["best_rank"] = pool["best_rank"].astype(int)
    pool["rank_tier"] = pool["best_rank"].map(rank_tier)
    pool = pool.sort_values("episode_uri", kind="stable").reset_index(drop=True)

    sizes = {tier: int((pool["rank_tier"] == tier).sum()) for tier in TIERS}
    quotas = tier_quotas(sizes, total=total)

    for attempt in range(max_attempts):
        rng = np.random.default_rng(seed + attempt)
        picked = []
        for tier in TIERS:
            bucket = pool.loc[pool["rank_tier"] == tier, "doc_id"].to_numpy()
            order = rng.permutation(len(bucket))
            picked.extend(bucket[order[: quotas[tier]]].tolist())

        chosen = pool.loc[pool.index.isin(picked)].copy()
        chosen = chosen.sort_values(
            ["rank_tier", "best_rank", "episode_uri"],
            key=lambda s: s.map(TIERS.index) if s.name == "rank_tier" else s,
            kind="stable",
        ).reset_index(drop=True)

        if chosen["market"].nunique() < min_markets:
            continue
        if chosen["dominant_topic_id"].nunique() < min_topics:
            continue

        chosen["seed_id"] = [f"S{i:02d}" for i in range(1, len(chosen) + 1)]
        chosen["dominant_topic"] = "LDA-T" + chosen["dominant_topic_id"].astype(int).map(
            lambda x: f"{x:02d}"
        )
        chosen["rationale"] = [
            f"名次档 {row.rank_tier}；市场 {row.market}；主导主题 LDA-T{int(row.dominant_topic_id):02d}"
            for row in chosen.itertuples()
        ]
        seeds = chosen[list(SEEDS_SCHEMA)].copy()
        if not return_report:
            return seeds
        report = {
            "attempt": attempt,
            "tier_sizes": sizes,
            "tier_quota": quotas,
            "n_markets": int(seeds["market"].nunique()),
            "n_topics": int(seeds["dominant_topic"].nunique()),
            "markets": sorted(seeds["market"].unique().tolist()),
            "topics": sorted(seeds["dominant_topic"].unique().tolist()),
        }
        return seeds, report

    raise RuntimeError(
        f"{max_attempts} 次尝试内无法同时满足 ≥{min_markets} 市场与 ≥{min_topics} 主题；"
        "请检查可抽样集或放宽约束（需先改协议）"
    )
