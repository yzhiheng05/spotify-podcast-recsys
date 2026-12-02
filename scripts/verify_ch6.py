"""核对第 6 章正文里的数字与 artifacts 是否一致。

两类检查：
1. **表格完整性**：用与 build_ch6.py 相同的逻辑重新生成六张表，逐字确认文中表格与现算结果一致
   （防止有人手改了表格）。
2. **正文断言**：把正文中会出现的数字写成若干条断言，每条都从 artifacts 现场取值比对。
   这不是替代人工复核，而是防止手抄错误。

用法：
    .venv/bin/python scripts/verify_ch6.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_ch6 import (  # noqa: E402
    table_6_1,
    table_6_2,
    table_6_3,
    table_6_6,
    table_per_seed,
)
from src.podcast.config import PROJECT_ROOT, run_dir  # noqa: E402

CH = PROJECT_ROOT / "thesis" / "第6章_内容推荐方案对比实验.md"


def main() -> None:
    base = run_dir("20261201-stage3-3809e04")
    eval_dir, rec_dir = base / "eval", base / "recommend"

    metrics = json.loads((eval_dir / "metrics.json").read_text(encoding="utf-8"))
    reviewer = json.loads((eval_dir / "metrics_reviewer_only.json").read_text(encoding="utf-8"))
    stability = json.loads((eval_dir / "scoring_stability.json").read_text(encoding="utf-8"))
    seeds = pd.read_csv(rec_dir / "seeds.csv", encoding="utf-8-sig")
    corpus = pd.read_parquet(
        base / "corpus" / "corpus.parquet",
        columns=["doc_id", "episode_uri", "episode_name"],
    )
    topic_terms = pd.read_csv(base / "models" / "topic_terms.csv", encoding="utf-8-sig")
    theta = np.load(base / "models" / "lda_theta.npy").astype(np.float64)
    tops_b = pd.read_csv(rec_dir / "B_top10.csv", encoding="utf-8-sig")
    pair_map = pd.read_csv(eval_dir / "pair_map.csv", encoding="utf-8-sig")
    scores = pd.read_csv(eval_dir / "review_round2_student.csv", encoding="utf-8-sig")
    tops_a = pd.read_csv(rec_dir / "A_top10.csv", encoding="utf-8-sig")

    text = CH.read_text(encoding="utf-8")
    failures: list[str] = []
    checks = 0

    # ---------- 1. 表格完整性 ----------
    expected_tables = {
        "表6-1": table_6_1(seeds, corpus),
        "表6-2": table_6_2(stability),
        "表6-3": table_6_3(metrics),
        "表6-4": table_per_seed(metrics, seeds, "p10"),
        "表6-5": table_per_seed(metrics, seeds, "ndcg"),
        "表6-6": table_6_6(seeds, tops_b, pair_map, scores, theta, topic_terms, corpus),
    }
    for name, block in expected_tables.items():
        checks += 1
        if block not in text:
            failures.append(f"{name}：文中表格与现算结果不一致（可能被手改过）")

    # ---------- 2. 正文断言 ----------
    m = metrics["metrics"]
    counts = {s: m[s]["counts"] for s in "ABC"}
    ndcg_by_seed = pd.DataFrame(metrics["per_seed"]).pivot(
        index="seed_id", columns="scheme", values="ndcg"
    )

    # 方案级指标
    for scheme in "ABC":
        checks += 1
        if f"{m[scheme]['p10_mean']:.3f}" not in text:
            failures.append(f"P@10（{scheme}）= {m[scheme]['p10_mean']:.3f} 未在正文出现或数值不符")
        checks += 1
        if f"{m[scheme]['ndcg_mean']:.3f}" not in text:
            failures.append(f"NDCG（{scheme}）= {m[scheme]['ndcg_mean']:.3f} 未在正文出现或数值不符")

    # 强相关计数
    for scheme in "ABC":
        checks += 1
        if str(counts[scheme]["2"]) not in text:
            failures.append(f"强相关数（{scheme}）= {counts[scheme]['2']} 未出现")

    # 一致率与 kappa
    checks += 1
    if f"{metrics['agreement']['exact_rate'] * 100:.1f}" not in text:
        failures.append("完全一致率 60.6% 未出现或数值不符")
    checks += 1
    if f"{metrics['agreement']['kappa']:.3f}" not in text:
        failures.append("kappa 0.361 未出现或数值不符")

    # 三轮 0 分数量 157 -> 81
    checks += 1
    r1_zero = sum(stability["rounds"]["R1"][s]["counts"]["0"] for s in "ABC")
    r3_zero = sum(stability["rounds"]["R3"][s]["counts"]["0"] for s in "ABC")
    if f"{r1_zero}" not in text or f"{r3_zero}" not in text:
        failures.append(f"三轮 0 分数量 {r1_zero} -> {r3_zero} 与正文不符")

    # 复核分单独重算
    checks += 1
    if f"{reviewer['metrics']['A']['ndcg_mean']:.3f}" not in text:
        failures.append("复核分 A 的 NDCG 0.761 未出现或数值不符")
    for scheme in "BC":
        checks += 1
        if f"{reviewer['metrics'][scheme]['ndcg_mean']:.3f}" not in text:
            failures.append(f"复核分 {scheme} 的 NDCG 未出现或数值不符")

    # 主题对齐率与同主题强相关数
    seed_doc = dict(
        zip(
            seeds["seed_id"],
            [
                int(corpus.loc[corpus["episode_uri"] == u, "doc_id"].iloc[0])
                for u in seeds["episode_uri"]
            ],
        )
    )
    uri_to_doc = dict(zip(corpus["episode_uri"], corpus["doc_id"].astype(int)))
    rel_by_pair = dict(zip(scores["pair_id"], scores["rel"].astype(int)))

    def same_topic_stats(tops: pd.DataFrame) -> tuple[int, int, int, int, int]:
        """返回 (同主题条数, 其中2分, 其中1分, 其中0分, 总条数)。"""
        same = twos = ones = zeros = 0
        for row in tops.itertuples():
            seed = seed_doc[row.seed_id]
            cand = uri_to_doc[row.candidate_uri]
            pair = pair_map.loc[
                (pair_map["seed_id"] == row.seed_id) & (pair_map["candidate_id"] == cand),
                "pair_id",
            ].iloc[0]
            rel = rel_by_pair[pair]
            if np.argmax(theta[seed]) == np.argmax(theta[cand]):
                same += 1
                twos += int(rel == 2)
                ones += int(rel == 1)
                zeros += int(rel == 0)
        return same, twos, ones, zeros, len(tops)

    b_same, b_two, b_one, b_zero, b_total = same_topic_stats(tops_b)
    checks += 1
    if not (b_same == 94 and b_total == 100):
        failures.append(f"B 同主题条数现算为 {b_same}/{b_total}，正文写的是 94/100")
    checks += 1
    if not (b_two == 10 and b_one == 60 and b_zero == 24):
        failures.append(f"B 同主题分档现算为 2分{b_two}/1分{b_one}/0分{b_zero}，正文写 10/60/24")

    # 逐种子 A 的 NDCG 形态
    a_ndcg = ndcg_by_seed["A"]
    checks += 1
    if int((a_ndcg == 1.0).sum()) != 5:
        failures.append(f"A 的 NDCG 恰为 1.000 的种子数现算为 {int((a_ndcg == 1.0).sum())}，正文写 5")
    checks += 1
    strict_wins = int(
        sum(
            1
            for sid in ndcg_by_seed.index
            if a_ndcg[sid] > ndcg_by_seed.loc[sid, ["B", "C"]].max()
        )
    )
    if strict_wins != 8:
        failures.append(f"A 严格最高的种子数现算为 {strict_wins}，正文写 8")

    # S09 的 A 与 B/C
    checks += 1
    if not (abs(ndcg_by_seed.loc["S09", "A"] - 0.933) < 1e-3
            and ndcg_by_seed.loc["S09", "B"] == 0 and ndcg_by_seed.loc["S09", "C"] == 0):
        failures.append("S09 的 NDCG（A 0.933 / B 0 / C 0）与正文不符")

    # S02、S07
    checks += 1
    if not (abs(ndcg_by_seed.loc["S02", "A"] - 0.098) < 1e-3
            and abs(ndcg_by_seed.loc["S02", "B"] - 0.486) < 1e-3):
        failures.append("S02 的 NDCG（A 0.098 / B 0.486）与正文不符")
    checks += 1
    if not (ndcg_by_seed.loc["S07", "A"] == 1.0 and ndcg_by_seed.loc["S07", "C"] == 1.0):
        failures.append("S07 的 A、C 应为并列 1.000")

    # S04 的 A 方案 Morning briefing 条数
    checks += 1
    s04 = tops_a.loc[tops_a["seed_id"] == "S04", "candidate_uri"]
    titles = dict(zip(corpus["episode_uri"], corpus["episode_name"]))
    morning = sum(1 for u in s04 if "Morning briefing" in str(titles[u]))
    if morning != 8:
        failures.append(f"S04 的 A 方案中 Morning briefing 条数现算为 {morning}，正文写 8")
    checks += 1
    if "8 条是同一档早间新闻节目" not in text:
        failures.append("S04 的「8 条」表述未找到")

    # ---------- 结果 ----------
    print(f"检查项 {checks} 个，失败 {len(failures)} 个")
    for item in failures:
        print(f"  ✗ {item}")
    if failures:
        raise SystemExit(1)
    print("全部通过")


if __name__ == "__main__":
    main()
