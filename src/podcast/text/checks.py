"""阶段 3 的校验与冻结工具：语料完整性、矩阵不变量、模型输出验证。

所有校验失败都抛异常；返回值是可直接写入 ``stats.json`` / ``verification.json``
的 JSON 可序列化字典，便于事后复查。
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from ..config import EXPECTED_RECOMMENDABLE_DOCS
from .vectorize import row_norms


def sha256_file(path: Path) -> str:
    """返回文件的 SHA-256（流式读取，避免整文件进内存）。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def assert_corpus_frame(
    df: pd.DataFrame,
    *,
    limit: int | None,
    expected_docs: int = EXPECTED_RECOMMENDABLE_DOCS,
) -> dict:
    """校验语料表；全量运行（limit is None）必须恰好 expected_docs 条。"""
    if df.empty:
        raise RuntimeError("语料为空")
    if "episode_uri" not in df.columns or "model_text" not in df.columns:
        raise RuntimeError("语料缺少 episode_uri 或 model_text 列")
    if df["episode_uri"].isna().any():
        raise RuntimeError("episode_uri 存在空值")
    if not df["episode_uri"].is_unique:
        raise RuntimeError("episode_uri 存在重复")
    if df["model_text"].isna().any():
        raise RuntimeError("model_text 存在空值")
    if "is_recommendable" in df.columns and not (df["is_recommendable"] == 1).all():
        raise RuntimeError("语料中包含 is_recommendable != 1 的行")
    if "doc_id" in df.columns:
        expected_ids = np.arange(len(df), dtype=np.int64)
        if not np.array_equal(df["doc_id"].to_numpy(), expected_ids):
            raise RuntimeError("doc_id 不是从 0 开始的连续整数")
    if limit is None and len(df) != expected_docs:
        raise RuntimeError(
            f"全量语料文档数不符：期望 {expected_docs:,}，实际 {len(df):,}"
        )
    if limit is not None and len(df) > expected_docs:
        raise RuntimeError(f"limit={limit} 时文档数 {len(df):,} 超过全量 {expected_docs:,}")

    return {
        "n_rows": int(len(df)),
        "expected_docs": int(expected_docs),
        "limit": limit,
        "episode_uri_unique": True,
        "episode_uri_non_null": True,
        "model_text_non_null": True,
        "all_recommendable": True,
        "doc_ids_contiguous": True,
    }


def assert_matrices(
    counts: sparse.spmatrix,
    tfidf: sparse.spmatrix,
    terms: np.ndarray | list[str],
    n_docs: int,
    *,
    norm_tol: float = 1e-6,
) -> dict:
    """校验 Count/TF-IDF 矩阵与词表的一致性及 TF-IDF 单位范数。"""
    n_terms = len(terms)
    if counts.shape != tfidf.shape:
        raise RuntimeError(f"矩阵形状不一致：counts={counts.shape}, tfidf={tfidf.shape}")
    if counts.shape != (n_docs, n_terms):
        raise RuntimeError(
            f"矩阵形状 {(counts.shape)} 与 (n_docs, len(terms))=({n_docs}, {n_terms}) 不符"
        )
    if len(set(map(str, terms))) != n_terms:
        raise RuntimeError("词表存在重复词项")
    if counts.nnz != tfidf.nnz:
        raise RuntimeError(f"两个矩阵 nnz 不一致：{counts.nnz} vs {tfidf.nnz}")
    if counts.dtype.kind not in "iu":
        raise RuntimeError(f"counts 不是整数类型：{counts.dtype}")
    if counts.data.size and counts.data.min() < 0:
        raise RuntimeError("counts 含负值")

    norms = row_norms(tfidf)
    nz = norms > 0
    max_abs_error = float(np.abs(norms[nz] - 1.0).max()) if nz.any() else 0.0
    if max_abs_error > norm_tol:
        raise RuntimeError(f"TF-IDF 非零行范数偏离 1：最大误差 {max_abs_error:.3e}")

    return {
        "shape": [int(counts.shape[0]), int(counts.shape[1])],
        "nnz": int(counts.nnz),
        "columns_match_vocab": True,
        "vocab_unique": True,
        "counts_nonnegative": True,
        "counts_integer": True,
        "tfidf_row_norm_max_abs_error": max_abs_error,
        "tfidf_zero_rows": int((~nz).sum()),
    }


def validate_corpus_stats(
    stats: dict,
    *,
    allow_partial: bool = False,
    expected_docs: int = EXPECTED_RECOMMENDABLE_DOCS,
    expected_run_id: str | None = None,
) -> dict:
    """确认 corpus/stats.json 来自受控的全量运行；否则拒绝。"""
    schema = stats.get("schema_version")
    if not isinstance(schema, int) or schema < 2:
        raise SystemExit(
            "语料 stats.json 缺少 schema_version>=2，属于旧版或未受控运行，拒绝使用"
        )
    if expected_run_id is not None and stats.get("run_id") != expected_run_id:
        raise SystemExit(
            f"语料 run_id 不符：stats={stats.get('run_id')!r}，期望 {expected_run_id!r}"
        )
    if not allow_partial:
        if stats.get("partial") is not False:
            raise SystemExit("语料是部分抽样（partial=true），拒绝用于正式运行")
        if stats.get("frozen") is not True:
            raise SystemExit("语料未冻结（frozen != true），拒绝用于正式运行")
        if stats.get("n_docs") != expected_docs:
            raise SystemExit(
                f"语料文档数不符：stats={stats.get('n_docs')}，期望 {expected_docs}"
            )
    return {
        "schema_version": schema,
        "run_id_matches": expected_run_id is None or stats.get("run_id") == expected_run_id,
        "partial": stats.get("partial"),
        "frozen": stats.get("frozen"),
        "n_docs": stats.get("n_docs"),
    }


def verify_lda(theta: np.ndarray, k: int, n_docs: int, *, tol: float = 1e-6) -> dict:
    """LDA 文档-主题分布：形状、行和、非负。"""
    arr = np.asarray(theta)
    if arr.shape != (n_docs, k):
        raise RuntimeError(f"LDA theta 形状不符：{arr.shape} != ({n_docs}, {k})")
    row_err = float(np.abs(arr.sum(axis=1) - 1.0).max())
    if row_err > tol:
        raise RuntimeError(f"LDA theta 行和偏离 1：{row_err:.3e}")
    if (arr < 0).any():
        raise RuntimeError("LDA theta 含负值")
    return {
        "k": int(k),
        "theta_shape": [int(n_docs), int(k)],
        "row_sum_max_abs_error": row_err,
        "min_value": float(arr.min()),
        "nonnegative": True,
        "shape_ok": True,
    }


def verify_nmf(
    w: np.ndarray,
    h: np.ndarray,
    k: int,
    n_docs: int,
    vocab_size: int,
    *,
    tol: float = 1e-6,
) -> dict:
    """NMF W/H：形状、非负、非零 W 行 L1 和。"""
    w_arr = np.asarray(w)
    h_arr = np.asarray(h)
    if w_arr.shape != (n_docs, k):
        raise RuntimeError(f"NMF W 形状不符：{w_arr.shape} != ({n_docs}, {k})")
    if h_arr.shape != (k, vocab_size):
        raise RuntimeError(f"NMF H 形状不符：{h_arr.shape} != ({k}, {vocab_size})")
    if (w_arr < 0).any() or (h_arr < 0).any():
        raise RuntimeError("NMF W/H 含负值")
    sums = w_arr.sum(axis=1)
    nz = sums > 0
    row_err = float(np.abs(sums[nz] - 1.0).max()) if nz.any() else 0.0
    if row_err > tol:
        raise RuntimeError(f"NMF 非零 W 行 L1 和偏离 1：{row_err:.3e}")
    return {
        "k": int(k),
        "W_shape": [int(n_docs), int(k)],
        "H_shape": [int(k), int(vocab_size)],
        "nonzero_row_sum_max_abs_error": row_err,
        "zero_rows": int((~nz).sum()),
        "W_min": float(w_arr.min()),
        "H_min": float(h_arr.min()),
        "nonnegative": True,
        "H_columns_match_vocab": True,
    }


def isclose_metric(a: float, b: float, *, rel_tol: float = 1e-6, abs_tol: float = 1e-6) -> bool:
    """扫描值与最终训练值的确定性比对。"""
    if a is None or b is None:
        return False
    return math.isclose(float(a), float(b), rel_tol=rel_tol, abs_tol=abs_tol)
