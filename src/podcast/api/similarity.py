"""任意可推荐单集的按需内容相似度服务。

只读阶段 3 冻结 artifacts：
- A: corpus/tfidf.npz
- B: models/lda_theta.npy
- C: models/nmf_W.npy
- 行序: corpus/doc_ids.json

排序与排除规则复用阶段 4 的 ``rank_candidates`` / ``dedupe_show_titles``，
确保 10 个冻结种子的 Top10 可以被逐字复现。非种子单集的结果只用于演示，
不参与人工评测。
"""

from __future__ import annotations

import gc
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from ..config import ARTIFACTS, STAGE3_RUN_ID, TOPIC_MODEL_K
from ..recommend.rank import dedupe_show_titles, rank_candidates
from ..text.clean import normalize_title
from ..text.vectorize import row_norms

PODCAST_ARTIFACTS_DIR = "PODCAST_ARTIFACTS_DIR"

SCHEME_LABELS = {
    "A": "TF-IDF 词项余弦",
    "B": "LDA 主题向量余弦",
    "C": "NMF 主题向量余弦",
}

CORPUS_COLUMNS = [
    "doc_id",
    "episode_uri",
    "show_uri",
    "episode_name",
    "release_date",
    "first_seen",
]


class SimilarityUnavailable(RuntimeError):
    """冻结 artifacts 不可用或索引加载失败。"""


@dataclass(frozen=True)
class SimilarityCandidate:
    doc_id: int
    episode_uri: str
    score: float


@dataclass(frozen=True)
class SimilarityResult:
    episode_uri: str
    doc_id: int
    scheme: str
    candidates: tuple[SimilarityCandidate, ...]
    zero_vector: bool = False


def _zero_rows(matrix) -> np.ndarray:
    if sparse.issparse(matrix):
        return row_norms(matrix) <= 0
    values = np.asarray(matrix, dtype=np.float64)
    return np.linalg.norm(values, axis=1) <= 0


class SimilarityIndex:
    """加载后的只读索引；构造完成后不再修改。"""

    def __init__(
        self,
        *,
        doc_ids: list[str],
        matrices: dict[str, object],
        show_codes: np.ndarray,
        title_codes: np.ndarray,
        dedup_keep: np.ndarray,
        dedup_dropped: int,
        zero_vector: dict[str, np.ndarray],
        terms: list[str] | None = None,
    ) -> None:
        self.doc_ids = doc_ids
        self.uri_to_row = {uri: index for index, uri in enumerate(doc_ids)}
        self.matrices = matrices
        self.show_codes = show_codes
        self.title_codes = title_codes
        self.dedup_keep = dedup_keep
        self.dedup_dropped = int(dedup_dropped)
        self.zero_vector = zero_vector
        self.terms = terms

    def _row_entries(self, row: int) -> tuple[np.ndarray, np.ndarray]:
        matrix = self.matrices["A"]
        start, stop = matrix.indptr[row], matrix.indptr[row + 1]
        return matrix.indices[start:stop], matrix.data[start:stop]

    def shared_terms(
        self,
        seed_uri: str,
        candidate_uri: str,
        top_n: int = 4,
    ) -> list[dict]:
        """两边 TF-IDF 都非零的词项，按权重乘积降序；仅用于解释。"""
        if not self.terms or top_n <= 0:
            return []
        seed_row = self.uri_to_row.get(seed_uri)
        candidate_row = self.uri_to_row.get(candidate_uri)
        if seed_row is None or candidate_row is None:
            return []
        seed_cols, seed_values = self._row_entries(seed_row)
        cand_cols, cand_values = self._row_entries(candidate_row)
        if seed_cols.size == 0 or cand_cols.size == 0:
            return []

        seed_map = dict(zip(seed_cols.tolist(), seed_values.tolist()))
        shared = []
        for col, value in zip(cand_cols.tolist(), cand_values.tolist()):
            seed_value = seed_map.get(col)
            if seed_value is None or seed_value <= 0 or value <= 0:
                continue
            shared.append((col, seed_value, value, seed_value * value))
        shared.sort(key=lambda item: (-item[3], item[0]))
        return [
            {
                "term": self.terms[col],
                "seed_weight": float(seed_value),
                "candidate_weight": float(value),
                "score": float(weight),
            }
            for col, seed_value, value, weight in shared[:top_n]
        ]

    def candidate_ids(self, seed_row: int) -> np.ndarray:
        """复现阶段 4 的排除规则，返回 doc_id 升序的候选行。"""
        if not 0 <= seed_row < len(self.doc_ids):
            raise IndexError(f"seed_row 越界：{seed_row}")
        mask = self.dedup_keep.copy()
        mask[seed_row] = False
        mask &= self.show_codes != self.show_codes[seed_row]
        mask &= self.title_codes != self.title_codes[seed_row]
        return np.flatnonzero(mask).astype(np.int64)

    def similar(
        self,
        episode_uri: str,
        scheme: str = "A",
        top_k: int = 10,
    ) -> SimilarityResult | None:
        row = self.uri_to_row.get(episode_uri)
        if row is None:
            return None
        if scheme not in self.matrices:
            raise ValueError(f"未知方案：{scheme}")
        if top_k <= 0:
            raise ValueError("top_k 必须为正整数")
        if bool(self.zero_vector[scheme][row]):
            return SimilarityResult(episode_uri, row, scheme, (), zero_vector=True)
        candidate_ids = self.candidate_ids(row)
        if candidate_ids.size == 0:
            return SimilarityResult(episode_uri, row, scheme, ())
        ranked = rank_candidates(
            self.matrices[scheme],
            seed_row=row,
            candidate_ids=candidate_ids,
            top_k=top_k,
        )
        candidates = tuple(
            SimilarityCandidate(
                doc_id=int(candidate_id),
                episode_uri=self.doc_ids[int(candidate_id)],
                score=float(score),
            )
            for candidate_id, score in zip(ranked["candidate_id"], ranked["score"])
        )
        return SimilarityResult(episode_uri, row, scheme, candidates)


def build_index(
    *,
    frame: pd.DataFrame,
    doc_ids: list[str],
    tfidf,
    theta: np.ndarray,
    w: np.ndarray,
    terms: list[str] | None = None,
) -> SimilarityIndex:
    """校验对齐并构建索引；输入错误直接抛 ``SimilarityUnavailable``。"""
    n_docs = len(doc_ids)
    if len(frame) != n_docs:
        raise SimilarityUnavailable(
            f"corpus.parquet 行数 {len(frame)} 与 doc_ids {n_docs} 不一致"
        )
    if frame["episode_uri"].tolist() != list(doc_ids):
        raise SimilarityUnavailable("corpus.parquet 的 episode_uri 顺序与 doc_ids.json 不一致")
    if frame["doc_id"].astype(int).tolist() != list(range(n_docs)):
        raise SimilarityUnavailable("corpus.parquet 的 doc_id 不是 0..n-1 连续整数")

    expected_theta = (n_docs, TOPIC_MODEL_K["lda"])
    expected_w = (n_docs, TOPIC_MODEL_K["nmf"])
    if tfidf.shape[0] != n_docs:
        raise SimilarityUnavailable(f"tfidf 行数异常：{tfidf.shape}")
    if tuple(np.asarray(theta).shape) != expected_theta:
        raise SimilarityUnavailable(f"lda_theta 形状异常：{np.asarray(theta).shape}")
    if tuple(np.asarray(w).shape) != expected_w:
        raise SimilarityUnavailable(f"nmf_W 形状异常：{np.asarray(w).shape}")
    if terms is not None and len(terms) != tfidf.shape[1]:
        raise SimilarityUnavailable(
            f"词表大小 {len(terms)} 与 tfidf 列数 {tfidf.shape[1]} 不一致"
        )

    kept_ids = dedupe_show_titles(frame)
    dedup_keep = np.zeros(n_docs, dtype=bool)
    dedup_keep[np.asarray(kept_ids, dtype=np.int64)] = True

    show_codes = pd.factorize(frame["show_uri"].fillna(""), sort=False)[0].astype(np.int32)
    title_keys = frame["episode_name"].fillna("").map(normalize_title)
    title_codes = pd.factorize(title_keys, sort=False)[0].astype(np.int32)
    del title_keys

    matrices = {
        "A": tfidf.tocsr().astype(np.float64, copy=False),
        "B": np.asarray(theta, dtype=np.float64),
        "C": np.asarray(w, dtype=np.float64),
    }
    zero_vector = {
        "A": _zero_rows(matrices["A"]),
        "B": np.abs(matrices["B"]).sum(axis=1) <= 0,
        "C": np.abs(matrices["C"]).sum(axis=1) <= 0,
    }
    return SimilarityIndex(
        doc_ids=list(doc_ids),
        matrices=matrices,
        show_codes=show_codes,
        title_codes=title_codes,
        dedup_keep=dedup_keep,
        dedup_dropped=n_docs - len(kept_ids),
        zero_vector=zero_vector,
        terms=terms,
    )


def load_terms(vocab_path: str | Path) -> list[str]:
    """从 vocab.json 读取反向词表；调用方负责只加载一次。"""
    payload = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    vocabulary = payload.get("vocabulary", {})
    return [term for term, _ in sorted(vocabulary.items(), key=lambda item: item[1])]


def resolve_run_dir(
    artifacts_dir: str | Path | None = None,
    run_id: str = STAGE3_RUN_ID,
) -> Path:
    """定位某个 run 目录；参数可以是 artifacts 根目录或 run 目录本身。"""
    if artifacts_dir is not None:
        base = Path(artifacts_dir)
    else:
        env_dir = os.getenv(PODCAST_ARTIFACTS_DIR)
        base = Path(env_dir) if env_dir else ARTIFACTS

    if (base / "corpus" / "doc_ids.json").exists():
        return base
    candidate = base / run_id
    if (candidate / "corpus" / "doc_ids.json").exists():
        return candidate
    raise SimilarityUnavailable(
        f"找不到冻结语料：尝试 {base} 与 {candidate}；"
        f"请用 --artifacts-dir 或 {PODCAST_ARTIFACTS_DIR} 指向 artifacts 根目录"
    )


class SimilarityService:
    """懒加载的相似度服务；__init__ 不读磁盘。"""

    def __init__(
        self,
        artifacts_dir: str | Path | None = None,
        run_id: str = STAGE3_RUN_ID,
    ) -> None:
        self._artifacts_dir = artifacts_dir
        self._run_id = run_id
        self._index: SimilarityIndex | None = None
        self._ready = False
        self._load_error: str | None = None
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self._ready

    def load(self) -> SimilarityIndex:
        with self._lock:
            if self._ready and self._index is not None:
                return self._index
            if self._load_error:
                raise SimilarityUnavailable(self._load_error)
            attempted = "unknown"
            try:
                run_dir = resolve_run_dir(self._artifacts_dir, self._run_id)
                attempted = str(run_dir)
                corpus_dir = run_dir / "corpus"
                model_dir = run_dir / "models"
                doc_ids = json.loads(
                    (corpus_dir / "doc_ids.json").read_text(encoding="utf-8")
                )
                frame = pd.read_parquet(corpus_dir / "corpus.parquet", columns=CORPUS_COLUMNS)
                tfidf = sparse.load_npz(corpus_dir / "tfidf.npz")
                theta = np.load(model_dir / "lda_theta.npy")
                w = np.load(model_dir / "nmf_W.npy")
                terms = load_terms(corpus_dir / "vocab.json")
                index = build_index(
                    frame=frame,
                    doc_ids=doc_ids,
                    tfidf=tfidf,
                    theta=theta,
                    w=w,
                    terms=terms,
                )
                self._index = index
                self._ready = True
                del frame, tfidf, theta, w, terms
                return index
            except SimilarityUnavailable as exc:
                self._load_error = str(exc)
                raise
            except Exception as exc:
                self._load_error = f"{attempted}: {exc}"
                raise SimilarityUnavailable(self._load_error) from exc

    def reload(self) -> SimilarityIndex:
        with self._lock:
            self._index = None
            self._ready = False
            self._load_error = None
        return self.load()

    def similar(
        self,
        episode_uri: str,
        scheme: str = "A",
        top_k: int = 10,
    ) -> SimilarityResult | None:
        return self.load().similar(episode_uri, scheme=scheme, top_k=top_k)

    def explain_pair(
        self,
        seed_uri: str,
        candidate_uri: str,
        top_n: int = 4,
    ) -> list[dict]:
        return self.load().shared_terms(seed_uri, candidate_uri, top_n=top_n)

    def status(self) -> dict:
        return {
            "ready": self._ready,
            "error": self._load_error,
            "artifacts_dir": self._artifacts_dir,
            "run_id": self._run_id,
        }

    def close(self) -> None:
        with self._lock:
            self._index = None
            self._ready = False
            gc.collect()


_default_service: SimilarityService | None = None
_default_lock = threading.Lock()


def get_default_service() -> SimilarityService:
    global _default_service
    with _default_lock:
        if _default_service is None:
            _default_service = SimilarityService()
        return _default_service
