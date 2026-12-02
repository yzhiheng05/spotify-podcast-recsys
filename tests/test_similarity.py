"""任意单集相似度服务的离线测试。"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src.podcast.api.similarity import (
    SimilarityUnavailable,
    build_index,
)
from src.podcast.recommend.rank import apply_exclusions


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "doc_id": list(range(6)),
            "episode_uri": [f"u{i}" for i in range(6)],
            "show_uri": ["s0", "s0", "s1", "s1", "s2", "s2"],
            "episode_name": ["Alpha", "Alpha", "Alpha", "Beta", "Gamma", "Delta"],
            "release_date": [date(2026, 1, i + 1) for i in range(6)],
            "first_seen": [date(2026, 1, i + 1) for i in range(6)],
        }
    )


def _matrices():
    a = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ]
    )
    b = np.zeros((6, 15))
    b[0, :2] = [0.5, 0.5]
    b[1, :2] = [0.5, 0.5]
    b[2, :2] = [0.9, 0.1]
    b[3, 2] = 1.0
    b[4, 0] = 1.0
    b[5, 1] = 1.0
    c = np.zeros((6, 20))
    c[0, :2] = [0.5, 0.5]
    c[1, :2] = [0.5, 0.5]
    c[2, :2] = [0.1, 0.9]
    c[3, 2] = 1.0
    c[4, 2] = 1.0
    c[5, 0] = 1.0
    return sparse.csr_matrix(a), b, c


def _index():
    tfidf, theta, w = _matrices()
    frame = _frame()
    return build_index(
        frame=frame,
        doc_ids=frame["episode_uri"].tolist(),
        tfidf=tfidf,
        theta=theta,
        w=w,
    )


def test_precomputed_exclusions_match_apply_exclusions() -> None:
    frame = _frame()
    index = _index()
    assert index.dedup_dropped == 1
    for row in range(len(frame)):
        expected = sorted(apply_exclusions(frame, seed_doc_id=row))
        assert index.candidate_ids(row).tolist() == expected


def test_similar_excludes_self_same_show_and_same_title() -> None:
    result = _index().similar("u0", scheme="A", top_k=10)
    assert result is not None
    assert [item.episode_uri for item in result.candidates] == ["u3", "u4", "u5"]
    assert all(item.episode_uri not in {"u0", "u1", "u2"} for item in result.candidates)


def test_tie_break_uses_doc_id_ascending() -> None:
    result = _index().similar("u0", scheme="A", top_k=3)
    uris = [item.episode_uri for item in result.candidates]
    assert uris == ["u3", "u4", "u5"]


def test_scheme_selects_different_matrix() -> None:
    index = _index()
    top_a = index.similar("u0", scheme="A", top_k=1).candidates[0].episode_uri
    top_b = index.similar("u0", scheme="B", top_k=1).candidates[0].episode_uri
    assert top_a == "u3"
    assert top_b == "u4"


def test_cosine_not_dot_for_l1_rows() -> None:
    frame = pd.DataFrame(
        {
            "doc_id": [0, 1],
            "episode_uri": ["q0", "q1"],
            "show_uri": ["s0", "s1"],
            "episode_name": ["Q0", "Q1"],
            "release_date": [date(2026, 1, 1), date(2026, 1, 2)],
            "first_seen": [date(2026, 1, 1), date(2026, 1, 2)],
        }
    )
    theta = np.zeros((2, 15))
    theta[0, 0] = 1.0
    theta[1, :2] = [0.5, 0.5]
    w = np.zeros((2, 20))
    w[0, 0] = 1.0
    w[1, :2] = [0.5, 0.5]
    index = build_index(
        frame=frame,
        doc_ids=["q0", "q1"],
        tfidf=sparse.csr_matrix(np.eye(2)),
        theta=theta,
        w=w,
    )
    result = index.similar("q0", scheme="B", top_k=1)
    assert result.candidates[0].score == pytest.approx(0.5 / np.sqrt(0.5))


def test_unknown_uri_returns_none() -> None:
    assert _index().similar("missing", scheme="A") is None


def test_zero_vector_seed_returns_no_candidates() -> None:
    tfidf, theta, w = _matrices()
    theta[4] = 0.0
    frame = _frame()
    index = build_index(
        frame=frame,
        doc_ids=frame["episode_uri"].tolist(),
        tfidf=tfidf,
        theta=theta,
        w=w,
    )
    result = index.similar("u4", scheme="B", top_k=10)
    assert result is not None
    assert result.zero_vector is True
    assert result.candidates == ()


def test_top_k_truncation() -> None:
    result = _index().similar("u0", scheme="A", top_k=2)
    assert len(result.candidates) == 2


def test_build_index_rejects_misaligned_inputs() -> None:
    frame = _frame()
    tfidf, theta, w = _matrices()
    with pytest.raises(SimilarityUnavailable):
        build_index(
            frame=frame,
            doc_ids=list(reversed(frame["episode_uri"].tolist())),
            tfidf=tfidf,
            theta=theta,
            w=w,
        )
    with pytest.raises(SimilarityUnavailable):
        build_index(
            frame=frame,
            doc_ids=frame["episode_uri"].tolist(),
            tfidf=tfidf,
            theta=theta[:, :14],
            w=w,
        )
    with pytest.raises(SimilarityUnavailable):
        build_index(
            frame=frame,
            doc_ids=frame["episode_uri"].tolist(),
            tfidf=tfidf,
            theta=theta,
            w=w[:, :19],
        )
    with pytest.raises(SimilarityUnavailable):
        build_index(
            frame=frame,
            doc_ids=frame["episode_uri"].tolist(),
            tfidf=tfidf,
            theta=theta,
            w=w,
            terms=["only-one"],
        )


def test_shared_terms_orders_by_product_and_ties_by_column() -> None:
    tfidf, theta, w = _matrices()
    frame = _frame()
    terms = ["alpha", "beta", "gamma"]
    index = build_index(
        frame=frame,
        doc_ids=frame["episode_uri"].tolist(),
        tfidf=tfidf,
        theta=theta,
        w=w,
        terms=terms,
    )
    shared = index.shared_terms("u0", "u3", top_n=3)
    assert [item["term"] for item in shared] == ["alpha"]
    assert shared[0]["seed_weight"] == pytest.approx(1.0)
    assert shared[0]["candidate_weight"] == pytest.approx(0.8)
    assert shared[0]["score"] == pytest.approx(0.8)


def test_shared_terms_missing_uri_or_vocab() -> None:
    tfidf, theta, w = _matrices()
    frame = _frame()
    no_vocab = build_index(
        frame=frame,
        doc_ids=frame["episode_uri"].tolist(),
        tfidf=tfidf,
        theta=theta,
        w=w,
    )
    assert no_vocab.shared_terms("u0", "u3") == []

    with_vocab = build_index(
        frame=frame,
        doc_ids=frame["episode_uri"].tolist(),
        tfidf=tfidf,
        theta=theta,
        w=w,
        terms=["alpha", "beta", "gamma"],
    )
    assert with_vocab.shared_terms("u0", "missing") == []
    assert with_vocab.shared_terms("u0", "u4") == []


def test_shared_terms_top_n_truncation() -> None:
    tfidf, theta, w = _matrices()
    frame = _frame()
    index = build_index(
        frame=frame,
        doc_ids=frame["episode_uri"].tolist(),
        tfidf=tfidf,
        theta=theta,
        w=w,
        terms=["alpha", "beta", "gamma"],
    )
    assert len(index.shared_terms("u0", "u3", top_n=1)) == 1
    assert index.shared_terms("u0", "u3", top_n=0) == []
