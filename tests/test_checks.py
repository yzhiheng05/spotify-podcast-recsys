"""阶段 3 校验与运行防护测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.podcast.config import prepare_run_dir
from src.podcast.text import checks
from src.podcast.text.checks import (
    assert_corpus_frame,
    assert_matrices,
    validate_corpus_stats,
    verify_lda,
    verify_nmf,
)
from src.podcast.text.vectorize import build_matrices


def _frame(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "episode_uri": [f"ep:{i}" for i in range(n)],
            "model_text": [f"text number {i}" for i in range(n)],
            "is_recommendable": [1] * n,
            "doc_id": np.arange(n, dtype=np.int64),
        }
    )


def test_prepare_run_dir_refuses_nonempty(tmp_path, monkeypatch):
    monkeypatch.setattr("src.podcast.config.ARTIFACTS", tmp_path)
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "file").write_text("data")
    with pytest.raises(FileExistsError):
        prepare_run_dir("x")


def test_prepare_run_dir_allows_empty_or_force(tmp_path, monkeypatch):
    monkeypatch.setattr("src.podcast.config.ARTIFACTS", tmp_path)
    (tmp_path / "empty").mkdir()
    assert prepare_run_dir("empty") == tmp_path / "empty"

    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "file").write_text("data")
    assert prepare_run_dir("full", force=True) == tmp_path / "full"


def test_assert_corpus_frame_full_count_guard():
    df = _frame(3)
    out = assert_corpus_frame(df, limit=None, expected_docs=3)
    assert out["n_rows"] == 3
    with pytest.raises(RuntimeError):
        assert_corpus_frame(df, limit=None)  # 默认期望 59,183


@pytest.mark.parametrize(
    "mutate",
    [
        lambda df: df.assign(episode_uri=["ep:0", "ep:0", "ep:2"]),
        lambda df: df.assign(episode_uri=[None, "ep:1", "ep:2"]),
        lambda df: df.assign(model_text=[None, "b", "c"]),
        lambda df: df.assign(is_recommendable=[1, 0, 1]),
    ],
)
def test_assert_corpus_frame_rejects_bad_rows(mutate):
    with pytest.raises(RuntimeError):
        assert_corpus_frame(mutate(_frame(3)), limit=None, expected_docs=3)


def test_assert_matrices_unit_norm_and_vocab_columns():
    matrices = build_matrices(
        [["a", "b"], ["a", "c"], ["a", "b", "c"]], min_df=1, max_df=1.0
    )
    out = assert_matrices(matrices.counts, matrices.tfidf, matrices.terms, 3)
    assert out["columns_match_vocab"] is True
    assert out["tfidf_row_norm_max_abs_error"] <= 1e-6


def test_assert_matrices_rejects_nonunit_row():
    matrices = build_matrices(
        [["a", "b"], ["a", "c"], ["a", "b", "c"]], min_df=1, max_df=1.0
    )
    bad = matrices.tfidf.tolil()
    bad[0] = bad[0] * 2
    with pytest.raises(RuntimeError):
        assert_matrices(matrices.counts, bad.tocsr(), matrices.terms, 3)


def test_validate_corpus_stats_refuses_partial():
    stats = {
        "schema_version": 2,
        "run_id": "r",
        "partial": True,
        "frozen": False,
        "n_docs": 5000,
    }
    with pytest.raises(SystemExit):
        validate_corpus_stats(stats, expected_run_id="r")


def test_validate_corpus_stats_allow_partial():
    stats = {
        "schema_version": 2,
        "run_id": "r",
        "partial": True,
        "frozen": False,
        "n_docs": 5000,
    }
    out = validate_corpus_stats(
        stats, allow_partial=True, expected_run_id="r", expected_docs=5000
    )
    assert out["partial"] is True


def test_validate_corpus_stats_refuses_legacy_stats():
    with pytest.raises(SystemExit):
        validate_corpus_stats({"run_id": "r", "partial": False, "frozen": True})


def test_verify_lda_and_nmf_reject_bad_arrays():
    good = np.array([[0.5, 0.5], [0.2, 0.8]])
    assert verify_lda(good, k=2, n_docs=2)["shape_ok"] is True
    with pytest.raises(RuntimeError):
        verify_lda(np.array([[0.9, 0.9], [0.2, 0.8]]), k=2, n_docs=2)

    w = np.array([[0.5, 0.5], [0.2, 0.8]])
    h = np.array([[0.1, 0.2], [0.3, 0.4]])
    assert verify_nmf(w, h, k=2, n_docs=2, vocab_size=2)["nonnegative"] is True
    with pytest.raises(RuntimeError):
        verify_nmf(w, -h, k=2, n_docs=2, vocab_size=2)


def test_isclose_metric():
    assert checks.isclose_metric(1.0, 1.0 + 1e-9)
    assert not checks.isclose_metric(1.0, 1.1)
    assert not checks.isclose_metric(None, 1.0)
