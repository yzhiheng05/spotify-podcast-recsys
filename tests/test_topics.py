"""阶段 3 主题模型测试：形状、归一化、确定性与产物格式。"""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy import sparse

from src.podcast.text.topics import (
    build_dictionary,
    compute_coherence,
    fit_lda,
    fit_nmf,
    lda_document_vectors,
    nmf_document_vectors,
    save_episode_topics,
    top_documents,
    top_term_rows,
)
from src.podcast.text.vectorize import build_matrices, l1_normalize

SEED = 20261201

TOY = [
    ["apple", "banana", "apple", "carrot"],
    ["banana", "carrot", "durian"],
    ["apple", "apple", "carrot"],
    ["durian", "elderberry", "fig"],
    ["fig", "grape", "honey"],
    ["grape", "honey", "apple"],
]


@pytest.fixture(scope="module")
def toy():
    m = build_matrices(TOY, min_df=1, max_df=1.0)
    return m


def test_lda_shapes_and_theta_row_sums(toy):
    model = fit_lda(toy.counts, k=3, random_state=SEED, max_iter=5)
    assert model.components_.shape == (3, len(toy.terms))
    theta = lda_document_vectors(model, toy.counts)
    assert theta.shape == (len(TOY), 3)
    assert np.allclose(theta.sum(axis=1), 1.0, atol=1e-6)
    assert (theta >= 0).all()


def test_nmf_shapes_nonnegative_and_reconstruction(toy):
    model = fit_nmf(toy.tfidf, k=2, random_state=SEED, max_iter=100)
    assert model.components_.shape == (2, len(toy.terms))
    w = nmf_document_vectors(model, toy.tfidf)
    assert w.shape == (len(TOY), 2)
    assert (w >= 0).all() and (model.components_ >= 0).all()
    assert np.isfinite(model.reconstruction_err_)


def test_models_deterministic_with_fixed_seed(toy):
    a = fit_lda(toy.counts, k=2, random_state=SEED, max_iter=5)
    b = fit_lda(toy.counts, k=2, random_state=SEED, max_iter=5)
    np.testing.assert_allclose(a.components_, b.components_)

    c = fit_nmf(toy.tfidf, k=2, random_state=SEED, max_iter=100)
    d = fit_nmf(toy.tfidf, k=2, random_state=SEED, max_iter=100)
    np.testing.assert_allclose(c.components_, d.components_)


def test_top_documents_orders_by_weight():
    weights = np.array([[0.1, 0.9], [0.8, 0.2], [0.3, 0.0]])
    reps = top_documents(weights, n_top=2, min_value=0.0)
    assert reps[0][0][0] == 1  # 主题 0 最高是文档 1
    assert reps[1][0][0] == 0  # 主题 1 最高是文档 0


def test_build_dictionary_restricted_to_vocabulary():
    d = build_dictionary(TOY, vocabulary={"apple", "banana"})
    assert set(d.token2id) == {"apple", "banana"}


def test_compute_coherence_rejects_u_mass():
    with pytest.raises(ValueError):
        compute_coherence([["apple", "banana"]], TOY, coherence="u_mass")


def test_top_term_rows_weight_share_uses_full_row_sum():
    components = np.array([[2.0, 1.0, 1.0]])
    rows = top_term_rows("lda", 1, components, ["a", "b", "c"], n_top=2)
    assert [r["term"] for r in rows] == ["a", "b"]
    assert rows[0]["weight_share"] == pytest.approx(2.0 / 4.0)
    assert rows[1]["weight_share"] == pytest.approx(1.0 / 4.0)


def test_save_episode_topics_npy_columns_and_npz_no_pickle(tmp_path):
    theta = np.array([[0.6, 0.4], [0.5, 0.5], [0.7, 0.3]])
    w = np.array([[0.2, 0.3, 0.5], [0.1, 0.1, 0.8], [0.4, 0.4, 0.2]])
    doc_ids = ["ep:1", "ep:2", "ep:3"]
    columns = save_episode_topics(tmp_path, theta, w, doc_ids, lda_k=2, nmf_k=3)

    combined = np.load(tmp_path / "episode_topics.npy")
    assert combined.shape == (3, 5)
    assert combined.dtype == np.float32

    npz = np.load(tmp_path / "episode_topics.npz", allow_pickle=False)
    assert npz["doc_ids"].shape == (3,)
    assert npz["doc_ids"].dtype.kind == "U"
    assert int(npz["lda_k"]) == 2 and int(npz["nmf_k"]) == 3

    stored = json.loads((tmp_path / "episode_topics_columns.json").read_text("utf-8"))
    assert stored == columns
    assert stored["lda"] == {"start": 0, "stop": 2}
    assert stored["nmf"] == {"start": 2, "stop": 5}
    assert stored["doc_order"] == "corpus/doc_ids.json"
