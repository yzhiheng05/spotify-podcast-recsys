"""阶段 3 预处理与向量化的口径测试。"""

from __future__ import annotations

import numpy as np

from src.podcast.text.preprocess import analyze, basic_tokens
from src.podcast.text.vectorize import build_matrices, l1_normalize, row_norms


def test_basic_tokens_drops_stopwords_and_lowercases():
    tokens = basic_tokens("The Episodes are RUNNING fast!")
    assert tokens == ["episodes", "running", "fast"]


def test_basic_tokens_keeps_hyphenated_and_alnum():
    tokens = basic_tokens("COVID-19 and AI2 update, !!!")
    assert "covid-19" in tokens
    assert "ai2" in tokens


def test_analyze_lemmatizes_nouns_and_verbs():
    tokens = analyze("The episodes were running quickly")
    assert "episode" in tokens
    assert "run" in tokens
    assert all(t == t.lower() for t in tokens)


def test_analyze_empty():
    assert analyze("") == []
    assert analyze(None) == []


def test_analyze_does_not_turn_us_into_letter_u():
    tokens = analyze("join us for the show")
    assert "u" not in tokens
    assert "us" not in tokens  # 已补入停用词


def test_analyze_keeps_short_lemma_surface_form():
    # "cs" 常被标注为复数名词并把还原结果压成单字符；应保留原词
    tokens = analyze("CS go")
    assert "c" not in tokens


def test_matrices_share_vocabulary_and_l2_norm():
    tokenized = [
        ["alpha", "beta"],
        ["alpha", "gamma"],
        ["alpha", "beta", "gamma"],
    ]
    matrices = build_matrices(tokenized, min_df=1, max_df=1.0)
    assert matrices.counts.shape == matrices.tfidf.shape == (3, 3)
    assert matrices.counts.shape[1] == len(matrices.vocabulary)
    assert np.allclose(row_norms(matrices.tfidf), 1.0)
    assert matrices.terms.tolist() == ["alpha", "beta", "gamma"]


def test_l1_normalize_rows_sum_to_one():
    arr = np.array([[1.0, 1.0], [0.0, 0.0], [2.0, 6.0]])
    out = l1_normalize(arr)
    assert np.allclose(out.sum(axis=1), [1.0, 0.0, 1.0])
    assert (out >= 0).all()
