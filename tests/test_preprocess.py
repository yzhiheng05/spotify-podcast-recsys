"""阶段 3 预处理口径测试：标注顺序、小写、停用词与词形还原。"""

from __future__ import annotations

import pytest

from src.podcast.text import preprocess
from src.podcast.text.preprocess import analyze, ensure_nltk_data, tokenize


def test_tokenize_preserves_original_case():
    assert tokenize("US Officials Met Apple") == ["US", "Officials", "Met", "Apple"]


def test_pos_tag_receives_cased_tokens_before_lowercasing(monkeypatch):
    seen: list[list[str]] = []

    def fake_pos_tag(tokens):
        seen.append(list(tokens))
        return [(t, "NN") for t in tokens]

    monkeypatch.setattr(preprocess.nltk, "pos_tag", fake_pos_tag)
    analyze("US Officials Met Apple")
    assert seen == [["US", "Officials", "Met", "Apple"]]


def test_analyze_lowercases_then_drops_stopwords():
    tokens = analyze("The episodes were running quickly")
    assert "episode" in tokens
    assert "run" in tokens
    assert all(t == t.lower() for t in tokens)
    assert "the" not in tokens
    assert "were" not in tokens


def test_analyze_drops_us_country_and_pronoun():
    # 国家代码 US 与代詞 us 小写后都命中停用词，不能变成字母 u
    tokens = analyze("US officials met us")
    assert "us" not in tokens
    assert "u" not in tokens
    assert "official" in tokens


def test_analyze_keeps_proper_noun_lemma():
    tokens = analyze("The Americans voted")
    assert "american" in tokens
    assert "vote" in tokens


def test_analyze_keeps_short_lemma_surface_form():
    tokens = analyze("CS go")
    assert "c" not in tokens
    assert "cs" in tokens


def test_analyze_keeps_hyphenated_and_alnum():
    tokens = analyze("covid-19 and AI2 update")
    assert "covid-19" in tokens
    assert "ai2" in tokens
    assert "update" in tokens


def test_analyze_empty():
    assert analyze("") == []
    assert analyze(None) == []


def test_ensure_nltk_data_reports_all_missing(monkeypatch):
    def fake_find(_path):
        raise LookupError("missing")

    monkeypatch.setattr(preprocess.nltk.data, "find", fake_find)
    with pytest.raises(RuntimeError) as excinfo:
        ensure_nltk_data()
    message = str(excinfo.value)
    for package in ("stopwords", "wordnet", "averaged_perceptron_tagger_eng"):
        assert package in message
    assert "scripts/setup_nltk.py" in message
