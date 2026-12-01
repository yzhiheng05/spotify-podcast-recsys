"""阶段 3 预处理：小写、词项正则、NLTK 停用词、WordNet 词形还原。

口径见 `docs/实验协议.md` 5.1 节：
- 小写；
- 英文停用词（NLTK）；
- WordNet 词形还原（按 NLTK 词性标注映射到 WordNet 词性）；
- 词项模式 ``(?u)\\b[a-zA-Z][a-zA-Z0-9\\-]+\\b``，保留字母、数字与连字符，
  纯标点与单字符词项被排除。

本模块只负责“文本 -> 词项列表”，向量化参数（min_df/max_df/norm 等）在
``vectorize.py`` 中设置，保证三种表示共用同一词表。
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterable, Sequence

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# 与实验协议 5.1 完全一致
TOKEN_PATTERN = r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]+\b"
_TOKEN_RE = re.compile(TOKEN_PATTERN)

# NLTK 英文停用词遗漏了第一人称复数宾格代词 "us"；若不补充，WordNet 会把
# "us" 还原成字母 "u"，在主题词里形成伪词项。该补充写入实验协议 5.1。
STOPWORDS: frozenset[str] = frozenset(stopwords.words("english")) | {"us"}
_LEMMATIZER = WordNetLemmatizer()


def penn_to_wordnet(tag: str) -> str | None:
    """把 Penn Treebank 词性标签映射为 WordNet 词性；无对应则返回 None。"""
    if tag.startswith("J"):
        return "a"
    if tag.startswith("V"):
        return "v"
    if tag.startswith("N"):
        return "n"
    if tag.startswith("R"):
        return "r"
    return None


def basic_tokens(text: str | None) -> list[str]:
    """小写 + 词项正则 + 停用词过滤；此时尚未做词形还原。"""
    tokens = [t for t in _TOKEN_RE.findall((text or "").lower()) if t not in STOPWORDS]
    return tokens


def analyze_tokens(tokens: Sequence[str]) -> list[str]:
    """对已过滤的原始词项做 POS 标注与 WordNet 词形还原。"""
    if not tokens:
        return []
    tagged = nltk.pos_tag(list(tokens))
    out: list[str] = []
    for word, tag in tagged:
        wn_pos = penn_to_wordnet(tag)
        if wn_pos is None:
            # 代词、限定词等不是 WordNet 支持的内容词性，保留原词；
            # 否则默认按名词还原会把 "us" 变成 "u"。
            out.append(word)
            continue
        lemma = _LEMMATIZER.lemmatize(word, wn_pos)
        # 词项模式要求至少 2 个字符，还原结果过短时保留原词
        out.append(lemma if len(lemma) >= 2 else word)
    return out


def analyze(text: str | None) -> list[str]:
    """单文档完整预处理。"""
    return analyze_tokens(basic_tokens(text))


@lru_cache(maxsize=1)
def _tagger_available() -> bool:
    """确认 POS 标注器数据已安装；缺数据时直接报错，避免静默降级。"""
    try:
        nltk.pos_tag(["check"])
        return True
    except LookupError as exc:  # pragma: no cover - 环境问题
        raise RuntimeError(
            "缺少 NLTK 词性标注数据 averaged_perceptron_tagger_eng；"
            "请先安装 NLTK 数据后再构建语料。"
        ) from exc


def analyze_texts(texts: Iterable[str], show_progress: bool = True) -> list[list[str]]:
    """批量预处理。"""

    _tagger_available()
    items = list(texts)
    if show_progress:
        try:
            from tqdm import tqdm

            iterator: Iterable[str] = tqdm(items, desc="preprocess", unit="doc")
        except Exception:  # pragma: no cover - tqdm 缺失时退回普通循环
            iterator = items
    else:
        iterator = items
    return [analyze(text) for text in iterator]
