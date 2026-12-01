"""阶段 3 预处理：分词、词性标注、小写、停用词、WordNet 词形还原。

口径见 `docs/实验协议.md` 5.1 节，顺序固定：
1. 在保留原始大小写的文本上按 ``TOKEN_PATTERN`` 分词；
2. 在原始大小写词项上做 NLTK POS 标注；
3. 词项统一小写；
4. 过滤 NLTK 英文停用词（另补 ``us``）；
5. 对映射到 WordNet 词性（n/v/a/r）的词按该词性做词形还原；
   其余词性保留小写原词；还原结果少于 2 个字符时保留小写原词。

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
STOPWORDS_EXTRA: frozenset[str] = frozenset({"us"})

NLTK_REQUIRED = (
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
)


@lru_cache(maxsize=1)
def get_stopwords() -> frozenset[str]:
    """NLTK 英文停用词 + 补充的 ``us``。"""
    return frozenset(stopwords.words("english")) | STOPWORDS_EXTRA


@lru_cache(maxsize=1)
def get_lemmatizer() -> WordNetLemmatizer:
    return WordNetLemmatizer()


def ensure_nltk_data() -> None:
    """一次性检查阶段 3 所需的三类 NLTK 数据，缺失时给出可执行提示。"""
    missing: list[str] = []
    for path, package in NLTK_REQUIRED:
        try:
            nltk.data.find(path)
        except LookupError:
            missing.append(package)
    if missing:
        raise RuntimeError(
            "缺少 NLTK 数据："
            + ", ".join(missing)
            + "；请先运行 .venv/bin/python scripts/setup_nltk.py"
        )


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


def tokenize(text: str | None) -> list[str]:
    """返回保留原始大小写的词项；不做小写或停用词过滤。"""
    return _TOKEN_RE.findall(text or "")


def analyze_tokens(tokens: Sequence[str]) -> list[str]:
    """对原始大小写词项做 POS 标注，再小写、过滤停用词、按词性还原。"""
    if not tokens:
        return []
    tagged = nltk.pos_tag(list(tokens))
    stops = get_stopwords()
    lemmatizer = get_lemmatizer()
    out: list[str] = []
    for word, tag in tagged:
        lower = word.lower()
        if lower in stops:
            continue
        wn_pos = penn_to_wordnet(tag)
        if wn_pos is None:
            # 代词、限定词等不是 WordNet 支持的内容词性，保留小写原词。
            out.append(lower)
            continue
        lemma = lemmatizer.lemmatize(lower, wn_pos)
        # 词项模式要求至少 2 个字符，还原结果过短时保留小写原词。
        out.append(lemma if len(lemma) >= 2 else lower)
    return out


def analyze(text: str | None) -> list[str]:
    """单文档完整预处理。"""
    return analyze_tokens(tokenize(text))


def analyze_texts(texts: Iterable[str], show_progress: bool = True) -> list[list[str]]:
    """批量预处理；先确认 NLTK 数据齐全，避免长任务中途失败。"""

    ensure_nltk_data()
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
