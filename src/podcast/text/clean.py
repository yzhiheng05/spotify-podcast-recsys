"""文本清洗：HTML、URL、广告模板、句子频次去模板。

规则与 docs/实验协议.md 第 4 节一致。清洗函数保持纯函数，便于测试与阶段 3 复用。
"""

from __future__ import annotations

import html
import re
from collections import Counter
from typing import Iterable

URL_RE = re.compile(
    r"(https?://\S+|www\.\S+|\b[a-z0-9\-]+\.(?:com|fm|org|net|io|co)\b)",
    re.IGNORECASE,
)
TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
LANG_RE = re.compile(r"'([^']*)'")
TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]+")

AD_PATTERNS = [
    re.compile(r"adchoices", re.IGNORECASE),
    re.compile(r"ad choices", re.IGNORECASE),
    re.compile(r"acast\.com/privacy", re.IGNORECASE),
    re.compile(r"art19\.com/privacy", re.IGNORECASE),
    re.compile(r"megaphone\.fm", re.IGNORECASE),
    re.compile(r"privacy policy", re.IGNORECASE),
    re.compile(r"sponsored by", re.IGNORECASE),
    re.compile(r"this episode is sponsored", re.IGNORECASE),
    re.compile(r"hosted on acast", re.IGNORECASE),
    # 节目自身的推广语：订阅、通讯、社交账号、会员
    re.compile(r"\bsubscribe\b", re.IGNORECASE),
    re.compile(r"\bnewsletter\b", re.IGNORECASE),
    re.compile(r"follow us on", re.IGNORECASE),
    re.compile(r"send (us )?(your )?feedback", re.IGNORECASE),
    re.compile(r"get in touch", re.IGNORECASE),
    re.compile(r"support the show", re.IGNORECASE),
    re.compile(r"become a member", re.IGNORECASE),
    re.compile(r"\bpatreon\b", re.IGNORECASE),
    re.compile(r"\bmerch\b", re.IGNORECASE),
    re.compile(r"(instagram|twitter|tiktok|facebook|youtube)\.com", re.IGNORECASE),
    # 求好评、求评分
    re.compile(r"five[- ]star", re.IGNORECASE),
    re.compile(r"leave (us )?a review", re.IGNORECASE),
    re.compile(r"rate (us|the show)", re.IGNORECASE),
    re.compile(r"review (us|the show)", re.IGNORECASE),
]


def parse_languages(raw: str | None) -> list[str]:
    """从 `['en-US']` 这类字符串中提取语言标签。"""
    if not raw:
        return []
    return [m.group(1).strip() for m in LANG_RE.finditer(raw) if m.group(1).strip()]


def is_english(tags: Iterable[str]) -> bool:
    """宽口径：任一标签为 en 或以 en- 开头。"""
    return any(t.lower() == "en" or t.lower().startswith("en-") for t in tags)


def primary_language(tags: Iterable[str]) -> str | None:
    for tag in tags:
        return tag
    return None


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT_RE.split(text) if s.strip()]


def normalize_sentence(sentence: str) -> str:
    """用于频次比较：小写、压缩空白、去首尾标点。"""
    return WS_RE.sub(" ", sentence.lower()).strip(" .!?;:")


def clean_description(text: str | None) -> str:
    """HTML 反转义、去标签、去 URL、按句删除广告模板。"""
    if not text:
        return ""
    text = html.unescape(text)
    text = TAG_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    kept = [s for s in split_sentences(text) if not any(p.search(s) for p in AD_PATTERNS)]
    return WS_RE.sub(" ", " ".join(kept)).strip()


def remove_frequent_sentences(
    texts: list[str], min_count: int = 50, min_len: int = 20
) -> tuple[list[str], dict]:
    """删除在语料中出现 >= min_count 次的完全重复句子。

    返回清洗后的文本列表与统计。频次按 normalize_sentence 后的字符串计。
    """
    counter: Counter[str] = Counter()
    for text in texts:
        for sentence in split_sentences(text):
            key = normalize_sentence(sentence)
            if len(key) >= min_len:
                counter[key] += 1

    templates = {key for key, count in counter.items() if count >= min_count}
    out: list[str] = []
    for text in texts:
        kept = [
            sentence
            for sentence in split_sentences(text)
            if normalize_sentence(sentence) not in templates
        ]
        out.append(WS_RE.sub(" ", " ".join(kept)).strip())

    stats = {
        "min_count": min_count,
        "min_len": min_len,
        "template_sentences": len(templates),
        "top_repeated_sentences": [
            {"count": count, "sentence": key[:160]}
            for key, count in counter.most_common(20)
        ],
    }
    return out, stats


def build_model_text(title: str | None, description_clean: str | None) -> str:
    """建模文本 = 标题 + 清洗后简介；不做标题加权。"""
    return WS_RE.sub(" ", f"{title or ''} {description_clean or ''}").strip()


def token_count(text: str) -> int:
    return len(TOKEN_RE.findall(text or ""))


def normalize_title(title: str | None) -> str:
    """标题规范化：小写、去非字母数字、压缩空白。用于明显重复判断。"""
    if not title:
        return ""
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()
