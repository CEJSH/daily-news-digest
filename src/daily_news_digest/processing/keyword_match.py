"""제외 키워드 매칭.

단순 부분 문자열 매칭은 "report"가 "reports"/"reporter"에, "trial"이 "industrial"에,
"actor"가 "factor"에 걸리는 등 정상 기사를 대량으로 버렸다.
- 영문 키워드: 단어 경계로만 매칭한다.
- 한글 키워드: 조사가 붙으므로 부분 문자열로 매칭하되, KEYWORD_ALLOW_PHRASES 에 있는
  정상 표현(예: "할인율", "권리 행사", "스타트업")은 먼저 지운 뒤 검사한다.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterable

from daily_news_digest.core.constants import KEYWORD_ALLOW_PHRASES

_ASCII_RE = re.compile(r"^[\x00-\x7f]+$")


@lru_cache(maxsize=32)
def _compile(keywords: tuple[str, ...]) -> tuple[re.Pattern[str] | None, tuple[str, ...]]:
    ascii_parts: list[str] = []
    other: list[str] = []
    for kw in keywords:
        kw = (kw or "").strip().lower()
        if not kw:
            continue
        if _ASCII_RE.match(kw):
            ascii_parts.append(r"(?<![a-z0-9])" + re.escape(kw) + r"(?![a-z0-9])")
        else:
            other.append(kw)
    pattern = re.compile("|".join(ascii_parts)) if ascii_parts else None
    return pattern, tuple(other)


@lru_cache(maxsize=1)
def _allow_re() -> re.Pattern[str] | None:
    phrases = sorted({p.lower() for p in KEYWORD_ALLOW_PHRASES if p}, key=len, reverse=True)
    if not phrases:
        return None
    return re.compile("|".join(re.escape(p) for p in phrases))


def strip_allowed_phrases(text: str) -> str:
    allow = _allow_re()
    lowered = (text or "").lower()
    return allow.sub(" ", lowered) if allow else lowered


def find_keyword(text: str, keywords: Iterable[str]) -> str | None:
    """text 에서 처음 걸리는 제외 키워드를 반환 (없으면 None)."""
    pattern, others = _compile(tuple(keywords))
    cleaned = strip_allowed_phrases(text)
    if pattern is not None:
        m = pattern.search(cleaned)
        if m:
            return m.group(0)
    for kw in others:
        if kw in cleaned:
            return kw
    return None


def contains_keyword(text: str, keywords: Iterable[str]) -> bool:
    return find_keyword(text, keywords) is not None
