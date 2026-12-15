from __future__ import annotations

import pytest

from daily_news_digest.processing.prompts.digest_prompt import SYSTEM_PROMPT

REQUIRED = [
    # 출력 스키마 필드 (ai_enricher가 읽는 키)
    "title_ko", "summary_lines", "why_important", "importance_rationale", "dedupe_key",
    "importance_score", "impact_signals", "category_label", "quality_label", "quality_reason", "quality_tags",
    # impact signal 라벨 (validators가 허용하는 값)
    "policy", "sanctions", "capex", "infra", "security", "earnings", "market-demand",
    # 카테고리 12종
    "경제", "산업", "기술", "금융", "정책", "국제", "사회", "라이프", "헬스", "환경", "에너지", "모빌리티",
    # 품질 태그
    "clickbait", "promo", "opinion", "event", "report", "entertainment", "crime", "local", "emotion",
    # 코드/검증기가 기대하는 고정 문구
    "low_quality", "정보 부족", "근거:", "ImpactSignalCandidates", "~입니다/~합니다",
    # 범위·한정어 보존 규칙 (과장·일반화 방지)
    "일부", "Faithfulness",
]


@pytest.mark.parametrize("token", REQUIRED)
def test_prompt_keeps_required_tokens(token: str) -> None:
    assert token in SYSTEM_PROMPT


def test_prompt_stays_compact() -> None:
    # 매 호출 반복 전송되는 비용 — 무심코 다시 커지지 않도록
    assert len(SYSTEM_PROMPT) <= 6000
