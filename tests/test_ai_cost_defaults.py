from __future__ import annotations

import importlib


def test_pipeline_stage_ai_is_off_by_default(monkeypatch) -> None:
    """파이프라인 앞단 AI(후보 전체 중요도 평가·임베딩 중복 제거)는 비용 때문에 기본 비활성."""
    monkeypatch.delenv("AI_IMPORTANCE_ENABLED", raising=False)
    monkeypatch.delenv("AI_SEMANTIC_DEDUPE_ENABLED", raising=False)
    from daily_news_digest.core import config

    config = importlib.reload(config)
    assert config.AI_IMPORTANCE_ENABLED is False
    assert config.AI_SEMANTIC_DEDUPE_ENABLED is False


def test_ai_input_is_capped_at_3000_chars(monkeypatch) -> None:
    monkeypatch.delenv("AI_INPUT_MAX_CHARS", raising=False)
    from daily_news_digest.processing import ai_enricher

    ai_enricher = importlib.reload(ai_enricher)
    assert len(ai_enricher._pick_ai_input_text("가" * 5000)) == 3000


def test_pipeline_ai_functions_import_cleanly() -> None:
    """import 실패로 AI 단계가 '조용히' 꺼지지 않고, 설정으로만 켜고 끄도록 한다."""
    from daily_news_digest.processing import pipeline

    assert pipeline.enrich_item_with_ai is not None
    assert pipeline.get_embedding is not None
