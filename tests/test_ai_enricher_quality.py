from __future__ import annotations

from daily_news_digest.processing import ai_enricher as ai


def test_parse_json_handles_fenced_and_trailing_commas() -> None:
    raw = """
    ```json
    {"a": 1,}
    ```
    """
    parsed = ai._parse_json(raw)
    assert parsed == {"a": 1}


def test_normalize_dedupe_key_drops_date_like_numbers_and_short_tokens() -> None:
    raw = "삼성 2024 반도체 한국 IT"
    assert ai._normalize_dedupe_key(raw) == "삼성-반도체-한국"


def test_normalize_summary_lines_filters_bad_and_uses_fallback() -> None:
    title = "타이틀"
    lines = ["타이틀", "자세한 내용은", "짧다"]
    fallback = "첫 번째 문장은 충분히 길고 완전한 문장입니다. 두 번째 문장도 정보를 제공합니다."
    cleaned = ai._normalize_summary_lines(lines, title, fallback)
    assert cleaned == [
        "첫 번째 문장은 충분히 길고 완전한 문장입니다.",
        "두 번째 문장도 정보를 제공합니다.",
    ]


def test_quality_rules_warn_but_do_not_override_llm_ok() -> None:
    """코드 규칙은 경고만 남기고 LLM 의 ok 판정을 low_quality 로 바꾸지 않는다."""
    label, reason, tags = ai._apply_quality_guardrails(
        quality_label="ok",
        quality_reason="",
        quality_tags=[],
        title="제목",
        summary_lines=["짧은 문장입니다."],
        why_important="영향이 있습니다.",
    )
    assert label == "ok"
    assert reason == "정보성 기사"
    warnings = ai._quality_rule_warnings("제목", ["피해 규모는 확인되지 않았습니다."], "영향이 있습니다.")
    assert "summary_generic:확인되지" in warnings
    assert "summary_short" in warnings
    assert "why_short" in warnings


def test_llm_quality_tags_still_mark_low_quality() -> None:
    label, reason, _ = ai._apply_quality_guardrails(
        quality_label="ok",
        quality_reason="",
        quality_tags=["promo"],
        title="제목",
        summary_lines=["충분히 긴 요약 문장입니다." * 5],
        why_important="정부 정책 변화로 반도체 수출 비용이 늘어날 수 있습니다.",
    )
    assert (label, reason) == ("low_quality", "홍보성")


def test_filter_impact_signal_objects_adds_sanctions_when_evidence_present() -> None:
    items = [
        {"label": "policy", "evidence": "관세 인상 발표"},
        {"label": "sanctions", "evidence": "제재 발표"},
        {"label": "security", "evidence": "드론 공격"},
    ]
    candidates = ["policy"]
    full_text = "정부가 관세 인상 발표를 했고 제재 발표도 있었다. 드론 공격도 보고됐다."
    labels, evidence_map = ai._filter_impact_signal_objects(items, candidates, full_text)
    assert labels == ["policy", "sanctions"]
    assert evidence_map["sanctions"] == "제재 발표"
