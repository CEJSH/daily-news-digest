"""종합 브리핑 확장(사회·헬스·환경) 회귀 테스트."""
from __future__ import annotations

import pytest

from daily_news_digest.core.config import RSS_SOURCES
from daily_news_digest.processing.constants import DEFAULT_TOP_MIX_MIN
from daily_news_digest.processing.pipeline import DigestPipeline, build_default_filter_scorer
from daily_news_digest.processing.scoring import ItemFilterScorer, map_topic_to_category


def test_social_feeds_map_to_social_categories() -> None:
    cats = {map_topic_to_category(s["topic"]) for s in RSS_SOURCES}
    assert {"사회", "헬스", "환경"} <= cats
    assert DEFAULT_TOP_MIX_MIN["사회"] >= 1


@pytest.mark.parametrize(
    "title",
    [
        "부천시, 2026년 노사민정 공동선언식 개최",
        "인천 제물포구, 보육시설 3곳 위탁계약",
        "충남도, 논산·부여에 AI 통합 돌봄 경로당 조성",
        "서천군 기산면, 민관협력으로 취약계층 주거 안전 챙겨",
        "고양특례시, 시민과 함께 탄소중립 토크콘서트 개최",
    ],
)
def test_local_government_news_is_detected(title: str) -> None:
    assert ItemFilterScorer._is_local_government_news(title.lower())


@pytest.mark.parametrize(
    "title",
    [
        "스타트업 4곳 중 1곳 \"근로시간 제도, 알아도 요건 탓에 못 써\"",
        "내년 선원 최저임금 월 279만4250원…3.7% 인상",
        "송전선 추가 건설 없이 전력망 확충…가상송전선로 연구, 착수",
        "현대제철, 순천공장 부상 사고 중대재해로 공시, 정정",
        "정부, 2040년까지 온실가스 최대 80% 감축",
    ],
)
def test_national_or_generic_news_is_not_local(title: str) -> None:
    assert not ItemFilterScorer._is_local_government_news(title.lower())


def test_local_scope_only_applies_to_social_categories() -> None:
    scorer = build_default_filter_scorer()
    kwargs = dict(
        link_lower="https://example.com/a",
        matched_to=None,
        impact_signals=["policy"],
        age_hours=1.0,
        hard_exclude_keywords=[],
        hard_exclude_url_hints=[],
        exclude_keywords=[],
        local_promo_keywords=[],
    )
    text = "부천시, 데이터센터 인허가 규정 개정"
    assert scorer.get_skip_reason(text_all=text, category="사회", **kwargs) == "local_scope"
    assert scorer.get_skip_reason(text_all=text, category="기술", **kwargs) is None


def test_national_scope_bonus() -> None:
    scorer = build_default_filter_scorer()
    assert scorer.national_scope_bonus("사회", "내년 선원 최저임금 3.7% 인상") > 0
    assert scorer.national_scope_bonus("사회", "대전도시공사 노사 잠정합의") == 0
    assert scorer.national_scope_bonus("기술", "정부 ai 규제") == 0


def test_source_allowlist_requires_exact_outlet() -> None:
    scorer = build_default_filter_scorer()
    scorer._top_source_allowlist_enabled = True
    scorer._top_source_allowlist = {"연합뉴스", "SBS"}
    assert scorer.is_top_source_allowed(None, "연합뉴스")
    assert scorer.is_top_source_allowed(None, "연합뉴스TV")
    assert not scorer.is_top_source_allowed(None, "도민연합뉴스")
    assert scorer.is_top_source_allowed(None, "SBS Biz")


def test_signal_cap_keeps_items_filling_category_minimum(monkeypatch) -> None:
    import daily_news_digest.processing.pipeline as pl

    monkeypatch.setattr(pl, "DEFAULT_TOP_MIX_MIN", {"사회": 1})
    monkeypatch.setattr(pl, "DEFAULT_TOP_MIX_MAX", {})
    monkeypatch.setattr(pl, "SIGNAL_CAP_ENABLED", True)
    monkeypatch.setattr(pl, "SIGNAL_CAP_LABELS", {"policy"})
    monkeypatch.setattr(pl, "SIGNAL_CAP_RATIO", 0.5)
    monkeypatch.setattr(pl, "SIGNAL_CAP_PENALTY", 10.0)
    monkeypatch.setattr(pl, "TOP_SOURCE_ALLOWLIST_ENABLED", False)

    scorer = build_default_filter_scorer()
    pipe = DigestPipeline.__new__(DigestPipeline)
    pipe._filter_scorer = scorer
    pipe._log = lambda m: None
    pipe._last_signal_cap_stats = {}
    pipe._last_mix_stats = {}

    def item(title, topic, score, signals, src):
        return {"title": title, "summary": "", "fullText": "", "topic": topic, "score": score,
                "impactSignals": signals, "source": src, "ageHours": 1.0}

    social = item("최저임금 인상", "사회_노동", 1.0, ["policy"], "a")
    tech1 = item("AI 규제", "IT", 5.0, ["policy"], "b")
    tech2 = item("데이터센터", "IT", 4.0, ["capex"], "c")
    tech3 = item("클라우드", "IT", 3.0, ["capex"], "d")

    picked = pipe.pick_top_with_mix([social, tech1, tech2, tech3], top_limit=2)

    assert social in picked
