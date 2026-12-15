"""수집 단계 필터 회귀 테스트 (2026-12 점검).

A. 제외 키워드가 부분 문자열로 매칭돼 정상 기사를 버리던 문제
B. Google News 검색에 기간 제한이 없어 오래된 기사가 섞이던 문제
C. 언론사 이름을 첫 단어로 잘라 "연합"/"The" 등으로 묶이던 문제
D. 피드 파싱 실패·429 응답에 재시도가 없던 문제
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from daily_news_digest.core.config import RSS_SOURCES, _with_when
from daily_news_digest.core.constants import (
    EXCLUDE_KEYWORDS,
    HARD_EXCLUDE_KEYWORDS,
    LOCAL_PROMO_KEYWORDS,
    normalize_source_name,
)
from daily_news_digest.processing.keyword_match import find_keyword
from daily_news_digest.processing.pipeline import build_default_filter_scorer

# --- A. 제외 키워드 -----------------------------------------------------------


@pytest.mark.parametrize(
    "title",
    [
        "NVIDIA halts AI server shipments to Southeast Asia, FT reports",
        "Oracle (ORCL) Reports Higher Q2 FY27 Revenue; Earnings Top Expectations",
        "April Jobs Report Seen Showing a Continued Low-Hire, Low-Fire Economy",
        "Monetary Policy Decision Press Conference Opening Statement",
        "More than 1 million Texans affected by CenterPoint data breach, AG report shows",
        "엔비디아, 지연된 분기 보고서 제출…내부통제 미비 인정",
        "[차이나 브리프] 中정부, 배터리 소재 장비 수출통제 내년 1월까지 유예",
        "상장 바이오 추정 이익·공모액↓·할인율↑…깐깐해진 IPO 문턱",
        "공정위, 동의의결 반복 신청 제한 추진…심의 지연 막는다",
        "메를로랩, 상장예비심사 신청서 제출 ··· 코스닥 상장 재도전",
        "주주들이 의결권을 행사할 예정이다",
    ],
)
def test_hard_exclude_does_not_drop_news_headlines(title: str) -> None:
    assert find_keyword(title, HARD_EXCLUDE_KEYWORDS) is None


@pytest.mark.parametrize(
    "title",
    [
        "AI: The Washington Report — August 2026 Edition",
        "The November 2026 US Venture Capital Funding Report",
        "AI 반도체 웨비나 참가 신청 안내",
        "2026 클라우드 보안 세미나 개최",
        "[기자수첩] 차트는 인정한 AI 노래",
    ],
)
def test_hard_exclude_still_drops_reports_and_events(title: str) -> None:
    assert find_keyword(title, HARD_EXCLUDE_KEYWORDS) is not None


def test_local_promo_ignores_residents_in_industry_news() -> None:
    title = "SK하이닉스 HBM 공장 부지 용도변경 관련 주민소송 2건 종결"
    assert find_keyword(title, LOCAL_PROMO_KEYWORDS) is None
    assert find_keyword("마을 주민 축제 열려", LOCAL_PROMO_KEYWORDS) is not None


@pytest.mark.parametrize(
    "title",
    [
        "Demographic transition, industrial policies, and Chinese economic growth",
        "Chinese-nexus threat actor found a zero-day",
        "K-스타트업 해외 투자 유치 늘어",
    ],
)
def test_soft_exclude_ignores_partial_words(title: str) -> None:
    assert find_keyword(title, EXCLUDE_KEYWORDS) is None


def test_soft_exclude_still_matches_whole_words() -> None:
    assert find_keyword("Celebrity couple announce divorce", EXCLUDE_KEYWORDS) is not None
    assert find_keyword("아이돌 걸그룹 컴백", EXCLUDE_KEYWORDS) is not None


# --- B. 피드 기간 제한 ----------------------------------------------------------


def test_with_when_appends_window_to_query() -> None:
    url = "https://news.google.com/rss/search?q=HBM+OR+EUV&hl=ko&gl=KR&ceid=KR:ko"
    assert _with_when(url, "2d") == (
        "https://news.google.com/rss/search?q=HBM+OR+EUV+when:2d&hl=ko&gl=KR&ceid=KR:ko"
    )
    assert _with_when(url, "") == url
    assert _with_when(_with_when(url, "2d"), "2d").count("when:") == 1


def test_all_rss_sources_have_time_window() -> None:
    assert all("when:" in src["url"] for src in RSS_SOURCES)


# --- C. 언론사 이름 -------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("연합뉴스", "연합뉴스"),
        ("연합뉴스TV", "연합뉴스"),
        ("연합뉴스 한민족센터", "연합뉴스"),
        ("중앙일보", "중앙일보"),
        ("전자신문", "전자신문"),
        ("Ars Technica", "Ars Technica"),
        ("The Verge", "The Verge"),
        ("The Wall Street Journal", "WSJ"),
        ("Thomson Reuters", "Reuters"),
        ("매일경제TV", "매일경제"),
    ],
)
def test_normalize_source_name_keeps_full_outlet_name(raw: str, expected: str) -> None:
    assert normalize_source_name(raw) == expected


def test_unlisted_the_outlets_are_not_tier_a() -> None:
    scorer = build_default_filter_scorer()
    assert scorer.source_weight("The Wall Street Journal") == 3.0
    assert scorer.source_weight("The Verge") == 1.5
    assert scorer.source_weight("The Motley Fool") == 0.3


# --- D. 재시도 ------------------------------------------------------------------


def test_feed_is_retried_when_parse_fails() -> None:
    from daily_news_digest.processing.pipeline import DigestPipeline

    calls: list[str] = []
    slept: list[float] = []
    good = SimpleNamespace(entries=[], bozo=0)

    def parser(url: str):
        calls.append(url)
        if len(calls) == 1:
            return SimpleNamespace(entries=[], bozo=1, bozo_exception=ValueError("html"), status=429)
        return good

    class _Dedupe:
        def load_recent_dedupe_map(self, *a):
            return {}

    class _AI:
        def apply_ai_importance(self, items): ...
        def apply_semantic_dedupe(self, items, **k): ...
        def prefetch_full_text(self, items): ...

    class _DedupeAll(_Dedupe):
        def apply_cluster_dedupe(self, items): ...
        def apply_entity_event_dedupe(self, items): ...
        def apply_dedupe_key_similarity(self, items): ...

    pipe = DigestPipeline(
        entry_parser=None,
        filter_scorer=build_default_filter_scorer(),
        dedupe_engine=_DedupeAll(),
        ai_service=_AI(),
        feed_parser=parser,
        logger=lambda m: None,
        max_entries_per_feed=10,
        min_score=0.0,
        output_json="",
        dedupe_history_path="",
        dedupe_recent_days=1,
        feed_retry_delays=(1.0, 2.0),
        sleep_func=slept.append,
    )
    pipe.fetch_grouped_and_top([{"topic": "IT", "url": "u"}], top_limit=1)

    assert len(calls) == 2
    assert slept == [1.0]
    metrics = pipe.get_pipeline_metrics()["fetch"]
    assert metrics["feedRetries"] == 1
    assert metrics["feedFailures"] == 0


def test_article_fetch_retries_after_429() -> None:
    from daily_news_digest.scrapers.article_fetcher import ArticleFetcher, PlaywrightResponse
    from daily_news_digest.scrapers.article_fetcher_config import ArticleFetcherConfig

    body = "<html><body><article><p>" + ("정부가 반도체 수출 규정을 바꿨다. " * 30) + "</p></article></body></html>"
    responses = [
        PlaywrightResponse("https://news.example/a", 429, {"retry-after": "3"}, "", []),
        PlaywrightResponse("https://news.example/a", 200, {"content-type": "text/html"}, body, []),
    ]

    class _Client:
        def fetch(self, url, timeout_sec, **kwargs):
            return responses.pop(0), None

        def close(self):
            pass

    slept: list[float] = []
    fetcher = ArticleFetcher(config=ArticleFetcherConfig(), client=_Client(), sleep_func=slept.append)
    result = fetcher.fetch("https://news.example/a")

    assert slept == [3.0]
    assert result.meta.status == 200
    assert "반도체" in result.text


def test_article_fetch_429_retry_respects_total_budget() -> None:
    from daily_news_digest.scrapers.article_fetcher import ArticleFetcher, PlaywrightResponse
    from daily_news_digest.scrapers.article_fetcher_config import ArticleFetcherConfig

    class _Client:
        calls = 0

        def fetch(self, url, timeout_sec, **kwargs):
            _Client.calls += 1
            return PlaywrightResponse(url, 429, {}, "", []), None

        def close(self):
            pass

    slept: list[float] = []
    config = ArticleFetcherConfig(rate_limit_retry_delays_sec=(8.0, 20.0), rate_limit_total_budget_sec=10.0)
    fetcher = ArticleFetcher(config=config, client=_Client(), sleep_func=slept.append)
    result = fetcher.fetch("https://news.example/a")

    assert slept == [8.0]
    assert "rate_limited_budget_exhausted" in result.meta.notes
    assert result.text == ""
