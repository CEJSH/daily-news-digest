"""본문 수집 품질 회귀 테스트.

2026-12 점검에서 확인된 문제:
- Google News canonical 로 기사 페이지를 받은 뒤에도 그 페이지의 메뉴 링크를 따라가
  다른 기사/채널 안내/광고 텍스트를 본문으로 사용함.
- 50자만 넘으면 본문으로 인정해 속보 한 줄이 LLM 으로 넘어가 "정보 부족"으로 버려짐.
"""
from __future__ import annotations

from daily_news_digest.processing.ai_service import AIEnrichmentService, title_match_ratio
from daily_news_digest.scrapers.article_fetcher import (
    ArticleFetcher,
    PlaywrightResponse,
)
from daily_news_digest.scrapers.article_fetcher_config import ArticleFetcherConfig

ARTICLE_URL = "https://www.example-news.co.kr/article/2026121500001"
ARTICLE_BODY = (
    "미국 상무부는 양자 컴퓨팅 관련 일부 품목을 수출 허가 대상으로 지정했다고 밝혔다. "
    "중국 상무부는 이에 대해 필요한 조치를 취하겠다고 반발했다. "
) * 8
ARTICLE_HTML = (
    "<html><head><title>기사</title></head><body>"
    '<nav><a href="https://www.example-news.co.kr/star/">연예</a>'
    '<a href="https://www.example-news.co.kr/estate/">부동산</a></nav>'
    f"<article><p>{ARTICLE_BODY}</p></article></body></html>"
)
GOOGLE_HTML = f'<html><head><link rel="canonical" href="{ARTICLE_URL}"></head><body></body></html>'


class _FakeClient:
    def __init__(self) -> None:
        self.fetched: list[str] = []

    def fetch(self, url, timeout_sec, referer=None, wait_for_selector=None, wait_ms=0):
        self.fetched.append(url)
        if url == ARTICLE_URL:
            html = ARTICLE_HTML
        elif "news.google.com" in url:
            html = GOOGLE_HTML
        else:
            html = "<html><body><p>" + ("연예 소식 목록입니다. " * 40) + "</p></body></html>"
        return (
            PlaywrightResponse(
                url=url,
                status=200,
                headers={"content-type": "text/html"},
                html=html,
                redirect_urls=[],
            ),
            None,
        )

    def close(self) -> None:
        pass


def test_google_news_canonical_article_is_used_without_following_menu_links() -> None:
    client = _FakeClient()
    fetcher = ArticleFetcher(config=ArticleFetcherConfig(), client=client)

    result = fetcher.fetch("https://news.google.com/rss/articles/CBMiTEST?oc=5")

    assert result.meta.final_url == ARTICLE_URL
    assert "google_news_canonical_used" in result.meta.notes
    assert "수출 허가" in result.text
    assert not any("/star/" in u or "/estate/" in u for u in client.fetched)


def test_title_match_ratio_separates_right_and_wrong_pages() -> None:
    title = "미중 정상회담 코앞…中, 美 양자컴퓨팅 수출통제 등에 반발"
    right = "중국 정부가 미국의 양자컴퓨팅 수출통제에 반발했다. 미중 정상회담을 앞두고 갈등이 커졌다."
    wrong = "SBS Biz 채널 안내 IPTV SK B tv 26번, olleh tv 25번, 케이블 지역방송사정보"
    assert title_match_ratio(title, right) >= 0.5
    assert title_match_ratio(title, wrong) == 0.0
    assert title_match_ratio("속보", right) is None


def _service(fetch_map: dict[str, str]) -> AIEnrichmentService:
    class _Meta:
        def __init__(self, url: str) -> None:
            self.final_url = url
            self.status = 200
            self.extractor = "trafilatura"
            self.notes: list[str] = []

    class _Res:
        def __init__(self, url: str) -> None:
            self.text = fetch_map[url]
            self.url = url
            self.final_url = url
            self.status = 200
            self.extractor = "trafilatura"

    return AIEnrichmentService(
        enrich_item_with_ai_func=None,
        get_embedding_func=None,
        fetch_article_text_func=lambda url, timeout_sec=None: _Res(url),
        estimate_read_time_func=lambda text: 60,
        score_entry_func=lambda *a, **k: 1.0,
        get_item_category_func=None,
        is_eligible_func=lambda item: not item.get("dropReason"),
        logger=lambda msg: None,
        ai_importance_enabled=False,
        ai_importance_max_items=0,
        ai_importance_weight=0.0,
        ai_quality_enabled=False,
        ai_semantic_dedupe_enabled=False,
        ai_semantic_dedupe_max_items=0,
        ai_semantic_dedupe_threshold=0.9,
        article_fetch_enabled=True,
        article_fetch_max_items=10,
        article_fetch_min_chars=300,
        article_fetch_timeout_sec=5,
    )


def test_prefetch_drops_short_and_mismatched_text_before_llm() -> None:
    title = "미중 정상회담 코앞…中, 美 양자컴퓨팅 수출통제 등에 반발"
    good_text = "중국 정부가 미국의 양자컴퓨팅 수출통제에 반발했다. 미중 정상회담을 앞두고 " * 6
    svc = _service(
        {
            "https://a.example/good": good_text,
            "https://a.example/short": "[속보] 미중 정상회담 코앞 양자컴퓨팅 수출통제 반발",
            "https://a.example/wrong": "SBS Biz 채널 안내 IPTV SK B tv 26번, 케이블 지역방송사정보 " * 6,
        }
    )
    items = [
        {"title": title, "link": "https://a.example/good", "fullText": "", "score": 3},
        {"title": title, "link": "https://a.example/short", "fullText": "", "score": 2},
        {"title": title, "link": "https://a.example/wrong", "fullText": "", "score": 1},
    ]

    svc.prefetch_full_text(items)

    good, short, wrong = items
    assert not good.get("dropReason") and good["fullText"] == good_text
    assert "미만" in short["dropReason"] and not short["fullText"]
    assert "불일치" in wrong["dropReason"] and not wrong["fullText"]
