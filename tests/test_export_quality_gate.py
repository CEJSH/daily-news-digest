from __future__ import annotations

import datetime
import json

import pytest

from daily_news_digest.export import export_manager as em

CONFIG = {"selection_criteria": "", "editor_note": "", "question": ""}

TOPICS = [
    ("어린이 도서관 동호회 회원들이 사진전을 함께 열었다", "도서관-사진전"),
    ("시민 합창단이 공원에서 정기 공연을 마쳤다", "합창단-공연"),
    ("지역 마라톤 동호회가 봄맞이 달리기 모임을 가졌다", "마라톤-모임"),
    ("구립 미술관이 청소년 그림 교실을 새로 운영했다", "미술관-그림교실"),
    ("마을 텃밭 모임이 가을 수확 행사를 진행했다", "텃밭-수확"),
    ("동네 서점이 작가 낭독회를 저녁에 진행했다", "서점-낭독회"),
]


def _now_str() -> str:
    now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9)))
    return now.strftime("%Y-%m-%dT%H:%M:%S+09:00")


def _item(idx: int, *, degraded: bool = False) -> dict:
    text, key = TOPICS[idx]
    summary = f"{text}습니다."
    ai = {
        "summary_lines": [summary],
        "why_important": "" if degraded else "지역 문화 활동의 변화를 보여줍니다.",
        "importance_rationale": "" if degraded else f"근거: {summary}",
        "importance_score": 2,
        "impact_signals": [],
        "quality_label": "ok",
        "quality_reason": "",
    }
    date_str = _now_str()
    return {
        "title": f"{key} 소식 {idx}",
        "summary": text,
        "summaryRaw": text,
        "fullText": (text + ". ") * 10,
        "topic": "라이프",
        "source": f"source{idx}",
        "sourceRaw": f"source{idx}",
        "link": f"http://example.com/{idx}",
        "publishedAtUtc": date_str,
        "updatedAtUtc": date_str,
        "impactSignals": [],
        "dedupeKey": key,
        "clusterKey": f"라이프/{key}",
        "score": 3.0,
        "ai": ai,
    }


def _existing_digest(path) -> dict:
    digest = {"date": "2000-01-01", "items": [{"id": "old"}]}
    path.write_text(json.dumps(digest), encoding="utf-8")
    return digest


def test_degraded_items_are_not_published(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(em, "MIN_TOP_ITEMS", 2)
    monkeypatch.setattr(em, "MIN_PUBLISH_ITEMS", 2)
    out = tmp_path / "digest.json"
    items = [_item(0), _item(1), _item(2, degraded=True)]

    digest = em.export_daily_digest_json(items, str(out), CONFIG)

    titles = [it["title"] for it in digest["items"]]
    assert len(titles) == 2
    assert all("텃밭" not in t and "마라톤" not in t for t in titles)
    assert not any(em._is_degraded_item(it) for it in digest["items"])


def test_all_degraded_keeps_existing_file_and_fails(monkeypatch, tmp_path) -> None:
    """AI 요약이 꺼진 날(예: Gemini 402): 기존 호를 덮어쓰지 않고 실패로 끝나야 한다."""
    monkeypatch.setattr(em, "MIN_TOP_ITEMS", 2)
    monkeypatch.setattr(em, "MIN_PUBLISH_ITEMS", 2)
    out = tmp_path / "digest.json"
    before = _existing_digest(out)
    items = [_item(i, degraded=True) for i in range(3)]

    with pytest.raises(RuntimeError):
        em.export_daily_digest_json(items, str(out), CONFIG)

    assert json.loads(out.read_text(encoding="utf-8")) == before
    assert list((tmp_path / "archive").iterdir()) == []


def test_partial_but_healthy_digest_is_published(monkeypatch, tmp_path) -> None:
    """최소 개수(MIN_TOP_ITEMS) 미만이라도 MIN_PUBLISH_ITEMS 이상의 정상 기사면 발행한다."""
    monkeypatch.setattr(em, "MIN_TOP_ITEMS", 5)
    monkeypatch.setattr(em, "MIN_PUBLISH_ITEMS", 3)
    out = tmp_path / "digest.json"
    _existing_digest(out)

    digest = em.export_daily_digest_json([_item(i) for i in range(4)], str(out), CONFIG)

    assert len(digest["items"]) == 4
    assert json.loads(out.read_text(encoding="utf-8"))["items"] == digest["items"]


def test_too_few_items_keeps_existing_file_and_fails(monkeypatch, tmp_path) -> None:
    """11-12호처럼 1건짜리 호가 기존 호를 덮어쓰는 일을 막는다."""
    monkeypatch.setattr(em, "MIN_TOP_ITEMS", 5)
    monkeypatch.setattr(em, "MIN_PUBLISH_ITEMS", 3)
    out = tmp_path / "digest.json"
    before = _existing_digest(out)

    with pytest.raises(RuntimeError):
        em.export_daily_digest_json([_item(0)], str(out), CONFIG)

    assert json.loads(out.read_text(encoding="utf-8")) == before
    assert list((tmp_path / "archive").iterdir()) == []


def test_post_ai_drop_reasons_are_recorded(monkeypatch, tmp_path) -> None:
    """요약(LLM 호출) 후 버려진 기사의 사유를 metrics에 남긴다 (토큰 낭비 분석용)."""
    monkeypatch.setattr(em, "MIN_TOP_ITEMS", 1)
    monkeypatch.setattr(em, "MIN_PUBLISH_ITEMS", 1)
    metrics_path = tmp_path / "metrics.json"
    monkeypatch.setattr(em, "METRICS_JSON", str(metrics_path))
    low = _item(1)
    low["ai"]["quality_label"] = "low_quality"
    low["ai"]["quality_reason"] = "단순 홍보성 기사"

    digest = em.export_daily_digest_json([_item(0), low], str(tmp_path / "d.json"), CONFIG)

    assert len(digest["items"]) == 1
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["postAiDropReasons"] == {"ai_low_quality": 1}
    assert metrics["postAiDropDetails"]["ai_low_quality"] == {"단순 홍보성 기사": 1}


def test_post_ai_drop_samples_record_text_length_and_judge(monkeypatch, tmp_path) -> None:
    """버려진 기사마다 본문 길이와 판정 주체(llm/rule)를 남겨 원인을 구분할 수 있게 한다."""
    monkeypatch.setattr(em, "MIN_TOP_ITEMS", 1)
    monkeypatch.setattr(em, "MIN_PUBLISH_ITEMS", 1)
    metrics_path = tmp_path / "metrics.json"
    monkeypatch.setattr(em, "METRICS_JSON", str(metrics_path))
    low = _item(1)
    low["ai"]["quality_label"] = "low_quality"
    low["ai"]["quality_reason"] = "정보 부족"
    low["ai"]["quality_by"] = "llm"

    em.export_daily_digest_json([_item(0), low], str(tmp_path / "d.json"), CONFIG)

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    samples = metrics["postAiDropSamples"]
    assert len(samples) == 1
    assert samples[0]["by"] == "llm"
    assert samples[0]["detail"] == "정보 부족"
    assert samples[0]["textLen"] == len(low["fullText"].strip())
    assert samples[0]["source"] == "source1"


def test_rule_warnings_are_counted_and_item_is_published(monkeypatch, tmp_path) -> None:
    """코드 규칙 경고만 있는 기사는 발행되고, 경고는 metrics 에 집계된다."""
    monkeypatch.setattr(em, "MIN_TOP_ITEMS", 1)
    monkeypatch.setattr(em, "MIN_PUBLISH_ITEMS", 1)
    metrics_path = tmp_path / "metrics.json"
    monkeypatch.setattr(em, "METRICS_JSON", str(metrics_path))
    warned = _item(1)
    warned["ai"]["quality_warnings"] = ["summary_generic:확인되지", "why_weak"]

    digest = em.export_daily_digest_json([_item(0), warned], str(tmp_path / "d.json"), CONFIG)

    assert len(digest["items"]) == 2
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["qualityRuleWarnings"] == {"summary_generic:확인되지": 1, "why_weak": 1}
    assert metrics["postAiDropReasons"] == {}
