from __future__ import annotations

from daily_news_digest.processing import llm_client as lc


class _Resp:
    def __init__(self, status: int, payload: dict) -> None:
        self.status_code = status
        self.ok = status < 400
        self._payload = payload
        self.text = str(payload)

    def json(self) -> dict:
        return self._payload


def _ok(text: str, prompt: int, cached: int, out: int) -> _Resp:
    return _Resp(
        200,
        {
            "candidates": [{"content": {"parts": [{"text": text}]}}],
            "usageMetadata": {
                "promptTokenCount": prompt,
                "cachedContentTokenCount": cached,
                "candidatesTokenCount": out,
            },
        },
    )


def test_usage_accumulates_across_attempts(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(lc.time, "sleep", lambda *_: None)
    lc.reset_llm_usage()
    # 1회차: JSON이 아닌 응답(재시도 유발, 토큰은 과금됨) → 2회차: 정상
    responses = iter([_ok("not json", 100, 0, 10), _ok('{"a": 1}', 100, 60, 20)])
    monkeypatch.setattr(lc.requests, "post", lambda *a, **k: next(responses))

    assert lc.gemini_generate_json("sys", "user") == {"a": 1}

    usage = lc.get_llm_usage()
    assert usage["requests"] == 2
    assert usage["succeeded"] == 1
    assert usage["promptTokens"] == 200
    assert usage["cachedTokens"] == 60
    assert usage["outputTokens"] == 30


def test_usage_counts_http_failures(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    lc.reset_llm_usage()
    monkeypatch.setattr(lc.requests, "post", lambda *a, **k: _Resp(402, {"error": {}}))

    assert lc.gemini_generate_json("sys", "user") is None
    usage = lc.get_llm_usage()
    assert usage["requests"] == 1
    assert usage["failed"] == 1
    assert usage["promptTokens"] == 0
