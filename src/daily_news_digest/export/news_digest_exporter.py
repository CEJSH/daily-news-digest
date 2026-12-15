from __future__ import annotations

import datetime
import traceback
from daily_news_digest.core.config import (
    AFFILIATE_AD_TEXT,
    AFFILIATE_LINK,
    EDITOR_NOTE,
    NEWSLETTER_TITLE,
    OUTPUT_JSON,
    QUESTION_OF_THE_DAY,
    RSS_SOURCES,
    SELECTION_CRITERIA,
    TOP_LIMIT,
)
from daily_news_digest.processing.pipeline import build_default_pipeline
from daily_news_digest.export.export_manager import export_daily_digest_json
from daily_news_digest.processing.llm_client import get_llm_usage


def _log(message: str) -> None:
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {message}")


def main() -> None:
    try:
        _log("프로그램 시작")
        pipeline = build_default_pipeline(logger=_log)
        grouped_items, top_items = pipeline.fetch_grouped_and_top(RSS_SOURCES, top_limit=TOP_LIMIT)

        config = {
            "newsletter_title": NEWSLETTER_TITLE,
            "ad_text": AFFILIATE_AD_TEXT,
            "ad_link": AFFILIATE_LINK,
            "selection_criteria": SELECTION_CRITERIA,
            "editor_note": EDITOR_NOTE,
            "question": QUESTION_OF_THE_DAY,
        }

        signal_cap_stats = pipeline.get_signal_cap_stats()
        pipeline_metrics = pipeline.get_pipeline_metrics()
        export_daily_digest_json(
            top_items,
            OUTPUT_JSON,
            config,
            metrics_extra={"signalCap": signal_cap_stats, "pipeline": pipeline_metrics, "llmUsage": get_llm_usage()},
        )
        _log(f"완료! {OUTPUT_JSON} 파일이 생성되었습니다.")

    except Exception as e:
        print("❌ 오류 발생:", e)
        traceback.print_exc()
        raise SystemExit(1)
    finally:
        _log_llm_usage()


def _log_llm_usage() -> None:
    u = get_llm_usage()
    _log(
        "LLM 사용량: "
        f"요청 {u['requests']}회(성공 {u['succeeded']}, 실패 {u['failed']}), "
        f"입력 {u['promptTokens']:,} 토큰(캐시 {u['cachedTokens']:,}), 출력 {u['outputTokens']:,} 토큰"
    )


if __name__ == "__main__":
    main()
