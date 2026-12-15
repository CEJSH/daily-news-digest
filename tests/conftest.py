from __future__ import annotations

import sys
from pathlib import Path


def pytest_configure() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))



import pytest


@pytest.fixture(autouse=True)
def _isolate_export_outputs(monkeypatch, tmp_path):
    """export가 실제 data/ 디렉터리(아카이브·인덱스·dedupe 이력·metrics)를 덮어쓰지 않도록 격리."""
    from daily_news_digest.export import export_manager as em

    archive_dir = tmp_path / "archive"
    archive_dir.mkdir()
    monkeypatch.setattr(em, "ARCHIVE_DIR", str(archive_dir))
    monkeypatch.setattr(em, "ARCHIVE_INDEX_JSON", str(tmp_path / "index.json"))
    monkeypatch.setattr(em, "DEDUPE_HISTORY_PATH", str(tmp_path / "dedupe_history.json"))
    monkeypatch.setattr(em, "METRICS_JSON", str(tmp_path / "metrics.json"))
