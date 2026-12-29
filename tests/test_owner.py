"""Tests for the owner of tracks and bookmarks (temporary database, no network)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.db import get_db
from app.main import app


@pytest.mark.parametrize("fixed, sent, expected", [
    ("", "anna", ["anna.igc"]),
    ("", "new-browser", []),
    ("anna", "new-browser", ["anna.igc"]),
])
def test_fixed_owner_replaces_the_browser_id(tmp_path, monkeypatch, fixed, sent, expected):
    monkeypatch.setattr(settings, "db_path", str(tmp_path / "tracks.db"))
    monkeypatch.setattr(settings, "fixed_owner_token", fixed)
    with TestClient(app) as client:
        with get_db() as conn:
            for owner in ("anna", "ben"):
                conn.execute(
                    "INSERT INTO tracks"
                    " (filename, start_time, end_time, bbox, geojson, owner_token)"
                    " VALUES (?, '', '', '[]', '{}', ?)", (f"{owner}.igc", owner))
            conn.commit()
        resp = client.get("/igc/tracks", headers={"X-Owner-Token": sent})
    assert resp.status_code == 200
    items = resp.json()
    items = items["tracks"] if isinstance(items, dict) else items
    assert [t["filename"] for t in items] == expected
