"""Tests for thermal bookmarks (temporary database, no network)."""
from __future__ import annotations

import json

import pytest

from app.config import settings
from app.db import get_db, init_db
from app.routers.bookmarks import CreateBookmarkRequest, create_bookmark, get_bookmark
from app.services.thermal_ekf import estimate_centerline_ekf
from tests.test_thermal_ekf import _make_synthetic_thermal, _use_flat_dem


@pytest.mark.parametrize("has_baro", [True, False])
async def test_reopened_ekf_bookmark_matches_track_analysis(tmp_path, monkeypatch, has_baro):
    monkeypatch.setattr(settings, "db_path", str(tmp_path / "tracks.db"))
    coords, times, pressure_alts, truth = _make_synthetic_thermal()
    _use_flat_dem(monkeypatch, truth["h_bottom"] - 150.0)
    # Make baro disagree with GPS altitude, so dropping it would change the result.
    properties = {"times": times}
    if has_baro:
        pressure_alts = [a + 0.5 * t for a, t in zip(pressure_alts, times)]
        properties["pressure_alts"] = pressure_alts
    else:
        pressure_alts = None
    geojson = {"geometry": {"coordinates": coords}, "properties": properties}

    init_db()
    with get_db() as conn:
        track_id = conn.execute(
            "INSERT INTO tracks (filename, start_time, end_time, bbox, geojson)"
            " VALUES ('t.igc', '', '', '', ?)",
            (json.dumps(geojson),),
        ).lastrowid
        conn.commit()

    start, end = 20, len(coords) - 11
    body = CreateBookmarkRequest(
        track_id=track_id, start_idx=start, end_idx=end, capture_weather=False, method="ekf"
    )
    created = await create_bookmark(body, x_owner_token="")
    reopened = await get_bookmark(created["id"], x_owner_token="")

    expected = estimate_centerline_ekf(coords, times, pressure_alts, start, end)
    assert reopened["analysis"] == expected
    assert reopened["linear_fit"]["core_line"]["properties"]["type"] == "thermal_core"
