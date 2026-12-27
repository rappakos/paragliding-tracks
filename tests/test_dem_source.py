"""Tests for DEM loading (temporary cache, no network)."""
from __future__ import annotations

import httpx
import numpy as np
import pytest
from diskcache import Cache
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds

from app.config import settings
from app.services import dem_source
from app.services.dem_source import DemUnavailable, get_dem_array

BBOX = (10.0, 51.0, 10.1, 51.1)


@pytest.fixture(autouse=True)
def _temporary_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "cache_dir", str(tmp_path))
    monkeypatch.setattr(dem_source, "dem_cache", Cache(str(tmp_path / "disk")))


def _tiff(value: float) -> bytes:
    with MemoryFile() as mem:
        with mem.open(driver="GTiff", height=4, width=4, count=1, dtype="float32",
                      crs="EPSG:4326", transform=from_bounds(*BBOX, 4, 4)) as ds:
            ds.write(np.full((4, 4), value, dtype=np.float32), 1)
        return mem.read()


@pytest.mark.parametrize("data", [_tiff(0.0), _tiff(np.nan), b"<html>error</html>"])
def test_unusable_download_is_not_cached(tmp_path, monkeypatch, data):
    monkeypatch.setattr(dem_source, "_fetch_opentopography", lambda *a: data)
    with pytest.raises(DemUnavailable):
        get_dem_array(BBOX)
    assert len(dem_source.dem_cache) == 0
    assert not list((tmp_path / "dem").glob("*.tif"))


def test_empty_cached_tile_is_replaced(monkeypatch):
    key = ("dem_wgs84", dem_source._quantise_bbox(BBOX), 30)
    dem_source.dem_cache.set(key, _tiff(0.0))
    monkeypatch.setattr(dem_source, "_fetch_opentopography", lambda *a: _tiff(250.0))
    assert get_dem_array(BBOX)[0].max() == 250.0


def test_missing_key_raises(monkeypatch):
    monkeypatch.setattr(settings, "opentopography_api_key", "")
    with pytest.raises(DemUnavailable, match="not set"):
        get_dem_array(BBOX)


def test_http_error_does_not_expose_key(monkeypatch):
    monkeypatch.setattr(settings, "opentopography_api_key", "not-a-real-key")

    def fake_get(self, url, params):
        return httpx.Response(401, request=httpx.Request("GET", url, params=params))

    monkeypatch.setattr(httpx.Client, "get", fake_get)
    with pytest.raises(DemUnavailable, match="401") as info:
        get_dem_array(BBOX)
    assert "not-a-real-key" not in str(info.value)
    assert info.value.__cause__ is None and info.value.__suppress_context__
