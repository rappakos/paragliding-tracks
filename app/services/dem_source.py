"""
DEM acquisition service.

Fetches Copernicus GLO-30 data via OpenTopography, keeps in native WGS84 grid
(EPSG:4326) so that pixels map 1:1 to geographic coordinates on the map overlay.
"""
from __future__ import annotations

import io
import logging
import os
from typing import Tuple

import numpy as np
import rasterio
import rasterio.transform

from app.cache import dem_cache
from app.config import settings

logger = logging.getLogger(__name__)

BBox = Tuple[float, float, float, float]  # W, S, E, N


class DemUnavailable(Exception):
    """No usable terrain data. The message is shown to the user, so it must not hold the API key."""


def _quantise_bbox(bbox: BBox, step: float = 0.01) -> BBox:
    """Round bbox to nearest step to improve cache hit rate."""
    return tuple(round(v / step) * step for v in bbox)  # type: ignore[return-value]


def _cache_path(bbox: BBox) -> str:
    os.makedirs(os.path.join(settings.cache_dir, "dem"), exist_ok=True)
    key = "_".join(f"{v:.4f}" for v in bbox)
    return os.path.join(settings.cache_dir, "dem", f"dem_{key}.tif")


def get_dem_array(bbox: BBox, res_m: int = 30) -> Tuple[np.ndarray, rasterio.transform.Affine, "rasterio.crs.CRS"]:
    """
    Return (elevation_array, transform, crs) in EPSG:4326 (WGS84).

    elevation_array shape: (H, W), float32, metres.
    """
    qbbox = _quantise_bbox(bbox)
    cache_key = ("dem_wgs84", qbbox, res_m)

    cached = dem_cache.get(cache_key)
    if cached is not None:
        try:
            result = _load_geotiff_bytes(cached)
            logger.debug("DEM cache hit for %s", qbbox)
            return result
        except DemUnavailable:
            logger.warning("Discarding unusable cached DEM for %s", qbbox)
            dem_cache.delete(cache_key)

    path = _cache_path(qbbox)
    if os.path.exists(path):
        with open(path, "rb") as f:
            data = f.read()
        try:
            result = _load_geotiff_bytes(data)
            dem_cache.set(cache_key, data)
            return result
        except DemUnavailable:
            logger.warning("Discarding unusable DEM file %s", path)
            os.remove(path)

    logger.info("Fetching DEM for bbox %s …", qbbox)
    data = _fetch_opentopography(*bbox)
    result = _load_geotiff_bytes(data)  # validate before anything is cached
    with open(path, "wb") as f:
        f.write(data)
    dem_cache.set(cache_key, data)
    return result


def _load_geotiff_bytes(data: bytes) -> Tuple[np.ndarray, rasterio.transform.Affine, "rasterio.crs.CRS"]:
    try:
        with rasterio.open(io.BytesIO(data)) as ds:
            arr = ds.read(1).astype(np.float32)
            nodata, transform, crs = ds.nodata, ds.transform, ds.crs
    except rasterio.errors.RasterioError as exc:
        raise DemUnavailable("Terrain data unavailable: the download is not a GeoTIFF.") from exc

    if nodata is not None:
        arr[arr == nodata] = 0.0
    arr = np.nan_to_num(arr, nan=0.0)
    if not np.any(arr):
        raise DemUnavailable("Terrain data unavailable: the elevation tile is empty.")
    return arr, transform, crs


def _fetch_opentopography(west: float, south: float, east: float, north: float) -> bytes:
    """Fetch Copernicus GLO-30 DEM from the OpenTopography REST API as GeoTIFF bytes."""
    import httpx

    if not settings.opentopography_api_key:
        raise DemUnavailable("Terrain data unavailable: OPENTOPOGRAPHY_API_KEY is not set.")

    url = "https://portal.opentopography.org/API/globaldem"
    params = {
        "demtype": "COP30",
        "south": south,
        "north": north,
        "west": west,
        "east": east,
        "outputFormat": "GTiff",
        "API_Key": settings.opentopography_api_key,
    }
    logger.info("Fetching Copernicus GLO-30 from OpenTopography (%s, %s, %s, %s)", west, south, east, north)
    # httpx error messages include the full URL with the key: report only the status
    # or error type, and drop the original exception from the traceback.
    try:
        with httpx.Client(timeout=60.0) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise DemUnavailable(
            f"Terrain data unavailable: OpenTopography returned HTTP {exc.response.status_code}."
        ) from None
    except httpx.HTTPError as exc:
        raise DemUnavailable(
            f"Terrain data unavailable: OpenTopography request failed ({type(exc).__name__})."
        ) from None
    return resp.content
