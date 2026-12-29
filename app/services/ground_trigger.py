"""
Ground trigger point: where a thermal's centre line, extended downwards, meets the terrain.

Shared by the linear fit (thermal_analysis.py) and the EKF (thermal_ekf.py).
"""
from __future__ import annotations

import math

import numpy as np

_MAX_DROP = 2000.0   # how far below the lowest fix to search, m
_SEARCH_STEP = 25.0  # height step of the march down to the first terrain crossing, m
_DEM_PAD = 0.02      # degrees around the segment and the search path
_MAX_REACH = 0.1     # degrees the DEM bbox may extend beyond the segment


def sample_elevation(arr: np.ndarray, transform, lon: float, lat: float) -> float | None:
    """Sample elevation from a pre-loaded DEM array at (lon, lat). None outside the tile."""
    col, row = ~transform * (lon, lat)
    if not (0 <= col <= arr.shape[1] and 0 <= row <= arr.shape[0]):
        return None
    row = min(int(round(row)), arr.shape[0] - 1)
    col = min(int(round(col)), arr.shape[1] - 1)
    elev = float(arr[row, col])
    return elev if elev > 0 else None


def find_ground_trigger(cx_bottom: float, cy_bottom: float, s_x: float, s_y: float,
                        h_bottom: float, lon_ref: float, lat_ref: float,
                        m_per_deg_lon: float, m_per_deg_lat: float,
                        arr: np.ndarray, transform,
                        max_drop: float = _MAX_DROP, tol: float = 1.0, max_iter: int = 40):
    """Extrapolate C(h) = C_bottom + s*(h - h_bottom) below h_bottom, march down to
    the first point at or below terrain and bisect that step for h_g such that
    h_g == DEM(C(h_g)). Returns (lon, lat, ground_elev) or None.

    ``arr`` and ``transform`` are a pre-loaded DEM tile covering the search
    path; see ``locate_ground_trigger``."""

    def center_at(h: float):
        dh = h - h_bottom
        x = cx_bottom + s_x * dh
        y = cy_bottom + s_y * dh
        return lon_ref + x / m_per_deg_lon, lat_ref + y / m_per_deg_lat

    lon_hi, lat_hi = center_at(h_bottom)
    elev_hi = sample_elevation(arr, transform, lon_hi, lat_hi)
    if elev_hi is None:
        return None

    if h_bottom <= elev_hi:
        # Segment bottom is already at/below terrain — use it directly.
        return lon_hi, lat_hi, float(elev_hi)

    # March rather than test only the far end: a long line can cross a ridge and
    # come out again, and the crossing nearest the climb is the one that counts.
    lo, hi = None, h_bottom
    for i in range(1, math.ceil(max_drop / _SEARCH_STEP) + 1):
        h = h_bottom - min(i * _SEARCH_STEP, max_drop)
        elev = sample_elevation(arr, transform, *center_at(h))
        if elev is None:
            return None
        if h <= elev:
            lo = h
            break
        hi = h
    if lo is None:
        return None  # no terrain within max_drop

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        lon_m, lat_m = center_at(mid)
        elev_m = sample_elevation(arr, transform, lon_m, lat_m)
        if elev_m is None:
            return None
        g_mid = mid - elev_m
        if abs(g_mid) < tol:
            lo = hi = mid
            break
        if g_mid > 0:
            hi = mid
        else:
            lo = mid

    h_g = 0.5 * (lo + hi)
    lon_g, lat_g = center_at(h_g)
    elev_g = sample_elevation(arr, transform, lon_g, lat_g)
    return lon_g, lat_g, float(elev_g if elev_g is not None else h_g)


def locate_ground_trigger(cx_bottom: float, cy_bottom: float, s_x: float, s_y: float,
                          h_bottom: float, lon_ref: float, lat_ref: float,
                          m_per_deg_lon: float, m_per_deg_lat: float,
                          lons: np.ndarray, lats: np.ndarray):
    """find_ground_trigger() with the terrain loaded: first the tile around the segment
    (``lons``, ``lats``), then, if the line leaves it, one covering the whole search path."""
    from app.services.dem_source import get_dem_array

    west, east = float(lons.min()), float(lons.max())
    south, north = float(lats.min()), float(lats.max())
    end_lon = float(lon_ref + (cx_bottom - s_x * _MAX_DROP) / m_per_deg_lon)
    end_lat = float(lat_ref + (cy_bottom - s_y * _MAX_DROP) / m_per_deg_lat)
    segment = (west, south, east, north)
    path = (min(west, max(end_lon, west - _MAX_REACH)),
            min(south, max(end_lat, south - _MAX_REACH)),
            max(east, min(end_lon, east + _MAX_REACH)),
            max(north, min(end_lat, north + _MAX_REACH)))
    for w, s, e, n in dict.fromkeys((segment, path)):
        bbox = (w - _DEM_PAD, s - _DEM_PAD, e + _DEM_PAD, n + _DEM_PAD)
        arr, transform, _crs = get_dem_array(bbox, res_m=30)
        trigger = find_ground_trigger(cx_bottom, cy_bottom, s_x, s_y, h_bottom, lon_ref, lat_ref,
                                      m_per_deg_lon, m_per_deg_lat, arr, transform)
        if trigger is not None:
            return trigger
    return None
