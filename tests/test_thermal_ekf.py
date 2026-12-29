"""Tests for the EKF thermal-centerline estimator (EKF_MODEL.md, Phase 1)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from rasterio.transform import from_bounds

from app.services import dem_source
from app.services.ground_trigger import find_ground_trigger
from app.services.thermal_analysis import (
    analyze_thermal_segment,
    count_turns,
    thermal_cross_section,
)
from app.services.thermal_ekf import (
    V_TAN,
    W_SINK,
    _fit_drifting_circle,
    _init_state,
    _run_filter,
    estimate_centerline_ekf,
)


def _make_synthetic_thermal(
    n=180,
    dt=1.0,
    lon_ref0=9.5,
    lat_ref0=51.9,
    cx0=0.0,
    cy0=0.0,
    radius=60.0,
    sigma=1.0,
    s_x=0.3,
    s_y=-0.1,
    true_w=3.0,
    w_sink=W_SINK,
    h_bottom=800.0,
    phi0=0.0,
):
    """Noiseless circling-climb segment: constant R/w/lean, so the process
    model is satisfied exactly and Euler integration introduces no error."""
    net_climb = true_w - w_sink
    m_per_deg_lat = 111320.0
    m_per_deg_lon = 111320.0 * math.cos(math.radians(lat_ref0))

    t = np.arange(n) * dt
    h = h_bottom + net_climb * t
    phi = phi0 + sigma * V_TAN / radius * t
    cx = cx0 + s_x * (h - h_bottom)
    cy = cy0 + s_y * (h - h_bottom)
    x = cx + radius * np.cos(phi)
    y = cy + radius * np.sin(phi)

    lons = lon_ref0 + x / m_per_deg_lon
    lats = lat_ref0 + y / m_per_deg_lat

    coords = [[float(lo), float(la), float(al)] for lo, la, al in zip(lons, lats, h)]
    times = [float(tt) for tt in t]
    pressure_alts = [float(al) for al in h]

    truth = dict(
        lon_ref0=lon_ref0, lat_ref0=lat_ref0,
        m_per_deg_lon=m_per_deg_lon, m_per_deg_lat=m_per_deg_lat,
        cx0=cx0, cy0=cy0, s_x=s_x, s_y=s_y, h_bottom=h_bottom, h_top=float(h[-1]),
    )
    return coords, times, pressure_alts, truth


def _flat_dem(elev):
    """Constant-elevation WGS84 tile around the synthetic thermal: (arr, transform)."""
    arr = np.full((100, 100), elev, dtype=np.float32)
    return arr, from_bounds(9.4, 51.8, 9.6, 52.0, 100, 100)


def _use_flat_dem(monkeypatch, elev):
    """Replace the DEM fetch so no test touches the network or the DEM cache."""
    arr, transform = _flat_dem(elev)
    monkeypatch.setattr(dem_source, "get_dem_array", lambda bbox, res_m=30: (arr, transform, None))


def _true_center_lonlat(truth, h):
    cx = truth["cx0"] + truth["s_x"] * (h - truth["h_bottom"])
    cy = truth["cy0"] + truth["s_y"] * (h - truth["h_bottom"])
    lon = truth["lon_ref0"] + cx / truth["m_per_deg_lon"]
    lat = truth["lat_ref0"] + cy / truth["m_per_deg_lat"]
    return lon, lat


def _lonlat_dist_m(lon1, lat1, lon2, lat2, m_per_deg_lon, m_per_deg_lat):
    return math.hypot((lon1 - lon2) * m_per_deg_lon, (lat1 - lat2) * m_per_deg_lat)


class TestDriftingCircleFit:
    @pytest.mark.parametrize("sigma", [1.0, -1.0])
    @pytest.mark.parametrize("dt", [1.0, 4.0])
    def test_recovers_drifting_circle(self, sigma, dt):
        t = np.arange(-40.0, dt / 2, dt)
        x = 12.0 + 4.0 * t + 30.0 * np.cos(sigma * 0.3 * t)
        y = -7.0 - 1.0 * t + 30.0 * np.sin(sigma * 0.3 * t)

        centre, velocity, radius, omega, direction = _fit_drifting_circle(x, y, t)
        np.testing.assert_allclose(centre, [12.0, -7.0], atol=0.5)
        np.testing.assert_allclose(velocity, [4.0, -1.0], atol=0.05)
        assert radius == pytest.approx(30.0, abs=0.5)
        assert omega == pytest.approx(0.3, abs=0.003)
        assert direction == sigma


@pytest.mark.parametrize("airspeed", [8.0, 11.0])
@pytest.mark.parametrize("drift", [0.0, 5.0])
def test_keeps_track_in_drift_at_other_airspeeds(monkeypatch, airspeed, drift):
    _use_flat_dem(monkeypatch, 100.0)
    t = np.arange(200.0)
    radius, climb = 30.0, 2.0
    cx = drift * t
    x = cx + radius * np.cos(airspeed / radius * t)
    y = radius * np.sin(airspeed / radius * t)
    m_lon = 111320.0 * math.cos(math.radians(51.9))
    coords = [[9.5 + a / m_lon, 51.9 + b / 111320.0, 600.0 + climb * s] for a, b, s in zip(x, y, t)]

    result = estimate_centerline_ekf(coords, list(t), [c[2] for c in coords], 0, len(t) - 1)

    core = result["core_line"]["geometry"]["coordinates"]
    for (lon, lat, _h), true_cx in zip(core[-len(t):], cx):
        assert _lonlat_dist_m(lon, lat, 9.5 + true_cx / m_lon, 51.9, m_lon, 111320.0) < 5.0
    assert result["n_turns"] == pytest.approx(airspeed / radius * t[-1] / (2 * math.pi), abs=0.3)
    assert result["drift_speed"] == pytest.approx(drift, abs=0.2)


def _circling(t, drift, radius=30.0, airspeed=9.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    x = drift * t + radius * np.cos(airspeed / radius * t) + rng.normal(0, noise, len(t))
    y = radius * np.sin(airspeed / radius * t) + rng.normal(0, noise, len(t))
    return x, y


class TestCountTurns:
    @pytest.mark.parametrize("dt", [1.0, 8.0])
    @pytest.mark.parametrize("drift", [0.0, 4.0, 8.0, 9.0, 12.0])
    def test_independent_of_drift(self, drift, dt):
        t = np.arange(0.0, 200.0, dt)
        x, y = _circling(t, drift, noise=1.0)
        assert count_turns(x, y, t) == pytest.approx(0.3 * t[-1] / (2 * math.pi), abs=0.5)

    def test_straight_flight_has_no_turns(self):
        t = np.arange(200.0)
        noise = np.random.default_rng(0).normal(0, 1.5, (2, 200))
        assert count_turns(9 * t + noise[0], 2 * t + noise[1], t) < 0.3


def test_several_fixes_per_second(monkeypatch):
    _use_flat_dem(monkeypatch, 100.0)
    t = np.arange(0.0, 100.0, 0.5)
    x, y = _circling(t, 4.0)
    m_lon = 111320.0 * math.cos(math.radians(51.9))
    coords = [[9.5 + a / m_lon, 51.9 + b / 111320.0, 600.0 + 2 * s] for a, b, s in zip(x, y, t)]
    result = estimate_centerline_ekf(coords, list(np.floor(t)), None, 0, len(t) - 1)
    assert result["n_turns"] == pytest.approx(0.3 * t[-1] / (2 * math.pi), abs=0.3)
    with pytest.raises(ValueError, match="timestamps"):
        estimate_centerline_ekf(coords, [0.0] * len(t), None, 0, len(t) - 1)


@pytest.mark.parametrize(("n", "radius", "drift", "top_climb"), [
    (200, 30.0, 5.0, -1.0),   # sinking while still circling at the top
    (10, 30.0, 0.0, 2.0),     # less than half a turn
    (240, 100.0, 0.0, 2.0),   # 70 s per circle
    (240, 100.0, 4.0, 2.0),
])
def test_start_leads_to_the_true_centre(n, radius, drift, top_climb):
    t = np.arange(float(n))
    climb = np.where(t < n - 45, 2.0, top_climb)
    alts = 600.0 + np.concatenate([[0.0], np.cumsum(climb[:-1])])
    errors = []
    for seed in range(5):
        x, y = _circling(t, drift, radius, noise=1.0, seed=seed)
        x0, P0, sigma, v_tan = _init_state(x, y, alts, t)
        xs, _Ps, _h = _run_filter(x, y, alts, t, alts, x0, P0, sigma, v_tan)
        errors.append(math.hypot(xs[-1][0], xs[-1][1]))
    assert np.median(errors) < 5.0


def test_trigger_hardly_moves_when_the_segment_start_is_trimmed():
    """Real circles are not round: the pilot shifts them by some metres every turn.
    The line 200 m below the climb must not follow each of these shifts."""
    t = np.arange(240.0)
    alts = 600.0 + 1.5 * t
    spreads, errors = [], []
    for seed in range(5):
        x, y = _circling(t, 3.0, noise=0.5, seed=seed)
        turns = np.arange(0.0, 260.0, 20.0)
        shift = np.random.default_rng(seed + 100).normal(0, 8.0, (2, len(turns)))
        x, y = x + np.interp(t, turns, shift[0]), y + np.interp(t, turns, shift[1])
        x0, P0, sigma, v_tan = _init_state(x, y, alts, t)
        xs, _Ps, _h = _run_filter(x, y, alts, t, alts, x0, P0, sigma, v_tan)
        # The filter ends at the bottom, so its last states are those of trimmed segments.
        ends = np.array([s[:2] + s[2:4] * (400.0 - s[7]) for s in xs[-41::5]])
        spreads.append(np.linalg.norm(ends - np.median(ends, axis=0), axis=1).max())
        errors.append(np.linalg.norm(ends - [-400.0, 0.0], axis=1).max())  # drift / climb = 2
    assert np.median(spreads) < 60.0
    assert np.median(errors) < 80.0


class TestGroundTrigger:
    def test_flat_terrain_bisection(self):
        flat_elev = 650.0
        arr, transform = _flat_dem(flat_elev)

        lon, lat, elev = find_ground_trigger(
            cx_bottom=0.0, cy_bottom=0.0, s_x=0.3, s_y=-0.1, h_bottom=800.0,
            lon_ref=9.5, lat_ref=51.9, m_per_deg_lon=68000.0, m_per_deg_lat=111320.0,
            arr=arr, transform=transform,
        )
        assert abs(elev - flat_elev) < 1.0

        dh = flat_elev - 800.0  # negative
        expected_lon = 9.5 + (0.3 * dh) / 68000.0
        expected_lat = 51.9 + (-0.1 * dh) / 111320.0
        assert abs(lon - expected_lon) < 1e-5
        assert abs(lat - expected_lat) < 1e-5

    def test_no_dem_coverage_returns_none(self):
        arr, transform = _flat_dem(0.0)  # 0 is the DEM loader's nodata fill
        result = find_ground_trigger(
            cx_bottom=0.0, cy_bottom=0.0, s_x=0.0, s_y=0.0, h_bottom=800.0,
            lon_ref=9.5, lat_ref=51.9, m_per_deg_lon=68000.0, m_per_deg_lat=111320.0,
            arr=arr, transform=transform,
        )
        assert result is None

    def test_terrain_never_reached_returns_none(self):
        # Terrain sits below the segment bottom minus max_drop everywhere.
        arr, transform = _flat_dem(650.0)
        result = find_ground_trigger(
            cx_bottom=0.0, cy_bottom=0.0, s_x=0.0, s_y=0.0, h_bottom=2000.0,
            lon_ref=9.5, lat_ref=51.9, m_per_deg_lon=68000.0, m_per_deg_lat=111320.0,
            arr=arr, transform=transform, max_drop=800.0,
        )
        assert result is None


class TestEstimateCenterlineEkf:
    def test_recovers_trigger_point_on_flat_terrain(self, monkeypatch):
        coords, times, pressure_alts, truth = _make_synthetic_thermal()
        flat_elev = truth["h_bottom"] - 150.0
        _use_flat_dem(monkeypatch, flat_elev)

        result = estimate_centerline_ekf(coords, times, pressure_alts, 0, len(coords) - 1)

        assert result["ground_elevation"] == pytest.approx(flat_elev, abs=2.0)

        true_lon, true_lat = _true_center_lonlat(truth, flat_elev)
        dist = _lonlat_dist_m(
            result["trigger_point"][0], result["trigger_point"][1],
            true_lon, true_lat,
            truth["m_per_deg_lon"], truth["m_per_deg_lat"],
        )
        assert dist < 15.0

    def test_core_line_bottom_matches_truth(self, monkeypatch):
        coords, times, pressure_alts, truth = _make_synthetic_thermal()
        flat_elev = truth["h_bottom"] - 150.0
        _use_flat_dem(monkeypatch, flat_elev)

        result = estimate_centerline_ekf(coords, times, pressure_alts, 0, len(coords) - 1)

        # core_line goes [ground_trigger, bottom, ..., top]; index 1 is the
        # filtered center at the segment's lowest fix, where the reverse-time
        # filter has had the whole segment to converge.
        coords_out = result["core_line"]["geometry"]["coordinates"]
        bottom_lon, bottom_lat, bottom_alt = coords_out[1]
        assert bottom_alt == pytest.approx(truth["h_bottom"], abs=1.0)

        true_lon, true_lat = _true_center_lonlat(truth, truth["h_bottom"])
        dist = _lonlat_dist_m(
            bottom_lon, bottom_lat, true_lon, true_lat,
            truth["m_per_deg_lon"], truth["m_per_deg_lat"],
        )
        assert dist < 15.0

    def test_raises_on_short_segment(self):
        coords, times, pressure_alts, _truth = _make_synthetic_thermal(n=180)
        with pytest.raises(ValueError, match="too short"):
            estimate_centerline_ekf(coords, times, pressure_alts, 0, 3)

    def test_raises_on_small_altitude_gain(self):
        coords, times, pressure_alts, _truth = _make_synthetic_thermal(true_w=1.0)  # net climb ~0
        with pytest.raises(ValueError, match="Altitude gain"):
            estimate_centerline_ekf(coords, times, pressure_alts, 0, len(coords) - 1)

    def test_works_without_pressure_alts(self, monkeypatch):
        """Vario update should be skippable when baro data is unavailable."""
        coords, times, _pressure_alts, truth = _make_synthetic_thermal()
        flat_elev = truth["h_bottom"] - 150.0
        _use_flat_dem(monkeypatch, flat_elev)

        zero_pressure_alts = [0.0] * len(coords)
        result = estimate_centerline_ekf(coords, times, zero_pressure_alts, 0, len(coords) - 1)
        assert result["trigger_point"] is not None


def _flat_tile(ground: float):
    from rasterio.transform import from_bounds

    return np.full((100, 100), ground), from_bounds(9.9, 50.9, 10.1, 51.1, 100, 100)


@pytest.mark.parametrize("drop", [300.0, 850.0, 1800.0])
def test_ground_trigger_reaches_deep_terrain(drop):
    arr, transform = _flat_tile(200.0)
    result = find_ground_trigger(0, 0, 0.5, 0.0, 200.0 + drop, 10.0, 51.0, 70000.0, 111320.0,
                                  arr, transform)
    assert result is not None
    lon, _lat, elev = result
    assert elev == 200.0
    assert lon == pytest.approx(10.0 - 0.5 * drop / 70000.0, abs=1e-5)


def test_ground_trigger_none_when_line_leaves_tile():
    arr, transform = _flat_tile(200.0)
    assert find_ground_trigger(0, 0, 10.0, 0.0, 1800.0, 10.0, 51.0, 70000.0, 111320.0,
                                arr, transform) is None


def test_linear_trigger_is_where_the_line_meets_sloping_terrain(monkeypatch):
    """The ground falls away below the line, so its height under the climb is no guide."""
    coords, times, _p, truth = _make_synthetic_thermal(radius=20.0, s_x=1.0, s_y=0.0)
    lon0, m_lon = truth["lon_ref0"], truth["m_per_deg_lon"]
    transform = from_bounds(9.4, 51.8, 9.6, 52.0, 1000, 1000)
    x = (9.4 + 0.2 * np.arange(1000) / 1000 - lon0) * m_lon
    arr = np.tile(np.clip(600.0 + 0.5 * x, 1.0, None), (1000, 1))
    monkeypatch.setattr(dem_source, "get_dem_array", lambda bbox, res_m=30: (arr, transform, None))

    result = analyze_thermal_segment(coords, times, 0, len(coords) - 1)
    # Line: h = 800 + x, ground: h = 600 + x / 2, so they meet at x = -400, h = 400.
    assert result["ground_elevation"] == pytest.approx(400.0, abs=15.0)
    assert (result["trigger_point"][0] - lon0) * m_lon == pytest.approx(-400.0, abs=20.0)

    section = thermal_cross_section(coords, times, 0, len(coords) - 1)
    assert section["regression"]["alt"][0] == result["ground_elevation"]
