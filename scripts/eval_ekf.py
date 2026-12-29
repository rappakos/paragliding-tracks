"""Score the thermal EKF on bookmarked climbs, without terrain data.

Reads the bookmarks read-only. For each climb it prints

  xy, z, vario  squared one-step error / expected variance (1 = noise settings fit the data)
  lag           correlation of each horizontal error with the next one (0 = random)
  trim          largest move of the centre 200 m below the climb when 0-40 s are cut
                from its start, m
  h50 ... h200  hold-out: the filter stops that many metres above the lowest circle and
                its line is extended down to it; distance to that circle's centre, m

Usage, from the repo root:
  .venv/bin/python scripts/eval_ekf.py
  .venv/bin/python scripts/eval_ekf.py --set vario=1.0 z=1.5 --set vario=1.0 z=1.5 s=1e-4
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services import thermal_ekf as ekf  # noqa: E402

Q_INDEX = {"C": [0, 1], "s": [2, 3], "phi": [4], "R": [5], "w": [6], "h": [7]}
SIGMAS = {"xy": ekf.SIGMA_XY, "z": ekf.SIGMA_Z, "vario": ekf.SIGMA_VARIO}
Q_DEFAULT = ekf.Q_DIAG.copy()

REFERENCE_SECONDS = 40.0
TRIMS = range(0, 45, 5)      # s
BELOW = 200.0                # m
HOLD_OUTS = (50, 100, 150, 200)
COLUMNS = ["xy", "z", "vario", "lag", "trim"] + [f"h{d}" for d in HOLD_OUTS]


def load_climbs(db: Path, pattern: str) -> list[tuple]:
    """[(id, name, track_filename, (x, y, alt, t, pressure_alt)), ...]"""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT id, name, track_filename, fixes FROM bookmarks WHERE name LIKE ? ORDER BY id",
            (pattern,)).fetchall()
    finally:
        con.close()
    climbs = []
    for id_, name, filename, fixes in rows:
        fixes = json.loads(fixes)
        coords = np.array(fixes["coords"], dtype=float)
        t = np.array(fixes["times"], dtype=float)
        pressure = np.array(fixes.get("pressure_alts") or np.zeros(len(t)), dtype=float)
        x, y, *_ = ekf._to_local_xy(coords[:, 0], coords[:, 1])
        climbs.append((id_, name, filename, (x, y, coords[:, 2], t, pressure)))
    return climbs


def set_noise(settings: dict[str, float]) -> None:
    """Defaults from thermal_ekf plus overrides: sigmas xy, z, vario; Q entries as Q_INDEX."""
    sigma = {k: settings.get(k, v) for k, v in SIGMAS.items()}
    ekf.R1_MAT = np.diag([sigma["xy"]**2, sigma["xy"]**2, sigma["z"]**2])
    ekf.R2_MAT = np.array([[sigma["vario"]**2]])
    q = Q_DEFAULT.copy()
    for key, index in Q_INDEX.items():
        if key in settings:
            q[index] = settings[key]
    ekf.Q_DIAG = q


def run(x, y, alt, t, pressure):
    """The real filter, with every update recorded as (error, expected covariance)."""
    records = []
    original = ekf._update

    def recording(state, P, z, h_pred, H_mat, R_mat):
        records.append((z - h_pred, H_mat @ P @ H_mat.T + R_mat))
        return original(state, P, z, h_pred, H_mat, R_mat)

    x0, P0, sigma, v_tan = ekf._init_state(x, y, alt, t)
    ekf._update = recording
    try:
        xs, Ps, _ = ekf._run_filter(x, y, alt, t, pressure, x0, P0, sigma, v_tan)
    finally:
        ekf._update = original
    gps = [r for r in records if len(r[0]) == 3]
    vario = [r for r in records if len(r[0]) == 1]
    return np.array(xs), Ps, gps, vario


def _from_line(state, h):
    return state[[ekf.C_X, ekf.C_Y]] + state[[ekf.S_X, ekf.S_Y]] * (h - state[ekf.H])


def ekf_centre(climb, xs):
    """centre_at() for one finished run. The filter goes from the top down, so leaving out
    the lowest fixes only stops it earlier, unless that shortens the window its start is
    fitted to."""
    t = climb[3]

    def centre_at(climb, first: int, h: float) -> np.ndarray:
        if t[-1] - t[first] > max(ekf._INIT_SECONDS):
            return _from_line(xs[np.count_nonzero(np.diff(t[first:]))], h)
        return _from_line(run(*(a[first:] for a in climb))[0][-1], h)

    return centre_at


def linear_centre(climb, first: int, h: float) -> np.ndarray:
    x, y, alt, *_ = (a[first:] for a in climb)
    return np.array([np.polyval(np.polyfit(alt, v, 1), h) for v in (x, y)])


def extrapolation_scores(climb, centre_at) -> list[float]:
    """[trim, hold-outs...] for centre_at(climb, first fix used, height)."""
    x, y, alt, t, _ = climb
    h = alt.min() - BELOW
    ends = np.array([centre_at(climb, int(np.searchsorted(t, t[0] + s)), h) for s in TRIMS])
    scores = [np.linalg.norm(ends - np.median(ends, axis=0), axis=1).max()]

    low = t <= t[0] + REFERENCE_SECONDS
    reference = ekf._fit_drifting_circle(x[low], y[low], t[low] - t[low].mean())[0]
    h_ref = alt[low].mean()
    for depth in HOLD_OUTS:
        first = int(np.argmax(alt >= h_ref + depth))
        enough = alt.max() >= h_ref + depth and t[-1] - t[first] >= REFERENCE_SECONDS
        scores.append(np.linalg.norm(centre_at(climb, first, h_ref) - reference)
                      if enough else np.nan)
    return scores


def score_ekf(job) -> list[float]:
    climb, settings = job
    set_noise(settings)
    xs, _, gps, vario = run(*climb)
    e = np.array([r[0] for r in gps])
    xy = np.mean([v[:2] @ np.linalg.solve(S[:2, :2], v[:2]) / 2 for v, S in gps])
    z = np.mean([v[2]**2 / S[2, 2] for v, S in gps])
    vario = np.mean([v[0]**2 / S[0, 0] for v, S in vario]) if vario else np.nan
    lag = (e[1:, :2] * e[:-1, :2]).sum() / (e[:, :2]**2).sum()
    return [xy, z, vario, lag, *extrapolation_scores(climb, ekf_centre(climb, xs))]


def score_linear(climb) -> list[float]:
    return [np.nan] * 4 + extrapolation_scores(climb, linear_centre)


def print_table(title: str, climbs: list[tuple], table: np.ndarray, medians_only: bool) -> None:
    print(f"\n{title}\n{'':32}" + "".join(f"{c:>8}" for c in COLUMNS))
    rows = [] if medians_only else [(f"{c[0]:>3} {c[1][:27]}", r) for c, r in zip(climbs, table)]
    for label, row in rows + [("median", np.nanmedian(table[:, 4:], axis=0))]:
        if label == "median":
            row = np.concatenate([[np.nanmedian(c) if np.isfinite(c).any() else np.nan
                                   for c in table[:, :4].T], row])
        cells = [f"{v:8.2f}" if i < 4 else f"{v:8.0f}" for i, v in enumerate(row)]
        print(f"{label:32}" + "".join(c.replace("nan", "  -") for c in cells))


def _parse(pairs: list[str]) -> dict[str, float]:
    settings = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        if key not in SIGMAS and key not in Q_INDEX:
            raise SystemExit(f"Unknown setting {key!r}. Use {', '.join([*SIGMAS, *Q_INDEX])}.")
        settings[key] = float(value)
    return settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", type=Path, default=ROOT / "data" / "tracks.db")
    parser.add_argument("--name", default="simple%", help="LIKE pattern for the bookmark name")
    parser.add_argument("--set", nargs="+", action="append", default=[], metavar="KEY=VALUE",
                        help="one noise setting to score; repeat to compare several")
    parser.add_argument("--medians", action="store_true", help="only print the median rows")
    args = parser.parse_args()

    climbs = load_climbs(args.db, args.name)
    if not climbs:
        raise SystemExit("No matching bookmarks.")
    print_table("linear fit", climbs, np.array([score_linear(c[3]) for c in climbs]), args.medians)
    with ProcessPoolExecutor() as pool:
        for settings in [{}] + [_parse(pairs) for pairs in args.set]:
            table = np.array(list(pool.map(score_ekf, [(c[3], settings) for c in climbs])))
            title = " ".join(f"{k}={v:g}" for k, v in settings.items()) or "current settings"
            print_table(title, climbs, table, args.medians)


if __name__ == "__main__":
    main()
