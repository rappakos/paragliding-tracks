# paragliding-tracks — agent guidance

FastAPI backend + MapLibre frontend: thermal trigger overlays for the German flatlands,
and IGC track upload with thermal core analysis (linear regression and EKF).
`README.md` lists known issues; `EKF_MODEL.md` describes the model and its status.

## Running

- Python 3.11+. Install: `.venv/bin/pip install -e ".[dev,igc]"`
- From the repo root: `.venv/bin/uvicorn app.main:app --reload` → http://localhost:8000
- `.env` (see `.env.example`); DEM downloads need `OPENTOPOGRAPHY_API_KEY`.

## Layout

- `app/routers/` for HTTP, `app/services/` for computation, `app/db.py` for SQLite,
  `app/cache.py` for the diskcache caches.
- `web/index.html` is the whole frontend: plain JS, libraries from CDNs.
- It runs in an nginx subfolder on the server. The backend has no prefix setting;
  `API_BASE` in `web/index.html` is derived from the browser path. Every request to the
  backend must go through it, including image and tile URLs.

## Data — read before changing the schema

`init_db()` in `app/db.py` **deletes the database** (`data/tracks.db`, with uploaded
tracks and bookmarks) at startup when `_SCHEMA_VERSION` differs from the stored version.
On the server this happens on the first restart after a pull. Don't raise
`_SCHEMA_VERSION` without asking. Prefer a non-destructive migration like the existing
`ALTER TABLE`, and say clearly when a change would drop data.

## External data

DEM requests go to OpenTopography with a personal API key. Reuse the cache and avoid
per-point downloads (see known issue 1 in `README.md`).

## Verification

`.venv/bin/python -m pytest` and `.venv/bin/ruff check .` (line length 100). Check
map and chart changes in the browser.
