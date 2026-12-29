# EKF Model — Thermal Trigger-Point Estimation (time-based)

Extended Kalman Filter that fits a stationary, wind-leaning thermal plume to a
manually selected climb segment of a paraglider IGC track, then extrapolates the
plume centerline down to the ground (DEM intersection) to locate the trigger point.

The filter marches in **IGC sample time** `t`. Height is a state; the
stationary-plume assumption enters only through how the center advances with height
(`dC/dt = s·(w − w_sink)`).

## Status (2026-07-09)

**Phase 1 implemented** in `app/services/thermal_ekf.py`: drifting-circle init (§7),
H1 (GPS) + H2 (vario) updates (§5-6), reverse-time driver (§6), ground-trigger
bisection (§8, without covariance propagation). Wired into
`POST /igc/tracks/{id}/analyze` via `method: "ekf"` (`app/routers/igc.py`), with a
method dropdown in the frontend's Analyze panel (`web/index.html`). Tests in
`tests/test_thermal_ekf.py` (synthetic noiseless-thermal generator + circle-fit/
bisection unit tests), all passing.

Validated against real bookmarked segments in the local DB (`data/tracks.db`):
bookmark 8 ("Boerry 1") matches the linear-regression estimate closely (ground
elevation 71.6m vs 71.7m). Bookmark 7 ("Rammi 2") returns `trigger_point: null` —
traced to a genuinely steep real-world lean (`|s| ≈ 1.3-1.7`, cross-checked against
the linear-regression method's own independent drift estimate of ≈1.47 for the same
segment — they agree), which would require the plume centerline to drift over a
kilometer sideways within the 800m default `max_drop` search window. The bisection
correctly declines rather than returning a physically dubious point; this is not a
divergence bug, and the frontend already handles a `null` trigger gracefully.

**Deferred to Phase 2**: H3 advection regularizer (needs a wind-at-height
interpolation helper — `app/services/wind.py` currently only returns discrete
925/850/700hPa levels, not a continuous `U(h)`), RTS smoothing, the
covariance-propagated uncertainty ellipse, and the altitude tapering of `w` near
the surface mentioned in §8 — the tapering is specifically what would resolve
steep-lean cases like bookmark 7's.

The ground search now marches down up to 2000 m below the lowest fix and takes the first
terrain crossing (it was 800 m), so the bookmark 7 result above may no longer hold.

---

## 1. Coordinate frame

Local metric frame (UTM or ENU): `x` east, `y` north, `z` up, all in meters.
Angles in radians, speeds in m/s.

## 2. State vector (8 states)

```
x = [ C_x, C_y, s_x, s_y, φ, R, w, h ]ᵀ
```

| # | symbol | meaning | unit |
|---|--------|---------|------|
| 0 | `C_x`  | plume centerline east position at current height | m |
| 1 | `C_y`  | plume centerline north position at current height | m |
| 2 | `s_x`  | lean slope `dC_x/dh` (east) | — |
| 3 | `s_y`  | lean slope `dC_y/dh` (north) | — |
| 4 | `φ`    | pilot orbital phase | rad |
| 5 | `R`    | circle radius | m |
| 6 | `w`    | core updraft speed | m/s |
| 7 | `h`    | pilot height | m |

Pilot ground position is **not** a state; it is the output of the measurement
function: `X = C_x + R·cos φ`, `Y = C_y + R·sin φ`, `Z = h`.

## 3. Known inputs / parameters

| symbol | meaning | typical |
|--------|---------|---------|
| `U(h) = (U_x, U_y)` | openmeteo wind interpolated to height `h` (control) | — |
| `v_tan` | air-relative tangential speed | 9 m/s |
| `w_sink` | air-relative sink rate | 1 m/s |
| `σ` | circling direction (+1 / −1) | ±1 |

`U(h)` is obtained by (linear) interpolation of the openmeteo wind over the
pressure-level heights; `dU/dh` is the slope of that interpolation at the current
height (needed for `H3`).

---

## 4. Process model (continuous)

```
Ċ_x = s_x · (w − w_sink)
Ċ_y = s_y · (w − w_sink)
ṡ_x = 0                  (+ Q_s : lean random walk)
ṡ_y = 0                  (+ Q_s)
φ̇  = σ · v_tan / R
Ṙ  = 0                  (+ Q_R)
ẇ  = 0                  (+ Q_w : lets updraft vary with height)
ḣ  = w − w_sink
```

### Process Jacobian `F = ∂f/∂x` (8×8, nonzero entries)

```
∂Ċ_x/∂s_x = (w − w_sink)     ∂Ċ_x/∂w = s_x
∂Ċ_y/∂s_y = (w − w_sink)     ∂Ċ_y/∂w = s_y
∂φ̇ /∂R   = −σ · v_tan / R²
∂ḣ /∂w    = 1
```

All other entries are 0. Rows for `s_x, s_y, R, w` are pure random walk (zero `F`
rows, driven only by `Q`).

### Discretization (Euler; RK4 optional)

```
x⁻      = x + f(x)·Δt
Φ       = I + F·Δt
P⁻      = Φ · P · Φᵀ + Q·|Δt|
```

`Q = diag(q_C, q_C, q_s, q_s, q_φ, q_R, q_w, q_h)`. The trigger depends mainly on `q_s`
(lean wander) and `q_C` (centre wander), which have to be tuned together; see §9.

> Reverse-time run: initialize at the **top** of the track (best-centered) and
> integrate downward with `Δt < 0`, so `ḣ < 0`. Use `|Δt|` for the `Q` term.

---

## 5. Measurement models & Jacobians

Column order everywhere: `[ C_x, C_y, s_x, s_y, φ, R, w, h ]`.
Apply the three updates **sequentially** each step (different noise scales →
avoids an ill-conditioned stacked `R`).

### H1 — GPS 3D position (per sample)

```
z1   = [X_gps, Y_gps, Z_gps]ᵀ
h1(x)= [ C_x + R·cos φ ,
         C_y + R·sin φ ,
         h            ]
```

```
        C_x  C_y  s_x  s_y     φ         R      w   h
H1 =  [  1    0    0    0   −R·sinφ    cosφ    0   0     # ∂X
         0    1    0    0    R·cosφ    sinφ    0   0     # ∂Y
         0    0    0    0     0         0      0   1 ]   # ∂Z
```

`R1 = diag(σ_xy², σ_xy², σ_z²)`.

### H2 — vario (per sample; observes `w`)

```
z2   = dz/dt              (from pressure-altitude difference)
h2(x)= w − w_sink
```

```
        C_x  C_y  s_x  s_y   φ   R   w   h
H2 =  [  0    0    0    0    0   0   1   0 ]
```

`R2 = σ_vario²` — small (baro rate is precise).

### H3 — advection pseudo-measurement (per sample; regularizes lean toward U/w)

```
z3   = [0, 0]ᵀ
g(x) = [ s_x·w − U_x(h) ,
         s_y·w − U_y(h) ]
innovation = z3 − g(x) = −g(x)
```

```
        C_x  C_y  s_x  s_y   φ   R    w      h
H3 =  [  0    0    w    0    0   0   s_x   −dU_x/dh     # ∂g_x
         0    0    0    w    0   0   s_y   −dU_y/dh ]   # ∂g_y
```

`R3 = diag(r_adv, r_adv)` — the trust knob: small → lean follows wind, large →
lean free to follow the circle-centroid drift in the data.

---

## 6. Pseudo-code

### Prediction

```
function predict(x, P, dt):
    # f(x)
    climb = x.w - w_sink
    f = zeros(8)
    f[C_x] = x.s_x * climb
    f[C_y] = x.s_y * climb
    f[phi] = sigma * v_tan / x.R
    f[h]   = climb
    # (f[s_x]=f[s_y]=f[R]=f[w]=0)

    x_pred = x + f * dt
    x_pred.phi = wrap_to_pi(x_pred.phi)

    # F (continuous)
    F = zeros(8,8)
    F[C_x, s_x] = climb;   F[C_x, w] = x.s_x
    F[C_y, s_y] = climb;   F[C_y, w] = x.s_y
    F[phi, R]   = -sigma * v_tan / x.R**2
    F[h,   w]   = 1

    Phi = I(8) + F * dt
    P_pred = Phi @ P @ Phi.T + Q * abs(dt)
    return x_pred, P_pred
```

### Update (generic EKF, called once per measurement)

```
function update(x, P, z, h_pred, H, Rm):
    y = z - h_pred                      # innovation (for H3: h_pred=g(x), z=0)
    S = H @ P @ H.T + Rm
    K = P @ H.T @ inv(S)
    x = x + K @ y
    x.phi = wrap_to_pi(x.phi)
    # Joseph form for numerical stability
    A = I(8) - K @ H
    P = A @ P @ A.T + K @ Rm @ K.T
    return x, P
```

### One filter step

```
function step(x, P, meas, dt):
    x, P = predict(x, P, dt)

    # 1) GPS
    z1  = [meas.X, meas.Y, meas.Z]
    hp1 = [x.C_x + x.R*cos(x.phi), x.C_y + x.R*sin(x.phi), x.h]
    x, P = update(x, P, z1, hp1, H1(x), R1)

    # 2) vario
    z2  = meas.dz_dt
    hp2 = x.w - w_sink
    x, P = update(x, P, z2, hp2, H2, R2)

    # 3) advection constraint
    Ux, Uy   = wind(x.h);  dUx, dUy = wind_slope(x.h)
    z3  = [0, 0]
    hp3 = [x.s_x*x.w - Ux, x.s_y*x.w - Uy]
    x, P = update(x, P, z3, hp3, H3(x, dUx, dUy), R3)

    return x, P
```

### Driver (reverse-time, top → bottom, then smooth)

```
function run(track, x0, P0):
    order = sort_by_time_descending(track)      # start at top
    xs, Ps = [], []
    x, P = x0, P0
    for k in 1..len(order):
        dt = order[k].t - order[k-1].t          # negative
        x, P = step(x, P, order[k], dt)
        xs.append(x); Ps.append(P)
    return RTS_smoother(xs, Ps)                  # optional but recommended
```

## 7. Initialization (top of track)

Fit a drifting circle to the last 40 s (at least 10 fixes), or the last 100 s if 40 s
hold less than a full turn:

```
p(t) = c + v·t + a·cos(ω·t) + b·sin(ω·t)
```

`ω` by grid search, the rest by linear least squares. Then `(C_x, C_y) = c` at the
top, `R = |a| ≈ |b|`, `σ` from the sense of `(a, b)`, `φ` from the last fix, `h`, `w`
from the top, and `s = v / climb` with `|climb|` at least 0.5 m/s and its sign kept, so
that the centre starts out moving with `v` also when the pilot sinks at the top.

Below 0.6 turns drift and `ω` cannot be separated. Then a still circle with `s = 0` and
`v_tan` = 9 m/s is used. This is good in weak wind, but off by about 20 m in 4 m/s drift.

`v_tan = R·ω` is fitted per segment and then held fixed; the 9 m/s in §3 is only a
typical value. The earlier still-circle fit with `s = 0` and fixed `v_tan` lost the
thermal in strong drift, or started with a radius about twice too large and fell out of
phase with the pilot.

The reported turn count does not use `φ`. It comes from the heading relative to the drift
velocity, which is the centre of a circle fitted to the ground velocities.

Seed `P0` small on `C, R, φ`, larger on `s, w`.

## 8. Ground trigger

After smoothing you have `C(h)`, `s(h)`. Extrapolate below the lowest fix with
`dC/dh = s(h) = U(h)/w(h)` (taper `w` toward the surface) and solve the implicit
intersection with terrain by bisection:

```
find h_g such that  h_g = DEM( C_x(h_g), C_y(h_g) )
```

Propagate the smoothed covariance through the extrapolation and the DEM
interpolation → report the trigger as an uncertainty ellipse, not a point.

## 9. Noise tuning (2026-12-29)

`q_s = 1e-4` (was 0.01) and `q_C = 4` (was 0.01), from 13 bookmarked climbs of 10 flights
(names starting with `simple`). Real circles are neither round nor steady: the filter
misses the next fix by about 9 m, while GPS scatters by about 0.5 m from fix to fix. With a
loose lean and a stiff centre those errors went into the lean and swung the trigger.

`scripts/eval_ekf.py` scores noise settings on bookmarks, read-only and without terrain:

- **trim spread**: how far the centre 200 m below the climb moves when 0-40 s are cut from
  the start of the segment;
- **hold-out error**: the filter stops 50-200 m above the lowest circle, and its line is
  extended down to that circle's centre.

| median, m | trim spread | 50 m | 100 m | 150 m | 200 m |
|---|---|---|---|---|---|
| linear fit | 20 | 49 | 71 | 92 | 103 |
| EKF before | 281 | 36 | 52 | 117 | 148 |
| EKF now | 49 | 21 | 48 | 64 | 86 |

- The optimum is flat: `q_s` 1e-5 to 1e-3 with `q_C` 2 to 15 gives similar hold-out errors.
- Tuned on nine flights and tested on the tenth, in turn, the trim spread fell by about 80 %
  and the hold-out error by about 30 %, so this is not overfitting.
- 4 of 46 hold-out errors grew by more than 25 m, 22 shrank by more than that.
- `σ_vario = 1.0` and `σ_z = 1.5` would fit the data better (most of the vario error is real
  climb variation within a circle), but neither these nor `q_φ` and `q_R` improved the
  trigger, so they are unchanged.
- Only simple climbs were used. A lean that changes strongly with height may need a larger
  `q_s`.
- Segments should end while still circling: straight flight at the top spoils the start (§7).
