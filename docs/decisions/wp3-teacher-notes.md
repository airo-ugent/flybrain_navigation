# WP3 record: the teacher, the y_free chain and offline labels

Status: recorded 2026-10-08 (sprint 6, task 2). Authorities: docs/04 sections 1.4 to 1.6, docs/05
sections 5.2, 6.3, 6.4 and 6.7, docs/06 section 2.1. A working teacher in plain numpy; nothing frozen
or registered. Open items for the PI at the end.

## What exists

| Module | Content |
|---|---|
| `flybrain/teacher/grid.py` | map-frame occupancy grid (0.05 m): `floor_plan` (rectangles), `scan_points` (both nanoScan3 streams in base_link, within 5 m), `to_map`, `off_plan` / `with_scan` (scan hits more than 1.5 cells from a floor-plan obstacle are added; hits on walls belong to the floor plan), `clearance` (distance field), `lookup` |
| `flybrain/teacher/planner.py` | `cost_to_go` (8-connected Dijkstra from the goal over cells with floor clearance above the body radius), `route` (downhill from any pose), `carrot` (2.5 m along the route, or the goal) |
| `flybrain/teacher/mppi.py` | MPPI in HM-c: `noise(seed, k)`, `saturate` (the teacher's bounds, then the shared cap), `rollout` (the docs/05 6.7 smoothing from the logged twist, planar body with v_y = kappa_c omega), `cost`, `step`, `dart` |
| `flybrain/readout/hmc.py` | the HM-c stages shared by the twin, the teacher and the readout: `KAPPA_C`, `V_CAP`, `TAU_CMD`, `hm_c`, `saturate`, `smooth` (numpy only, so the simulator's Python imports it) |
| `flybrain/teacher/labels.py` | `scene` (floor plan, scanner origins and goal from the episode), `people_states` (backward differences), `noise_ceiling` and `NOISE_CEILING`, `label` (both chains along a logged trajectory), `write` (labels.npz and manifest.yaml under data/derived/teacher_labels/<hash>/) |
| `flybrain/teacher/run_labels.py` | runner for a twin episode: labels for seeds 0 and 1, the noise ceiling against its bar, statistics, figure, MLflow (WP3-teacher); no import from sim/ |

g_hat and e_perp are not duplicated: the runner calls `flybrain.readout.goal.fit_g_hat` and `e_perp`.

Tests (tests/unit/test_teacher.py, 10, about 20 s at K = 1,024): the planner's cost-to-go equals the
known shortest route around a wall (0.1 (20 + 10 sqrt 2) m) and the route's length equals it; the carrot
sits 2.5 m ahead on a straight route and at the goal when the goal is closer; MPPI passes an occupied
disc and a person walking towards it at 0.3 m/s with a positive gap beyond the body circle (0.35 m and
0.74 m at K = 256); y_free equals y bit for bit in a room without clutter and y differs once a box enters
the scan; same seed gives the same command, another seed does not; DART noise is a function of (seed, k)
and saturated, and the teacher's saturation ends in the shared cap; people velocities from logged
positions change y and are causal (backward differences); the noise ceiling is 1 for identical streams
and undefined (NaN, so failing) for e = 0; PARAMS keeps ints as ints.

## Choices where the plan is silent [design]

1. **numpy, not PyTorch** (docs/04 1.5 says PyTorch): the task asked for numpy; about 2.5 ms per step
   per chain at K = 256 samples, H = 100 steps (the 2 s horizon at the 20 ms sync period); about 7.5 ms
   at K = 1,024 (item 11).
2. **Noise.** Standard normal draws from `default_rng([seed, k])`, held piecewise constant over 0.2 s
   (10 rollout steps). Independent per-step draws explored too little: the base stalled in front of a
   disc. SD 0.1 m/s and 0.4 rad/s, temperature 0.05.
3. **Rollouts** start from the logged twist (v_x, omega) and pass each sample through the smoothing
   c += (T_sync / tau_cmd)(u - c); the chain's output is its own smoothed command (its previous command
   is the smoothing state). Warm start: the weighted plan shifted by one step.
4. **Saturation** keeps HM-c: 0 <= v_x (no reversing) and |omega| <= omega_max are the teacher's own
   bounds; then the shared cap of `flybrain/readout/hmc.py` cuts v_x so that ||(v_x, kappa_c omega)|| <=
   0.4 m/s with omega kept. docs/05 6.7 scales (v_x, v_y) without omega, which would break
   v_y = kappa_c omega. Since the review the twin applies the same function (it used the docs/05 text,
   scaling (v_x, v_y)); KAPPA_C, V_CAP and TAU_CMD are defined once. The scripted episodes never reach
   the cap (top speed 0.31 m/s), so recorded episodes are unaffected. Which rule holds is open.
5. **Costs** (per rollout, means over the horizon): distance to the carrot (1); clearance hinge
   20 max(0, 0.4 - d)^2 with d the occupancy clearance less the 0.48 m circumscribed body radius;
   people as 0.3 m discs at constant velocity, hinge 20 max(0, 0.8 - d)^2; 100 per step in contact;
   smoothness ||(u_0 - u_prev) / sigma||^2 / H. No passing-side memory (docs/04 1.5 "keeps a chosen
   passing side until abeam" is not implemented); the warm start gives some persistence.
6. **Maps.** y sees the floor plan plus off-plan scan hits within 5 m and the people; y_free sees the
   floor plan only. Grid and planner bounds are the floor plan's; outside counts as occupied.
7. **Planner** stand-in for SmacPlanner2D: exact grid shortest path on the floor plan, recomputed once
   per goal; a start inside the inflated band joins at the nearest reachable cell.
8. **DART**: N(0, (20% of the range)^2) per output, ranges 0.4 m/s and 2 omega_max, drawn from
   `default_rng([seed, k, 1])`, saturated; the label stays the clean command.
9. **Labels** go to `data/derived/teacher_labels/<hash>/` (hash over the streams SHA-256, floor plan,
   scanner origins, goal, seed and every teacher constant), not beside the frozen episode files. Keys:
   t, y, y_free, e in (v_x, omega); carrot (map frame), phi_c, d_c, f_c. v_y = kappa_c omega throughout.
10. **Episode contract** (since the review; `labels.py` docstring): streams.npz with t, odom_pose,
    twist_fk, scan, lidar_azimuth, and the scene facts the twin now records: `lidar_origin` (S, 2,
    base_link), `floor_rects` (cx, cy, sx, sy) and `floor_bounds` of the floor plan, `route` (goal = its
    last point); optional `people_pose` (T, N, >= 2; x, y first, map frame, NaN absent; velocities by
    backward differences, so step k sees positions up to k: the teacher is privileged but causal) and
    `carrot` (T, 2, map frame). Without `carrot` the planner makes it from the goal. Before the review
    the teacher read `people` (the twin writes `people_pose`), took central differences (one 20 ms frame
    of the future), and took the floor plan and scanner origins from `sim/scenes/room.py` and
    `sim/sensors/range.py` (flybrain importing sim/, against docs/06 principle 1). Episodes recorded
    before the scene streams (20261007T172536Z, 20261008T154509Z) cannot be labelled by the runner any
    more; `scene` says so.
11. **Solver setting and quality bar** (review). At K = 256 the omega label was mostly sampling noise:
    on 20261008T154509Z the R² of e between seeds 0 and 1 was 0.994 (v_x) but -0.746 (omega), the seed
    to seed correlation of y_omega 0.66. The two chains of one seed share the draws (docs/04 1.5 met to
    the letter), but 256 samples at temperature 0.05 leave the weighted mean to a few samples. Scratch
    sweep on that episode (2 x 3,000 steps per setting, seeds 0 and 1; not registered):

    | K | iterations per step | SD omega | temperature | R² of e across seeds (v_x, omega) | Var(e)/Var(y) | wall, 2 seeds |
    |---|---|---|---|---|---|---|
    | 256 | 1 | 0.4 | 0.05 | 0.994, -0.746 | 0.82, 0.44 | 44 s |
    | 256 | 1 | 0.2 | 0.05 | 0.989, 0.717 | 0.86, 0.55 | 45 s |
    | 256 | 1 | 0.4 | 0.5 | 0.978, 0.943 (y_free seed R² 0.81, 0.58) | 0.78, 0.72 | 45 s |
    | 256 | 3 | 0.4 | 0.05 | 0.997, 0.990 | 0.81, 1.01 | 122 s |
    | 256 | 3 | 0.2 | 0.2 | 0.975, 0.27 | 0.81, 0.63 | 121 s |
    | **1,024** | **1** | **0.4** | **0.05** | **0.990, 0.995** | **0.82, 0.45** | 135 s |
    | 1,024 | 1 | 0.2 | 0.2 | 0.979, 0.82 | 0.83, 0.88 | 135 s |
    | 1,024 | 3 | 0.2 | 0.05 | 0.971, 0.988 | 0.81, 0.43 | 382 s |

    Chosen: **K = 1,024**, everything else unchanged (the smallest change that passes; the target's
    variance shares stay those of K = 256). Quality bar [design]: `labels.NOISE_CEILING` = 0.9, the R²
    of e across two seed streams per output; the runner reports it and the open-loop pilot stops after
    the labels when it fails, so a teacher that fails it is not frozen. A third seed pair was not run.

## Run on 20261007T172536Z (static clutter only; before the review fixes)

Command: `scripts/polite_run.sh -c 8 -m 48G -- uv run --frozen --extra frontend python -m
flybrain.teacher.run_labels data/derived/twin_episodes/20261007T172536Z` (14 s). Labels
`data/derived/teacher_labels/be916d9498838a5e/` (seed 0) and `1aa5745f17432491/` (seed 1); figure
`data/figures/WP3-teacher/labels-20261007T172536Z-be916d9498838a5e/labels{,.dark}.{png,svg}`; MLflow
WP3-teacher run 083ccda295e5422daa8fa4606230fc14. Episode files untouched (streams SHA-256 unchanged).
Goal: the episode's final position [stand-in: the scripted episode has no waypoint]; floor plan: the
four walls (the room has no fixed furniture).

| Statistic (1,000 steps; 741 within 1.5 m of a clutter hit) | v_x | omega |
|---|---|---|
| e: mean, SD, max abs, share nonzero | 0, 0, 0, 0 | 0, 0, 0, 0 |
| Var(e) / Var(y), all and near clutter | 0 | 0 |
| y_free seed 0 against seed 1, R^2 | 0.997 | 0.987 |
| teacher noise ceiling (e across seeds), R^2 of e on f_c (time blocks), e_perp SD | undefined (e = 0) | undefined |

**e is exactly zero.** The scripted path keeps every clutter item at least 1.15 m from base_link
(0.67 m beyond the body circle); the 2 s rollouts that reach the 0.88 m clearance band are
already poor on progress, so their weights vanish in double precision (at temperature 0.5, e becomes
nonzero but below 2e-4). Sensitivity (scratch, not registered):
margin 0.8 m gives SD(e) 0.003 m/s and 0.026 rad/s (Var(e)/Var(y) 0.0005 and 0.0017); margin 1.0 m
gives 0.015 m/s and 0.31 rad/s (0.013 and 0.21). On this episode the docs/04 E3 target-variance rule
(Var(e_perp) >= 20% of Var(y) within 1.5 m) fails at the design margin; the H1 courses are meant to be
teacher-driven with DART noise, which will bring the base nearer the clutter than this script does.

## Run on the re-recorded people episode (review fixes, K = 1,024)

`polite_run -c 4 -m 16G -t teacher-labels -- uv run --frozen --extra frontend python -m
flybrain.teacher.run_labels data/derived/twin_episodes/20261008T180823Z`: 2 x 63 s, exit 0. Labels
`data/derived/teacher_labels/3f150588287eae93/` (seed 0) and `3019f0c5171d3e6b/` (seed 1); figure
`data/figures/WP3-teacher/labels-20261008T180823Z-3f150588287eae93/`; MLflow WP3-teacher run
098f64e8043c4a2398fd7809d92e81fc. Goal = the route's last waypoint (from the episode).

| Statistic (3,000 steps; 2,828 within 1.5 m of a clutter hit) | v_x | omega |
|---|---|---|
| **noise ceiling: R² of e, seed 0 against seed 1** (bar 0.9) | **0.997** | **0.993** |
| y_free seed 0 against seed 1, R² | 0.999 | 0.996 |
| e: mean, SD, max abs | -0.061, 0.130, 0.350 | 0.114, 0.551, 1.60 |
| Var(e) / Var(y), all and near clutter | 0.82, 0.89 | 0.45, 0.45 |
| R² of e on f_c, five time blocks (out of fold) | -0.89 | -1.55 |

The runner's `e_perp_sd` statistic still uses the raw cross-fitted g_hat (no fallback rule); the
pilot applies the rule (wp3-openloop-pilot.md).

## Open for the PI

- **Teacher solver setting and quality bar** (item 11): K = 1,024 at one MPPI iteration per step, and
  the noise ceiling R² >= 0.9 per output across two seed streams, both [design].
- **HM-c saturation rule** (item 4): the docs/05 6.7 text (scale (v_x, v_y), omega kept, HM-c broken
  at the cap) or the coupling-preserving form now used by twin and teacher alike (omega kept, v_x cut).

- **kappa_c** (0.25 m, the twin's placeholder), **omega_max** (1.0 rad/s placeholder), a_max and
  alpha_max (not applied).
- **Teacher costs and margins** (items 2 and 5): the static clearance margin decides whether e exists
  at all on courses like this one; a quality-bar run (success >= 95%, 5th-percentile human clearance
  >= 0.5 m) on twin courses should fix them before freezing.
- **Goal of the scripted episode**: the end position stands in; the people episode of task 1 logs its
  own route and carrot.
- **Passing-side memory** (docs/04 1.5), not implemented.
- **Labels location**: derived/teacher_labels/<hash>/ (workstation rule) rather than inside the frozen
  episode directory.
