# WP3 record: pSPL's reference is the shortest free-space path to the 0.5 m region edge (sprint 27, PI decision 21)

Status: done 2026-10-13. **A smoke, not a result.** PI decision 21 is a decision, not yet the OSF
registration: every number below stays a smoke until the registration note is filed. No Isaac run, no GPU;
every number is a rescore of stored streams into the session scratchpad (nothing written under `data/`).
Stand-ins otherwise as in wp3-closed-loop-arrival.md.

## The rule (decision 21)

- **Reference l**: the shortest free-space path on the room's floor plan from the episode's start pose to
  the edge of the goal region (a disc of `navigation.GOAL_M` = 0.5 m about the route's end; docs/04 1.8,
  docs/05). Where no floor plan is available, the straight line to the region edge is the stated
  approximation.
- **Progress**: at each step, l less the shortest remaining free-space distance from the current pose to the
  region edge, clipped to [0, l]. pSPL = pi · min(1, l_pi / p), with pi = progress / l and l_pi = progress
  (docs/04 1.8, `navigation.pspl`, unchanged). When the start already lies in the region, l = 0 and pSPL is
  undefined (nan).
- **End**: decision 18's end stays (the first contact or the first step within 0.5 m of the route's end past
  half the route, that step included); **its snap is gone**. At an arrival the pose is in the region, so the
  remaining distance is 0 and progress equals l without any snap.

**Floor plan and footprint.** The walls, partitions and fixed clutter as the scene places them, read from
each episode's own `streams.npz` (`floor_rects`, `clutter`, stored by `closed_loop_batch.save`), people
excluded. Every shape is inflated by the footprint radius: the circumscribed radius of the stored bumper
outline, 0.4817 m (the radius `sim/scenes/variants.R_ROBOT` and `route.py` use) [design: stand-in for Nav2's
inflation]. **Search**: a point with a free straight segment to the region edge takes that segment's length
(exact). Otherwise the distance comes from Dijkstra on a 2.5 cm occupancy grid with moves of up to 5 cells in
any direction (every crossed cell free), the region entered at its edge. Round the unit test's partition the
grid path runs 0.47% longer than the exact tangent-and-arc path (5 cm cells: 0.94%). A pose inside the
inflation (in contact, or closer than 0.48 m to clutter) is joined to the nearest free cells by a straight
segment.

## What changed

| Path | Lines before → after | What |
|---|---|---|
| `flybrain/metrics/free_space.py` | new, 192 | `FloorPlan` (rectangles, circles, radius; `clearance`, `free`, `segment_free`), `from_streams` / `load_plan` (the stored floor plan, None when the streams carry none), `Field` (the grid and Dijkstra; called on a point, the free-space distance to the region edge), `reference(plan, start, goal)` and `progress(plan, xy, goal)` → (l, per-step progress, what l is: `free space`, `straight line (no floor plan)` or `straight line (start cut off)`) |
| `flybrain/metrics/navigation.py` | 101 → 110 | `score(z, ref=None)`: `ref` = (l, per-step progress) replaces the route length and the carrot's progress in pSPL, `pspl_to_failure` and `progress_frac`, and adds `reference_m`; the goal time still reads the carrot's progress. `pspl` returns nan for l ≤ 0. Without `ref`, every output is as before |
| `scripts/score_closed_loop.py` | 313 → 322 | `--end-rule goal` = decisions 18 and 21: the cut (no snap), then `free_space.progress` on the episode's stored floor plan; episodes.csv gains `reference_m` and `reference_kind`; results.yaml gains `reference: shortest free-space path to the 0.5 m region edge (decision 21)`; `END_RULE_NOTE` now names decisions 18 and 21 and "no snap", so goal-rule keys differ from the decision-18 keys `2eefe33a5bbafaeb` and `f8f85ab80892ca99` (which stay as they are). `--end-rule stored` is untouched |
| `sim/tasks/closed_loop_batch.py` | 584 → 580 | `cut` no longer snaps progress (decision 21 withdrew decision 18's snap); docstring and the manifest's `progress_at_arrival` ("not snapped (PI decision 21)") say so. The runner still records the carrot's progress; pSPL's reference and progress are the scorer's, so runs from this runner score under `--end-rule goal` |
| `tests/unit/test_free_space.py` | new, 84 | open room (l = straight line − 0.5 m, also with no obstacles and with no floor plan; start in the region → 0); goal behind a wall (l longer than the straight line, within 0.6% of the exact detour; no way round → the straight line stands in); progress as the share closed, clipped at 0; `from_streams`; `score` with a reference |
| `sim/tests/test_closed_loop_batch.py` | 267 → 273 | the arrival test without the snap; the rescore test under decision 21 (one episode without a floor plan → straight line, one with a wall across the straight line → free space and longer; progress at arrival = l; `reference` in results.yaml) |

## Checks

- `ruff check` and `ruff format --check` on the six files: clean.
- `sim/tests/test_closed_loop_batch.py`, `tests/unit/test_free_space.py`, `tests/unit/test_navigation.py`,
  `tests/unit/test_closed_loop_drops.py` on CPU (`polite_run -g none`): 28 passed.
- Full suite (`tests/unit tests/invariance tests/golden tests/benchmark sim/tests`, CPU, `polite_run -g none`):
  803 passed, 7 skipped (CUDA-only), 3 min 32 s; log `~/data/flybrain/logs/pspl-ref-suite.log`.
- **Stored rule unchanged**: `closed_loop_scores/fa7693e98700cc28` (22 runs) rescored under `--end-rule
  stored` into scratch: `episodes.csv`, `criterion.csv` and `results.yaml` byte-identical; only the
  manifest's git SHA and dirty flag differ.
- The goal-rule rescores reproduce byte-identically on a second run (episodes.csv, criterion.csv,
  results.yaml); no manifest mismatch.

## The finding: on the twin batch rooms the reference is the straight line

The task brief expected the decision-21 reference to degenerate to about zero, since the room's route
(`sim/scenes/route.py` `WAYPOINTS`) runs out and back inside one 8 x 6 m room. **That holds for the
one-room route, not for the K = 5 batch rooms:**

- **One-room route** (`route.WAYPOINTS`, `room.START`; used by `t1_episode.py` and the default room of
  `closed_loop.py`): the route is 11.28 m long but ends 0.255 m from its start, inside the 0.5 m region, so
  l = 0 and pSPL is undefined. On this task decision 21's metric means nothing.
- **Batch rooms** (`closed_loop_batch.py`: `rl_env.route_of`, the 30 s scripted drive in the twin-batch
  variant rooms 20261009T083448Z e00 to e15): the route's end lies 3.3 to 5.1 m from the start (the drive
  drives out along the lane for 18.5 s at 0.3 m/s times the room's jitter, pivots for 8 s and comes back for
  the last 2.5 s). The episode is in effect a
  start-to-goal task in an open room. In **all 352 episodes** of the K = 5 runs and all 14 of the smoke,
  the start has a free straight segment to the region edge: **l equals the straight line less 0.5 m
  exactly** (largest difference 4e-16 m; l from 2.84 to 4.62 m). Clutter is drawn clear of the scripted
  path (`variants.place_clutter`), and the goal lies on that path, so nothing stands between start and goal.

So pSPL under decision 21 measures how straight the base drives to a goal in clear sight, plus the contact
term: every arrival scores 0.951 to 0.992 (path over l 1.008 to 1.052, median pSPL 0.981), every contact
0.33 to 0.43 (e01 and e09, people contacts at about 4.5 s). Arms differ through the 0.5 to 5% path excess at
arrival and through the two contact rooms. **The metric needs a start-to-goal task before it means anything**
as a navigation measure: a goal that is not the end of an out-and-back drive (for the one-room route), and
obstacles between start and goal so the free-space path differs from the straight line (for the batch
rooms; docs/04 1.4's T1 design distribution names 10 to 30 obstacles and 10 to 25 m routes, not
registered). The orchestrator is putting this to the PI with the pragmatic-picture question.

## Rescores (session scratchpad, nothing under `data/`)

- Smoke `closed_loop_batch/20261012T145003Z` (goal arm, nominal, 14 rooms) → scratch key
  `bf581a039b89a229`.
- The 22 one-rule K = 5 runs (`~/data/flybrain/logs/closed-loop-k5-rule2/runs.txt`, 352 episodes) → scratch
  key `9cb3e019df11be1d`.

Scratch root: `/tmp/claude-1004/-home-fwyffels-code-flybrain-navigation/ec2a8746-38cb-4896-b730-42e76841926a/scratchpad/{goalsmoke,goal22}/`.
A rescore under `data/` (with MLflow) is the orchestrator's to run.

Smoke, per room (goal arm, nominal; decision 18 from `f8f85ab80892ca99`):

| Room | Ended by | End step | l (m) | Path (m) | Progress (m) | pSPL decision 21 | pSPL decision 18 |
|---|---|---|---|---|---|---|---|
| e00 | arrival | 585 | 3.879 | 3.965 | 3.879 | 0.978 | 1.000 |
| e01 | contact | 226 | 3.434 | 1.527 | 1.525 | 0.444 | 0.257 |
| e02 | arrival | 582 | 3.859 | 3.945 | 3.859 | 0.978 | 1.000 |
| e03 | arrival | 481 | 3.180 | 3.252 | 3.180 | 0.978 | 1.000 |
| e04 | arrival | 611 | 4.058 | 4.144 | 4.058 | 0.979 | 1.000 |
| e05 | arrival | 694 | 4.620 | 4.712 | 4.620 | 0.980 | 1.000 |
| e06 | arrival | 430 | 2.835 | 2.903 | 2.835 | 0.977 | 1.000 |
| e07 | arrival | 552 | 3.656 | 3.739 | 3.656 | 0.978 | 1.000 |
| e08 | arrival | 595 | 3.946 | 4.034 | 3.946 | 0.978 | 1.000 |
| e09 | contact | 236 | 4.338 | 1.595 | 1.594 | 0.367 | 0.224 |
| e10 | arrival | 561 | 3.721 | 3.801 | 3.721 | 0.979 | 1.000 |
| e11 | arrival | 466 | 3.077 | 3.149 | 3.077 | 0.977 | 1.000 |
| e12 | arrival | 653 | 4.344 | 4.431 | 4.344 | 0.980 | 1.000 |
| e13 | arrival | 461 | 3.042 | 3.115 | 3.042 | 0.977 | 1.000 |

Goal-arm mean pSPL 0.896 (decision 18: 0.891). The ends are decision 18's (same steps).

K = 5 runs (compiled step, the old arms, no goal arm; 308 arrivals, 44 contacts, as under decision 18), mean
pSPL nominal / T4.1 and the drop (nominal less T4.1):

| Arm | Decision 18 (`2eefe33a5bbafaeb`) | Drop | Decision 21 | Drop | Decision 21, arrivals only | Drop |
|---|---|---|---|---|---|---|
| connectome | 0.9036 / 0.9033 | +0.0003 | 0.9052 / 0.9039 | +0.0013 | 0.9798 / 0.9797 | +0.0002 |
| N1-8b236d | 0.9040 / 0.9040 | +0.0000 | 0.9065 / 0.9052 | +0.0012 | 0.9806 / 0.9802 | +0.0004 |
| N1-95ca00 | 0.9043 / 0.9038 | +0.0005 | 0.9023 / 0.9024 | -0.0000 | 0.9759 / 0.9772 | -0.0014 |
| N1-af82dc | 0.9040 / 0.9036 | +0.0003 | 0.9077 / 0.9055 | +0.0022 | 0.9819 / 0.9805 | +0.0013 |
| N1-c11471 | 0.9040 / 0.9038 | +0.0002 | 0.9058 / 0.9037 | +0.0021 | 0.9798 / 0.9786 | +0.0012 |
| N1-e9af50 | 0.9041 / 0.9036 | +0.0005 | 0.9059 / 0.9039 | +0.0020 | 0.9797 / 0.9789 | +0.0008 |
| N3c-02df61 | 0.9040 / 0.9035 | +0.0005 | 0.9051 / 0.9035 | +0.0016 | 0.9793 / 0.9791 | +0.0002 |
| N3c-3dc1cb | 0.9040 / 0.9033 | +0.0007 | 0.9054 / 0.9016 | +0.0038 | 0.9797 / 0.9773 | +0.0024 |
| N3c-6b2b2c | 0.9040 / 0.9035 | +0.0005 | 0.9067 / 0.9048 | +0.0019 | 0.9809 / 0.9803 | +0.0006 |
| N3c-8a1dad | 0.9040 / 0.9033 | +0.0007 | 0.9038 / 0.9008 | +0.0030 | 0.9778 / 0.9761 | +0.0017 |
| N3c-f8fe9c | 0.9038 / 0.9031 | +0.0007 | 0.9054 / 0.9031 | +0.0023 | 0.9798 / 0.9790 | +0.0008 |

Under decision 21 (results.yaml of scratch `9cb3e019df11be1d`, descriptive at K = 5, holds null): T4.1
statistic connectome 0.9039 against rung 80th percentiles N1 0.9053 (below) and N3c 0.9038 (above); drop
connectome +0.0013, N1 mean +0.0015 (-0.0000 to +0.0022), N3c mean +0.0025 (+0.0016 to +0.0038). Per arm the
contact episodes (e01, e09) score 0.372 to 0.389. Arm means now spread 0.902 to 0.908 against 0.9031 to
0.9043 under decision 18, because arrivals no longer all score 1; the within-arm SD of arrival pSPL is 0.007
to 0.009, so the arm differences above are small against the episode spread. Every number here is on the
compiled step under the old episode end's arms and stays a smoke.

## Left alone

- `sim/scenes/route.py`, `sim/scenes/room.py`, the variant rooms and the scripted drive: the task design is
  the PI's question (above), not this sprint's change.
- The runner still records the carrot's progress, and the goal guard (progress past half the route) still
  reads it: decision 18's end is kept as it was.
- `scripts/analyse_closed_loop_drops.py` (the drop decomposition on route length): not named by the task.
- No rescore under `data/` and no MLflow run: the orchestrator runs those if it wants them on the board.

## Open

1. The task (above): a start-to-goal task, and obstacles between start and goal, before pSPL under decision
   21 measures navigation; for the PI.
2. The inflation radius: the circumscribed radius (0.48 m) is conservative for a rectangular base [design];
   on the batch rooms it changes nothing (every start sees its goal region), on a cluttered start-to-goal
   task it would.
