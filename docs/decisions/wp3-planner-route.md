# WP3 record: the route comes from the planner, not the scripted drive (sprint 28, PI decisions 21 and 24)

Status: done 2026-10-13. **A smoke, not a result.** Decisions 21 and 24 are PI decisions, not yet the OSF
registration: every number below stays a smoke until the registration note is filed. No Isaac run, no GPU;
the only rescores went into the session scratchpad (nothing written under `data/`). Every value marked
[design] is a stand-in proposed for the PI, not registered.

## The rule

- **Route** (`sim/scenes/route.of_room`): `flybrain/teacher/planner.path`, the shortest path on the room's
  floor plan from the drawn start to the drawn goal, made dense at 2 cm (`route.path`). The scripted
  waypoints are no longer a room's route.
- **Floor plan**: the room's `floor_rects()` (walls, partitions, fixed furniture), inflated by the
  circumscribed radius of the bumper outline `safety.OUTLINE` (0.4817 m). Clutter and people are
  obstacles, not floor plan (docs/04 1.4, docs/05 5.2). The runner stores exactly these arrays
  (`floor_rects`, `outline`) in `streams.npz`, and the scorer rebuilds the plan from them
  (`free_space.plan_of`). One floor-plan input, one radius.
- **One search**: `planner.path` is `free_space.Field.path`, the same Dijkstra on the same 2.5 cm grid
  (moves of up to 5 cells, every crossed cell free) that gives decision 21's reference. The path runs from
  the start to the edge of the goal region (the `navigation.GOAL_M` = 0.5 m disc at the goal) and then
  straight on to the goal. **The path's length up to the region edge is the scorer's reference**: equal
  by construction (the polyline follows Dijkstra's predecessors and each move's weight is its length) and
  checked by a test. If no free path reaches the region, the planner refuses (ValueError). The scorer keeps
  the straight line as the stated approximation for stored streams that have no floor plan or no free path.
- **Carrot** (unchanged code, `route.Carrot`): progress is the nearest path point found by a forward-only
  search within 1.0 m of the last progress; the carrot is 2.5 m further along the path, or the goal (the
  path's end) when that is closer (docs/05 5.2). The 0.3 m `arrived` flag is still recorded.
- **Goal region and end**: the runner and the scorer read the goal from the room. The runner takes
  `v.goal`; streams store it as `goal`, and the scorer reads `z["goal"]`. An episode ends at its first
  contact or at its first step within 0.5 m of that goal, that step included, with no snap. **The
  half-route guard does not apply to a room's goal.** Streams with no `goal` (the scripted-drive runs) keep
  the old test: within 0.5 m of the route's end, and past half the route.

## What changed

| Path | Lines before → after | What |
|---|---|---|
| `sim/scenes/route.py` | 64 → 83 | `floor_plan(v)` and `of_room(v)` (the planner route of a room, dense); docstring on the planner route. `WAYPOINTS` and `path(waypoints)` stay (below) |
| `flybrain/teacher/planner.py` | 74 → 91 | `path(plan, start, goal)`: `free_space.Field.path` to the region edge, then the goal; refuses when the region is cut off. The docstring names the older grid functions and their one reader |
| `flybrain/metrics/free_space.py` | 192 → 216 | `Field` keeps Dijkstra's predecessors; `_join` (the existing way a point joins the grid, unchanged in result), `edge`, `path` (the shortest path, whose polyline length is `Field(p)`); `plan_of(floor_rects, outline)`; `from_streams` reads only `floor_rects` and `outline` (stored clutter is no longer floor plan); the unused `free_grid` is gone |
| `flybrain/metrics/navigation.py` | 110 → 115 | `goal_time(..., route, goal=None)`: within GOAL_M of `goal` when one is given, otherwise the route's end past half the route as before; `score` passes `z.get("goal")`; `load` returns the stored `goal` when there is one |
| `sim/tasks/closed_loop_batch.py` | 580 → 588 | routes from `route.of_room(v)`; goals from `v.goal`; `in_goal(xy, goal)`; `goal_step`, `end_of`, `cut` and `ending` take the streams alone (goal from `z["goal"]`, else the route's end); `cut` leaves `route` and `goal` whole; the episode's streams carry both; manifest `episode_ends_on` and `route` reworded |
| `scripts/score_closed_loop.py` | 322 → 325 | `--end-rule goal`: the cut and the decision-21 reference use the stored `goal` (the route's end for streams without one); docstring |
| `tests/unit/test_free_space.py` | 84 → 103 | new `test_planner_path_has_the_reference_length` (a wall between start and goal: the planner path's length to the region edge equals `reference` and the scorer's `progress` reference within 1e-9 m, its segments are free, it ends at the region edge and then the goal; in clear sight it is one segment; with no way round it refuses); `from_streams` without clutter |
| `sim/tests/test_closed_loop_batch.py` | 273 → 279 | the new signatures; a room's goal has no half-route guard; streams without a goal keep it; the rescore test stores a goal for one episode and leaves it out for the other |
| `sim/tests/test_route.py` | new, 44 | the route of a synthetic 10 x 7 m room with a partition between start and goal: starts at the start, ends at the goal, at most 2 cm steps, goes round the partition, stays at least the radius less 1 cm from the floor plan; its length to the region equals the reference the scorer builds from the stored arrays; the carrot from the start, monotone progress, arrival at the goal |

## Checks

- `ruff check` and `ruff format --check` on the eleven files: clean.
- Area tests (`sim/tests/test_route.py`, `tests/unit/test_free_space.py`, `sim/tests/test_closed_loop_batch.py`,
  `tests/unit/test_navigation.py`, `tests/unit/test_teacher.py`, `sim/tests/test_twin_people.py`,
  `tests/unit/test_closed_loop_drops.py`, `sim/tests/test_rl_env.py`, `sim/tests/test_twin_batch.py`; CPU,
  `polite_run -g none`): 82 passed.
- Full suite (`tests/unit tests/invariance tests/golden tests/benchmark sim/tests`; CPU, `polite_run -g none`),
  run once with the other two agents' work in progress in the tree: 814 passed, 7 skipped (CUDA only),
  3 min 42 s.
- **Stored rule unchanged**: `closed_loop_scores/fa7693e98700cc28` (22 runs) was rescored under
  `--end-rule stored` into scratch (`.../scratchpad/pr28/stored/`). It lands in the same key. The SHA-256
  of `episodes.csv`, `criterion.csv` and `results.yaml` match the stored manifest's `outputs`; no
  mismatches; the sources are identical.
- **Goal rule unchanged on the old runs**: the same 22 runs under `--end-rule goal`
  (`.../scratchpad/pr28/goal/`, key `9cb3e019df11be1d`) are byte-identical to sprint 27a's scratch rescore:
  `episodes.csv`, `criterion.csv` and `results.yaml`. Dropping clutter from the floor plan changes nothing
  there, because every start sees its goal region.
- The planner on the scene agent's in-progress T1 rooms (`sim/scenes/t1.draw`, seeds 0 to 5, read only):
  0.1 to 0.5 s per room; route 9.7 to 16.3 m; reference = route − 0.5 m in every room; the route keeps at
  least 0.489 m from the floor plan.

## Old-route code kept, and where the scripted drive stays

- `navigation.goal_time` without a `goal`, and `closed_loop_batch.goal_step` reading `z["route"]` when the
  streams carry no `goal`: the old test (the route's end, past half the route). The stored rule of
  `fa7693e98700cc28`, the goal-rule rescores of the scripted-drive runs, and the `analyse_closed_loop_drops.py`
  call (no goal passed) depend on it.
- `route.WAYPOINTS` and `route.path()` with its default: the one-room loop of `sim/tasks/t1_episode.py`
  (the single-episode runner and its stored records) and the default room of `sim/tasks/closed_loop.py`.
  Both are outside this task's files; `sim/tests/test_twin_people.py` tests the loop.
- `route.path(waypoints)` as the densifier: the planner route goes through it too, as do
  `sim/tasks/rl_env.route_of`, which turns the scripted drive of `sim/tasks/commands.py` into waypoints for
  the RL environment, and `sim/tests/test_twin_batch.py`.
- `planner.cost_to_go`, `route`, `carrot` (the 8-connected 5 cm search on a teacher grid, inflation
  `mppi.R_BODY` 0.48 m): `flybrain/teacher/labels.py` reads them only for streams that carry no carrot;
  they are kept so the stored open-loop labels reproduce. The twin's streams carry the route's carrot.

## Values proposed for the PI (none registered)

- Floor plan = walls, partitions and fixed furniture; clutter is an obstacle (docs/04 1.4, docs/05 5.2).
  Sprint 27a's reference also counted fixed clutter. On the stored runs both definitions give the same
  numbers (above); on T1 rooms the reference no longer bends round clutter. [design, following the plan's
  text]
- Inflation radius: the bumper outline's circumscribed radius, 0.4817 m [design: stand-in for Nav2's
  inflation; conservative for a rectangular base].
- Grid: 2.5 cm cells, moves of up to 5 cells [design]. Round the unit test's partition the grid path runs
  0.47% longer than the exact path.
- Carrot 2.5 m ahead, forward search window 1.0 m, goal region 0.5 m (docs/05 5.2, docs/04 1.8;
  the window is [design]).

## Left alone

- `sim/scenes/variants.py`, `sim/scenes/t1.py`, `sim/tasks/t1_batch.py`, `flybrain/teacher/drive.py`: the
  other agents' work this sprint.
- `sim/tasks/t1_episode.py`, `sim/tasks/closed_loop.py`, `sim/tasks/rl_env.py`, `flybrain/teacher/labels.py`,
  `scripts/analyse_closed_loop_drops.py`: not named by the task. They keep the scripted routes (above).
- No rescore under `data/`, no MLflow run.

## Open

1. **Two planners in the scene set.** `sim/scenes/t1.py` (the scene agent's, in progress) picks the goal and
   its `path` / `path_m` with the older 8-connected 5 cm search (`planner.cost_to_go` / `planner.route`,
   inflation `mppi.R_BODY`). The route is now `planner.path` on the 2.5 cm grid, and on seeds 0 to 5 it is
   0.0 to 0.8 m shorter than `t1.path_m`. For one grid everywhere, the scene set's "10 to 25 m along the
   planner path" and its reachability check should use `route.of_room` / `planner.path`. Until then a goal
   the old grid reaches could, in a narrow passage, be cut off on the new grid; the planner then refuses.
   For the orchestrator to settle between the two tasks.
2. **The closed-loop runner on T1 rooms.** `closed_loop_batch` still redraws its rooms with
   `rl_env.rooms` (`variants.draw`), and those rooms have no `goal`. On a loop-room twin batch the runner now
   stops at `route.of_room` (decision 26 drops those batches). Review fix (2026-10-13): the runner now draws
   T1 rooms with `closed_loop_batch.t1_rooms` (sim/scenes/t1.draw from the manifest's env_id, episode_seed
   and condition, checked against the stored room; unit-tested on a synthetic T1 batch) and builds them
   with `rl_env.build(..., scenes=t1)` (T1 spawn and spacing); the Isaac path is still unrun, as no T1
   batch exists. The loop-room configs (batch.yaml, directional_k5*.yaml) point at a loop-room batch and
   are refused until sprint 29 names a T1 batch.
3. The grid size on the largest T1 rooms (25 m routes): the 2.5 cm grid with 40 moves per cell builds in
   under a second on the 17 x 12 m rooms tried; much larger footprints would want 5 cm cells (0.94% excess
   on the test detour). For the PI only if the scene set grows.
