# WP2: the teacher among clutter: cost-to-go progress, stall recovery, stopping near people (2026-10-13, sprint 28b)

Status: **a smoke, not a result.** Nothing here is registered. Every number below stays a smoke until the
registration note is filed. The teacher's costs and constants are [design] in docs/04 section 1.5, and this
sprint changes them. The teacher is still what section 1.5 describes: an MPPI sampler in (v_x, omega) with
v_y = kappa_c omega. Within 5 m it sees lidar-plane occupancy (the floor plan plus the scan hits), the
people's current positions and velocities, and the carrot. It never reads clutter outside the scan plane or
the people's future paths. CPU only; no Isaac, no GPU.

Why: the 11:50 sweep (docs/status/progress.md, "Sweep result") found that the old teacher reaches the goal in
16 of 16 empty rooms. With clutter it creeps or times out, and with people it also makes contacts. No setting
change helped.

## What changed

| Path | Lines (before, after) | What |
|---|---|---|
| `flybrain/teacher/mppi.py` | 99, 166 | progress term = the rollout's mean cost-to-go; clearance on two footprint discs; stall detection and recovery; stopping cost near a person ahead; the warm start and stopping always among the samples; new constants |
| `flybrain/teacher/planner.py` | 91, 152 | `Field`, `field` (weighted 8-connected Dijkstra to the carrot on the teacher grid's 5 m window, scipy csgraph) and `at` (lookup; beyond the window, the edge value plus the straight-line remainder). `cost_to_go`, `route`, `carrot` and `path` are unchanged, so the T1 rooms (sim/scenes/t1.py) and the old labels' carrots stay as they were |
| `flybrain/teacher/grid.py` | 85, 93 | `off_people`: scan hits within R_PERSON of a person's current position are left to the social cost |
| `flybrain/teacher/drive.py` | 69, 71 | the driver drops those hits before it builds the grid |
| `flybrain/teacher/labels.py` | 121, 123 | the same for the offline labels; `PARAMS` gains every new constant |
| `tests/unit/test_teacher_field.py` | new, 113 | 7 tests (below) |
| `tests/unit/test_teacher_drive.py` | 135, 155 | `run` takes an optional constant-velocity walker; one test: the offline labels reproduce the driven y with a walker, to round-off |

`run_labels.py` and `sim/tasks/t1_batch.py` are unchanged; the existing tests of `tests/unit/test_teacher_drive.py` are unchanged. The driver's
and `labels.label`'s call signatures did not change. `Chain` gained a field (`trail`), and `mppi.start()`
still builds it.

## The teacher now (per 20 ms step)

1. **Grid.** The floor plan plus the off-plan scan hits within 5 m, as before, less the hits within
   R_PERSON (0.3 m) of a person's current position. People are met through the social term only, so a
   person walking up no longer counts as a wall that the occupancy hit cost would make the teacher flee.
2. **Cost-to-go field.** A Dijkstra from the carrot over the grid's square window within 5 m of the base,
   recomputed every step. It takes about 10 ms: the harness step's median rose from 21.4 to 31.7 ms on one
   thread. A move costs its length times the mean weight of its two cells:
   - occupied cells are blocked;
   - where a footprint disc (R_DISC 0.365 m, plus one 0.05 m cell for the cell-centre error) would overlap
     occupancy, the weight is W_BLOCK = 50: costly but passable, so a narrow gap the base stands in, or may
     still fit through, never cuts it off from the carrot;
   - over the next MARGIN, 1 + W_INFL (2) falling quadratically to 1.

   A carrot on an occupied cell gives way to the nearest unblocked cell. Cells the search does not reach take
   the nearest reached value plus the distance. A rollout point outside the window takes the edge value plus
   the straight-line remainder.
3. **Costs.**
   - Progress: W_GOAL times the rollout's mean cost-to-go. This replaces the mean Euclidean distance to the
     carrot.
   - Clearance: the old quadratic and hit terms, now on the smaller gap of two discs covering the footprint
     (R_DISC at +-X_DISC = 0.182 m along the heading; they cover the 0.727 x 0.632 m bumper outline to
     0.3644 m), with MARGIN 0.15 m and an occupancy hit weight W_HIT_OCC = 1,000.
   - Social: unchanged on current states and constant-velocity extrapolation. A rollout that enters a
     predicted person disc anywhere in the 2 s pays W_HIT once; the old term paid W_HIT times the share of
     steps inside.
   - Stopping near people: if a person is within R_BODY + R_PERSON + SOCIAL (1.58 m) of the base and in the
     front half-plane, a rollout pays W_SPIN (10) times the mean over its horizon of |omega| (1 - |v_x| / V_SLOW)+,
     with V_SLOW 0.1 m/s. In HM-c a turn in place moves the body sideways at kappa_c omega, so this makes
     the teacher prefer stopping to spinning.
   - Smoothness: unchanged.
4. **Samples.** K = 1,024 samples, as before, of which K - 2 = 1,022 are noisy draws about the warm start
   and two are fixed candidates: sample 0 is the warm start itself and sample 1 is stopping (u = 0). With
   SD 0.1 m/s about a 0.35 m/s plan, a stop was almost never drawn. The warm start is saturated under this
   step's v_x bound like the noisy samples, so a reversing plan left by a stall step is not scored reversing
   on the first step after the stall clears (the weighted plan is clamped to v_x >= 0 there).
5. **Stall recovery.** The chain keeps the last 10 s of base positions and |v_x|. A stall is either of:
   - under STALL_M = 0.5 m of net displacement over STALL_S = 10 s;
   - a mean |v_x| under SLOW_V = 0.05 m/s over SLOW_S = 5 s;

   and only counts while the carrot is farther than GOAL_M. In a stall the teacher samples with
   WIDEN = 2 times SIGMA and lets v_x go down to -V_REV = -0.2 m/s. HM-c's shared saturation allows
   reversing; the teacher's own bound is otherwise 0. Recovery ends when neither condition holds. The
   teacher has no route, so net displacement stands in for the brief's route progress. Under DART noise the
   v_x bound is 0, or the clean command's own when it reverses.

The action space, the saturation, the smoothing, the speed cap, H, K, HOLD, SIGMA, TEMP, R_BODY, R_PERSON,
SOCIAL and the other weights are unchanged.

### Where this departs from the brief, and why (all [design], for the PI)

- **Inflation of the field.** The brief says R_BODY plus MARGIN. T1 passages can be as narrow as the 1.2 m
  minimum. With the circumscribed circle (0.48 m) plus the old 0.4 m margin they close, and with the circle
  alone they leave a channel 0.14 m wide for the base centre, about 0.24 m less one cell. Sampling did not
  thread such channels: in development runs the teacher circled at their mouth. The two-disc footprint
  leaves 0.37 m. Blocking is soft (W_BLOCK) rather than hard, because a hard block cut the base off whenever
  it stood in a gap. In eval room 2,000,001, for example, the field then led into a dead-end pocket.
- **MARGIN 0.4 to 0.15 m.** At 0.4 m the clearance cost of entering a minimum passage (about 2 per rollout)
  outweighed what the progress term can give a 2 s rollout (about 0.4: the mean cost-to-go decrease at
  0.4 m/s), and the teacher stalled at every narrow gap. That cost was the creep the sweep saw.
- **W_HIT_OCC 100 to 1,000** for occupancy only (people keep W_HIT 100). Before this, a teacher boxed in
  by a person walking towards it turned in place, crabbed sideways into clutter and made the static contact
  itself. The rooms were 1,000,005 and 1,000,004 at MARGIN 0.15.
- **People's scan hits out of the occupancy**, for the same reason: the person at its current position
  counted as occupancy, the occupancy hit weight applied to it too, and the teacher fled it into a wall.
- **Hit cells padded by one grid cell.** Clearances are cell-centre distances and overstate the distance to
  an obstacle's edge by up to a cell. Before the pad, the teacher sat 0.02 m "clear" by the grid while its
  bumper corner touched a wall (room 1,000,005, 18.6 s).

## Labels and stale directories

`labels.PARAMS` now has 36 keys. The new ones are r_disc, x_disc, w_hit_occ, w_infl, w_block, w_spin,
v_slow, stall_s, stall_m, slow_s, slow_v, widen, v_rev and goal_m, and margin changed from 0.4 to 0.15.
Every label hash therefore changes, once, with this change. The offline labels run the same teacher along
the logged trajectory:
- y's field is built from the logged scan the same way;
- y_free's field is built from the floor plan;
- both chains keep their own stall trail from the logged poses and twists.

`test_offline_labels_reproduce_the_driven_label` still passes, so labels reproduce the driven y exactly
when there are no people. With people they reproduce it to round-off, not bit-exactly. This predates this
sprint: offline, `labels.people_states` divides by np.diff(t) (t = k x 0.02 s differs from 0.02 by up to
1e-14) and gives step 0 the velocity of step 1, while online `drive.people_states` divides by DT and
differences step 0 against the position at -DT. The new
`test_offline_labels_reproduce_the_driven_label_with_a_walker_to_round_off` holds the difference under
1e-12 for a constant-velocity walker (1.2e-15 measured over 60 steps). A walker that changes velocity at
step 0 would differ more there; `labels.py` is left as it is (outside this sprint's diff).
The following become stale. They are all smokes, and none was touched or deleted:
- the 39 directories under `data/derived/teacher_labels/` (all one parameter set, the old one);
- the 4 open-loop pilots `data/derived/openloop_pilot/4d90dae746794547`, `5a875502d72c72ad`,
  `820e04cfee7f207d` and `96de8aa9cbfbd787`, whose `teacher` blocks carry the old parameters;
- whatever was built from those labels. `scripts/run_d2_pilot_stats.py`, `scripts/run_h4_design.py` and
  `benchmark/reference/standin.py` read label directories by name and keep reading the old ones.
  `scripts/run_openloop_pilot.py`, `baselines/il_gru/run.py` and `sim/tasks/controller.py` (through
  `run_labels.pilot`) call `run_labels.stored`, which labels afresh under the new hash on its next run.

No teacher-driven twin batch exists yet (`data/derived/twin_batches` holds none with a teacher block).

## Acceptance: the sweep harness, same rooms

The harness is `scratchpad/teacher_sweep/harness.py`, copied to `scratchpad/sprint28b/`. The only change is
a coarse per-episode trace (every 0.5 s), added for the room traces below. Everything else is unchanged:
- the 30 s stall cut;
- model scans;
- bumper-outline clearances;
- ideal twist tracking;
- the sweep's cached rooms, copied: training seeds 1,000,000 to 1,000,015 and evaluation seeds 2,000,000
  to 2,000,007.

All episodes were clean (no DART) with a 90 s limit, run under `polite_run.sh -c 6 -m 32G -g none`
detached, 6 processes. There were two iterations of the teacher (it1, it2) and a third run that only
diagnoses it2 on the sweep's no-people and empty rooms. About 4 to 5 min wall per 24 rooms, plus about
9 min wall of development runs on 6 rooms at a time.

| Run | Split | n | Success | Contact static/person | Timeout (stalled) | p5 people clr (m) | Min people clr (m) | Path/ref (successes) | Episode wall (s) | Bar |
|---|---|---|---|---|---|---|---|---|---|---|
| sweep base (old teacher) | train | 16 | 0/16 (0%) | 4/1 | 11 (11) | 0.63 | 0.00 | n/a | 48 | no |
| sweep base (old teacher) | eval | 8 | 0/8 (0%) | 1/1 | 6 (5) | 0.82 | 0.00 | n/a | 49 | no |
| it1 (field, discs, stall, stopping) | train | 16 | 3/16 (19%) | 0/11 | 2 (2) | 0.39 | 0.00 | 1.25 | 49 | no |
| it1 | eval | 8 | 1/8 (12%) | 0/4 | 3 (3) | 0.71 | 0.00 | 1.15 | 55 | no |
| **it2 (it1 + soft block, stop sample, any-hit social)** | train | 16 | **4/16 (25%)** | **0/9** | 3 (3) | 0.34 | 0.00 | 1.19 | 55 | no |
| **it2** | eval | 8 | **1/8 (12%)** | **0/4** | 3 (3) | 0.70 | 0.00 | 1.15 | 51 | no |
| it2 + warm start under the step's v_x bound (review fix) | train | 16 | 4/16 (25%) | 0/9 | 3 (3) | 0.40 | 0.00 | 1.19 | 54 | no |
| sweep diag: no people (old teacher) | train | 16 | 3/16 (19%) | 0/0 | 13 (7) | n/a | n/a | 1.21 | 46 | n/a |
| it2 diag: no people | train | 16 | **14/16 (88%)** | 0/0 | 2 (2) | n/a | n/a | 1.14 | 59 | n/a |
| sweep diag: empty | train | 16 | 16/16 | 0/0 | 0 | n/a | n/a | 1.03 | 25 | n/a |
| it2 diag: empty | train | 16 | 16/16 | 0/0 | 0 | n/a | n/a | 1.01 | 49 | n/a |

The review-fix row reruns the 16 training rooms after the warm-start candidate was put under the step's
v_x bound (Samples, above; same harness, copied to `scratchpad/sprint28c/`, 6 processes, 3 min wall). It
changes only rooms that went through a stall or reversed: 11 of 16 episodes are identical to it2 field for
field; 1,000,000 (arrival 71.42 s, was 71.46), 1,000,001 (stalled 35.16 s, as before), 1,000,004 (stalled
32.7 s, was 32.8) and 1,000,007 (person contact 46.92 s, as before) differ in their recorded paths only;
1,000,002 is cut as stalled at 57.0 s instead of 72.6 s. The outcome counts are unchanged; p5 people
clearance moves from 0.34 to 0.40 m because 1,000,002's shorter episode drops close-pass samples. The
traces below are it2's. The evaluation rooms were not rerun. A smoke, like every number here.

**The docs/04 1.5 bar is not met:** 5 of 24 rooms succeed, against 95% wanted, and there are 13 person
contacts with a p5 people clearance of 0.34 m on the training rooms. The structural change works where it
was aimed:
- static contacts fall from 5 to 0 over the 24 rooms;
- with clutter but no people the teacher reaches the goal in 14 of 16 rooms (3 of 16 before);
- empty rooms stay 16 of 16, at path over reference 1.01.

What fails now is almost entirely people (13 of 19 failures) plus clutter that walls off the route's side of
a laboratory island (4 of the 6 stalls).

### Traces of the failed rooms (it2)

Columns: room, family/shape, clutter count (c) and people (p), the end, route progress. For contacts, the
last 0.5 s is shown as the closing speed along the line between base and person, split into the robot's part
and the person's part. For stalls, the last 10 s is shown.

**Person contacts (13).** People never react (sim/scenes/t1.py), walk at 0.5 to 1.4 m/s and turn at
the corners of their paths. In 10 of the 13 the person closes the gap while the robot stands, turns away or
drives away (robot closing at most +0.05 m/s, often negative). In 3 the robot drives into the contact as
well:
- 2,000,002: robot +0.36 m/s, person walking 1.23 m/s across at a 62° bearing;
- 2,000,004: robot +0.23, person +1.27;
- 1,000,012: robot +0.11, person +0.76.

| Room | End | Last 0.5 s |
|---|---|---|
| train 1000005 corridor/U c15 p3 | person, 19.8 s, 4.9/21.2 m | robot +0.05, person +0.43 m/s (bearing 84°) |
| train 1000006 home/corridor_room c21 p1 | person, 24.5 s, 7.4/14.7 m | robot -0.03, person +0.89 (from behind, -124°) |
| train 1000007 home/L c12 p3 | person, 46.9 s, 8.7/15.9 m | robot -0.23, person +0.87 (side, 91°) |
| train 1000009 corridor/U c14 p3 | person, 56.2 s, 15.0/24.3 m | robot stopped, person +0.81 (behind, 171°) |
| train 1000010 home/L c14 p3 | person, 4.7 s, 0.9/12.3 m | robot stopped; it starts in a dead-end corridor and a person walks in at 1.32 m/s |
| train 1000011 corridor/U c19 p4 | person, 10.1 s, 1.9/16.7 m | robot stopped, person +0.46 (behind, 159°) |
| train 1000012 corridor/U c17 p5 | person, 8.4 s, 2.2/20.6 m | robot +0.11 turning (omega -0.74), person +0.76 (ahead, -29°) |
| train 1000013 corridor/U c10 p4 | person, 13.8 s, 2.8/11.4 m | robot -0.29, person +0.89 (121°) |
| train 1000015 home/corridor_room c25 p6 | person, 14.4 s, 2.8/10.8 m | robot -0.20, person +0.09 (behind, -177°) |
| eval 2000002 office/U c10 p6 | person, 17.5 s, 2.8/19.1 m | robot +0.36 turning (omega 0.97), person -0.06 (62°) |
| eval 2000003 office/box c26 p6 | person, 9.8 s, 0.9/11.4 m | robot -0.22, person +0.55 (side, -86°) |
| eval 2000004 office/corridor_room c30 p1 | person, 27.2 s, 7.9/16.1 m | robot +0.23 turning (omega -1.0), person +1.27 (side, -93°) |
| eval 2000007 office/box c10 p1 | person, 58.7 s, 10.8/12.0 m | robot reversing -0.07, person +1.26 head-on (-8°) |

**Stalls (6).** These are cut by the harness at under 0.5 m of route progress in 30 s.

| Room | End | Last 10 s | Why |
|---|---|---|---|
| train 1000001 laboratory/island c29 p4 | 35.2 s, 1.8/13.1 m | 0.04 m net, stall flag 100% | clutter closes the route's side of the island; the field's cheapest way is the W_BLOCK neck, which the footprint does not fit; the open side lies beyond the 5 m window. Also stalls without people (diag) |
| train 1000004 laboratory/island c21 p6 | 32.8 s, 1.3/17.8 m | 0.69 m net, flag 76% | as 1000001; also stalls without people |
| eval 2000001 laboratory/island c12 p1 | 30.6 s, 0.6/12.4 m | 0.05 m net, flag 100% | as 1000001 (diagnosed at 8 and 12 s: clutter closes the corridor east to less than the footprint) |
| eval 2000006 laboratory/island c19 p2 | 31.1 s, 0.7/15.7 m | 0.09 m net, flag 29% | same family; not traced further |
| eval 2000000 office/U c12 p5 | 32.8 s, 1.4/12.0 m | 0.04 m net, flag 81% | a person walking the corridor towards the robot made it retreat into the wider bay; once the person turned, the widened stall sampling circled in the bay (diagnosed at 20 s: the field and the cheapest rollout point the right way) |
| train 1000002 corridor/U c11 p6 | 72.6 s, 4.1/16.7 m | 0.10 m net, flag 62% | six people in a U corridor; repeated retreats; min people clearance 0.31 m in the last 10 s |

## Unit tests

`tests/unit/test_teacher_field.py`, 7 tests:
- the field falls along the free path round a wall and is no shortcut through it;
- the field is finite everywhere and grows by the straight-line remainder past its window;
- a carrot inside clutter takes the nearest unblocked cell;
- stall detection: still, moving, creeping, spinning, and too short a trail;
- a stalled chain backs off from a wall it faces while an unstalled one never reverses, and the stall clears
  once progress resumes;
- turning in place near a person ahead costs exactly W_SPIN more than stopping, and nothing extra with the
  person behind or farther off.
- the warm-start candidate takes the step's v_x bound: a reversing plan left by a stall step is scored at
  v_x >= 0 once the stall clears (fails on the unsaturated warm start).

Results:
- `tests/unit/test_teacher_drive.py`, `test_teacher.py` and the new file: 23 passed (before the review
  fixes; 25 after them).
- The full suite (`scripts/polite_run.sh -c 6 -m 32G -g none -- uv run --frozen --extra frontend pytest -q
  tests/unit tests/invariance tests/golden tests/benchmark sim/tests`): **832 passed, 7 skipped** (CUDA only),
  285 s, after the review fixes (830 before them).
- `ruff check .` and `ruff format --check .` are clean; `scripts/check_disclosure.py` OK;
  `scripts/verify_hashes.py` all pinned files match.

## Deliberately left alone

- The scene set (`sim/scenes/t1.py`, `t1_scenes.yaml`), the route and the carrot (`sim/scenes/route.py`,
  CARROT_M 2.5 m): not the teacher's to change.
- `planner.cost_to_go` (the Python heap search): the T1 rooms are drawn with it. A faster rewrite could
  change float sums and so the rooms; the new field is a separate function.
- `grid.clearance` on a grid without any occupied cell gives meaningless values (scipy's EDT with no
  background). It is unchanged because rooms always have walls; the new tests place a far post.
- The 39 label directories and 4 pilots: stale smokes, named above, not touched.
- The harness's stall cut, scans and clearances.

## Open questions for the PI

1. **People never react.** Ten of the 13 person contacts are a person walking into a robot that stands,
   turns away or retreats, often from behind or the side at up to 1.4 m/s against the 0.4 m/s cap. No
   teacher in this action space can meet "no collision" against such people in 1.2 to 3 m corridors. Should
   T1 people yield (stop, or side-step at a set distance from the robot, as `isaacsim.replicator.agent`
   people can), or should the bar count only contacts the robot causes (robot closing speed > 0 at
   contact)? Either is a scene-set or bar decision (docs/04 1.4 and 1.5).
2. **Clutter that walls off the route** (the island rooms). The carrot comes from the floor-plan route, and
   the teacher sees 5 m. When clutter closes the route's side of an island, the way round lies outside its
   view. Options:
   - replan the route on the clutter seen so far (a global-planner change to docs/05 5.2's frozen floor-plan
     planner);
   - have the scene generator keep the route's own corridor at least the minimum passage wide;
   - accept these rooms as teacher failures and drop them from the training set.
3. Values to confirm, all [design]: the two-disc footprint, MARGIN 0.15, W_HIT_OCC 1,000, W_BLOCK 50,
   W_INFL 2, W_SPIN 10, V_SLOW 0.1, the stall rule (10 s / 0.5 m or 5 s / 0.05 m/s), WIDEN 2 and V_REV 0.2.
   The noise ceiling (R^2 of e across two seeds, 0.99 under the old costs) has not been re-measured under
   the new costs. It needs one relabel of a stored episode (`run_labels`), which writes a new label
   directory and so was not run here.
4. **y_free's stall recovery follows the driven robot.** Both chains of `labels.label` read the same logged
   pose and twist, so their stall trails and stall flags are identical. When the driven robot stalls on
   clutter, the floor-plan chain (y_free) also samples at WIDEN x SIGMA and admits v_x down to -V_REV,
   although it sees nothing to stall on. A clutter-caused change in y_free's sampling therefore enters
   e = y - y_free. This keeps to the letter of docs/05 6.4 (the logged pose and twist are y_free's inputs),
   but it is a [design] choice. If it is unwanted, the floor-plan chain can run without stall recovery (one
   flag to `mppi.step`, recorded in `PARAMS`); not done here.
