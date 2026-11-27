# WP2: the yield cone with hysteresis, a guarded step back, and a short occupancy memory in the teacher's grid (2026-10-14, sprint 29d)

Status: **a smoke, not a result.** Nothing here is registered. Every number stays a smoke until the
registration note is filed. The people rule and the teacher's grid are [design]. CPU only: the kinematic
rehearsal harness, no GPU. **Not run in Isaac.**

Why: the read-only trace of the open rooms (docs/status/progress.md, "Trace of the open rooms";
scratchpad `trace29/`) found that in five of the committed teacher's six "open" rooms the person in the way
loops at the edge of their yield cone. They step aside and back on alternate control steps, and their wait
timer resets each time the robot leaves the cone, so they never walk round. Read from a single 20 ms
difference, that person flips between standing and walking at 0.6 to 1.1 m/s for the teacher. Two more
findings:
- the contact in 1000007 is a person stepping back onto their path into the robot;
- in 2000004 the scan opens and closes a narrow passage with the robot's yaw.

The orchestrator ruled that these are corrections of the declared rules, not new values. Backing off and the
sealed rooms are the PI's and are not in this sprint. The teacher's velocity read stays a single step,
because the 0.5 s read masks the artefact and lowers clearance.

## What changed

| Path | Lines (before, after) | What |
|---|---|---|
| `sim/scenes/people.py` | 271, 303 (306 with the empty-room fix below) | `Yield` gains `hyst_m`, `hyst_deg`; `Crowd` gains a `yielding` state, `ahead(..., held)`, `clear` (a straight step keeps pass_m from the outline), `stand` (the shared stand-then-detour step); `step` and `walk` rewritten as below; module docstring |
| `experiments/E3_closedloop/t1_scenes.yaml` | 71, 75 | `people.yield.hyst_m: 0.3`, `hyst_deg: 15.0` [design], with comments; pass_m's comment names the step back |
| `flybrain/teacher/grid.py` | 91, 100 | `MEMORY_S = 1.0` [design]; `Memory` replaces `with_scan` |
| `flybrain/teacher/drive.py` | 71, 73 | the Driver keeps a `Memory` per episode and builds its grid from it |
| `flybrain/teacher/labels.py` | 131, 132 | `label` builds y's grid with a `Memory` from the logged scans; `memory_s` joins `PARAMS` |
| `sim/tests/test_people_yield.py` | 168, 243 (248 with the empty-room fix below) | `RULE` gains the two values; the tests below |
| `tests/unit/test_teacher_field.py` | 156, 169 | one test (below) |
| `tests/unit/test_teacher_drive.py` | 171, 190 | `run(..., blink)`; one test (below) |

### (1) The yield cone with hysteresis, and the yield's state kept over a short exit (`people.Crowd`)

- **Hysteresis.** A person starts yielding when the robot's outline enters their cone (d_m 1.5 m,
  half_angle 60 deg, as before). Once yielding, they keep yielding while the outline stays within
  d_m + hyst_m (1.8 m) and half_angle + hyst_deg (75 deg).
  - The state is `Crowd.yielding`.
  - A detouring or passing person does not yield, as before.
- **The yield's state survives a short exit.**
  - When the robot leaves the (widened) cone, the person steps back towards their path as before.
  - The time stood (`stood`) and the side chosen (`target`) are no longer reset at that moment. They
    reset only once the person is back on their path and walking.
  - If the robot re-enters before then, the same yield goes on. The timer counts on from where it was and
    the side is not chosen again.
  - So the detour triggers after wait_s of standing in all.
  - The steps spent stepping back do not count as standing.

### (2) The step back onto the path needs pass_m from the robot (`people.Crowd.clear`)

- **After a yield.** A person aside steps back onto their path only if every point of the straight step,
  from where they stand to their path point, keeps pass_m (0.5 m) between the capsule and the robot's
  outline where it stands now.
  - Else they stand where they are, and the time counts as standing.
  - After wait_s in all, the detour rule applies, as for a yielding person: a free side, else stand and
    try again next step.
- **After a detour.** A detouring person stands before the last leg (back onto the path) until that leg
  keeps pass_m from the outline where it stands then. While they wait they do not re-plan.
- **The literal reading.** The step must keep pass_m, not "pass_m or the clearance they have now". A
  person the robot has driven within pass_m therefore waits even for a step that moves away from it. The
  detour, which does keep "or the clearance now", is their way out after wait_s.

### (3) A short occupancy memory in the teacher's grid (`grid.Memory`)

- **What is kept.** The off-plan scan hits are kept per map-frame cell. Each cell stays occupied for
  MEMORY_S (1.0 s, [design]) after it was last hit: a cell hit at step j stays occupied through step
  j + 50. With MEMORY_S = 0 the memory gives exactly the old `with_scan` grid.
- **People.** Hits within R_PERSON of a person's current position are dropped before they reach the
  memory, as before (`grid.off_people`). So a walking person leaves no trail. People meet the teacher
  through its social cost and the standing-person field, unchanged.
- **One memory per chain.** The Driver keeps one memory per episode, beside its MPPI chain. The labeller
  builds y's grid the same way from the logged scans, step by step. y_free still sees the floor plan only.
  The label contract holds: offline labels reproduce the driven command bit for bit (test below).
- **What the teacher does not get.** The exact clutter map is not given to the teacher. It sees
  lidar-plane occupancy only (docs/04 1.5).
- **The label hash.** `labels.PARAMS` gains `memory_s`, so the label hash changes: its prefix is now
  `5a6815e590fd4752` (`flybrain.config` canonical JSON; sprint 29b's was `06e0ce2cc474e157`).

Unchanged: the cone's d_m and half-angle, stop_s, wait_s, side_m, pass_m, the detour's geometry; the teacher's
costs, STAND_M, the velocity read (one step), the stall recovery; the recorded `people_pose` and `people_vel`
(the people's states as the teacher read them, `sim/tasks/t1_batch.py`).

## Unit tests

- `test_a_person_at_the_cone_edge_does_not_flip`. The robot's face swings 0.1 m about d_m ahead of a
  walking person, in and out of the cone at alternate steps, for 3 s.
  - Their yield switches once with hysteresis.
  - With hyst_m = hyst_deg = 0 it switches more than 100 times.
- `test_the_time_stood_survives_a_one_step_exit_and_the_detour_comes_after_wait_s`. The robot leaves
  the cone for one step while the person stands aside.
  - On that step `stood` and `target` are kept.
  - On re-entry `stood` goes on by dt with the same target.
  - The detour starts with `stood` = wait_s, exactly one step later than without the exit.
- `test_the_step_back_waits_while_the_robot_is_in_the_way`. The person stands 0.4 m aside. The robot
  stands with its face 0.5 m behind them, out of even the widened cone.
  - The person does not move.
  - With the robot away, they step back and walk on.
- `test_a_detour_waits_before_its_last_leg_while_the_robot_is_in_the_way`. The robot moves onto a
  detour's rejoin point and the person stands at the last corner. When the robot goes back, they rejoin
  and walk on.
- `test_a_detouring_person_does_not_yield` (added in the Fable review). A person on a detour never has
  `yielding` set.
- `test_a_room_with_nobody_steps` (added in the quality pass). A crowd of nobody steps and returns empty
  poses and velocities.
- `test_the_grid_keeps_a_scan_hit_for_memory_s_and_drops_it_after`.
  - A hit's cell stays occupied for 50 steps unseen and is free at step 51.
  - Seen again, it is kept again.
  - The floor plan stays.
- `test_offline_labels_reproduce_the_driven_label_with_the_occupancy_memory`. In the synthetic DART
  episode the box is out of the scan on every other step.
  - `labels.label` reproduces the driven y bit for bit.
  - With MEMORY_S patched to 0 it does not, so the labeller does use the memory.
- **Results:**
  - `sim/tests/test_people_yield.py`: 14 passed at commit 127fd37 (15 with the empty-room fix below);
  - `tests/unit/test_teacher_field.py` and `test_teacher_drive.py`: 20 passed;
  - the full suite (tests/unit, invariance, golden, benchmark, sim/tests) under
    `scripts/polite_run.sh -c 6 -m 32G -g none`: **871 passed, 7 skipped** (CUDA), in 5 min 39 s, before
    the review's added test; 872 at commit 127fd37;
  - ruff check and format are clean on the seven touched Python files.

## Acceptance: the rehearsal harness

**The harness.** Scratchpad `sprint29d/harness.py` is a copy of sprint 29c's, with three changes:
- it reads 29c's rooms cache (`sprint29c/rooms`) read-only, so the 24 draws are the same;
- it runs only the net-displacement cut;
- a job's `off` list switches corrections off in the worker. "step_back" makes `Crowd.clear` always true;
  "memory" sets `grid.MEMORY_S = 0`.

**The runs.** The corrections were accepted in turn on the same code:
- (1) with (2) and (3) off;
- (1) and (2) with (3) off;
- all three.

After the Fable review's fix (a detouring person does not yield), the all-three run was rerun
(scratchpad `sprint29d/out_123y.jsonl`, setting "+ detour no-yield"). It is identical to `out_123.jsonl`
on every field but wall_s and the setting name, for all 24 rooms.

Each run was 24 rooms on 6 workers through `scripts/polite_run.sh -c 6 -m 32G -g none -t ...`, taking
about 400 s of wall time. The episodes were clean, 90 s, with walkers off sections under 2.6 m.

**The reference.** The rows marked "committed" are sprint 29c's `ref_net.jsonl`, the committed teacher
under the net-displacement cut. They are not rerun: correction (1) cannot be switched off in the harness.

| Run | Split | Success | Contacts static / person | Timeouts (stalled) | p5 people clearance | Min people clearance | Path over reference (successes) | Wall s per episode |
|---|---|---|---|---|---|---|---|---|
| committed (ref_net) | train 16 | 7 of 16 | 0 / 1 | 8 (8) | 0.53 m | 0.00 m | 1.10 | 79 |
| committed (ref_net) | eval 8 | 2 of 8 | 0 / 0 | 6 (6) | 0.66 m | 0.27 m | 1.01 | 93 |
| (1) hysteresis, state kept | train 16 | 6 of 16 | 0 / 0 | 10 (9) | 0.61 m | 0.29 m | 1.19 | 93 |
| (1) hysteresis, state kept | eval 8 | 4 of 8 | 0 / 0 | 4 (4) | 0.68 m | 0.19 m | 1.13 | 94 |
| (1) + (2) guarded step back | train 16 | 7 of 16 | 0 / 0 | 9 (9) | 0.61 m | 0.25 m | 1.15 | 91 |
| (1) + (2) guarded step back | eval 8 | 3 of 8 | 0 / 0 | 5 (5) | 0.68 m | 0.47 m | 1.06 | 89 |
| **(1) + (2) + (3) occupancy memory** | train 16 | 7 of 16 | 0 / 0 | 9 (9) | 0.63 m | 0.23 m | 1.15 | 89 |
| **(1) + (2) + (3) occupancy memory** | eval 8 | 5 of 8 | 0 / 0 | 3 (3) | 0.69 m | 0.21 m | 1.11 | 90 |

- **Overall.** 12 of 24 arrivals (50%) against 9 of 24, no contact of either kind, and p5 people
  clearance of 0.63 / 0.69 m against 0.53 / 0.66 m.
- **The bar is not met.** It asks for success at least 95%, no collision and p5 at least 0.5 m. Success
  fails it; the other two parts hold on these 24 rooms.
- **No iteration.** As briefed, no value was iterated.
- **The minimum clearance.** It is 0.21 to 0.23 m: single samples under the 0.5 m line, below p5.
- **The time limit.** (1) alone has one timeout without a stall, 1000004, which reached 90 s.

Per room (end, s; the least people clearance in brackets):

**The two rooms with nobody (1000003, 1000009).** The code committed at 127fd37 raises a TypeError on a
room with nobody (`Crowd.step`, a `bitwise_and` on an empty float array), so at that commit those two rows
are errors and the all-three count is 10 of 24. The runs were made on a working tree that still had the
`bool` dtype. The quality pass after this sprint restores it (`people.py`, the `may` line in `step`; test
`test_a_room_with_nobody_steps`), and with the fix the harness reproduces the rows below, 1000003 arriving
at 52 s (scratchpad `qp29d/after.jsonl`, `qp29d_recheck/out4.jsonl`). Nine of the 58 T1 rooms draw nobody.

| Seed | committed | (1) | (1)+(2) | (1)+(2)+(3) | Draw |
|---|---|---|---|---|---|
| 1000000 | stall 45 (0.63) | stall 45 (0.63) | stall 45 (0.63) | stall 45 (0.61) | corridor/L p2 |
| 1000001 | arrival 49 (0.56) | arrival 48 (0.73) | arrival 48 (0.73) | arrival 48 (0.73) | laboratory/island p4 |
| 1000002 | stall 30 (0.52) | stall 30 (0.52) | stall 30 (0.52) | stall 30 (0.52) | corridor/U p6 |
| 1000003 | arrival 52 (-) | arrival 52 (-) | arrival 52 (-) | arrival 52 (-) | office/U p0 |
| 1000004 | arrival 64 (0.10) | time 90 (0.50) | arrival 65 (0.25) | arrival 64 (0.23) | laboratory/island p6 |
| 1000005 | stall 48 (0.63) | stall 48 (0.63) | stall 48 (0.63) | stall 48 (0.65) | corridor/U p2 |
| 1000006 | arrival 56 (0.24) | arrival 57 (0.29) | arrival 56 (0.54) | arrival 56 (0.54) | home/corridor_room p1 |
| 1000007 | **person 30 (0.00)** | stall 56 (0.57) | stall 56 (0.57) | stall 56 (0.57) | home/corridor_room p3 |
| 1000008 | arrival 49 (0.54) | arrival 44 (0.66) | arrival 44 (0.66) | arrival 44 (0.65) | home/box p6 |
| 1000009 | arrival 68 (-) | arrival 68 (-) | arrival 68 (-) | arrival 68 (-) | corridor/U p0 |
| 1000010 | stall 58 (0.64) | stall 58 (0.64) | stall 58 (0.64) | stall 58 (0.66) | home/L p1 |
| 1000011 | arrival 54 (0.20) | stall 53 (0.52) | stall 53 (0.52) | stall 53 (0.58) | corridor/U p2 |
| 1000012 | stall 52 (0.89) | stall 47 (0.67) | stall 47 (0.67) | stall 37 (0.66) | corridor/U p5 |
| 1000013 | stall 44 (0.58) | stall 80 (0.42) | stall 80 (0.58) | stall 81 (0.58) | corridor/U p4 |
| 1000014 | stall 32 (0.42) | arrival 61 (0.42) | arrival 57 (0.42) | arrival 57 (0.42) | laboratory/box p5 |
| 1000015 | stall 52 (0.41) | stall 42 (0.56) | stall 42 (0.56) | stall 42 (0.54) | home/corridor_room p6 |
| 2000000 | stall 44 (0.27) | arrival 36 (0.19) | arrival 36 (0.64) | arrival 36 (0.64) | office/box p6 |
| 2000001 | stall 48 (0.71) | stall 48 (0.71) | stall 48 (0.71) | stall 51 (0.72) | laboratory/island p1 |
| 2000002 | stall 60 (0.32) | arrival 76 (0.38) | stall 56 (0.47) | arrival 72 (0.42) | office/U p6 |
| 2000003 | stall 60 (0.51) | stall 64 (0.53) | stall 64 (0.53) | stall 63 (0.52) | office/box p6 |
| 2000004 | stall 59 (0.47) | stall 59 (0.47) | stall 59 (0.47) | arrival 45 (0.21) | office/corridor_room p1 |
| 2000005 | arrival 55 (1.08) | arrival 55 (1.08) | arrival 55 (1.08) | arrival 55 (1.08) | laboratory/box p2 |
| 2000006 | stall 71 (0.61) | stall 47 (0.61) | stall 47 (0.61) | stall 50 (0.53) | laboratory/island p2 |
| 2000007 | arrival 33 (1.89) | arrival 33 (1.89) | arrival 33 (1.89) | arrival 33 (1.89) | office/box p1 |

**What each correction did:**
- **(1)** freed 1000014, 2000000 and 2000002, the rooms the trace's hysteresis fork pointed to. The
  contact in 1000007 is gone: the person no longer walks into the robot, and the room stalls at 56 s at
  0.57 m.
  - It lost 1000004 (a timeout at 90 s) and 1000011 (a stall at 53 s; the person stands 0.40 m aside,
    and the room is sealed in view, below).
- **(2)** recovered 1000004, now an arrival at 65 s. It raised the eval minimum clearance from 0.19 to
  0.47 m, and 2000000's from 0.19 to 0.64 m.
  - It lost 2000002 again, to a stall at 56 s.
- **(3)** freed 2000004, the room where the scan's passage opened and closed with yaw: an arrival at 45 s,
  least clearance 0.21 m. It also brought 2000002 back.

The room-to-room churn (1000004, 1000011, 2000002) is of the kind sprints 29b and 29c reported on 24 rooms.

### The failures split (all three, 12 rooms)

The method is sprint 29b's (`sprint29d/sealed.py`, a copy reading 29c's rooms). At the end state the field
is rebuilt as `mppi.field` does, on the floor plan plus the clutter's exact shapes, and the question is
whether the robot's cell and the field's sink share a component within the 5 m view.

- **Sealed in view: 5.** 1000002, 1000005, 1000010, 1000011 and 1000015. Each is a standing person plus
  walls or clutter.
- **Open only through clutter's band: 4.** 1000000, 1000007, 1000013 and 2000003.
- **Open off all occupancy: 3.** 1000012, 2000001 and 2000006.

Sprint 29c's split on the committed teacher was 5 / 4 / 6 of 15. The three corrections removed three of
the six open rooms (and the contact). The sealed and clutter's-band rooms are what remains, and they are
the PI's backing-off question.

### Traces of the failed rooms (all three)

The columns:
- the end state's centres distance and the bearing from the robot's heading to the nearest person;
- that person in the crowd's rule;
- the same person as the teacher reads them, with how many people stand to the teacher in brackets;
- the detours;
- the way to the sink;
- the last 10 s: the robot's mean |v_x| / |omega|, and the share of the stall recovery;
- the yield toggles per person over the episode (a scratch probe, `sprint29d/flips.py`, counting changes
  of `Crowd.yielding`).

| Room | Draw | End | Route progress / length (m) | Centres (m) | Bearing (deg) | Person (crowd) | Person to the teacher | Detours | Way to the sink | Last 10 s: |v_x| / |omega|; recovery | Yield toggles per person |
|---|---|---|---|---|---|---|---|---|---|---|---|
| train 1000002 | corridor/U c11 p6 | stall 30 s | 0.2 / 16.7 | 1.26 | 80 | standing on path | standing (5) | 0 | sealed | 0.04 / 0.04; 100% | 0, 1, 0, 1, 0, 1 |
| train 1000005 | corridor/U c16 p2 | stall 48 s | 6.2 / 21.2 | 1.39 | -15 | standing, 0.40 m aside | standing (1) | 0 | sealed | 0.05 / 0.04; 100% | 0, 1 |
| train 1000010 | home/L c15 p1 | stall 58 s | 9.8 / 12.3 | 1.32 | 9 | standing, 0.40 m aside | standing (1) | 0 | sealed | 0.09 / 0.11; 100% | 1 |
| train 1000011 | corridor/U c19 p2 | stall 53 s | 8.6 / 16.7 | 1.32 | -21 | standing, 0.40 m aside | standing (1) | 0 | sealed | 0.12 / 0.15; 100% | 1, 0 |
| train 1000015 | home/corridor_room c25 p6 | stall 42 s | 5.1 / 10.8 | 1.22 | -19 | standing on path | standing (4) | 1 | sealed | 0.17 / 0.69; 67% | 0, 5, 0, 4, 0, 4 |
| train 1000000 | corridor/L c10 p2 | stall 45 s | 5.0 / 19.6 | 1.33 | -65 | standing on path | standing (1) | 0 | through clutter's band | 0.04 / 0.06; 100% | 1, 0 |
| train 1000007 | home/corridor_room c20 p3 | stall 56 s | 7.7 / 14.9 | 1.21 | 82 | standing on path | standing (2) | 1 | through clutter's band | 0.00 / 0.01; 100% | 11, 1, 6 |
| train 1000013 | corridor/U c10 p4 | stall 81 s | 7.2 / 11.4 | 1.34 | -109 | standing on path | standing (2) | 1 | through clutter's band | 0.08 / 0.38; 100% | 2, 1, 19, 0 |
| eval 2000003 | office/box c26 p6 | stall 63 s | 7.2 / 11.4 | 1.74 | 2 | standing, 0.40 m aside | standing (3) | 1 | through clutter's band | 0.14 / 0.76; 100% | 0, 7, 2, 0, 0, 12 |
| train 1000012 | corridor/U c17 p5 | stall 37 s | 3.4 / 20.6 | 2.04 | 176 | walking | moving (2 standing) | 1 | open | 0.07 / 0.47; 24% | 6, 4, 0, 0, 0 |
| eval 2000001 | laboratory/island c12 p1 | stall 51 s | 5.2 / 12.4 | 2.28 | 142 | stepping back, 0.35 m aside | moving (0) | 1 | open | 0.00 / 0.00; 100% | **73** |
| eval 2000006 | laboratory/island c19 p2 | stall 50 s | 2.5 / 15.7 | 1.56 | -64 | walking (dwelling at a path end) | standing (1) | 3 | open | 0.15 / 0.63; 81% | 0, 12 |

**Rooms with one standing person.** In the sealed rooms and in 1000000 the person yields once (one
toggle) and stands. They stand either on their path (no clear side step) or 0.40 m aside, and they find no
free detour side. The robot is held in the stall recovery.

**The residual loop: 2000001** (73 toggles, scratch probe `sprint29d/probe.py`). The single person no
longer flips each step but loops with a 0.7 s period, and it is the step aside itself that carries their
cone off the robot:
- the robot stands still about 2 m from them;
- on the path, the narrow cone catches the robot's outline (1.97 m from the centre), and they yield;
- stepping aside (0.4 m) moves their cone, which is anchored at their current
  position, so the outline leaves even the widened cone at 0.37 m aside;
- they step back, which is clear (the robot is 2.2 m away), and on the path the narrow cone catches it
  again.

The timer is kept (stood 7.4 to 8.5 s, above wait_s), so they try to detour at every standing step, but
neither side is free. The teacher reads them at 1.02 m/s, toward and away by turns, and the robot stands
in the stall recovery. Rooms 1000013 (19 toggles for one person), 2000003 (12), 2000006 (12) and 1000007
(11) show fewer such switches; the probe counts switches only, not their cause.

## Stale under this change (left in place, untouched)

- **Every stored label directory and open-loop pilot.** `labels.PARAMS` gains `memory_s`, so the label
  hash changes again. They were already stale after sprint 29b.
- **The two-room smoke batch and its ego re-render.** These are `data/derived/twin_batches/20261013T111719Z`
  and `20261013T115701Z`. The people now move differently near the robot, and their teacher labels change.
- **Every rehearsal output before this sprint.** These are the scratchpad `sprint28*`, `sprint29a` to
  `sprint29c` and `trace29` outputs, under the old people rule and grid.

## Deliberately left alone

- **The PI's calls.** Backing off and the sealed rooms, as ruled.
- **The teacher's velocity read.** It stays a single step, as ruled.
- **The teacher's costs, STAND_M, the stall recovery and the planner.**
- **Every people value other than the two new [design] ones.** The cone's d_m and half-angle, stop_s,
  wait_s, side_m and pass_m are unchanged.
- **The cone's anchor at the person's current position.** It is what drives 2000001's residual loop (open
  question 1). Changing it would be a new rule, not one of the three corrections.
- **docs/status/\* and the decisions of other sprints.**

## Open questions for the PI

1. **The step aside can itself end the yield.** The cone sits at the person's current position, so the
   0.4 m side step can carry it off the robot even with hysteresis. They step back, and on the path the
   cone catches the robot again: a 0.7 s loop in 2000001.
   - A candidate correction: while yielding, anchor the cone at the person's path point (their position
     less the side step).
   - Not done here.
2. **The step back's clearance, literal or relative?** The step back requires pass_m from the outline
   even when the person is already closer than that and the step moves away. The detour, by contrast,
   accepts "pass_m or the clearance now, if less".
   - The literal reading is implemented: such a person waits, then detours after wait_s.
   - Should the step back take the detour's relative rule?
3. **A detour that waits before its last leg does not re-plan.** If the robot stays on the rejoin point,
   the person waits there until it leaves. The teacher sees them as standing occupancy and can plan round
   them.
4. **The bar.** The bar is not met: 12 of 24 arrivals, no contact, p5 0.63 / 0.69 m.
   - Of the 12 failures, 5 are sealed in view and 4 are open only through clutter's band (the backing-off
     question), and 3 are open.
   - Of the open three, one is the residual loop of question 1 (2000001). The other two (1000012 and
     2000006) stall while turning (|omega| about 0.5 to 0.6 rad/s) near walking or dwelling people.
