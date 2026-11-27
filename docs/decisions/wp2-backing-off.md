# WP2: backing off on both sides, plus the two yield-rule gaps (2026-10-14, sprint 29e)

Status: **a smoke, not a result.** Nothing here is registered. Every number stays a smoke until the
registration note is filed. The people rule and the teacher's costs are [design]. CPU only: the kinematic
rehearsal harness, no GPU. **Not run in Isaac.**

Why: PI decision 34. Sprint 29d left 12 of 24 rehearsal rooms failing, split into three groups:
- 5 sealed in view by a standing person plus walls or clutter;
- 4 open only through clutter's band;
- 3 open.

The decision was to back off on both sides:
- the teacher reverses along its own trail, bounded, when it is stalled with the way sealed in view;
- a person whose detour fails turns back after a longer wait.

It also closed the two rule gaps that the trace and the quality pass found:
- the yield cone is anchored where the person first yielded (the 0.7 s loop in 2000001);
- the wait time is kept for a person standing on their path.

The clutter band is decision 35's and is left as is.

## What changed

| Path | Lines (before, after) | What |
|---|---|---|
| `sim/scenes/people.py` | 306, 371 | `Yield` gains `turn_s`, `back_m`. `Crowd` gains `anchor`, `back`, `stretch`, `turn`, `retreat`. `ahead` reads the anchor. The yield's state now resets at full walking speed. Module docstring updated |
| `experiments/E3_closedloop/t1_scenes.yaml` | 75, 79 | `people.yield.turn_s: 6.0`, `back_m: 2.0` [design], with comments |
| `flybrain/teacher/planner.py` | 152, 167 | `Field.sealed`, `field(..., block)`, `sealed` (components of the cells lighter than `block`) |
| `flybrain/teacher/mppi.py` | 190, 258 | `BACK_AFTER_S`, `BACK_EVERY_S`, `BACK_M`, `BACK_LOOK` [design]. `Chain` gains `track`, `back`, `stuck`, `last`. New `follow`, `reverse`, `occupancy_gap`, `person_gap` (the last two factored out of `cost`, unchanged). `step` backs off. Module docstring updated |
| `flybrain/teacher/labels.py` | 132, 134 | `RULE_VERSION = 2`; the four back-off constants join `PARAMS`; docstring |
| `sim/tests/test_people_yield.py` | 248, 321 | `RULE` gains the two values; one existing check shortened to 8 s (the person now turns back after 9 s); four tests (below), and one from the review (the walk back from aside retraces the step aside at walking speed, clear of a box) |
| `tests/unit/test_teacher_field.py` | 169, 244 | `field` helper passes `W_BLOCK`; five tests (below) |
| `tests/unit/test_teacher_drive.py` | 190, 222 | one test (below) |

Quality pass after 29e: `Crowd.ahead` returns both cones, the start cone and the widened one, from one
pass over the outline (it had a `held` flag and `step` read the same geometry twice), people.py 371 to 372
lines, its four calls in test_people_yield.py read the pair; mppi.py's module docstring reflowed (258 to
257 lines). Behaviour bit for bit: the 58 rooms, the four-room rehearsal (every step's people and
teacher state) and `labels.PARAMS` (`b410a5331f6a5881`) unchanged. The records were then brought to the
committed run (`out_fix.jsonl`): the failure split, the why probe and the traces of the failed rooms were
recomputed with the same scripts, unchanged; the per-room table gained the committed column; sentences
that still describe the run before the review fix say so.

### (1) The two rule gaps (`people.Crowd`)

- **The cone's anchor.**
  - When a person starts yielding, their pose is stored (`Crowd.anchor`).
  - Both cones (the narrow start cone and the widened hysteresis cone) are read from that pose until the
    person walks on at their full speed again.
  - So the 0.4 m step aside no longer carries the cone off the robot.
  - A detour clears the anchor (a detouring person does not yield). A person turning back keeps it until
    they resume (part 2).
- **The wait time on the path.**
  - The time stood (`stood`), the chosen side (`target`) and the anchor now reset only once the person is
    on their path and back at full speed: their clock rate has regained 1 over stop_s.
  - Before, they reset on the first step back on the path. A person standing on their path (no clear
    side step) is on the path already, so a one-step exit of the robot reset their timer, and they never
    reached wait_s.
  - Both the person aside and the person on their path now keep the yield's state over a short exit.
  - For the person aside, the reset now comes stop_s (0.5 s) later than in 29d. That is the same rule
    ("back on their path and walking") read as walking at speed.

### (2) The person turns back (`Crowd.turn`, `Crowd.retreat`)

- **The trigger.** After wait_s (3 s) a standing person tries a detour every step. If no side has been
  free for turn_s (6.0 s [design]) more, they turn back.
- **The target.** Their walk clock is aimed back along their own path, on the leg they are on (at most to
  its start), to the last point that keeps back_m (2.0 m [design], capsule to outline) from the robot's
  outline where it stands at that moment.
  - A person dwelling at the far end of a leg has their clock moved to the end of the walk (the same pose).
  - The stretch of path from that point to where they turned is stored (`stretch`).
- **The walk back.** They walk back at walking speed, facing the way they walk: first back onto the path
  if they were aside, retracing the step aside (the segment `side` checked against walls and clutter), then
  back along it. (The review found a first draft walking both at once: a diagonal at up to 1.41 m/s whose
  segment no static check had covered.)
  - Every step must keep pass_m from the robot's outline (`Crowd.clear`, the step-back test of 29d), else
    they stand where they are.
  - This guard is not in the brief. See "The two guards" below.
- **The wait and the resume.** At the target, or where a step back is not clear, they stand until both
  hold:
  - the robot is out of their widened cone, read from the anchor where they first yielded;
  - every point of their stretch keeps pass_m from the robot's outline.

  Then the turn-back state and the anchor clear, and they walk on under the yield rule (a fresh yield if
  the robot is in their cone again).
- **What does not change.** A person turning back does not yield. The people stay deterministic given the
  robot's poses. `people_pose` and `people_vel` are recorded as before (the states the teacher read).

### (3) The teacher backs off (`mppi.step`)

- **The chain's new state.**
  - A track of its own positions: one is kept whenever the base has moved RES (0.05 m) or more, cut to
    the last BACK_M (2.0 m [design]) of path (`follow`).
  - The steps it has spent continuously in the stall recovery (`stuck`).
  - The step of its last back-off (`last`).
- **The start.** A back-off starts when all of these hold:
  - the stall recovery has run BACK_AFTER_S (5.0 s [design]) without a break;
  - no back-off has started in the last BACK_EVERY_S (20 s [design]);
  - the step's cost-to-go field is sealed (below).

  The track, newest first, becomes the trail to reverse along.
- **Backing.**
  - The command is v_x = -V_REV (0.2 m/s).
  - omega steers the rear by pure pursuit at the first trail point at least BACK_LOOK (0.5 m [design])
    away, or at the last one (`reverse`). Leading trail points abeam of or ahead of the base are passed.
  - The command goes through the chain's usual first-order smoothing. The warm start is that command held.
  - The sampler does not run.
- **The end.** It ends when any of these happens; then the sampler resumes as usual:
  - the field is no longer sealed;
  - the trail is used up;
  - the command, held over the 2 s horizon, would bring a footprint disc onto occupancy or the body
    circle into a person's predicted disc. These are the hard tests of `cost` (`occupancy_gap < 0`,
    `person_gap < 0`). This guard is not in the brief. See "The two guards" below.
- **What it reads.** Only its own poses, the field and the people's observed states. The labeller steps
  the same chain along the logged poses and reproduces the driven command bit for bit (test below).
- **Sealed (`planner.field(..., block)` and `planner.sealed`).** The way is sealed when the window holds
  no cell lighter than W_BLOCK, or when the light cells nearest the base and nearest the carrot lie in
  different 8-connected components of light cells.
  - So a way only through occupancy, through a standing person's blocked band, or through cells where a
    footprint disc would overlap occupancy (weight W_BLOCK, dear but finite) counts as sealed.
  - That is the brief's "infinite or blocked cost".
  - The base's own cell may be heavy (inside a person's band). Its nearest light cell stands for it.
  - The field's values are unchanged.
- **The label hash.** `labels.PARAMS` gains `back_after_s`, `back_every_s`, `back_m` and `back_look`, and
  `rule_version` goes to 2. The label hash changes again: its prefix is now `b410a5331f6a5881`
  (`flybrain.config` canonical JSON of `PARAMS`; sprint 29d's was `5a6815e590fd4752`).

### The two guards (not in the brief; found on the rehearsal)

- **The reading of "sealed".** My first implementation counted only infinite cells as sealed.
  - On the teacher's own scan-built grid the way is then almost never sealed. The probe
    (`sprint29e/why.py`) found the field sealed for 0 s in 9 of the 11 failed rooms.
  - That run (`out_123.jsonl`) started one back-off in 24 rooms and arrived in 13, as (1)+(2) did.
  - The brief's "or blocked cost" makes the W_BLOCK cells count, which is the committed reading.
- **The back-off guard.** With the W_BLOCK reading and no guard (`out_123b.jsonl`), two rooms ended in
  **static contacts**: 1000007 at 54 s and 1000015 at 38 s.
  - In both, the robot had spun during the stall recovery, so its heading no longer lined up with its
    track.
  - Pure pursuit then saturated omega while reversing, and HM-c's lateral coupling swung the body into
    clutter.
  - The guard stops a back-off whose held command would hit occupancy or a person. It reuses the
    sampler's own hard tests.
- **The walk-back guard.** In iteration 2 (turn_s 3.0), two rooms ended in **person contacts**: 2000000
  at 18 s and 2000002 at 20 s.
  - In both, a person turning back walked back along their path into the robot, which was behind them on
    it.
  - The walk back now needs the same pass_m clearance as the step back onto the path. It is tested below.
  - At the committed values the guard changes no outcome: the final run is identical to the unguarded one
    (`out_123c.jsonl`) on every field but wall time, in all 24 rooms.

## Unit tests

- `test_the_time_stood_survives_a_one_step_exit_for_a_person_standing_on_their_path`. In a corridor with
  no side step:
  - the person stands on their path;
  - a one-step exit keeps `stood`, and re-entry adds dt;
  - walking on at full speed resets `stood` and the anchor.
- `test_the_cone_stays_where_the_person_first_yielded_while_they_stand_aside`.
  - The person stands 0.4 m aside. The robot moves to a pose inside the widened cone read from the
    anchor, but outside the one read from where the person stands.
  - They keep yielding and stay put, with the anchor unchanged.
  - With the robot away, they step back and walk on, and the anchor clears.
- `test_a_person_with_no_free_side_turns_back_after_turn_s_and_resumes_when_clear`. In a corridor with no
  side step and no detour side:
  - the first step back comes wait_s + turn_s (9 s, within 2 dt) after the stop, facing back;
  - they wait on their path back_m (within 0.05 m) from the outline;
  - with the robot away, they walk on past where it stood at full speed, and the turn-back state and the
    anchor clear.
- `test_a_person_turning_back_does_not_walk_into_the_robot_behind_them`.
  - The robot moves onto their path 0.5 m behind them as they turn back. They do not move.
  - With the robot away, they walk on.
  - With `Crowd.clear` patched to always true, the test fails: checked once in scratch.
- `test_the_field_is_sealed_when_a_standing_person_closes_the_way`.
  - A standing person in a 1.6 m corridor seals it, with the base in front of their band or inside it.
  - A walking person, or the same standing person in an open room, does not.
- `test_a_gap_the_footprint_does_not_fit_through_is_sealed`. With nobody present:
  - a 0.7 m gap is sealed;
  - a 1.2 m gap is open;
  - the field stays finite in both.
- `test_the_track_keeps_the_last_back_m_of_path_res_apart`.
- `test_reverse_steers_the_rear_along_the_track_until_it_is_used_up`. It checks:
  - the command: straight back is (-V_REV, 0);
  - the sign of omega for a track to one side;
  - passed points are dropped, and the trail is used up past its end.
- `test_a_stalled_chain_backs_off_along_its_track_when_sealed_and_not_when_a_way_exists`. It checks:
  - a due chain in the sealed corridor backs off straight along its track, v_x smoothed towards -V_REV;
  - none starts in an open room, nor within BACK_EVERY_S of the last;
  - with a wall across the track 0.5 m behind the base, the back-off starts and stops at once (the guard).
- `test_offline_labels_reproduce_the_driven_label_with_a_back_off`. A DART-noised kinematic episode:
  - the robot drives at a person standing in a 1.6 m corridor, stalls and backs off (y's v_x reaches
    -0.9 V_REV);
  - `labels.label` reproduces every driven y bit for bit from the logged poses;
  - the test patches K = 128, SLOW_S = 1 s and BACK_AFTER_S = 0.5 s to stay quick.
- **Results:**
  - `sim/tests/test_people_yield.py`: 20 passed;
  - `tests/unit/test_teacher_field.py` and `test_teacher_drive.py`: 26 passed;
  - the full suite (tests/unit, invariance, golden, benchmark, sim/tests) under
    `scripts/polite_run.sh -c 6 -m 32G -g none`: **885 passed, 7 skipped** (CUDA), in 5 min 27 s;
  - ruff check and format are clean on the eight touched files.

## Acceptance: the rehearsal harness

**The harness.** Scratchpad `sprint29e/harness.py` is a copy of sprint 29d's:
- the same 24 draws (29c's rooms cache, read only);
- clean episodes of 90 s;
- the net-displacement cut (under 0.5 m in 30 s counts as a stall);
- walkers off sections under 2.6 m.

The 29d "off" switches are gone. Each part is switched by a value instead:
- (2) is off with rule `turn_s = 1e9`;
- (3) is off with teacher `back_after_s = 1e9`;
- (1) is in the code and always on.

The result also counts back-offs started and people turning back.

**The runs.** Each was 24 rooms on 6 workers through `polite_run.sh -c 6 -m 32G -g none -t ...`, about
7 minutes of wall time. The reference rows are 29d's committed rules (`sprint29d/out_123.jsonl`), not
rerun.

| Run | Split | Success | Contacts static / person | Timeouts (stalled) | p5 people clearance | Min people clearance | Path over reference (successes) | Wall s per episode |
|---|---|---|---|---|---|---|---|---|
| 29d committed (out_123) | train 16 | 7 of 16 | 0 / 0 | 9 (9) | 0.63 m | 0.23 m | 1.15 | 89 |
| 29d committed (out_123) | eval 8 | 5 of 8 | 0 / 0 | 3 (3) | 0.69 m | 0.21 m | 1.11 | 90 |
| (1) cone anchor, on-path wait kept | train 16 | 6 of 16 | 0 / 0 | 10 (10) | 0.63 m | 0.21 m | 1.16 | 94 |
| (1) cone anchor, on-path wait kept | eval 8 | 5 of 8 | 0 / 0 | 3 (3) | 0.66 m | 0.21 m | 1.11 | 91 |
| (1) + (2) person turns back | train 16 | 7 of 16 | 0 / 0 | 9 (8) | 0.57 m | 0.21 m | 1.12 | 98 |
| (1) + (2) person turns back | eval 8 | 6 of 8 | 0 / 0 | 2 (2) | 0.64 m | 0.21 m | 1.14 | 93 |
| **(1) + (2) + (3) teacher backs off (final)** | train 16 | 7 of 16 | 0 / 0 | 9 (8) | 0.64 m | 0.21 m | 1.12 | 95 |
| **(1) + (2) + (3) teacher backs off (final)** | eval 8 | 6 of 8 | 0 / 0 | 2 (2) | 0.64 m | 0.21 m | 1.14 | 94 |
| (3) sealed on infinite cells only (first version) | train 16 | 7 of 16 | 0 / 0 | 9 (8) | 0.64 m | 0.21 m | 1.12 | 96 |
| (3) sealed on infinite cells only (first version) | eval 8 | 6 of 8 | 0 / 0 | 2 (2) | 0.64 m | 0.21 m | 1.14 | 93 |
| (3) W_BLOCK reading, no back-off guard | train 16 | 7 of 16 | **2 / 0** | 7 (6) | 0.63 m | 0.21 m | 1.12 | 93 |
| (3) W_BLOCK reading, no back-off guard | eval 8 | 6 of 8 | 0 / 0 | 2 (2) | 0.64 m | 0.21 m | 1.14 | 97 |
| iteration 1: back_after_s 2.5 | train 16 | 7 of 16 | 0 / 0 | 9 (8) | 0.62 m | 0.21 m | 1.13 | 107 |
| iteration 1: back_after_s 2.5 | eval 8 | 6 of 8 | 0 / 0 | 2 (2) | 0.56 m | 0.21 m | 1.14 | 99 |
| iteration 2: back_after_s 2.5, turn_s 3.0 | train 16 | 7 of 16 | 0 / 0 | 9 (8) | 0.65 m | 0.22 m | 1.12 | 96 |
| iteration 2: back_after_s 2.5, turn_s 3.0 | eval 8 | 4 of 8 | **0 / 2** | 2 (2) | 0.60 m | 0.00 m | 1.09 | 76 |
| **final, walk back in two legs (review fix, committed code)** | train 16 | 6 of 16 | 0 / 0 | 10 (9) | 0.63 m | 0.34 m | 1.14 | 96 |
| **final, walk back in two legs (review fix, committed code)** | eval 8 | 6 of 8 | 0 / 0 | 2 (2) | 0.68 m | 0.21 m | 1.14 | 93 |

Notes on the runs:
- **Which code each run used.** The (1) and (1)+(2) rows and the infinite-cells row ran before the two
  guards. Both iterations ran with the W_BLOCK reading and the back-off guard, but without the walk-back
  guard. The final row is the committed code at the committed values (back_after_s 5.0, turn_s 6.0).
- **Timeouts.** The "(8)" is 1000004, a timeout at 90 s that the stall cut did not end.
- **The review fix.** The review found the walk back cutting diagonally from aside onto the path (up to
  1.41 m/s, a segment no wall or clutter check covered). It now retraces the step aside first, then walks
  back along the path (`sim/scenes/people.py`, `Crowd.retreat`). Rerun on the same 24 rooms
  (`sprint29e/out_fix.jsonl`): 15 rooms are identical on every field but wall time; 9 differ (1000004,
  1000005, 1000006, 1000010, 1000011, 1000015, 2000001, 2000003, 2000006). One outcome changed: train
  1000010 went from arrival at 43.9 s to a stall at 53.8 s. There the person turning back now reaches
  their path later, the teacher backs off at 39 s, and the person yields again aside in its way. So 12 of
  24 arrive (train 6 of 16, eval 6 of 8), as many as 29d's committed rules. The per-room table below
  gives both runs; the failure split, the why probe and the traces are the committed run (recomputed in
  the quality pass after 29e); the attributions under "What each part did" are the run before the fix.

- **Overall.** Before the review fix 13 of 24 arrivals (54%); with it 12 of 24 (50%), as many as 29d's
  committed rules. No contact. p5 people clearance 0.63 / 0.68 m (train / eval) with the fix.
- **The bar is not met.** It asks for success at least 95%, no collision and p5 at least 0.5 m. Success
  fails it; the other two parts hold on these 24 rooms.
- **The minimum clearance.** With the committed code 0.34 m in training (1000005) and 0.21 m in
  evaluation (a single sample, 2000004). Before the fix 0.21 m in both (1000010 and 2000004), as in 29d.
- **The iterations.** Both iterations were made within the budget. Neither gained a room:
  - iteration 1 (back_after_s 2.5 s) left every outcome as it was;
  - iteration 2 (also turn_s 3.0 s) lost two eval rooms to person contacts, which is how the walk-back
    guard was found.
  - The committed values stay the briefed [design] ones.
- **CPU spent.** About 75 minutes of harness wall time in all: eight 24-room runs and three probes. The
  two iterations took 15 of them. The extra runs were the corrections the guards needed (the
  infinite-cells run, the unguarded W_BLOCK run, the final confirming run).

Per room (end, s; the least people clearance in brackets; for the two final runs, back-offs started /
people turning back). The committed column is `out_fix.jsonl`, added in the quality pass after 29e:

| Seed | 29d committed | (1) | (1)+(2) | final (1)+(2)+(3), before the fix | committed (review fix) | iteration 1 | iteration 2 | Draw |
|---|---|---|---|---|---|---|---|---|
| 1000000 | stall 45 (0.61) | stall 45 (0.61) | stall 47 (0.63) | stall 47 (0.63); 0 / 1 | stall 47 (0.63); 0 / 1 | stall 46 (0.63) | stall 46 (0.65) | corridor/L p2 |
| 1000001 | arrival 48 (0.73) | stall 73 (0.75) | stall 73 (0.75) | stall 73 (0.75); 0 / 0 | stall 73 (0.75); 0 / 0 | stall 73 (0.75) | stall 73 (0.75) | laboratory/island p4 |
| 1000002 | stall 30 (0.52) | stall 30 (0.52) | stall 44 (0.52) | stall 32 (0.52); 1 / 3 | stall 32 (0.52); 1 / 3 | stall 30 (0.52) | stall 30 (0.48) | corridor/U p6 |
| 1000003 | arrival 52 (-) | arrival 52 (-) | arrival 52 (-) | arrival 52 (-); 0 / 0 | arrival 52 (-); 0 / 0 | arrival 52 (-) | arrival 52 (-) | office/U p0 |
| 1000004 | arrival 64 (0.23) | arrival 64 (0.21) | time 90 (0.78) | time 90 (0.78); 0 / 2 | time 90 (0.68); 0 / 2 | time 90 (0.78) | time 90 (0.81) | laboratory/island p6 |
| 1000005 | stall 48 (0.65) | stall 48 (0.65) | arrival 80 (0.34) | arrival 80 (0.34); 0 / 2 | arrival 81 (0.34); 0 / 2 | arrival 81 (0.30) | arrival 76 (0.37) | corridor/U p2 |
| 1000006 | arrival 56 (0.54) | arrival 56 (0.54) | stall 62 (1.03) | stall 62 (1.03); 0 / 1 | stall 69 (0.81); 0 / 2 | stall 62 (1.03) | stall 64 (1.03) | home/corridor_room p1 |
| 1000007 | stall 56 (0.57) | stall 56 (0.57) | stall 64 (0.57) | stall 64 (0.57); 1 / 1 | stall 64 (0.57); 1 / 1 | stall 64 (0.57) | stall 61 (0.57) | home/corridor_room p3 |
| 1000008 | arrival 44 (0.65) | arrival 44 (0.65) | arrival 44 (0.65) | arrival 44 (0.65); 0 / 0 | arrival 44 (0.65); 0 / 0 | arrival 44 (0.65) | arrival 44 (0.65) | home/box p6 |
| 1000009 | arrival 68 (-) | arrival 68 (-) | arrival 68 (-) | arrival 68 (-); 0 / 0 | arrival 68 (-); 0 / 0 | arrival 68 (-) | arrival 68 (-) | corridor/U p0 |
| 1000010 | stall 58 (0.66) | stall 58 (0.66) | arrival 44 (0.21) | arrival 44 (0.21); 0 / 1 | stall 54 (0.69); 1 / 1 | arrival 44 (0.21) | arrival 41 (0.22) | home/L p1 |
| 1000011 | stall 53 (0.58) | stall 53 (0.58) | arrival 55 (0.57) | arrival 55 (0.57); 0 / 1 | arrival 58 (0.50); 0 / 1 | arrival 55 (0.57) | arrival 52 (0.53) | corridor/U p2 |
| 1000012 | stall 37 (0.66) | stall 50 (0.66) | stall 50 (0.66) | stall 50 (0.66); 0 / 0 | stall 50 (0.66); 0 / 0 | stall 50 (0.66) | stall 68 (0.49) | corridor/U p5 |
| 1000013 | stall 81 (0.58) | stall 74 (0.58) | stall 60 (0.58) | stall 50 (0.58); 1 / 2 | stall 50 (0.58); 1 / 2 | stall 53 (0.58) | stall 56 (0.58) | corridor/U p4 |
| 1000014 | arrival 57 (0.42) | arrival 56 (0.42) | arrival 56 (0.42) | arrival 56 (0.42); 0 / 0 | arrival 56 (0.42); 0 / 0 | arrival 56 (0.42) | arrival 56 (0.42) | laboratory/box p5 |
| 1000015 | stall 42 (0.54) | stall 42 (0.54) | stall 42 (0.54) | stall 43 (0.54); 1 / 1 | stall 43 (0.54); 1 / 1 | stall 42 (0.54) | stall 45 (0.54) | home/corridor_room p6 |
| 2000000 | arrival 36 (0.64) | arrival 36 (0.64) | arrival 36 (0.64) | arrival 36 (0.64); 0 / 0 | arrival 36 (0.64); 0 / 0 | arrival 36 (0.64) | **person 18 (0.00)** | office/box p6 |
| 2000001 | stall 51 (0.72) | stall 48 (0.72) | arrival 58 (0.61) | arrival 58 (0.61); 0 / 1 | arrival 58 (0.61); 0 / 1 | arrival 58 (0.61) | arrival 55 (0.61) | laboratory/island p1 |
| 2000002 | arrival 72 (0.42) | arrival 72 (0.39) | arrival 72 (0.39) | arrival 72 (0.39); 0 / 0 | arrival 72 (0.39); 0 / 0 | arrival 72 (0.39) | **person 20 (0.00)** | office/U p6 |
| 2000003 | stall 63 (0.52) | stall 54 (0.52) | stall 71 (0.52) | stall 71 (0.52); 1 / 2 | stall 71 (0.49); 1 / 2 | stall 71 (0.52) | stall 78 (0.52) | office/box p6 |
| 2000004 | arrival 45 (0.21) | arrival 45 (0.21) | arrival 45 (0.21) | arrival 45 (0.21); 0 / 0 | arrival 45 (0.21); 0 / 0 | arrival 45 (0.21) | arrival 45 (0.21) | office/corridor_room p1 |
| 2000005 | arrival 55 (1.08) | arrival 55 (1.08) | arrival 55 (1.08) | arrival 55 (1.08); 0 / 0 | arrival 55 (1.08); 0 / 0 | arrival 55 (1.08) | arrival 55 (1.08) | laboratory/box p2 |
| 2000006 | stall 50 (0.53) | stall 47 (0.61) | stall 52 (0.51) | stall 52 (0.51); 1 / 1 | stall 47 (0.61); 1 / 1 | stall 56 (0.26) | stall 47 (0.01) | laboratory/island p2 |
| 2000007 | arrival 33 (1.89) | arrival 33 (1.89) | arrival 33 (1.89) | arrival 33 (1.89); 0 / 0 | arrival 33 (1.89); 0 / 0 | arrival 33 (1.89) | arrival 33 (1.89) | office/box p1 |

**What each part did:**
- **(1)** changed outcomes in only one room. It lost 1000001: the arrival at 48 s became a stall at 73 s.
  - The runs part well before 30 s.
  - By the end the robot has turned round (yaw -2.5 rad against -6.3) beside a person standing on their
    path. In the final run, identical in this room, that person yielded 11 times: a stand-off in the
    open.
  - This is the room-to-room churn of earlier sprints. No change of rule was traced to it.
  - 2000001, the room whose 0.7 s loop motivated the anchor, still stalls under (1) (48 s). Its toggles
    were not probed under (1). In the final run it arrives through (2).
- **(2)** freed four rooms in the run before the fix: 1000005, 1000010 and 1000011 (sealed in 29d) and 2000001 (open). In each, the
  person in the way turned back and the robot went through.
  - It lost 1000004 (a timeout at 90 s; two people turned back and the robot turned in the stall recovery
    in the open) and
    1000006 (a stall at 62 s, the person standing aside in clutter's band).
  - With the committed code (review fix) 1000010 fails again (a stall at 54 s, above), and 1000006 stalls
    at 69 s, open at its end state with its person walking.
- **(3)** changed no outcome (the run before the fix; (1)+(2) was not rerun with the fix).
  - It started one back-off in 6 of 24 rooms before the fix and in 7 with the committed code (1000010
    added), all failures (2000003's was ended by the guard on its first step). The back-offs lasted 0 to 7.5 s (2 m takes 10 s).
  - The stall times moved by a few seconds: 1000002 ended at 32 s against 44 s. Its 2 m back-off and
    return keep the base under the harness's 0.5 m net cut.

### Why backing off does not free rooms

The probe (`sprint29e/why.py`, rerun unchanged on the committed run `out_fix.jsonl`) gives, per failed room:
- the time the teacher's own field was sealed;
- the longest continuous run of the stall recovery;
- the time both held.

Two causes stand out:
- **The stall flag flickers.** In five rooms the two conditions never hold together: 1000000, 1000001,
  1000004, 1000006 and 1000012. The longest recovery runs are 3.0 to 4.1 s in three of them (1000000,
  1000001, 1000012). Mean |v_x| over SLOW_S crosses SLOW_V as the widened sampler creeps, so the recovery
  never runs 5 s there. In 1000004 it runs 13.3 s and in 1000006 5.7 s, but not while the field is
  sealed. Iteration 1 (2.5 s, before the fix) did not change that.
- **The back-off does not end the stand-off.** Where a back-off runs (1000002 7.5 s, 1000010 5.5 s,
  1000013 5.0 s, 1000007 3.0 s, 1000015 1.5 s, 2000006 1.0 s; 2000003's ended on its first step):
  - it ends on the guard, or when the field opens as a person starts walking;
  - the sampler then drives back into the same place, and the stall comes back;
  - the next back-off may start only 20 s later.

## The failures split (committed run, 12 rooms)

The method is sprint 29d's `sealed.py`, run unchanged on `out_fix.jsonl` (the committed code; recomputed in
the quality pass after 29e). The end state's field is rebuilt on the floor plan plus the clutter's exact
shapes. The tests are:
- **sealed:** no way on finite cells;
- **clutter's band:** a way on finite cells, none off all occupancy;
- **open:** a way off all occupancy.

The 29d split was 5 / 4 / 3. The committed run's:
- **Sealed in view: 2.** 1000002 (sealed in 29d) and 1000013 (from 29d's band). Both are corridor/U, and
  both had a back-off.
- **Open only through clutter's band: 6.** 1000000, 1000007, 1000010, 1000015, 2000003 and 2000006.
  Decision 35's, left as is. 1000010 and 1000015 moved here from sealed and 2000006 from open (different
  end states).
- **Open off all occupancy: 4.** 1000001, 1000004, 1000006 and 1000012. The first three are new, lost by
  (1) and (2); 1000012 stays.

The run before the review fix (`out_final.jsonl`, 11 failures) split 2 / 6 / 3. Two rooms differ: 1000010
arrived there (43.9 s) and is a new failure in the band here (a stall at 53.8 s; one back-off, first at
38.5 s, 5.5 s backing); 1000006 was in the band there and is open here (at its end state nobody stands;
its person is walking).

Of 29d's five sealed rooms, two arrive with the committed code (1000005, 1000011), both through a person
turning back; before the fix 1000010 arrived too.

### Traces of the failed rooms (committed run)

Recomputed in the quality pass after 29e on `out_fix.jsonl` with the same scripts (sprint 29d's
`table.py` and `sealed.py`, `sprint29e/why.py` and `flips.py`, and the stored 0.5 s trace rows). Against
the run before the fix the rows of 1000004, 1000006, 1000015, 2000003 and 2000006 changed and 1000010 is
new.

The columns:
- the end state's centres distance and the bearing from the robot's heading to the nearest person;
- that person in the crowd's rule;
- the same person as the teacher reads them, with how many people stand to the teacher in brackets;
- detours, back-offs and turn-backs;
- the way to the sink at the end state;
- the teacher's own field sealed (s), and the longest continuous stall recovery (s);
- the last 10 s: mean |v_x| / |omega|, and the share of the stall recovery;
- yield toggles per person over the episode (`sprint29e/flips.py`).

| Room | Draw | End | Route progress / length (m) | Centres (m) | Bearing (deg) | Person (crowd) | Person to the teacher | Detours / back-offs (s backing) / turn-backs | Way to the sink | Field sealed / longest recovery (s) | Last 10 s: \|v_x\| / \|omega\|; recovery | Yield toggles per person |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train 1000002 | corridor/U c11 p6 | stall 32 s | 1.8 / 16.7 | 1.74 | 125 | walking | standing (4) | 0 / 1 (7.5) / 3 | sealed | 28.3 / 7.7 | 0.15 / 0.13; 55% | 0, 2, 0, 4, 0, 2 |
| train 1000013 | corridor/U c10 p4 | stall 50 s | 5.0 / 11.4 | 2.15 | -19 | standing on path | standing (2) | 0 / 1 (5.0) / 2 | sealed | 31.2 / 7.6 | 0.15 / 0.09; 75% | 2, 0, 2, 0 |
| train 1000000 | corridor/L c10 p2 | stall 47 s | 6.0 / 19.6 | 2.30 | 6 | standing on path (turned back) | standing (1) | 0 / 0 / 1 | clutter's band | 30.2 / 3.0 | 0.09 / 0.26; 60% | 2, 0 |
| train 1000007 | home/corridor_room c20 p3 | stall 64 s | 8.4 / 14.9 | 1.80 | 48 | standing on path | standing (2) | 1 / 1 (3.0) / 1 | clutter's band | 42.0 / 8.6 | 0.08 / 0.35; 85% | 8, 2, 4 |
| train 1000010 | home/L c15 p1 | stall 54 s | 9.9 / 12.3 | 2.11 | 135 | standing, 0.40 m aside | standing (1) | 0 / 1 (5.5) / 1 | clutter's band | 21.7 / 8.5 | 0.06 / 0.33; 10% | 5 |
| train 1000015 | home/corridor_room c25 p6 | stall 43 s | 5.1 / 10.8 | 1.96 | -87 | walking | standing (2) | 1 / 1 (1.5) / 1 | clutter's band | 23.8 / 13.5 | 0.19 / 0.70; 100% | 0, 6, 0, 2, 0, 2 |
| eval 2000006 | laboratory/island c19 p2 | stall 47 s | 2.9 / 15.7 | 2.17 | -33 | standing on path | standing (1) | 0 / 1 (1.0) / 1 | clutter's band | 12.7 / 5.7 | 0.13 / 0.37; 65% | 2, 2 |
| eval 2000003 | office/box c26 p6 | stall 71 s | 8.6 / 11.4 | 2.04 | -152 | standing, 0.40 m aside | standing (3) | 1 / 1 (0.0) / 2 | clutter's band | 8.3 / 12.3 | 0.18 / 0.53; 65% | 0, 4, 7, 2, 0, 8 |
| train 1000001 | laboratory/island c29 p4 | stall 73 s | 6.9 / 13.1 | 1.55 | 74 | standing on path | standing (1) | 3 / 0 / 0 | open | 0.0 / 4.1 | 0.13 / 0.19; 80% | 11, 0, 0, 0 |
| train 1000004 | laboratory/island c21 p6 | time 90 s | 9.6 / 17.8 | 1.85 | 120 | standing on path | standing (1) | 3 / 0 / 2 | open | 14.7 / 13.3 (never together) | 0.10 / 0.52; 100% | 0, 8, 0, 4, 0, 0 |
| train 1000006 | home/corridor_room c21 p1 | stall 69 s | 10.8 / 14.7 | 2.15 | 138 | walking | moving (0 standing) | 0 / 0 / 2 | open | 9.2 / 5.7 (never together) | 0.11 / 0.43; 55% | 4 |
| train 1000012 | corridor/U c17 p5 | stall 50 s | 3.6 / 20.6 | 1.56 | -150 | detouring | moving (2 standing) | 2 / 0 / 0 | open | 18.1 / 3.2 | 0.16 / 0.44; 0% | 10, 6, 0, 0, 0 |

**Reading the traces:**
- **The robot stands about 1.6 to 2.3 m from the person.** In every failed room it ends there, the person
  mostly standing to the teacher, and it turns slowly in the stall recovery.
- **The people's loops are gone.** The most toggles is 11, for one person in 1000001; 2000001's 73 are
  gone and that room arrives.
- **The two sealed rooms are corridor/U with several standing people.**
  - They back off (5 to 7.5 s), but the field does not open within 2 m.
  - In 1000002 three people turn back, and the room is cut at 32 s on net displacement.
- **The clutter band (six rooms) remains the largest group.** The robot sees a way that only a narrower
  body could take, and stands before it.

## Stale under this change (left in place, untouched)

- **Every stored label directory and open-loop pilot.** `labels.PARAMS` changes (the new prefix
  `b410a5331f6a5881`). They were already stale after sprints 29b and 29d.
- **The two-room smoke batch and its ego re-render.** These are `data/derived/twin_batches/20261013T111719Z`
  and `20261013T115701Z`. The people's rule and the teacher both changed.
- **Every rehearsal output before this sprint.** These are the scratchpad `sprint28*` to `sprint29d` and
  `trace29` outputs.
- **The registration note draft's teacher row.** It is in `docs/decisions/registration-note-draft.md`,
  which is not this sprint's file. It needed the back-off, the turn-back, the new hash and this rehearsal
  row; the quality pass after 29e brought its status, rows, caveat 11 and sources to decisions 34 and 35.

## Deliberately left alone

- **The clutter band (decision 35).** Six of the twelve failures are there (committed run; six of eleven
  before the fix); nothing was widened.
- **The teacher's costs, STAND_M, the sampler and the stall recovery's own rule** (STALL_S, SLOW_S,
  WIDEN, V_REV).
  - The flickering recovery flag is a finding, not a change.
  - BACK_AFTER_S counts a continuous run, as the brief reads ("has run for back_after_s"). A cumulative
    count would be a different rule.
- **Every people value but the two new ones.** d_m, the half-angle, the hysteresis, stop_s, wait_s,
  side_m and pass_m are unchanged.
- **The committed values.** turn_s and back_after_s stay at the briefed [design] values, since neither
  iteration gained a room.
- **docs/status/\*, the decisions file and the registration note draft.**

## Open questions for the PI

1. **The bar.** The bar is not met: 12 of 24 arrivals (50%) with the review fix (13 before it), no
   contact, p5 0.63 / 0.68 m.
   - With the committed code, of the 12 failures, 6 are clutter's band (decision 35's question, now the
     largest group), 2 are sealed in view and 4 are open. Before the fix, of 11: 6 / 2 / 3.
2. **Backing off as built frees no room.** The teacher's back-off ran in 6 rooms before the review fix and
   changed no outcome; with the committed code it runs in 7, all failures.
   - The stall recovery rarely runs 5 s without a break, because its "slow" test flickers.
   - When a back-off runs, the sampler drives back into the same stand-off once it ends.
   - Two candidates, both new rules and not tried:
     - count the recovery over the stall window rather than continuously;
     - after a back-off, hold the robot back (wait) until the person has walked on, rather than resume at
       once.
3. **The two guards are additions to the brief.**
   - A back-off stops when its held command would hit occupancy or a person: two static contacts without
     it.
   - A person turning back keeps pass_m from the robot on every step: two person contacts without it, at
     turn_s 3.0.
   - Both reuse existing tests: the sampler's hard tests, and the step-back test of sprint 29d.
4. **The person turning back** freed three of 29d's sealed rooms and one open one before the review fix
   (two sealed ones, 1000005 and 1000011, with the committed code), and lost two rooms to churn (1000004,
   1000006).
   - Shortening turn_s to 3.0 s made it worse: two person contacts before the walk-back guard, and two
     eval rooms lost.
5. **The reset of the yield's state now waits for full walking speed** (stop_s, 0.5 s, after the step back
   onto the path). For a person aside, that is the same rule read as "walking at speed".
