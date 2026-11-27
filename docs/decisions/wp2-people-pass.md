# WP2: people walk round the robot, the teacher passes a standing person, step 0 of the label (2026-10-13, sprint 28d)

Status: **a smoke, not a result.** Nothing here is registered, and every number stays a smoke until the
registration note is filed. The new people value (people.yield.pass_m) and the teacher's two new constants
(PASS_M, V_STILL) are [design] proposals for the PI. The work was CPU only. **Not run in Isaac:** the
t1_batch change (people_vel kept in float64) has been linted and unit-tested through labels, never executed
in a batch.

Why: sprint 28c (docs/decisions/wp2-people-yield.md) left a person-robot deadlock. With wait_s 3 s every
person contact was a person walking on into a robot that holds its social distance. With wait_s 90 s nobody
collided, but person and robot stood 1.57 m apart (R_BODY + R_PERSON + SOCIAL) until the stall cut: train
0 of 16. This sprint breaks it from both sides, as people and local planners do, and fixes the step-0 label
contract (sprint 28c's open question 5).

## What changed

| Path | Lines (before, after) | What |
|---|---|---|
| `sim/scenes/people.py` | 207, 279 | `Yield` gains `pass_m` and `axis_gap_m`; `Crowd.detour` and `Crowd.walk` (the detour, below) replace "walk on after wait_s"; `_densify` (since folded into `sim/scenes/route.path`, which takes a step); the rule in the module docstring |
| `sim/scenes/t1.py` | 428, 429 | `crowd` passes people.axis_gap_m into the rule |
| `experiments/E3_closedloop/t1_scenes.yaml` | 63, 64 | `people.yield.pass_m: 0.5` with its comment; wait_s's and axis_gap_m's comments say what they now govern |
| `flybrain/teacher/mppi.py` | 166, 170 | `PASS_M, V_STILL = 0.5, 0.1`; the social term takes a per-person wanted clearance |
| `flybrain/teacher/labels.py` | 123, 127 | `PARAMS` gains pass_m and v_still (the label hash changes); `label` reads the recorded `people_vel` when the stream has it |
| `sim/tasks/t1_batch.py` | 855, 855 | `people_vel` written in float64 (it was cast to float32), docstring |
| `sim/tests/test_people_yield.py` | 99, 168 | the rule's two new values; "walks on after wait_s" replaced by three detour tests; the step-0 label test |
| `tests/unit/test_teacher_field.py` | 113, 138 | one test: standing against walking person in the cost |

## The rules

**(1) People walk round the robot (people.Crowd).** The sprint 28c rule is unchanged up to wait_s: yield in
the cone, stop over stop_s, step side_m aside if the side is free, resume when the robot has left the cone.
A person who has stood wait_s no longer walks on along their path. Instead they walk round the robot
(`Crowd.detour`), at walking speed, along three straight legs in the frame of their heading:

1. from where they stand to a point c = pass_m + 0.25 m (capsule radius) beside the robot outline's
   extreme on that side, c short of its near end;
2. along the outline to c beyond its far end;
3. back onto their own path, at the point |offset| further along it (a 45 degree rejoin), then on along
   the path at walking speed. The walk clock jumps to that point's time.

The side away from the robot's centre is tried first (the right on a tie), then the other. A side is free
when every point of the legs (sampled every 5 cm or less) keeps:
- wall_clear_m (0.35 m) from the floor plan and clutter;
- axis_gap_m (0.7 m) from the other people where they stand now;
- pass_m from the robot's outline where it stands now (or the clearance the person has now, if that is
  less).

With no free side the person keeps standing and tries again at every step. A detouring person does not
yield. When the robot moves during a detour, the legs are not replanned. The rule is deterministic given the
room and the robot's poses (tested). `people_pose` and `people_vel` record the positions and velocities the
teacher read, as before.

**(2) The teacher passes a standing person (mppi.cost).** The constant-velocity discs stay. The clearance
wanted beyond a person's disc (and beyond R_BODY) is SOCIAL (0.8 m) for a person at V_STILL (0.1 m/s) or
faster, and PASS_M (0.5 m, the bar's human clearance) for a slower one. The penalty is the largest
shortfall over the people, which for a crowd of walkers equals the old min-distance term. The hard
clearance (W_HIT on entering a disc of R_PERSON) is unchanged. The near-person turning term (W_SPIN) keeps
SOCIAL as its reach: unchanged.

**(3) Step 0 of the label (labels.label).** When the stream has `people_vel` (T1 batches), the labeller
uses the recorded positions and velocities, which are what the driving teacher read, step 0 included
(there the velocity is from the position one period before the episode). Otherwise it uses backward
differences as before. `t1_batch` now writes `people_vel` in float64, so the label reproduces the driven
command bit for bit. This is tested on a synthetic episode where the person starts with the robot in their
cone: with the stream, y equals the driven y at every step; without it, step 0 differs.

## Acceptance: the rehearsal harness

The harness is a copy of sprint 28c's, in the session scratchpad at sprint28d/harness.py. Its rooms cache is
a copy of sprint 28c's "corr" rooms, so the draws are the same: 16 training seeds 1,000,000 to 1,000,015 and
8 evaluation seeds 2,000,000 to 2,000,007. Everything else is as before: corridor rule on, clean episodes,
90 s, the stall cut (under 0.5 m of route progress in 30 s counts as a timeout), model scans, bumper
clearances, and the same summary script. The "(1) alone" run uses teacher pass_m 0.8 (= SOCIAL), which is
sprint 28c's teacher exactly. The four runs took 1,472 s of wall time on 6 workers (about 25 minutes, about
2.5 core-hours).

| Run | Split | Success | Contacts static / person | Timeouts (stalled) | p5 people clearance | Min people clearance | Path over reference (successes) | Wall s per episode |
|---|---|---|---|---|---|---|---|---|
| Sprint 28c (1)+(2): yield + corridor, wait_s 3 | train 16 | 4 of 16 | 0 / 9 | 3 (2) | 0.54 m | 0.00 m | 1.11 | 56 |
| Sprint 28c (1)+(2): yield + corridor, wait_s 3 | eval 8 | 6 of 8 | 0 / 1 | 1 (1) | 0.73 m | 0.00 m | 1.23 | 94 |
| Sprint 28c iteration 1: wait_s 90 | train 16 | 0 of 16 | 0 / 0 | 16 (16) | 0.82 m | 0.30 m | n/a | 64 |
| Sprint 28c iteration 1: wait_s 90 | eval 8 | 3 of 8 | 0 / 0 | 5 (5) | 0.83 m | 0.77 m | 1.04 | 65 |
| (1) people detour | train 16 | 1 of 16 | 0 / 0 | 15 (15) | 0.82 m | 0.30 m | 1.20 | 67 |
| (1) people detour | eval 8 | 3 of 8 | 0 / 0 | 5 (5) | 0.83 m | 0.77 m | 1.02 | 64 |
| (1)+(2) detour + teacher passes | train 16 | 2 of 16 | 0 / 0 | 14 (13) | 0.55 m | 0.18 m | 1.06 | 85 |
| (1)+(2) detour + teacher passes | eval 8 | 4 of 8 | 0 / 0 | 4 (4) | 0.53 m | 0.24 m | 1.09 | 90 |
| iteration 1: pass_m 0.25, people and teacher | train 16 | 8 of 16 | 0 / 0 | 8 (7) | 0.29 m | 0.02 m | 1.12 | 84 |
| iteration 1: pass_m 0.25, people and teacher | eval 8 | 4 of 8 | 0 / 0 | 4 (4) | 0.31 m | 0.03 m | 1.04 | 80 |
| iteration 2: people pass_m 0.25, teacher 0.5 | train 16 | 4 of 16 | 0 / 0 | 12 (10) | 0.54 m | 0.18 m | 1.14 | 89 |
| iteration 2: people pass_m 0.25, teacher 0.5 | eval 8 | 4 of 8 | 0 / 0 | 4 (4) | 0.50 m | 0.20 m | 1.02 | 91 |

**The bar (success at least 95%, no collision, p5 at least 0.5 m) is not met by any setting.** Two
iterations were run (pass_m only; wait_s and v_still were not varied, see below), then the work stopped as
briefed.

What the runs show:

- **No person contact in any run.** The detour removes the wait_s contacts: sprint 28c's 10 person
  contacts at wait_s 3 become 0. No static contact either.
- **(1) alone behaves like sprint 28c's wait_s 90.** People rarely find a free side: there were 2 detours
  in 24 rooms. The teacher holds them at about 1.57 m between centres. At the end state of (1)'s failed
  rooms, 23 people are standing; for 18 of them both sides' legs come within wall_clear_m of a wall or
  clutter, and for the other 5 one side does (the other fails on the robot or another person). The detour
  needs about pass_m + 0.25 + 0.35 = 1.1 m beside the outline. A robot standing in a 1.8 to 3.0 m corridor
  does not leave that.
- **(2) moves the stand-off to 1.28 m, not past it.** With the teacher allowed PASS_M from a standing
  person, it closes to R_BODY + R_PERSON + PASS_M = 1.28 m between centres (1.21 to 1.35 m in the failed
  rooms) and stops there. It needs the same lateral room the person lacks to pass a person standing in a
  corridor. p5 drops from 0.82 to 0.55 m; the minimum is 0.18 m (close passes; the social term is soft).
  Detours rise from 2 to 9, but successes only move to 2 + 4.
- **pass_m 0.25 on both sides (iteration 1)** doubles the training successes (8 of 16) and lifts detours
  to 15. It fails the bar's clearance by construction: p5 is 0.29 m.
- **People at 0.25 m with the teacher at 0.5 m (iteration 2)** keeps p5 at the bar (0.54 / 0.50 m) but
  succeeds in 4 + 4, with 19 detours. In most rooms the teacher's stand-off at 1.28 m still leaves the
  person no room.
- **What remains is a passage too narrow for a robot and a person to pass each other at the bar's
  clearance.** Neither side backs off. The teacher's stall recovery reverses at most 0.2 m/s for a while,
  but never far enough to leave the person's 1.5 m cone or to free a passing place.

### Traces of the failed rooms, (1)+(2)

End state: the distance between centres and the bearing from the robot's heading to the nearest person,
that person's state, and the number of detours in the episode.

| Room | Draw | End | Route progress / length (m) | Centres (m) | Bearing (deg) | Person | Detours |
|---|---|---|---|---|---|---|---|
| train 1000005 | corridor/U c16 p3 | stall 35 s | 1.9 / 21.2 | 1.33 | 28 | standing on path | 0 |
| train 1000000 | corridor/L c10 p2 | stall 44 s | 4.9 / 19.6 | 1.28 | 24 | standing, 0.40 m aside | 0 |
| train 1000002 | corridor/U c11 p6 | stall 36 s | 2.3 / 16.7 | 1.29 | -36 | standing, 0.40 m aside | 0 |
| train 1000001 | laboratory/island c29 p4 | stall 49 s | 6.8 / 13.1 | 1.26 | 77 | standing, 0.40 m aside | 0 |
| train 1000009 | corridor/U c13 p3 | stall 33 s | 1.4 / 24.3 | 1.25 | 67 | standing on path | 0 |
| train 1000007 | home/L c18 p3 | stall 48 s | 6.0 / 15.9 | 1.31 | -14 | standing on path | 1 |
| train 1000010 | home/L c15 p4 | stall 36 s | 2.0 / 12.3 | 1.28 | -36 | standing, 0.40 m aside | 0 |
| train 1000004 | laboratory/island c21 p6 | stall 80 s | 8.4 / 17.8 | 1.28 | 24 | standing, 0.40 m aside | 0 |
| train 1000012 | corridor/U c17 p5 | stall 34 s | 1.2 / 20.6 | 1.35 | 5 | standing, 0.40 m aside | 0 |
| train 1000013 | corridor/U c10 p4 | stall 45 s | 4.3 / 11.4 | 1.26 | 50 | standing, 0.40 m aside | 0 |
| train 1000014 | laboratory/box c26 p5 | stall 36 s | 2.4 / 11.7 | 1.33 | 152 | standing on path | 0 |
| train 1000015 | home/corridor_room c25 p5 | stall 40 s | 3.3 / 10.8 | 1.30 | -8 | standing, 0.40 m aside | 1 |
| train 1000011 | corridor/U c19 p4 | stall 73 s | 10.4 / 16.7 | 1.28 | -18 | standing, 0.40 m aside | 1 |
| train 1000008 | home/box c16 p6 | time 90 s | 9.0 / 14.3 | 1.84 | 55 | standing, 0.40 m aside | 1 |
| eval 2000000 | office/box c14 p6 | stall 40 s | 3.4 / 11.4 | 1.21 | 178 | standing on path | 0 |
| eval 2000004 | office/corridor_room c30 p1 | stall 39 s | 2.9 / 16.1 | 1.28 | 45 | standing, 0.40 m aside | 0 |
| eval 2000006 | laboratory/island c19 p2 | stall 47 s | 6.3 / 15.7 | 1.29 | 60 | standing on path | 0 |
| eval 2000003 | office/box c26 p6 | stall 70 s | 8.1 / 11.4 | 1.26 | -28 | standing, 0.40 m aside | 0 |

In every failed room the robot is stopped by a standing person 1.21 to 1.35 m away. The exception is
1000008 (1.84 m), where at the end two people stand, one only just stopped. In the last 10 s the robot moved
0.4 m net or less, with the teacher's stall flag set 71 to 100% of the time. Iteration 2's failures have the same form: 1.22 to 1.35 m, standing people, stall or time.

Per room (end, s):

| Seed | 28c (1)+(2) | (1) | (1)+(2) | it1 | it2 |
|---|---|---|---|---|---|
| 1000000 | person 19 | stall 42 | stall 44 | stall 45 | stall 44 |
| 1000001 | arrival 41 | arrival 58 | stall 49 | arrival 51 | arrival 45 |
| 1000002 | person 20 | stall 35 | stall 36 | stall 37 | stall 36 |
| 1000003 | arrival 55 | stall 57 | arrival 53 | arrival 54 | arrival 54 |
| 1000004 | time 90 | stall 45 | stall 80 | arrival 79 | time 90 |
| 1000005 | person 26 | stall 33 | stall 35 | stall 36 | stall 35 |
| 1000006 | arrival 48 | stall 57 | arrival 57 | arrival 41 | arrival 48 |
| 1000007 | arrival 80 | stall 34 | stall 48 | stall 59 | stall 48 |
| 1000008 | person 26 | stall 43 | time 90 | arrival 52 | arrival 66 |
| 1000009 | person 20 | stall 32 | stall 33 | time 90 | time 90 |
| 1000010 | person 10 | stall 34 | stall 36 | stall 37 | stall 36 |
| 1000011 | person 18 | stall 30 | stall 73 | arrival 64 | stall 73 |
| 1000012 | person 7 | stall 31 | stall 34 | stall 34 | stall 34 |
| 1000013 | stall 34 | stall 34 | stall 45 | arrival 34 | stall 45 |
| 1000014 | stall 36 | stall 36 | stall 36 | arrival 37 | stall 36 |
| 1000015 | person 18 | stall 40 | stall 40 | stall 43 | stall 41 |
| 2000000 | arrival 68 | stall 38 | stall 40 | stall 40 | stall 39 |
| 2000001 | arrival 34 | arrival 34 | arrival 34 | arrival 34 | arrival 34 |
| 2000002 | stall 48 | stall 31 | arrival 90 | stall 46 | stall 86 |
| 2000003 | arrival 83 | stall 32 | stall 70 | stall 59 | stall 70 |
| 2000004 | arrival 49 | stall 36 | stall 39 | arrival 47 | arrival 48 |
| 2000005 | arrival 58 | arrival 58 | arrival 57 | arrival 69 | arrival 58 |
| 2000006 | person 63 | stall 45 | stall 47 | stall 48 | stall 47 |
| 2000007 | arrival 33 | arrival 33 | arrival 33 | arrival 33 | arrival 33 |

## Proposed values for the PI (all [design], none registered)

| Value | Proposal | Note |
|---|---|---|
| people.yield.pass_m | 0.5 m | the bar's human clearance; 0.25 m gives more detours but its own p5 fails the bar |
| people.yield.wait_s | 3.0 s | now the stand before a detour; not varied this sprint (no detour is blocked by time) |
| mppi.PASS_M | 0.5 m | wanted clearance from a standing person; 0.25 m doubles training successes but p5 falls to 0.29 m |
| mppi.V_STILL | 0.1 m/s | below it a person counts as standing; a yielding person's speed is exactly 0, so the value is not critical here |

t1_scenes.yaml and mppi.py keep these values: the iterations found no setting that meets the bar. wait_s
and v_still were not iterated. The stalls are spatial (no free side at the time of the check), not a
question of timing or of the speed threshold, so neither iteration budget was spent on them.

## Unit tests

- `sim/tests/test_people_yield.py` (9 tests, was 6):
  - **detour:** a person stopped by a robot dead ahead stands wait_s (including the 0.4 s step aside), walks
    round it on the right at exactly HY + pass_m + 0.25 m off their path, keeps pass_m from the outline and
    wall_clear_m from the walls, and is back on their path beyond it, walking on; identical on a rerun;
  - **free side:** with the right wall 0.9 m away they step aside right, then detour on the left; in a
    0.6 m corridor they stand for good;
  - **axis gap:** with another person standing on the right beside the robot they detour on the left;
  - the step-0 label test (below), and the earlier tests, updated for the two new rule values.
- `tests/unit/test_teacher_field.py`, one new test: a rollout passing a person 0.65 m beyond the body and
  the person's disc costs nothing extra when the person stands (also at 0.09 m/s, under V_STILL). When the
  person walks alongside, it costs exactly W_SOCIAL (SOCIAL - 0.65)^2. A standing person on the line still
  costs at least W_HIT.
- **Step 0:** a 6-step synthetic episode in which the person starts with the robot in their cone, driven by
  `drive.Driver`, recorded as t1_batch records it. `labels.label` reproduces every driven y exactly; without
  `people_vel`, y at step 0 differs.
- Results: test_people_yield.py, test_teacher_field.py, test_teacher_drive.py and test_teacher.py, 35
  passed. The full suite (tests/unit, invariance, golden, benchmark, sim/tests) under polite_run: **845
  passed, 7 skipped** (CUDA), in 4 min 37 s. ruff check and format are clean on the touched files.

## Deliberately left alone

- The draw-time people checks, `--still`, the scripted `PEOPLE` and the other runners (t1_episode.py,
  closed_loop.py, rl_env.py): unchanged, as in sprint 28c.
- W_SPIN's reach stays SOCIAL. The brief shrinks the social radius only. Shrinking this reach too would also
  change sprint 28b's tested stop-rather-than-spin behaviour in front of a standing person.
- The teacher's stall recovery (WIDEN, V_REV, STALL_S): backing off far enough to free a passing place is a
  behaviour change, not one of the three values the brief allowed.
- Detour replanning while the robot moves, and people yielding to each other (sprint 28c open question 3).
- The stored label and pilot directories under data/, and the earlier batches: smokes, untouched. The label
  hash changes with PARAMS, so they will not be reused.
- docs/status/* and the other sprints' records.

## Open questions for the PI

1. **Narrow-passage passing.** In 18 of 22 stand-offs under (1)+(2), there is no room beside the robot
   for a person at pass_m, and the robot equally cannot pass the person. The bar's 0.5 m plus the 0.35 m
   wall margin does not fit a robot and a person abreast in a 1.8 to 3.0 m corridor with clutter. Options:
   - **(a)** One side backs off to a passing place. Either the person turns back along their path to where
     a side is free, or the teacher reverses out of the person's cone when stalled near a standing person.
     Each is a rule or teacher behaviour change.
   - **(b)** People's paths are drawn so that they do not share the route's narrow sections head-on (a
     scene-distribution change).
   - **(c)** The bar's clearance applies only where the passage allows it, or people pass at 0.25 m (the
     draw-time robot_clear_m). Iteration 1 shows the price: p5 0.29 m.
2. **pass_m and PASS_M at the bar's 0.5 m:** confirm, and confirm that a standing person (V_STILL 0.1 m/s)
   may be passed at the bar's clearance rather than SOCIAL.
3. **The step-0 label contract:** labels now read the recorded people_vel, step 0 included, and t1_batch
   records it in float64. Episodes without the stream still use backward differences (step 0 copies step
   1's). Is this the contract the teacher owner wants?
4. **Detour checks against a moving robot.** The legs are checked against the robot's pose at the start of
   the detour only. No contact arose in 96 episodes, but a robot that drives into a detour is not prevented.
   The same holds for the other people: they are checked where they stand at the start of the detour, and
   the legs are not rechecked, so a person walking across a planned leg can pass through a detouring one.
