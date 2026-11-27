# WP2: T1 people that yield to the robot, and a passable corridor along the route (2026-10-13, sprint 28c)

Status: **a smoke, not a result.** Nothing here is registered, and every number stays a smoke until the
registration note is filed. The scene values are [design] proposals for the PI. They live in
experiments/E3_closedloop/t1_scenes.yaml, with one comment per value. The work was CPU only. **Not run in
Isaac:** the GPU is in use, so the t1_batch changes have been linted but never executed. The teacher
(flybrain/teacher/*) is unchanged. It still reads only the people's current positions and velocities.

Why: after sprint 28b (docs/decisions/wp2-teacher-clutter.md) the teacher reached 14 of 16 clutter-only rooms
but only 4 of 16 rooms with people. In 10 of the 13 person contacts, a person who never reacts walks into a
robot that is standing, turning away or retreating. The island stalls came from clutter that closed the
route's own side of the island.

## What changed

| Path | Lines (before, after) | What |
|---|---|---|
| `sim/scenes/people.py` | 104, 207 | `Yield` (the rule's values) and `Crowd` (a room's people under the rule, stepped dt at a time against the robot's pose); the rule in the module docstring. `pose`, `PEOPLE` and the scripted people are unchanged |
| `sim/scenes/t1.py` | 406, 428 | `crowd(room, dt)` (the yaml values into a `Crowd`), `static_plan` and `Room.static()` (floor plan plus clutter as one FloorPlan, which `draw` now uses too), `Room.scan_shapes(people)` (takes the people's positions instead of a time); `place_clutter` keeps the path corridor (below) |
| `experiments/E3_closedloop/t1_scenes.yaml` | 53, 63 | `people.yield` (five values) and `clutter.path_clear_m`, each [design] with its comment |
| `sim/tasks/t1_batch.py` | 836, 855 | the people are each environment's `t1.crowd`, stepped once per control step against the observed base pose and placed for the next observation; `streams.npz` records `people_pose` (x, y, heading, float64) and `people_vel` as the teacher read them; the scan-model check uses the recorded positions; the manifest's parameters gain `people_yield`; `write_people` takes poses |
| `sim/tests/test_people_yield.py` | new, 99 | 6 tests (below) |
| `sim/tests/test_t1_scenes.py` | 124, 131 | one test for the corridor rule; the local `static` helper replaced by `Room.static()` |

`labels.people_states` reads the x and y of `people_pose` (shape (T, N, >= 2), x and y first) and takes
backward differences over `t`. Under the yield rule the recorded `people_pose` holds the positions the
teacher saw at each step, so labels, the open-loop pilot (`scripts/run_openloop_pilot.py`) and the plots
see the people where they actually were. `people_pose` is kept in float64: for k >= 1 its backward
differences then equal the velocities the teacher read to round-off (tested), and labels reproduce the
driven y to about 1e-11 rad/s. In float32 (as first written, and before this sprint) they differ by up to
2.3e-5 m/s, and the label drifts from the driven y by up to 0.066 rad/s (train 1000003). Step 0 does not
reproduce in general: labels copy step 1's velocity, while the teacher read the step from `pose(-dt)`. The
two differ when a person is in the yield cone at the start pose (already slowing at step 1), and when a
person starts at a dwell-to-walk turn of their scripted walk. Such episodes are excluded from any
label-reproduction claim (open question 5). The `--ego` re-render still hides the
people, so it needs no people stream. `--still` still walks the scripted paths without the rule (it
measures render noise with the robot parked).

## The rule (people.Crowd)

A person walks their polyline at their own speed, on a walk clock of their own (`pose(p, clock)`). The rule
is checked once per control step (20 ms) against the robot's pose at that step:

1. **Yield.** Any point of the bumper outline (its perimeter, sampled every 4.5 cm or less) lies within
   d_m of the person's axis and within half_angle_deg of their heading. The person then slows to a stop
   over stop_s: the clock's rate falls linearly to 0.
2. **Step aside, once stopped.** The person moves by side_m, at their walking speed, perpendicular to their
   heading and away from the robot's centre (to the right on a tie). They do this only if every point of
   the step from their path keeps people.wall_clear_m (0.35 m) from the floor plan and the clutter.
   Otherwise they stand on the path.
3. **Resume** when the robot has left the cone, or after standing wait_s. After wait_s they walk on and do
   not yield again until the robot has left the cone. A resuming person first returns to their path at
   walking speed, then walks on and regains their speed over stop_s. A walking person is therefore always
   on their checked path.

People do not yield to each other. The rule is deterministic given the room and the robot's poses (tested).
The draw-time clearance rules and their tests are unchanged: paths against walls, clutter and each other
on the scripted walk, and the robot at the start and goal poses.

## The corridor rule (t1.place_clutter)

Every clutter item's circumscribed circle keeps R_ROBOT (0.48 m, the footprint's circumscribed radius) plus
path_clear_m (0.1 m) from the planner path's centreline. The path is densified to 2 cm for this check.
Near-path items are drawn in a band near_path_m (1.0 m) wide just beyond that corridor, at radius
r + 0.58 + 1.0 sqrt(u) from a random path point. This is the form of the teacher sweep's variant. The
route's own side of an island therefore stays at least 1.16 m clear.

**Room draws change under this rule.** Clutter is drawn differently, and when a room cannot place its
clutter the floor plan is redrawn. For example, eval seed 2000000 is now office/box (it was office/U). The
T1 rooms of today's two-room smoke (batch 20261013T111719Z and its ego re-render 20261013T115701Z) were
drawn without the rule. Redrawn from their seeds today they come out different, so `--ego` on those
episodes now fails its `ego_room_matches_source` check. Those directories are left in place, untouched,
as stale smokes.

## Acceptance: the rehearsal harness

The harness is a copy of sprint 28b's, in the session scratchpad at sprint28c/harness.py. Its people are
`t1.crowd(room, 0.02)`, stepped against the robot's pose at each step, which is the code path t1_batch
uses. Everything else is unchanged: the stall cut (under 0.5 m of route progress in 30 s counts as a
timeout), model scans, bumper clearances, 90 s, clean episodes. The rooms are the 16 training seeds
(1,000,000 to 1,000,015) and the 8 evaluation seeds (2,000,000 to 2,000,007). The (1)-only rooms are
identical to sprint 28b's (record compared, 24 of 24). The (1)+(2) rooms were drawn fresh. All rows use
the same summary script on clean episodes. p5 and the minimum are taken over every step's bumper-to-capsule
clearance below 5 m. The board's sprint 28b row says 0.40 m for training p5; this script gives 0.34 m on
the same file.

| Run | Split | Success | Contacts static / person | Timeouts (stalled) | p5 people clearance | Min people clearance | Path over reference (successes) | Wall s per episode |
|---|---|---|---|---|---|---|---|---|
| Sprint 28b final (people never react) | train 16 | 4 of 16 | 0 / 9 | 3 (3) | 0.34 m | 0.00 m | 1.19 | 55 |
| Sprint 28b final | eval 8 | 1 of 8 | 0 / 4 | 3 (3) | 0.70 m | 0.00 m | 1.15 | 51 |
| (1) yield, briefed values | train 16 | 4 of 16 | 0 / 7 | 5 (4) | 0.58 m | 0.00 m | 1.21 | 73 |
| (1) yield, briefed values | eval 8 | 2 of 8 | 0 / 3 | 3 (3) | 0.78 m | 0.00 m | 1.35 | 56 |
| (1) + (2) corridor | train 16 | 4 of 16 | 0 / 9 | 3 (2) | 0.54 m | 0.00 m | 1.11 | 56 |
| (1) + (2) corridor | eval 8 | **6 of 8** | 0 / 1 | 1 (1) | 0.73 m | 0.00 m | 1.23 | 94 |
| iteration 1: wait_s 90 | train 16 | 0 of 16 | 0 / 0 | 16 (16) | 0.82 m | 0.30 m | n/a | 64 |
| iteration 1: wait_s 90 | eval 8 | 3 of 8 | 0 / 0 | 5 (5) | 0.83 m | 0.77 m | 1.04 | 65 |
| iteration 2: wait_s 90, side_m 0.8 | train 16 | 0 of 16 | 0 / 0 | 16 (16) | 0.83 m | 0.42 m | n/a | 64 |
| iteration 2: wait_s 90, side_m 0.8 | eval 8 | 3 of 8 | 0 / 0 | 5 (5) | 0.84 m | 0.74 m | 1.04 | 69 |
| Sprint 28b, clutter and no people (board) | train 16 | 14 of 16 | 0 / 0 | 2 (2) | n/a | n/a | 1.14 | 59 |

**The bar (success at least 95%, no collision, p5 at least 0.5 m) is not met by any setting.** The
iterations ran in about 12 minutes of wall time on 6 cores; the four runs together took about 22 minutes.

What the runs show:

- **The corridor rule works on its own target.** Under (1)+(2), island rooms 1000001 and 2000001 arrive.
  1000004 now times out at 9.6 of 17.8 m of route instead of stalling at 1.8 m, and 2000006 reaches 9.1 of
  15.7 m before a person contact. No static contact appears in any run.
- **Every person contact with the briefed values comes from wait_s.** That is 10 of 10 under (1) and 10 of
  10 under (1)+(2). The teacher keeps its social distance and stands or turns in place near a person. The
  person stops, waits 3 s, walks on and closes on the robot at 0.4 to 1.1 m/s (traces below).
- **Without the timeout the two deadlock.** With wait_s 90, the teacher holds the person at about 1.57 m
  between centres: R_BODY + R_PERSON + SOCIAL, its zero-cost social distance. That leaves the outline about
  1.1 m from the person, inside their 1.5 m cone, so the person stands for good. The teacher's stall
  recovery (wider sampling, reversing) never takes it out of the cone or past the person. People who had
  stepped 0.4 m or 0.8 m aside did not change this. A stepped-aside person beside the route still holds
  the robot at 1.57 m. There are no contacts and p5 is 0.82 m, but 37 of 48 episodes stalled.

### Traces of the failed rooms

(1)+(2), briefed values. The columns are the end state, then the distance and bearing from the robot to
the nearest person, the person's state, and the closing speeds of robot and person along the line between
them in the last step.

| Room | Draw | End | Route progress / length (m) | Centres (m) | Bearing (deg) | Person | Closing robot / person (m/s) |
|---|---|---|---|---|---|---|---|
| train 1000000 | corridor/L c10 p2 | person 19.0 s | 4.7 / 19.6 | 0.72 | 36 | walking on after wait_s | +0.35 / +0.52 |
| train 1000002 | corridor/U c11 p6 | person 19.9 s | 3.6 / 16.7 | 0.60 | 110 | walking on after wait_s | +0.07 / +0.62 |
| train 1000005 | corridor/U c16 p3 | person 26.2 s | 4.1 / 21.2 | 0.64 | -120 | walking on after wait_s | -0.37 / +0.63 |
| train 1000008 | home/box c16 p6 | person 26.4 s | 5.0 / 14.3 | 0.71 | -131 | walking on after wait_s | -0.19 / +1.12 |
| train 1000009 | corridor/U c13 p3 | person 19.9 s | 6.1 / 24.3 | 0.72 | 132 | walking on after wait_s | -0.32 / +0.43 |
| train 1000010 | home/L c15 p4 | person 10.2 s | 1.9 / 12.3 | 0.62 | -115 | walking on after wait_s | -0.04 / -0.28 |
| train 1000011 | corridor/U c19 p4 | person 17.5 s | 1.2 / 16.7 | 0.63 | 164 | walking on after wait_s | +0.26 / +1.11 |
| train 1000012 | corridor/U c17 p5 | person 7.3 s | 0.9 / 20.6 | 0.62 | 14 | walking on after wait_s | +0.20 / +0.93 |
| train 1000015 | home/corridor_room c25 p5 | person 17.9 s | 2.6 / 10.8 | 0.72 | 48 | walking on after wait_s | +0.00 / +0.43 |
| train 1000013 | corridor/U c10 p4 | stalled 34.0 s | 1.5 / 11.4 | 1.57 | 115 | walking | +0.07 / 0.00 |
| train 1000014 | laboratory/box c26 p5 | stalled 35.5 s | 2.2 / 11.7 | 1.14 | -172 | walking on after wait_s | -0.34 / +0.61 |
| train 1000004 | laboratory/island c21 p6 | time 90 s | 9.6 / 17.8 | 1.84 | 84 | walking | -0.14 / -0.12 |
| eval 2000002 | office/U c10 p6 | stalled 48.3 s | 2.0 / 19.1 | 1.52 | 136 | standing, 0.4 m aside | +0.07 / 0.00 |
| eval 2000006 | laboratory/island c19 p2 | person 63.3 s | 9.1 / 15.7 | 0.61 | -174 | walking on after wait_s | 0.00 / +0.50 |

Iteration 2 (wait_s 90, side_m 0.8). All 21 failures are stalls in the same pattern:

- The person stands, yielding. They are 0.8 m aside in 9 rooms, 0.3 to 0.68 m aside in 2, and on their
  path in 10, where the step was blocked.
- The robot is 1.50 to 1.89 m away between centres, at bearings from -171 to 137 deg, and both stand.
- Typical rows: train 1000005, 1.59 m, -16 deg, on path; train 1000012, 1.59 m, -56 deg, 0.8 m aside;
  eval 2000003, 1.53 m, -83 deg, 0.75 m aside.

The arrivals are eval 2000001, 2000005 and 2000007, rooms with one or two people.

Per room (end, s):

| Seed | 28b | (1) | (1)+(2) | it1 | it2 |
|---|---|---|---|---|---|
| 1000000 | arrival 71 | arrival 64 | person 19 | stall 42 | stall 42 |
| 1000001 | stall 35 | stall 35 | arrival 41 | stall 47 | stall 46 |
| 1000002 | stall 73 | stall 49 | person 20 | stall 35 | stall 35 |
| 1000003 | arrival 57 | arrival 62 | arrival 55 | stall 57 | stall 55 |
| 1000004 | stall 33 | stall 36 | time 90 | stall 45 | stall 30 |
| 1000005 | person 20 | person 27 | person 26 | stall 33 | stall 33 |
| 1000006 | person 24 | stall 60 | arrival 48 | stall 57 | stall 57 |
| 1000007 | person 47 | person 58 | arrival 80 | stall 34 | stall 38 |
| 1000008 | arrival 52 | arrival 68 | person 26 | stall 43 | stall 43 |
| 1000009 | person 56 | time 90 | person 20 | stall 32 | stall 32 |
| 1000010 | person 5 | person 8 | person 10 | stall 34 | stall 37 |
| 1000011 | person 10 | person 17 | person 18 | stall 30 | stall 30 |
| 1000012 | person 8 | person 13 | person 7 | stall 31 | stall 34 |
| 1000013 | person 14 | person 27 | stall 34 | stall 34 | stall 38 |
| 1000014 | arrival 42 | arrival 39 | stall 36 | stall 36 | stall 37 |
| 1000015 | person 14 | person 18 | person 18 | stall 40 | stall 40 |
| 2000000 | stall 33 | person 15 | arrival 68 | stall 38 | stall 38 |
| 2000001 | stall 31 | stall 31 | arrival 34 | arrival 34 | arrival 34 |
| 2000002 | person 18 | stall 32 | stall 48 | stall 31 | stall 33 |
| 2000003 | person 10 | person 18 | arrival 83 | stall 32 | stall 49 |
| 2000004 | person 27 | person 31 | arrival 49 | stall 36 | stall 35 |
| 2000005 | arrival 66 | arrival 66 | arrival 58 | arrival 67 | arrival 67 |
| 2000006 | stall 31 | stall 31 | person 63 | stall 45 | stall 45 |
| 2000007 | person 59 | arrival 68 | arrival 33 | arrival 33 | arrival 33 |

## Proposed values for the PI (all [design], none registered)

| Value | Proposal | Note |
|---|---|---|
| people.yield.d_m | 1.5 m | the cone's reach, axis to bumper outline |
| people.yield.half_angle_deg | 60 deg | the cone's half-angle about the heading |
| people.yield.stop_s | 0.5 s | slowing to a stop, and regaining speed |
| people.yield.wait_s | 3.0 s | gives person contacts; 90 s gives deadlocks (above). Open question 1 |
| people.yield.side_m | 0.4 m | 0.8 m changed nothing |
| clutter.path_clear_m | 0.1 m | corridor = 0.48 + 0.1 m each side of the path's centreline |

t1_scenes.yaml keeps the briefed values: the iterations did not find better ones.

## Unit tests

- `sim/tests/test_people_yield.py` (6 tests), on a synthetic corridor:
  - a person stops for a robot standing on their path, short of d_m, and resumes at full speed on their
    path once the robot has left;
  - they step 0.4 m aside, away from the robot's centre (right on a tie, left or right by the robot's
    side), when the corridor allows, and stand on their path when the wall is too near;
  - they walk on after standing wait_s;
  - two runs with the same robot trajectory give identical people;
  - with no robot near, the walk equals `pose`;
  - from step 1, labels' backward differences of the float64 positions, recorded as t1_batch records them,
    equal the velocities the teacher read to 1e-12 through a yield, a step aside and a walk on; float32
    positions miss by more than 1e-6.
- `sim/tests/test_t1_scenes.py` gains a corridor test over the 50 rooms: no clutter circle within the
  corridor, every room has at least one item in the band, and the band holds at least 90% of the
  near-path count.
- Results: test_t1_scenes.py and the new tests, 14 passed. The full suite (tests/unit, invariance, golden,
  benchmark, sim/tests) under polite_run: 841 passed, 7 skipped, in 4 min 52 s. ruff check and format are
  clean on the touched files.

## Deliberately left alone

- The teacher (flybrain/teacher/*): it is never iterated on. What it does near a standing person is the
  other half of the deadlock (open question 2).
- The draw-time people checks (`place_people`): they still use the scripted walk, with no robot.
- `--still`, the scripted `PEOPLE`, and t1_episode.py, closed_loop.py and rl_env.py: these runners still
  use the scripted, non-reacting people.
- The two-room smoke batch and its ego re-render: stale under the corridor rule, untouched.
- The harness-side reproduction of sprint 28b's own rows: same rooms and same teacher, not rerun.

## Open questions for the PI

1. **Yield and teacher deadlock.** No value of the five breaks it. A finite wait_s makes the person walk
   into a robot that keeps its social distance. An unbounded wait_s makes both stand: the teacher holds the
   person at about 1.57 m between centres, inside the person's cone. Options:
   - **(a)** After wait_s the person walks round the robot (an avoidance step, as NavIsaacLab's or
     replicator.agent's people do), instead of walking on along their path. This is a rule change, not a
     value change, so it was not tried.
   - **(b)** The teacher passes a standing person at the bar's 0.5 m clearance rather than its own 0.8 m
     SOCIAL, for example by scaling the social term with the person's speed. This is a teacher change.
   - **(c)** The bar counts only contacts the robot causes (robot closing speed > 0 at contact). Under
     (1)+(2) with wait_s 3 s, 4 of the 10 contacts would still count: train 1000000, 1000002, 1000011 and
     1000012, with the robot closing at 0.07 to 0.35 m/s. Train 1000015 and eval 2000006 have the robot at
     0.00 m/s. The other 4 have the robot moving away.
2. **The teacher near a standing person.** It turns in place or stands rather than passing, even when the
   person has stepped 0.8 m aside. Should SOCIAL (0.8 m) stay above the bar's p5 of 0.5 m?
3. **People among themselves.** People do not yield to each other. A yielding person can stand in another
   person's path, and the capsules pass through each other (they are collision-free and kinematic). Should
   they?
4. **The corridor rule:** confirm path_clear_m 0.1 m, and that room draws change: today's smoke rooms
   cannot be redrawn from their seeds.
5. **Step 0 of the label.** When a person is in the yield cone at the start pose, the teacher's step-0
   velocity (from `pose(-dt)`, the full walking speed) differs from the label's (step 1's, already slowed),
   and the chain's warm start never re-converges: train 1000018 differs by 0.027 m/s at step 0 and the label
   misses the driven y at all 1000 steps, by up to 0.026 rad/s, even with float64 positions. Rooms drawn
   today with someone in the cone at step 0: train 1000011, 1000012, 1000018, 1000031, 1000037 and eval
   2000002 (6 of 58). The fix is on the teacher's side (flybrain/teacher/labels.py, not edited here): either
   labels read the recorded `people_vel` when present, or both sides define step 0's velocity the same way
   (for example 0). Which does the teacher owner want?
