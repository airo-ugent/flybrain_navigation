# WP2: walkers stay out of sections narrower than 2.6 m (2026-10-13, sprint 29a, PI decision 28)

Status: **a smoke, not a result.** Nothing here is registered; every number stays a smoke until the
registration note is filed. people.min_width_m (2.6 m) is a [design] scene value, to be registered with the
note (decision 28). CPU only: no Isaac, no GPU.

Why: sprint 28d (docs/decisions/wp2-people-pass.md) ended in stand-offs. In 18 of 22 of them, both detour
sides of the standing person were blocked, in corridors of 1.8 to 3.0 m where a 0.96 m robot and a 0.5 m
person cannot pass each other at the bar's 0.5 m. Decision 28: people's paths stay out of sections
narrower than 2.6 m. The narrow sections stay in the rooms, and the robot's route may still cross them.

## What changed

| Path | Lines (before, after) | What |
|---|---|---|
| `sim/scenes/t1.py` | 401, 422 (421 after the quality pass after sprint 29a) | `walkable(clear, res, width)`, the walkable mask; `draw` keeps only walkable points as walker waypoints; `place_people` takes the grid and mask and rejects any leg with a point outside it (and returns nobody when no point is free); module docstring |
| `experiments/E3_closedloop/t1_scenes.yaml` | 64, 69 | `people.min_width_m: 2.6` with its comment: robot 0.96 + person 0.5 + two 0.5 clearances + 0.14 margin |
| `sim/tests/test_t1_scenes.py` | 131, 166 (164 after the quality pass) | two tests (below) |

`sim/scenes/people.py` (the yield, step-aside and detour rules), the teacher and every other draw rule are
unchanged.

## The rule

The floor plan here means the outer walls, the block and the partitions, with clutter excluded. A cell is
**walkable** when it lies within width/2 of a cell centre whose floor-plan clearance is at least width/2,
with width = people.min_width_m. Put another way, it lies inside a free disc of diameter 2.6 m: this is the
floor plan's morphological opening by that disc, computed on the planner grid (0.05 m). Every walker
waypoint is a walkable cell centre. Every point of every leg, sampled every 0.05 m as before, must fall in a
walkable cell. The earlier checks still apply on top: 0.35 m from walls and clutter, 0.7 m between axes
every 0.1 s, and 0.25 m from the outline at start and goal.

**Deviation from the brief's wording, stated plainly.** The brief defines the local free width as "twice
the clearance field's distance to walls and partitions". Taken pointwise, that means clearance >= 1.3 m. It
would keep walkers 1.3 m from every wall, even in an open 15 m room, which is not a rule about narrow
sections. I therefore read the clearance at the centre of the widest free disc that contains the point.
On a corridor's centreline both readings agree. Under both readings, a section narrower than 2.6 m has no
walkable point except the corners noted below. A synthetic test checks this: a 2.4 m corridor has no
walkable cell, and a 2.8 m one has some.

**Corners.** In an L or U corridor between about 2.22 and 2.6 m wide, the inner corner fits a 2.6 m disc
(at the point (a, a) from the outer corner, a = 0.586 w). So walkers may still walk a short leg across
such a corner, though not along the corridor. Over 50 training seeds, the narrowest corridor whose room
still has walkers is 2.05 m (an office corridor_room, whose people walk in the room part).

## Rooms redraw (the stale draws)

The rule changes only stream [seed, 3] (people). A room whose plan offers no walker path is redrawn from a
new plan, as for "nobody fits" before.

- **Harness seeds (16 training, 8 evaluation).** Three plans redrew: 1,000,003 (office U to corridor_room),
  1,000,007 (home L to corridor_room) and 1,000,009 (corridor U to L). The other 21 keep their plan,
  clutter, start and goal, and change only their people. The draw was checked against min_width_m 0, which
  reproduces the old draw exactly.
- **50 training seeds plus 8 evaluation seeds.**
  - Plans redrew in 10 of 58 rooms: corridor 7, home 2, office 1. The people changed in the other 48.
  - The corridor family has lost its narrowest corridors. Before the rule, its narrowest corridor was
    1.96 m, and 14 of the 58 rooms (13 of the 50 training seeds; 11 in the corridor family) had an L, U or
    corridor_room corridor under 2.3 m, its width read from the drawn block rectangle (the sprint's first
    count, 12, did not record its measurement; recounted in the quality pass after sprint 29a). After it, the
    corridor family's narrowest is 2.25 m: a room with a corridor under about 2.22 m has no walkable
    point, so nobody fits and the plan redraws.
  - The robot still meets narrow corridors in rooms of the other families (office and home U, L and
    corridor_room down to 2.05 m), but in the corridor family it now meets them less often. This narrows
    the corridor family, which decision 28 did not intend ("narrow passages stay in the rooms"); see open
    question 2.
- **Stale under this rule** (left in place, untouched):
  - `data/derived/twin_batches/20261013T111719Z`, the two-room smoke batch. Seeds 1,000,000 and 1,000,001
    now have different people. It was already stale under sprint 28c's corridor rule.
  - Its ego re-render, `data/derived/twin_batches/20261013T115701Z`.
  - The figures under `data/figures/wp2-t1-scenes`.
  - The sprint 28c and 28d rehearsal room caches in the session scratchpad.
  - The distribution numbers in docs/decisions/wp2-t1-scenes.md, measured before the corridor rule and now
    before this one too.

## Acceptance: the rehearsal harness

The harness is a copy of sprint 28d's at scratchpad sprint29a/harness.py. The only addition is a scene key
for min_width_m. Its rooms are drawn fresh under the rule, from the same 16 + 8 seeds. Everything else is
as sprint 28d's (1)+(2) row: clean, 90 s, the people detour (pass_m 0.5), the teacher passes a standing
person at PASS_M 0.5, model scans, bumper clearances, the stall cut (under 0.5 m of route progress in 30 s
counts as a timeout), and the same summary script. Each run went through
`scripts/polite_run.sh -c 6 -m 32G -g none -t ...` on 6 workers. The 2.6 m run took 359 s of wall time
(1,957 s of summed per-episode wall time). The 3.0 m run took 408 s (2,086 s of summed per-episode wall
time). Together that is about 1.1 core-hours.

| Run | Split | Success | Contacts static / person | Timeouts (stalled) | p5 people clearance | Min people clearance | Path over reference (successes) | Wall s per episode |
|---|---|---|---|---|---|---|---|---|
| 28d (1)+(2) detour + teacher passes | train 16 | 2 of 16 | 0 / 0 | 14 (13) | 0.55 m | 0.18 m | 1.06 | 85 |
| 28d (1)+(2) detour + teacher passes | eval 8 | 4 of 8 | 0 / 0 | 4 (4) | 0.53 m | 0.24 m | 1.09 | 90 |
| 29a walkers >= 2.6 m | train 16 | 5 of 16 | 0 / 0 | 11 (11) | 0.54 m | 0.22 m | 1.09 | 79 |
| 29a walkers >= 2.6 m | eval 8 | 2 of 8 | 0 / 0 | 6 (6) | 0.56 m | 0.24 m | 1.01 | 86 |
| 29a iteration: walkers >= 3.0 m | train 16 | 6 of 16 | 0 / 0 | 10 (9) | 0.54 m | 0.25 m | 1.05 | 84 |
| 29a iteration: walkers >= 3.0 m | eval 8 | 5 of 8 | 0 / 0 | 3 (3) | 0.54 m | 0.25 m | 1.23 | 93 |

**The bar (success at least 95%, no collision, p5 at least 0.5 m) is not met at either width.** No contact
occurred and p5 holds the bar, but success is 7 of 24 at 2.6 m and 11 of 24 at 3.0 m, against 6 of 24 in
sprint 28d. One iteration was run, at 3.0 m. The brief named only the two widths, 2.6 and 3.0 m, so the work
stopped there. The values stay at 2.6 m in t1_scenes.yaml (decision 28's value). On 24 rooms the 3.0 m gain
is within the room-to-room churn: between the two runs, 7 rooms went from failure to arrival and 3 from
arrival to failure.

**What the runs show: the narrow corridor is no longer the cause.** At the end state of every failed room,
I measured the free width across the line from the robot to the nearest person, at its midpoint and
perpendicular to it (scratchpad sprint29a/width.py).
- **Floor plan alone.** At least 2.6 m in 17 of 17 failed rooms at 2.6 m, and in 13 of 13 at 3.0 m.
- **Clutter included.** Under 2.46 m (robot + person + two 0.5 m) in only 3 of 17 and 3 of 13.

So the rule does what it says, and the stand-off persists anyway: a standing person 1.23 to 1.35 m from the
robot (centres), the teacher's PASS_M distance, with stalls. A pointwise check of the person's two detour
sides at the end state (sprint29a/diag.py) blocks nearly every side on clutter or the floor plan, often both.
That check is approximate, because it reconstructs the person's heading from their path. Its robot term is
negative on most sides, which suggests the reconstruction is off or the legs are too long for the space.
The detour needs a free strip along the robot's whole length, about 1.1 m beside the outline (pass_m +
capsule radius + wall_clear_m), not just a wide cross-section. The route's own corridor is 0.58 m each
side of the path, with half the clutter in the 1 m band beyond it, which leaves that strip blocked in most
rooms. In 7 of the 13 failures at 3.0 m, the nearest standing person is more than 80 degrees off the
robot's heading, so that stall is not a head-on meeting with that person. That was not traced further.

### Traces of the failed rooms, walkers >= 2.6 m

End state: the distance between centres and the bearing from the robot's heading to the nearest person,
that person's state, the number of detours, and the free width across the robot-to-person line (floor plan /
with clutter).

| Room | Draw | End | Route progress / length (m) | Centres (m) | Bearing (deg) | Person | Detours | Width floor / clutter (m) |
|---|---|---|---|---|---|---|---|---|
| train 1000002 | corridor/U c11 p6 | stall 30 s | 0.2 / 16.7 | 1.27 | -58 | standing on path | 0 | 2.82 / 2.82 |
| train 1000000 | corridor/L c10 p2 | stall 45 s | 5.2 / 19.6 | 1.26 | -80 | standing on path | 0 | 3.26 / 2.10 |
| train 1000005 | corridor/U c16 p2 | stall 49 s | 6.3 / 21.2 | 1.29 | -25 | standing, 0.40 m aside | 0 | 3.72 / 3.72 |
| train 1000004 | laboratory/island c21 p6 | stall 67 s | 8.6 / 17.8 | 1.25 | 88 | standing, 0.40 m aside | 1 | 3.34 / 1.64 |
| train 1000007 | home/corridor_room c20 p3 | stall 55 s | 7.7 / 14.9 | 1.30 | 17 | standing, 0.40 m aside | 1 | 4.14 / 4.14 |
| train 1000009 | corridor/L c14 p3 | stall 55 s | 4.3 / 14.0 | 1.24 | -135 | standing on path | 0 | 5.48 / 3.38 |
| train 1000010 | home/L c15 p1 | stall 58 s | 9.9 / 12.3 | 1.26 | 24 | standing, 0.40 m aside | 0 | 4.02 / 4.02 |
| train 1000012 | corridor/U c17 p5 | stall 36 s | 2.4 / 20.6 | 1.25 | 4 | standing, 0.40 m aside | 0 | 2.78 / 1.62 |
| train 1000013 | corridor/U c10 p4 | stall 47 s | 4.3 / 11.4 | 1.29 | 24 | standing on path | 1 | 3.04 / 3.04 |
| train 1000015 | home/corridor_room c25 p6 | stall 34 s | 1.3 / 10.8 | 1.35 | 161 | standing on path | 0 | 9.78 / 6.80 |
| train 1000014 | laboratory/box c26 p5 | stall 36 s | 2.5 / 11.7 | 1.26 | -131 | standing, 0.40 m aside | 0 | 15.88 / 10.94 |
| eval 2000001 | laboratory/island c12 p1 | stall 40 s | 3.3 / 12.4 | 1.28 | -30 | standing, 0.40 m aside | 0 | 3.38 / 3.38 |
| eval 2000000 | office/box c14 p6 | stall 51 s | 6.9 / 11.4 | 1.30 | 6 | standing, 0.40 m aside | 0 | 15.00 / 4.12 |
| eval 2000002 | office/U c10 p6 | stall 55 s | 6.1 / 19.1 | 1.24 | 15 | standing, 0.40 m aside | 2 | 13.68 / 10.68 |
| eval 2000004 | office/corridor_room c30 p1 | stall 59 s | 10.5 / 16.1 | 1.30 | -13 | standing on path | 0 | 5.74 / 4.66 |
| eval 2000006 | laboratory/island c19 p2 | stall 39 s | 2.8 / 15.7 | 1.27 | -94 | standing, 0.40 m aside | 0 | 7.04 / 7.04 |
| eval 2000003 | office/box c26 p6 | stall 57 s | 7.0 / 11.4 | 1.28 | -59 | standing on path | 0 | 9.60 / 5.80 |

### Traces of the failed rooms, walkers >= 3.0 m

| Room | Draw | End | Route progress / length (m) | Centres (m) | Bearing (deg) | Person | Detours |
|---|---|---|---|---|---|---|---|
| train 1000002 | corridor/U c11 p4 | stall 39 s | 2.2 / 16.7 | 1.27 | -24 | standing, 0.40 m aside | 0 |
| train 1000000 | corridor/L c10 p2 | stall 50 s | 7.4 / 19.6 | 1.25 | -121 | standing on path | 0 |
| train 1000001 | laboratory/island c29 p4 | stall 50 s | 7.4 / 13.1 | 1.27 | -44 | standing on path | 0 |
| train 1000006 | home/corridor_room c21 p1 | stall 64 s | 12.0 / 14.7 | 1.35 | -15 | standing, 0.40 m aside | 0 |
| train 1000007 | home/corridor_room c20 p3 | stall 63 s | 11.3 / 14.9 | 1.29 | 119 | standing, 0.40 m aside | 0 |
| train 1000012 | corridor/U c17 p4 | stall 53 s | 0.9 / 20.6 | 1.25 | -147 | standing, 0.40 m aside | 1 |
| train 1000013 | corridor/U c10 p2 | stall 54 s | 7.7 / 11.4 | 1.26 | 29 | standing, 0.40 m aside | 0 |
| train 1000014 | laboratory/box c26 p5 | stall 36 s | 2.5 / 11.7 | 1.25 | -129 | standing, 0.40 m aside | 0 |
| train 1000015 | home/corridor_room c25 p4 | stall 41 s | 1.0 / 10.8 | 1.24 | -67 | standing, 0.40 m aside | 0 |
| train 1000011 | corridor/U c19 p3 | time 90 s | 18.2 / 21.8 | 1.25 | -100 | standing, 0.40 m aside | 1 |
| eval 2000002 | office/U c10 p1 | stall 48 s | 6.2 / 19.1 | 1.23 | -123 | standing, 0.40 m aside | 0 |
| eval 2000004 | office/corridor_room c30 p1 | stall 60 s | 9.9 / 16.1 | 1.28 | -84 | standing, 0.40 m aside | 0 |
| eval 2000003 | office/box c26 p6 | stall 77 s | 8.5 / 11.4 | 1.29 | -36 | standing, 0.40 m aside | 2 |

Per room (end, s):

| Seed | 28d (1)+(2) | 29a 2.6 m | 29a 3.0 m | Draw (3.0 m) |
|---|---|---|---|---|
| 1000000 | stall 44 | stall 45 | stall 50 | corridor/L p2 |
| 1000001 | stall 49 | arrival 48 | stall 50 | laboratory/island p4 |
| 1000002 | stall 36 | stall 30 | stall 39 | corridor/U p4 |
| 1000003 | arrival 53 | arrival 36 | arrival 36 | office/corridor_room p1 |
| 1000004 | stall 80 | stall 67 | arrival 65 | laboratory/island p6 |
| 1000005 | stall 35 | stall 49 | arrival 37 | corridor/L p2 |
| 1000006 | arrival 57 | arrival 56 | stall 64 | home/corridor_room p1 |
| 1000007 | stall 48 | stall 55 | stall 63 | home/corridor_room p3 |
| 1000008 | time 90 | arrival 47 | arrival 46 | home/box p6 |
| 1000009 | stall 33 | stall 55 | arrival 40 | corridor/L p1 |
| 1000010 | stall 36 | stall 58 | arrival 35 | home/box p4 |
| 1000011 | stall 73 | arrival 50 | time 90 | corridor/U p3 |
| 1000012 | stall 34 | stall 36 | stall 53 | corridor/U p4 |
| 1000013 | stall 45 | stall 47 | stall 54 | corridor/U p2 |
| 1000014 | stall 36 | stall 36 | stall 36 | laboratory/box p5 |
| 1000015 | stall 40 | stall 34 | stall 41 | home/corridor_room p4 |
| 2000000 | stall 40 | stall 51 | arrival 69 | office/box p6 |
| 2000001 | arrival 34 | stall 40 | arrival 49 | laboratory/island p1 |
| 2000002 | arrival 90 | stall 55 | stall 48 | office/U p1 |
| 2000003 | stall 70 | stall 57 | stall 77 | office/box p6 |
| 2000004 | stall 39 | stall 59 | stall 60 | office/corridor_room p1 |
| 2000005 | arrival 57 | arrival 55 | arrival 58 | laboratory/box p2 |
| 2000006 | stall 47 | stall 39 | arrival 45 | laboratory/island p2 |
| 2000007 | arrival 33 | arrival 33 | arrival 39 | office/box p1 |

The 3.0 m draws redraw more plans: for example, 1000005 (corridor U to L) and 1000010 (home L to box)
change shape between the two widths.

## Unit tests

- `test_walkers_stay_out_of_narrow_sections`, over the 50 training rooms of the module fixture:
  - Every walker point (polyline every 0.01 m) lies within min_width_m/2 + one grid cell of a cell centre
    whose exact floor-plan clearance is at least min_width_m/2. The check uses the exact shapes, not the
    grid's mask.
  - Rooms with walkers draw in all four families.
- `test_walkable_excludes_sections_narrower_than_the_width`: a 2.4 m corridor has no walkable cell; a
  2.8 m one has some. This test caught a bug during the build. With no disc centre at all,
  scipy's distance transform has no zero to measure from and returned spurious walkable cells. `walkable`
  now returns none in that case. None of the 24 harness rooms was affected; they redraw identically after
  the fix.
- Results:
  - `sim/tests/test_t1_scenes.py` and `sim/tests/test_people_yield.py`: 19 passed.
  - The full suite (tests/unit, invariance, golden, benchmark, sim/tests) under polite_run: **855 passed,
    7 skipped** (CUDA), in 4 min 47 s. That includes the other agent's new tests in its area. The
    sprint's commit and the quality pass after it give 862 passed, 7 skipped.
  - ruff check and format are clean on the touched files.

## Deliberately left alone

- **The people's runtime moves (step aside, detour).** They are checked against walls, clutter, people
  and the robot, not against the walkable mask. Decision 28 concerns the drawn paths, and a detour by
  construction happens where the robot is.
- **The teacher (PASS_M, stall recovery, the route) and the people rule values.** None was in this brief.
  The evidence above points at them next.
- **The width definition excludes clutter**, as briefed, though the remaining stand-offs sit in
  clutter-narrowed stretches.
- **No third width.** The brief named 2.6 and 3.0 m. At both, the floor width at every stand-off was
  already at least 2.6 m, so a wider rule would only remove more walkers.
- **Stale batches, figures and scratch caches** (listed above): untouched; docs/status/*; the other area's
  files.

## Open questions for the PI

1. **The bar is still not met, and narrow corridors are no longer why.** Every remaining stand-off sits
   where the floor plan is at least 2.6 m wide. The robot holds a standing person at 1.23 to 1.35 m
   (PASS_M), and the person finds no side clear for the length of a detour, mostly because of route-side
   clutter. The options from sprint 28d remain, in their order:
   - **(a)** Backing off: the teacher reverses out of the person's cone, or the person turns back. This was
     offered and not taken for now.
   - Replanning the route around a standing person, treated as an obstacle on the grid.
   - Loosening the clutter's near-path band (0.5 share within 1 m beyond the 0.58 m corridor), or taking
     clutter into min_width_m.
   Which first?
2. **The corridor family has narrowed.** Rooms whose corridor admits no walker are redrawn, because rooms
   with nobody are left out (decision 29). The corridor family therefore lost its 1.8 to 2.2 m corridors.
   Should a room with no walkable section keep its plan with no walkers (relaxing people.n's minimum of 1
   for such rooms), so that the narrow corridors stay in the distribution?
3. **The width reading.** Is the opening by a 2.6 m disc (the widest free disc containing the point) the
   intended reading of "local free width"? The pointwise one (clearance at least 1.3 m) keeps walkers
   1.3 m off every wall.
