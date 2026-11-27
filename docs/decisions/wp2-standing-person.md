# WP2: the teacher routes round a standing person; plans with no walkable section keep zero walkers (2026-10-14, sprint 29b, PI decision 32)

Status: **a smoke, not a result.** Nothing here is registered; every number stays a smoke until the
registration note is filed. STAND_M and the zero-walker rule are [design] values. CPU only: the kinematic
rehearsal harness, no Isaac, no GPU. **Not run in Isaac.**

Why: sprint 29a (docs/decisions/wp2-walkers-width.md) ended with the robot holding a standing person at
1.23 to 1.35 m (centres) until the stall cut, in sections where the floor plan was at least 2.6 m wide.
Decision 32: a person slower than V_STILL enters the teacher's own cost-to-go field as occupancy with the
pass clearance; the carrot stays the floor-plan planner's, so y_free is untouched; plans with no walkable
section keep zero walkers, so the corridor family keeps its narrow corridors.

## What changed

| Path | Lines (before, after) | What |
|---|---|---|
| `flybrain/teacher/mppi.py` | 170, 191 | `STAND_M = PASS_M` (0.5 m); `field(grid, clear, people, carrot, xy)`, the progress term's cost-to-go with standing people as occupancy (below); `step` calls it; module docstring |
| `flybrain/teacher/labels.py` | 127, 129 | `stand_m` in `PARAMS` (39 keys); docstring: y's field takes standing people from the recorded velocities |
| `sim/scenes/t1.py` | 421, 422 | `draw` redraws a plan with nobody only when the plan has a walkable cell; module docstring |
| `experiments/E3_closedloop/t1_scenes.yaml` | 69, 71 | the people.n comment: a plan with no walkable section keeps zero walkers (decision 32) |
| `tests/unit/test_teacher_field.py` | 134, 156 | one test (below) |
| `tests/unit/test_teacher_drive.py` | 155, 171 | one test (below) |
| `sim/tests/test_t1_scenes.py` | 164, 176 | the people-count check allows zero; one test (below) |

Quality pass after 29b: `mppi.field` has no separate branch for a room with nobody standing (the same
weights, bit for bit, mppi.py 191 to 190 lines); `labels.PARAMS` gains `rule_version` (`RULE_VERSION = 1`,
bumped when a teacher rule changes on the same constants; 40 keys, labels.py 129 to 131 lines), so every
label hash changes.

The hard clearance (W_CLEAR, W_HIT_OCC), the social term (SOCIAL, PASS_M, W_SOCIAL, W_HIT), the spin cost,
the stall recovery, the people rules (`sim/scenes/people.py`) and the planner (`planner.field`) are
unchanged. `drive.py` needs no change: it already passes the people's states to `mppi.step`, and the
labeller passes the recorded `people_pose` and `people_vel` (decision 30), so the field is built the same
way in both. y_free gets no people, so its field, and y_free itself, are unchanged.

## The rule in the teacher (`mppi.field`)

1. **The disc.** Every person with observed speed under V_STILL (0.1 m/s) is a disc of R_PERSON + STAND_M
   (0.3 + 0.5 = 0.8 m) at their current position, taken into the clearance the field's weights read
   (exact distance from each cell centre to the disc edge). Walking people stay out of the field and
   keep the social term.
2. **The band round it is blocked, not dear.** For other occupancy the field makes the band where a
   footprint disc would overlap it (R_DISC + one cell, 0.415 m) dear (W_BLOCK = 50 per metre) but
   passable. For a standing person's disc, the band is blocked outright. The base therefore stays at
   least 1.215 m from the person's centre in the field, against the social term's 1.28 m.
3. **The carrot is the field's source as before.** The carrot stream, the goal features f_c and y_free are
   untouched.

Point 2 is my reading of "as occupancy". It is not literal, and here is why. The literal version (the
disc as ordinary occupancy, the carrot as the source) was run first (row "literal" below).
- **The sink at the rim.** When the carrot fell inside the disc, the field's sink was the nearest
  passable cell: the dear band at the disc's rim, 0.8 m from the person's centre.
- **Through the band.** When no way round lay in the 5 m view, the field's descent ran through the dear
  band. Its slope, 50 per metre, outweighs the social term (at most 20 x 0.5^2 = 5).
- **The result.** The robot drove up to the person and stopped there, 0.79 to 0.81 m apart (centres). In
  room 1000005 it came from 1.74 to 0.79 m in 3 s at 0.35 m/s, with its static clearance down to 0.08 m.
  The people-clearance p5 fell to 0.17 m on the training rooms (minimum 0.02 m).

A second refinement, moving the field's sink out along the line from a standing person when the carrot lay
within 1.365 m of them, did not change those rooms on its own (row "sink only"). Blocking the band did: the
three rooms end at 1.27 to 1.36 m again, and p5 returns to 0.51 m (with the sink move; 0.53 m without it).
The review found that the sink move could put the field's source in or beyond a wall (a carrot beside a wall
within reach of a standing person), so it was dropped. Rerun without it, every room ends the same way as
with it (row "committed" below, and the per-room table); at the end states of the 15 failed rooms of the run
with it, the sink had moved in one room only (1000012) and onto a free cell. Steps before the end states
were not audited.

## Plans with no walkable section (`t1.draw`)

A plan whose floor plan has no walkable cell (`walkable`, the opening by a min_width_m disc) keeps zero
walkers instead of being redrawn. A plan that has walkable cells but where nobody fits still redraws.
Rooms that draw people are unchanged.

Over the 50 training seeds plus the 8 evaluation seeds, 9 of 58 rooms change, and each now draws a plan
with zero walkers:
- 1000003 (office corridor_room to U)
- 1000009 (corridor L to U)
- 1000020 (home corridor_room to L)
- 1000023 (corridor L to U)
- 1000029 (corridor U to U)
- 1000030 (corridor L to L)
- 1000033 (corridor L to L)
- 1000043 (corridor U to L)
- 1000049 (corridor L to U)

The other 49 draw the same records (sha256 of each room record, before and after, compared). The corridor
widths in those 58 rooms, read from the block rectangle as in sprint 29a (L, U and corridor_room):

| | Corridor family: narrowest | Corridor family: under 2.3 m | All families: under 2.3 m |
|---|---|---|---|
| After sprint 29a | 2.25 m | 4 of 17 (5 unrounded) | 6 of 35 (7 unrounded) |
| Now | 1.96 m | 10 of 17 (11 unrounded) | 13 of 35 (14 unrounded) |

The counts are of widths rounded to 0.01 m, as in sprint 29a; in brackets, without rounding. The difference
is room 1000011 at 2.2968 m, present and unchanged in both sets.

So the corridor family has its 1.8 to 2.2 m corridors back. Two harness rooms are now zero-walker rooms:
1000003 and 1000009.

## Acceptance: the rehearsal harness

The harness is sprint 29a's, copied to scratchpad `sprint29b/harness.py`. Its additions:
- STAND_M joins the teacher keys that are reset per job;
- a room with nobody traces without a nearest person;
- the rooms are drawn fresh under the new rule (cache `sprint29b/rooms`) from the same 16 training and 8
  evaluation seeds at min_width_m 2.6.

Everything else is as in sprint 29a: clean episodes, 90 s, the people detour (pass_m 0.5), model scans,
bumper clearances, and the stall cut (under 0.5 m of route progress in 30 s counts as a timeout). Each run
went through `scripts/polite_run.sh -c 6 -m 32G -g none` on 6 workers. The five runs took 371, 367, 349, 401
and 350 s of wall time (the last is the committed code, `sprint29b/out_s50d.jsonl`). That is 31 min in all.

| Run | Split | Success | Contacts static / person | Timeouts (stalled) | p5 people clearance | Min people clearance | Path over reference (successes) | Wall s per episode |
|---|---|---|---|---|---|---|---|---|
| 29a walkers >= 2.6 m | train 16 | 5 of 16 | 0 / 0 | 11 (11) | 0.54 m | 0.22 m | 1.09 | 79 |
| 29a walkers >= 2.6 m | eval 8 | 2 of 8 | 0 / 0 | 6 (6) | 0.56 m | 0.24 m | 1.01 | 86 |
| 29b literal: disc 0.5 as ordinary occupancy | train 16 | 9 of 16 | 0 / 0 | 7 (7) | 0.17 m | 0.02 m | 1.14 | 83 |
| 29b literal | eval 8 | 2 of 8 | 0 / 0 | 6 (6) | 0.46 m | 0.35 m | 1.01 | 85 |
| 29b sink only | train 16 | 8 of 16 | 0 / 0 | 8 (8) | 0.17 m | 0.02 m | 1.10 | 83 |
| 29b sink only | eval 8 | 3 of 8 | 0 / 0 | 5 (5) | 0.45 m | 0.19 m | 1.10 | 82 |
| 29b band blocked, sink moved (before review) | train 16 | 7 of 16 | 0 / 1 | 8 (8) | 0.51 m | 0.00 m | 1.10 | 81 |
| 29b band blocked, sink moved (before review) | eval 8 | 2 of 8 | 0 / 0 | 6 (6) | 0.58 m | 0.28 m | 1.01 | 78 |
| **29b as committed: STAND_M 0.5, band blocked** | train 16 | 7 of 16 | 0 / 1 | 8 (8) | 0.53 m | 0.00 m | 1.10 | 80 |
| **29b as committed** | eval 8 | 2 of 8 | 0 / 0 | 6 (6) | 0.64 m | 0.27 m | 1.01 | 86 |
| 29b iteration: STAND_M 0.6, sink moved | train 16 | 7 of 16 | 0 / 0 | 9 (9) | 0.48 m | 0.22 m | 1.12 | 85 |
| 29b iteration: STAND_M 0.6, sink moved | eval 8 | 4 of 8 | 0 / 0 | 4 (4) | 0.71 m | 0.30 m | 1.32 | 108 |

**The bar (success at least 95%, no collision, p5 at least 0.5 m) is not met.** As committed (STAND_M 0.5),
9 of 24 rooms arrive, against 7 of 24 in sprint 29a, with one person contact. At 0.6, 11 of 24 arrive with
no contact, but p5 on the training rooms is 0.48 m (that run had the sink move; it was not rerun). Two radii were run (PASS_M and PASS_M + 0.1), as the
brief allows, and the work stopped there. The code stays at STAND_M = PASS_M (0.5), decision 32's value. On
24 rooms these differences are within the room-to-room churn:
- the two zero-walker rooms arrive in every run;
- 1000004, 1000007, 1000013, 2000000, 2000002 and 2000004 flip between runs;
- dropping the sink move changed no room's outcome; 11 of 24 traces differ, and the end times by 0 to
  23 s (2000003: 38 s with it, 61 s without).

**The one contact** (STAND_M 0.5, room 1000007, home/corridor_room, 3 people, at 30 s). The robot was
turning at 0.33 m/s, with its static clearance down to 0.08 m, beside a person who had stood and then
walked on into it (velocity (-0.42, -0.86) m/s at 29 s). This is the walking-person case: the social term
and the yield rule, not the field.

### What holds the robot now

At the end state of every failed room of the committed run I rebuilt the field as `mppi.field` does, on the floor plan plus the
clutter's exact shapes, from the end-state people and the route's carrot (`sprint29b/sealed.py`). I then
asked whether the robot's cell and the field's sink share a component within the 5 m view, in two ways:
- **finite:** the field's blocked cells removed;
- **off all occupancy:** clutter's dear band removed as well, so the footprint keeps clear of everything.

Here "standing" is the teacher's sense: observed speed under V_STILL (the people rows the teacher read at
that step). STAND_M 0.5, 15 failed rooms:
- **Sealed by the person's disc together with walls or clutter: 5** (1000002, 1000005, 1000010, 2000002,
  and 1000015, where the robot stands inside a band). No way round lies in view, so the robot holds, as
  before. This is the geometry case.
- **Open only through clutter's dear band: 4** (1000000, 1000012, 2000003, 2000004). The way round exists
  but passes the clutter closer than R_DISC.
- **Open off all occupancy: 6** (1000007 (the contact), 1000013, 1000014, 2000000, 2000001, 2000006). The
  field offers a clean way round and the robot does not take it. In four of these the nearest person is
  not standing to the teacher at the end: in 2000001 nobody stands, so its 'open' says nothing about the
  standing-person field; in 1000007, 1000013 and 2000000 the nearest person moves (another stands). In 2000006 the nearest
  person walks in the crowd's yield state but is standing to the teacher.
- With the sink move (before review) the split was 5 / 3 / 7; 2000003 was open then. Its trace from that
  run (4 to 16 s): the robot faces a standing person 1.2 m ahead, and the carrot lies off to the side, past
  the person. Every candidate either drives toward the person (social cost) or turns in place. Turning in
  place pays W_SPIN, because the spin cost applies to any person ahead within 1.58 m, standing or walking.
  So stopping is the cheapest command, and the robot stops for 4 s until the stall recovery reverses it.
  This mechanism is my reading of one trace; I did not count it over the seven rooms.

STAND_M 0.6 (with the sink move), 13 failed rooms: 2 sealed, 2 with the robot inside a band, 6 open only through clutter's band,
and 3 open off all occupancy.

The route-progress stall cut also counts a detour that leaves the route as no progress. A way round that
first goes backwards for 30 s is therefore cut as a stall. This applies to every run since sprint 28b.

Per room (end, s):

| Seed | 29a 2.6 m | 29b literal | 29b sink only | 29b band + sink (0.5) | 29b committed (0.5) | 29b 0.6 + sink | Draw |
|---|---|---|---|---|---|---|---|
| 1000000 | stall 45 | stall 44 | stall 45 | stall 45 | stall 45 | stall 46 | corridor/L p2 |
| 1000001 | arrival 48 | arrival 49 | arrival 49 | arrival 49 | arrival 49 | arrival 49 | laboratory/island p4 |
| 1000002 | stall 30 | stall 35 | stall 35 | stall 30 | stall 30 | stall 30 | corridor/U p6 |
| 1000003 | arrival 36 | arrival 52 | arrival 52 | arrival 52 | arrival 52 | arrival 52 | office/U p0 (29a: corridor_room p1) |
| 1000004 | stall 67 | arrival 64 | arrival 64 | arrival 64 | arrival 64 | stall 76 | laboratory/island p6 |
| 1000005 | stall 49 | stall 52 | stall 52 | stall 49 | stall 49 | stall 49 | corridor/U p2 |
| 1000006 | arrival 56 | arrival 57 | arrival 56 | arrival 56 | arrival 56 | arrival 56 | home/corridor_room p1 |
| 1000007 | stall 55 | arrival 48 | arrival 48 | person 30 | person 30 | arrival 69 | home/corridor_room p3 |
| 1000008 | arrival 47 | arrival 49 | arrival 49 | arrival 49 | arrival 49 | arrival 49 | home/box p6 |
| 1000009 | stall 55 | arrival 68 | arrival 68 | arrival 68 | arrival 68 | arrival 68 | corridor/U p0 (29a: L p3) |
| 1000010 | stall 58 | stall 60 | stall 60 | stall 58 | stall 58 | stall 58 | home/L p1 |
| 1000011 | arrival 50 | arrival 50 | arrival 50 | arrival 54 | arrival 54 | arrival 55 | corridor/U p2 |
| 1000012 | stall 36 | stall 53 | stall 53 | stall 53 | stall 53 | stall 53 | corridor/U p5 |
| 1000013 | stall 47 | arrival 67 | stall 80 | stall 45 | stall 45 | stall 80 | corridor/U p4 |
| 1000014 | stall 36 | stall 34 | stall 34 | stall 34 | stall 34 | stall 34 | laboratory/box p5 |
| 1000015 | stall 34 | stall 33 | stall 33 | stall 53 | stall 52 | stall 33 | home/corridor_room p6 |
| 2000000 | stall 51 | stall 45 | stall 45 | stall 45 | stall 45 | arrival 82 | office/box p6 |
| 2000001 | stall 40 | stall 49 | stall 49 | stall 49 | stall 49 | stall 49 | laboratory/island p1 |
| 2000002 | stall 55 | stall 37 | stall 36 | stall 52 | stall 56 | arrival 82 | office/U p6 |
| 2000003 | stall 57 | stall 57 | stall 38 | stall 38 | stall 61 | stall 58 | office/box p6 |
| 2000004 | stall 59 | stall 60 | arrival 71 | stall 59 | stall 59 | stall 59 | office/corridor_room p1 |
| 2000005 | arrival 55 | arrival 55 | arrival 55 | arrival 55 | arrival 55 | arrival 55 | laboratory/box p2 |
| 2000006 | stall 39 | stall 68 | stall 68 | stall 36 | stall 36 | stall 81 | laboratory/island p2 |
| 2000007 | arrival 33 | arrival 33 | arrival 33 | arrival 33 | arrival 33 | arrival 33 | office/box p1 |

### Traces of the failed rooms, as committed (STAND_M 0.5, no sink move)

End state: the distance between centres and the bearing from the robot's heading to the nearest person;
that person's state in the crowd's own rule (sim/scenes/people.py: standing means the yield state, rate 0,
which the teacher never reads); the same person as the teacher sees them (observed speed under V_STILL,
from positions one period apart), with how many people stand to the teacher in brackets; the detours; and
the way from the robot to the field's sink (above).

| Room | Draw | End | Route progress / length (m) | Centres (m) | Bearing (deg) | Person (crowd's yield state) | Person to the teacher (standing count) | Detours | Way to the sink |
|---|---|---|---|---|---|---|---|---|---|
| train 1000002 | corridor/U c11 p6 | stall 30 s | 0.3 / 16.7 | 1.25 | 68 | standing on path | standing (4) | 0 | sealed |
| train 1000000 | corridor/L c10 p2 | stall 45 s | 5.0 / 19.6 | 1.33 | -63 | standing on path | standing (1) | 0 | through clutter's band |
| train 1000005 | corridor/U c16 p2 | stall 49 s | 6.2 / 21.2 | 1.31 | -6 | standing, 0.40 m aside | standing (1) | 0 | sealed |
| train 1000007 | home/corridor_room c20 p3 | person 30 s | 8.2 / 14.9 | 0.58 | -101 | standing, 0.04 m aside (walked on into the robot) | moving (1) | 1 | open |
| train 1000010 | home/L c15 p1 | stall 58 s | 9.8 / 12.3 | 1.39 | 13 | standing, 0.40 m aside | standing (1) | 0 | sealed |
| train 1000013 | corridor/U c10 p4 | stall 45 s | 3.8 / 11.4 | 1.95 | -22 | standing, 0.20 m aside | moving (1) | 1 | open |
| train 1000014 | laboratory/box c26 p5 | stall 34 s | 1.8 / 11.7 | 1.84 | -21 | standing, 0.40 m aside | standing (3) | 0 | open |
| train 1000012 | corridor/U c17 p5 | stall 53 s | 3.8 / 20.6 | 1.85 | 5 | standing, 0.40 m aside | standing (2) | 0 | through clutter's band |
| eval 2000001 | laboratory/island c12 p1 | stall 49 s | 5.0 / 12.4 | 1.72 | 147 | standing, 0.08 m aside | moving (0) | 1 | open |
| eval 2000000 | office/box c14 p6 | stall 45 s | 5.2 / 11.4 | 1.38 | 5 | standing, 0.40 m aside | moving (1) | 0 | open |
| train 1000015 | home/corridor_room c25 p6 | stall 52 s | 5.7 / 10.8 | 1.16 | -15 | standing, 0.40 m aside | standing (3) | 1 | robot inside a band |
| eval 2000004 | office/corridor_room c30 p1 | stall 59 s | 10.5 / 16.1 | 1.38 | -123 | standing on path | standing (1) | 0 | through clutter's band |
| eval 2000006 | laboratory/island c19 p2 | stall 36 s | 2.4 / 15.7 | 2.02 | 97 | walking | standing (1) | 1 | open |
| eval 2000002 | office/U c10 p6 | stall 56 s | 6.5 / 19.1 | 1.67 | -152 | standing on path | standing (4) | 1 | sealed |
| eval 2000003 | office/box c26 p6 | stall 61 s | 7.8 / 11.4 | 1.75 | 144 | standing, 0.40 m aside | standing (4) | 0 | through clutter's band |

## Unit tests

- `test_the_field_goes_round_a_standing_person_not_round_a_walking_one`: a synthetic grid with a person
  midway between robot and carrot.
  - A walking person (0.5 m/s) leaves the field identical.
  - A standing one (0.05 m/s) raises the robot's cost-to-go by more than 0.5 m, makes the way toward the
    person uphill, and leaves the field abeam the person 1.6 m aside on the way down and as without them.
- `test_offline_labels_reproduce_the_driven_label_round_a_standing_person`: a synthetic DART episode with a
  person standing below the box, where the teacher would otherwise pass.
  - The teacher goes over the box from the start.
  - `labels.label`, reading `people_pose` and `people_vel`, reproduces the driven y bit for bit over 60
    steps.
- `test_a_plan_with_no_walkable_section_keeps_zero_walkers`, over the 50 training rooms:
  - a room has nobody exactly when its floor plan has no walkable cell;
  - a corridor-family room with nobody has a corridor under 2.2 m.
- Results:
  - the named files (`tests/unit/test_teacher_field.py`, `test_teacher_drive.py`,
    `sim/tests/test_t1_scenes.py`, `test_people_yield.py`) pass;
  - the full suite (tests/unit, invariance, golden, benchmark, sim/tests) under polite_run: **865 passed,
    7 skipped** (CUDA), in 4 min 41 s (after the sink move and its test were dropped);
  - ruff check and format are clean on the touched files.

## Stale under this change (left in place, untouched)

- **Every stored label directory and open-loop pilot.** `labels.PARAMS` changed (stand_m), so the label
  hash changes. They were already stale smokes after sprint 28b.
- **The two-room smoke batch** `data/derived/twin_batches/20261013T111719Z` and its ego re-render
  `20261013T115701Z`. Their teacher labels change. Their rooms (seeds 1000000 and 1000001) draw the same.
- **The figures under `data/figures/wp2-t1-scenes`.** 9 of 58 room draws changed.
- **The sprint 29a room cache** (scratchpad `sprint29a/rooms`) for seeds 1000003 and 1000009.

## Deliberately left alone

- **The spin cost (W_SPIN), the social term, the hard clearance, the stall recovery, the people rules.**
  The brief kept them. The 2000003 trace (from the run with the sink move) points at the spin cost for
  standing people (see open question 2).
- **The route-progress stall cut in the harness.** It is the bar's budget rule since sprint 28b. Changing
  it would break comparability with the earlier rows.
- **No third radius**, as briefed. STAND_M stays at PASS_M.
- **docs/status/\*, and the other agent's files** (the readout proposal, the note drafts).

## Open questions for the PI

1. **The bar is still not met: 9 of 24 at 0.5 m, 11 of 24 at 0.6 m (p5 0.48 m on training).** The stalls
   at 0.5 m split three ways:
   - 5 where the person's disc and walls or clutter seal the way round within view;
   - 4 where the only way round passes clutter closer than R_DISC;
   - 6 where a clean way round exists and the robot does not take it (in 2000001 nobody stands to the
     teacher at the end).

   Backing off (decision 32's next step) addresses the first group. Which group should come first?
2. **The spin cost near a standing person.** In the one traced open room, the robot faces a standing
   person and stops rather than turns. The spin cost (W_SPIN, "stops rather than spins" near a person
   ahead) applies to standing people too, though HM-c's sideways motion only matters for someone moving.
   Should W_SPIN apply to walking people only? It is one line; it was not tried, being outside this brief.
3. **The literal reading failed the clearance bar.** The disc as ordinary occupancy pulled the robot to
   0.8 m from the person (p5 0.17 m). Is the refinement accepted as the reading of "occupancy with the
   pass clearance": the band blocked rather than dear, while the carrot stream stays untouched? (The
   second refinement, the sink move, was dropped after review: it could put the field's source in a wall,
   and without it every room ends the same way.)
4. **The stall cut counts a backwards detour as no progress.** Should the bar's harness measure progress
   as displacement, or as cost-to-go decrease, before backing off is judged?
