# WP2: the stop-rather-than-spin cost applies to walking people only; the rehearsal's stall cut measures the base's displacement (2026-10-14, sprint 29c)

> **Orchestrator's ruling (2026-10-14, 13:35): tried and reverted.** The change gained no room, added a contact from a
> person who steps back and forth (read as standing and walking by turns) and dropped the training p5 clearance
> under the 0.5 m line, so the teacher stays as sprint 29b committed it (`flybrain/teacher/mppi.py` at 3ae28a1). This
> record stands as the documented negative; the net-displacement stall cut stays in the rehearsal harness as a
> diagnostic. Every number is a smoke until the registration note is filed.
> The quality pass after 29b added `rule_version` (`RULE_VERSION = 1`) to `labels.PARAMS`, so a rule change on the
> same constants now changes the label hash (open question 4 below and the bold claim under the rule predate it).

Status: **a smoke, not a result.** Nothing here is registered. Every number stays a smoke until the
registration note is filed. The teacher's costs are [design]. CPU only: the kinematic rehearsal harness, no
Isaac, no GPU. **Not run in Isaac.**

Why: sprint 29b (docs/decisions/wp2-standing-person.md, open question 2) traced room 2000003. There the
robot faced a standing person and stopped rather than turned, because W_SPIN applied to any person ahead
within reach. A standing person is blocked occupancy in the cost-to-go field since sprint 29b. The
orchestrator's ruling for this sprint: W_SPIN for walking people only is a cost setting within the plan's
teacher definition (docs/04 1.5). Backing off is the PI's call and is not in this sprint.

## What changed

| Path | Lines (before, after) | What |
|---|---|---|
| `flybrain/teacher/mppi.py` | 191, 193 | `cost`: the W_SPIN term needs a walking person ahead within reach; module docstring and the W_SPIN comment |
| `tests/unit/test_teacher_field.py` | 156, 157 | the spin-cost test uses a walking person (0.5 m/s across), and a standing one ahead now costs nothing extra; renamed `test_near_a_walking_person_ahead_turning_costs_more_than_stopping` |
| `tests/unit/test_teacher_drive.py` | 171, 187 | one test (below) |
| scratchpad `sprint29c/harness.py` (not in the repo) | 256 (29b copy), 276 | the stall cut is net displacement; sprint 29b's route-progress cut is recorded alongside it (below) |

**The rule.** The spin cost applies when a person is ahead within R_BODY + R_PERSON + SOCIAL (1.58 m) and
that person's observed speed is at least V_STILL (0.1 m/s). The code reuses the speed mask the social term
already computes (`still`, speed under V_STILL), so the term needs `~still & ahead & near`. **This is a
condition on existing constants (V_STILL, W_SPIN, V_SLOW, SOCIAL). It adds no constant, so `labels.PARAMS`
is unchanged and so is the label hash.** None of the 39 stored label manifests under data/derived carries
`stand_m`, so none has sprint 29b's hash, and nothing stored shares a hash with labels from this code. The
hash still does not tell 29b's teacher from this one (open question 4).

Unchanged: the field (`mppi.field`, STAND_M, the blocked band), the social term (SOCIAL, PASS_M, W_SOCIAL,
W_HIT), the hard clearance, the stall recovery, `drive.py`, `labels.py`, the people rules and the planner.

## The harness's stall cut (scratchpad `sprint29c/harness.py`)

The harness is a copy of sprint 29b's, with its rooms cache copied as well (`sprint29c/rooms`, the same 24
draws). The changes:
- **The cut.** A stall is now under 0.5 m of net displacement of the base over 30 s (rule "net"), so a
  detour that first goes backwards is no longer cut.
- **The old rule alongside.** Sprint 29b's rule (under 0.5 m of route progress in 30 s, rule "route") is
  recorded too. The episode runs until both rules have fired or it ends (arrival, contact, 90 s). It writes
  one row per rule: the state at the moment that rule fired, or the real end if it never fired.
- **The same episode.** Up to its cut, each row is that single-rule episode step for step.
- **Wall s.** Per row it is the time to that row's end.

Everything else is as in sprint 29b: clean episodes, 90 s, walkers off sections under 2.6 m, the people
detour (pass_m 0.5), model scans, bumper clearances.

**Check against the committed run.** The committed code (HEAD 3ae28a1, run before mppi.py was edited) under
the "route" rule reproduces sprint 29b's `out_s50d.jsonl`. All 24 rows are identical in end, end time, path,
end pose and every people-clearance sample.

**Stalls cut while the base was moving.** Of sprint 29b's 14 "stalled" outcomes on the committed code, the
route rule cut 3 while the base had moved at least 0.5 m over the last 30 s, so the net rule had not fired:
1000000, 2000002 and 2000006. All three stall later under the net rule:
- 1000000 at 44.8 s (route rule 44.5 s);
- 2000002 at 59.5 s (55.96 s);
- 2000006 at 70.7 s (36.0 s).

No outcome changes. The coarse traces in `out_s50d.jsonl` (0.5 s rows) give 4. The fourth, 1000014, had
moved about 0.7 m in the 30 s before its route cut at 34.3 s, but the net rule had already fired at 32.3 s.
In the other 10 stalled rooms the net rule fires at the same step to 2 s before the route rule
(1000002 is cut at 30.0 s, the first step a cut can fire, by both).

## Acceptance: the rehearsal harness

The same 16 training and 8 evaluation rooms were run twice, each through `scripts/polite_run.sh -c 6 -m 32G
-g none -t ...` on 6 workers:
- the committed code, as the reference: 369 s of wall time (`sprint29c/out_ref.jsonl`);
- W_SPIN for walking people only: 371 s (`sprint29c/out_walk.jsonl`).

| Run | Cut | Split | Success | Contacts static / person | Timeouts (stalled) | p5 people clearance | Min people clearance | Path over reference (successes) | Wall s per episode |
|---|---|---|---|---|---|---|---|---|---|
| 29b committed (out_s50d) | route | train 16 | 7 of 16 | 0 / 1 | 8 (8) | 0.53 m | 0.00 m | 1.10 | 80 |
| 29b committed (out_s50d) | route | eval 8 | 2 of 8 | 0 / 0 | 6 (6) | 0.64 m | 0.27 m | 1.01 | 86 |
| 29b committed, rerun | route | train 16 | 7 of 16 | 0 / 1 | 8 (8) | 0.53 m | 0.00 m | 1.10 | 80 |
| 29b committed, rerun | route | eval 8 | 2 of 8 | 0 / 0 | 6 (6) | 0.64 m | 0.27 m | 1.01 | 87 |
| 29b committed, rerun | **net** | train 16 | 7 of 16 | 0 / 1 | 8 (8) | 0.53 m | 0.00 m | 1.10 | 79 |
| 29b committed, rerun | **net** | eval 8 | 2 of 8 | 0 / 0 | 6 (6) | 0.66 m | 0.27 m | 1.01 | 93 |
| **29c: W_SPIN walking only** | route | train 16 | 7 of 16 | 0 / 1 | 8 (8) | 0.49 m | 0.00 m | 1.09 | 81 |
| **29c: W_SPIN walking only** | route | eval 8 | 2 of 8 | 0 / 1 | 5 (5) | 0.57 m | 0.00 m | 1.01 | 90 |
| **29c: W_SPIN walking only** | **net** | train 16 | 7 of 16 | 0 / 1 | 8 (8) | 0.49 m | 0.00 m | 1.09 | 81 |
| **29c: W_SPIN walking only** | **net** | eval 8 | 2 of 8 | 0 / 1 | 5 (5) | 0.57 m | 0.00 m | 1.01 | 89 |

The eval person contact in the 29c rows is room 2000000.

**The bar (success at least 95%, no collision, p5 at least 0.5 m) is not met, and the change does not move
toward it:**
- **Arrivals:** 9 of 24 under both cuts, the same 9 rooms as the committed code.
- **Person contacts:** 2 (1000007, now at 38 s instead of 30 s, and 2000000, new) against 1.
- **p5 on the training rooms:** 0.49 m against 0.53 m.

As briefed, nothing else was iterated.

Per room (end, s):

| Seed | 29b, route cut | 29b, net cut | 29c, route cut | 29c, net cut | Draw |
|---|---|---|---|---|---|
| 1000000 | stall 45 | stall 45 | stall 46 | stall 47 | corridor/L p2 |
| 1000001 | arrival 49 | arrival 49 | arrival 48 | arrival 48 | laboratory/island p4 |
| 1000002 | stall 30 | stall 30 | stall 30 | stall 30 | corridor/U p6 |
| 1000003 | arrival 52 | arrival 52 | arrival 52 | arrival 52 | office/U p0 |
| 1000004 | arrival 64 | arrival 64 | arrival 64 | arrival 64 | laboratory/island p6 |
| 1000005 | stall 49 | stall 48 | stall 49 | stall 49 | corridor/U p2 |
| 1000006 | arrival 56 | arrival 56 | arrival 56 | arrival 56 | home/corridor_room p1 |
| 1000007 | person 30 | person 30 | person 38 | person 38 | home/corridor_room p3 |
| 1000008 | arrival 49 | arrival 49 | arrival 48 | arrival 48 | home/box p6 |
| 1000009 | arrival 68 | arrival 68 | arrival 68 | arrival 68 | corridor/U p0 |
| 1000010 | stall 58 | stall 58 | stall 58 | stall 58 | home/L p1 |
| 1000011 | arrival 54 | arrival 54 | arrival 50 | arrival 50 | corridor/U p2 |
| 1000012 | stall 53 | stall 52 | stall 53 | stall 51 | corridor/U p5 |
| 1000013 | stall 45 | stall 44 | stall 45 | stall 47 | corridor/U p4 |
| 1000014 | stall 34 | stall 32 | stall 34 | stall 38 | laboratory/box p5 |
| 1000015 | stall 52 | stall 52 | stall 53 | stall 46 | home/corridor_room p6 |
| 2000000 | stall 45 | stall 44 | person 21 | person 21 | office/box p6 |
| 2000001 | stall 49 | stall 48 | stall 49 | stall 48 | laboratory/island p1 |
| 2000002 | stall 56 | stall 60 | stall 69 | stall 71 | office/U p6 |
| 2000003 | stall 61 | stall 60 | stall 61 | stall 60 | office/box p6 |
| 2000004 | stall 59 | stall 59 | stall 59 | stall 59 | office/corridor_room p1 |
| 2000005 | arrival 55 | arrival 55 | arrival 55 | arrival 55 | laboratory/box p2 |
| 2000006 | stall 36 | stall 71 | stall 72 | stall 70 | laboratory/island p2 |
| 2000007 | arrival 33 | arrival 33 | arrival 33 | arrival 33 | office/box p1 |

### The failures classified again (29c, net cut, 15 rooms)

The classification uses sprint 29b's method (`sprint29c/sealed.py`, a copy). At each end state the field is
rebuilt as `mppi.field` does, on the floor plan plus the clutter's exact shapes. The question is whether the
robot's cell and the field's sink share a component within the 5 m view, either with blocked cells removed
or off all occupancy (clutter's dear band removed as well).

- **Sealed in view: 4.**
  - 1000002, 1000005 and 1000010 are sealed.
  - In 1000000 the robot stands inside a standing person's blocked band (1.10 m from the centre, against
    1.215 m). It froze there (mean |omega| 0.00 over its last 10 s).
- **Open only through clutter's band: 3:** 1000013, 1000015 and 2000004.
- **Open off all occupancy: 8.**
  - The two contacts are 1000007 and 2000000.
  - In 1000014 and 2000001 nobody stands to the teacher at the end, so 'open' says nothing about the
    standing-person field there.
  - The others are 1000012, 2000002, 2000003 and 2000006.

Sprint 29b's committed run, reclassified under the net cut, splits 5 / 4 / 6 as before. The rooms move
between groups from run to run (1000000, 1000012, 1000015, 2000002, 2000006). On 24 rooms this is the same
room-to-room churn sprint 29b reported.

**What the change did.** The trace columns below give the robot's mean |omega| and |v_x| over its last 10 s.
They also give the share of trace rows in which the nearest person is ahead within W_SPIN's reach and reads
standing or walking to the teacher.
- **Standing person ahead at the end:** 1000002, 1000005, 1000010 and 1000015, with 90 to 100% of rows.
  - The robot now turns there: mean |omega| 0.42 to 0.57 rad/s, against 0.05 to 0.24 rad/s on the
    committed code.
  - It gets no farther. Three of these rooms are sealed in view, and 1000015 is open only through clutter's
    band.
- **The rooms that are open off all occupancy (stalls only):** no standing person was ahead within reach at
  the end in either run (0%), so W_SPIN does not hold them. In 2000003, the room traced in sprint 29b, the
  robot now faces away from the nearest standing person (bearing 171 deg, 1.6 m). It dithers in the stall
  recovery: yaw swings between 3.1 and 3.9 rad, and v_x alternates between +0.2 and -0.17 m/s. It does not
  take the open way. Why the open way is not taken in these rooms is not established here.

**The new contact, 2000000** (office/box, 6 people, at 21.4 s). Between 12 and 21 s, the teacher saw the
nearest person, who was in the crowd's yield state, alternate between standing (0 m/s) and walking at
1.12 m/s. The 0.5 s trace rows show the velocity flip between (0.31, 1.08), (0, 0) and (-0.31, -1.08) m/s:
the person steps back and forth along one line. Each step on which the person reads standing switches the
spin cost off and puts the person's disc into the field. On those steps the robot turns toward the way
round, and the next walking reading turns the cost back on. The people clearance fell from 0.93 m at 13.5 s
to 0.20 m at 20 s, while the robot turned at 0.1 to 0.3 m/s. Contact came at 21.4 s, with the robot at
0.26 m/s, turning at -0.68 rad/s. On the committed code the same flicker left the spin cost on at every
step, and the robot stalled there at 44 s with no contact.

**1000007** (the committed run's contact). The person stood from 29.5 s. With the spin cost off, the robot
turned toward them while still moving and closed from 1.67 to 1.10 m (centres). It then held for 4.5 s.
The stall recovery (from 36 s) drove it to 0.77 m, and the person walked on into it at 37.9 s (velocity
(0.42, 0.86) m/s at 37.5 s). It is the same walking-person case as sprint 29b, 8 s later.

### Traces of the failed rooms (29c, net cut)

The columns, from left to right:
- **End state:** the distance between centres and the bearing from the robot's heading to the nearest person.
- **Crowd's state:** that person's state in the crowd's own rule (yield state, standing aside or on the path).
- **Teacher's view:** the same person as the teacher sees them, with how many people stand to the teacher
  in brackets.
- **Detours:** the number of detours.
- **Way to the sink:** as in the classification above.
- **Last 10 s:** the robot's mean |omega| / |v_x|, and the share of rows in which a standing / walking person
  is ahead within reach, for the committed code and for 29c.

| Room | Draw | End | Route progress / length (m) | Centres (m) | Bearing (deg) | Person (crowd) | Person to the teacher (standing count) | Detours | Way to the sink | Last 10 s, 29b: |omega| / |v_x|; standing / walking ahead | Last 10 s, 29c |
|---|---|---|---|---|---|---|---|---|---|---|---|
| train 1000002 | corridor/U c11 p6 | stall 30 s | 0.2 / 16.7 | 1.25 | 86 | standing on path | standing (4) | 0 | sealed | 0.21 / 0.11; 100% / 0% | 0.42 / 0.09; 90% / 0% |
| train 1000000 | corridor/L c10 p2 | stall 47 s | 5.4 / 19.6 | 1.10 | -74 | standing on path | standing (1) | 0 | robot inside the band | 0.05 / 0.04; 100% / 0% | 0.00 / 0.00; 100% / 0% |
| train 1000005 | corridor/U c16 p2 | stall 49 s | 6.3 / 21.2 | 1.30 | -17 | standing, 0.40 m aside | standing (1) | 0 | sealed | 0.07 / 0.05; 100% / 0% | 0.43 / 0.11; 100% / 0% |
| train 1000007 | home/corridor_room c20 p3 | person 38 s | 8.2 / 14.9 | 0.58 | -105 | standing, 0.02 m aside (walked on into the robot) | moving (1) | 1 | open | 0.31 / 0.31; 35% / 10% | 0.31 / 0.13; 80% / 10% |
| train 1000010 | home/L c15 p1 | stall 58 s | 9.8 / 12.3 | 1.25 | 9 | standing, 0.40 m aside | standing (1) | 0 | sealed | 0.05 / 0.04; 100% / 0% | 0.42 / 0.11; 100% / 0% |
| eval 2000000 | office/box c14 p6 | person 21 s | 5.6 / 11.4 | 0.57 | 104 | standing, 0.06 m aside (stepping back and forth) | moving (2) | 0 | open | 0.35 / 0.15; 65% / 35% | 0.58 / 0.21; 35% / 35% |
| train 1000013 | corridor/U c10 p4 | stall 47 s | 5.1 / 11.4 | 1.53 | -109 | standing, 0.40 m aside | standing (2) | 1 | through clutter's band | 0.34 / 0.07; 0% / 0% | 0.52 / 0.09; 35% / 0% |
| train 1000014 | laboratory/box c26 p5 | stall 38 s | 1.8 / 11.7 | 1.95 | -119 | standing, 0.27 m aside | moving (0) | 0 | open | 0.66 / 0.18; 0% / 0% | 0.56 / 0.11; 0% / 0% |
| train 1000012 | corridor/U c17 p5 | stall 51 s | 3.9 / 20.6 | 1.92 | 11 | standing, 0.29 m aside | moving (2) | 0 | open | 0.40 / 0.14; 0% / 0% | 0.60 / 0.16; 0% / 0% |
| eval 2000001 | laboratory/island c12 p1 | stall 48 s | 5.0 / 12.4 | 1.75 | 151 | standing, 0.06 m aside | moving (0) | 1 | open | 0.44 / 0.09; 0% / 0% | 0.45 / 0.12; 0% / 0% |
| train 1000015 | home/corridor_room c25 p6 | stall 46 s | 5.6 / 10.8 | 1.47 | -78 | standing, 0.40 m aside | standing (5) | 1 | through clutter's band | 0.24 / 0.09; 100% / 0% | 0.57 / 0.10; 100% / 0% |
| eval 2000004 | office/corridor_room c30 p1 | stall 59 s | 10.4 / 16.1 | 1.43 | -125 | standing on path | standing (1) | 0 | through clutter's band | 0.45 / 0.10; 0% / 0% | 0.49 / 0.10; 0% / 0% |
| eval 2000002 | office/U c10 p6 | stall 71 s | 6.5 / 19.1 | 1.26 | -96 | standing, 0.40 m aside | standing (2) | 5 | open | 0.25 / 0.06; 0% / 0% | 0.02 / 0.01; 0% / 0% |
| eval 2000003 | office/box c26 p6 | stall 60 s | 8.0 / 11.4 | 1.63 | 171 | standing, 0.40 m aside | standing (4) | 0 | open | 0.54 / 0.10; 0% / 0% | 0.49 / 0.16; 0% / 0% |
| eval 2000006 | laboratory/island c19 p2 | stall 70 s | 4.4 / 15.7 | 1.33 | 102 | standing, 0.40 m aside | standing (1) | 1 | open | 0.49 / 0.12; 0% / 0% | 0.59 / 0.14; 0% / 0% |

## Unit tests

- **`test_near_a_walking_person_ahead_turning_costs_more_than_stopping`** (updated). For a person walking
  across (0.5 m/s), 1.28 m ahead:
  - turning in place costs W_SPIN more, and stopping is cheaper;
  - the term is absent for the same person behind or farther away;
  - it is absent for one standing ahead (0.05 m/s).

  The test asserted the old rule, with a standing person ahead paying W_SPIN, so it had to change.
- **`test_offline_labels_reproduce_the_driven_label_turning_round_a_standing_person_ahead`** (new). The
  synthetic DART episode of `test_teacher_drive.py`, with a person standing 1.4 m dead ahead, within the
  1.58 m reach:
  - within 60 steps the robot's heading turns by more than 0.5 rad, to -0.73 rad. Under the committed cost
    (HEAD's `mppi.cost` patched in, scratch probe) it ends at 0.09 rad;
  - `labels.label`, reading `people_pose` and `people_vel`, reproduces the driven y bit for bit.
- **Results:**
  - `tests/unit/test_teacher_field.py` and `test_teacher_drive.py`: 19 passed;
  - the full suite (tests/unit, invariance, golden, benchmark, sim/tests) under polite_run: **866 passed,
    7 skipped** (CUDA), in 4 min 41 s;
  - ruff check and format are clean on the three touched repo files.

## Stale under this change (left in place, untouched)

- **Every stored label directory and open-loop pilot.** They were already stale after sprint 29b (PARAMS
  changed then). This change does not alter the hash.
- **The two-room smoke batch** `data/derived/twin_batches/20261013T111719Z` and its ego re-render
  `20261013T115701Z`. Their teacher labels change again.

## Deliberately left alone

- **Backing off.** The PI's call, as ruled.
- **The field, STAND_M, the social term, the hard clearance and the stall recovery.** The brief kept them.
- **The crowd's back-and-forth stepping (sim/scenes/people.py).** It is outside this area. It is what
  turns the spin cost on and off in 2000000.
- **The 90 s limit and every other harness rule.**
- **docs/status/\* and the decisions of other sprints.**

## Open questions for the PI

1. **The bar is not met, and this change alone does not help.** It gives 9 of 24, as before, and one more
   person contact (2000000). p5 on the training rooms is 0.49 m. Where a standing person is ahead, the robot
   now turns as intended, but those rooms are sealed in view (3) or open only through clutter's band (1).
   What remains:
   - backing off for the sealed rooms (4 here, with 1000000's robot frozen inside a band);
   - the clutter band (3 rooms);
   - the 8 rooms open off all occupancy, where neither W_SPIN nor a seal holds the robot.
2. **Keep or revert?** The spin cost now switches with a person's observed speed. A yielding person who
   steps back and forth reads standing on some steps and walking on others, and in 2000000 that let the
   robot close to contact while turning. Options:
   - keep the change, and smooth the speed the teacher reads;
   - keep the change, and stop the crowd's back-and-forth stepping;
   - revert to W_SPIN for any person.
3. **The stall cut.** The net-displacement cut is in the harness. On the committed code it changes no
   outcome: 3 of 14 stalls had been cut while the base moved, and all three stall later. Should it stand as
   the bar's budget rule from now on? Cost-to-go decrease was the other candidate in sprint 29b's question 4.
4. **The label hash and teacher code.** `labels.PARAMS` carries constants only. A change of rule on the same
   constants, like this one, keeps the hash, and `labels.write` would overwrite a directory of the same hash.
   Nothing stored is affected (no stored label has sprint 29b's hash). Should the label spec carry a teacher
   version?
