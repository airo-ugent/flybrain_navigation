# WP3 record: the closed-loop episode ends at goal-region arrival; the goal-only arm; the registered seed (sprint 25, task 1; decision 18 in sprint 26, task 1)

Status: done 2026-10-12; decision 18 applied in sprint 26 (next section). **A smoke, not a result.** The PI decisions of 2026-10-12 (items 3 and 6) are
decisions, not yet the OSF registration: every number below stays a smoke until the registration note is
filed. Stand-ins otherwise as in wp3-closed-loop-k5.md (Poisson background 2 Hz at gain 0.06875 mV, g_fe
0.05, ties_fixed, no synapse threshold, s = 1, the linear law as u_goal, HM-c kappa_c 0.25 m, 20 ms delay,
the placeholder field set, 64 spp, flyvis on cuda, twin batch 20261009T083448Z, bundle
`050635f1c8d62d3b`, no rate limit).

## Decision 18 applied (sprint 26, task 1, 2026-10-12)

**A smoke, not a result.** PI decision 18 is a decision, not yet the OSF registration: every number in this
section stays a smoke until the registration note is filed. No Isaac run; every number is a rescore of
stored streams.

**The rule.** An episode ends at its first contact or at its first step in the scorer's goal region, that
step included (contact wins a tie): within `navigation.GOAL_M` = 0.5 m of the route's end (docs/04 section
1.8, the success radius) and past half the route. The runner and the scorer share it: the constant is
`flybrain/metrics/navigation.py`'s `GOAL_M` and the test is its `goal_time` (unchanged), called by
`closed_loop_batch.in_goal` (one step, the runner's loop) and `goal_step` (streams). At an arrival the last
progress sample snaps to the route's length, so pSPL at arrival is min(1, route length over executed path).
The carrot's 0.3 m (`route.ARRIVAL_M`, docs/05 5.2) stays as the carrot's own `arrived` flag: the goal
controller does not read it (u_goal comes from f_c alone); `rl_env`'s termination and `t1_episode` do, so it
is kept, still recorded in the streams and in the manifests' `metrics.arrived`; the batch runner no longer
reads it.

| Path | Lines | What |
|---|---|---|
| `sim/tasks/closed_loop_batch.py` | 580 | `in_goal`, `goal_step`; `end_of(z, route)`, `cut(z, route)` (route whole, progress snapped at an arrival, idempotent: a cut episode cuts to itself), `ending(z, route)` (`arrival_step` is now the first goal-region step). The loop holds a base from its first goal-region step (`in_goal` on the carrot's progress). The manifest's parameters gain `goal_m` and `progress_at_arrival`; `episode_ends_on` names decisions 6 and 18. `every_episode_ran` reads `ended_by` (the carrot's flag no longer marks an ended episode) |
| `scripts/score_closed_loop.py` | 312 | `--end-rule {stored,goal}`. **The flag decides, not the manifests.** `stored` (default): as before, streams scored as stored and checked against their manifests (runs from the decision-18 runner are already cut and snapped, so they need nothing more; older runs score under their own rule). `goal`: `closed_loop_batch.cut` on the stored streams (the 0.5 m point lies on the stored path before any 0.3 m cut; the route is stored whole), `ended_by` and `end_step` from the cut, no comparison with the manifests' progress and path (they hold the old rule). The rule joins the output key (`sources.end_rule`) and results.yaml (`end_rule`), so a rescore never lands in a stored-rule directory and stored-rule keys and files do not change |
| `sim/scenes/route.py` | 64 | comment only: `ARRIVAL_M` is the carrot's flag; episodes end at `navigation.GOAL_M` |
| `sim/tests/test_closed_loop_batch.py` | 267 | the arrival test rewritten for the 0.5 m cut (goal step 35 against the carrot's 37 on a synthetic zigzag), the snap (progress equal to the route, pSPL the route over the path, input unchanged), idempotence, contact first and on the same step, before half the route, never arriving; a new scorer test on two stored episodes (one cut at 0.3 m, one whole) under both rules, with distinct output keys and `end_rule` only in the goal rescore |

**Checks.** `ruff check .` and `ruff format --check .` clean; tests on CPU as in the sprint's handoff. The
one-rule scores `fa7693e98700cc28` (22 runs) and the smoke scores `1babf03093cb4738` rescore under
`--end-rule stored` (scratch `--root`) with `episodes.csv` and `results.yaml` byte-identical for both, and
`criterion.csv` byte-identical for `fa7693e98700cc28` (`1babf03093cb4738` has none: one arm, the criterion
not applied); only the manifest's git SHA (and dirty flag) differ.

**Rescores (new directories, nothing overwritten).**
- Smoke `closed_loop_batch/20261012T145003Z` under `goal`: scores `closed_loop_scores/f8f85ab80892ca99`,
  MLflow E3-closedloop `a0996ab120e645a9871ef8af482d2383`, figures `figures/E3_closedloop/scores-f8f85ab80892ca99/`.
- The 22 one-rule runs (`~/data/flybrain/logs/closed-loop-k5-rule2/runs.txt`) under `goal`: scores
  `closed_loop_scores/2eefe33a5bbafaeb`, MLflow E3-closedloop `aa2b7a107a1543fab43720d40ba7b7cf`, figures
  `figures/E3_closedloop/scores-2eefe33a5bbafaeb/`.

Smoke, per room (goal arm, nominal; the end is the scorer's goal time, so end t = goal time):

| Room | Ended by | End step (0.5 m) | End step (0.3 m, sprint 25) | Route (m) | Path (m) | Path / route | pSPL 0.3 m | pSPL decision 18 |
|---|---|---|---|---|---|---|---|---|
| e00 | arrival | 585 | 1124 | 7.34 | 3.97 | 0.54 | 0.608 | 1.000 |
| e01 | contact | 226 | 226 | 6.75 | 1.53 | 0.23 | 0.257 | 0.257 |
| e02 | arrival | 582 | 795 | 7.32 | 3.95 | 0.54 | 0.656 | 1.000 |
| e03 | arrival | 481 | 574 | 6.41 | 3.25 | 0.51 | 0.609 | 1.000 |
| e04 | arrival | 611 | 1153 | 7.58 | 4.14 | 0.55 | 0.614 | 1.000 |
| e05 | arrival | 694 | 1243 | 8.33 | 4.71 | 0.57 | 0.635 | 1.000 |
| e06 | arrival | 430 | 494 | 5.95 | 2.90 | 0.49 | 0.580 | 1.000 |
| e07 | arrival | 552 | 729 | 7.05 | 3.74 | 0.53 | 0.643 | 1.000 |
| e08 | arrival | 595 | 1134 | 7.43 | 4.03 | 0.54 | 0.609 | 1.000 |
| e09 | contact | 236 | 236 | 7.95 | 1.60 | 0.20 | 0.224 | 0.224 |
| e10 | arrival | 561 | 764 | 7.13 | 3.80 | 0.53 | 0.649 | 1.000 |
| e11 | arrival | 466 | 546 | 6.28 | 3.15 | 0.50 | 0.601 | 1.000 |
| e12 | arrival | 653 | 1200 | 7.96 | 4.43 | 0.56 | 0.625 | 1.000 |
| e13 | arrival | 461 | 537 | 6.23 | 3.12 | 0.50 | 0.598 | 1.000 |

Goal-arm mean pSPL 0.891 (0.3 m: 0.565).

The one-rule K = 5 runs (compiled step, the old arms, no goal arm; 352 episodes): 308 end at arrival, 44 at
a contact (e01 and e09 in every batch), none at 30 s (95 of them never came within the carrot's 0.3 m). Per
arm, mean pSPL nominal / T4.1 and the drop from nominal (nominal less the T4.1 mean), under each rule
(whole: `fa7693e98700cc28`; 0.3 m: the sprint 25 preview, recomputed; 0.5 m unsnapped: a diagnostic, not a
rule; decision 18: `2eefe33a5bbafaeb`):

| Arm | Whole | Drop | 0.3 m preview | Drop | 0.5 m, no snap | Drop | Decision 18 | Drop |
|---|---|---|---|---|---|---|---|---|
| connectome | 0.487 / 0.495 | -0.0086 | 0.556 / 0.538 | +0.0178 | 0.504 / 0.501 | +0.0029 | 0.9036 / 0.9033 | +0.0003 |
| N1-8b236d | 0.488 / 0.502 | -0.0141 | 0.551 / 0.548 | +0.0038 | 0.504 / 0.502 | +0.0024 | 0.9040 / 0.9040 | +0.0000 |
| N1-95ca00 | 0.495 / 0.511 | -0.0154 | 0.553 / 0.552 | +0.0013 | 0.507 / 0.502 | +0.0045 | 0.9043 / 0.9038 | +0.0005 |
| N1-af82dc | 0.497 / 0.504 | -0.0072 | 0.557 / 0.547 | +0.0100 | 0.504 / 0.501 | +0.0032 | 0.9040 / 0.9036 | +0.0003 |
| N1-c11471 | 0.497 / 0.513 | -0.0159 | 0.552 / 0.552 | +0.0005 | 0.505 / 0.502 | +0.0031 | 0.9040 / 0.9038 | +0.0002 |
| N1-e9af50 | 0.495 / 0.517 | -0.0216 | 0.554 / 0.548 | +0.0055 | 0.505 / 0.502 | +0.0038 | 0.9041 / 0.9036 | +0.0005 |
| N3c-02df61 | 0.487 / 0.495 | -0.0072 | 0.547 / 0.539 | +0.0085 | 0.505 / 0.501 | +0.0035 | 0.9040 / 0.9035 | +0.0005 |
| N3c-3dc1cb | 0.490 / 0.495 | -0.0048 | 0.551 / 0.542 | +0.0097 | 0.504 / 0.501 | +0.0027 | 0.9040 / 0.9033 | +0.0007 |
| N3c-6b2b2c | 0.491 / 0.497 | -0.0060 | 0.556 / 0.545 | +0.0109 | 0.505 / 0.501 | +0.0034 | 0.9040 / 0.9035 | +0.0005 |
| N3c-8a1dad | 0.485 / 0.496 | -0.0108 | 0.547 / 0.534 | +0.0133 | 0.505 / 0.501 | +0.0042 | 0.9040 / 0.9033 | +0.0007 |
| N3c-f8fe9c | 0.489 / 0.499 | -0.0100 | 0.552 / 0.540 | +0.0121 | 0.505 / 0.501 | +0.0041 | 0.9038 / 0.9031 | +0.0007 |

Under decision 18 (results.yaml of `2eefe33a5bbafaeb`, descriptive at K = 5, holds null): T4.1 statistic
connectome 0.9033 against rung 80th percentiles N1 0.9038 and N3c 0.9035 (below both); drop connectome
+0.0003, N1 mean +0.0003 (0.0000 to +0.0005), N3c mean +0.0006 (+0.0005 to +0.0007). The drops stay
positive, as in the 0.3 m preview, but at +0.0000 to +0.0007 against +0.0005 to +0.0178 there.

**What the snap does on this route: pSPL saturates at 1 for every arrival.** At the first goal-region step
the executed path is 0.48 to 0.58 of the route's length (median 0.54, all 308 arrivals; the smoke's 12:
0.49 to 0.57). The route is the path of the scripted ideal drive (`rl_env.route_of`: the waypoints of
`commands.ideal_path`), 6.0 to 8.3 m long, while the goal lies 3.3 to 5.1 m from the start in a straight
line (the smoke's 14 rooms, read from the stored routes); the carrot 2.5 m ahead cuts the scripted drive's
turns, and the base reaches the goal region after 2.9 to 4.7 m, about the straight-line distance less the
0.5 m radius. The route length is therefore no shortest path, and with progress snapped to the
route, min(1, route / path) is 1 in every arriving episode; pSPL is then 1 for an arrival and progress over
route (0.21 to 0.26) for a contact. Every arm's mean is 14 rooms at 1 and the two contact rooms (e01 about
0.249, e09 about 0.211, over 22 batches), and every difference between arms and conditions above is the
partial pSPL of those two contacts at about 4.5 s. On this route and with this carrot, decision 18 makes pSPL
an arrival indicator with a contact term, not a path-efficiency measure. For the PI (below, item 4).

## Decision implemented

PI decision 6 (docs/decisions/pi-decisions-2026-10-12.md): pSPL stays as registered, but the episode ends at
goal-region arrival, so the path driven after the goal no longer counts (the after-goal path term that
carried the sign of every K = 5 drop, wp3-closed-loop-drops.md); a goal-controller-only arm joins every batch
as the floor. PI decision 3 for the closed loop: the deterministic uncompiled GPU step and one registered
Poisson kick seed per run.

## What changed

| Path | Lines | What |
|---|---|---|
| `sim/tasks/closed_loop_batch.py` | 554 | **Arrival cut.** `end_of` / `cut` / `ending`: an episode ends at its first contact or at the carrot's `arrived` (within `route.ARRIVAL_M` = 0.3 m of the route's end, docs/05 5.2), that step included ("contact" when both fall on one step), else at 30 s ("time"). `cut` leaves the route whole (review fix; it is not per step). Streams, camera frames and `controller.summary` metrics stop there, so path and progress are those at arrival. The batch stays in lockstep: from its arrival step an environment's base holds still (command zeroed before the delay, twist zeroed, pose held), and the loop stops when every environment has ended. `share`: an environment's stage and wall seconds are its 1 / N share of the batch steps it ran, so the steps after its end are excluded from its metrics too. The manifest records `ended_by`, `end_step`, `end_t`, `arrival_step` and `episode_ends_on` (the `l0` entry no longer carries its own end rule, and `times` says 1 / N over the steps the environment ran; the smoke's 14 manifests keep the older strings); the `every_episode_ran` check accepts an arrival. **Seed and step.** `core_settings`: the run config's `poisson_seed` (absent or null: the bundle config's `seed`, the behaviour before the field existed) and `step` (absent: the bundle config's) reach the core; both, with the engine seed, are written resolved as `core` into run.yaml's config (hence the MLflow run card of the log step) and into every manifest's parameters. The bundle config and the bundle hash are untouched. SMOKE now says every number is a smoke until the registration note is filed |
| `sim/tasks/controller.py` | 540 | `GOAL`, `arms_of`: every bundle carries the arm `goal` (the connectome's instance, readout None) unless its config names its own, so the goal arm is selectable like any arm without moving a bundle hash. `zero_readout` (W = 0, b = 0: the velocity proposal is zero) and `command` (u_goal + W'x + b under HM-c, the one place the blend happens). `Core` and `Controller` take `poisson_seed` (None: `cfg.seed`). The goal arm still runs the connectome's core, so its DN streams exist and its run costs what a rung arm costs; nothing reads them for the command |
| `sim/tasks/closed_loop.py` | 417 | the manifest reads the arm's instance and readout from `bundle.arms` (so the built-in goal arm works there too); no arrival cut in the one-environment runner |
| `scripts/score_closed_loop.py` | 286 | `goal` documented as the reference arm (in the criterion table and the floor, never a rung; the logic was already there). A run that cannot carry the criterion (one arm, no H1 condition, an odd room count) is scored per episode, and results.yaml says why. `ended_by` and `end_step` are copied into episodes.csv when the manifests carry them (older runs: no column, so their outputs do not change). `--root` moves outputs and figures (a scratch rescore; no MLflow run outside `data/`). Figure titles say every number is a smoke until the registration note is filed |
| `experiments/E3_closedloop/directional_k5.yaml` | 25 | `goal` added to the arms (24 batches per chain), `step: deterministic`, `poisson_seed: 0` (the bundle config's seed: the kicks of every earlier K = 5 batch; the registered value goes here) |
| `sim/tests/test_closed_loop_batch.py` | 198 | 3 new tests (CPU, no simulator): the arrival cut on a synthetic episode (cut length, path and progress at arrival, contact first, both on one step, never arriving, the per-environment time share); the goal arm's command (u_goal alone, saturated; `arms_of`); the seed plumbing (`core_settings`, Controller to Core, the kick schedule of seed 0 and seed 7). The existing cut test carries `arrived` |

## Checks

- `ruff check .` and `ruff format --check .`: clean (305 files).
- Tests on CPU (`polite_run -g none`): `tests/` 683 passed, 7 skipped; `sim/tests` 107 passed.
- **Rescore of the one-rule K = 5 scores** `closed_loop_scores/fa7693e98700cc28` (its 22 runs, `--root` in the
  session scratchpad, 9 s): `episodes.csv`, `criterion.csv` and `results.yaml` byte-identical, sources and
  output hashes equal, no mismatch; only the manifest's git SHA and dirty flag differ.
- The sprint 17 (pre-fix) scores `8a93eeb4136554b2` and their batches are no longer on disk (removed in the
  2026-10-12 storage cleanup, storage-cleanup-2026-10-12.md), so they could not be rescored. In their place
  the sprint 10 scores `d0803a34ede7f01f` (two one-environment runs) were rescored into scratch:
  `episodes.csv` byte-identical; `results.yaml` differs only by the `drop_by_rung` block, which the scorer
  gained after those scores were written (sprint 14), not by this change.

## The smoke (goal arm, nominal, deterministic step)

`scripts/polite_run.sh -c 6 -m 48G -g 0 -t arrival-smoke3 -- env OMNI_KIT_ACCEPT_EULA=YES timeout 2400
~/data/flybrain/sim/isaaclab-3.0/.venv/bin/python sim/tasks/closed_loop_batch.py --envs 0 1 2 3 4 5 6 7 8 9
10 11 12 13 --config experiments/E3_closedloop/directional_k5.yaml --arm goal --condition nominal --bundle
data/derived/closed_loop_bundle/050635f1c8d62d3b`, under the GPU 0 lock.

- **14 rooms, not 16.** The first two attempts with all 16 rooms (`arrival-smoke`, then `arrival-smoke2` with
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`) held 10,277 and 10,341 MiB on GPU 0 once the controller
  had loaded, above the 10,240 MiB share, and were stopped before their loop. The compiled step peaked at
  9,493 to 9,749 MiB at N = 16 in the one-rule chain, so **the deterministic step adds about 0.5 to 0.8 GB at
  N = 16 and does not fit the 10 GB share** with this scene. With e00 to e13 the peak was 9,923 MiB.
- Run `data/derived/closed_loop_batch/20261012T145003Z`, 16:50 to 17:11 (wall 1,276 s, 21.3 min, on a card
  at 97% utilisation by another user), exit 0, every check passes: `every_episode_ran`, pose residual
  4.97e-5 against 1e-4, own GPU peak 9,923 MiB, torch peak allocated 1.09 GB. The loop ran 1,244 control
  steps (24.9 s): it stopped when the last room (e05) arrived, before 30 s.
- run.yaml `core`: step deterministic, engine seed 0, Poisson seed 0; every manifest has the same, the
  connectome's instance `abdbef8fd7035e0b` and readout None. In every episode the readout term is 0 and the
  raw command equals u_goal.
- Scores `data/derived/closed_loop_scores/1babf03093cb4738` (MLflow E3-closedloop
  `05b6b0c983fd403d8c0809f1a4237228`; figures `data/figures/E3_closedloop/scores-1babf03093cb4738/`): no
  mismatch; criterion not applied (one arm, nominal only), as results.yaml states.

Per room (pSPL from progress and path at the episode's end; the scorer's goal time is within 0.5 m of the
route's end past half the route):

| Room | Ended by | End step | End t (s) | Scorer goal time (s) | Route (m) | Progress (m) | Path (m) | pSPL |
|---|---|---|---|---|---|---|---|---|
| e00 | arrival | 1124 | 22.48 | 11.70 | 7.34 | 4.995 | 5.587 | 0.608 |
| e01 | contact | 226 | 4.52 | none | 6.75 | 1.732 | 1.527 | 0.257 |
| e02 | arrival | 795 | 15.90 | 11.64 | 7.32 | 4.800 | 4.748 | 0.656 |
| e03 | arrival | 574 | 11.48 | 9.62 | 6.41 | 3.906 | 3.834 | 0.609 |
| e04 | arrival | 1153 | 23.06 | 12.22 | 7.58 | 5.196 | 5.803 | 0.614 |
| e05 | arrival | 1243 | 24.86 | 13.88 | 8.33 | 5.867 | 6.503 | 0.635 |
| e06 | arrival | 494 | 9.88 | 8.60 | 5.95 | 3.451 | 3.324 | 0.580 |
| e07 | arrival | 729 | 14.58 | 11.04 | 7.05 | 4.528 | 4.478 | 0.643 |
| e08 | arrival | 1134 | 22.68 | 11.90 | 7.43 | 5.063 | 5.665 | 0.609 |
| e09 | contact | 236 | 4.72 | none | 7.95 | 1.782 | 1.595 | 0.224 |
| e10 | arrival | 764 | 15.28 | 11.22 | 7.13 | 4.628 | 4.576 | 0.649 |
| e11 | arrival | 546 | 10.92 | 9.32 | 6.28 | 3.775 | 3.673 | 0.601 |
| e12 | arrival | 1200 | 24.00 | 13.06 | 7.96 | 5.543 | 6.170 | 0.625 |
| e13 | arrival | 537 | 10.74 | 9.22 | 6.23 | 3.725 | 3.615 | 0.598 |

- 12 of 14 rooms arrive; e01 and e09 end in a people contact at 4.5 and 4.7 s, as in every earlier batch.
- **The two goal definitions differ.** The carrot's arrival (0.3 m) comes 1.3 to 11.0 s after the scorer's
  goal time (0.5 m); in e00, e04, e05, e08 and e12 the loop circles near the goal for 10 to 11 s before it
  gets within 0.3 m, and that path still counts (path exceeds progress there by 0.59 to 0.64 m). Which
  radius ends the episode (the carrot's 0.3 m of docs/05 5.2, used here as the task asked, or the success
  radius 0.5 m of docs/04 1.8) is for the PI.
- Progress at arrival is 0.58 to 0.70 of the route length: the progress search (forward window 1 m) stalls
  where the route doubles back near its end, so pSPL cannot exceed about 0.7 in these rooms. This is the
  carrot's existing progress rule, unchanged here [verify: whether progress should snap to the route's end
  at arrival].
- No goal-arm number is compared with the K = 5 arms: those ran on the compiled step under the old episode
  end.

## What the chain rerun in sprint 27 will give

The rerun (pilot at the decided point (PI decision 13), bundle, 24 batches of `directional_k5.yaml`, log, score) gives
the K = 5 table with the goal arm as the floor (`floor_beats_goal` per rung arm and condition) and every
episode cut at arrival. A read-only preview on the stored one-rule streams (`fa7693e98700cc28`, compiled
step, the old arms; the per-step streams cut at the carrot's `arrived`, the route left whole as `save` stores
it, and scored with `navigation.score` in the session scratchpad, not a rerun) shows what the cut does:

- Of 352 episodes, 213 end at arrival (median 12.8 s, 10.2 to 27.9 s), 44 at a contact, and 95 never reach
  0.3 m within 30 s although they reach the scorer's 0.5 m goal region. The cut removes 0.74 m of path and
  0.11 m of progress per episode on average.
- **The sign of the drop from nominal turns.** Whole-episode drops are negative for all 11 arms (connectome
  -0.0086); cut at arrival they are positive for all 11 (connectome +0.0178, N1 +0.0005 to +0.0100, N3c
  +0.0085 to +0.0133): T4.1 is worse once the after-goal path no longer counts, as the drops record predicted.
- Mean pSPL rises from about 0.50 to about 0.55 (connectome nominal 0.487 to 0.556, T4.1 0.495 to 0.538).
  A first pass also cut the route, which shortened the 44 contact-ended routes and inflated these levels
  (0.574 and 0.556, drop +0.0181); corrected in review.
- The connectome's cut drop (+0.0178) lies above every rung instance's; at K = 5 this is descriptive only,
  on the compiled step, under the stand-ins.

## Cost

- One goal-arm batch: 21.3 min wall at 14 rooms on the deterministic step on a shared card (loop 0.99 s per
  control step: render 0.65, base 0.19, core 0.090, other 0.05; 3.53 wall s per robot second, 28 times A1 +
  A2). The core's 90 ms per step against 7.3 ms (compiled, N = 16, quiet card) is the deterministic step at
  batch 14 plus the shared card; render doubled against the quiet-card measurement (0.33 s), so the card
  share explains most of the wall.
- The chain grows from 22 to 24 batches. At the one-rule chain's median 11.9 min per batch, about 4.8 h; on
  the deterministic step, if each batch costs what this one did, about 8.5 h of GPU 0 [verify on a quieter
  card]. Arrival shortens batches only when every room has ended: rooms that never arrive run the full
  30 s, so most batches will not stop early.
- **Memory blocks N = 16 on the deterministic step** within the 10 GB share (above). The chain needs either
  two batches of 8 rooms per arm and condition (twice the batches, each lighter), 14 rooms, or a larger
  share; for the PI or the orchestrator before sprint 27.
  Ruled (orchestrator, 2026-10-12 17:50): the share is 12 GB; the batch runner's own-memory check is now
  `own_gpu_under_12GB` (`GPU_CAP_MIB` 12,288 MiB, `sim/tasks/closed_loop_batch.py`).

## Left alone

- `closed_loop_k5.yaml` (the bundle config): not named by the task, and the goal arm and seed do not need
  it; its `step` stays at the default, the run config overrides it.
- `sim/tasks/closed_loop.py`'s own episode end (the one-environment runner, used by DAgger): unchanged.
- The carrot's arrival radius and progress rule (`sim/scenes/route.py`): unchanged; see the open points.

## Stale outputs (none deleted)

- `data/derived/closed_loop_batch/20261012T144057Z/` and `20261012T144605Z/`: empty, the two 16-room
  attempts stopped for memory before writing anything. Logs `~/data/flybrain/logs/arrival-smoke.log` and
  `arrival-smoke2.log`.
- No earlier output is superseded: the K = 5 scores stay valid under the old episode end until the sprint 27
  rerun.

## Open for the PI

1. Which radius ends the episode: the carrot's 0.3 m (implemented) or the 0.5 m success radius.
   Decided 18:45 (decision 18): the 0.5 m radius, progress snapped at arrival; applied in sprint 26 (above).
2. Whether progress snaps to the route's end at arrival (pSPL is capped near 0.7 in these rooms).
   Decided 18:45 (decision 18): the 0.5 m radius, progress snapped at arrival; applied in sprint 26 (above).
3. The deterministic step at N = 16 exceeds the 10 GB share: split the batch, use 14 rooms, or raise the
   share. Ruled 17:50: the share is 12 GB (the check above).
4. (sprint 26) Under decision 18 every arriving episode scores pSPL 1 on these routes (path at arrival 0.48
   to 0.58 of the route length), so pSPL differs between arms only through contacts and non-arrivals. Whether
   the route length is the right l (the scripted drive's path is 1.6 to 1.8 times the straight line to the
   goal in the smoke's rooms), for instance a planner's shortest path to the goal in its place, or the comparison is meant to rest
   on arrival and contact at K = 5, is for the PI before the sprint 27 chain; nothing here changes the rule.
   A second sensitivity of the same rule (quality pass after sprint 26, measured on the stored streams of the
   22 runs in `~/data/flybrain/logs/closed-loop-k5-rule2/runs.txt`): the goal region also needs the carrot's
   progress >= half the route, and on these doubled-back routes the progress stalls near the turn-around, so
   at the goal step it sits barely above half. Over 352 episodes (308 arrivals) the margin progress − half
   at the goal step is min 0.0013 m, 5th percentile 0.036 m, median 0.37 m. In room e06 four episodes clear
   the guard by 1.3 mm (progress 2.979 against half 2.977: 20261010T213257Z/e06-N1-af82dc-T4.1,
   20261010T233804Z/e06-N3c-8a1dad-T4.1, 20261011T001024Z/e06-N3c-6b2b2c-T4.1,
   20261011T012028Z/e06-N3c-3dc1cb-T4.1), 17 of the 22 e06 episodes by under 5 cm, and rooms e11, e13 and
   e14 by under 10 cm. The guard delayed no stored arrival (the first step within 0.5 m was the goal step in
   all 308), so every stored score stands; but a millimetre less carrot progress in e06 would move the
   arrival step, the executed path and so pSPL. The runner and the scorer agree with each other and with the
   plan's definition; which radius-and-progress guard the registration note fixes for out-and-back routes is
   for the PI (registration-note-draft.md, caveat 6).
