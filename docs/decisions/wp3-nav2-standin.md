# WP3 record: the Nav2 stand-in, the teacher's own line and the seen set (sprint 30c, 2026-10-15)

Status: Part A done 2026-10-15 (CPU only, nothing rendered, nothing on the GPU). **A smoke, not a result.**
Nothing here is registered. Every number stays a smoke until the registration note is filed. This part
implements PI decision 43 (option B, the declared stand-in `nav2_standin`, and option C, the privileged
teacher's own line) and the seen set of decision 45. Decision 37 holds: the teacher (`flybrain/teacher/*`),
the people rule (`sim/scenes/people.py`) and `labels.PARAMS` are untouched, so the label hash prefix stays
b410a5331f6a5881. **No T1 batch ran. There is no T1 twin batch and no T1 pilot, so this record holds no
number for any arm, the stand-in and the teacher's line included.** Part B appends below.

`nav2_standin` is a **stand-in for Nav2 and is not Nav2**. It has none of Nav2's critics, costmap
inflation, collision monitor, sonar layer, smoother, omnidirectional model or tuning evaluations. It shares
the teacher's cost function, so it is not independent of the labels the learned arms are trained on. The
real Nav2 line is still owed, on the research computer.

## Part A

### What changed

| Path | Lines (before, after) | What |
|---|---|---|
| `sim/tasks/controller.py` | 670, 721 | `NAV2_STANDIN`, `NO_CORE`; `Standin` (the stand-in in the core's slot); `Controller(..., scenes)` builds it, and `Controller.step(..., lidar)` feeds it this step's view; `command` with `law` None (no u_goal); `Bundle` gives the arm an identity readout; `instances` and `summary` read `NO_CORE` |
| `sim/tasks/closed_loop_batch.py` | 656, 673 | docstring; `body` passes each room's scene facts and episode seed; `episodes` passes the lidar view (pose, carrot, scan, azimuth); `save` writes `stand_in` and `stand_in_seed` for the stand-in, and `seen` (the run config's list) for every arm |
| `scripts/score_closed_loop.py` | 378, 400 | `load`: a teacher-driven T1 twin episode is read as the arm `teacher` (or `teacher-dart`); `REFERENCE` gains `teacher`; the stored rule's manifest check runs only where a manifest carries metrics |
| `sim/tasks/dagger.py` | 213, 219 | `seen` reads the declared seen set from the manifest; the prefix rule is dropped |
| `experiments/E3_closedloop/batch.yaml` | 11, 13 | `seen: []`, documented as the T4.S family |
| `sim/tests/test_nav2_standin.py` | new, 213 | three tests (below) |
| `sim/tests/test_dagger_core.py` | 284, 308 | the `save` helper takes `seen`; one new test |

### (1) The stand-in arm (decision 43, option B)

A bundle config names the arm `nav2_standin: [nav2_standin, null]`. The existing schema
(`tuple[str, str | None]`) accepts this. The arm has no core instance and no stored states. The bundle's
hash changes only for a config that names the arm.

`controller.Standin` sits in the core's slot. Like `NoCore` and `Gru`, its `step(input)` returns one row
per environment.

- **One teacher per room.** There is one `flybrain.teacher.drive.Driver` per room, used unchanged. It is
  seeded with the room's episode seed, as `t1_batch.drivers` seeds the teacher. DART noise is off.
- **Inputs.** Each control step it reads the room's floor plan (`floor_rects`, `floor_bounds`), the
  scanner origins, this step's lidar scan as occupancy, the measured twist at the observation, the pose and
  the floor-plan carrot. The people array is **empty**.
- **People are scan hits only.** `grid.off_people` removes no hits, so a person is occupancy in the grid.
  There is no person disc, social cost or person state.
- **No privileged data.** The arm is given no people state, no clutter list and no room record. Its scene
  facts are the floor plan and the scanner origins, which `closed_loop_batch.body` picks out of
  `scene_streams`, plus the episode seed. The clutter list is not passed.
- **No hold rule.** It acts on this step's scan, as the teacher does. The core and the GRU arms act on the
  previous frame's input instead.
- **Front end.** The columns are still sampled and recorded. Flyvis does not run.

**How the command composes.**
- `Standin.step` returns the chain's command `y`, as (v_x, omega) before saturation.
- The readout is the identity (W = I, b = 0, mu = 0, sd = 1).
- The controller's `law` is None, so `command` sets u_goal to zero rather than evaluating the linear law.
  u_goal is therefore not added at all, let alone twice.
- `raw = 0 + y = y` exactly, and `cmd = hmc.saturate(y)`, the saturation every arm's command passes.
- After that the runner applies the chain every arm shares: HM-c, smoothing, the configured command delay
  (one control period in the E3 configs), then the base.
- The streams record `u_goal` 0, `readout` y and `dn_hz` y as float32. The scorer's readout share is
  therefore 1, meaning the whole command is the arm's own. The manifest's `parameters.instance` (the arm
  kind) reads `nav2_standin`, beside `stand_in` (the wording above) and `stand_in_seed`.

**Two differences from how the teacher drives in t1_batch.**
- The command delay is the arm chain's (0.02 s in the E3 configs), where the teacher batch runs with delay 0.
- After an arrival, an ended room's chain keeps stepping (nothing reads it), as every arm's core does. The
  teacher batch stops stepping an ended teacher.

**Cost (not measured on a T1 batch).** CPU MPPI with 1,024 samples per step for each room, on a pool of
8 threads. The record of parts A to C read about 0.09 s per chain step on one core. A 16-room, 90 s batch
is therefore of the order of 16 × 4,500 × 0.09 / 8 ≈ 800 s of chain time on top of the render, if the
threads scale. That is an estimate, not a measurement.

**Tests** (`sim/tests/test_nav2_standin.py`), on synthetic T1 rooms (`t1.draw`, rooms 1 and 2). The scans
are ray-cast to the people's discs, the people on their yielding crowds (`closed_loop_batch.crowds`, since
Part B).
- `test_standin_arm_is_the_teacher_chain_without_people`:
  - Two rooms run in lockstep through `Controller` and `Bundle` (a synthetic bundle directory) for 8 steps.
  - Each room's raw command equals `Driver.step` with an empty people array on the same scan, pose, twist
    and carrot, **bit for bit**. The readout equals the same command, the command equals `hmc.saturate` of
    it, u_goal is zero and dn_hz is its float32.
  - Two runs are identical.
  - A controller built without the rooms' scene facts is refused.
- `test_a_person_in_the_scan_is_occupancy_not_a_person_disc`:
  - A person disc 1.2 m ahead on the route is in the scan.
  - The stand-in's memory marks its cells occupied at step 0.
  - The privileged teacher, given that person's state, marks no cell (`off_people`), and the two commands
    differ.

### (2) The teacher's own line (decision 43, option C)

**Choice: the scorer gains a reader, and t1_batch is left unchanged.** This is the smaller change.
- It reads every T1 twin batch already stored and every future one, without a rerun.
- t1_batch imports Isaac Lab at module level, so a change there could not be tested on the CPU.
- Every existing closed-loop episode reads exactly as before through `navigation.load`.

`score_closed_loop.load(ep)` treats an episode whose manifest carries `teacher` (as `t1_batch.save`
writes it) as follows:
- **arm:** `teacher`, or `teacher-dart` for the episodes the teacher drove with DART noise (odd environment
  ids, half of every batch). Both are reference arms, and neither is pooled into a rung.
- **room:** the episode's name `<batch>-e<ii>`, the same name the runner gives that room. The arms and the
  teacher therefore pair room by room.
- **condition:** the room's render condition (`environment.condition`). The teacher reads no camera, so its
  line does not vary with the camera-loss conditions.
- **ended_by and end_step:** from the teacher's record.
- **metrics:** none. The stored rule's progress and path check is skipped, because there is nothing to
  check against.
- **u_goal:** zero. **readout:** the label y, the chain's own command. These match the stand-in's
  convention, so the readout share is 1.

The task text and the plan define the teacher's u_goal as the y_free chain's command. The twin batches do
not record y_free. Computing it here would mean running two MPPI chains for every stored step (the labels,
about 0.09 s per chain step), so the reader does not do it (open question 2). Both end rules apply. Under
`goal`, decision 21's free-space reference reads the stored floor plan.

**Test** (`test_teacher_batch_episodes_score_as_the_teacher_arm`). A synthetic teacher batch holds two
episodes written as `t1_batch.save` writes them: one clean arrival, and one DART-noised episode with a
contact at step 12. Under both end rules:
- the arms come out as `teacher` and `teacher-dart`, both in the reference class, with the rooms named
  `<batch>-e00` and `<batch>-e01`;
- success is True and False, and contacts are 0 and 1;
- ended_by is arrival and contact, at end steps 35 and 12;
- pSPL is the stored rule's value (0.8875 and 0.3125) or the goal rule's (the free-space reference
  3.45 m);
- outcomes.csv gives success rates 1 and 0 and contacts per episode 0 and 1;
- two scorings are identical.

### (3) The seen set (decision 45)

- The batched run config may declare `seen`, a list of condition names. It defaults to empty, and its
  documented family is T4.S (docs/04 1.7). `experiments/E3_closedloop/batch.yaml` declares `seen: []`.
- `closed_loop_batch.save` writes the list into every episode's manifest (`parameters.seen`), and
  `dagger.seen` reads it from there.
- The rule:
  - nominal is always admitted;
  - any other condition must be named in the list;
  - a declared name outside the T4.S family is refused.
- **The prefix rule is dropped.** An undeclared `T4.S…` condition is now held out. The list is the only
  way in, so a mistyped or new T4.S name cannot slip into the DAgger data.
- Manifests written before this sprint carry no list, so they admit nominal only. No stored DAgger round
  is affected: none ran on a T1 batch.
- No closed-loop config names a T4.S condition yet.

**Test** (`test_dagger_seen_set_is_declared_by_name`). Five runner episodes are written through
`closed_loop_batch.save`. Each manifest carries its run's list. The checks, the same over two passes:
- nominal and a declared T4.S1 pass;
- T4.S2 when only T4.S1 is declared is refused, and so is T4.S1 with nothing declared;
- a declared `T4.1` is refused as outside the family.

The existing held-out test (`T4.1` refused) passes unchanged.

### What ran

- The new and named tests (polite_run -c 6 -m 32G -g none, CUDA_VISIBLE_DEVICES empty):
  `sim/tests/test_nav2_standin.py`, `sim/tests/test_closed_loop_batch.py`, `sim/tests/test_dagger_core.py`,
  `tests/unit/test_teacher_drive.py`, `sim/tests/test_il_gru_arm.py` and `sim/tests/test_closed_loop.py`
  gave **42 passed** in 101 s. The four new tests ran a second time: 4 passed, with identical assertions.
- `ruff check` and `ruff format --check` on the six touched Python files: clean.
- The full suite (polite_run -c 6 -m 32G -g none, CUDA_VISIBLE_DEVICES empty; tests/unit, tests/invariance,
  tests/golden, tests/benchmark, sim/tests) ran twice. The second run was on the final tree. Both gave
  **909 passed, 7 skipped** (the CUDA-only tests), exit 0, the second in 381 s. That is the 905 before this
  part plus the four new tests.
- No T1 batch, no stand-in episode, no teacher batch scored on real data, no bundle build, no GPU. Nothing
  under data/ was written or deleted.

### Left alone, and why

- **`sim/tasks/t1_batch.py`.** It is unchanged. Option C reads its episodes as they are (above).
- **The runner's people (decision 44).** That belongs to Part B. Until then the stand-in sees the people
  on their scripted paths, as every arm does. Its scan is whatever the runner's lidar returns.
- **`sim/tasks/closed_loop.py`.** The one-environment loop-room runner passes no scene facts, so a
  stand-in arm there is refused at construction. It is not on the T1 path (decision 26).
- **The decided K = 5 configs** (`closed_loop_k5_registered.yaml`, `directional_k5_registered.yaml`; a PI
  decision, not registered). They do not name the stand-in arm. Adding it changes that bundle's hash and
  run list, which is the PI's call (open question 1).
- **DART on the stand-in.** It is off, because the stand-in is a driving reference and not a data
  collector.
- **The warning `invalid value encountered in multiply`** comes from `grid.scan_points` on infinite ranges
  (no hit). It is the teacher's code, which is frozen, and the result is filtered by `isfinite`.

### Open questions for the PI

1. **The stand-in in the decided K = 5 configs** (a PI decision, not registered). Should
   `nav2_standin: [nav2_standin, null]` join `closed_loop_k5_registered.yaml` (a new bundle hash) and the
   run list in `directional_k5_registered.yaml` (one batch per condition)? Or should it go in a separate
   bundle config, so that that bundle's hash stays as it is?
2. **The teacher's u_goal.** The reader records u_goal 0 and readout y, matching the stand-in. Should the
   teacher's line show the y_free / e split instead? That needs the offline labels of every teacher episode,
   about 0.09 s per chain step and two chains per step.
3. **`teacher-dart`.** Should the DART-noised half of each teacher batch appear in the figure? The other
   option is to show only the clean half (`teacher`), which leaves eight rooms per 16-room batch.
4. **The command delay.** The stand-in drives through the arms' command delay (0.02 s), and the teacher
   batch used 0. Keep the arms' chain, as the proposal wrote, or match the teacher?

## Part B: the runner's people and the localisation additions (decisions 44 and 46)

CPU only. Nothing was committed and no T1 batch, pilot or localisation run on real data ran, so there are
no numbers for any arm, the stand-in, the teacher or a substrate. Every number below comes from a
synthetic test.

### What changed

| File | Lines before → after | Change |
|---|---|---|
| `sim/tasks/closed_loop_batch.py` | 673 → 686 | `crowds`; `episodes` steps the people under the yield rule; `people_at` removed; manifests record `people_yield` |
| `sim/tasks/rl_env.py` | 524 → 537 | `TwinEnv` steps a T1 room's people the same way; loop rooms keep their scripted paths |
| `flybrain/readout/localisation.py` | 83 → 103 | `quintile`, `clock`, `class_accuracy` (was `room_accuracy`); `scores` takes the classes and the elapsed time and reports the clock and the gain over it |
| `scripts/run_localisation.py` | 179 → 201 | the quintile class, the clock per substrate, the gain table, results layout 2 |
| `sim/tests/test_dagger_core.py` | 308 → 350 | `drive` uses the runner's yielding people; new `walker_room` and `test_runner_people_yield_as_in_t1_batch` |
| `sim/tests/test_nav2_standin.py` | 213 → 216 | the synthetic scans are cast to the yielding people (`crowds`), not the scripted ones |
| `sim/tests/test_rl_env.py` | 111 → 141 | new `test_t1_people_are_read_from_their_crowds` |
| `tests/unit/test_readout_localisation.py` | 166 → 209 | the new `scores` signature; two new tests; the script test checks the new layout |

### (1) The runner's people yield (decision 44)

**The rule is unchanged.** `closed_loop_batch.crowds(rooms)` builds `t1.crowd(v, CONTROL_PERIOD_S)` for each
room, which is the call `t1_batch.drive` makes. `sim/scenes/people.py` and `sim/scenes/t1.py` are untouched.

**The per-step order in `closed_loop_batch.episodes`** is the same as `t1_batch.drive`:
1. At the observation, each room's view is `teacher_view(crowd.pose, crowd.prev, twist_obs)`:
   - `people_pose` is the crowd's pose;
   - `people_vel` is `(pose - prev) / 0.02`, the same values as `drive.people_states` and `Crowd.velocity`,
     since `mppi.DT` and `CONTROL_PERIOD_S` are both 0.02.
   The records and the contact clearance read this view. So does an arm's teacher view, which `labels.label`
   reads offline.
2. The controller steps.
3. Each crowd steps 20 ms against this step's observed base pose (`odom`).
4. In the last physics substep the crowd's new poses are written to the capsules, ready for the next
   observation.

Rooms that have ended keep stepping their people against the held pose, as in `t1_batch`. The people step
is timed inside the controller-to-render interval (the `base` stage), not in a stage of its own. Each
manifest now records the rule's values under `parameters.people_yield`, in the same form as `t1_batch`.

**Where scripted paths remain.** `t1_batch` keeps scripted people only in `--still`, which has no runner
counterpart, so the T1 runner has none. `people_at` had no other caller and is removed. In `rl_env.TwinEnv`:
- a T1 room's people come from a crowd per environment, rebuilt when that environment resets (`_start`);
- each crowd steps once per `step` against the pose the period's observation read, before the physics;
- `_people` writes the crowd's pose;
- loop rooms (`variants.draw`, which has no yield rule and no `static()`) keep their scripted paths. No new
  loop-room batches are made (decision 26).

**Tests** (synthetic, CPU):
- `test_runner_people_yield_as_in_t1_batch`. The room is room 1 with its people replaced by one walker
  coming head-on down the robot's start heading, from 3 m ahead to 0.5 m behind the start. The episode
  runs 100 teacher-driven steps through the runner-order `drive`. The test then replays `t1_batch.drive`'s
  lines on the recorded robot poses with a fresh `t1.crowd`: `people_states(pose, prev)`, the recorded pose
  and `velocity()`, then `step(odom)`. Checks:
  - `people_pose`, `people_vel` and the teacher's people input match bit for bit at every step;
  - the walker moves at 1 m/s for steps 1 to 29 and then slows below 0.1 m/s;
  - it ends more than 0.3 m off its scripted path;
  - the saved episode labels back (`labels.label`) to the driven y bit for bit;
  - two runs are identical.
- `test_runner_episode_labels_back_to_the_driven_command` (unchanged) now runs with yielding people,
  because `drive` uses `crowds`. It passes.
- `test_t1_people_are_read_from_their_crowds`. `TwinEnv._people` is run on a stub scene. A T1 room's people
  are written where the crowd stands, whatever the clock. Unused slots stay NaN and 20 m below the floor.
  With no crowds (a loop room) the people sit at their scripted poses at t.
- The DAgger tests in `test_dagger_core.py` and the stand-in tests all pass with yielding people.

`TwinEnv` and `episodes` themselves run only under Isaac, so they have not run here.

### (2) The localisation additions (decision 46)

- **Route quintile as a class target.**
  - `loc.quintile(frac)` gives the quintile of s / L, `floor(5 · frac)` clipped to 0 to 4 (s = L falls in
    the last).
  - `class_accuracy` (the old `room_accuracy`, renamed because it now serves two targets) fits a one-hot
    ridge, takes the argmax and reports held-out accuracy against the majority share. It uses the same
    nested CV and folds, and the same rule that a class must span two or more outer folds.
  - The steps scored are the same as for R² (at least 100 frames into the episode). On loop-room pilots the
    first quintile or two can therefore drop out.
- **The gain over the clock.**
  - `scores(x, target, classes, blocks, t)` now scores the clock (`loc.clock(t)`: t, t², t³) through the
    same readout on the same steps and folds as the window and the current state.
  - The clock gets R² and class accuracy.
  - The window and the current state each get `gain_over_clock`: their R² minus the clock's, per target.
  - The script scores the clock per substrate, on that substrate's own blocks, so an instance with a
    shorter replay is compared on its prefix. The old single clock over every episode, the top-level
    `clock_r2`, is gone.
- **The printed table** is now two tables:
  - the raw scores: s, s/L, room and quintile, each as window and now;
  - the clock's R² beside each input's gain over it (`+s/win` and so on).
  Both give per-instance rows and the per-rung median, and are followed by the majority share of the room
  and the quintile.
- **The results file has a new layout**, `layout: 2 (...)`, which the file states. Each substrate has
  `window`, `now` and `clock`, each with `r2`, `room` and `quintile`; `window` and `now` also carry
  `gain_over_clock`. The spec that names the output directory now includes the classes, the number of
  quintiles and the layout, so a rerun writes to a new hash.
  - The stored smoke `data/derived/localisation/769f6a3246278ce1/results.yaml` is left as it is, in the old
    layout.
  - Nothing registered is bumped: the readout is a diagnostic and none of it is in the frozen plan.
- **Tests:**
  - `test_a_quintile_encoding_recovers_the_route_quintile`:
    - `quintile` maps [-0.01, 0, 0.19, 0.2, 0.5, 0.999, 1] to [0, 0, 0, 1, 2, 4, 4];
    - a state holding the one-hot quintile plus noise gives accuracy above 0.95 from the window and from the
      current state, against a majority share below 0.6;
    - every quintile on the kept steps is scored (three or more).
  - `test_the_gain_over_the_clock_is_zero_for_a_state_that_encodes_only_the_clock`, two passes:
    - a state that is exactly (t, t², t³) gives a current-state R² equal to the clock's, so the gain is
      exactly `[0.0]`;
    - the window of its lags has a gain within 0.02 of zero;
    - the clock's R² of s is between 0.5 and 0.99.
  - The position test also checks that a state encoding s gains more than 0.05 over the clock on episodes
    with a varying pace.
  - The script test checks:
    - the layout;
    - `gain_over_clock` equals R² minus the clock's R²;
    - a quintile score is present;
    - the gain table and the quintile chance line are printed.

### What ran

- The sprint's tests (polite_run -c 6 -m 32G -g none, CUDA_VISIBLE_DEVICES empty): `sim/tests/test_nav2_standin.py`,
  `test_closed_loop_batch.py`, `test_dagger_core.py`, `tests/unit/test_teacher_drive.py`, `test_il_gru_arm.py`,
  `test_closed_loop.py`, `test_rl_env.py`, `tests/unit/test_readout_localisation.py` and
  `sim/tests/test_people_yield.py` gave **82 passed** in 117 s. The new tests check determinism within themselves
  (two runs or two passes).
- `ruff check` and `ruff format --check` on the eight Python files touched in Part B: clean.
- The full suite was run once, at the end, on the final tree (the same command as Part A): **913 passed, 7 skipped**
  (CUDA-only), exit 0, in 387 s. That is Part A's 909 plus the four new tests.
- `scripts/check_disclosure.py`: OK. The denylist is unset, so its scan was skipped; the size and data checks ran.
- `scripts/verify_hashes.py`: every manifest matches, including eyemap_T4 76/76, flywire v783 4/4,
  male-cns v1.0 10/10 and shiu_model 19/19.
- No T1 batch, no pilot, no localisation run on stored data, no GPU. Nothing under data/ was written or
  deleted. Scratch files are under the session scratchpad (`sprint30c/`).

### Left alone, and why

- **`sim/tasks/t1_batch.py`.** It is unchanged. It imports Isaac at module level, so the test replays its
  people lines (`drive`, lines 408 to 428) rather than importing them.
- **The frozen files.** `sim/scenes/people.py`, `sim/scenes/t1.py`, `flybrain/teacher/*` and
  `labels.PARAMS` are not touched.
- **`sim/tasks/closed_loop.py`** (the one-room loop-room runner). Its people stay scripted. It is not on
  the T1 path.
- **Loop-room environments in `TwinEnv`.** They stay scripted, because those rooms have no yield rule.
- **The stored localisation smoke** and **`docs/decisions/wp3-localisation-readout.md`.** They are left as
  they are. This record carries the definition's change.
- **`docs/status/*`, `scripts/pi_figures.py` and the decisions file.** They are not touched.

### Open questions for the PI (Part B)

1. **The quintiles on the kept steps.** The first 2 s of every episode are dropped, so on short routes the
   first quintile can be thin or missing. Is that acceptable, or should the quintile be scored on every
   step with the current state only?
2. **The clock's class accuracy.** The clock's quintile accuracy is reported raw, with no gain. Should
   the quintile also be reported as a gain over the clock (accuracy minus the clock's)?
3. **Stopped rooms.** A room that has ended keeps its people yielding to the parked robot, as in
   `t1_batch`. Nothing reads them after the end, so this is only noted.
