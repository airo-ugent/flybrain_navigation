# WP3 record: the arms in code (sprint 30a, 2026-10-15)

Status: Part A done 2026-10-15 (CPU, nothing rendered, nothing on the GPU). **A smoke, not a result.**
Nothing here is registered; every number stays a smoke until the registration note is filed. Implements
PI decision 24 (the full T1 flow with five arms: u_goal alone, N6, N5, the connectome, IL-GRU, plus Nav2
or a declared stand-in) as far as code goes; decisions 37 and 39 hold (the teacher, the people rule and
the label parameters frozen, label hash prefix b410a5331f6a5881 unchanged; CPU only). **No T1 batch ran:
there is no T1 pilot, no T1 twin batch and so no number for any arm in this record.** Parts B and C
(IL-GRU on T1 rooms, the DAgger driver, the open-loop re-key) append below.

## Part A: N6 in the loop, the scorer's arm classes, N5 in the bundle, the Nav2 stand-in proposal

### What changed

| Path | Lines (before, after) | What |
|---|---|---|
| `sim/tasks/controller.py` | 540, 591 | `N6` (the arm kind; its states directory `states_n6`, named in `state_files`), `instances` (core instances of a config's arms), `NoCore` (N6 in the core's place), `Controller` picks `NoCore` for an N6 arm, `fit_readouts` (the RO-lin refits, now a pure function), `prepare` and `Bundle` read N6 arms; config schema accepts `[n6, <state name>, <projection seed>]` |
| `flybrain/readout/features.py` | 48, 57 | `N6_DECAY` (the one decay constant), `n6_step` (one frame of `n6_vector` online) |
| `flybrain/ladder/n6.py` | 17, 28 | `features`: a block's stored N6 state (rows, T, n_dn) from its held currents |
| `scripts/run_openloop_pilot.py` | 726, 732 | writes `<pilot>/states_n6/N6-s0/<episode>.npz` (`features` float32, `seed` 0) beside the core states |
| `sim/tasks/closed_loop_batch.py` | 608, 612 | docstring; the episode manifest names `n6_projection_seed` for an N6 arm |
| `scripts/score_closed_loop.py` | 324, 378 | `CLASSES`, `REFERENCE`, `arm_class`, `arm_order`, `outcomes` (outcomes.csv, results.yaml `outcomes`); the criterion pools rung arms only; table column `class`; both figures by class |
| `experiments/E3_closedloop/closed_loop_k5_registered.yaml` | 62, 71 | N5 seeds 0 to 4 and the N6 arm |
| `experiments/E3_closedloop/directional_k5_registered.yaml` | 31, 35 | the same arms in the run list (36 batches, not costed) |
| `sim/tests/test_closed_loop_batch.py` | 316, 453 | three tests (below) and a synthetic front end |
| `tests/unit/test_registered_point_configs.py` | 150, 152 | reads instances through `ctl.instances`; checks five N5 arms and the N6 arm |
| `docs/decisions/nav2-standin-proposal.md` | new | the one-page proposal for the PI |

### (1) The N6 arm with no core

N6 is defined once in docs/04 1.6: all VPN currents, filtered with tau_r, reduced to N_DN dimensions by one
fixed, seeded projection. In the loop (`sim/tasks/controller.NoCore`), per 20 ms frame:

1. the held currents (the previous frame's `FrontEnd.currents`, grey before the first: the core's hold
   rule, so N6 sees what a core arm's core sees, one frame late), cast to float32 as the pilot's held
   currents are (`openloop.states.held`);
2. the online tau_r filter `features.n6_step` (x = (1 - a) cur + a x from x = 0, a = exp(-20 ms / tau_r)),
   the filter `n6_vector` applies offline; the four-kernel variant is not built;
3. `ladder/n6.projection(n_vpn, n_dn, seed)` (Gaussian, variance 1/n_vpn, rows in VPN order);
4. W'x + b on the standardised state, added to u_goal, saturated (`command`, unchanged).

`NoCore` has the core's contract (`step(cur)` -> (batch, n_dn)), so `Controller` holds either and nothing
else changes: the batched runner builds `ctl.Controller` as before and gets `NoCore` when the bundle arm's
kind is `n6`. The runner knows the kind only through the bundle (the manifest's `instance` reads `n6` and
`n6_projection_seed` the seed). I chose this over a second controller class with its own copy of the front
end path: the brief asked for "a small class beside Controller with the same step contract", and the
contract that differs between N6 and a core arm is the core's, not the controller's; a second controller
would duplicate the sampler, adaptation, flyvis and current stages. The streams' `dn_hz` holds the N6
state (projected filtered currents, not rates) so the stream layout stays one; the stage time `core` is
the filter and projection.

**Bundle path.** A bundle arm `N6: [n6, N6-s0, 0]` (kind, state name, projection seed). Its readout is RO-lin
refitted by the same `ridge.refit` on the same labels (y - u_goal, the pilot's blocks) from
`<pilot>/states_n6/N6-s0/<episode>.npz`, the core states' file contract (`features` (rows, T, n_dn),
float32, row 0 nominal) plus `seed`; `fit_readouts` refuses a file whose seed is not the arm's. The N6 states
live in `states_n6/`, not `states/`, because `benchmark/reference/standin.py` iterates every directory under
`states/` as a core instance. `scripts/run_openloop_pilot.py` now writes them (seed 0, the projection its
own N6 score already uses) from the held currents it holds anyway; no stored pilot has them. The config
schema's union keeps every existing config's validated dump byte-identical, so no stored bundle's key
moves: the canonical dumps of `closed_loop.yaml`, `closed_loop_k5.yaml` and `closed_loop_k5_registered.yaml`
hashed to 2ac72120910bac39, 675b2d9aecea326b and 413e12b2f7b634e1 before and after the schema change (the
last one then changed with this sprint's arm edit, by design; its bundle was never built).

**Tests** (`sim/tests/test_closed_loop_batch.py`, synthetic, CPU, no map or flyvis):

- `test_n6_arm_is_the_offline_n6_on_the_same_currents`: two environments, 40 synthetic frames through a
  synthetic front end. The online filtered currents equal `n6_vector` of the held currents **bit for bit**
  (float64 on CPU); the projected state equals `n6.features` to rtol 1e-12 (the product (batch, n_vpn) @ P
  and (T, n_vpn) @ P differ in the last bits by BLAS blocking; measured 5.7e-14 absolute on values of order
  100); the readout equals `ridge.predict` of that state; u_goal is the law; two runs are identical.
- `test_n6_readout_fits_from_its_stored_states`: eight synthetic episodes written as the pilot writes them;
  `fit_readouts` recovers a linear target (R² above 0.99 per output), gives identical fits twice, refuses a
  wrong seed; `instances` leaves the N6 arm out.

### (2) The scorer's three classes

`scripts/score_closed_loop.py` sorts arms into the connectome, rung instance arms (N5, N1, N3c, ...: the
name up to the first "-") and reference arms (`REFERENCE`: goal, N6, il_gru, nav2, nav2_standin, by the
same prefix, so `N6-s1` or `il_gru-s2` stay references). The criterion pools only rung arms (as before;
the floor still compares each rung arm with goal). Every arm's success rate, mean pSPL and contacts per
episode (onsets of `contact`, `navigation.score`'s `collisions`) per condition go to `outcomes.csv` and
`results.yaml` `outcomes` whether or not the criterion applies, so the reference arms stand beside the
rungs, never inside one. The criterion table gains `class` (reference rows carry no K, p80 or verdict);
the outcome figure orders arms by class with dotted separators and class names; the criterion figure draws
the reference arms' statistics as dashed lines beside the connectome's and colours the drop bars by class.
Since sprint 30c, an arm without episodes under every H1 condition (the teacher's nominal-only line,
option C of decision 43) carries no statistic or drop: `results.yaml` names it under `no_h1_episodes`, and it
is absent from `arms`, criterion.csv and the criterion figure; its outcomes stay in outcomes.csv.
Test `test_scorer_arm_classes_on_synthetic_scores`: nine arms (connectome, two each of N5 and N1, goal, N6,
il_gru, nav2_standin), two conditions, four rooms: the criterion holds N5 and N1 at K = 2 and nothing else,
the floor lists the four rung arms, outcomes match hand sums, the table carries the class, both figures
build, two calls are identical. The output key is unchanged (it hashes the sources), so a rescore of a
stored run lands where it did, with outcomes.csv added.

### (3) N5 in the K = 5 bundle

`closed_loop_k5_registered.yaml` (the decided point) lists N5 seeds 0 to 4 as N1 and N3c are listed
(`a9f549648f7e40d5`, `695045d3bf22fafb`, `1c555d1d29e6fced`, `bc57d59a7a362bc2`, `46984d959c54bee8`;
seeds read from their manifests; pilot_k19_ego.yaml's first five) and the N6 arm;
`directional_k5_registered.yaml` runs them (36 batches with goal). `closed_loop_k5.yaml` (the old point)
is left: its pilot `820e04cfee7f207d` holds no N5 states, so adding N5 there would only break its bundle.
IL-GRU and the Nav2 line are not bundle arms (part B; the proposal below).

**The stored pilot states are stale.** No T1 pilot exists. Every stored open-loop pilot
(`data/derived/openloop_pilot/4d90dae746794547`, `5a875502d72c72ad`, `820e04cfee7f207d`,
`96de8aa9cbfbd787`) holds states of loop-room episodes under labels from earlier teacher hashes, stale
under decision 26 and under the 29e label hash; none holds `states_n6/`. The registered bundle config still
names `PENDING-pilot-k19-ego`; the run config's twin batch is the loop-room batch the runner refuses since
decision 26. A five-arm batch can be prepared once a T1 pilot has written its states (core and N6) and a
T1 twin batch exists, both after the data drive (decision 39). Left in place, nothing deleted.

### (4) The Nav2 stand-in

`docs/decisions/nav2-standin-proposal.md`: three options (no line until Nav2 runs; a declared MPPI-lidar
stand-in from the frozen teacher without people states; the privileged teacher's own line from the T1 twin
batches), what each measures and cannot claim, cost, recommendation. No code.

### What ran

- `pytest sim/tests/test_closed_loop_batch.py tests/unit/test_readout_*.py
  tests/unit/test_registered_point_configs.py tests/unit/test_ladder_units.py`: 64 passed (CPU,
  CUDA_VISIBLE_DEVICES empty). The three new tests twice: identical passes.
- `ruff check` and `ruff format --check` on the touched Python files: clean.
- The full suite once (polite_run -c 6 -m 32G -g none, CUDA_VISIBLE_DEVICES empty; tests/unit,
  tests/invariance, tests/golden, tests/benchmark, sim/tests): **888 passed, 7 skipped** (the CUDA-only
  tests) in 305 s, exit 0 (885 before plus the three new tests).
- No T1 batch, no pilot, no bundle build, no GPU, nothing under data/ written.

### Left alone, and why

- `sim/tasks/closed_loop.py` (the one-environment runner) builds `ctl.Controller` too, so it would run an
  N6 arm, but its manifest does not name the kind; it runs loop rooms only and is not on the T1 path.
- The four-kernel N6 variant, the random-subset sensitivity and IL-N6 (docs/04 1.6): not asked.
- `closed_loop_k5.yaml`, `directional_k5.yaml`: the old point, its stored bundle and pilot.
- `benchmark/reference/standin.py` iterates `states/`: unchanged (the N6 states avoid it).
- `scripts/run_openloop_pilot.py`'s `readouts` still projects the currents itself for its N6 score; it
  equals the stored state by construction (same seed, same function), not shared code.

### Open questions for the PI

1. N6's state in the streams' `dn_hz` (not rates): acceptable, or a separate key? (The manifest's
   `dn_mean_hz` no longer waits for this: since the review fixes it is written for core arms only.)
2. N6 with one projection seed (0) in the bundle, as the open-loop pilot scores it; docs/04 makes the
   random subset a sensitivity. Enough for the five-arm figure?
3. The N6 readout fits on held currents cast to float32 (the pilot's storage); the loop casts the same
   way so the arm is bit-comparable with its fit. Fine as declared?
4. The scorer recognises reference arms by name (goal, N6, il_gru, nav2, nav2_standin). Is a manifest
   field (the arm's kind) wanted instead once part B's IL-GRU runner and any Nav2 line write manifests?

## Part B: the IL-GRU arm, batched, and the DAgger path on T1 rooms

Status: done 2026-10-15 (CPU, nothing rendered, nothing on the GPU). **A smoke, not a result. No T1 batch
ran, so no number for the IL-GRU arm exists. No IL-GRU policy of the current form exists on disk either.**

### What changed

| Path | Lines (before Part B, after) | What |
|---|---|---|
| `sim/tasks/controller.py` | 591, 647 | `IL_GRU` (the arm kind), `Gru` (IL-GRU in the core's place), `identity_readout`, `FrontEnd.sec` (the GRU sensor's sectors), `Controller` picks `Gru` and skips flyvis for it, `Bundle.policies`, `prepare` copies an IL-GRU arm's policy into the bundle; `instances` leaves IL-GRU arms out |
| `baselines/il_gru/__init__.py` | 189, 199 | `Stepper(model, n)` steps n environments in lockstep (unchanged for one); `load` refuses the old form and names the missing field |
| `sim/tasks/closed_loop_batch.py` | 612, 629 | `scene_streams` (the teacher's scene facts beside every episode's streams, `floor_bounds` and `lidar_origin` new); the streams carry `obs` for an IL-GRU arm; the manifest names its `policy_sha256` |
| `sim/tasks/dagger.py` | 217, 47 | no longer an Isaac script: the rollout is the batched runner's IL-GRU arm; `driven` collects a round's episodes by the policy's hash |
| `sim/tasks/rl_env.py` | 507, 524 | `rooms` reads a T1 batch through `closed_loop_batch.t1_rooms`; `routes` (planner routes for T1 rooms); `TwinEnv` builds T1 rooms with `sim.scenes.t1` |
| `baselines/il_gru/run.py` | 369, 360 | round 1 reads the batched DAgger episodes (`dagger.driven`, `obs` from the streams) |
| `experiments/E7_il/il_gru.yaml` | 23, 24 | the DAgger commands for T1; `driver: lum-matched` (was vpn-matched) |
| `sim/tasks/closed_loop.py` | 417, 417 | a comment that named dagger.py as its importer |
| `sim/tests/test_il_gru_arm.py` | new, 243 | three tests (below) |

### (1) The IL-GRU arm

`sim/tasks/controller.Gru` ports the old `sim/tasks/dagger.Policy` into the core's slot. It keeps part A's
step contract: `step(held)` returns (batch, k) from the previous frame's input. For IL-GRU, the held input
is the previous frame's observation rows and the output is the residual (batch, 2). The arm's readout is
the identity (W = I, b = 0), so `command` gives u_goal + residual, saturated, the same as the old Policy.
`observe` builds this frame's rows with `baselines/common.observation`: the docs/05 6.6 GRU arm's luminance
sectors of the adapted columns (64 at matched size, all 1,442 columns at standard size), then f_c and the
measured twist. The rows are held one frame, as the core's currents are. Before the first frame there is
no row, and the GRU reads the training mean, as `il_gru.Stepper` does.

How it fits in:

- **Flyvis.** The arm reads luminance only, so flyvis and the VPN operator do not run for it. Their stage
  time is zero and the `currents` stage is the observation.
- **Sensors.** A policy of sensor `fv` or `vpn` is refused by name, because those sensors need flyvis
  outputs that the arm does not compute. The -fv variant was not asked for now.
- **Streams.** `dn_hz` holds what the core slot returned (here the residual, as `readout` also does). The
  new `obs` holds the rows the GRU read one step later.
- **Bundle.** A bundle arm is written `il_gru: [il_gru, <policy npz>]`. `prepare` copies the policy into
  the bundle as `policy_<arm>.npz`, so its SHA-256 is in `files` and `Bundle` checks it. The policy's hash
  goes into the bundle's sources only when an IL-GRU arm exists, so no stored bundle's key moves. The
  config schema did not change: a two-element arm already validated. The canonical dumps of
  `closed_loop.yaml` and `closed_loop_k5.yaml` still hash to 2ac72120910bac39 and 675b2d9aecea326b.
- **The arm's name.** It must be `il_gru`, because the scorer classes arms by the name up to the first "-".
  An arm named `IL-GRU` would be scored as a rung "IL". This makes Part A's open question 4 concrete.
- **Not in the registered bundle config.** No IL-GRU policy of the current form exists, and round 0 needs a
  T1 pilot.

### (2) The DAgger path on T1 rooms

**dagger.py.** It used to import `sim/tasks/closed_loop.py`: one loop room per process, from `BATCH_ROOM`
and `variants.draw`. Now a DAgger round's rollout is `closed_loop_batch.py --arm il_gru` on rooms of a T1
twin batch. That runner already has `t1_rooms`, the planner routes, `rl_env.build(rooms, spp, t1)` and the
lockstep loop. Its episodes now carry what offline labelling needs:

- The batched streams lacked `floor_bounds` and `lidar_origin`, so `flybrain.teacher.labels.scene` refused
  every batched episode. `scene_streams` adds them as `sim/tasks/t1_batch.py` writes them. The bounds rule
  (room plus 0.5 m) is repeated there in one line, because t1_batch imports Isaac.
- The streams carry the rows the policy read (`obs`), so no separate inputs.npz is needed.
- The manifest names the policy's hash.
- `floor_rects` is now the room's floor plan, `v.floor_rects()`, as `sim/tasks/t1_batch.py` writes it and
  the teacher drives with (`t1_batch.drivers`); before, the batched runner stored the room's walls
  (`[[c[0], c[1], s[0], s[1]] for c, s in v.walls]`). `test_il_gru_arm.py` asserts the new form.

`dagger.driven(runs, sha)` finds the episodes a given policy drove and checks each one's streams against
its manifest. `baselines/il_gru/run.py` round 1 uses it and reads `obs` from the streams. The old loop-room
layout (`batch-il_gru-*`, `inputs.npz`) is not read any more. Its three runs hold the earlier input form,
which the wp6 record already says cannot feed a new round. Round 1 no longer overlays the goal arm's path
in its figure, since the goal arm is a separate batched run.

**rl_env.** `rl_env.rooms` reads a T1 batch (its manifests name an episode seed) through `t1_rooms`, with
the batch's `seconds`. `rl_env.routes` gives the planner route of a T1 room and the scripted route of a
loop room. `TwinEnv` builds T1 rooms with `sim.scenes.t1` and their planner routes. The loop-room path is
kept for the existing PPO config (PI decision 26 stops new loop-room batches).

### (3) The stored policies

`il_gru.load` reads the current form. A file without `kind` or `size` now raises `ValueError` naming the
missing field, for example: "no 'kind' or 'size' field: a policy of the form before the sprint 12 quality
pass (input the sensor alone, 8726 wide, without f_c and twist); refit it". There is no fallback: no
current observation fits these policies, so they are refitted, not converted.

The eight stored files, all of the old form, are unchanged. They are `data/derived/il_gru/1d65478f9aead648`
and `95578aedac51035f`, each holding `policy_{fv,vpn}-{matched,standard}.npz` with fields mu, sd, P, e_sd,
n_in, hidden, config and the weights. The four `-standard` policies' inputs are 8,726 (vpn) or 4,160 (fv)
wide (hidden 128); the four `-matched` ones read the projected sensor, 64 wide (hidden 11). Read with
`uv run python -I`.

### (4) Tests

All three tests are in `sim/tests/test_il_gru_arm.py`. They use synthetic data, run on the CPU and need no
map, flyvis or Isaac.

- `test_il_gru_arm_steps_as_the_one_environment_policy`
  - A lum-matched GRU (70 inputs, 11 units, 2,763 parameters) is fitted on the CPU on synthetic rows and
    labels, then read through a synthetic bundle directory by `controller.Bundle`.
  - Three environments run 30 frames in lockstep and are compared with the old one-environment Policy's
    logic (`il_gru.Stepper` at batch 1 on the previous frame's observation, plus the law's u_goal).
  - The f_c and twist columns of the rows match bit for bit. The rows match to rtol 1e-6 and the residual,
    raw and saturated command to rtol 1e-6 / atol 1e-7. Measured: rows 1.2e-7 absolute (3.5e-7 relative),
    residual and command 5.7e-8 absolute. The gap comes from float32 sector means and GRU products at batch
    3 against batch 1.
  - Two runs are identical, and a `vpn` policy is refused.
- `test_policy_of_the_old_form_is_refused_by_name`: a current-form policy loads. With `kind` and `size`
  removed, the error names both; with only `size` removed, it names `size`.
- `test_dagger_round_on_t1_rooms_with_a_fake_environment`
  - Uses a synthetic T1 batch, written as t1_batch writes its manifests. `rl_env.rooms` returns its two
    rooms and 90 s, `rl_env.routes` equals `route.of_room`, and asking for a third room is refused.
  - A fake environment (unicycle steps under the HM-c twist, synthetic frames, the carrot's f_c) drives the
    IL-GRU arm for 25 steps. `closed_loop_batch.save` writes each episode.
  - `dagger.driven` finds both episodes by the policy's hash. It refuses an unknown hash and a streams file
    altered after its manifest.
  - The streams' `obs` equal the rows the arm returned, and f_c sits in them.
  - `labels.scene` reads the floor plan, the scanner origins and the goal (the route's end) from the saved
    streams.
  - The rollout is deterministic over two runs. The teacher itself is not run, because `run_labels.stored`
    writes under data/.

### What ran

- `pytest sim/tests/test_il_gru_arm.py tests/unit/test_il_gru.py tests/unit/test_h4.py
  sim/tests/test_closed_loop_batch.py sim/tests/test_rl_env.py tests/unit/test_registered_point_configs.py`:
  54 passed (CPU, CUDA_VISIBLE_DEVICES empty). The three new tests ran four times, with identical passes.
- `ruff check` and `ruff format --check` on the eight touched Python files: clean.
- The full suite (polite_run -c 6 -m 32G -g none, CUDA_VISIBLE_DEVICES empty; tests/unit,
  tests/invariance, tests/golden, tests/benchmark, sim/tests): **891 passed, 7 skipped** (the CUDA-only
  tests) in 312 s, exit 0 (run twice, the second on the final tree). That is Part A's 888 plus the three
  new tests.
- No T1 batch, no DAgger round, no IL-GRU training on stored data, no bundle build, no GPU. Nothing under
  data/ was written or deleted.

### Left alone, and why

- **The people in the batched loop.** `closed_loop_batch.episodes` and `TwinEnv` move people on their
  scripted paths (`people.pose`). The T1 twin batches' teacher episodes use the yield rule (`t1.crowd`), so
  DAgger and five-arm episodes would see people who do not yield. This predates sprint 30a, and the people
  rule is frozen (decision 37), so I did not change it (open question 2).
- **The grey frame.** PPO's observation (`rl_env.Eyes`) subtracts the grey frame's sensor. IL-GRU's
  (`run.py`, the old Policy, now `Gru`) does not. The arm follows IL-GRU's training.
- **`prepare`'s policy copy** has no unit test. `prepare` needs the connectome, the map and a pilot. The
  bundle it writes is tested through `Bundle`.
- **E7 config.** The pilot `5a875502d72c72ad` and bundle `12939da8702f1ac1` in `experiments/E7_il/il_gru.yaml`
  are the loop room's, stale under decision 26. Round 0 on T1 waits for a T1 pilot. The five seeds per
  learned arm (docs/04 A5) are not set up.
- **Stale data, left in place, not touched.** These hold the earlier input form:
  - the old DAgger runs `data/derived/closed_loop/20261010T070029Z`, `20261010T071438Z` and
    `20261010T071708Z`;
  - both `data/derived/il_gru` directories above.
- The wp6 record is another sprint's record. It still describes dagger.py as an Isaac script; this section
  supersedes that description.

### Open questions for the PI

1. **The arm's name.** The IL-GRU arm must be named `il_gru` for the scorer to class it as a reference
   arm. Should arms carry their kind in the manifest instead (Part A's question 4)?
2. **People in the closed loop.** The closed loop's people follow scripted paths, but the T1 teacher's
   people yield. Should the batched runner (and `TwinEnv`) use the yield rule, so that the arms and the
   DAgger states see the people the labels were made with?
3. **The driver.** The DAgger driver is now `lum-matched` (the docs/05 6.6 GRU arm, matched size), not
   `vpn-matched`. Is lum-matched the docs/05 6.6 IL-GRU arm for the five-arm figure, and should the standard
   size run too?

## Part C: labellable runner episodes, the core DAgger driver, the open-loop re-key to episode_seed

Status: done 2026-10-15 (CPU, nothing rendered, nothing on the GPU). **No T1 batch ran and no DAgger round
ran on real episodes: there is no number for any arm here.** The teacher (`flybrain/teacher/*`), the people
rule and `labels.PARAMS` are untouched (label hash prefix b410a5331f6a5881 unchanged).

### What changed

| Path | Lines (before Part C, after) | What |
|---|---|---|
| `sim/tasks/closed_loop_batch.py` | 629, 656 | `people_at`, `teacher_view`; the episode rows carry `twist_obs`, `people_vel` and `people_pose` in float64; run config `dagger_round` reaches `Bundle` and every manifest |
| `sim/tasks/controller.py` | 647, 672 | `state_files`, `stored_states`, `n6_seeds` and `readout_file` split out of `prepare` and `fit_readouts` (same fits); `Bundle(..., dagger=k)` reads DAgger round k's readouts, hash-checked |
| `sim/tasks/dagger.py` | 47, 188 | `episodes_of`, `teacher_round`, `learner_round`, `next_round` and a command line; `driven` reads through `episodes_of` |
| `flybrain/openloop/blocks.py` | 28, 37 | `SEEDS`, `seeds` (the episode key); `partner` pairs by it |
| `flybrain/openloop/conditions.py` | 93, 95 | `streams` reads whichever seeds the episode has; `episode_rng` keys by `seeds` |
| `flybrain/openloop/t4_run.py` | 296, 296 | `key` by `seeds` |
| `flybrain/interfaces/degradations.py` | 177, 178 | `rng(cond, seed, *key)` |
| `scripts/render_parity.py` | 391, 391 | `streams` reads whichever seeds the episode has |
| `sim/tests/test_dagger_core.py` | new, 244 | two tests (below) |
| `tests/unit/test_openloop.py` | 165, 203 | one test (below) |

### (1) Runner episodes the teacher can label

`labels.label` reads `t`, `odom_pose`, `twist_obs` (else `twist_fk`), `scan`, `lidar_azimuth`,
`lidar_origin`, `floor_rects`, `floor_bounds`, `route`, `carrot`, `people_pose` and `people_vel`. Part B
added the scene facts (`scene_streams`). Before Part C the batched runner was still missing two things:

- `twist_obs`. The runner recorded only `twist_fk`, the twist after the step. Labelling with it shifts the
  twist by one step, and the labels drift from what the teacher would have commanded
  (`test_offline_labels_reproduce_the_driven_label` shows that drift).
- `people_vel`. The runner stored `people_pose` in float32, and `labels.label` then differences it. That
  is not what a driving teacher reads.

`teacher_view(now, before, twist_obs)` now gives each step's `people_pose` (float64), `people_vel` and
`twist_obs`, using the same names as `sim/tasks/t1_batch.py`:

- `people_vel` comes from `flybrain.teacher.drive.people_states`, the backward difference against the
  poses one control period earlier. At step 0 that is the scripted pose at -20 ms (`people_at`).
- `twist_obs` is the twist the controller reads at the observation.

The labels are made against the people this episode actually had. Those people follow scripted paths and
do not yield (Part B, open question 2), so the labels are internally consistent but do not answer that
question.

### (2) The core DAgger driver

`sim/tasks/dagger.next_round(bundle, rounds)` writes DAgger round k = len(rounds) for the bundle's core and
N6 readouts. `rounds` is a list of rounds, each a list of batched runs.

- **Teacher round.** `teacher_round` rebuilds the round as `controller.prepare` fitted it:
  - the pilot's episodes, which must be the bundle's;
  - the stored states, whose SHA-256 must match the bundle's sources;
  - the seed-0 labels (`run_labels.pilot`);
  - e = y - u_goal, with u_goal the bundle's `law.npz` on the label's f_c.
- **Learner rounds.** For round j, every episode of its runs must come from this bundle, at
  `dagger_round` j - 1, with a fitted readout (a goal-arm or IL-GRU episode is refused), under nominal or a
  seen T4.S condition (a held-out one, such as T4.1, is refused: docs/04 1.7, review fixes). Each episode is
  labelled with `run_labels.stored` at the pilot's teacher seed. x is the streams' `dn_hz`: the core's
  filtered rates, or N6's projected currents (the state its readout read). e is y - u_goal, as above.
- **Aggregation.** `baselines/il_core.dagger` aggregates the teacher round and rounds 1 to k. Each episode
  is one scene block, with block ids distinct across rounds. `ridge.refit` gives each fit.
- **Checks before writing.**
  - Every round must hold `il_core.EPISODES_PER_ROUND` (20) episodes per readout, and k must be at most
    `ROUNDS` (3). Both come from docs/04 "Datasets".
  - The refits of rounds 0 to k - 1 must equal the stored ones bit for bit: the bundle's own
    `readout_<name>.npz` for round 0, and `.dagger<j>.npz` after that. So a wrong teacher round or a
    changed earlier round is caught.
  - All fits and checks finish before anything is written.
- **Output.** `readout_<name>.dagger<k>.npz` for each readout, then `dagger<k>.yaml`, both beside the
  bundle's own files. The yaml holds:
  - the bundle's files and the teacher seed;
  - the schedule;
  - per readout: lambda, sample count, and each round's episodes with their condition and their streams'
    and labels' SHA-256;
  - the files' SHA-256.

  A round that already exists is refused, so nothing is written over.
- **Next rollouts.** The runner reads a round when its run config sets `dagger_round: k`:
  `Bundle(..., dagger=k)` checks the round files against `dagger<k>.yaml`. Every manifest records
  `dagger_round` (0 is the bundle's own).

IL-GRU keeps its own refit (`baselines/il_gru/run.py` with `dagger.driven`, Part B).

### (3) The open-loop re-key

T1 streams carry `episode_seed` and no room or people seed. The pairing of renders (`blocks.partner`), the
T4 table key (`t4_run.key`), the degradation patterns (`conditions.episode_rng`, `degradations.rng`) and
the render-parity reader now key by `blocks.seeds(z)`:

- `(episode_seed,)` on a T1 episode;
- `(room_seed, people_seed)` on a loop-room episode.

`degradations.rng(cond, seed, *key)` draws from `[seed, *key, crc32(cond)]`, which is the generator from
before the re-key on a loop-room episode. So the stored loop-room configs stay loadable and their patterns
(the cached `T4.S-frames` and `T4.S-flicker.2` streams) are unchanged. A T1 episode never pairs with a
loop-room one.

The open-loop configs (`experiments/E3_openloop/*.yaml`) still name the loop-room batch
`20261009T083448Z`. Under decision 26 that batch is set aside: the configs load, but nothing new is built
on them. They point at a T1 batch once one exists. No config was edited, because there is no T1 batch to
name.

### Tests

All on synthetic data, CPU, without Isaac, flyvis or the map.

- `sim/tests/test_dagger_core.py::test_runner_episode_labels_back_to_the_driven_command`
  - The teacher (`flybrain.teacher.drive.Driver`) drives 15 steps in synthetic T1 room 1 (`t1.draw`, with
    four walking people). Scans are empty, so no clutter is seen.
  - Rows are recorded as `closed_loop_batch.episodes` records them, with `teacher_view`, and
    `closed_loop_batch.save` writes the episode.
  - `labels.label` on the saved streams gives the driven y bit for bit, and the carrot matches.
  - `twist_fk` leads `twist_obs` by one step. The people move (|v| > 0.1 m/s), and `people_pose` is
    (15, 4, 3) float64.
  - Two runs are identical.
- `sim/tests/test_dagger_core.py::test_core_dagger_rounds_on_synthetic_episodes`
  - **Setup.**
    - A synthetic pilot: four teacher-driven T1 episodes of 5 steps, with `run_card.yaml`,
      `results.yaml`, `states/connectome` and `states_n6/N6-s0` (seed 0).
    - A synthetic bundle: the law, both readouts fitted as `prepare` fits them, indices, and a one-edge
      core.
    - Runner episodes written by `save`: two per arm per round, 4 steps each. The schedule's 20 is lowered
      to 2 by monkeypatch.
    - `run_labels.OUT` is redirected to tmp, so nothing is written under data/.
  - **Round 1.** It rebuilds the teacher round, which equals the bundle's fit. It writes both readouts and
    `dagger1.yaml`: teacher seed 3, 4 × 5 + 2 × 4 = 28 samples, and W changed from round 0.
  - **Second run.** A copy of the bundle, with the labels redone into a fresh directory, gives identical
    files.
  - **Bundle.** It reads round 1's readouts at `dagger=1` and the bundle's own at 0.
  - **Round 2.** It checks round 1's stored fit and writes `dagger2`.
  - **Refused:**
    - a round already written;
    - a round-1 run passed as round 2 (wrong `dagger_round`);
    - a wrong count;
    - a fourth round.
- `tests/unit/test_openloop.py::test_open_loop_keys_t1_episodes_by_episode_seed`
  - Uses a synthetic T1 batch: two nominal episodes and one ego render, with streams as `t1_batch` writes
    them.
  - `conditions.streams` reads them, and the ego render pairs with its nominal by `episode_seed`.
  - `t4_run.key` separates the ego render from its nominal.
  - The ego render's frame-loss pattern equals its nominal's and `degradations.rng(cond, 0, episode_seed)`,
    and differs from the other episode's.
  - A loop-room episode keeps the generator from before the re-key, and does not pair with a T1 episode.

### What ran

- The new tests together with `tests/unit/test_teacher*.py`, `tests/unit/test_openloop*.py`,
  `sim/tests/test_closed_loop_batch.py`, `sim/tests/test_il_gru_arm.py`, `sim/tests/test_closed_loop.py`,
  `tests/unit/test_degradations.py` and `tests/unit/test_registered_point_configs.py`: 97 passed, 1 skipped
  (CUDA-only), run twice with identical outcomes. The three new tests ran a third time and passed.
- `ruff check` and `ruff format --check` on the touched Python files: clean.
- The full suite (polite_run -c 6 -m 32G -g none, CUDA_VISIBLE_DEVICES empty; tests/unit,
  tests/invariance, tests/golden, tests/benchmark, sim/tests): **894 passed, 7 skipped** (the CUDA-only
  tests) in 345 s, exit 0. That is Part B's 891 plus the three new tests.
- `scripts/check_disclosure.py`: OK (the denylist variable is unset, so the term scan was skipped; the
  size and data checks ran). `scripts/verify_hashes.py`: every manifest matches, exit 0.
- No T1 batch, no DAgger round on stored data, no bundle build, no GPU. Nothing under data/ was written or
  deleted.

### Left alone, and why

- **`sim/tasks/closed_loop.py`**, the one-environment runner on loop rooms, still stores float32
  `people_pose` and no `twist_obs`. Decision 26 sets loop rooms aside, and the batched runner is the T1
  path.
- **The labelling cost** of a DAgger round is not costed. A rough wall-clock reading from the first test
  is about 0.09 s per chain step on a synthetic T1 room with empty scans, and a label runs two chains per
  step. A round of 20 episodes of up to 90 s per readout is therefore hours of single-core CPU per
  instance. `run_labels.stored` runs one episode at a time.
- **The registered bundle config** (`PENDING-pilot-k19-ego`) and the E3 run configs are unchanged. No T1
  pilot or T1 batch exists to name.
- **IL-N5 and IL-N6** (`baselines/il_core`, open-loop teacher round only) are unchanged. The driver
  refits the closed-loop bundle's arms, which is docs/04's "W from DAgger per instance".
- **Stale directories, left in place:** the loop-room open-loop pilots (`data/derived/openloop_pilot/
  4d90dae746794547`, `5a875502d72c72ad`, `820e04cfee7f207d`, `96de8aa9cbfbd787`) and the loop-room twin
  batch `data/derived/twin_batches/20261009T083448Z` that the open-loop configs name.

### Open questions for the PI

1. **Counts.** The driver demands exactly 20 episodes per fitted readout per round, so a round costs 20
   episodes times the bundle's core and N6 arms. Is "per instance" per arm, as implemented?
2. **The DAgger target.** It is y - u_goal on the label's f_c, with the bundle's law kept fixed; the law
   is not refitted on DAgger data. Is that the intended rule?
3. **Which people the labels see.** The labels see the people the runner moved, which are scripted and do
   not yield (Part B, question 2). If the runner adopts the yield rule, `teacher_view` needs no change.

## Review fixes (2026-10-15, after the read-only review of parts A to C)

Status: done (CPU only). **No T1 batch ran and no DAgger round ran on real episodes: no number for any arm
here.** The teacher, the people rule and `labels.PARAMS` are untouched (hash prefix b410a5331f6a5881).

| Path | Lines (before, after) | What |
|---|---|---|
| `sim/tasks/dagger.py` | 188, 201 | `seen(d, doc)` refuses an episode whose `condition` is neither nominal nor T4.S (docs/04 1.7: held-out perturbations never enter training or DAgger data); `learner_round` and `driven` call it; `dagger<k>.yaml` records each episode's condition |
| `sim/tasks/controller.py` | 672, 673 | `summary(arr, sec, kind)`: `dn_mean_hz` only for a core arm (an N6 arm's `dn_hz` is its filtered projected current, an IL-GRU arm's its residual) |
| `sim/tasks/closed_loop_batch.py` | 656, 656 | `save` passes the arm's kind to `summary` |
| `sim/tasks/closed_loop.py` | 417, 417 | the same |
| `sim/tests/test_dagger_core.py` | 244, 269 | `save`/`rounds` take a condition; round 1's yaml records nominal; new `test_dagger_refuses_a_held_out_condition` |
| `sim/tests/test_closed_loop.py` | 110, 112 | `summary` with a core kind writes `dn_mean_hz`, with N6 or IL_GRU it does not |

- **Held-out conditions.** A run saved under T4.1 is refused by `next_round` before any fit (nothing is
  written beside the bundle) and by `driven`, the IL-GRU refit's collector, whose gap predates this
  sprint. The seen set is matched by name prefix `T4.S`; no closed-loop config names a T4.S condition yet.
- **Not changed:** the MLflow-side readers that treat `dn_hz` as rates (`closed_loop_batch.match`,
  `sim/tasks/log_closed_loop.py`) stay as they are, pending Part A's question 1; for an N6 or IL-GRU
  episode their "Hz" columns are not rates.
- **Wording:** Part B's question 3 now asks whether lum-matched is the docs/05 6.6 IL-GRU arm.

What ran: the new and changed tests (`sim/tests/test_dagger_core.py`, `sim/tests/test_closed_loop.py`):
passed, the new test raising the same refusal twice. The full suite (polite_run -c 6 -m 32G -g none,
CUDA_VISIBLE_DEVICES empty; tests/unit, tests/invariance, tests/golden, tests/benchmark, sim/tests):
**895 passed, 7 skipped** (CUDA-only) in 353 s, exit 0, Part C's 894 plus the new test. `ruff check` and
`ruff format --check` on the touched files: clean. `scripts/check_disclosure.py`: OK (denylist unset, term
scan skipped). `scripts/verify_hashes.py`: every manifest matches, exit 0. Nothing under data/ written or
deleted; no GPU.

## Quality pass (2026-10-15, after the review fixes)

Behaviour-preserving simplifications, and one refusal the read-only re-check found missing. No output or
hash moved; no T1 batch and no DAgger round on real episodes ran.

| Path | Lines (before, after) | What |
|---|---|---|
| `sim/tasks/controller.py` | 673, 670 | `STATES` folded into `state_files`; `Gru` keeps its size and the bound `Stepper.step` |
| `flybrain/readout/features.py` | 57, 56 | the `n6_vector` alias dropped |
| `flybrain/ladder/n6.py` | 28, 28 | `features`' seed is required (both callers pass it) |
| `scripts/run_openloop_pilot.py` | 732, 731 | the duplicate projection import removed |
| `sim/tasks/dagger.py` | 201, 211 | `round_episodes`: a round's episodes in run order, an episode directory listed twice (a run named twice) refused; `learner_round` and `driven` read through it, so a one-episode run listed twice can no longer meet a two-episode count; `driven` one loop, `next_round`'s per-episode indexing |
| `sim/tests/test_dagger_core.py` | 269, 284 | new `test_dagger_refuses_a_run_listed_twice_in_a_round` (`next_round` and `driven`, nothing written) |

Not changed: `baselines/il_gru.Stepper(model, n=None)`, the one-environment form only the tests call
(`tests/unit/test_il_gru.py`, `sim/tests/test_il_gru_arm.py`), kept as the reference the lockstep test
compares each environment against.

## Sprint 30c review fixes (2026-10-15)

| Path | Lines (before, after) | What |
|---|---|---|
| `scripts/score_closed_loop.py` | 400, 407 | `criterion` scores only arms with episodes under every H1 condition; the others (the teacher's nominal-only line) are listed under `no_h1_episodes` instead of a NaN statistic and drop, and the empty-slice warnings are gone |
| `sim/tests/test_nav2_standin.py` | 216, 230 | the teacher test mixes the teacher episodes with a synthetic connectome, N1-a, N1-b and goal (nominal and T4.1) and asserts the criterion runs warning-free, names both teacher arms under `no_h1_episodes` and has no NaN in criterion.csv's `h1_pspl` or `drop_from_nominal` columns |
| `docs/decisions/wp3-nav2-standin.md` | 349, 350 | the K = 5 configs named as a PI decision, not registered; Part A's test sentence now says the people are on their yielding crowds |

What ran: the full suite (polite_run -c 6 -m 32G -g none, CUDA_VISIBLE_DEVICES empty): **913 passed,
7 skipped** (CUDA-only) in 379 s, exit 0 (the new assertions sit in an existing test). `ruff check` and
`ruff format --check` on the 11 touched Python files: clean. `scripts/check_disclosure.py`: OK.
`scripts/verify_hashes.py`: every manifest matches, exit 0. No T1 batch ran; no number here is a T1 result.

## Quality pass after sprint 30c (2026-10-16)

Since sprint 30c Part B (wp3-nav2-standin.md), `people_at` is removed and the runner's and TwinEnv's T1
people yield under the teacher's rule (`closed_loop_batch.crowds`); Part B's open question 2 and Part C's
question 3 are answered by decision 44. The historical text above is left as written.

| Path | Lines (before, after) | What |
|---|---|---|
| `scripts/score_closed_loop.py` | 401, 406 | `criterion` refuses (ValueError naming each arm and its missing conditions) an arm with episodes under some H1 conditions but not all, so a partial run cannot quietly leave its rung and lower K; `no_h1_episodes` now holds only arms with no H1 episode at all, as its name says |
| `sim/tests/test_nav2_standin.py` | 230, 237 | the teacher test adds T4.2 for every arm but N1-b and asserts the refusal names N1-b and T4.2 |
| `sim/tasks/rl_env.py` | 537, 537 | the reward weights are called the config's stand-ins, not registered (docstrings only) |
