# WP3 record: the batched closed loop (sprint 13, task 3)

Status: runs done 2026-10-10. **A smoke, not a result.** It uses the connectome arm with the bundle's
RO-lin readout, the nominal condition, the 16 rooms of twin batch 20261009T083448Z and 30 s episodes.
Every open PI decision is replaced by the stand-ins listed below. The authorities are docs/06 3.1 mode 2,
docs/04 3.1 (ledger A1 and A2) and docs/05 6.4 and 6.7. This record follows wp3-closed-loop-first.md (the
loop), wp2-twin-campaign.md (the batched twin) and wp3-gpu-flyvis.md (flyvis on CUDA).

## What exists

| Path | Runs in | What |
|---|---|---|
| `sim/tasks/closed_loop_batch.py` | Isaac Lab; `log` in the project env | Runs N rooms of a twin batch in one InteractiveScene (`rl_env.rooms`, `rl_env.build`), in lockstep through one controller. Each episode is recorded as `closed_loop.py` records one. `log` sends the runs to MLflow with the stage figure, the rooms figure, the 4-environment tile movie and the rate-level match against one-environment runs. |
| `sim/tasks/controller.py` | both | Adds a batch dimension; the one-environment path is unchanged. `Sampler` and `Adaptation` accept leading environment axes. `FrontEnd(..., n)` holds flyvis for 2n eyes; `nodes` and `currents` are batched. `Core(..., batch)` runs one instance at batch N, and every row starts from row 0's state with the same Poisson events. `Controller.step` accepts four images or one (N, 4, h, w, 3) tensor. New: `kicks` and `KICK_STEPS`. |
| `sim/tests/test_closed_loop_batch.py` | project | 5 tests. (1) The batched sampler and adaptation equal per-environment ones. (2) The Poisson kicks given in pieces equal the full schedule. (3) Each core row at batch 3 equals a batch-1 run with the same input (CPU sync-free engine); kicks in 30-step pieces give the identical run. (4) `FrontEnd(n=2)` equals `FrontEnd(n=1)` per environment (real map, flyvis on the CPU). (5) Rate match, throughput and the contact cut on planted streams. |
| `experiments/E3_closedloop/batch.yaml` | | Bundle, twin batch, arm, condition, seconds and flyvis device. It points at `closed_loop.yaml` for the bundle's config. |

### Two controller changes that were not optional

These are memory fixes; both pass with identical output.

1. **The flyvis grey steady state is now computed for one environment and copied in place into a one-step
   state of 2N eyes.**
   - flyvis' `steady_state(1 s, 2N)` keeps every step; it peaked at 5.5 GB at N = 8 and 10.9 GB at N = 16
     (torch allocated).
   - With the change, the controller peaks at 1.06 GB at N = 8 and 1.59 GB at N = 16.
   - For N = 1 the state, and five frames of currents from it, are bit-identical to the old path.
2. **The Poisson kicks go to the engine 1 s at a time** (`KICK_STEPS` 1,000 steps), rather than as one
   30 s schedule.
   - The engine holds that schedule per trial: 9.7 M events per trial, so 1.2 GB on the device at batch 16.
   - The events are the same (same generator; the test checks this).

## Runs

GPU 0, `polite_run -c 6 -m 48G -g 0`, with the Isaac venv and the overlay. The other user's vLLM held 75.5 GB
of GPU 0 throughout, leaving 21 GB free.

| Run (`data/derived/closed_loop_batch/`) | What | Exit | Own GPU peak / card growth (MiB) | Wall |
|---|---|---|---|---|
| 20261010T092718Z | smoke, 2 environments, 2 s | 0 | 7,271 / 8,070 | 36 s |
| 20261010T092823Z | N = 8 (rooms e00 to e07), 30 s | 1 | 7,673 / 8,405 | 453 s |
| 20261010T093609Z | N = 16 (all rooms), 30 s | 1 | **9,493 / 9,800** | 730 s |
| 20261010T094830Z ... 20261010T103938Z (16 runs) | one-environment runs of each room, same script, `--envs e` (detached in tmux `closed-loop-batch`, log `~/data/flybrain/logs/closed-loop-batch.log`) | 0 for 13 rooms; 1 for rooms 6, 11 and 15 | 6,988 to 7,148 / 7,710 to 7,870 | 54 to 235 s each |
| `data/derived/closed_loop/20261010T104335Z` | `closed_loop.py --room batch --arms connectome --conditions nominal` (room e00), the sprint 10 script on the changed controller, flyvis on `cuda:0` (the default then; now pass `--flyvis-device cuda:0`) | 1 | 6,988 / 7,710 | 224 s |

- **The only failing check in every exit-1 run is `base_pose_follows_writes`:** 1.26e-4 to 1.30e-4 against
  1e-4 (verbatim, N = 16:
  `FAIL base_pose_follows_writes: 0.00012815665394905196 (expected <= 1e-4 m or rad)`).
  - The same value appears in one-environment runs and in `closed_loop.py` itself, so batching does not
    cause it.
  - Sprint 10 had 1.3e-5 and 6.8e-5 on the same rooms. Which component (x, y or yaw) exceeds the bound is
    not recorded [verify].
  - The bound was left unchanged.
- **The N = 16 peak is 9.5 GB for the process (sampled every 50 steps) and 9.8 GB of card growth**, so it is
  under the 10 GB cap with little margin. Of this, torch allocated 1.13 GB; the renderer takes the rest.
- MLflow (E3-closedloop):
  - `58f900fe57f94a41b1cf9cd9cde5ad3b`: one run card for the N = 8 and N = 16 runs and the 16 one-environment
    runs, with their exit codes, the match and the throughput.
  - `bb36864007e948b886357986d2aa0053`: the `closed_loop.py` reference.
- Outputs:
  - `match.yaml` in the N = 16 run.
  - Figures `data/figures/E3_closedloop/20261010T093609Z/{closed_loop_batch,rooms}{,.dark}.{png,svg}`.
  - Movie `data/animations/E3-closedloop/20261010T093609Z/tiles.mp4`: environments e00 to e03, four eyes
    each, every second control step at 25 fps (real time). It runs to the shortest of the four episodes:
    4.6 s here (115 frames), where e01 ends in its people contact at t = 4.56 s; it does not cover 30 s.
    This movie was drawn by that earlier rule; `sim/tasks/log_batch.py` now runs to the longest of the
    four episodes, an ended environment holding its last frame, so a rerun of `closed_loop_batch log` gives
    a longer movie than the one described here.
- Disk: 14 GB under `closed_loop_batch/` (N = 16 5.7 GB, N = 8 2.8 GB, the 16 single runs 5.5 GB) and
  360 MB for the reference.

## Throughput

Wall seconds on a shared card, with a device synchronisation at each stage boundary. Stage times are in ms
per control step of the whole batch. The N = 1 column is the mean of the 16 one-environment runs.

| Stage | N = 1 | N = 8 | N = 16 |
|---|---|---|---|
| render (rendering physics step, camera reads) | 66.9 | 193.1 | 334.1 |
| sampler | 0.50 | 0.60 | 0.74 |
| flyvis (CUDA) | 0.81 | 1.04 | 1.61 |
| currents | 0.11 | 0.15 | 0.16 |
| core (20 steps, graph replay, read-back, filter) | 1.20 | 3.79 | 7.29 |
| readout | 0.06 | 0.08 | 0.10 |
| base (three physics steps, GPU base, people poses, HM-c smoothing, command delay, joint reads) | 51.5 | 52.4 | 52.6 |
| other (rays, odometry, carrot, L0, clearances, recording; the controller's image stacking and luminance) | 4.1 | 15.4 | 37.9 |
| **loop per control step** | **125** | **267** | **435** |
| environment control steps per s | 8.0 | 30.0 | 36.8 |
| robot s per wall s | 0.16 | 0.60 | 0.74 |
| wall s per robot s | 6.26 | 1.67 | 1.36 |
| times A1 + A2 (0.125 s per robot s) | 50 | 13.3 | **10.9** |
| controller (sampler to readout) per robot s | 0.134 | 0.035 | **0.031** |

**How the ledger converts.** A1 + A2 at 0.125 GPU-s per robot second is 8 robot seconds, or 400 environment
control steps of 20 ms, per GPU-second. The task text says "8 environment steps per GPU-second"; read as
robot seconds that is the same budget. Read as control steps, it would be 50 times looser.

**What the table says, as a smoke:**

- **Batching cuts the per-environment cost by a factor of 4.6**, from 50 times A1 + A2 at N = 1 to 10.9 at
  N = 16.
- **The controller is now within budget:** 0.031 s per robot second at N = 16, a quarter of A1 + A2. The
  core grows linearly with N (its host-side spike read-back and filter); flyvis and the VPN operator barely
  grow.
- **What still misses the ledger is the twin.** Render grows with N at 20 ms per environment (64 spp). The
  physics base is flat at 52 ms. "Other" grows by 2.3 ms per environment: the per-environment Python of
  carrot, L0, clearances and recording, plus the controller's image stacking (not timed apart).
- At N = 16 the loop runs at 37 environment steps per second, the batched twin campaign's rate (40 at 16
  environments, 64 spp). The controller adds 2% to the loop.

## Each environment against a one-environment run of the same room

The rule is [design]: per-neuron mean DN rates over the episode, correlation of at least 0.99 and a mean
difference of at most 0.5 Hz. It lives in the comparison step (`log`), which ran after the runs; no file
shows whether the values were fixed before the runs [verify]. Why these values: 0.99 sits below the
rate-level agreement already accepted for the GPU engine step and flyvis on CUDA (r 0.9999 and above), and
0.5 Hz is the lower edge of the stand-in band. The data clear it by a wide margin (correlation at least
0.99988, mean difference within 0.027 Hz), so the verdict does not hinge on the values.

**All 16 environments of the N = 16 run match** their one-environment runs:

| Measure | Range over the 16 environments |
|---|---|
| per-neuron mean-rate correlation | 0.9999 to 1.0000 |
| mean difference | -0.027 to +0.025 Hz |
| largest single-neuron difference | 1.2 to 3.9 Hz |
| largest per-step pool-mean difference | 0.36 to 0.66 Hz |
| largest path gap | 0.02 to 0.24 m |
| final progress | equal within 0.04 m |
| largest saturated-command difference | 0.38 to 0.92 (spike-level divergence, as in wp3-gpu-flyvis.md) |

Rooms e01 and e09 end in a people contact at step 228 and 252 (t = 4.56 s and 5.04 s). The one-environment runs end at the same
point.

Cross-checks:

- **N = 8 against N = 16** (rooms e00 to e07): correlation at least 0.9999, mean difference within 0.017 Hz,
  path gap up to 0.29 m.
- **`closed_loop.py` on room e00 against the batched e00:**
  - Correlation 1.0000, mean difference 0.010 Hz, path gap 0.04 m.
  - Progress 4.90 m (batched) against 4.88 m (`closed_loop.py`). Sprint 10 recorded 4.88 m with flyvis on
    the CPU and the old operator.

Spike-level identity is not expected. The rows share the initial state and the Poisson events, but the
images differ: in the batch the rooms sit at other world origins and the textures are projected in world
space. Above that, the CUDA arithmetic's spike trains diverge, as wp3-gpu-flyvis.md found.

## Per-environment episodes (N = 16)

The values span the 16 rooms.

- Progress is 1.67 to 5.71 m and the path 1.47 to 6.86 m.
- 14 rooms run the full 1,500 steps without contact. e01 and e09 hit a person at 4.6 s and 5.0 s.
- Minimum static clearance is 0.13 to 0.64 m; minimum people clearance (no contact) is 0.06 to 0.74 m.
- Readout share is 0.08 to 0.14 on v_x and 0.37 to 0.70 on omega. As in sprint 10, the readout is mostly
  noise on omega.
- Protective steps: 29 to 1,084.
- These are the scripted rooms' drives with the linear law as u_goal. One episode per room says nothing
  about the core.

## Choices made here (design, for review)

1. **One core instance at batch N, with every row starting from row 0's initial state and sharing one
   Poisson schedule.** Environment e then differs from a one-environment run of its room only by its input.
   The engine's default draws a different initial state per row.
2. **A contact ends an environment's record, not the loop.** The environment keeps stepping and nothing
   reads it; the loop stops when every environment has a contact.
3. **The scene is `rl_env.build`'s, which has no sonar caster.** Sonar is not recorded; no closed-loop
   reader uses it.
4. **Per-episode stage times in the manifests are 1/N of the batch's**, and are labelled so.
5. **The one-environment references are this script at `--envs e`.** The extra check on e00 is
   `closed_loop.py` itself.

## Stand-ins in force (open PI decisions, not pre-empted)

Poisson background 2 Hz at gain 0.06875 mV, band 0.5 to 5 Hz, g_fe 0.05 (30 Hz target), ties_fixed, no
synapse threshold, histamine excitatory, s = 1, units off, N3c as the type-level rung (not run), teacher
at 1,024 samples with the 0.9 bar, g_hat zeroed, HM-c kappa_c 0.25 m, the linear law as u_goal (lambda
1e-4), 20 ms delay, all-visible body masks, zero arm pose, the placeholder field set, walking speeds 0.8
to 1.5 m/s, 64 spp, the GPU engine step with rate-level parity, batch 20261009T083448Z, bundle
12939da8702f1ac1, flyvis on CUDA (wp3-gpu-flyvis.md), no rate limit (a_max and alpha_max unregistered),
and the [design] rate-match rule above.

## Open for the PI

- **Render setting** (A2): with the controller at a quarter of A1 + A2, the 64 spp eyes and the PhysX steps
  are the whole gap (10.9 times at N = 16). The choice is fewer samples per pixel, raster rendering or a
  rescaled ledger.
- **The pose check bound** (1e-4) fails at 1.3e-4 in about a third of these closed-loop episodes, batched or
  not. Either loosen it or find the component first (answered below, 2026-10-10).
- **Batch size against the 10 GB share:** N = 16 peaks at 9.5 to 9.8 GB. N = 32 would need about 12 GB
  (twin campaign: 10.6 GB growth at 32 environments, plus the controller).
- **Whether the stale and smoke directories may be removed** (none deleted):
  - `data/derived/closed_loop_batch/20261010T092718Z`: the 2-environment smoke, 52 MB.
  - The one-environment reference runs listed above, 5.5 GB, if the match need not be reproduced.

## 2026-10-10: the pose-check residual explained (sprint 17, task 2)

The bound stays at 1e-4 m or rad. The 1.3e-4 failures come from a bug in the write path. The bound itself is
not below the physics step's resolution. It is 7 times the residual of an episode with no steer wrap
(1.25e-5 to 1.51e-5 in every such run) and 25 times the float32 spacing of a world coordinate at 64 m.

The cause is the swerve inverse kinematics. Its steer targets drift without bound. The simulator reports the
continuous steer joints wrapped into [-2π, 2π]. When a held target meets that wrap, the position drive spins
the module, and the spin's reaction turns the base during the physics step.

Every run over 2e-5 has a steer wrap with more than 1 rad of motion in that 20 ms step; normal steps move at
most 0.53 rad. Every run without one stays at about 1.3e-5.

Fix: `swerve.steer_rule`, called by `swerve.Swerve.inverse` and `gpu_base.Base.inverse`, now keeps moving
targets within ±3π/2 (`swerve.STEER_EDGE`), flipping the module once at the edge. CPU tests cover this.
`closed_loop_batch.py` records the per-axis maximum as `pose_err_xy_yaw`.

One verification batch under the new rule, `closed_loop_batch/20261010T194326Z` (connectome nominal,
16 rooms), passed the pose check at 4.2e-5 with no steer wrap. The tables, the analysis and the
verification batch are in wp3-pose-check-bound.md. A smoke under the stand-ins listed there, not a gate
decision.
