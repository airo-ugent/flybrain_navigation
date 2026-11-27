# WP3 record: the first closed loop in process (sprint 10, task 1)

Status: runs done 2026-10-10, both exit 0; **rerun after the review** (readout labels y - u_goal of the
law; sections "The bundle", "Runs", "Episodes" and "Throughput" give the rerun, the first run's numbers
are kept where marked). **A smoke, not a result**: two rooms, 30 s, one episode per arm
and condition, a readout with negative out-of-fold information, a goal law that does not follow a
doubled-back route, the stand-in operating point. Authorities: docs/06 3.1 mode 2 and 2.1 (sim/tasks,
sim/safety); docs/05 1.3, 6.3, 6.4 and 6.7; docs/04 E3 and 3.1 (A1, A2). Follows
docs/decisions/wp3-openloop-gpu.md (the readout and the GPU step), wp2-twin-people.md and
wp2-twin-campaign.md (the rooms).

## What exists

| Path | Runs in | What |
|---|---|---|
| `sim/tasks/controller.py` | both | the in-process controller: luminance and the frozen W as one torch sparse CSR matrix on the GPU, online luminance adaptation (the cache's rule, frame by frame), one native 20 ms flyvis step (CPU), the VPN operator, the core on the compiled graph-captured sync-free step (batch 1, one 20-step chunk per frame, the previous frame's currents: the pilot's hold rule), DN filter (tau_r 50 ms), u_goal + W'x + b and HM-c saturation; per-stage wall times. `python -m sim.tasks.controller <config>` (project env) writes the bundle |
| `sim/tasks/closed_loop.py` | Isaac Lab | one room per run, every arm and condition as an episode in one environment: eyes, rays, odometry, carrot, controller, HM-c smoothing, the command-delay hook, four 5 ms physics steps with the GPU base and the people; L0 logged per step; a contact ends the episode |
| `sim/tasks/log_closed_loop.py` | project | MLflow (E3-closedloop) with a run card, the paths and stage-time figure (light and dark), one movie per arm (nominal): four eyes, scan with people, carrot and fields, commands with the readout's part, DN rates |
| `sim/tests/test_closed_loop.py` | project | 5 tests: torch luminance equals the cache's; the torch sampler equals `SamplerMatrix.sample` (uncovered columns grey); online adaptation equals `cache.adapt`; the episode summary on a planted short episode; the refit recovers a planted readout |
| `experiments/E3_closedloop/closed_loop.yaml` | | arms, instances, operating point, law lambda, delay, conditions |

## Environment

The Isaac Lab venv (torch 2.11.0+cu128, numpy 2.5.1) imports flybrain from the repository root as before
(`flybrain.core`, `readout`, `openloop.states`, `frontend.flyvis_wrapper.model` all import), but lacks
flyvis and pyarrow (the input map). Rather than install into the venv, a `--no-deps` target install sits
beside it: `~/data/flybrain/sim/isaaclab-3.0-flybrain-overlay/site` (170 MB) with flyvis 1.2.0 (sources
identical to the project env's), datamate 1.0.0, xarray 2026.9.0, toolz 1.2.0, pyarrow 25.0.1,
python-dotenv 1.2.4, cachetools 7.2.1, colorama 0.4.6, ruamel-yaml 0.19.1 (the project env's versions;
`uv pip install --target ... --no-deps`). `controller.overlay()` appends it to sys.path, after the venv,
so Isaac's torch and numpy win. Revert: stop calling `overlay()` (or remove the directory); the venv
itself is unchanged. The project is not installed into the venv (the docs/06 3.1 `pip install --no-deps -e .`
would not have brought flyvis either).

## The bundle

`data/derived/closed_loop_bundle/12939da8702f1ac1/` (current; bundle.yaml with config, source hashes, the
label definition, git state;
run_card.yaml): core weights of identity abdbef8f and N1 8b236d4a (13,762,528 edges each), VPN and DN-pool
indices (8,726 VPNs, 1,316 DNs), g_fe 0.05 (the pilot's), and:

- **RO-lin refitted** on all 16 nominal blocks of the sprint 8 pilot (5a875502d72c72ad, stored states and
  seed-0 labels, 24,000 samples, label lag 0) on **y - u_goal with u_goal the linear law below** (docs/05
  6.4: when the law replaces the chain the labels are y - u_goal of the law; the first bundle
  `fa4848d3e398cca7`, left in place, fitted e = y - y_free, which omitted y_free - law(f_c), SD 0.033 m/s
  and 0.198 rad/s on these labels): lambda by the nested CV's inner rule over the 16 blocks, then one
  fit. Both readouts chose lambda 10^4, the largest value; bias (v_x, omega) = (-0.012, 0.074), unchanged
  (the law's residual has mean zero); weight norms 0.026 and 0.204 (connectome), 0.026 and 0.200 (N1),
  against 0.024 and 0.200, 0.024 and 0.197 before. The pilot scored readouts on e = y - y_free at
  I = -0.068 (connectome) and -0.061 (N1) out of fold; the relabelled refit was not rescored out of fold.
- **u_goal: the twist-free linear law** of docs/05 6.4 on f_c, fitted on the same blocks' y_free (lambda
  1e-4, stand-in): v_x = 0.026 sin + 0.147 cos + 0.008 d + 0.172; omega = 0.830 sin + 0.224 cos - 0.040 d -
  0.204 (identical in both bundles). The online MPPI chain is not in the loop (docs/05 names the law as
  the declared fallback).
- **Declared deviations of the command path.** The docs/05 6.7 rate limit (|dv| <= a_max T, |domega| <=
  alpha_max T) is not applied, as in the twin campaign (wp2-twin-scene-first.md) and in the teacher whose
  labels the readout is fitted on: a_max and alpha_max are not registered (docs/02: measured by system
  identification). The loop's omega steps of about 1 rad/s between control steps are therefore unlimited.
  `twist_fk` in streams.npz is the forward kinematics of the last physics substep (joints at t_k + 15 ms),
  as in `sim/tasks/t1_episode.py`, whose contract `labels.py` reads; every other stream is at t_k.

## Runs (GPU 0, `polite_run -c 6 -m 48G -g 0`, one session for both rooms)

| Run | Room | Bundle | MLflow (E3-closedloop) |
|---|---|---|---|
| `data/derived/closed_loop/20261010T015917Z/` (1.8 GB, current) | people room of sprint 6, 3 walkers, route 11.3 m | 12939da8 | 666353d6aac94dbcbc3745cd54f48320 |
| `data/derived/closed_loop/20261010T022023Z/` (2.2 GB, current) | batch room 20261009T083448Z-e00 redrawn alone (check: same room from the seeds); route = its scripted drive | 12939da8 | 33537d3f3adc4419a51c66d15ca2bec7 |
| `data/derived/closed_loop/20261010T004241Z/` (1.7 GB, first run) | people | fa4848d3 | 86ae878a04784e689a5fad3617769a02 |
| `data/derived/closed_loop/20261010T010342Z/` (2.2 GB, first run) | batch | fa4848d3 | 891ad8fcc07d479ba58d8d44e21364ae |

Rerun: tmux `closed-loop-2`, 03:59 to 04:43 (44 min for both rooms), both exit 0, every check passes
(every episode ran, base pose error 1.3e-5 and 6.8e-5, own GPU peak 7,877 and 7,861 MiB under the 8 GB
cap). Figures `data/figures/E3_closedloop/<run>/closed_loop{,.dark}.{png,svg}`; movies
`data/animations/E3-closedloop/<run>/<room>-<arm>-nominal.mp4` (six per run pair). Logs
`~/data/flybrain/logs/closed-loop-2.log` (rerun), `closed-loop.log` (first run). Smoke directories left in
place: `20261010T003813Z`, `20261010T003930Z`, `20261010T004120Z` (2 to 6 s, one or two arms).

## Episodes (rerun; 30 s = 1,500 steps; delay 0.02 s; placeholder fields)

| Episode | Steps | Progress (m) | Path (m) | Min clearance static / people (m) | Protective / warning steps | First protective (s) | Contact | Readout share v_x / omega | Mean abs W'x + b, omega (rad/s) |
|---|---|---|---|---|---|---|---|---|---|
| people, connectome, nominal | 1,500 | 4.33 | 4.81 | 0.204 / 0.163 | 1,053 / 1,500 | 4.38 | no | 0.159 / 0.522 | 0.28 |
| people, connectome, T4.1 | 1,500 | 4.31 | 4.84 | 0.236 / 0.123 | 1,158 / 1,500 | 4.38 | no | 0.162 / 0.508 | 0.33 |
| people, N1, nominal | 1,500 | 4.27 | 5.08 | 0.216 / 0.098 | 1,049 / 1,500 | 4.42 | no | 0.171 / 0.507 | 0.39 |
| people, N1, T4.1 | 1,500 | 4.27 | 5.25 | 0.263 / 0.079 | 1,176 / 1,494 | 4.36 | no | 0.183 / 0.499 | 0.43 |
| people, goal, nominal | 963 | 4.53 | 4.81 | 0.000 / 0.192 | 758 / 963 | 4.10 | yes (static, 19.3 s) | 0 / 0 | 0 |
| people, goal, T4.1 | 963 | 4.53 | 4.81 | 0.000 / 0.192 | 758 / 963 | 4.10 | yes (static, 19.3 s) | 0 / 0 | 0 |
| batch, connectome, nominal | 1,500 | 4.88 | 6.05 | 0.635 / 0.480 | 415 / 1,146 | 12.5 | no | 0.121 / 0.422 | 0.21 |
| batch, connectome, T4.1 | 1,500 | 4.82 | 5.89 | 0.635 / 0.434 | 495 / 1,235 | 5.64 | no | 0.123 / 0.428 | 0.26 |
| batch, N1, nominal | 1,500 | 4.92 | 6.13 | 0.635 / 0.470 | 492 / 1,003 | 12.3 | no | 0.115 / 0.433 | 0.22 |
| batch, N1, T4.1 | 1,500 | 4.80 | 5.56 | 0.635 / 0.433 | 566 / 1,218 | 5.36 | no | 0.127 / 0.483 | 0.27 |
| batch, goal, nominal | 1,500 | 4.99 | 6.38 | 0.626 / 0.449 | 671 / 935 | 12.56 | no | 0 / 0 | 0 |
| batch, goal, T4.1 | 1,500 | 4.99 | 6.38 | 0.626 / 0.449 | 671 / 935 | 12.56 | no | 0 / 0 | 0 |

Readout share: mean |W'x + b| over mean |u_goal| + mean |W'x + b|, per output. The goal arm is unchanged
from the first run (it reads neither the eyes nor the readout). What the table says, as a smoke only:

- **The loop closes and is deterministic where it should be**: the goal arm, which does not read the eyes,
  gives identical episodes under nominal and T4.1; the readout arms differ between conditions.
- **The readout is still mostly noise on omega after the relabel.** Labelled on y - u_goal of the law,
  W'x + b is 0.21 to 0.43 rad/s in mean magnitude on omega (first run, labels y - y_free: 0.27 to 0.38),
  as large as u_goal's; shares 0.42 to 0.52 on omega (first run 0.42 to 0.52), 0.12 to 0.18 on v_x. So
  the omitted term was not what made the readout large: with lambda at the grid's top and I < 0 out of
  fold the readout is mostly noise, whichever reference it is fitted against.
- **The goal law cannot follow the people room's route.** The route doubles back at x = 2.85 m; once the
  carrot is behind the robot the law's v_x falls to about zero and omega to -0.5 rad/s, so every arm hooks
  at x = 1.6 to 1.8 m; the goal arm reaches a static obstacle (clearance 0) at 19.3 s. In the first run the
  connectome arm also touched it (28.4 and 29.5 s); in the rerun no readout arm does (minimum static
  clearance 0.20 to 0.26 m). One episode each: the contacts say nothing about the cores.
- **Protective events start at 4 s in the 8 x 6 m room** (the placeholder 3 m field), 5 to 13 s in the batch
  room; they mark failure time only (stand-in rule), so every episode is a failure under docs/04 1.8.
- People minimum clearance 0.079 m (N1, T4.1, people room); no people contact.

## Throughput (rerun; one environment, shared card; mean over the 6 episodes of each room; wall s per robot s)

| Stage | People room | Batch room |
|---|---|---|
| render (the rendering physics step and the four camera reads) | 3.64 | 3.42 |
| sampler (luminance, sparse W, to host, adaptation) | 0.025 | 0.025 |
| flyvis (one native step, CPU) | 0.338 | 0.343 |
| currents (VPN operator, CPU) | 0.054 | 0.055 |
| core (20 steps, graph replay, read-back) | 0.063 | 0.064 |
| readout (filter, W'x + b, law, saturation) | 0.003 | 0.003 |
| base (three non-rendering physics steps, GPU base, people writes) | 2.74 | 2.77 |
| other (rays, odometry, carrot, L0, recording) | 0.22 | 0.23 |
| **loop** | **7.09** (0.142 s per step) | **6.91** (0.138 s per step) |

These are wall seconds on a shared card (the metric is now named `wall_s_per_robot_s`; the first run's
manifests call it `gpu_s_per_robot_s`). Ledger A1 + A2 is 0.125 GPU-s per robot second: the loop is
**55 to 57 times over**. The controller (sampler to readout) costs 0.48 s per robot second, itself 3.9
times A1 + A2 (flyvis on the CPU is two thirds of it; the GPU form, docs/06 3.1 mode 2, is the controller's
throughput lever); the core alone 0.06, under A1 (0.1). Render and the PhysX steps set the rate, as in the
twin campaign record. Each step synchronises the device at every stage boundary for the split; an
unmeasured loop would be a little faster. Per episode setup (engine build, Poisson schedule, compile and
capture) 7 to 9 s; app start 5 s, controller load 9 s.

GPU: this process's peak 7,877 MiB (people) and 7,861 MiB (batch) by nvidia-smi per-process samples every
250 steps (under the 8 GB cap; a short peak between samples is not excluded), the same as the first run.

## Choices made here (design, for review)

1. The overlay instead of an install into the Isaac venv (revertible without touching it).
2. Hold rule: image k drives the core during the next frame (the pilot's), so the command at step k comes
   from DN rates at t_k and the image at t_k reaches the command one step later; the delay hook adds 0.02 s.
3. The goal arm runs the connectome with W = 0, b = 0, so its timing and DN movie match the other arms.
4. A fresh engine per episode with the same seed: every arm sees the same Poisson events and initial state.
5. Flyvis on the CPU (the wrapper's pinned form); W, luminance and the core on the GPU. docs/06 3.1 mode 2
   puts the front end on the GPU too; that form is the controller's throughput lever (0.34 of 0.48 s).
6. The batch room is redrawn alone in one environment: its world-space textures differ from the batch render.

## Stand-ins in force (open PI decisions, not pre-empted)

Poisson background 2 Hz at gain 0.06875 mV, band 0.5 to 5 Hz, g_fe target 30 Hz (g_fe 0.05), ties_fixed, no
synapse threshold, histamine excitatory, s = 1, units off, N3c as the type-level rung (not run here), teacher
at 1,024 samples with the 0.9 bar, g_hat zeroed (both outputs), HM-c coupling-preserving saturation with
kappa_c 0.25 m, all-visible body masks, zero arm pose, the placeholder field set (a protective event marks
the failure time and does not end the episode), walking speeds 0.8 to 1.5 m/s, 64 spp, the GPU engine step
with rate-level parity, the 16-room batch 20261009T083448Z as pilot material, the RO-lin readout of the
sprint 8 GPU pilot (refitted on all its blocks on y - u_goal of the law), the linear goal law with lambda
1e-4, command delay 0.02 s, label lag 0, no rate limit (a_max, alpha_max unregistered), one shared
operating point for both arms.

## Open for the PI

- **Goal controller in the loop**: the online y_free chain (MPPI per step, cost not measured here) or the
  linear law, which fails on a route that doubles back; the law's lambda.
- **Readout for closed loop**: docs/05 fits W per instance on DAgger data; a readout from the scripted
  open-loop pilot (I < 0) only adds noise. DAgger in the twin is sprint 12's item.
- **Command delay** to inject until E1 measures the chain.
- **a_max and alpha_max** for the docs/05 6.7 rate limit (with the docs/02 steering-rate limits from system
  identification); until then no rate limit runs anywhere (loop, twin campaign, teacher).
- **Operating point of the loop**: both arms run at 0.06875 mV, 2 Hz (stand-in), while docs/04 1.3 sets gain
  and background per instance on its grid and the front-end-on grid (wp1-operating-point-frontend.md) puts
  every best point at 1 Hz (0.5 to 2 Hz). Which grid sets it, and per instance or shared; then
  closed_loop.yaml takes gain and rate per arm from the regime results.
- **Throughput**: 53 to 57 times A1 + A2 per environment at 64 spp; flyvis on the GPU and batched
  environments are the obvious levers, the renderer the binding one.
- Whether the smoke directories (above), the first bundle `fa4848d3e398cca7` and the first run's two
  directories may be removed.
