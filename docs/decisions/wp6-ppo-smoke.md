# WP6 record: PPO-GRU in Isaac Lab, the environment wrapper and a training smoke (sprint 12, task 2)

Status: code and tests done 2026-10-10; the 50,000-step training smoke runs detached (tmux `ppo-smoke`, log
`~/data/flybrain/logs/ppo-smoke.log`, started 08:52). **A smoke, not a result**: 50,000 environment steps
against the 20 M per seed of docs/04 A5, no hyperparameter evaluation spent, stand-in reward weights.
Authorities: docs/06 2.1 (`baselines/ppo_gru`: PPO in Isaac Lab, a residual on u_goal, matched and standard
size; "Baselines share one tuning budget"), docs/05 6.4 and 6.6 (every learned policy a residual on the same
u_goal; baseline observations), docs/04 E7 and section 3.1 (A2, A5).

## What exists

| Path | Runs in | What |
|---|---|---|
| `sim/tasks/rl_env.py` | Isaac Lab (pure parts in both) | `TwinEnv`: N rooms of a twin batch as one vectorised environment (`reset`, `step(residual)`, self-resetting); `Eyes`: the controller's front end batched over environments (sampler on the GPU, adaptation per environment, one flyvis step for all 2N eyes, the VPN operator); `reward`, `privileged`, `Delay`, `rooms`, `luminance` (lookup-table form of `controller.luminance`) |
| `baselines/ppo_gru/__init__.py` | both | `ActorCritic` (GRU actor, MLP critic on privileged state), `Normaliser`, `gae`, `collect`, `update`, `train`, `load_config` |
| `baselines/ppo_gru/train.py` | Isaac Lab | training, then two deterministic evaluations (policy mean action; zero residual = u_goal alone), outputs under `data/derived/ppo_gru/<run>/` |
| `baselines/ppo_gru/log.py` | project | MLflow experiment E7-rl with a run card, the learning-curve figure (light and dark), the rollout movie |
| `experiments/E7_rl/ppo_smoke.yaml` | | rooms, bundle, size, steps, reward weights, PPO settings (all stand-ins) |
| `tests/unit/test_ppo_gru.py`, `sim/tests/test_rl_env.py` | project | 12 tests (below) |

## Design (where the plan is silent; for review)

1. **PPO**: plain torch (no new dependency). rsl-rl 5.4.1 imports in the Isaac venv but is not used: the
   matched-size GRU, the residual and the tests in the project environment are simpler without it.
2. **Environment** over the batch `20261009T083448Z` (16 rooms redrawn from their seeds and checked against
   each manifest; one room per environment, fixed through training), 64 spp, the batch's 30 s as the time
   limit. **`t1_batch.py` is not imported**: it and `closed_loop.py` start the app on import, so the scene
   build and the substep loop are repeated in `rl_env.py` (debt; an import-safe scene module would serve all
   three).
3. **Command path** as the closed loop: u_goal = the bundle `12939da8702f1ac1` linear law on f_c (lambda
   1e-4, g_hat zeroed), plus the residual (action times the scale 0.2 m/s, 1.0 rad/s), HM-c saturation
   (kappa_c 0.25 m), smoothing (tau_cmd 40 ms), the delay of one control period (equal to `CommandDelay(0.02)`,
   tested), no rate limit (a_max, alpha_max unregistered).
4. **Observation** (actor; changed in the quality pass): `baselines/common.observation`, shared with IL-GRU:
   a sensor minus the grey frame's, then f_c and the measured twist (forward kinematics of the last
   substep). Sensor (config `sensor`): `lum`, the docs/05 6.6 GRU arm's normalised column luminance (64
   sectors at matched size, all 1,442 columns at standard size), the default; `fv`, flyvis's max(V, 0)
   pooled in the same sectors; `vpn`, the VPN currents (an extra control). At matched size a sensor wider than
   64 is projected to 64 by a fixed seeded Gaussian matrix. No carrot or route beyond f_c. **Held one control
   period** as the core's input: the residual at step k reads the frame rendered at the end of step k - 2
   (the frame the core reads in the closed loop, controller.py's hold rule), with that period's f_c and
   twist; zero at an episode's first step (`rl_env.Hold`, tested beside the batched front end). Before the
   quality pass the actor read the fresh frame, one period (20 ms) ahead of the core and IL-GRU: the smoke
   started at 08:52 ran that code. **Note:** under the placeholder `column_to_vpn` (every row column =
   POOLED), each VPN reads its type's mean per eye, so the `vpn` sensor carries per-eye type means only.
5. **Sizes** (changed in the quality pass): one rule for every GRU baseline, `baselines/common.gru_hidden`
   (entry point since the sprint 12 review: `baselines/common.gru_size`; numbers unchanged),
   the trainable count (log-SD counted) nearest to 2(N_DN + 1) = 2,634 at matched size: 11 units on 70
   inputs, **2,765** actor parameters (10 units gave 2,484, the rule the smoke ran); nearest to one million
   at standard size (202 units on 1,448 `lum` inputs, 1,001,520). The critic (two 128-unit tanh layers on actor inputs
   plus 9 privileged values: u_goal, both clearances capped at 3 m, progress and time fractions, the applied
   command) is training-only and not counted. Running input normalisers are statistics, not trained.
6. **Reward per 20 ms step** (stand-ins): 10 x route progress (m); -0.1 x (1 - clearance / 0.3 m) under the
   margin (nearest of static and people); -0.01 per step with a lidar hit in the placeholder protective field;
   -10 at contact; -0.1 x |change of the saturated (v_x, omega)|^2. The clearance and contact terms are the
   simulator's true clearances (true pose against the true people and statics), a training signal only,
   never observed by the actor; progress uses the harness pose, which the robot has (docs/05 5.2). The smoothness weight was 1.0 in the
   preflight, where it was -0.53 per step against +0.044 for progress (exploration noise), so it was cut to 0.1
   before the smoke. No arrival bonus (not among the docs/04 terms); arrival ends the episode.
7. **Episodes**: contact or arrival terminate, the time limit truncates (bootstrapped from the critic). An
   environment resets itself; its first observation is the grey frame (flyvis at the grey steady state,
   currents zero), so no extra render is spent on resets.
8. **PPO** (stand-ins, none of the 16 tuning evaluations spent): rollout 64 steps x 16 environments = 1,024
   per update (49 updates), gamma 0.99, GAE lambda 0.95, clip 0.2, 4 epochs, 4 minibatches of whole
   environment sequences (BPTT over the rollout), Adam 3e-4, value coefficient 0.5, no entropy bonus, grad
   norm 1.0, initial action SD exp(-0.7).
9. **Evaluation** after training: 1,500 steps from every start, the policy's mean action and the zero
   residual (u_goal alone, the floor controller); each room's first episode summarised; room 0's policy
   episode recorded for the movie.

## Checks

- Tests (project env; run with `CUDA_VISIBLE_DEVICES=""`, as flyvis's CPU load fails with a visible GPU in
  this test process): matched size 2,484 and standard 1.0 to 1.1 M; GAE equals a plain loop; `evaluate`
  replays the rollout's log-probabilities with resets; the normaliser equals numpy; PPO learns a toy residual
  (reward per step -2.2 to -0.31 in 40 updates); the reward terms; the privileged state; `Delay` equals
  `CommandDelay(0.02)`; the lookup luminance equals `controller.luminance`; the batched sampler equals the
  controller's per environment; the batch rooms redraw from their seeds; the batched `Eyes` equal the closed
  loop's `FrontEnd` per environment over three frames (rtol 1e-4), and a reset restores the grey state.
- **Preflight** in Isaac Lab (`--env_steps 1 --eval_steps 30`, run `data/derived/ppo_gru/20261010T064800Z/`,
  left in place; its figure and movie were logged to a scratch MLflow store only): one update of 1,024 steps
  in 91 s, **11.3 environment steps per second (0.0056 of A2's 2,000)**; render 63 s, physics 18 s, front end
  6 s, geometry 2 s, policy 1.5 s, update 0.8 s; torch peak 0.15 GB; **own GPU peak 8,307 MiB, over the 8 GB
  cap by 115 MiB** (exit 1 on that check only). Luminance then moved to per-channel lookup tables (the
  batched float temporaries were most of torch's 0.15 GB); the smoke reports whether that is enough. The card
  is shared with the IL-GRU task during these runs.

## Throughput against the ledger

At 11.3 environment steps per second, A5's 20 M steps per seed would take about **490 wall hours per seed**
(A5 assumes 2,000 per second, about 2.8 hours). The renderer at 64 spp sets the rate, as in every twin run
(the 16-environment batch recorded 40 steps per second without a policy or front end; here the shared card
and the front end on the CPU slow it further). PPO-GRU at docs/04's 20 M steps per seed is not feasible on
the rendered twin at this setting; the levers are the ones already open (lower spp after a parity check,
more environments per GPU, the front end on the GPU).

## Smoke run

Running: `scripts/polite_run.sh -c 6 -m 48G -g 0 -t ppo-smoke -- env OMNI_KIT_ACCEPT_EULA=YES timeout 14400
.../isaaclab-3.0/.venv/bin/python baselines/ppo_gru/train.py experiments/E7_rl/ppo_smoke.yaml`; first update
at 08:55 (94 s per update, reward per step -0.020, progress 0.0044 m per step). Expected about 75 min of
training and 60 to 70 min of evaluation. Then
`uv run --frozen --extra frontend python -m baselines.ppo_gru.log data/derived/ppo_gru/<run>` logs it to
E7-rl (curve figure under `data/figures/E7_rl/<run>/`, movie `data/animations/E7-rl/<run>/rollout.mp4`).

## Stand-ins in force (open PI decisions, not pre-empted)

Everything of the sprint's list that this path touches: the linear law as u_goal (lambda 1e-4, g_hat zeroed),
HM-c with kappa_c 0.25 m, command delay 20 ms, no rate limit, the placeholder field set, all-visible body
masks, zero arm pose, walking speeds 0.8 to 1.5 m/s, 64 spp, the 16-room batch as training material; plus the
reward weights, PPO settings, action scale, observation form and sizes above.

## Open for the PI

- **Feasibility of A5** on the rendered twin (about 490 h per seed here): rescale the ledger, lower spp,
  or train PPO on a cheaper observation path.
- **Reward terms and weights** (item 6) and whether an arrival bonus belongs; the protective term under the
  placeholder 3 m field fires in most steps of the small rooms.
- **Observation**: the quality pass made the docs/05 6.6 luminance form (`lum`) the default and the VPN
  currents a control; register before any H4 training. Whether the PPO arm holds one period like the core
  (as now) or may read the current frame with that difference declared as latency.
- **Matched size**: the nearest-count rule with the log-SD counted (2,765, against 2,763 for IL-GRU), or
  without it.
- **The 8 GB GPU cap** against 16 rendered environments (the renderer alone is close to it).
- Whether the preflight directory `data/derived/ppo_gru/20261010T064800Z/` and its scratch figures and movie
  (`data/figures/E7_rl/20261010T064800Z/`, `data/animations/E7-rl/20261010T064800Z/`) may be removed.

## Quality pass (sprint 12)

Review findings applied: the one-period hold of the actor's observation (item 4; test
`test_hold_returns_the_previous_rows_and_resets_to_zero` and the hold check in
`test_batched_eyes_match_the_closed_loop_front_end`); one size rule and one observation in `baselines/common`
(items 4, 5); the reward's use of true clearances stated (item 6); `law_of` moved to `flybrain.readout.goal`;
`draw_room` to `flybrain.viz.figures`; markers on every learning-curve series (one-update runs showed empty
panels); the `# fmt: skip` markers removed and the files formatted. **The smoke started at 08:52 ran the
code before these changes** (fresh frame, VPN currents projected to 64, 10 units, 2,484 parameters): its
numbers are the old controller's; no rerun was made. Its config now needs `sensor:` (added: `lum`).

## Review fixes after the quality pass (sprint 12)

- **Progress in the stored smoke's evaluation is invalid.** In `rl_env.TwinEnv.step`, `info["progress"]`,
  `info["sat"]` and `info["applied"]` were the same arrays as the environment's state, so the reset of an
  environment that had just ended (`self.s[done] = ...`, `_start`) overwrote them before `train.py` read
  them. The smoke `data/derived/ppo_gru/20261010T065251Z/` therefore records `progress_m` 0.0 for every
  episode in `eval.json` (including those that arrived) and `eval_progress_median_m` 0.0 for both
  controllers in `result.json`, and the recorder rows at an episode's last step hold zero saturated and
  applied commands; the learning-curve figure plots the zeros. Do not quote these numbers. Fixed by copying
  the three arrays (and `self.s`) in `step`; the run directory is left in place, not re-evaluated (no Isaac
  run was made with the fix). The training reward and the other evaluation fields were not affected.
- Config keys and options no registered path uses, kept and recorded: `engine` and `dt` in
  `experiments/E7_rl/ppo_smoke.yaml` (required by `RunConfig`, which `load_config` subclasses; unused by
  PPO); `train.py --env_steps/--eval_steps` (preflight only); `dagger.py --seconds` and its pass-through of
  remaining options to the closed loop's parser (unused by the registered command). `log.TERMS` repeats the
  reward keys of `rl_env.reward`, and the scene build and substep loop are repeated from
  `t1_batch`/`closed_loop` (item 2): recorded debt.
- The bundle law has one loader, `flybrain.readout.goal.law_of` (checked against bundle.yaml), now also
  used by `sim/tasks/controller.Bundle` and `scripts/run_h4_design.py`.
