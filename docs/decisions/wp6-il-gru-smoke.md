# WP6 record: IL-GRU by DAgger, a smoke (sprint 12, task 1)

Status: runs done 2026-10-10, all exit 0. **A smoke, not a result**: 16 training episodes, one DAgger round
of 3 episodes (docs/04 asks for three rounds of 20), one seed, the stand-ins below. Authorities: docs/06 2.1
(`baselines/il_gru`), docs/05 6.4 (a residual on u_goal) and 6.6, docs/04 E7 and A5.

## What exists

| Path | What |
|---|---|
| `baselines/il_gru/__init__.py` | GRU policy (torch `nn.GRU` + linear head), inputs (`sectors`, `pool`, `projection`, `features`, `held`), `fit` (tuning on the grid by inner scene-block folds, then all samples), `predict`, `Stepper` (the loop), `save`/`load` (npz, no pickle) |
| `baselines/il_gru/run.py` | round 0 (stored labels) and round 1 (`--dagger <runs>`: offline teacher labels, aggregation, refit); MLflow `E7-il` |
| `sim/tasks/dagger.py` | Isaac Lab: one batch room per run, episodes `il_gru` (u_goal + residual) and `goal` (u_goal alone); imports `sim/tasks/closed_loop.py` for room, build and episode loop |
| `sim/tasks/closed_loop.py` | one change: `run_guarded` under `if __name__ == "__main__"`, so it can be imported (its behaviour as a script is unchanged) |
| `tests/unit/test_il_gru.py` | 5 tests: parameter count and matched size; sectors and pooling; the hold rule; a delayed map learnt and tuned; `Stepper` in the loop equals `predict` after a save/load |
| `experiments/E7_il/il_gru.yaml` | sources and the commands |

## Design (stand-ins where marked)

- **Input** (as the task states; docs/05 6.6 specifies luminance sectors, range, twist and f_c instead,
  see Open). VPN currents I_k / g_fe per frame (8,726), or for -fv the rectified flyvis activity
  max(V, 0) averaged in 64 azimuth sectors (32 per eye, equal counts of valid columns [design]) per cell
  type (4,160). Standardised on the training samples. No carrot, no twist: u_goal carries the goal.
- **Hold rule** as the core: the command at step k reads frame k - 1 (zero, the training mean, at k = 0).
- **Target**: e = y - u_goal, y the seed-0 teacher label, u_goal the linear law of bundle 12939da8; fitted
  in units of its training SD per output.
- **Matched size**: a fixed seeded Gaussian projection to 64 inputs [design, docs/05 6.6], then the hidden
  size whose trainable count (GRU with both bias vectors, 3(h n_in + h² + 2h), plus head 2h + 2) is
  nearest to 2(N_DN + 1) = 2,634: **h = 11, 2,565 parameters** (h = 12 gives 2,834).
- **Standard size**: hidden 128 [stand-in] on the full input: **3,400,962** (VPN) and **1,647,618** (-fv)
  parameters (docs/04 says about one million).
- **Training**: AdamW, full batch (gradient accumulated over chunks of 4 sequences for memory), clip 1,
  seed 0. **Tuning, 16 evaluations**: lr {1e-4, 3e-4, 1e-3, 3e-3} x weight decay {0, 0.1} x steps
  {100, 300}, by the readout's 4 inner scene-block folds; both step counts come from one run per (lr, wd).
  This grid is the second one: a first run on lr {1e-3 ... 3e-2}, steps {100, 400} chose its corner (lowest
  lr, fewest steps) for both VPN policies and was stopped (it also exceeded the GPU cap, 8.7 GB, before
  the accumulation fix); the grid was shifted down after seeing that. The standard sizes still choose the
  corner (lr 1e-4, 100 steps).
- **Validation loss**: mean over samples of the squared error summed over (v_x, omega), each in units of
  e's SD over the 16 nominal blocks (0.078 m/s, 0.565 rad/s); 2.0 is the mean predictor. Round 0: the
  chosen configuration retrained on the 5 outer scene-block folds (chosen on all blocks: optimistic).
  Round 1: the same configuration, no retuning, same fold rule over the 19 blocks.
- **DAgger round**: the vpn-matched policy drives (rooms e00, e01, e02 of batch 20261009T083448Z, 30 s,
  nominal, delay 20 ms); the teacher labels the visited states offline (`run_labels.stored`, seed 0); all
  four policies were refitted on the aggregate, so for the other three it was not on-policy data. After the
  quality pass round 1 refits the driver only (the policy with a DAgger round of its own); the round-1
  columns below are DAgger for vpn-matched only, and the regenerated figure
  `data/figures/E7_il/95578aedac51035f-driver-only/il_gru{,.dark}.{png,svg}` shows that policy alone (from the
  saved results; the original figure is left in place).
  Camera images are not kept (inputs.npz holds currents and pooled activity); no movie.

## Runs

| Step | Output | MLflow (E7-il) | Log |
|---|---|---|---|
| round 0 | `data/derived/il_gru/1d65478f9aead648/` | b40f330542c24fb2b5cc3dcfef11407d | `~/data/flybrain/logs/il-gru-r0b.log`, 5 min, GPU peak 3,160 MiB |
| DAgger | `data/derived/closed_loop/20261010T070029Z` (e00), `20261010T071438Z` (e01), `20261010T071708Z` (e02) | | `dagger.log`, 31 min, own peak 6,554 MiB (closed_loop check), 6,632 MiB (2 s sampling) |
| round 1 | `data/derived/il_gru/95578aedac51035f/`, figure `data/figures/E7_il/95578aedac51035f/il_gru{,.dark}.{png,svg}` | 1abf3809d2844677bd61d5b085e1ac58 | `il-gru-r1.log`, 2.5 min, GPU peak 3,318 MiB |

Stopped first attempt `il-gru-r0` (old grid) wrote nothing under data/. Teacher labels:
`data/derived/teacher_labels/{33fdba5b223d0929, 58e6c2d0d1945f60, 30a672e56ed20ea4}`. The loop's u_goal
equals the law on the labels' f_c to 1.1e-15.

## Validation loss (R² v_x / omega)

| Policy | Params | Config (lr, wd, steps) | Nominal, round 0 | Nominal, round 1 | DAgger states, round-0 policy | DAgger blocks, round 1 (OOF) |
|---|---|---|---|---|---|---|
| vpn-matched | 2,565 | 3e-4, 0.1, 300 | 1.658 (0.047 / 0.294) | 1.666 (0.045 / 0.289) | 1.510 (0.118 / 0.258) | 1.627 (0.096 / 0.160) |
| vpn-standard (round 1 not DAgger) | 3,400,962 | 1e-4, 0, 100 | 1.808 (-0.016 / 0.208) | 1.790 (-0.003 / 0.213) | 1.834 (-0.080 / 0.106) | 1.953 (-0.270 / 0.152) |
| fv-matched (round 1 not DAgger) | 2,565 | 1e-3, 0.1, 100 | 1.801 (0.017 / 0.182) | 1.794 (0.017 / 0.190) | 1.790 (-0.040 / 0.116) | 1.863 (-0.086 / 0.082) |
| fv-standard (round 1 not DAgger) | 1,647,618 | 1e-4, 0.1, 100 | 1.773 (0.025 / 0.202) | 1.738 (0.047 / 0.215) | 1.607 (0.120 / 0.159) | 1.675 (0.076 / 0.130) |

3,236 DAgger samples against 24,000 nominal. The two DAgger columns are not like for like: the round-0
policy saw all 16 nominal blocks, each round-1 out-of-fold model about 13 of them plus 2 DAgger blocks. As a
smoke: every GRU predicts some of e on omega out of fold (R² 0.18 to 0.29), where RO-lin on DN states had
I < 0; matched beats standard size on VPN currents; one round of 3 episodes moves nothing beyond noise.

## Closed-loop episodes (flybrain.metrics.navigation; placeholder fields)

| Room | Arm | Steps | Progress / route (m) | Path (m) | pSPL | pSPL to failure | First failure (s) | Collisions | Min clearance static / people (m) | Share v_x / omega |
|---|---|---|---|---|---|---|---|---|---|---|
| e00 | il_gru | 1,500 | 4.86 / 7.34 | 6.28 | 0.512 | 0.196 | 4.36 | 0 | 0.636 / 0.033 | 0.106 / 0.468 |
| e00 | goal | 1,500 | 5.00 / 7.34 | 6.38 | 0.533 | 0.603 | 12.56 | 0 | 0.626 / 0.449 | 0 / 0 |
| e01 | il_gru | 236 | 1.64 / 6.75 | 1.42 | 0.243 | 0 | 0.0 | 1 (people) | 0.636 / 0.000 | 0.103 / 0.615 |
| e01 | goal | 227 | 1.73 / 6.75 | 1.53 | 0.257 | 0 | 0.0 | 1 (people) | 0.636 / 0.000 | 0 / 0 |
| e02 | il_gru | 1,500 | 4.72 / 7.32 | 6.13 | 0.498 | 0 | 0.0 | 0 | 0.636 / 0.796 | 0.069 / 0.377 |
| e02 | goal | 1,500 | 4.98 / 7.32 | 6.37 | 0.531 | 0 | 0.0 | 0 | 0.227 / 0.741 | 0 / 0 |

The e00 goal episode reproduces the sprint 10 goal arm in the same room (progress 4.99 m, path 6.38 m,
clearances 0.626 / 0.449, first protective 12.56 s). The policy's residual is a large share of omega
(0.38 to 0.62) and lowers pSPL slightly in every room; it does not avoid the walker that ends e01 for both
arms, and passes a walker at 0.033 m in e00. Failure at 0.0 s: the placeholder protective field is hit at
the start. One episode each: nothing here compares controllers.

## Stand-ins in force (open PI decisions, not pre-empted)

Poisson background 2 Hz at 0.06875 mV, band 0.5 to 5 Hz, g_fe 0.05 (30 Hz), ties_fixed, no synapse
threshold, histamine excitatory, s = 1, units off, N3c type-level rung, teacher at 1,024 samples with the
0.9 bar, g_hat zeroed, HM-c saturation with kappa_c 0.25 m, the docs/05 linear law as u_goal (lambda 1e-4),
command delay 20 ms, all-visible body masks, zero arm pose, placeholder fields (failure time only), walking
speeds 0.8 to 1.5 m/s, 64 spp, GPU engine step, the 16-room batch 20261009T083448Z with its caches and
stored labels as training material, bundle 12939da8702f1ac1; and here the IL-GRU input, sizes, sectors,
projection, grid and loss.

## Open for the PI

- **IL-GRU input**: the quality pass built the docs/05 6.6 observation as the primary input (below); the
  runs above used the VPN currents without twist or f_c. Register the choice before any H4 training.
- **Standard size**: hidden 128 gives 3.4 M (VPN) or 1.6 M (-fv) parameters against docs/04's "about one
  million", and both choose the grid's corner (lowest lr, fewest steps): the grid, early stopping or a
  smaller standard size.
- **Sectors** (equal-count azimuth bins per eye) and the pooled quantity (max(V, 0) per type) for -fv.
- **The tuning grid** (shifted once after a first look, recorded above) and the loss units.
- **DAgger schedule**: docs/04 three rounds of 20 episodes per instance; whether each GRU drives its own
  rounds (here only vpn-matched drove), mixing, and whether the configuration is retuned after aggregation.
- **closed_loop.py** now has a `__main__` guard so dagger.py can import it (outside this task's area).
- Data left in place (nothing deleted): the three DAgger run directories (150 MB in all), both il_gru
  outputs (23 MB each).

## Quality pass (sprint 12)

Review findings applied, code only; **no IL-GRU training was rerun** (the observation is to be registered
first), so the runs and numbers above are of the earlier input form and remain as they are.

- **Observation** (`baselines/common`: `sensor`, `observation`, `sectors`, `pool`, `projection`), one
  function for IL-GRU, the DAgger loop and PPO-GRU's environment: a sensor, then f_c and the measured twist
  (the twist the controller has when the frame is read, i.e. the previous period's `twist_fk`; zero at
  k = 0). Sensors: `lum`, the docs/05 6.6 GRU arm (normalised column luminance = the adapted columns; 64
  sector means at matched size, all 1,442 columns at standard size); `fv`, max(V, 0) pooled in the same
  sectors (projected to 64 at matched size); `vpn`, the VPN currents (an extra control, projected at matched
  size). Hold rule unchanged: the command at step k reads the row of frame k - 1. `run.py` now trains six
  policies (`lum`, `fv`, `vpn` at both sizes); checked on the stored material (CPU): 24,000 rows each, 70
  (lum-matched), 1,448 (lum-standard), 4,166 (fv) and 8,732 (vpn) columns.
- **Sizes**: one rule, `baselines/common.gru_hidden`, for IL-GRU, PPO-GRU and the H4 table: nearest to
  2(N_DN + 1) at matched size (70 inputs: 11 units, 2,763; PPO with its log-SD 2,765) and to one million
  at standard size [stand-in] (replacing the 128-unit stand-in). Since the sprint 12 review the entry point
  is `baselines/common.gru_size` (input width, hidden units, trainable parameters), which calls
  `gru_hidden`; the numbers above are unchanged.
- **DAgger loop** (`sim/tasks/dagger.py`): the policy's sensor kind and size are stored in its npz; the loop
  records the rows it read (`inputs.npz`: `obs`); `closed_loop.episode` passes the measured twist to the
  controller's `step` (the core ignores it). The three DAgger runs above hold the old `inputs.npz` form and
  cannot feed the new round 1; a new round needs a new round 0 and new twin runs. Nor do the stored
  policies load: both IL-GRU directories, `data/derived/il_gru/1d65478f9aead648` (round 0) and
  `95578aedac51035f` (round 1), are of the pre-quality-pass form (their `policy_*.npz` hold no `kind` or
  `size`), so `il_gru.load` raises `KeyError: 'kind'` on them and the `dagger.py --policy` command of
  `experiments/E7_il/il_gru.yaml` cannot run on either. With the current code round 0 would be written to
  `8ea43b1b1543a181` (not on disk); a new round 0, then new twin runs, once the observation is registered.
  Both directories are left in place.
- Round 1 refits the driver only (above). `pilot_data` moved to `flybrain.teacher.run_labels.pilot`,
  `draw_room` to `flybrain.viz.figures`, `law_of` to `flybrain.readout.goal`; the stand-in list is
  `baselines/common.STAND_INS`.
