# WP3 record: the first open-loop pilot (E3 shape on one twin episode)

Status: recorded 2026-10-08 (sprint 6, task 3). **A smoke of the E3 shape, not a result**: one 60 s
episode, two pilot instances per rung, stand-in operating point, no ego-motion correction. Authorities:
docs/04 E3 and section 1 (I, e_perp, rank test), docs/05 sections 2.3 to 2.8, 5 and 6, docs/06 sections
2.1, 3.1 (mode 1) and 6. Open items for the PI at the end.

## What exists

| Path | Content |
|---|---|
| `flybrain/openloop/cache.py` | front-end cache: `luminance` (sRGB to linear, Rec. 709 weights), `adapt` (docs/05 2.4: covered columns over their frame mean low-passed at 1 s, times grey 0.5), `episode_files` (hashes checked against the episode manifest), `sample_episode`, `build` (sampler W of the condition, flyvis, I_k / g_fe), `write` / `read` (.npy files, manifest with every file hash, atomic) |
| `flybrain/openloop/states.py` | `held` (frame k - 1's currents through frame k, grey before), `filter_frame` (the features.py filter advanced one 20 ms frame from the spike events, sampled at the frame end), `run_frames` (conditions as the batch of one engine; currents through the 5 ms synaptic filter into the VPNs; DN features and spike counts) |
| `scripts/run_openloop_pilot.py` | the pilot: teacher labels, cache, g_fe, states, RO-lin, N6, ESN, NG-RC, rank test, figures, MLflow "E3-pilot" |
| `experiments/E3_openloop/pilot.yaml` | the run config (instances, conditions, stand-ins) |
| `tests/unit/test_openloop.py` | 6 tests: luminance endpoints and weights; adaptation to grey and its 1 s low-pass; the per-frame filter equals `features.filter_rates` at the frame ends; the one-frame hold; cache round trip and a tampered file refused; conditions on one engine share state and background events (identical currents give identical features, others differ) |

## Chain (what the run did)

1. **Labels.** `flybrain.teacher.labels.label` on episode 20261008T154509Z with `people_pose` passed as the
   teacher's `people` key (the name mismatch the twin and teacher reports flagged; neither module is
   edited), the room's walls as floor plan, the episode's carrot stream, goal = last route waypoint,
   seeds 0 (labels) and 1 (noise ceiling). Written to the pilot's directory, not to
   data/derived/teacher_labels/ (the teacher's writer has no alias).
2. **Front-end cache** per condition: nominal (map W) and T4.1 (the frozen map's W with C01 lost,
   docs/05 2.8): the four 240 x 150 RGB streams -> luminance -> W -> adaptation -> flyvis member
   flow/0000/000 (both eyes, 20 ms native step = the twin's control period) -> I_k / g_fe
   (`VpnCurrentOperator`, POOLED rows). fp16 `columns` (3000, 2, 721), `activity` (3000, 2, 65, 721),
   `currents` (3000, 8726), fp32 `grey_current`; 595 MB per condition, i.e. 36 GB per stream hour at
   50 Hz (docs/04 3.5 assumes 67 GB at 100 Hz). Under
   `data/derived/frontend_cache/68d9cf1e77830221/20261008T154509Z/{nominal,T4.1}/`.
3. **g_fe** (docs/05 2.5) with every central-to-VPN edge cut (VPN-VPN edges kept), at the operating point,
   on the nominal episode currents, 16-point log grid, nearest in log to the 30 Hz stand-in: **g_fe = 0.05**
   (24.2 Hz; 0.02 gives 9.6 Hz, 0.1 gives 43.7 Hz; 2.0 Hz as g_fe -> 0, the drive alone).
4. **States.** male-cns core (70,722 neurons, weights `all`, no threshold), torch CSR on CPU, dt 1 ms,
   s = 1, Poisson background 2 Hz into every core neuron at gain 0.06875 mV (the regime grid's best
   point), 300 ms warm-up on the grey currents, then 3,000 frames of 20 steps. The two conditions run as
   one batch from the same initial state with the same background events; every instance gets the same
   seed (common random numbers). DN pool 1,316 neurons, filtered with tau_r = 50 ms, sampled at frame
   ends: (2, 3000, 1316) per instance in `states/<name>.npz`. Instances (ladder/0.3, ties_fixed): the
   identity (connectome), N5 seeds 0 and 1, N1 seeds 0 and 1, N3c seeds 0 and 1.
5. **Readout.** Ten 6 s segments stand in for scene blocks (one episode is one block); g_hat cross-fitted
   over them (`fit_g_hat`), e_perp = e - g_hat out of fold; RO-lin by `ridge.nested_cv` (5 outer, 4 inner
   folds, 17 lambdas) on each instance's features, refit per condition; label lag 0.
6. **References** on the same cache: N6 (held currents filtered with tau_r at the frame step, projected by
   `flybrain.ladder.n6.projection` to 1,316), ESN and NG-RC (`baselines/`, on the full filtered vector).
7. **Rank test** per rung and condition with `analysis.rank_test` (K = 2: descriptive only; the minimum p
   is 1/3).

## Run

`e3-openloop-pilot-c72bfc882fb4fcfb`: `data/derived/openloop_pilot/c72bfc882fb4fcfb/` (manifest, run card,
labels, states, results.yaml); MLflow "E3-pilot" run `969a06196194458283b1da3e2d764cc5`; figures
`data/figures/E3_pilot/e3-openloop-pilot-c72bfc882fb4fcfb/` (information_retained, prediction; light and
dark). `polite_run -c 8 -m 48G -t openloop-pilot`, CPU only, exit 0, 60.5 min wall. The information
figure was redrawn afterwards from results.yaml (NG-RC's values were off the axis; now drawn on a floor
with their values) and re-logged to the same run; the script's code hash in the run manifest predates
that figure-only change.

A smoke on a 150-step scratch copy of the episode ran first (two MLflow runs, soft-deleted and tagged
superseded; outputs deleted).

### Teacher labels on this episode

e is nonzero on every step (the people and clutter sit close to the scripted path; 2,830 of 3,000 steps
within 1.5 m of a clutter hit or a person's surface). Var(e) / Var(y) 0.82 (v_x) and 0.44 (omega);
Var(e_perp) / Var(y) within 1.5 m 1.09 and 0.76 (the docs/04 E3 rule asks at least 0.2). R² of e on f_c
(out of fold) -0.36 and -0.80. **Noise ceiling (e, seed 0 against seed 1): 0.994 for v_x but -0.75 for
omega**: the teacher's omega differs between MPPI seeds (y correlation 0.66), so half of the target is
seed noise at this setting.

### Information retained I (unclipped R², mean over v_x and omega)

| Substrate | nominal | T4.1 (refit) |
|---|---|---|
| connectome | -0.126 | -0.119 |
| N5 seed 0 / 1 | -0.104 / -0.091 | -0.109 / -0.105 |
| N1 seed 0 / 1 | -0.112 / -0.109 | -0.161 / -0.105 |
| N3c seed 0 / 1 | -0.127 / -0.107 | -0.127 / -0.108 |
| N6 | 0.062 | -0.148 |
| ESN | 0.026 | -0.091 |
| NG-RC | -8.9e5 | -3.8e6 |

Every core instance predicts e_perp worse than its mean on held-out segments; nothing here separates the connectome from its rungs. Rank test (descriptive, K = 2): connectome
p = 1.0 against N5 and N1 nominal (it is below both), 0.67 elsewhere; z from two values is not
interpretable. NG-RC diverges: with 8,384 quadratic features from 2,400 training samples its held-out
predictions explode (a property of the module on this little data, not investigated further; outside
this task's area). T4.1 changes little: the C01-lost W leaves 14 more columns per eye grey (647 of 721
covered against 661) and moves the currents by 2% on average.

Core rates (nominal; T4.1 within 0.5%): connectome 7.1 Hz mean, VPNs 19.2 Hz, DN pool 9.7 Hz, 1.7% of
neurons above 100 Hz, 98% of DNs at 1 Hz or more; N5 5.5 to 5.6 Hz (DN 7.4 to 7.8); N1 6.1 to 6.3 Hz
(DN 8.2 to 8.7); N3c 7.1 to 7.2 Hz (DN 11.0 to 11.3). The front end at g_fe 0.05 lifts the core well
above the 2 Hz background point the regime check passed at.

### Wall time per stage against the docs/04 3.1 ledger

| Stage | Wall | Per unit | Ledger |
|---|---|---|---|
| labels, 2 seeds (numpy MPPI) | 44 s | 0.36 s per robot s per seed | none |
| front-end cache, per condition | 30 s (build 24 s) | 0.41 CPU-s per robot s | A2: 0.025 GPU-s per robot s for simulator and front end together; the twin itself ran at 14.4 s per robot s (wp2-twin-people.md) |
| g_fe grid (16 points, VPNs only) | 221 s | | |
| core states, per instance (2 conditions) | 157 to 219 s | 1.17 (N5) to 1.67 (connectome) CPU-s per model s per stream | A1: 0.1 GPU-s per model s per stream, so 12 to 17 times A1 on 8 CPU cores |
| RO-lin, 7 instances x 2 conditions | 34 s | | |
| N6 / ESN / NG-RC | 5 s / 77 s / 1,892 s | | |

The core rows are CPU against a GPU assumption; the sprint 5 GPU qRTF (0.35 to 0.40 at batch 1) is the
relevant comparison for A1. NG-RC's nested CV dominates the run (eigendecompositions of 8,384-wide
Gram matrices).

## Review fixes and re-run (sprint 6 quality pass)

Changes (the first run above predates them):

1. **Teacher** at K = 1,024 samples (wp3-teacher-notes.md item 11) with the noise-ceiling bar: the pilot
   stops after the labels unless the R² of e across seeds 0 and 1 is >= 0.9 for both outputs.
2. **g_hat rule** [design, declared for the D2 pilot]: g_hat's out-of-fold R² on e is reported per
   output beside I (results.yaml `teacher.r2_e_on_f_c`, `teacher.g_hat_used`, MLflow `g_hat_r2.*`, the
   figure subtitle); where it is <= 0, g_hat = 0 for that output (e_perp = e). Reason: with ten
   contiguous 6 s segments as blocks, the scikit-learn-default boosted trees extrapolate f_c across
   segments; in the first run they added variance instead of removing goal dependence (R² -0.36 and
   -0.80; Var(e_perp)/Var(y) near clutter 1.09 and 0.76 against Var(e)/Var(y) 0.82 and 0.44). The
   rule lives in the pilot script, not in `flybrain.readout.goal`: a D2 pilot must state its own.
3. **NG-RC** bounded (whitened scores clipped to +/- 5, features standardised on the training fold) and
   the ESN and NG-RC inner tuning fully nested (wp3-baselines.md, review fixes).
4. **g_fe** calibrated on the VPN-to-VPN weights of the first configured instance; every instance's
   VPN-to-VPN block is checked equal to it (edges onto VPNs are fixed interface). No function looks up
   the identity rung any more (docs/06 principle 6).
5. **No sim/ imports**: floor plan, scanner origins and goal come from the episode (`labels.scene`);
   the teacher reads `people_pose` (the alias wrapper is gone). This needs the scene streams, so the
   episode was re-recorded (20261008T180823Z, wp2-twin-people.md; identical to 20261008T154509Z except 19
   lidar ranges) and its front-end cache rebuilt.
6. Figures moved to `flybrain/openloop/figures.py`; HM-c stages from `flybrain/readout/hmc.py`.

Re-run: see "Re-run results" below.

## Choices made here (design, for review)

1. Luminance: sRGB decoding and Rec. 709 weights stand in for the Rh1 weighting [verify]; adaptation
   divides covered columns by their joint frame mean (both eyes) low-passed at tau_ad = 1 s, initialised
   at frame 0, target the flyvis grey 0.5. Because the mean is over all covered columns, a lost camera
   also shifts the other columns slightly.
2. g_fe calibrated on the episode, not on the D1 stimuli (docs/05 2.5), because the D1 stimulus chain
   is not set up for the Poisson drive; the 30 Hz target remains the unregistered stand-in.
3. Currents held one frame late (as in the D1 chain); features sampled at frame ends; label lag 0.
4. Conditions share the engine's initial state and background events (copying trial 0's state).
5. Scene blocks = ten 6 s segments of one episode, for g_hat and for the readout folds.
6. N6 filter: unit-gain first order at the 20 ms frame step (exact for frame-held currents up to the
   held-sample alignment).
7. No ego-motion re-render exists, so I is uncorrected (docs/04 1.9 item 7c).

## Stand-ins used (open PI decisions, not pre-empted)

Poisson background at the grid corner (regime drive and band open); g_fe target 30 Hz; s = 1; tie rule
ties_fixed; N3c as the type-level rung (change share 0.82, fails its own 90% check); units off; no
synapse threshold; histamine excitatory; DN-projecting rule unchanged; all-visible body masks and zero
arm pose (the twin's placeholders).

## Open for the PI

- The teacher's solver setting and noise-ceiling bar (now K = 1,024 and R² >= 0.9; omega was mostly
  MPPI noise at K = 256).
- One scripted episode cannot give scene blocks; D2 needs teacher-driven episodes (and the ego-motion
  re-render) before I means anything.
- NG-RC on few samples: whether the module gets a stronger lambda grid or fewer features.
- g_fe on D1 stimuli or on task data, and its target; the core runs far above the background point once
  the front end drives it.
- The g_hat rule (review fix 2): g_hat = 0 for an output where its out-of-fold R² is <= 0, or a
  regularised fit (min_samples_leaf, fewer iterations) chosen by the same block folds.

## Re-run results (review fixes)

`e3-openloop-pilot-fcc45f8d1ec152b8`: `data/derived/openloop_pilot/fcc45f8d1ec152b8/`; MLflow "E3-pilot" run
`f3ebe558bd5043609bfe30c963b0b355`; figures `data/figures/E3_pilot/e3-openloop-pilot-fcc45f8d1ec152b8/`;
front-end caches `data/derived/frontend_cache/68d9cf1e77830221/20261008T180823Z/{nominal,T4.1}/`.
`polite_run -c 8 -m 48G -t openloop-pilot`, CPU only, exit 0, 59 min (NG-RC 36 min of it). Same config
as before except the episode (20261008T180823Z). g_fe 0.05 again (24.2 Hz); core and DN rates equal to
the first run to the printed digits.

Teacher: noise ceiling R² of e **0.997 (v_x), 0.993 (omega)** (bar 0.9: passes). g_hat out-of-fold R² on
e **-0.50 and -0.82**, so by the rule g_hat = 0 for both outputs and e_perp = e. Var(e)/Var(y) 0.82 and
0.45; Var(e_perp)/Var(y) within 1.5 m 0.89 and 0.45 (the docs/04 E3 rule asks at least 0.2); 2,830 of
3,000 steps within 1.5 m.

| Substrate | nominal | T4.1 (refit) |
|---|---|---|
| connectome | -0.113 | -0.112 |
| N5 a9f549 / 695045 | -0.089 / -0.082 | -0.093 / -0.095 |
| N1 8b236d / af82dc | -0.106 / -0.113 | -0.129 / -0.113 |
| N3c 8a1dad / 6b2b2c | -0.102 / -0.083 | -0.099 / -0.102 |
| N6 | -0.177 | -2.35 |
| ESN | -0.020 | -0.307 |
| NG-RC | -0.232 | -0.325 |

NG-RC is bounded now (-0.23 against -8.9e5). Every I is still negative: e_perp from one scripted
episode cut into ten 6 s segments is not predictable out of segment by any substrate here, and the rank
test (descriptive, K = 2) says nothing (connectome p 1.0 against N5 and N3c, 0.67 and 0.33 against N1).
N6 under T4.1 is driven by one outer fold: R² of v_x on that fold (segments 0 and 5) is -29.6, and the
chosen lambda sits at the grid's top (1e4) in four of five outer folds for both conditions (scratch
check, not registered): the 17-point lambda grid may be too short for N6 here.
