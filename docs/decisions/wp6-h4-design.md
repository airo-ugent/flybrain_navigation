# WP6 record: IL-N5 and IL-N6 in open-loop form, the H4 design and the power simulation (sprint 12, task 4)

Status: done 2026-10-10. **A smoke, not a result**: the IL arms are the teacher round of the DAgger
schedule on stored pilot material (no closed-loop round), and the power numbers come from illustrative
variance components read off the sprint 10 closed-loop smoke (two rooms, one episode per arm and
condition). Authorities: docs/04 E7 (H4 design, statistic, power), 1.4 (DAgger schedule), 1.6 (N6, IL-N5,
IL-N6, learned baselines), 3 (ledgers A5, robot hours); docs/05 6.4 and 6.6; docs/06 2.1 and section 6.

## What exists

| Path | What |
|---|---|
| `baselines/il_core/__init__.py` | `dagger` (one fit per round on the aggregate of that and all earlier rounds), `median_instance` (lower median by score), `ROUNDS`, `EPISODES_PER_ROUND` (3 and 20, docs/04 1.4) |
| `analysis/h4_design.py` | `arms` (the design table, sized by `baselines/common.gru_size`, the shared GRU size rule: input width, hidden units, trainable parameters), `williams` (Latin square), `courses`, `schedule` (run order per course), `totals` |
| `analysis/power.py` | `simulate` (contrast estimate and SE per simulated data set), `mdc` (minimum detectable contrast by simulation, registered seed), `mdc_exact` (the noncentral-t answer the simulation must reproduce) |
| `scripts/run_h4_design.py` | the run: IL-N5 and IL-N6, design table, schedule, power study, figures, MLflow E7-il; refuses to rewrite an existing output directory |
| `tests/unit/test_h4.py` | 11 tests, about 2 s |

## IL-N5 and IL-N6 (open-loop form)

Every learned policy is a residual on u_goal (docs/05 6.4), so the label is **y - u_goal with u_goal the
linear law of the closed-loop bundle 12939da8702f1ac1** (law.npz read from the bundle, lambda 1e-4), as in
the bundle's own readouts. x is the stored nominal DN-pool features of the median N5 instance (IL-N5) or
the N6 vector (IL-N6): the cached nominal VPN currents of each block, held as in the pilot
(`states.held`), filtered by tau_r (`n6_vector` of the pilot script), times `flybrain.ladder.n6.projection`
(seed 0) to N_DN = 1,316. Material: the 16 nominal scene blocks of the sprint 8 GPU pilot
5a875502d72c72ad (24,000 samples, label lag 0, teacher seed 0). The schedule's teacher round is the only
round in open-loop form; rounds 1 to 3 (20 learner rollouts each, teacher-labelled, aggregated) need the
twin's rollouts, which are the IL-GRU task's machinery. `dagger([teacher_round])` gives the round-0 readout
saved for that.

**Median N5** [design]: the pilot has two N5 instances, so the lower median by the pilot's nominal I:
N5-695045 (-0.070) against N5-a9f549 (-0.060). docs/06 puts the registered choice in
`select_robot_null.py` (Amendment 1); this is a stand-in.

**Check**: each arm is also scored on the pilot's target e (g_hat zeroed) and must reproduce the pilot's I;
it does to 2e-16 (IL-N5 -0.06985) and 8e-16 (IL-N6 0.11984).

| Arm | Substrate | I on y - u_goal (v_x, omega) | outer lambdas | I on e (pilot) | round-0 lambda, ‖W‖ (v_x, omega), b |
|---|---|---|---|---|---|
| IL-N5 | N5-695045 | **-0.024** (-0.058, 0.010) | 1e4 in all five folds | -0.0699 (-0.0699) | 1e4; 0.027, 0.206; (-0.012, 0.074) |
| IL-N6 | N6 | **0.167** (0.059, 0.274) | 31.6, 1e4, 1e4, 3162, 1e4 | 0.1198 (0.1198) | 3162; 0.020, 0.160; (-0.012, 0.074) |

As in the pilot, the core readout is at the top of the lambda grid and below zero out of fold; N6 alone
carries information, more on y - u_goal than on e (its omega part 0.27). Scripted-route material at the
stand-in operating point: says nothing about H4.

## The H4 design table (design.yaml, schedule.csv)

| Arm | Learner | Architecture | Trainable parameters | Seeds trained / run | Where |
|---|---|---|---|---|---|
| core-IL | DAgger | frozen core, linear readout | 2,634 = 2(N_DN + 1) | 5 / 3 | robot and twins |
| core-RL | PPO | frozen core, linear readout | 2,634 | 5 / 3 | robot and twins |
| GRU-IL | DAgger | GRU, 11 units | 2,763 | 5 / 3 | robot and twins |
| GRU-RL | PPO | GRU, 11 units | 2,765 (log-SD counted) | 5 / 3 | robot and twins |
| IL-N5 | DAgger | median N5 instance, linear readout | 2,634 | 5 / 3 | robot and twins |
| IL-N6 | DAgger | no core, linear readout | 2,634 | 5 / 3 | robot and twins |
| PPO-GRU-std | PPO | GRU, 202 units | 1,001,520 | 5 / 1 | robot reference |
| IL-GRU-fv, PPO-GRU-fv | DAgger, PPO | GRU, 11 units, pooled flyvis sectors | 2,763 / 2,765 | 5 / 3 | twins only |

Courses: ten per seed, A1 to A5 in environment A and B1 to B5 in B, one repetition, one twin episode per
course and policy run (the twin injects the arm's measured latency). Totals: **190 real trials** (six arms x
three seeds x ten courses plus ten reference trials, the docs/04 robot ledger's count), 250 twin episodes,
45 trained policies. Run order: course i takes row i of a Williams square over the 19 robot policies,
labels shuffled by the registered seed 0. Ten courses cannot balance 19 policies: the rows run are a seeded
subset of the 38-row square, every policy once per course and at most once per position, but each position
holds 10 of the 19 policies and first-order carryover counts range 0 to 2 (tested on the rows run).
Figure `schedule`.

Design choices [design]: matched GRU = the hidden size whose one-layer GRU (torch's two bias vectors per
gate) and linear head come closest to 2,634 parameters, with RE0 inputs 64 luminance sectors + measured twist
(v_x, v_y, omega) + f_c = 70 (11 units: 2,763; 10 units: 2,482; docs/04 says "about ten units"); standard
size the hidden size closest to one million with every column (1,448 inputs). The IL-GRU module of task 1 then read 64 projected inputs (2,565
parameters, standard size 128 units); the quality pass below replaced both with one rule. Seeds to the robot: 0, 1, 2.

## Power simulation

Model (docs/04 E7): per-trial pSPL = arm x domain mean + course (within environment, the same course in
twin and real) + seed (nested in arm) + seed x domain + trial noise; each of 3 seeds per arm once on each
of 10 courses per domain. The contrast delta(GRU) - delta(core) is tested one-sided at alpha 0.05 by the
balanced design's seed stratum: per seed the drop d = mean over courses of (twin - real), the two arms'
mean d compared by t with 2(n_seeds - 1) = 4 df. Course and seed intercepts cancel in d. For this balanced
design it is the mixed model's test when the seed-by-domain estimate is positive (no mixed-model fitting
library is a dependency; statsmodels is not installed). Data are drawn once at contrast zero; a contrast c
shifts every estimate by c, so simulation i rejects exactly when c > t_crit se_i - est_i and the MDC is the
80th percentile of that threshold (common random numbers; 20,000 simulations, seed 0).

Tests with known answers: the simulated MDC equals the noncentral-t MDC within 3% on three settings; course
and seed intercepts leave the MDC unchanged (to 1e-9); four times every variance doubles it; at the exact
MDC the simulated power is 0.80 (+-0.01) and the size under the null 0.05 (+-0.005).

**Illustrative components** (labelled so in results.yaml and the figure; method of moments on the 8
readout-arm episodes of `closed_loop_scores/d0803a34ede7f01f`: the two rooms as courses, connectome and N1
as seeds, nominal and T4.1 as repeats): course variance 0.0231, seed variance 0 (negative estimate set to
0), trial variance 0.00028 (residual including the room-by-arm interaction). Seed-by-domain variance =
the seed variance [stand-in], here 0.

| Seed-by-domain SD (pSPL) | MDC at 5 / 10 / 20 / 40 courses per seed (3 seeds) |
|---|---|
| 0 | 0.026 / 0.019 / 0.013 / 0.009 |
| 0.025 | 0.092 / 0.090 / 0.089 / 0.089 |
| 0.05 | 0.178 / 0.177 / 0.177 / 0.176 |

At a seed-by-domain SD of 0 (the first run's stand-in, withdrawn in the quality pass below) the simulated MDC is 0.0187 (noncentral t 0.0186); this rests on a
trial variance from one episode per room and on a seed-by-domain variance of zero. The sensitivity rows are
the point of the figure: once seeds differ in their sim-to-real drop, courses barely help (the term does
not average over courses), and a seed-by-domain SD of about 0.03 pSPL already puts the MDC over 0.1 with
three seeds. Trials "added within the ledger" would then have to be seeds, not courses. Figure `power`.

## Run

`scripts/polite_run.sh -c 6 -m 48G -- uv run --frozen --extra frontend python -I scripts/run_h4_design.py`:
exit 0, 33 s. Output `data/derived/E7_il/71f8f0b40a551b19/` (results.yaml, design.yaml, schedule.csv,
il_n5.npz, il_n6.npz, manifest.yaml with source hashes and git 3625731, dirty), MLflow E7-il run
fe91c16273e74aadb19d710f3244af2c. Figures: `data/figures/E7_il/e7-il-71f8f0b40a551b19-figures-v3/`
(schedule, power; light and dark), also on the MLflow run under `figures-v3`.

Left in place (stale): `data/derived/E7_il/132e562cf8f33897/` and MLflow run
dc456f2f84734004b5365fb94db73a7a (first run, sensitivity lines as shares of the trial variance); the
figure directories `e7-il-132e562cf8f33897`, `e7-il-71f8f0b40a551b19` (gridlines over the schedule,
minor-tick labels) and `e7-il-71f8f0b40a551b19-figures-v2` (legend over the bar), superseded by v3 and not
rewritten.

## Stand-ins in force

Poisson background 2 Hz at gain 0.06875 mV, band 0.5 to 5 Hz, g_fe 0.05 (30 Hz target), ties_fixed, no
synapse threshold, histamine excitatory, s = 1, units off, N3c as the type-level rung, teacher at 1,024
samples with the 0.9 bar, g_hat zeroed where its out-of-fold R² <= 0, HM-c coupling-preserving saturation
with kappa_c 0.25 m, the docs/05 linear law as u_goal (lambda 1e-4), command delay 20 ms, all-visible body
masks, zero arm pose, the placeholder field set, walking speeds 0.8 to 1.5 m/s, 64 spp, the GPU engine step
with rate-level parity, the 16-room batch 20261009T083448Z with its caches and stored labels as training
material, the closed-loop bundle 12939da8702f1ac1 and the sprint 10 runs as the closed-loop reference; and
here: median N5 as the lower median of two, matched GRU inputs 70 (the first run also set the seed-by-domain
variance equal to the seed variance; withdrawn, see the quality pass).

## Open for the PI

- **Seed-by-domain variance** in the power rule: docs/04 names the seed variance of the five simulated
  seeds, but seed intercepts cancel in the drop; what enters is the seed-by-domain term, which no
  simulation measures. Register a prior value (or a ratio to the twin seed variance); it, not the course
  count, decides whether three seeds reach 0.1.
- **The analysis**: the balanced stratum test here, or a fitted mixed model (adds a dependency); the two
  agree for the balanced design unless the seed-by-domain estimate is at zero.
- **Course-by-domain term**: the registered model has none; if twin and real courses differ in difficulty
  differently per course, it does not cancel. Add it, or argue it away.
- **Matched GRU size and inputs**: docs/05 6.6 (luminance sectors, twist, f_c; here 70 inputs, 2,763
  parameters) or the IL-GRU module's 64 projected inputs (2,565); and the standard size (about one million,
  202 units here, or the module's 128-unit stand-in).
- **Median N5 rule** with an even count, and the instance it picks once K grows.
- **Run order**: one Williams square over all 19 robot policies per course, or blocks per arm.
- Whether the stale E7_il directory and the superseded figure directories may be removed.

## Quality pass (sprint 12)

Review findings applied; rerun on CPU, `scripts/run_h4_design.py` with `design_version: 2` in its config
(new output, nothing rewritten): **`data/derived/E7_il/ffaf51829bb8f21b/`**, MLflow E7-il run
2ec04d9e77fb43f2983352cd0b966d41, figures `data/figures/E7_il/e7-il-ffaf51829bb8f21b/` (power, schedule;
light and dark). IL-N5 and IL-N6 reproduce (I on y - u_goal -0.0238 and 0.1668; on e equal to the pilot's).

- **No design point, no bar verdict.** The seed variance estimate from the smoke table is negative,
  clipped to 0, and the old stand-in set the seed-by-domain variance equal to it, so the MDC of 0.019 and
  `exceeds_bar: false` were forced by the stand-in. results.yaml now holds the MDC by seed-by-domain SD and
  courses only (`mdc_by_courses`, `mdc_exact_10_courses`, an `open` note); the figure title carries no MDC.
  The headline is the sensitivity table above: at 10 courses and 3 seeds, MDC 0.019 / 0.090 / 0.176 pSPL at a
  seed-by-domain SD of 0 / 0.025 / 0.05. The superseded results (`71f8f0b40a551b19`, with `mdc_design` and
  `exceeds_bar`) and their figures are left in place.
- **Design table** takes the modules' rule (`baselines/common.gru_size`, which calls `gru_inputs`, `gru_hidden` and `gru_params`; log-SD counted for PPO):
  GRU-IL and IL-GRU-fv 11 units, 2,763; GRU-RL and PPO-GRU-fv 11 units, **2,765**; PPO-GRU-std 202 units,
  1,001,520. Tests tie the table to `il_gru.Net` and `ppo_gru.ActorCritic`. Both modules read the docs/05 6.6 observation (`baselines/common.observation`).
- **Schedule** wording (module, design.yaml `schedule_rule`, figure label) and a test on the ten rows run.
- `n6_vector` moved to `flybrain.readout.features`, `CACHE_ROOT` read from `flybrain.openloop.conditions`
  (the script no longer imports another script); `il_core.fit` is `flybrain.readout.ridge.refit`, also the
  bundle's (`controller.refit`); the stand-in list is `baselines/common.STAND_INS`.
