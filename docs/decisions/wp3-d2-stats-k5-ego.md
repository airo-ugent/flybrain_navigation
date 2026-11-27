# WP3 record: the registered H1 statistic at K = 5 (sprint 20, task 1)

Status: 2026-10-11. The K = 5 pilot with ego streams and N5 is done (GPU 0, exit 0); leak checks (b) and (c),
the teacher items, the pilot statistics and the role-swap sensitivity run are done (CPU, exit 0), and so
is leak check (a) (tmux `grey-k5-ego`, CPU, exit 0 at 06:49; see "Leak check (a)"). **A smoke of the D2 shape on
simulated replay only**, not a result: no real pilot session exists, nothing here is a gate decision or a
registration, and every number sits on the stand-ins below. Authorities: docs/04 1.2 (SESOI, classes,
reliability rule), 1.9 item 7 (leak checks), E3 "Pilot (D2)"; docs/06 section 6 and principle 6. The
method is in the sprint 11 records (wp3-leak-checks.md, wp3-d2-stats.md, wp3-sensitivity-run.md) and the
K = 5 fallbacks in wp3-d2-stats-k5.md; this record holds the rerun on a pilot that has the ego streams and
N5, so the K = 5 statistic is now **I − I_ego** (the registered H1 statistic), not the uncorrected I.

**Stand-ins in force** (open PI decisions, not pre-empted): ties_fixed; no synapse threshold; histamine
excitatory; N3c as the type-level rung (change share 0.82); Poisson background 2 Hz at gain 0.06875 mV; band
0.5 to 5 Hz; g_fe 0.05 from the 30 Hz target (VPN rate 24.3 Hz); s = 1; units off; teacher at 1,024 samples
with the 0.9 bar; g_hat zeroed where its out-of-fold R² is at or below zero (both outputs zeroed); label
lag 0; the GPU engine step with rate-level parity for the pilot states (the T4.4 grey states are mixed:
sprint 11 GPU, sprint 16 CPU and new CPU states); the 16-room batch 20261009T083448Z with its ego renders
20261009T131417Z as the pilot material; the pilot `openloop_pilot/96de8aa9cbfbd787` as the pilot results;
Delta 0.01 in leak check (b) from the config; the closed-loop noise from the sprint 10 scores
`d0803a34ede7f01f` (2 episodes).

## What changed (configs only; no script, no test)

| Path | Lines | What |
|---|---|---|
| `experiments/E3_openloop/pilot_k5_ego.yaml` (new) | 107 | the sprint 14 pilot's form (`experiments/E3_closedloop/pilot_k5.yaml`) with the 16 ego renders of `blocks.yaml`, conditions nominal and T4.1 on nominal and ego renders (`shifted: []`), the identity first, then seeds 0 to 4 of N5 (`a9f549`, `695045`, `1c555d`, `bc57d5`, `46984d`; ladder/0.3, ties_fixed, male-cns), N1 and N3c (the same ten as `pilot_k5.yaml`); teacher labels reused as there |
| `experiments/E3_openloop/leak_checks_k5_ego_bc.yaml` (new) | 18 | leak checks with `grey_condition: null`: (b), (c) and the teacher items, for the statistics while (a) runs |
| `experiments/E3_openloop/leak_checks_k5_ego.yaml` (new) | 24 | leak checks (a) to (c), T4.4 grey states on the CPU |

**Stored-state reuse rule** (as `scripts/run_openloop_pilot.py` `collect()` applies it): a state file is
reused only when it already exists at `states/<role>/<block>.npz` inside the run's own output directory,
which is keyed by the config and its sources. A new config therefore recomputes everything: no state of
`820e04cfee7f207d` (sprint 14) or `5a875502d72c72ad` (sprint 8) was reused, and all 16 instances were
computed here; only a rerun of the same config (after a crash) resumes. The leak script follows the same
rule for `states_grey/<role>/<block>.npz` in its own output directory (role names carry the instance id,
`<rung>-<id6>`). As in sprint 16, the existing grey states were therefore hard-linked into the new output
directory before the run (no copy, nothing overwritten): the 11 instances of `leak_checks/5a05f071061b7035`
and N5-a9f549, N5-695045 of `leak_checks/d6c34e5e924d6a4e` (208 files); the run read them back in 1 s per
instance. N5 seeds 2 to 4 have no grey states anywhere and are computed on the CPU.

## Runs

From the repository root; CPU runs `scripts/polite_run.sh -c 6 -m 32G -g none -t NAME -- uv run --frozen
--extra frontend python -I ...`, the pilot `-c 6 -m 48G -g 0`.

| Run (tmux) | Command | Output | MLflow | Wall |
|---|---|---|---|---|
| pilot-k5-ego (GPU 0) | `scripts/run_openloop_pilot.py --config experiments/E3_openloop/pilot_k5_ego.yaml` | `openloop_pilot/96de8aa9cbfbd787` | `946956aedaea4d0ea3f7584e97ec85c2` (E3-pilot) | 58 min (04:37:37 to 05:35:58, exit 0) |
| leak-k5-ego-bc | `scripts/run_leak_checks.py --config experiments/E3_openloop/leak_checks_k5_ego_bc.yaml` | `leak_checks/9f63eabd52e243c1` | `8fbb8d3f34154d1e827e7670bb456442` (D2-pilot) | 11 min (exit 0) |
| d2-stats-k5-ego | `scripts/run_d2_pilot_stats.py --pilot 96de8aa9cbfbd787 --leak 9f63eabd52e243c1 --figures E3_d2_stats` | `D2_pilot_stats/92ab88f6a7bfcc2c` | `cf9c4d5c2dba432faf71716aac05ce9e` (D2-pilot) | 2,942 s (exit 0) |
| d2-sens-k5-ego | the same with `--subject N5-bc57d5` | `D2_pilot_stats/180fbdff55cbcab0` | `ae0fc124f40b4ae28b6b8c70be949c1b` (D2-pilot) | 2,951 s (exit 0) |
| grey-k5-ego | `scripts/run_leak_checks.py --config experiments/E3_openloop/leak_checks_k5_ego.yaml` | `leak_checks/0d0047fcf8d5f8b3` | `cd86aa98dd7d47a1b9be5f9d8a01a951` (D2-pilot) | 73 min (05:36:31 to 06:49:32, exit 0; grey states 3,698 s) |

No `--n5-from`: N5 comes from the pilot itself. The tmux name `leak-k5-ego` could not be used for the full
leak run because tmux matches session names by prefix and `leak-k5-ego-bc` was running.

Pilot checks: every block holds the streams nominal, T4.1, ego/nominal, ego/T4.1; g_fe 0.05 (as in
sprints 8 and 14); device parity of the DN pool on block 0 (connectome, GPU against CPU, 4 streams) r
0.99999, 5,164 of 5,164 active DNs within tolerance; GPU peak allocated 6.68 GB (own process, GPU 0 only;
the card's other 75.6 GB belong to another user's service); core 0.080 to 0.090 wall s per model s per
stream (compile included). The statistics recompute every instance's I from the stored states to at most
1.1e-14 of the pilot's; the leak run reproduces the pilot's I − I_ego exactly
(`I_minus_I_ego_max_abs_diff_from_pilot` 0.0).

Figures (light and dark, png and svg; every title carries the smoke status):
`data/figures/E3_pilot/e3-openloop-k5-ego-96de8aa9cbfbd787/` (information_retained, ego_corrected,
prediction), `data/figures/E3_d2_stats/d2-leak-checks-k5-ego-bc-9f63eabd52e243c1/` (leak_b_goal, leak_c_ego),
`d2-leak-checks-k5-ego-0d0047fcf8d5f8b3/` (leak_a_pipeline, leak_b_goal, leak_c_ego),
`d2-pilot-stats-92ab88f6a7bfcc2c/` and `d2-pilot-stats-180fbdff55cbcab0/` (handicap_curves, split_half,
forecast), and `d2-stats-k5-ego-comparison/rung_medians` (the four columns below: rung medians, the
connectome role and Delta per run; drawn here from the four results files by a scratch script, no run of
its own, no manifest).

## Numbers (smoke) in four columns

K = 2: sprint 11 on the sprint 8 pilot (I − I_ego on T4.1). K = 5 uncorrected: sprint 16 on the sprint 14
pilot (uncorrected I, N5 borrowed). K = 5 I − I_ego: this run. Sensitivity: this pilot with N5-bc57d5 as the
subject and the identity in N5 as `N5-abdbef`. The core I and I_ego are each below zero for every instance
(I nominal −0.079 to −0.040, I_ego −0.132 to −0.114); only their difference is positive.

| Quantity | K = 2 (I − I_ego) | K = 5 uncorrected (sprint 16) | K = 5 I − I_ego (this run) | Sensitivity (this run) |
|---|---|---|---|---|
| Connectome I_deg (T4.1); I_nom | 0.047; 0.059 | −0.075; −0.067 | **0.0442; 0.0465, the lowest of all 16** | subject N5-bc57d5 0.0658; 0.0616 |
| Rung medians of I_deg | N5 0.0588, N1 0.0661, N3c 0.0574 | N1 −0.0519, N3c −0.0626; N5 −0.0623 (borrowed, K = 2) | N5 0.0607, N1 0.0662, N3c 0.0578 (pilot's own N5) | N5 0.0587 (identity in N5), N1 0.0662, N3c 0.0578 |
| Instance range I_deg (T4.1) | 0.054 to 0.067 | −0.075 to −0.043 | 0.0537 to 0.0738 | same instances |
| Best rung, gap, Delta | N1, 0.0073, **0.01** (floor) | N1, 0.0104, **0.01** (floor) | N1, 0.0055, **0.01** (floor) | N1, 0.0076, **0.01** (floor) |
| I(N6) on T4.1 (Delta's N6 entry) | 0.1457 | 0.1399 (uncorrected) | 0.1457 | 0.1457 |
| Noise SD, 480 s: N5 / N1 / N3c | 0.00467 / 0.00166 / 0.00465 | not run / 0.00661 / 0.00281 | 0.00679 / 0.00978 / 0.00478 | 0.00532 / 0.00829 / 0.00398 |
| Null SD: N5 / N1 / N3c | 0.00173 / 0.00128 / 0.00405 | not run / 0.00534 / 0.00768 | 0.00541 / 0.00539 / 0.00412 | 0.00896 / 0.00539 / 0.00412 |
| Replay per held-out condition (target noise SD 0.0025) | 1,800 s for all | N1 3,359 s; N3c 1,800 s | **N5 3,543 s (119 blocks); N1 5,400 s (180 blocks), at the 3 x cap; N3c 1,800 s** | N5 2,170 s; N1 5,277 s; N3c 1,800 s |
| Split-half reliability I_deg / I_nom; Deming ratio | 0.21 / 0.77; 1.15 | 0.84 / 0.84; 1.01 | 0.46 / 0.79; **2.11** | 0.66 / 0.82; 1.94 |
| Closed-loop episodes (sprint 10 noise) | 90, at the cap | same input | same input: 90, at the cap | same |
| Target variance (v_x, ω) near obstacles | 0.397, 0.898: passes | same labels | same labels: 0.397, 0.898, passes | same |
| Noise ceiling pooled; lowest episode | 0.983, 0.978; −2.00, 0.77 | same | same | same |
| R² of e on f_c; with the basis | −0.119, −0.118; −0.099, −0.124 | same | same | same |
| Leak (a): connectome; rung medians | −0.123; N5 −0.115, N1 −0.116, N3c −0.123: passes, vacuous | −0.1235; N1 −0.1169, N3c −0.1197 (no N5): passes, vacuous | −0.1235; **N5 −0.1217**, N1 −0.1169, N3c −0.1197; all 16 in −0.1317 to −0.1129: passes, vacuous | not run |
| Leak (b) first round: connectome against N1, N3c medians | 0.013 against −0.071, −0.015 | 0.0166 against −0.0648, −0.0149 | 0.0052 against −0.0627, −0.0128 | subject −0.0611 against −0.0627, −0.0128 |
| Leak (b) second round (basis) | −0.003 against −0.075, −0.027 | 0.0018 against −0.0652, −0.0264 | −0.0084 against −0.0654, −0.0245 | −0.0673 against −0.0654, −0.0245 |
| Leak (b) verdicts (Delta 0.01) | N1, N3c goal-confounded | N1, N3c goal-confounded | **N1, N3c goal-confounded** | N1, N3c pass |
| Leak (c), I − I_ego | formed (sprint 11 table) | not formed | **formed**: T4.1 0.0442 to 0.0738, nominal 0.0465 to 0.0748; N6 0.1457, 0.1383 | same values |
| Handicap calibration (k = 2 per direction; highest-to-median, lowest-against-matched percentiles) | fails all cells (k = 1) | not reached in any cell | **reached in every cell**, fails every cell: Gaussian N5 0.75, 0.50; N1 0.25, 1.00; N3c 0.75, 0.75; subsampling N5 0.50, 0.67; N1 0.25, 1.00; N3c 0.375, 0.75 | reached; N5 Gaussian passes (0.50, 0.50), the other five cells fail |
| Class N1: D, 90% interval, Holm p, lower-tail p | −0.0188, [−0.0343, −0.0012], 1.0, 0.33: unresolved | −0.0227, [−0.0374, −0.0070], 1.0, 0.167: unresolved | −0.0220, [−0.0418, −0.0026], 1.0, 0.167: unresolved (also goal-confounded) | −0.0004, [−0.0114, 0.0078], 0.83, 0.33: unresolved |
| Class N3c | −0.0101, [−0.0199, −0.0031], 1.0, 0.33: unresolved | −0.0120, [−0.0221, −0.0019], 1.0, 0.167: unresolved | −0.0136, [−0.0249, −0.0050], 1.0, 0.167: unresolved (also goal-confounded) | +0.0080, [−0.0100, 0.0244], 0.33, 1.0: unresolved |
| Forecast N1 (above, sig. below SESOI, equivalent, inferior, unresolved); revise | 0, 0.349, 0.651, 0, 0; no | 0.310, 0.030, 0.360, 0, 0.300; no | 0.314, 0.028, 0.318, 0, 0.340; no (modal unresolved) | 0.311, 0.029, 0.356, 0, 0.304; no |
| Forecast N3c; revise | 0.183, 0.156, 0.483, 0.0003, 0.178; no | 0.329, 0.0003, 0.310, 0, 0.361; no | 0.193, 0.145, 0.465, 0.0005, 0.197; no (modal equivalent) | 0.184, 0.149, 0.518, 0.0003, 0.149; no |
| P(dI_N6 <= Delta) | 1.0 both | 1.0 both | 1.0 both | 1.0 both |

Descriptive rank test in the pilot (K = 5, smallest p 1/6): the connectome's I − I_ego is below every
instance of every rung on both conditions (p 1.0, percentile 0; T4.1 D: N5 −0.0165, N1 −0.0220, N3c
−0.0136).

## What the registered statistic changes

1. **The sign.** Under the uncorrected I every core readout is below zero (out of fold it retains nothing).
   I − I_ego is positive for every instance (0.044 to 0.074 on T4.1), because the ego-motion-only render
   leaves the readouts even further below zero (I_ego −0.132 to −0.114). The difference measures how much
   less badly a core does on the full render than on the ego-only render; it is not information retained
   in absolute terms. The K = 5 numbers are now on the K = 2 scale: rung medians 0.0607, 0.0662, 0.0578
   against 0.0588, 0.0661, 0.0574.
2. **The handicap calibration becomes readable.** I_nom > 0, so the handicap lowers each curve and every
   cell reaches its targets; at k = 2 per direction it still fails every cell in the main run (percentiles
   0.25 to 1.0 against 0.5 ± 0.1). TOP = 4 needs at least 8 instances per rung.
3. **N5 enters from the pilot itself**, with its own reliability and handicap; Delta stays at the 0.01
   floor (gap 0.0055).
4. **The replay length rises.** The paired noise SD of I − I_ego is larger than that of I at K = 5 (N1
   0.0098 against 0.0066), so N1 reaches the 5,400 s cap (3 x 1,800 s) and N5 needs 3,543 s; only N3c
   stays at 1,800 s. Split-half reliability of I_deg falls from 0.84 to 0.46 and the Deming ratio rises to
   2.11: the difference of two noisy readouts is noisier than either.
5. **The classes and the (b) verdict do not change**: both rungs unresolved and goal-confounded, as at
   K = 2 and in sprint 16. The forecast's modal class swaps between the rungs (N1 unresolved, N3c
   equivalent; sprint 16 had the reverse) and no revision rule triggers.
6. **The sensitivity run** (subject N5-bc57d5): the (b) verdict flips to pass for both rungs (the subject's
   goal R² −0.061 sits with the rung medians), as it did in sprint 16 with N1-c11471; the classes stay
   unresolved; the N1 revision trigger of sprint 16 does not recur (P(unresolved) 0.30).

**The GPU step's spread.** The connectome's uncorrected I recomputed here differs from the sprint 14
pilot's by up to 0.012 (nominal −0.079 against −0.067) and its I − I_ego from sprint 8's by up to 0.012
(nominal 0.0465 against 0.059); its goal R² moved from 0.0166 to 0.0052. Same instance, seeds and
currents; the batch now holds 4 rows, and the GPU step agrees with itself at rate level only. That spread
is as large as Delta. The connectome sits lowest on T4.1 here as it did at K = 2 (0.047 against instances
from 0.054), but with that spread no ranking here should be read as a property of the connectome.

## Leak check (a)

`grey-k5-ego` ran 05:36:31 to 06:49:32 (CPU, exit 0; tmux session killed after). Thirteen instances read
their hard-linked grey states back (1 s each); new CPU states for N5-1c555d (1,166 s), N5-bc57d5 (1,265 s)
and N5-46984d (1,211 s); the checks took about 40 s per instance. Results (smoke under the stand-ins,
not a gate decision): refit R² under T4.4 is −0.1235 for the connectome, rung medians N5 −0.1217, N1
−0.1169, N3c −0.1197, and all 16 instances lie in −0.1317 to −0.1129, so (a) passes with every value below
0.01, vacuously as before (the nominal I is itself below zero). The 11 instances of sprint 16 reproduce
their (a) values exactly (they read the same grey files and labels). The nominal row of every grey batch
passes the rate-level parity check against the new pilot's stored nominal (fraction within at least
0.9991, r at least 0.99997). Its (b), (c) and teacher blocks and every per-instance value equal those of
the (b)/(c) run `9f63eabd52e243c1` exactly, so the statistics that hashed that run stand.

The command, for the record (grey files already in the output directory are reused):

    scripts/polite_run.sh -c 6 -m 32G -g none -t grey-k5-ego -- uv run --frozen --extra frontend python -I \
        scripts/run_leak_checks.py --config experiments/E3_openloop/leak_checks_k5_ego.yaml

## Choices made here (design, for review)

1. **Conditions nominal and T4.1 only**, as the task set it: the board's row also names the other held-out
   conditions the cache holds (ego caches exist for T4.2 and T4.3); not run here.
2. **Two leak configs** (the (b)/(c)-only run feeds the statistics while (a) runs), as in sprint 16.
3. **Hard links** for the grey states of 13 instances (the script's reuse is by path inside its output
   directory); the GPU grey states of sprint 11 and the CPU ones of sprint 16 are mixed with three new CPU
   ones; each nominal row is checked against the new pilot's stored nominal at rate level by the script.
4. **Subject draw**, the sprint 11 and 16 rule: `numpy.random.default_rng(20261010).integers(15)` = 3 over
   the 15 rung instances in the pilot's list order: N5-bc57d5 (seed 3).

## Cost

GPU 0: one run, 58 min (16 instances x 4 streams, 157 to 175 s per instance; the CPU parity block 154 s;
readouts 565 s core and 45 s N6), own peak 6.68 GB allocated. CPU: leak (b)/(c) 11 min; statistics 49 min
each, two at once; leak (a) 73 min (about 20 min per new grey instance); at most three CPU runs at once
(6 cores each). Disk: the pilot 7.6 GB (projected 8 GB:
2.7 GB for 11 x 2 streams in sprint 14, here 16 x 4); `leak_checks/0d0047fcf8d5f8b3` adds about 0.7 GB of
new grey files (its 208 hard-linked files take no new space); results and figures a few MB.
`~/data/flybrain` went from 373 to 381 GiB (du).

## Stale or superseded outputs (none deleted)

- `openloop_pilot/820e04cfee7f207d` (sprint 14, no ego, no N5) and the statistics on it,
  `D2_pilot_stats/02dff53bfac7d506`, `bf8ae5f33feda685` and `leak_checks/955ef246ff622783`,
  `5a05f071061b7035`: superseded as the K = 5 statistic by this run, kept as the uncorrected column. The
  K = 5 closed-loop bundle still reads `820e04cfee7f207d`.
- `leak_checks/9f63eabd52e243c1` (this sprint, (b)/(c) only): superseded for (b) and (c) by
  `0d0047fcf8d5f8b3` (equal values, checked exactly); kept as the source both statistics runs hashed.
- `leak_checks/0d0047fcf8d5f8b3`: complete, the current output for (a) to (c); its 208 hard-linked grey
  files are shared with `5a05f071061b7035` and `d6c34e5e924d6a4e` (deleting one directory leaves the
  others intact).

## Open for the PI

- Whether `openloop_pilot/96de8aa9cbfbd787` replaces `5a875502d72c72ad` and `820e04cfee7f207d` as the
  pilot readout source.
- Replay length: at K = 5 under I − I_ego, N1 asks for the 5,400 s cap and N5 for 3,543 s against the
  planned 1,800 s per held-out condition.
- The GPU step's rate-level spread (0.012 on one instance's I between batch shapes) is as large as Delta:
  whether the pilot states are fixed to one batch shape, or bit-reproducible on the CPU step.
- Everything open in wp3-d2-stats-k5.md (Delta, the (b) second round and its dependence on the subject,
  the sensitivity run's form).
