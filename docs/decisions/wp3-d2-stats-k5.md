# WP3 record: the D2 statistics at K = 5 (sprint 16, task 1)

Status: 2026-10-10. Leak check (b), the teacher items and every pilot statistic are done (exit 0). Leak check (a)
is done (tmux `leak-k5`, CPU, exit 0 at 21:22; see "Leak check (a)"). **A smoke of the D2 shape on simulated replay
only**, not a result: no real pilot session exists, nothing here is a gate decision or a registration, and
every number sits on the stand-ins below. Authorities: docs/04 1.2 (SESOI, classes, reliability rule), 1.9
item 7 (leak checks), E3 "Pilot (D2)"; docs/06 section 6 and principle 6. The sprint 11 records
(wp3-leak-checks.md, wp3-d2-stats.md, wp3-sensitivity-run.md) hold the method; this record holds the rerun
on the K = 5 pilot.

**Stand-ins in force** (open PI decisions, not pre-empted): Poisson background 2 Hz at gain 0.06875 mV;
band 0.5 to 5 Hz; g_fe 0.05 from the 30 Hz target; ties_fixed; no synapse threshold; histamine excitatory;
s = 1; units off; N3c as the type-level rung (change share 0.82); teacher at 1,024 samples with the 0.9
bar; g_hat zeroed where its out-of-fold R² is at or below zero; label lag 0; the GPU engine step with
rate-level parity for the stored states (the new T4.4 states of seeds 2 to 4 are on the CPU step); the
16-room batch 20261009T083448Z as the pilot material; the K = 5 pilot `openloop_pilot/820e04cfee7f207d` as
the pilot results; Delta 0.01 in leak check (b) from the config; the N5 median borrowed from the sprint 8
pilot `5a875502d72c72ad` (K = 2, stored values); the closed-loop noise from the sprint 10 scores
`d0803a34ede7f01f` (2 episodes).

## The material and what it supports

The K = 5 pilot (`experiments/E3_closedloop/pilot_k5.yaml`, docs/decisions/wp3-closed-loop-k5.md): the
identity and seeds 0 to 4 of N1 and N3c (ladder/0.3, ties_fixed), 16 scene blocks of 30 s, **nominal and
T4.1 streams only** (`shifted: []`, `ego: []`), N6 scored, no N5. Per item:

| Item | Needs | At K = 5 |
|---|---|---|
| Leak (a), pipeline | T4.4 states of every instance | run: new CPU states for the six seed-2-to-4 instances, the sprint 11 GPU states of the five shared instances reused (hard links); passes, vacuous (below) |
| Leak (b), goal leak | nominal states, labels | run |
| Leak (c), I − I_ego | ego/nominal and ego/T4.1 states | **not supported**: no ego streams; the uncorrected I is reported instead |
| SESOI from rung medians | I_deg per instance of the best rung and N5; I(N6) | run on the **uncorrected** I(T4.1) (the declared secondary); N5 median borrowed from the sprint 8 pilot's stored uncorrected values (K = 2) |
| Reliability (25% rule), split-half, Deming ratio | per-block I on T4.1 and nominal | run (uncorrected); N1 and N3c only (no N5) |
| Closed-loop episode count | closed-loop scores | run on the sprint 10 scores (the K = 5 closed-loop scores are not out yet) |
| Target variance, noise ceiling, R² of e on goal features | the teacher labels (same as sprint 8) | run; identical to sprint 11 |
| Handicap calibration | I_nom curves, at least 8 instances per rung for TOP = 4 per direction | run at k = 2 per direction; **not usable**: no curve reaches its target (below) |
| Descriptive classes, forecast | the above, (b) verdicts | run |
| Sensitivity run (rung swap) | stored states, roles | run as a role swap on the stored states (subject drawn by seed 20261010) |

## What changed (scripts, configs, tests)

| Path | Change |
|---|---|
| `scripts/run_leak_checks.py` (339 lines in sprint 16, 337 after the quality pass) | config fields `device` (grey states; default the pilot's) and `figures` (figure folder; default D2_pilot), `grey_condition: null` skips (a); (c) only when the pilot stored ego streams, else the uncorrected I and a `leak_c_uncorrected_I` figure; (a) on the rungs present; the reproduction check is on I when the pilot has no I − I_ego; `--root` moves outputs and figures (for a reproduction into scratch); stand-in wording per pilot (the sprint 8 pilot's kept verbatim); the output hash uses the config without unset fields, so the K = 2 config still hashes to `d6c34e5e924d6a4e` |
| `scripts/run_d2_pilot_stats.py` (518 lines in sprint 16, 516 after the quality pass) | the statistic falls back to the uncorrected I without ego streams; `--n5-from` (N5 median from another pilot's stored values when the pilot has no N5); `--subject` (role swap: the subject plays the connectome, the identity joins its rung as `<rung>-abdbef`; the (b) verdicts are recomputed from the leak run's per-instance values); `--figures`, `--root`; rungs and figures follow the rungs present; K in the status from the rung sizes. New options join the hashed config only when given |
| `experiments/E3_openloop/leak_checks_k5.yaml` (new) | the K = 5 leak checks, T4.4 on the CPU, figures under `E3_d2_stats` |
| `experiments/E3_openloop/leak_checks_k5_b.yaml` (new) | the same with `grey_condition: null`: (b) and the teacher items, for the statistics while (a) runs |
| `tests/unit/test_d2_k5.py` (new, 7 tests) | uncorrected fallback of the statistic; role swap; (b) verdicts under the swap; N5 median from another pilot; `decide` without grey states or ego streams and with (a) on N1 and N3c only; the K = 2 leak config dumps the same fields (its hash is unchanged) |

**K = 2 reproduction** (outputs to scratch, MLflow to a scratch store): `run_d2_pilot_stats.py` with the
defaults reproduces `D2_pilot_stats/126768f71def861a/results.yaml` with every value equal (exact float
equality); the file differs only in `wall_s` and in the `goal_leak_b` field per class, and the directory
name (`52ed17a32b517bdb`) differs because the leak results joined the hashed sources: both are review fixes
already at HEAD 6bf15eb, not changes made here. `run_leak_checks.py` on `leak_checks.yaml` reuses the
stored grey states, keeps the hash `d6c34e5e924d6a4e` and reproduces every value exactly when run on 4
cores as the original was (on 6 cores the values differ by at most 7e-16, BLAS summation order); the file
differs only in stage times, the MLflow run id and the Delta stand-in wording, which HEAD already carries.

## Runs

| Run | Command (from the repository root, `scripts/polite_run.sh -c 6 -m 32G -g none -t NAME -- uv run --frozen --extra frontend python -I ...`) | Output | MLflow (D2-pilot) | Wall |
|---|---|---|---|---|
| leak-k5-b | `scripts/run_leak_checks.py --config experiments/E3_openloop/leak_checks_k5_b.yaml` | `leak_checks/955ef246ff622783` | `4b47d3cc33c647eb94ff92ab762b04f2` | 6 min |
| d2-stats-k5 | `scripts/run_d2_pilot_stats.py --pilot 820e04cfee7f207d --leak 955ef246ff622783 --n5-from 5a875502d72c72ad --figures E3_d2_stats` | `D2_pilot_stats/02dff53bfac7d506` | `9bc5405958bf408fb56314f1fb4173e9` | 800 s |
| d2-sens-k5 | the same with `--subject N1-c11471` | `D2_pilot_stats/bf8ae5f33feda685` | `dfd44c2e819147b2a8d1059852077a5b` | 813 s |
| leak-k5 | `scripts/run_leak_checks.py --config experiments/E3_openloop/leak_checks_k5.yaml` | `leak_checks/5a05f071061b7035` | `9b8c7a01cfd84381b2a52aaff17052d7` (FINISHED) | 2 h 38 min (18:45 to 21:22; grey states 9,116 s for six new instances, 1,326 to 1,817 s each; checks 30 s per instance) |

Figures (light and dark, png and svg): `data/figures/E3_d2_stats/d2-leak-checks-k5-b-955ef246ff622783/`
(leak_b_goal, leak_c_uncorrected_I), `d2-pilot-stats-02dff53bfac7d506/` and
`d2-pilot-stats-bf8ae5f33feda685/` (handicap_curves, split_half, forecast) and
`d2-leak-checks-k5-5a05f071061b7035/` (leak_a_pipeline, leak_b_goal, leak_c_uncorrected_I). Every figure carries the smoke status. Every output
directory has results.yaml and manifest.yaml (source and output hashes; git 6bf15eb, dirty).

Recomputed I matches the pilot's stored I to at most 1.0e-14 for every instance (stats) and exactly (leak
check, `I_max_abs_diff_from_pilot` 0.0).

## Numbers (smoke) beside K = 2

K = 2: sprint 11 on the sprint 8 pilot, statistic I − I_ego on T4.1. K = 5: this run, statistic the
**uncorrected I** on T4.1 (no ego streams), so the two columns are different statistics; all I values at
K = 5 are below zero (out-of-fold RO-lin retains nothing at this operating point). Sensitivity: K = 5 with
N1-c11471 as the subject and the identity as `N1-abdbef`.

| Quantity | K = 2 (I − I_ego) | K = 5 (I) | K = 5 sensitivity |
|---|---|---|---|
| Rung medians of I_deg | N5 0.0588, N1 0.0661, N3c 0.0574 | N1 −0.0519, N3c −0.0626; N5 −0.0623 (borrowed, sprint 8, K = 2) | N1 −0.0558, N3c −0.0626 |
| Best rung, gap, Delta | N1, 0.0073, **0.01** (floor) | N1, 0.0104, 0.2 x gap 0.0021, **0.01** (floor) | N1, 0.0065, **0.01** (floor) |
| I(N6) on T4.1 | 0.1457 | 0.1399 | 0.1399 |
| Noise SD, 480 s: N1 / N3c / N5 | 0.00166 / 0.00465 / 0.00467 | 0.00661 / 0.00281 / not run | 0.00483 / 0.00379 |
| Null SD: N1 / N3c / N5 | 0.00128 / 0.00405 / 0.00173 | 0.00534 / 0.00768 / not run | 0.01143 / 0.00768 |
| Replay per held-out condition (target noise SD 0.0025) | N1 213 s, N3c 1,661 s, N5 1,677 s; 1,800 s set for all | **N1 3,359 s (112 blocks)**, not at the 5,400 s cap; N3c 607 s (computed here from the noise SD), 1,800 s set | 1,800 s for both |
| Split-half reliability I_deg / I_nom; Deming ratio | 0.21 / 0.77; 1.15 | 0.84 / 0.84; 1.01 | 0.88 / 0.83; 0.94 |
| Closed-loop episodes (sprint 10 noise 0.0296, 2 episodes, Delta on pSPL) | 90, at the cap | 90, at the cap (same input) | same |
| Target variance (v_x, ω) | 0.397, 0.898: passes | same labels: 0.397, 0.898, passes | same |
| Noise ceiling (pooled; lowest episode) | 0.983, 0.978; −2.00, 0.77 | same | same |
| R² of e on f_c; with the basis | −0.119, −0.118; −0.099, −0.124 | same | same |
| Leak (a): connectome; rung medians | −0.123; N5 −0.115, N1 −0.116, N3c −0.123 (passes, vacuous) | −0.1235; N1 −0.1169, N3c −0.1197; all 11 instances −0.1317 to −0.1129 (passes, vacuous; no N5) | not run |
| Leak (b) first round: connectome against N1, N3c medians | 0.013 against −0.071, −0.015 | 0.0166 against −0.0648, −0.0149 (leak-k5 equal to leak-k5-b, exact) | subject −0.0542 against −0.0648 (identity in N1), −0.0149 |
| Leak (b) second round (basis) | −0.003 against −0.075, −0.027 | 0.0018 against −0.0652, −0.0264 | −0.0607 against −0.0652, −0.0264 |
| Leak (b) verdicts (Delta 0.01) | N1, N3c goal-confounded | **N1, N3c goal-confounded** | N1 passes with the basis; N3c passes |
| Leak (c) | I − I_ego per instance (sprint 11 table) | not formed; uncorrected I nominal −0.073 to −0.042 (connectome −0.067), T4.1 −0.075 to −0.043 (connectome −0.075) | not run |
| Handicap calibration | fails all cells (k = 1, percentiles 0 or 1) | **not reached** in any cell (k = 2): every I_nom < 0 rises toward 0 under noise and subsampling, so no level lowers an instance to its target | same |
| Class N1: D, 90% interval, Holm p, lower-tail p | −0.0188, [−0.0343, −0.0012], 1.0, 0.33: unresolved | −0.0227, [−0.0374, −0.0070], 1.0, 0.167: unresolved (also goal-confounded) | +0.0048, [−0.0099, 0.0190], 0.67, 0.83: unresolved |
| Class N3c | −0.0101, [−0.0199, −0.0031], 1.0, 0.33: unresolved | −0.0120, [−0.0221, −0.0019], 1.0, 0.167: unresolved (also goal-confounded) | +0.0116, [−0.0030, 0.0277], 0.67, 0.83: unresolved |
| Forecast N1 (above, sig. below SESOI, equivalent, inferior, unresolved); revise | 0, 0.349, 0.651, 0, 0; no | 0.310, 0.030, 0.360, 0, 0.300; no (modal equivalent) | 0.329, 0, 0.158, 0, **0.513; yes** |
| Forecast N3c; revise | 0.183, 0.156, 0.483, 0.0003, 0.178; no | 0.329, 0.0003, 0.310, 0, 0.361; no (modal unresolved) | 0.326, 0, 0.277, 0, 0.397; no |
| P(dI_N6 <= Delta) | 1.0 both | 1.0 both | 1.0 both |

Reading (smoke only): with five instances per rung the null SDs are larger than at K = 2 (N1 0.0053 against
0.0013), so the fixed Delta 0.01 is about two null SDs and the forecast moves mass from *equivalent* and
*significant, below the SESOI* to *above* and *unresolved*. The N1 replay length rises past the planned
1,800 s because the paired noise SD rose (0.0066 against 0.0017). The goal-leak verdict is the same as at
K = 2 for the identity; with the subject N1-c11471 it passes, so the (b) verdict depends on which instance
plays the connectome. Every I is below zero and every goal R² is at most 0.023, so none of this says
anything about the cores; it shows the machinery at K = 5.

The seeds 0 and 1 states were recomputed in the K = 5 pilot (GPU, other batch rows) and their uncorrected
I differs from sprint 8 by up to 0.007 (N1-af82dc nominal −0.0657 against −0.0590): the GPU step agrees
with itself at rate level, not bit level, and the readout amplifies that.

## Items the two-condition pilot cannot support

1. **Leak check (c) and the H1 statistic I − I_ego.** No ego/nominal or ego/T4.1 streams exist for the K = 5
   pilot, so every statistic above is the uncorrected I, the declared secondary. To support it: the ego
   streams for all 11 instances (a pilot run with `ego:` set, GPU, about 2.5 min per instance; on the CPU
   about 30 min per instance and stream pair).
2. **N5.** Not in the K = 5 pilot: the SESOI uses the sprint 8 N5 median (K = 2, a different pilot run);
   N5 reliability, the N5 handicap and the N5 median of (a) are not run.
3. **Handicap calibration** at TOP = 4 per direction needs at least 8 instances per rung (k = 2 here), and
   at this operating point no I_nom curve can be lowered (all I_nom < 0), so the calibration is unusable
   whatever K.
4. **Condition entry for other held-out conditions** (T4.7-dim-warm and the rest): only nominal and T4.1
   exist.
5. **Closed-loop episode count at K = 5**: needs the K = 5 closed-loop scores (the chain on GPU 0 scores
   after about 21:10); the sprint 10 input was used.
6. **The sensitivity run in its pilot form** (a pilot rerun with `subject:`) was not made; sprint 11 showed
   that form bit-equal to a role swap on the stored states, which is what ran here. Leak (a) under the swap
   is not recomputed (its verdict is on every median, connectome included).

## Leak check (a)

`leak-k5` ran 18:45 to 21:22 (exit 0; tmux session killed at 21:23). New CPU grey states (T4.4) for the six
seed-2-to-4 instances took 1,326 to 1,817 s each on 6 cores; the connectome and the five instances shared
with sprint 11 reused its GPU states (hard links). Results (smoke under the stand-ins, not a gate decision):
refit R² under T4.4 is −0.1235 for the connectome, rung medians N1 −0.1169 and N3c −0.1197, and every one of
the 11 instances lies in −0.1317 to −0.1129, so (a) passes with every value below 0.01. As at K = 2 the pass
is vacuous: the nominal I is itself below zero, so (a) cannot fail at this operating point. The connectome
and the five shared instances reproduce their sprint 11 (a) values to at most 5.6e-16 (6 cores against 4,
BLAS summation order). The nominal row of every instance passes the rate-level parity check against the
pilot's stored nominal (fraction within at least 0.9990, r at least 0.99996).

Agreement with the (b)-only run: `5a05f071061b7035/results.yaml` and `955ef246ff622783/results.yaml` have
equal (b) blocks, teacher blocks and (c) blocks (exact equality of the parsed YAML), equal per-instance I and
goal R² (both rounds), and `I_max_abs_diff_from_pilot` 0.0 in both. The (b) verdicts and the statistics runs
that hashed `955ef246ff622783` therefore stand unchanged.

The resume command, kept for the record:

    scripts/polite_run.sh -c 6 -m 32G -g none -t leak-k5 -- uv run --frozen --extra frontend python -I \
        scripts/run_leak_checks.py --config experiments/E3_openloop/leak_checks_k5.yaml

## Choices made here (design, for review)

1. **Uncorrected I as the K = 5 statistic** rather than a new pilot with ego streams (the GPU is held by the
   closed loop). The K = 2 and K = 5 columns are different statistics.
2. **The borrowed N5 median** (sprint 8 stored uncorrected I(T4.1) of N5-a9f549 and N5-695045, median
   −0.0623). It enters only the gap; the floor binds either way.
3. **The (b)-only leak run** (`grey_condition: null`) so the classes could take the (b) verdicts before the
   CPU grey states end; leak-k5 recomputed (b) with the same code and got equal values.
4. **Grey states mixed by engine:** the five shared instances keep their sprint 11 GPU states (hard links,
   no copy), seeds 2 to 4 are on the CPU step; the nominal row of each is checked against the pilot's
   stored nominal at rate level.
5. **Subject draw:** `numpy.random.default_rng(20261010).integers(10)` = 2 over the ten rung instances in
   the pilot's list order: N1-c11471 (a seed-2 instance, no sprint 8 states).

## Cost

CPU only, nothing on the GPU. leak-k5-b 6 min, statistics 800 s and 813 s, the K = 2 reproductions 19 min
(statistics) and 8.1 and 8.8 min (leak checks, 6 and 4 cores), leak-k5 2 h 38 min; at most three of these ran
at once (6 cores each). Disk: `leak_checks/5a05f071061b7035` holds 176 grey block files (2.6 GB by du; 96 new,
about 1.5 GB; the 80 reused files are hard links shared with `d6c34e5e924d6a4e`); results and figures a few MB.

## Stale or partial outputs (none deleted)

- `data/derived/D2_pilot_stats/02dff53bfac7d506/manifest.yaml` and `bf8ae5f33feda685/manifest.yaml`: their
  `status` strings read "K = 2 per rung" (save() wrote the module constant; fixed after review, the
  directories are not rewritten); `results.yaml` ("K = 5 per rung") is authoritative.
- `data/derived/leak_checks/955ef246ff622783` and its figures: the (b)-only run; superseded for (b) by
  `5a05f071061b7035` (equal (b), teacher and (c) blocks, checked exactly); kept as the source hashed by both
  statistics runs.
- `data/derived/leak_checks/5a05f071061b7035`: complete, the current output for (a), (b) and the teacher items; its 80 hard-linked grey files are shared with
  `d6c34e5e924d6a4e` (deleting either directory leaves the other intact).
- `data/derived/D2_pilot_stats/126768f71def861a` (sprint 11): its hash predates the leak source and its
  class records lack `goal_leak_b`; a rerun at HEAD lands in `52ed17a32b517bdb` with equal values. Not rerun
  into data.
- `data/derived/leak_checks/d6c34e5e924d6a4e/results.yaml` carries the older Delta wording ("until the
  SESOI task reports"); values reproduce exactly.
- The K = 2 reproductions live in the session scratchpad only (not under data/, not in the main MLflow
  store).

## Open for the PI

- Whether the K = 5 pilot should be rerun with the ego streams (and N5) so that the H1 statistic and (c)
  exist at K = 5.
- Delta: the floor binds at K = 2 and at K = 5; with K = 5 null SDs it is about two null SDs.
- The (b) verdict flips with the subject in the sensitivity run: which instance plays the connectome
  matters for the goal-leak check at this K.
- The handicap calibration cannot be read at an operating point where I < 0.
- Everything open in the sprint 11 records (second round of (b), basis, closed-loop Delta units).
