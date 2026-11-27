# WP3 record: the leak checks of docs/04 1.9 item 7 (sprint 11, task 1)

Status: run done 2026-10-10, exit 0 at 06:04. **A smoke of the D2 shape on simulated replay only** (the real
pilot session does not exist; no real arm), not a result: 16 rooms of 30 s, two pilot instances per rung, a
scripted route, stand-in operating point. Authorities: docs/04 1.9 item 7, docs/05 5.2 and 6.4, docs/06
section 6 (`leak_checks.py`) and principle 6.

## What exists

| Path | Content |
|---|---|
| `analysis/leak_checks.py` | `extended_goal_features` (f_c plus the registered basis), `goal_r2` (nested-CV RO-lin R² of the goal features from DN states), `e_on_goal_r2` (out-of-fold R² of g_hat, e on f), `pipeline_check` (a), `goal_leak` and `goal_verdicts` (b); no argument identifies the connectome |
| `scripts/run_leak_checks.py` | T4.4 states on the pilot's engine, then (a), (b), (c) per instance, verdicts, figures, MLflow |
| `experiments/E3_openloop/leak_checks.yaml` | the pilot run, the grey condition (T4.4), Delta |
| `tests/unit/test_leak_checks.py` | 6 tests, synthetic, known answers: a planted goal signal is decoded (R² > 0.9), noise is not (< 0.02); grey states give |R²| < 0.01 and pass (a), a planted target fails it with "Stage 1 is blocked"; a rung median at or above 0.01 fails (a); the two rounds of (b) give the three verdicts; g_hat with the basis recovers cos 3 phi and a distance bump |

R² is the pilot's estimator throughout (`flybrain.readout.ridge.information_retained`: nested CV, 5 outer and
4 inner scene-block folds, unclipped, mean over outputs), so (a) and (c) are the H1 readout itself.

## Run

`polite_run -c 4 -m 16G -g 0 -t leak-t44`, 05:36 to 06:04 (28 min: T4.4 states 21 min, checks 55 s per
instance). Run `d2-leak-checks-d6c34e5e924d6a4e`, `data/derived/leak_checks/d6c34e5e924d6a4e/` (results.yaml,
manifest.yaml with source and output hashes, run_card.yaml; 112 grey-state files, 1.7 GB), MLflow
"D2-pilot" run `b89691c9017945c7b0519abbdeed94aa` (FINISHED). Figures
`data/figures/D2_pilot/d2-leak-checks-d6c34e5e924d6a4e/` (leak_a_pipeline, leak_b_goal, leak_c_ego, light and
dark); the notes of the first drawing overflowed, so they were redrawn from results.yaml into
`d2-leak-checks-d6c34e5e924d6a4e-redrawn/` (MLflow artifact path `figures_redrawn`, same run); the first
drawing is left in place. Log `$FLYBRAIN_DATA/logs/leak-t44.log`.

**Inputs.** The sprint 8 GPU pilot `5a875502d72c72ad`: its config from its run card, g_fe 0.05 from its
results, its nominal, T4.1, ego/nominal and ego/T4.1 states (every file checked against the pilot
manifest), its labels (seed 0 and 1) and e_perp recomputed as in the pilot (g_hat zeroed for both outputs);
the sprint 9 T4.4 cache `frontend_cache/68d9cf1e77830221/<episode>/T4.4` (hashes checked).

**T4.4 states.** Per instance and block, an engine batch of two rows, [nominal, T4.4], same seed (seed +
block), warmup, g_fe and GPU step as the pilot; the nominal row against the stored one, DN pool pooled over
the 16 blocks (rate parity, docs/04 criterion): r 0.99998 to 0.99999, 100% within tolerance for six
instances and 99.94% for N3c-8a1dad; passes for all seven. Mean DN rate grey against nominal: 9.43 against
9.56 Hz (connectome), 7.4 to 11.2 Hz over the rungs. GPU peak not recorded (batch 2; the pilot's batch 5
peaked at 6.0 GB).

## Numbers against thresholds (smoke)

| instance | (a) R² on e⊥, T4.4 | (b) goal R², f_c | (b) goal R², f_c + basis | I nominal | I_ego nominal | I − I_ego nominal | I − I_ego T4.1 |
|---|---|---|---|---|---|---|---|
| connectome | -0.123 | 0.013 | -0.003 | -0.068 | -0.127 | 0.059 | 0.047 |
| N5-a9f549 | -0.113 | -0.034 | -0.047 | -0.060 | -0.119 | 0.060 | 0.060 |
| N5-695045 | -0.117 | -0.080 | -0.082 | -0.070 | -0.117 | 0.047 | 0.058 |
| N1-8b236d | -0.117 | -0.068 | -0.073 | -0.061 | -0.121 | 0.060 | 0.067 |
| N1-af82dc | -0.116 | -0.075 | -0.077 | -0.066 | -0.114 | 0.048 | 0.065 |
| N3c-8a1dad | -0.132 | -0.012 | -0.024 | -0.063 | -0.132 | 0.069 | 0.060 |
| N3c-6b2b2c | -0.114 | -0.018 | -0.030 | -0.058 | -0.116 | 0.059 | 0.054 |

- **(a) Pipeline:** connectome -0.123, rung medians N5 -0.115, N1 -0.116, N3c -0.123, all below 0.01:
  "stays below 0.01" (Stage 1 not blocked by this check). This pass is vacuous here: nominal I is itself below 0.01, so (a) cannot fail until a readout retains information on teacher-driven episodes (nominal I -0.058 to
  -0.070 and I_ego -0.114 to -0.132 for every core instance; the readout retrieves nothing from any state on
  the scripted route).
- **(b) Goal leak,** Delta 0.01 (from the config, equal to the sprint 11 SESOI output: the floor binds), confirmatory rungs N1 and N3c:
  first round, connectome 0.013 against medians -0.071 (N1) and -0.015 (N3c), exceeds both by more than
  Delta (0.084 and 0.027); second round with the basis, -0.003 against -0.075 and -0.027, exceeds both again
  (0.071 and 0.024): **H1 against N1 and against N3c "goal-confounded" (class 5, unresolved)** in this
  smoke. Every goal R² is at or below 0.013, so the verdict rests on differences between near-zero and
  negative R² values at K = 2; it says nothing about a goal leak until the instance counts, Delta and the
  real route exist.
- **(c) Ego-motion correction:** I − I_ego per instance and condition (table) is the H1 statistic, the
  uncorrected I a secondary. Recomputed from the stored states it equals the pilot's values exactly (largest
  difference 0.0). As in the pilot, I and I_ego are both below zero for every core instance, so the
  difference carries no information yet. Under T4.4 the refit R² (-0.11 to -0.13) is close to I_ego
  (-0.11 to -0.13): the ego-motion streams add nothing over grey to the readout.
- **Teacher:** noise ceiling R² of e pooled 0.983 (v_x) and 0.978 (omega), passes 0.9 (lowest episode
  -2.00 and 0.77). R² of e on f_c (g_hat out of fold) -0.119 and -0.118; with the basis -0.099 and -0.124:
  g_hat stays zeroed under the stand-in rule with either basis.

## Choices made here (design, for review)

1. **What the second round of (b) tests.** docs/04 extends "f in g_hat's trees" and repeats "the test".
   Read literally here: the second round decodes the extended goal features (f_c plus the basis) from the
   same nominal DN states, and g_hat's out-of-fold R² with the basis is reported beside it. The extension
   changes e_perp only where g_hat is used; under the stand-in rule g_hat is zeroed with either basis here.
   **The two rounds are not on one scale:** the second averages R² over 13 columns, the first over 3, so it
   lowers every instance mechanically (connectome 0.013 to -0.003, nulls by 0.002 to 0.013) and the Delta
   margin compares different quantities. The bumps also take the uncapped d_c while f_c caps it at 2.5 m, so
   the extended target carries distance beyond the cap. Alternatives for the PI: decode f_c only in both
   rounds with g_hat refit on the basis, or report per-column R² and apply Delta per column; and whether the
   bumps use min(d_c, 2.5 m) (they do not here).
2. **The basis.** Harmonics of phi_c of order 2 and 3 (sin and cos; order 1 is f_c), Gaussian bumps in d_c
   at centres 0, 0.5, ..., 2.5 m (the f_c cap) with width 0.5 m: 3 + 4 + 6 = 13 columns.
3. **Goal R²** is the RO-lin nested CV on the unscaled goal columns, mean over columns; lambda is chosen on
   the summed error over columns (as for v_x and omega).
4. **Rungs.** (a) on every rung median (N5, N1, N3c); (b) on the confirmatory rungs only (N1 and N3c as the
   type-level stand-in). Medians of K = 2.
5. **T4.4 states** in a two-row batch with the nominal stream (common random numbers and a reproduction
   check), not in the pilot's five-row batch: the kicks per row match the pilot's to rate level only.
6. RE0 is the pilot's only range input (no range encoder in the pilot), so T4.4 alone stands for "T4.4 and
   RE0".

## Stand-ins in force (open PI decisions, not pre-empted)

Those of the pilot (docs/decisions/wp3-openloop-gpu.md): Poisson background 2 Hz at gain 0.06875 mV, band
0.5 to 5 Hz, g_fe 0.05 (30 Hz target), ties_fixed, no synapse threshold, histamine excitatory, s = 1, units
off, N3c as the type-level rung (change share 0.82), teacher at 1,024 samples with the 0.9 bar, g_hat zeroed
where its out-of-fold R² <= 0, label lag 0, the GPU engine step with rate-level parity; plus Delta 0.01
(from the config, equal to the sprint 11 SESOI output, docs/decisions/wp3-d2-stats.md: the floor binds); the
16-room batch 20261009T083448Z with its renders and caches as the pilot material and the sprint 8 GPU pilot
5a875502d72c72ad with its stored states as the pilot results.

## Open for the PI

- **Second round of (b):** decode the extended goal features (done here), or repeat the same f_c test after
  g_hat is refit with the basis (which cannot change it), or test the goal share left in e_perp.
- **The basis width** (0.5 m) and whether the bumps extend past the 2.5 m cap.
- **(b) on N5** (not a confirmatory rung) and in the real arm once the pilot session exists.
- **Delta**: 0.01 here, equal to the SESOI output (the floor binds) but set in the config; the registered
  run reads Delta from the D2 stats results. With near-zero goal R² any Delta of 0.01 flags differences of noise.
- **Scale of the second round** (choice 1): 13 columns against 3; f_c only in both rounds, or per column.
- **Subject.** The script now names roles through the pilot's `roles(docs, subject)`, so a run on the
  sensitivity pilot `4d90dae746794547` would follow its roles; no such run was made.
- Whether the first figure drawing and the `-redrawn` copy may both stay (storage is small).
