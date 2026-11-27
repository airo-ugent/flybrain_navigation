# WP3 record: the D2 statistics (sprint 11)

Status: computation done 2026-10-10 05:54 (wall 1,062 s); MLflow logging redone about 07:03 after a metric-name
fix. **A smoke of the D2 shape on simulated replay only** (the real pilot session does not exist; no real
arm), not a result: the sprint 8 GPU pilot `5a875502d72c72ad` (16 scene blocks of 30 s, 480 s per
condition), K = 2 pilot instances per rung, closed-loop noise from the sprint 10 scores `d0803a34ede7f01f`
(2 episodes). Authorities: docs/04 section 1.2 (SESOI, classes, reliability rule) and E3 (D2 pilot,
handicap), docs/06 section 6.

Stand-ins for the PI's open decisions: Poisson background 2 Hz at gain 0.06875 mV; band 0.5 to 5 Hz; g_fe
0.05 from the pilot (30 Hz target); ties_fixed; no synapse threshold; histamine excitatory; s = 1; units
off; N3c as the type-level rung (change share 0.82); teacher at 1,024 samples with the 0.9 bar; g_hat zeroed
where its out-of-fold R² is at or below zero; the GPU engine step with rate-level parity; the 16-room batch
20261009T083448Z with its renders and caches as the pilot material; the sprint 8 GPU pilot 5a875502d72c72ad
and its stored states as the pilot results.

## What exists

| Path | Content |
|---|---|
| `analysis/sesoi.py` | `sesoi` (Delta, gap, branch), `d_interval` (90% interval of D), `outcome_class` (the five classes by precedence), `forecast` (class probabilities over z ~ U(0, 3) at K = 99) |
| `analysis/reliability.py` | `replay_length` (25% rule, cap 3x planned), `split_half_reliability` (Spearman-Brown), `target_variance` (against 0.2) |
| `analysis/handicap.py` | `gaussian`, `subsample`, `level_for` (level off the I_nom curve), `target` (side), `calibration` (null calibration both ways, 0.5 +- 0.1) |
| `scripts/run_d2_pilot_stats.py` | recomputes each instance's I per block from stored states, then the quantities below; `metric_name` maps result keys to MLflow's metric-name set |
| `tests/unit/test_d2_stats.py` | 8 tests, known answers (planted gap, floor and N6 fallback; split-half noise to episodes and replay; reliability 2/3; planted subsampling curve; calibration; classes from constructed tables; D interval and forecast; metric names) |

Output: `data/derived/D2_pilot_stats/126768f71def861a/` (results.yaml, manifest.yaml with source hashes, git
af5704e dirty). Figures `data/figures/D2_pilot/d2-pilot-stats-126768f71def861a/` (handicap_curves,
split_half, forecast; light and dark). MLflow experiment D2-pilot, run `f0ed2ec46b41453d967e57a187352782`
(69 metrics, run card, results, manifest, 12 figure files). The earlier run `89deaacf0e554cb6841f624c5cc66d95`
of the same name is partial (56 metrics, no figures; logging stopped on a comma in a class name) and is tagged
`superseded_by`; it was not deleted.

The statistic is I_deg = I − I_ego on T4.1 (the only H1 condition with an ego render); I_nom the same on
nominal. Recomputed I matches the pilot's to at most 8.8e-15 for every instance.

## Delta (docs/04 1.2 SESOI rule)

Rung medians of I_deg (pilot instances only, never the connectome): N5 0.05883, N1 0.06608, N3c 0.05736.
Best rung N1; gap N1 − N5 = 0.00725 > 0, so the best-rung branch applies (the N6 fallback, I(N6) = 0.1457,
is not used). 0.2 × 0.00725 = 0.00145, below the floor: **Delta = 0.01** (the floor binds).

## Reliability (paired split-half differences)

Connectome-minus-instance I_deg on even and odd blocks (8 each); noise SD of the whole set from the halves,
target 25% of max(null SD, Delta) = 0.0025 for every rung (Delta dominates):

| Rung | noise SD (480 s) | null SD | replay needed | replay set | noise SD there |
|---|---|---|---|---|---|
| N5 | 0.00467 | 0.00173 | 1,677 s | 1,800 s (60 blocks), not at cap | 0.00241 |
| N1 | 0.00166 | 0.00128 | 213 s | 1,800 s (60 blocks), not at cap | 0.00086 |
| N3c | 0.00465 | 0.00405 | 1,661 s | 1,800 s (60 blocks), not at cap | 0.00240 |

The planned 1,800 s per held-out condition meets the rule for every rung. Split-half (Spearman-Brown)
reliability across the six instances: I_deg 0.21, I_nom 0.77; Deming error ratio 1.15.

Closed-loop episode count by the same rule: noise SD 0.0296 from 2 episodes, null SD 0, Delta 0.01 (R²
used on pSPL; a stand-in, units differ): **90 episodes per condition, at the cap** (the rule asks for more).

## Target variance

Var(e⊥) / Var(y) within 1.5 m of an obstacle or agent, per output (v_x, ω): 0.397 and 0.898, minimum 0.2:
**passes**.

## Handicap calibration

I_nom against level per instance (`handicap.curves_I_nom`): Gaussian noise 0 to 8 feature SDs drives I_nom
from 0.047 to 0.069 down to about 0.001 to 0.003; dropping 0 to 99% of DN columns to about 0. Levels read
off the curves: Gaussian 0.42 to 0.75 SD, subsampling 0.10 to 0.53 of columns. Null calibration (highest to
the rung median; lowest against the others handicapped to its level): **fails for every rung and both
handicaps** (highest-to-median percentile 0 and lowest-against-matched 1 in five of six cells; subsampling N3c 1 and 1). At K = 2 one instance per
direction is compared with one other, so the percentile can only be 0 or 1; this is a shape check, not a
calibration. The test is not usable at D2 until the pilot has enough instances per rung (TOP = 4 per
direction needs at least 8).

## Classes

Descriptive at K = 2 (D2 shape, not a test): N1 D = −0.0188, 90% interval [−0.0343, −0.0012], Holm p 1.0,
lower-tail p 0.33: *unresolved*. N3c D = −0.0101, [−0.0199, −0.0031], Holm p 1.0, lower-tail p 0.33:
*unresolved*.
Both are also goal-confounded under leak check (b) (docs/decisions/wp3-leak-checks.md), a second ground
for *unresolved*; the stored results predate the wiring of that verdict into the class (review fix below)
and give the same class.

Forecast at K = 99, connectome drawn at the rung median + z null SD, z ~ U(0, 3), noise at the set replay:

| Rung | above | significant, below the SESOI | equivalent | inferior | unresolved | modal | revise design |
|---|---|---|---|---|---|---|---|
| N1 | 0.000 | 0.349 | 0.651 | 0.000 | 0.000 | equivalent | no |
| N3c | 0.183 | 0.156 | 0.483 | 0.0003 | 0.178 | equivalent | no |

P(dI_N6 ≤ Delta) = 1.0 for both. For N1, Delta is about 8 null SDs, so *above* cannot occur under the z
prior; the forecast says Delta, set by the floor, decides between *equivalent* and *significant, below the
SESOI*.

## Open decisions for the PI

- Delta is the 0.01 floor here; with real pilot medians the best-rung gap may still be below 0.05, so the
  floor would decide the SESOI.
- The closed-loop episode count sits at the 90 cap with Delta in R² units applied to pSPL; Delta_closed-loop
  needs its own unit.
- The handicap calibration needs at least 8 pilot instances per rung to be informative.

## Review fixes (2026-10-10, no rerun)

- `--pilot` (default `5a875502d72c72ad`) and `--leak` (default `d6c34e5e924d6a4e`, checked to be on the same
  pilot) replace the hard-coded pilot directory; the leak-check results join the hashed sources, so a rerun
  gets a new directory. The leak-check and stats passes were not rerun on the sensitivity pilot
  `4d90dae746794547` (no leak-check run on it exists).
- The descriptive class now receives the (b) verdict per rung (`confounded`; `goal_leak_b` in the class
  record); stored results unchanged, both rungs unresolved either way.
- `analysis.handicap.calibration`: each of the k lowest is ranked against the rung instances whose I_nom is
  above its own, handicapped to it, so no unhandicapped lower instance enters the set (a reading of "median
  instances handicapped to their level"; preregistration/handicap_calibration.yaml says so). At K = 2 the
  set is the one other instance, so the stored numbers are unchanged. New test case: on a line through 19
  instances the low side gives exactly 0.5 (the former set gave 0.542).
- `deg_at` was made a module function in the sprint 11 review and is again a closure over its memo inside
  `calibration()` in `scripts/run_d2_pilot_stats.py` since the post-sprint-11 simplification (same memo,
  same nan and zero branches, results unchanged); `flat_metrics` moved to `flybrain.provenance.run_card` (re-exported by
  `sim/spike/log_result.py` for its other callers).
- `split_half` redrawn from results.yaml with the title wrapped (fontsize 7) into
  `data/figures/D2_pilot/d2-pilot-stats-126768f71def861a-redrawn/` and logged to the same run under
  `figures_redrawn` (tag `figures_redrawn`); the first drawing, whose title overflows, is left in place.
- `analysis.handicap.target` (analysis plan step 11) has no caller yet beyond its unit test: it is
  reserved for the registered handicap test (docs/06 `nominal_matched.py`) and is wired when that test is
  written.
