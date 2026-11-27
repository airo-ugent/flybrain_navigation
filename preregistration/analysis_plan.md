# Analysis plan (Stage 1, Paper A)

Skeleton, nothing registered (sprint 11). The order in which the confirmatory analysis runs, one function
per step, each with the docs/04 rule it implements; docs/04 is the authority, docs/06 section 6 names the
modules. Code is tagged `prereg-v1` at lodging; a step marked "not written" has no code yet. Modules
marked "sprint 11" were written by sprint 11 tasks 1 and 2 and passed the sprint 11 review
(docs/status/progress.md). No function takes an argument that identifies the connectome (docs/06 principle 6): the caller passes
the connectome's value as s_0 beside the rung values, and the run configuration (`subject`) decides which
instance holds that role.

## 1. Target and features (per instance, condition and arm)

| # | Function | Rule |
|---|---|---|
| 1 | `flybrain.readout.goal.goal_features`, `fit_g_hat`, `e_perp` | docs/04 1.6: e = y − y_free, e⊥ = e − ĝ(f), ĝ cross-fitted once on teacher data over scene-block folds, frozen |
| 2 | `flybrain.readout.features.filter_rates`, `standardiser`, `lag_pairs` | docs/04 1.3, 1.13: τ_r = 50 ms robot time, max(SD, 1 Hz), label lag ℓ |
| 3 | `flybrain.readout.ridge.nested_cv`, `information_retained` | docs/04 E3 step 1, 1.8: five outer folds by scene block, four inner choosing λ from 17 values, unclipped R² of pooled outer predictions, mean over v_x and ω |

## 2. Gates before any statistic

| # | Function | Rule |
|---|---|---|
| 4 | `analysis.leak_checks.pipeline_check` (sprint 11 task 1) | docs/04 1.9 item 7a: refit R² under T4.4, RE0 below 0.01 for the connectome and every rung median, both arms, else Stage 1 is blocked |
| 5 | `analysis.leak_checks.goal_r2`, `extended_goal_features`, `e_on_goal_r2`, `goal_leak`, `goal_verdicts` (sprint 11 task 1) | docs/04 1.9 item 7b: goal decoding against each rung median, margin Δ; extended basis once; then goal-confounded (class 5) |
| 6 | `analysis/regime_report.py` (not written) | docs/04 1.3: a rung with over 10% of instances out of band differs in regime; secondary H1 on in-band instances |
| 7 | echo state per condition (`flybrain.core.regime_check.echo_state`) | docs/04 1.9 item 4: failing conditions flagged; secondary H1 on conditions passed by the connectome and 95% of each family |

## 3. The H1 open-loop statistic (E3 steps 2 to 4; E4 for the real arm)

| # | Function | Rule |
|---|---|---|
| 8 | `analysis.nominal_adjust.ego_corrected` | docs/04 1.9 item 7c, E3 step 2: I − I_ego per instance and condition; I_deg the mean over entering H1 conditions, I_nom on nominal states |
| 9 | `analysis.nominal_adjust.in_band` | docs/04 E3 step 3: the connectome inside the rung's 5th to 95th nominal percentile |
| 10 | `analysis.nominal_adjust.error_ratio`, `deming`, `loo_residuals`, `adjust` | docs/04 E3 step 3: leave-one-out Deming residuals of I_deg on I_nom, ratio from the D2 test-retest reliability, the connectome's residual ranked; `loo_quadratic_residuals` as sensitivity |
| 11 | `analysis.handicap.target`, `gaussian`, `subsample`, `level_for` (sprint 11 task 2; docs/06 names it `nominal_matched.py`) | docs/04 E3 step 4: outside the band, the registered handicap brings the higher-nominal side to the other's level; decides only if the D2 calibration passed both ways, else unresolved |
| 12 | `analysis.rank_test.rank_p`, `effect` | docs/04 1.2: p = (1 + #{s_k >= s_0}) / (K + 1), ties against the connectome; z, percentile, D, null histogram |
| 13 | `analysis.rank_test.holm` | docs/04 1.2: Holm at α = 0.05 over N1 and the type-level rung, per arm |
| 14 | `analysis.sesoi.d_interval` (sprint 11 task 2; docs/06 names it `equivalence.py`) | docs/04 1.2: 90% bootstrap interval of D (scene blocks and instances) against ±Δ |
| 15 | `analysis.rank_test.lower_p` | docs/04 1.2 class 4: descriptive lower-tail rank p |
| 16 | `analysis.sesoi.outcome_class` (sprint 11 task 2); abstract writer not written (docs/06 `outcomes.py`) | docs/04 1.2, E3 "H1 decision": one class per rung by precedence, intersected over arms; abstract from the per-rung vector (preregistration/outcome_skeletons.md); depends on step 5: a rung goal-confounded under leak check (b) is unresolved (`confounded`, read from the leak-check results by scripts/run_d2_pilot_stats.py `--leak`) |

## 4. Closed loop (E3 closed-loop criterion)

| # | Function | Rule |
|---|---|---|
| 17 | `analysis.directional.statistic` | mean pSPL over the H1 conditions, adjusted as in step 10 within the band, at the handicap level outside |
| 18 | `analysis.directional.criterion`, `holds` | connectome above the rung's 80th percentile, K = 49 each; directional, not a rank test |
| 19 | `analysis.directional.drop_from_nominal` | each instance's drop from nominal reported beside it |
| 20 | `analysis.directional.split_half_noise_sd`, `episode_count`, `reliable` | docs/04 1.2: 30 episodes, raised until noise SD < 25% of max(null SD, Δ), at most 90 |
| 21 | `analysis.directional.beats_goal` | docs/04 E3 pilot: the closed-loop floor (median pilot N1 and type-level instances against u_goal alone) |

## 5. Reported with every H1 result

| # | Function | Rule |
|---|---|---|
| 22 | `analysis/ladder_gap.py` (not written) | docs/04 E3: rung medians and the connectome on the N5-to-N6 axis; G_r when I_0 − median_N5 > Δ |
| 23 | `analysis/core_value.py` (not written) | docs/04 E3: dI_N6 and dI_ref, governing "retains more" |
| 24 | `analysis/proxy_check.py` (not written) | docs/04 E3 secondary: rung-centred Spearman over N1 and type-level instances, disattenuated, at least 0.5 |
| 25 | wiring diagnostics (not written) | docs/04 1.9 item 6: regression on reachability and summed effective weight |

## 6. H2 (E6-A), if the D2 entry rule passed

| # | Function | Rule |
|---|---|---|
| 26 | reduced-rank transfer readout (not written) | docs/04 E6-A: rank 2 to 4 by inner CV, both directions, X the mean; within-modality R² as the nominal covariate (steps 9 to 11) |
| 27 | `analysis.rank_test.rank_p(midrank=True)`, `holm` | Holm over N1 and N4s, mid-ranks, both arms |
| 28 | `analysis.sesoi.d_interval` with Δ_2 | N3s equivalence within ±Δ_2 under the per-injection-set floor |

## 7. D2 only (pilot; never on confirmatory data)

| # | Function | Rule |
|---|---|---|
| 29 | `analysis.sesoi.sesoi` (sprint 11 task 2) | docs/04 1.2 |
| 30 | `analysis.reliability.split_half_reliability`, `replay_length` (sprint 11 task 2; docs/06 `equivalence.py`) | docs/04 1.2 |
| 31 | `analysis.reliability.target_variance`; teacher noise ceiling in `flybrain.teacher.labels.noise_ceiling`; condition entry not written | docs/04 E3 pilot |
| 32 | `analysis.handicap.calibration` (sprint 11 task 2) | docs/04 E3 step 4 |
| 33 | `analysis.sesoi.forecast` (sprint 11 task 2; docs/06 `outcomes.py`) | docs/04 E3 pilot, preregistration/z_prior.yaml |
| 34 | `scripts/run_openloop_pilot.py` with `subject:` set (sprint 11 task 3, `experiments/E3_openloop/sensitivity.yaml`) | docs/04 E3 pilot, docs/06 principle 6 |

## Not in Stage 1

`analysis.dissociation` (H3, E5) belongs to the Paper C registration; `select_robot_null.py` to Amendment 1
(before E7-lite); `sim2real.py` to Stage 2.
