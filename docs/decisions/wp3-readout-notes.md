# WP3 record: readouts and statistics, interpretations of docs/04 and docs/05

Status: recorded 2026-10-07 (sprint 5, task 5). Authorities: docs/05 sections 5.2 and 6.1 to 6.4,
docs/04 sections 1.2, 1.3, 1.8, 1.13 and E3, docs/06 section 6. No data run yet: the modules wait for the
pilot replay. Open items for the PI at the end.

## What exists

| Module | Content |
|---|---|
| `flybrain/readout/features.py` | `filter_rates` (tau_r = 50 ms of robot time, decay exp(-s dt / tau_r), spikes per model second), `standardiser` (training mean, max(SD, 1 Hz)), `lag_pairs` (x(t + l) with e(t), within scene blocks) |
| `flybrain/readout/ridge.py` | `block_folds`, unclipped `r2`, `ridge_path` (all 17 lambdas from one eigendecomposition, bias unpenalised), `fit`/`predict` (RO-lin), `nested_cv` (5 outer and 4 inner scene-block folds), `information_retained` |
| `flybrain/readout/goal.py` | `goal_features` f_c, `fit_linear_law`/`linear_law` (twist-free law), `fit_g_hat`/`g_hat` (cross-fitted HistGradientBoostingRegressor), `e_perp`, `command` (u_goal + W'x + b, v_y = kappa_c omega), `n_params` = 2(N_DN + 1) |
| `analysis/rank_test.py` | `rank_p` (ties against the connectome; `midrank=True` for H2), `lower_p` (descriptive lower tail), `effect` (z, percentile, D), `holm` |
| `analysis/directional.py` | `holds` (above the 80th percentile, K = 49), `drop_from_nominal`, `reliable` (noise SD < 25% of max(null SD, Delta)) |
| `analysis/nominal_adjust.py` | `ego_corrected` (mean over conditions of I - I_ego), `error_ratio`, `deming`, `in_band`, `loo_residuals`, `loo_quadratic_residuals` (sensitivity), `adjust` (the one rule) |

No function takes an argument that identifies the connectome (docs/06 principle 6): the analysis
functions take the statistic s_0 and the instance statistics, and the connectome's role is only its
position in the arrays the caller passes.

Tests (synthetic, known answers): tests/unit/test_readout_features.py, test_readout_ridge.py,
test_readout_goal.py, test_analysis_rank_test.py, test_analysis_directional.py,
test_analysis_nominal_adjust.py; 43 tests. Examples: a planted linear readout gives I > 0.999; signal
and noise of equal variance give R² 0.5 per output; pure noise gives I near 0 with lambda at 100 or
more; p = 5/100 with four instances above at K = 99; minima 0.01, 0.02, 0.025 and 0.048 at K = 99, 49,
39 and 20; Deming at ratio 1 equals orthogonal regression from an SVD; a point 0.1 off the line gets an
LOO residual of 0.1. Scale check (scratch, not a registered run): nested CV on 60,000 samples by 1,300
features (40 blocks) takes 14 s under the 8-core cap.

## Interpretations (design choices where the plan is silent)

1. **Folds.** Fold = rank of the scene-block id among the sorted unique ids, modulo k; inner folds apply
   the same rule to the outer-training blocks. No seed, so every instance gets identical folds.
2. **Lambda.** One lambda per outer fold for both outputs (v_x and omega), chosen by the summed squared
   inner held-out error over both outputs; ties go to the larger lambda. docs/04 1.3 says "per instance
   and outer fold" without saying per output.
3. **Standardisation** uses the samples each fit sees (inner-training for inner folds, outer-training for
   the outer refit). The bias is not penalised (docs/05 6.4 formula).
4. **I** is the R² of the pooled outer-fold predictions (SS_tot about the pooled mean), mean over v_x
   and omega (docs/04 1.8 and E3 step 1).
5. **Filter** starts from r-bar = 0; row t holds r-bar(t + dt). Sampling to the sync period and the
   label lag in samples are the caller's.
6. **g_hat.** One HistGradientBoostingRegressor per output and fold at scikit-learn defaults,
   random_state 0, folds by the rule in item 1 (five); out-of-fold predictions on the teacher data,
   and the mean of the five fold models on new data.
7. **Rank effect sizes.** z with the sample SD (ddof 1); percentile = share of instances below s_0, a
   tie counting one half.
8. **Directional criterion.** numpy's linear 80th percentile and a strict "exceeds"; at K = 49 this means
   beating at least 40 of 49 instances.
9. **Deming adjustment.** Residuals are vertical (I_deg minus the line at the point's I_nom). The band is
   the rung instances' 5th to 95th nominal percentile, connectome excluded; it decides only whether the
   rule applies. Inside it the LOO fits use the whole connectome-plus-rung set. Error ratio =
   (1 - rel_deg) var_deg / ((1 - rel_nom) var_nom).
10. **Holm** sits in rank_test.py (step-down, monotone, capped at 1).

## Not written yet (later sprints)

leak_checks.py (including the extended goal basis), nominal_matched.py and the handicap, equivalence.py,
outcomes.py, RO-bio, RO-all, the low-rank transfer readout for H2, feature sampling at the sync period,
MLflow logging of readout runs. docs/06 places the information retained under `flybrain/metrics/`;
it sits in `flybrain/readout/ridge.py`, next to the solver it uses, and `flybrain.metrics` re-exports it
(2026-10-08).

## Open for the PI

- **Linear-law lambda.** docs/05 6.4 calls the twist-free law a ridge regression without a lambda;
  `fit_linear_law` takes it as an argument (a fixed small value, or the same nested CV).
- **g_hat hyperparameters** (design): scikit-learn defaults now; register them, or a small fixed grid.
- **Lambda per output or shared** (item 2) and the tie direction.
- **Deming fit set** (item 9): whole connectome-plus-rung set, or only the in-band members.
- **Percentile definition** for the directional criterion (item 8): interpolated 80th percentile or
  a count rule (at least 40 of 49 below).
