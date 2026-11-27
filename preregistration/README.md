# Preregistration skeleton (OSF Stage 1, Paper A)

Status: **skeleton, nothing registered** (sprint 11, 2026-10-10). Every value here is a stand-in for an
open PI decision, a measurement on a **smoke of the D2 shape on simulated replay only** (the real pilot
session does not exist), or not measured. Nothing here is a D2 outcome. The sprint 11 fields come from
three runs, all on the sprint 8 pilot's stored states at K = 2 per rung: task 1 leak checks (D2-pilot
b89691c9017945c7b0519abbdeed94aa), task 2 pilot statistics (f0ed2ec46b41453d967e57a187352782,
docs/decisions/wp3-d2-stats.md) and task 3 sensitivity run (6bda082d81e64482826be3244af41328).
Authorities: docs/04 sections 1.2 to 1.11 and E3, docs/06 section 6 (what the registration hashes in at
lodging) and section 2.1, docs/01 sections 4.2, 7.4, 10 and 11.

## Conventions

Each registered quantity is a named YAML field with:

- `rule`: the plan's rule and any threshold the plan itself fixes, with its section;
- `value`: the number (or list), or `null`;
- `status`: `"[stand-in] sprint N (run ...)"` for a stand-in or a smoke value, `"[not measured: needs <what>]"`, or `"plan"` when the plan text itself fixes the value.
  `[verify]` marks a fact not traced to a record.

Lodging (docs/04 1.11, docs/06 section 6): Stage 1 by mid-March 2027, after D2 and the label-only checks
on the main phase-1 recordings, before any E3, E4 or E6-A main-run data; analysis code tagged
`prereg-v1`; embargoed until the Paper A preprint. Deviations after lodging are dated amendments in
`deviations.md`.

## Files

| File | Holds |
|---|---|
| `a_priori_targets.yaml` | the quantities docs/04 1.3 fixes before task data (operating point, g_fe, s, readout constants, label lag), instance counts, the type-level slot and floor table, the pilot scene and seed lists |
| `sesoi.yaml` | Δ, Δ_2, the reliability rule and cap, replay lengths, closed-loop episode count, condition entry, minimum target variance, teacher noise ceiling, H2 entry floor, closed-loop floor |
| `leak_thresholds.yaml` | leak checks (a) to (c) of docs/04 1.9 item 7, the extended goal basis, the echo-state and readout-sanity thresholds |
| `z_prior.yaml` | the registered prior on z for the D2 forecast, and the forecast itself |
| `handicap_calibration.yaml` | the E3 step 4 handicap, its null calibration in both directions and the result |
| `outcome_skeletons.md` | the five outcome classes per confirmatory rung, with the docs/04 and docs/01 section 11 wording |
| `analysis_plan.md` | the ordered analysis functions, each with its docs/04 rule |
| `deviations.md` | the deviations and amendments the decision records declare, dated |

## What the registration hashes in, and where it sits here

| Item (docs/06 section 6; docs/04 1.11) | File, field |
|---|---|
| A priori targets | `a_priori_targets.yaml` |
| SESOI Δ (and Δ_2) | `sesoi.yaml: delta, delta_2` |
| Type-level slot | `a_priori_targets.yaml: type_level_rung` |
| Reliability cap | `sesoi.yaml: reliability_rule, replay_length_factor` |
| Minimum target variance | `sesoi.yaml: min_target_variance` |
| H2 floor (median pilot N1 and N3s) | `sesoi.yaml: h2_entry` |
| Closed-loop floor (N1 and the type-level rung) | `sesoi.yaml: closed_loop_floor` |
| Handicap calibration | `handicap_calibration.yaml` |
| Leak checks and extended goal basis | `leak_thresholds.yaml` |
| Teacher noise ceiling | `sesoi.yaml: teacher_noise_ceiling` |
| Forecast | `z_prior.yaml: forecast` |
| Pilot scene and seed lists (never in a confirmatory test) | `a_priori_targets.yaml: pilot_scenes, pilot_instances` |
| Generator commit, floor table, all hashes, instance counts | `a_priori_targets.yaml: ladder` |
| Analysis scripts | `analysis_plan.md` (tag `prereg-v1` at lodging) |
| D2 outcomes | `docs/decisions/d2-note-draft.md` (draft) |
| Declared connectome-dependent choices, with the random-instance sensitivity run | `a_priori_targets.yaml: connectome_dependent_choices` |
| Disclosed pilot | `docs/decisions/d2-note-draft.md` |
| Descoping cuts made at D2 (order of docs/01 section 10) | `a_priori_targets.yaml: descoping` |
| Twin fidelity gate (docs/04 1.10) | `a_priori_targets.yaml: twin_gate` |

## Stand-ins in force (open PI decisions; none registered)

Poisson background 2 Hz at gain 0.06875 mV; band 0.5 to 5 Hz; g_fe 0.05 from the pilot (30 Hz target);
ties_fixed; no synapse threshold; histamine excitatory; s = 1; LPi and Li units off; N3c as the
type-level rung with its change share (0.823) beside it; teacher at 1,024 samples with the 0.9 noise
ceiling bar; g_hat zeroed where its out-of-fold R² is at or below zero; the GPU engine step with
rate-level parity; the 16-room batch 20261009T083448Z with its renders and caches as the pilot material;
the sprint 8 GPU pilot `5a875502d72c72ad` and its stored states as the pilot results.
