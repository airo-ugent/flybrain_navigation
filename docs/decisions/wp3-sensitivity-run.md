# WP3 record: the random-instance sensitivity run (sprint 11, task 3)

Status: run done 2026-10-10, exit 0 at 05:44. **A smoke of the D2 shape on simulated replay only** (twin
batch 20261009T083448Z, 16 rooms of 30 s; the real pilot session does not exist), two pilot instances per
rung, stand-in operating point; not a result. Authorities: docs/06 principle 6 and section 6 ("any
remaining connectome-dependent choice is declared there, with a sensitivity run in which a random pilot
instance plays the connectome"); docs/04 E3 pilot (D2). Builds on docs/decisions/wp3-openloop-gpu.md (the
sprint 8 GPU pilot `5a875502d72c72ad`, whose stored states are the material here).

## What changed

| Path | Change |
|---|---|
| `scripts/run_openloop_pilot.py` | config `subject` (default `None`: the identity): the instance ranked under the role name "connectome"; `roles()` names the others `<rung>-<id>` and gives an identity instance that is not the subject the subject's rung, so it sits among that rung's nulls; the prediction figure follows the role, not `instances[0]`; MLflow experiment and figure folder follow `cfg.experiment` (`E3-pilot` as before, `D2-pilot` here) |
| `experiments/E3_openloop/sensitivity.yaml` | blocks.yaml with `run_id: d2-sensitivity`, `experiment: D2` and `subject: data/derived/ladder/N5/695045d3bf22fafb` (drawn among the six pilot instances in list order by `numpy.random.default_rng(20261010).integers(6)` = 1) |
| `tests/unit/test_sensitivity.py` | 4 tests: the default subject is the identity; a subject swaps roles with the identity; the rank test then counts the identity as an N5 null (K = 2); sensitivity.yaml differs from blocks.yaml only in run_id, experiment and subject |

The new field enters the config hash, so blocks.yaml now hashes to a new directory (`subject: null`); a
rerun of it would not reuse `5a875502d72c72ad` by path.

## Audit: where the pipeline treated the identity specially

Line numbers at HEAD af5704e (before) and in the working tree (after).

| Where | What | Now |
|---|---|---|
| `scripts/run_openloop_pilot.py:240` (before) | `"connectome" if d["rung"] == "identity"`: the ranked instance chosen by rung | `roles()` (286 to 294), from `subject`; the identity is looked up by rung only for the default |
| `scripts/run_openloop_pilot.py:547` (before) | the figure trace of `names[cfg.instances[0]]` (the first listed instance, which was the identity) while the title quoted `info['connectome']` | the role "connectome" (457) |
| `scripts/run_openloop_pilot.py:61, 263, 556` (before) | MLflow and figure experiment fixed to E3 | from `cfg.experiment` (264, 568) |
| `scripts/run_openloop_pilot.py:479 to 486` | the rank test: `table["connectome"]` against the hard-coded rungs N5, N1, N3c | unchanged: a role label; any instance can hold it. The rung list is fixed in code (a fourth rung needs an edit) |
| `scripts/run_openloop_pilot.py:353, 363` | VPN-to-VPN weights read from `instances[0]` for g_fe; every instance checked equal to it | unchanged: equal by the frozen interface, so the choice of reference does not matter |
| `scripts/run_openloop_pilot.py:373` | device parity on the first instance's first block (the identity, by list order) | unchanged (list order, not identity); declared below |
| `flybrain/openloop/figures.py:37 to 39, 60` | the "connectome" column shaded and labelled | unchanged: follows the role name |
| `scripts/score_closed_loop.py:69 to 87` (sprint 10) | arms "connectome" and "goal" hard-coded; rung arms are the rest, K = 1 each | unchanged: role labels; `experiments/E3_closedloop/closed_loop.yaml:24` maps the arm to an instance path and a pilot state name, so a sensitivity bundle needs only `connectome: [<subject path>, connectome]` and `pilot:` pointing at this run |
| `experiments/E3_closedloop/closed_loop.yaml:26`, `sim/tasks/closed_loop.py:64` | the "goal" arm runs the identity's core with W = 0; default arms connectome, N1, goal | harmless (the core does not reach the command); cosmetic |
| `scripts/run_e6_encoders.py:47, 141` | the H2 floor's changed share measured against the identity's effective weights | structural reference, like the ladder floor; declared below |
| `scripts/run_leak_checks.py` (sprint 11 task 1) | names by `"connectome" if rung == "identity"`; `decide()` reads `per["connectome"]` | `pilot.roles(docs, pcfg.subject)` (review fix): the role follows the pilot's run card; `decide()` reads the role. Not rerun with the subject |
| `scripts/run_d2_pilot_stats.py` (sprint 11 task 2) | pilot directory a constant (`5a875502d72c72ad`) | `--pilot` and `--leak` (review fix; defaults the sprint 8 pilot and its leak checks); the names come from the pilot's stored states, so the roles follow. Not rerun with the subject (no leak-check run on `4d90dae746794547` exists) |
| `analysis/` (rank_test, directional, nominal_adjust, dissociation) | none: they take s_0 and the instance statistics (docs/decisions/wp3-readout-notes.md) | no change |

No function in the open-loop path receives an argument that identifies the connectome; after the change
the identity is special only as the default of `subject`.

## Run

`polite_run -c 4 -m 16G -g 0 -t sensitivity`, 05:32 to 05:44 (12 min). Run `d2-sensitivity-4d90dae746794547`,
`data/derived/openloop_pilot/4d90dae746794547/` (results.yaml, manifest.yaml with 115 hashed outputs,
run_card.yaml; git af5704e, dirty), MLflow "D2-pilot" run `6bda082d81e64482826be3244af41328` (FINISHED,
117 metrics, run card, config, results, manifest, figures), figures
`data/figures/D2_pilot/d2-sensitivity-4d90dae746794547/` (four, light and dark). Log
`$FLYBRAIN_DATA/logs/sensitivity.log`.

Reuse: before the run the 113 state files of `5a875502d72c72ad` (16 blocks x 7 instances and the CPU parity
block) were hard-linked into the new directory under the new role names (states/connectome <- N5-695045,
states/N5-abdbef <- connectome, the rest by name; no copy, 116 KB of new disk). Labels and the front-end
cache were read back. The GPU ran only the g_fe calibration (peak allocation 0.13 GB).

## Outcome against the sprint 8 run

After renaming (old `N5-695045` = new `connectome`, old `connectome` = new `N5-abdbef`):

- **Same shape.** Same top-level keys, same key order and nested shape in every section, same 113 state
  hashes in the manifest (113 of 113 equal), same 115 outputs.
- **Bit-level equal** (exact float equality): information_retained (8 substrates x 9 scored sets),
  I_minus_I_ego, core_nominal_mean_over_blocks, teacher, scored_sets, streams, blocks, the per-block core
  wall in the ledger. The subject's I (nominal -0.0699, T4.1 -0.0630, T4.7-dim-warm -0.0653) is N5-695045's
  in the sprint 8 table, and N5-abdbef's is the connectome's (-0.0681, -0.0721, -0.0771).
- **device_parity**: identical numbers (the stored CPU and GPU block of the identity), instance field now
  `N5-abdbef`.
- **g_fe**: 0.05 again, VPN rate at it 24.3 Hz identical; three other grid points differ in the fourth to
  sixth digit (43.4861 -> 43.4872 Hz at 0.1; 125.718 and 174.27 at 0.5 and 1), the GPU step not being
  bit-reproducible run to run.
- **ledger**: labels read time and GPU peak (6.0 -> 0.13 GB, no states computed) differ, as expected.

The rank test (descriptive, K = 2, smallest p 1/3) changes by design, since the subject and the nulls
changed. Subject N5-695045 against N5 {a9f549, identity}, N1 and N3c:

| label | N5 p (D) | N1 p (D) | N3c p (D) | sprint 8 connectome: N5, N1, N3c p |
|---|---|---|---|---|
| nominal | 1.0 (-0.006) | 1.0 (-0.007) | 1.0 (-0.010) | 0.67, 1.0, 1.0 |
| T4.1 | 0.67 (+0.004) | 1.0 (-0.009) | 0.33 (+0.002) | 1.0, 1.0, 1.0 |
| lit/T4.7-dim-warm | 0.67 (+0.001) | 1.0 (-0.012) | 0.67 (+0.008) | 1.0, 1.0, 0.67 |
| I - I_ego nominal | 1.0 (-0.012) | 1.0 (-0.007) | 1.0 (-0.016) | 0.67, 0.67, 1.0 |
| I - I_ego T4.1 | 0.67 (+0.004) | 1.0 (-0.009) | 0.67 (+0.000) | 1.0, 1.0, 1.0 |

Every core I is below zero out of fold (as in sprint 8), so neither ranking says anything; the point is
that the pipeline ran unchanged with another subject.

## Declared connectome-dependent choices (docs/06 section 6, docs/04 D2)

1. **Leak check (b)** (docs/04 1.9 item 7b): the connectome's goal-decoding R² against each rung median
   decides whether the goal basis is extended. Named by docs/04; uses the connectome's pilot values.
2. **The RE1 positive control** (docs/04 D2): named by docs/04; not run here.
3. **Operating point.** The stand-in (0.06875 mV, 2 Hz) is the connectome's best drive-only point; N5 and N1
   share it in the drive-only grid (docs/decisions/wp1-regime-fallback.md), so it does not hinge on the
   connectome there. With the front end on the best points differ (docs/decisions/wp1-operating-point-frontend.md)
   and the E1 item 4 criterion requires the connectome to pass; docs/04 1.3 fixes the procedure per
   instance. Open with the operating-point decision.
4. **g_fe**: not connectome-dependent. It is calibrated on VPN-to-VPN weights only, equal in every
   instance (checked at line 363), on the first block's nominal currents; this run chose the same g_fe.
5. **Type-level slot** (N3c stand-in): the WP1 floor measures each rung's changed share against the
   identity's effective weights (structure, not responses); N3s and N3t fail it as "too close to the
   connectome". A structural reference by construction of the ladder, not a response; declared, not
   re-run with the subject as reference.
6. **H2 floor of the encoder sets** (`scripts/run_e6_encoders.py:141`): changed share against the
   identity's weights; structural, as item 5.
7. **SESOI**: from rung medians and N6 only (docs/04 section 1); no connectome value. In a sensitivity run
   the identity is one of the subject rung's nulls and enters that median.
8. **Device parity** (the D1 engine row): checked on the first listed instance, the identity. A check of
   the engine, not a design choice; a random instance would serve equally.
9. **Closed loop**: the goal arm runs the identity's core with a zero readout (no effect on the command).

## Stand-ins in force (open PI decisions, not pre-empted)

Poisson background 2 Hz at gain 0.06875 mV, band 0.5 to 5 Hz, g_fe 0.05 from the pilot (30 Hz target),
ties_fixed, no synapse threshold, histamine excitatory, s = 1, units off, N3c as the type-level rung
(change share 0.82 beside it), teacher at 1,024 samples with the 0.9 bar, g_hat zeroed where its
out-of-fold R² <= 0, the GPU engine step with rate-level parity, the 16-room batch 20261009T083448Z with its
renders and caches as the pilot material, the sprint 8 GPU pilot `5a875502d72c72ad` and its stored states as
the pilot results.

## Open for the PI

- Whether the subject's rung swap is the registered form: the identity takes the subject's place among
  that rung's nulls (here N5), keeping K per rung.
- How many random subjects the Stage 1 sensitivity run uses (one here) and whether it also covers the
  closed-loop subset (the bundle is configuration-only, not run).
- Items 3, 5 and 8 above: whether they are declared as connectome-dependent or argued away.

## Stale directories left in place

`data/derived/openloop_pilot/stale-a1a1aa2675862a68` (partial, 4.2 GB, sprint 8), `361533f973205254`
(sprint 7 CPU), `c72bfc882fb4fcfb` and `fcc45f8d1ec152b8` (earlier pilots). The new directory's states are
hard links into `5a875502d72c72ad`; deleting either directory leaves the other intact.
