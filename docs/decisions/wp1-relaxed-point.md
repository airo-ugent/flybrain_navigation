# WP1 record: the relaxed regime criterion and the operating point at g_fe 0.05 (sprint 27, PI decision 20)

Status: 2026-10-13. **Implements PI decision 20 of 2026-10-13 (docs/decisions/pi-decisions-2026-10-12.md).
A decision, not yet the OSF registration: every number here, and every number the runs below give, is a
smoke until the registration note is filed.** This record was started before the runs: the code and the
configs are changed and checked on the CPU; the two run sections at the end were filled after the GPU 0
runs of 2026-10-13 (regime check, gates (b) to (d); gate (a) cited).

## The decision

The regime criterion is relaxed and the operating point moves from g_fe 0.0125 (decision 1, the sprint 24
sweep: docs/decisions/wp1-operating-point-sweep.md) to **g_fe 0.05** (the old stand-in's value, VPNs
about 18 Hz), Poisson gain 0.06875 mV, rate 1 Hz into every core neuron, the deterministic GPU step
(decision 3), seed 0:

- **band 0.5 to 10 Hz for every superclass** (was 0.5 to 5 Hz); at least 80% of superclasses in band, as
  before;
- **under 2% of core neurons above 100 Hz** (was 1%).

The reason, for the registration note: the gates and the registered criterion pull apart along the visual
gain. At decision 1's g_fe 0.0125 the connectome passed the criterion but gates (b) to (d) failed
(sprint 26, docs/decisions/wp1-gates-at-point.md); at g_fe 0.035 and 0.05, where the visual drive is
nearer the old 30 Hz target, the registered criterion fails the connectome. The per-superclass form
(sensory-like superclasses to 30 Hz) was offered and not taken. Sprint 27 reruns the regime check at 19
per rung and gates (a) to (d) at the new point on the deterministic step before anything else runs there.

## Candidate relaxations, scored on the stored sweep rates

Scored at the decided drive point (0.06875 mV, 1 Hz) on the stored rate arrays of the sprint 24 coarse
pass (`E1_regime_check/1aaf6de82e48ba9c`, `48bd02f6a6d97301`, `6e79d67039119f98`, `c7c86c9c1e3da5d4`;
the connectome and seeds 0 to 2 of N5, N1 and N3c, 10 networks per g_fe; read only). Each cell: the
connectome's superclasses in band of 25 and its verdict; then the networks passing of 10. The decisions
file holds the table's outcome in prose, not the table; this table was **recomputed here** from the
stored rates (a scratchpad script with `point_summary`'s rule: superclass mean in [lo, hi], in-band share
at least 80%, share above 100 Hz strictly under the bar), and it reproduces every number the decision
quotes. The definition of "sensory-like" in row E is this record's (the decision does not give it):
`visual_projection`, `visual_centrifugal`, `efferent_ascending`, `sensory_ascending` and their `_tbc`
forms to 30 Hz, the rest 0.5 to 5 Hz, bar 1%.

| Candidate | g_fe 0.0125 | 0.025 | 0.035 | 0.05 |
|---|---|---|---|---|
| A registered: 0.5 to 5 Hz, under 1% | 23/25 pass; 10 of 10 | 19/25 fail; 9 of 10 | 19/25 fail; 6 of 10 | 19/25 fail; 1 of 10 |
| B the bar alone: 0.5 to 5 Hz, under 2% | 23/25 pass; 10 of 10 | 19/25 fail; 9 of 10 | 19/25 fail; 8 of 10 | 19/25 fail; 4 of 10 |
| C the band alone: 0.5 to 10 Hz, under 1% | 24/25 pass; 10 of 10 | 23/25 pass; 10 of 10 | 22/25 fail; 6 of 10 | 22/25 fail; 2 of 10 |
| **D chosen: 0.5 to 10 Hz, under 2%** | 24/25 pass; 10 of 10 | 23/25 pass; 10 of 10 | **22/25 pass; 10 of 10** | **22/25 pass; 10 of 10** |
| E per superclass: sensory-like to 30 Hz, under 1% | 24/25 pass; 10 of 10 | 22/25 pass; 10 of 10 | 22/25 fail; 6 of 10 | 22/25 fail; 2 of 10 |

At g_fe 0.05 under D the connectome has 22 of 25 superclasses in band and 1.65% of neurons above 100 Hz;
out of band are `visual_projection` (18.3 Hz), `efferent_ascending` (23.2 Hz) and `descending_neuron_tbc`
(0.25 Hz). Across the ten networks at 0.05 the share above 100 Hz is 0.98 to 1.67% and the VPN mean 18.2
to 21.9 Hz. The bar alone (B) and the band alone (C) each leave the connectome failing at 0.05, as the
decision says.

**Drive-alone caveat at the new point.** In the sweep, the Poisson drive plus the front end with no
recurrence gave 23 of 25 superclasses in the 0.5 to 5 Hz band and 0.83% above 100 Hz at g_fe 0.05,
0.06875 mV, 1 Hz (wp1-operating-point-sweep.md, coarse table). The drive-alone rates were not stored, but
widening the band cannot take a superclass out of it and the bar only rises, so the drive alone passes the
relaxed criterion too: **the point is still a drive-alone pass**, and 88.7 to 92.1% of every network's
neurons fired exactly at the drive-alone rate at its best point there. The weak-drive caveat of decision 1
(VPNs about 5 Hz) no longer applies; the relaxed criterion is the caveat that replaces it.

## What changed where

| Path | Change | Lines before, after |
|---|---|---|
| `flybrain/core/criteria.py` | `REGIME_MAX_FRAC_ABOVE` 0.01 to 0.02, with a comment naming decision 20 and the reason | 6, 11 |
| `flybrain/core/regime_check.py` | module and `best_point` docstrings follow the constant and name decision 20 (no code change; `point_summary` and `best_point` read the constant) | 139, 140 |
| `flybrain/viz/figures.py` | module and `rate_histogram` docstrings follow the constant; the printed bar already came from it | 686, 688 |
| `scripts/run_regime_check.py` | `BAND_NOTE` names decision 20 and prints the bar from the constant (no "placeholder"); new `DECISION_20_BAND_HZ` and `band_label(band)`; the two "band placeholder" figure titles and `fe_stand_ins` print the configured band; the g_fe stand-in names decision 20 | 1476, 1525 |
| `experiments/E1_engine_gate/regime_registered_19.yaml` | `band_hz` [0.5, 10.0], `g_fe` 0.05, header for decision 20 with the two caveats; the 24-point grid kept, the point read at 0.06875 mV, 1 Hz | 45, 50 |
| `experiments/D1_gates/gates_abcd_30_registered.yaml` | `g_fe_grid` [0.05], header for decision 20 and decision 22's gate (c) scorer | 65, 70 |
| `tests/unit/test_registered_point_configs.py` | the header test splits decision 20's configs (regime, gates) from decision 1's (gate (a), pilot, seed sweep, closed loop); new `test_relaxed_criterion`; the regime and gates tests read g_fe 0.05 and the 0.5 to 10 Hz band | 99, 150 (13 tests) |
| `tests/unit/test_d1_gates.py` | `test_point_note_follows_the_config_header` expects the gates note to name decision 20 of 2026-10-13 (the note is read from the config header); one line, beside the decision 22 task's edits in the same file | unchanged |
| `docs/decisions/wp1-registered-point-configs.md` | decision 20 update, new hashes in rows (a) and (b) | |

New config hashes (`RunConfig.config_hash`): regime `0fe96c341638a3cfce1e0bfa0ea3e8f8646e9b86b847a72c0d832b5e526c5f29`
(was `b07e453f...`), gates `f14cdee22051444b095daa0eb38e05609d3c381d8bebfa9f83e27a05eed4def8` (was
`fc45ca2e...`). Before the runs of 2026-10-13 neither appeared in any manifest or run card under
`data/derived/`; the run cards of `E1_regime_check/b3a82b2897e05a5b` and `D1_gates_bcd/76fdfe33ce4ae89c`
now carry them. The run_ids are kept.

Effects of the constant beyond these files: every regime verdict and best point computed from now on
uses the 2% bar, including any rerun of an older config (its band stays 0.5 to 5 Hz). Stored results keep
their 1% verdicts and their `band_note` ("placeholder"). No test asserted the 1% bar or the 5 Hz band
directly; the unit tests that score points use shares far from either bar (0.2, 0.05, 0).

Left as they were (outside this task's area): the pilot, seed-sweep and closed-loop configs at g_fe
0.0125; the fixed stand-in lists of `scripts/gpu_step_shape_spread.py`, `scripts/run_d2_pilot_stats.py`
and `scripts/map_shiu_predictions_malecns.py` (they describe the old-point runs: "band 0.5 to 5 Hz");
`scripts/run_d1_gates.py` (decision 22's scorer, another task).

## Regime check at 19 per rung

**Smoke, not yet the OSF registration: every number in this section is a smoke until the registration
note is filed.**

| Item | Value |
|---|---|
| Config | `experiments/E1_engine_gate/regime_registered_19.yaml`, hash `0fe96c34…` (as listed above; the run card's `config_hash` equals it) |
| Output | `data/derived/E1_regime_check/b3a82b2897e05a5b/` (results.yaml, run_card.yaml, manifest.yaml, 58 rate arrays; 112 MB) |
| Run, MLflow | `e1-regime-registered-19-smoke-frontend-b3a82b2897e05a5b`, MLflow E1-regime `466623c42af348ca8175b1130a3cc6f3` |
| Figures | `data/figures/E1_regime/e1-regime-registered-19-smoke-frontend-b3a82b2897e05a5b/` (472 files, 39 MB) |
| Log | `~/data/flybrain/logs/regime-registered-19.log` |
| Git | efeae78, dirty (the sprint 27a edits listed under "What changed where"; they were committed as 18f97b2 while the run was going) |
| Band note in results.yaml | "band 0.5 to 10 Hz (PI decision 20), bar 2% above 100 Hz" |

Relaxed criterion (decision 20): at least 80% of the 25 superclasses in 0.5 to 10 Hz and under 2% of core
neurons above 100 Hz; the connectome must pass and each rung needs 18 of 19. Read at the decided point,
0.06875 mV and 1 Hz, from results.yaml (a scratchpad script, read only). Cells read "decision 20 point;
sprint 26 point" (g_fe 0.0125, `E1_regime_check/d3e12b6885b2f85b`, scored there under the registered
0.5 to 5 Hz band and 1% bar). DN pool = `dn_rate_hz`; VPN = `vpn_rate_hz`.

| Network | Passing at the point | In band (of 25) | Above 100 Hz | VPN mean | DN-pool mean | At the drive-alone rate (best point) | Echo state |
|---|---|---|---|---|---|---|---|
| Connectome | **pass**; pass | 22; 23 | 1.65%; 0.51% | 18.3; 4.6 Hz | 8.35; 3.88 Hz | 90.7%; 95.0% | fail (0 of 24 points) |
| N5 (19) | **19 of 19**; 19 of 19 | 23; 23 | 0.97 to 1.00%; 0.04 to 0.05% | 20.6 to 21.9; 5.2 to 5.3 Hz | 5.22 to 6.27; 1.78 to 2.24 Hz | 89.7 to 91.2%; 94.5 to 94.7% | fail everywhere |
| N1 (19) | **19 of 19**; 19 of 19 | 22 or 23; 23 | 1.07 to 1.14%; 0.06 to 0.07% | 19.4 to 20.4; 5.0 to 5.2 Hz | 6.43 to 7.95; 2.13 to 2.97 Hz | 88.9 to 90.5%; 94.8 to 96.5% | fail everywhere |
| N3c (19) | **19 of 19**; 19 of 19 | 21 or 22; 23 or 24 | 1.63 to 1.70%; 0.49 to 0.54% | 18.2 to 18.3; 4.6 to 4.8 Hz | 9.80 to 10.64; 4.38 to 5.10 Hz | 89.2 to 90.2%; 94.3 to 94.7% | fail everywhere |
| Drive + front end alone (no recurrence) | **passes**; passes | 23; 24 | 0.83%; 0.04% | 19.5; 4.6 Hz | 1.02; 1.02 Hz | 100% by construction | n/a |

- **Verdict under the relaxed criterion: pass.** The connectome passes and N5, N1 and N3c pass 19 of 19
  each at the point. The connectome's out-of-band superclasses at the point are `efferent_ascending`
  (23.2 Hz, 8 neurons), `visual_projection` (18.3 Hz) and `descending_neuron_tbc` (0.25 Hz, 2 neurons),
  computed here from the stored rate array. These are the three the sweep table above predicts, and the
  connectome's 22 of 25 and 1.65% reproduce the decision's numbers on the deterministic step.
- **It is still a drive-alone pass.** The drive alone passes at 1, 2, 3 and 5 Hz (23 of 25 in band, 0.83%
  above 100 Hz at 1 Hz), and 88.9 to 91.2% of every network's neurons fire exactly at the drive-alone rate
  at its best point (the best point is 1 or 2 Hz, so that column is not always at the decided point).
  N3c is the closest to the bar (1.70% above 100 Hz, 21 of 25 in band at worst, against 20 needed).
- **Echo state passes at 0 of 1,392 points** (58 networks by 24 grid points), as at the sprint 26 point.
  Its rule stays open.
- The `best_shift` figure compares the front-end grid on 0.5 to 10 Hz with the stored drive-only grid
  (`2a19c51dce393345`) on 0.5 to 5 Hz; results.yaml records the drive-only band
  (`grid.<net>.drive_only.band_hz` = [0.5, 5.0]) and the figure says the two shares are not comparable.
  The drive-only grid was not rerun.

## Gates (a) to (d)

**Smoke, not a gate decision and not yet the OSF registration: every number in this section is a smoke
until the registration note is filed.**

### Gate (a): not rerun, cited

The operating point does not enter gate (a) (front end only). The sprint 26 run stands:
`data/derived/D1_gates/d1-sampler-registered-smoke-20261012-2031/`, MLflow D1-stimuli
`93f16b6bc21049d1a438bfefcfe1db8e`, config `experiments/D1_gates/through_sampler_registered.yaml`
(wp1-gates-at-point.md): median DSI 0.313 eye R through the sampler, **ratio 1.084** against lattice-direct
flyvis and 0.999 against the same directions without the sampler. **Passes (provisional)** against either
reference; which reference counts is still open.

### Gates (b) to (d): what ran

| Item | Value |
|---|---|
| Config | `experiments/D1_gates/gates_abcd_30_registered.yaml`, hash `f14cdee2…` (the run card's `config_hash` equals it) |
| Output | `data/derived/D1_gates_bcd/76fdfe33ce4ae89c/` (results.yaml, rates.npz, manifest.yaml, run_card.yaml; 1.1 MB) |
| Run, MLflow | `d1-gates-bcd-30-registered-smoke-76fdfe33ce4ae89c`, MLflow D1-gates `c9d2bde8c8264ca297bc7ec04ab997a6` |
| Figures, movies | `data/figures/D1_gates/d1-gates-bcd-30-registered-smoke-76fdfe33ce4ae89c/` (15 MB); `data/animations/D1_gates/d1-gates-bcd-30-registered-smoke-76fdfe33ce4ae89c/` (7 movies, 2.8 MB) |
| Log | `~/data/flybrain/logs/d1-gates-registered.log` (appended after the sprint 26 run's lines; this run starts at the line stamped 2026-10-13T12:20:25) |
| Git | 18f97b2, dirty (sprint 28 teacher files only; none on the gates path) |
| Point | g_fe 0.05 (VPNs alone 23.9 Hz in the run's calibration), Poisson 1 Hz at 0.06875 mV, deterministic uncompiled GPU step, seed 0; `operating_point.note` "decided point (PI decision 20 of 2026-10-13), not yet the OSF registration" |
| Gate (c) scorer | decision 22: a raise is the group's population mean rate change over its own 300 ms lead-in above 2 SD of that lead-in; no one-spike floor (results.yaml carries no `margin_floor_hz`) |

### Gates (b) to (d) against the two earlier points

Cells read "**decision 20 point**; sprint 26 point; old point". The sprint 26 point is
`D1_gates_bcd/cda76540b76cf8cf` (g_fe 0.0125, Poisson 1 Hz, deterministic step, wp1-gates-at-point.md).
The old point is `D1_gates_bcd/0ab525d54ba5f3d9` (sprint 23, g_fe 0.05, Poisson 2 Hz, VPNs alone 24.7 Hz,
compiled step; wp1-loom-gates-controls.md): the only earlier run at g_fe 0.05 with these stimuli,
controls, 30 trials and instances. Same instances, trials, stimuli and controls in all three.
Both earlier runs were scored with the one-spike floor; dropping it (decision 22) changes no gate (c)
cell in either. In the old run every 2 SD margin lies above the floor (MDN 0.99 to 1.46 Hz against
0.24 Hz). In the sprint 26 run only MDN sat on the floor: there the margin becomes 0 Hz under decision 22,
and MDN is raised in 100% of trials either way (the gate (c) task's read-only rescore,
wp1-loom-gates-controls.md). Hygiene through the sampler is identical to sprint 26 (recede energy ratio
1.000 at 41.25 deg, translate 1.004, static 0.14, counterphase 0.66 to 0.70).

| Gate | Readout (criterion) | Connectome | N1-8b236d | N3c-8a1dad |
|---|---|---|---|---|
| (b) | LPLC2 R above recede, translate and dim (>= 80%) | **20%**; 0%; 27% | **13%**; 0%; 10% | **7%**; 0%; 20% |
| (b) | LPLC2 R above recede / translate / dim | **23 / 100 / 57%**; 0 / 0 / 0%; 27 / 100 / 63% | **13 / 100 / 90%**; 0 / 0 / 0%; 10 / 100 / 93% | **7 / 100 / 100%**; 0 / 0 / 0%; 20 / 100 / 97% |
| (b) | LPLC2 R mean response, loom / recede | **+3.8 / +4.0 Hz**; +0.4 / +0.4; +3.4 / +3.6 | **+4.8 / +5.4**; +0.4 / +0.4; +4.4 / +4.8 | **+4.8 / +5.1**; +0.4 / +0.4; +4.4 / +4.6 |
| (b) | LC4 R above all three (>= 80%) | **0%**; 0%; 0% | **0%**; 0%; 0% | **0%**; 0%; 0% |
| (b) | LC4 R mean response, loom / recede / dim | **-4.2 / -3.1 / -4.4 Hz**; -2.0 / -1.2 / -2.1; -4.2 / -3.1 / -4.5 | **-4.2 / -3.1 / -4.5**; -1.7 / -1.0 / -1.9; -4.3 / -3.0 / -4.5 | **-4.2 / -3.1 / -4.5**; -2.0 / -1.2 / -2.1; -4.3 / -3.1 / -4.6 |
| (c) | GF DNp01 R raised: loom (>= 80%); controls at most (<= 10%) | **0%; 3%**; 0%; 3%; 0%; 0% | **3%; 3%**; 0%; 0%; 3%; 7% | **3%; 7%**; 3%; 0%; 3%; 3% |
| (c) | GF lead-in mean, SD; margin | **197.2 Hz, 3.0; 6.1 Hz**; 119.9, 2.2; 4.5; 198.3, 2.4; 4.9 | **41.2, 4.7; 9.3**; 10.0, 2.5; 5.0; 43.8, 3.8; 7.5 | **199.3, 1.6; 3.2**; 128.9, 3.0; 5.9; 199.6, 1.7; 3.4 |
| (c) | GF mean response, loom; controls | **-0.9; -1.0 to -1.3 Hz**; -2.3; -0.2 to -2.6; -3.2; -2.4 to -3.2 | **-3.3; -2.3 to -4.3**; -4.6; -4.3 to -4.8; -2.7; -1.3 to -3.4 | **-0.2; -0.1 to -0.4**; -1.8; -0.1 to -1.7; -1.2; -0.6 to -1.2 |
| (c) | MDN raised: loom (>= 80%); controls at most (<= 10%) | **30%; 27%**; 100%; 100%; 47%; 53% | **17%; 23%**; 100%; 100%; 27%; 27% | **10%; 10%**; 100%; 100%; 40%; 57% |
| (c) | MDN lead-in mean, SD; margin | **0.22 Hz, 0.37; 0.75 Hz**; 0.0, 0.0; 0 (0.24 with the floor); 1.33, 0.52; 1.04 | **1.78, 0.57; 1.14**; 0.0, 0.0; 0 (0.24); 4.28, 0.49; 0.99 | **12.2, 0.84; 1.67**; 0.0, 0.0; 0 (0.24); 13.1, 0.73; 1.46 |
| (c) | MDN mean response, every stimulus | **+0.55 to +0.58 Hz**; +0.71; +1.03 to +1.06 | **+0.46 to +0.64**; +0.71; +0.49 to +0.55 | **+0.19 to +0.24**; +0.94 to +1.05; +1.38 to +1.57 |
| (c) | Raw spikes (docs/04 reading), GF and MDN, every stimulus | 100%, every point | 100% | 100% |
| (d) | DNa01+02 L-R at 15 / 30 / 60 deg/s (>= 90% each) | **100 / 100 / 100%**; 48 / 53 / 67%; 95 / 100 / 100% | **15 / 12 / 22%**; 37 / 32 / 25%; 15 / 18 / 15% | **60 / 72 / 83%**; 65 / 83 / 93%; 57 / 68 / 75% |
| (d) | correct sign at 15 / 30 / 60 | **100 / 100 / 100%**; 50 / 53 / 67%; 95 / 100 / 100% | **47 / 42 / 50%**; 57 / 62 / 57%; 45 / 45 / 50% | **67 / 75 / 83%**; 77 / 85 / 93%; 62 / 70 / 75% |
| (d) | mean asymmetry d0 / d180 at 15, 30, 60 | **+13.8 / -19.6, +21.3 / -28.9, +29.9 / -38.8 Hz**; +14.0 / +7.5, +17.9 / +4.0, +22.6 / +1.6; +8.5 / -22.9, +15.0 / -30.3, +24.2 / -39.6 | **+0.7 / +1.6, +0.6 / +2.1, +2.0 / +2.3**; -3.4 / -5.3, -2.7 / -5.0, -1.4 / -3.6; about 0 | **-2.4 / -14.6, +0.8 / -19.4, +3.5 / -24.1**; +1.4 / -3.8, +3.2 / -6.4, +4.3 / -9.0; -4.4 / -18.5, -1.8 / -22.3, +0.9 / -27.0 |
| | Core mean / VPN mean / above 100 Hz (means over the 14 stimuli) | **6.2 / 18.9 Hz / 1.66%**; 3.2 / 4.6 / 0.52%; 7.2 / 19.7 / 1.68% | **5.2 / 20.7 / 1.15%**; 2.0 / 5.1 / 0.08%; 6.4 / 21.3 / 1.20% | **6.2 / 18.8 / 1.66%**; 3.2 / 4.7 / 0.51%; 7.2 / 19.6 / 1.68% |

**Verdicts at the decision 20 point under the registered gate criteria and decision 22's gate (c)
scorer, applied to every network alike (smoke, not a gate decision):**

| Gate | Connectome | N1-8b236d | N3c-8a1dad |
|---|---|---|---|
| (a) | pass (provisional; cited, front end only) | | |
| (b) LPLC2 R; LC4 R | fail; fail | fail; fail | fail; fail |
| (c) GF; MDN | fail; fail | fail; fail | fail; fail |
| (d) all three speeds | **meets** (100% at each speed) | fail | fail |

With one instance per rung, the N1 and N3c columns are descriptive only: not a rank and not a
wiring-specificity test.

### What the readouts show (smoke)

- **The point moves the gates back to the old point's picture, not further.** Every readout at g_fe 0.05
  lies near the sprint 23 run at the same g_fe (Poisson 2 Hz, compiled step), and the rates match it
  (core 6.2 against 7.2 Hz, VPNs 18.9 against 19.7 Hz on the connectome). The sprint 26 artefacts are
  gone: LPLC2 R varies by stimulus and trial again, MDN no longer fires a fixed late burst, and the
  connectome's (d) sign is back.
- **(b)** LPLC2 R still fails, on the recede control: it beats translate in every trial and dim in 57 to
  100%, but recede in only 7 to 23% (recede's mean response is above the loom's on all three networks).
  LC4 R is suppressed by every disc, loom included.
- **(c)** The giant fibre stays tonic (197 and 199 Hz on the connectome and N3c, 41 Hz on N1) and falls
  after every disc. MDN now has a lead-in rate on every network, so decision 22's margin is nonzero
  (0.75 to 1.67 Hz). Loom and controls are raised alike (10 to 30%), so the control half passes on N3c
  (10%) but the loom half fails everywhere.
- **(d)** The connectome meets all three speeds with the right sign in every trial (d0 positive, d180
  negative). N3c keeps a leftward offset (d180 more negative than d0 is positive) and reaches 83% at
  60 deg/s. N1 has no direction signal (both directions near +1 to +2 Hz).
- Nothing here was used to set or move any parameter (docs/06 principle 6). The point, controls, margin
  factor and windows are decisions 7, 20 and 22, fixed before this run.

## Cost

| Run | Wall | GPU | Disk |
|---|---|---|---|
| Regime check, connectome + 19 each of N5, N1, N3c, 24-point grid | **129.3 min** (10:11:01 to 12:20:19; the sprint 24 confirmation took 151.5 min) | GPU 0 under the GPU 0 lock, `polite_run -c 6 -m 48G -g 0 -t regime-registered-19`; own peak **0.98 GB** allocated; 20,263 MiB (19.8 GiB) free at start, the other user holding about 75 GiB | 112 MB derived, 39 MB figures |
| Gate (a) | none (cited) | none | none |
| Gates (b) to (d), 30 trials | **17.3 min** (12:20:25 to 12:37:45): core per instance loom set 57 s and panoramas 213 to 221 s; g_fe calibration 7 s; front end 5 s | GPU 0 under the lock, `polite_run -c 6 -m 48G -g 0 -t d1-gates-registered`; own peak **3.57 GB** allocated (1.09 GB per instance run) | 1.1 MB derived, 15 MB figures, 2.8 MB movies |

New disk about 0.17 GB in all. The gates run took the same time as sprint 26's on the same step (17.4 min),
so the factor of about 8 in core time per instance (276 s against 33 s; 17.3 against 5.3 min in all) is
the deterministic step and the busy card, not
the gate (a) job that ran beside sprint 26.

## Stale outputs

None. Both runs wrote new directories (`E1_regime_check/b3a82b2897e05a5b`, `D1_gates_bcd/76fdfe33ce4ae89c`
and their figure and movie directories). Nothing was deleted and nothing under data/ was overwritten.

## Open for the PI (raised by these runs, not decided here)

- At the decision 20 point the regime criterion passes (drive-alone) and gate (d) passes on the connectome;
  gates (b) and (c) fail on every network, as at the old point. Whether (b) and (c) can pass at any point
  the regime criterion admits, or need another readout, is the PI's call; these readouts may not move the
  point (principle 6).
- The run brief cited "the 2026-10-07 values at the old 0.05 on the compiled step". The only 2026-10-07
  gates run, `D1_gates_bcd/2340c69b2347765e`, is at g_fe 0.005 with a 7.14 mV DC drive, 3 trials and the
  connectome only (no units and units x1), without decision 7's controls, so it is not comparable. The
  table above uses the sprint 23 run `0ab525d54ba5f3d9` (g_fe 0.05, compiled step) instead.

## Reproduce

From the repository root, `export PATH=$HOME/.local/bin:$PATH`. Take the GPU 0 lock first.

```bash
scripts/polite_run.sh -c 6 -m 48G -g 0 -t regime-registered-19 -- uv run --frozen --extra frontend python -I \
    scripts/run_regime_check.py frontend --config experiments/E1_engine_gate/regime_registered_19.yaml
scripts/polite_run.sh -c 6 -m 48G -g 0 -t d1-gates-registered -- uv run --frozen --extra frontend python -I \
    scripts/run_d1_gates.py --config experiments/D1_gates/gates_abcd_30_registered.yaml
```

The tables were read from the results.yaml files, and the out-of-band superclasses from the connectome's
rate array, with scratchpad scripts (`python -I`, read only).
