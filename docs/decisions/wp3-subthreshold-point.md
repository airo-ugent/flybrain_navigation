# WP3 record: the GPU chain at the candidate sub-threshold point (2026-10-19)

Status: 2026-10-19. **A smoke at a candidate point, not a decided point and not the registration; every
number is a smoke until the registration note is filed.** Every number below is a smoke or pilot value under the stand-ins of the runs (listed in their
results.yaml) and under decisions 3, 10, 20, 23 and 58. Nothing here is a gate decision, a condition-entry
decision, an operating-point decision or a value of Delta. The point (kick fraction 0.5 of rest to threshold
at 20 Hz) is the one candidate of the 2-per-rung regime check that passed decision 20 on all five networks; it
fails decision 20 at 19 per rung by one N1 instance (below). The choice of the point stays with the PI
(docs/decisions/wp1-subthreshold-drive.md, open question 1). This record is the sequel of the grid record
(docs/decisions/wp3-oppoint-grid.md) and runs the test that record wrote before this run. Authorities: docs/04
sections 1.3 and 1.6 to 1.9, E1 item 4, E3 "Pilot (D2)"; docs/06 principle 6; PI decisions 20, 22, 31, 58 and
60 (docs/decisions/pi-decisions-2026-10-12.md).

Sources:
- Runs (configs committed under `experiments/E1_engine_gate/subthreshold/` and
  `experiments/E3_openloop/subthreshold/`, commit 0ba1bb4):

| Run | Directory | Config | Log |
|---|---|---|---|
| Regime check, 2 per rung, eight candidate points and rate 0 | `E1_regime_check/ef03794397b01b9e` | `regime_subthreshold_g005.yaml` | `~/data/flybrain/logs/regime-sub.log` |
| Regime check, 19 per rung, kick 0.5 × 20 Hz | `E1_regime_check/563f5cc9f2627b3e` | `regime_subthreshold_19_f05_r20.yaml` | `~/data/flybrain/logs/subpoint.log` |
| Gates (b) to (d), 30 trials | `D1_gates_bcd/79bb1b52ab7be8a8` | `gates_bcd_30_f05_r20.yaml` | `subpoint.log` |
| Twelve-room open-loop read | `openloop_pilot/75ddd36324b8a800` | `twelve_f05_r20.yaml` | `subpoint.log` (cut), `~/data/flybrain/logs/twelve-sub.log` (resume) |

- Comparisons: the old point's 19-per-rung regime run `E1_regime_check/b3a82b2897e05a5b` and gates
  `D1_gates_bcd/76fdfe33ce4ae89c`; the grid's anchor `openloop_pilot/63b76c3d234b22a8` (g_fe 0.05, Shiu's kick
  at 1 Hz) and drive-off point `openloop_pilot/1342c036817b38a9`, same rooms, same room order.
- Offline readouts (CPU, read only): the scratch scripts `subpoint-record/{reach.py, extra.py, regime.py,
  tables.py, figure.py}` in the session scratchpad (outputs `reach.json`, `extra.json`), reusing the grid's
  `oppoint/analyse_grid.py` (its nested CV `ncv`, `eperp`, `dn_index`) and its stored refits `oppoint/grid.json`
  for the anchor and drive-off point.

## Settings

| Item | Value |
|---|---|
| Point | g_fe 0.05, gain 0.06875 mV, Poisson kicks of 0.5 × 7 mV = 3.5 mV at 20 Hz on every core neuron (`kick_frac: 0.5`, `drive_hz: 20`). Mean background depolarisation 1.40 ± 1.57 mV (shot noise), about four times the 0.34 mV the 1 Hz Shiu kick would give if it did not fire. A single kick never fires a resting neuron; two or three within a few ms do, so the drive alone fires (1.0 Hz on unconnected neurons) |
| Kicks | drawn per engine from (seed, 1), shared by every stream of a room, as before; kick seed 0 + block index, the grid's room order, so the realisation differs from the anchor's only by rate and size |
| Regime | decision 20: band 0.5 to 10 Hz, at least 20 of 25 superclasses, under 2% of core neurons above 100 Hz; at 19 per rung 18 of 19 instances (17.1 rounded up), at 2 per rung 2 of 2; the connectome must pass |
| Gates | (b) to (d) at 30 trials as at the old point (decision 22): identity, N1-8b236d, N3c-8a1dad |
| Twelve-room read | as the grid: the twelve training rooms of batch `20261016T083157Z` (e08 first, e00, e01, e04, e06, e07, e10, e11, e12, e13, e14, e15; 924.9 s of robot time), ego re-renders `20261016T112003Z`, nominal and T4.2 (C01, C03), 4 streams per room. Roles: the connectome, N5-1c555d, N1-c11471 (new: the median K = 5 N1 instance on raw I), N3c-3dc1cb, and N6 beside them. Deterministic GPU step, warm-up 300 ms, teacher seeds 0 and 1, label lag 0, s = 1 |
| Readout | RO-lin, nested CV over the 12 rooms (5 outer, 4 inner folds), ĝ refitted on the 12 rooms (R² of e on f_c −0.150 for v_x, so ĝ = 0 there; 0.573 for ω; the same labels and e⊥ at all three points). "Plan" is the plan's λ grid (1e-4 to 1e4), "wide" 1e-2 to 1e6 with one λ, "wide per output" the same with one λ per output (decision 60's sensitivity). The CPU refits on the plan's grid equal the run's stored I to the printed digit for every role |

## 1. The regime check at the eight candidate points (2 per rung)

`E1_regime_check/ef03794397b01b9e`, decision 20's stimuli. Cell: superclasses in band of 25, % of core
neurons above 100 Hz, mean core rate (Hz), DN rate (Hz); **P** marks a pass of decision 20. "Drive alone" is the
front end with the kicks and no central synapses. Rate 0 (the front end alone, no background) runs once.

| Kick × rate | Drive alone | Connectome | N5-1c555d | N5-46984d | N3c-f8fe9c | N3c-3dc1cb |
|---|---|---|---|---|---|---|
| none, 0 Hz | 0, 0.82%, 2.31, 0.00 | 6, 1.21%, 3.64, 6.71 | 8, 0.97%, 3.34, 3.93 | 8, 0.96%, 3.46, 4.62 | 7, 1.20%, 3.75, 8.71 | 7, 1.21%, 3.78, 8.97 |
| 0.25 × 5 Hz | 0, 0.88%, 2.36, 0.00 | 6, 1.25%, 3.75, 6.91 | 8, 1.01%, 3.48, 4.25 | 8, 1.00%, 3.59, 4.95 | 6, 1.24%, 3.87, 8.87 | 6, 1.25%, 3.90, 9.18 |
| 0.25 × 10 Hz | 0, 0.89%, 2.41, 0.00 | 6, 1.27%, 3.87, 7.16 | 8, 1.03%, 3.61, 4.56 | 9, 1.03%, 3.71, 5.27 | 6, 1.26%, 3.99, 9.06 | 7, 1.27%, 4.03, 9.41 |
| 0.25 × 20 Hz | 0, 0.90%, 2.52, 0.00 | 7, 1.29%, 4.13, 7.65 | 9, 1.04%, 3.92, 5.33 | 10, 1.04%, 4.01, 6.01 | 8, 1.29%, 4.25, 9.43 | 7, 1.30%, 4.29, 9.90 |
| 0.25 × 50 Hz | 1, 0.91%, 3.03, 0.16 | 10, 1.81%, 7.10, 9.88 | 11, 1.08%, 5.40, 8.67 | 12, 1.08%, 5.50, 9.13 | 9, 1.84%, 7.34, 11.56 | 10, 1.83%, 7.32, 12.09 |
| 0.5 × 5 Hz | 0, 0.89%, 2.45, 0.03 | 8, 1.68%, 5.49, 7.81 | 9, 1.02%, 3.74, 4.87 | 10, 1.02%, 3.84, 5.54 | 8, 1.69%, 5.58, 9.50 | 8, 1.70%, 5.61, 9.88 |
| 0.5 × 10 Hz | 0, 0.90%, 2.71, 0.15 | 8, 1.68%, 5.98, 8.49 | 11, 1.04%, 4.34, 6.11 | 10, 1.04%, 4.43, 6.73 | 9, 1.71%, 6.18, 10.14 | 9, 1.73%, 6.25, 10.57 |
| **0.5 × 20 Hz** | 24, 0.90%, 3.79, 1.02 **P** | 20, 1.80%, 7.77, 10.28 **P** | 22, 1.07%, 6.31, 9.47 **P** | 23, 1.07%, 6.39, 10.00 **P** | 20, 1.80%, 7.93, 11.84 **P** | 21, 1.80%, 7.93, 12.33 **P** |
| 0.5 × 50 Hz | 23, 0.97%, 11.08, 8.00 **P** | 14, 2.14%, 16.02, 17.62 | 11, 1.36%, 16.41, 22.90 | 12, 1.41%, 16.50, 23.38 | 13, 2.12%, 16.37, 19.39 | 14, 2.17%, 16.35, 19.92 |

- Only 0.5 × 20 Hz passes on all five networks. No 0.25 point comes near (at most 12 of 25, at 50 Hz). At
  0.5 × 50 Hz the band holds for the drive alone but every network overshoots (11 to 14 in band, 1.4 to 2.2%
  above 100 Hz).
- **The passing point is a drive-alone pass**, as the old point was (wp1-relaxed-point.md): the kicks alone
  put 24 of 25 superclasses in band at a DN rate of 1.02 Hz. The drive alone at 0.5 × 20 Hz fires by
  summation of kicks rather than one spike per kick, but it fires: the grid record's test item 5 (a
  background-alone reference "which must show no forced spikes") does not hold at this point.
- The echo-state check fails at every network point (45 of 45 network points; the drive alone passes it at
  every point), as at the old point (0 of 1,392 network points in b3a82b2897e05a5b).

## 2. The 19-per-rung check at 0.5 × 20 Hz

`E1_regime_check/563f5cc9f2627b3e` against the old point's `b3a82b2897e05a5b` (Shiu's kick, 1 Hz, gain
0.06875 mV). In band of 25 (count of instances at each value), % above 100 Hz (range over instances), DN rate
(range).

| Network | Sub-threshold point: passing | in band | % > 100 Hz | DN rate (Hz) | Old point: passing | in band | % > 100 Hz |
|---|---|---|---|---|---|---|---|
| Connectome | pass | 20 | 1.80 | 10.28 | pass | 22 | 1.65 |
| N5 (19) | 19 of 19 | 22 (8), 23 (4), 24 (7) | 1.06 to 1.09 | 8.98 to 10.02 | 19 of 19 | 23 (19) | 0.97 to 1.00 |
| N1 (19) | **17 of 19** | **19 (2)**, 20 (4), 21 (10), 22 (3) | 1.24 to 1.31 | 9.86 to 11.44 | 19 of 19 | 22 (2), 23 (17) | 1.07 to 1.14 |
| N3c (19) | 19 of 19 | 20 (12), 21 (7) | 1.79 to 1.83 | 11.67 to 12.75 | 19 of 19 | 21 (16), 22 (3) | 1.63 to 1.70 |

- **The point fails decision 20 as written**: N1 needs 18 of 19 and has 17. The two failing instances are
  N1-8b236d and N1-c64a84, each at 19 of 25 with 1.31% above 100 Hz, so they miss on the band by one
  superclass, not on the 100 Hz bar. N1-8b236d is the N1 instance of the gates run (section 3). N1-c11471,
  used in the twelve-room read, passes (20 of 25, 1.30%).
- Every rung sits closer to the band's edge than at the old point: the connectome loses 2 superclasses, N1 2
  to 3, N3c about 1; N5 is the exception (22 to 24 against 23).
- Drive alone at this point: 24 of 25, 0.90%, DN 1.02 Hz (old point 23 of 25, 0.83%, DN 1.02 Hz).

## 3. Gates (b) to (d) at 30 trials

`D1_gates_bcd/79bb1b52ab7be8a8` against `76fdfe33ce4ae89c` (old point; values from docs/status/progress.md
and wp1-relaxed-point.md). Instances: connectome; N1-8b236d; N3c-8a1dad.

| Gate | Criterion | Sub-threshold point: connectome; N1; N3c | Old point: connectome; N1; N3c |
|---|---|---|---|
| (b) LPLC2 (R) | above recede, translate and dim in ≥ 80% of trials | 0%; 33%; 3% (fail) | 20%; 13%; 7% (fail) |
| (b) LC4 (R) | the same | 0%; 0%; 0% (fail) | 0% everywhere (fail) |
| (c) GF DNp01 (R) over its lead-in | > 2 SD in ≥ 80% loom, ≤ 10% control trials | loom 7%; 0%; 7% (fail) | loom 0 to 3% (fail) |
| (c) MDN over its lead-in | the same | loom 0%; 0%; 0% (fail) | fail |
| (c) MDN above every control (reported) | paired | 27%; 20%; 20% | 10 to 30% |
| (d) DNa01/02 L − R, 15 / 30 / 60 deg/s | correct sign, above static and counterphase, ≥ 90% | 95 / 100 / 100% (meets); 17 / 12 / 18%; 47 / 50 / 50% | 100 / 100 / 100%; 15 / 12 / 22%; 60 / 72 / 83% |

- The same pattern as at the old point: (b) and (c) fail on every instance (their carried-as-failing status,
  decision 31, holds), and (d) is met on the connectome only. N3c's (d) is lower than at the old point (47 to
  50% against 60 to 83%), with its sign right in half the trials: its L − R difference no longer follows the
  direction of motion.
- The giant fibre "spikes" line is 100% on loom and on every control for every instance: the GF fires
  through every trial at this point, so the spike criterion carries no information.
- Gate (a) is not rerun; the LPTC sub-check of (d) is not run (its types are not fixed, as before).

## 4. The twelve-room open-loop read

`openloop_pilot/75ddd36324b8a800`. Held-out R² on e⊥; raw I is the readout on the full render, I − I_ego the
full render minus the ego-only render. Values: the plan's grid / the wide grid / the wide grid per output for
the nominal columns, the plan's grid / wide per output for T4.2. Off and anchor rows are the grid record's
stored refits (`oppoint/grid.json`); N1 ran only at the new point; N6 has no core and is bit-identical at all
three points.

| Role | Point | I nominal | I − I_ego nominal | I T4.2 | I − I_ego T4.2 | R² v_x, ω nominal: plan; wide per output |
|---|---|---|---|---|---|---|
| connectome | off | +0.038 / +0.043 / +0.022 | +0.047 / +0.057 / +0.017 | −0.053 / −0.028 | −0.042 / −0.002 | −0.089, +0.164; −0.124, +0.169 |
| connectome | anchor | −0.022 / +0.010 / +0.007 | +0.041 / +0.045 / +0.030 | −0.091 / −0.044 | +0.016 / +0.009 | −0.154, +0.111; −0.126, +0.140 |
| connectome | **sub** | **−0.057** / −0.029 / −0.024 | **+0.054** / +0.025 / +0.025 | −0.119 / −0.056 | +0.015 / +0.016 | −0.161, +0.047; −0.127, +0.079 |
| N5-1c555d | off | −0.092 / −0.086 / −0.077 | +0.023 / −0.007 / +0.003 | −0.081 / −0.071 | +0.022 / +0.008 | −0.177, −0.006; −0.151, −0.003 |
| N5-1c555d | anchor | −0.148 / −0.077 / −0.078 | +0.029 / −0.001 / −0.001 | −0.148 / −0.078 | +0.023 / −0.001 | −0.223, −0.073; −0.142, −0.014 |
| N5-1c555d | **sub** | **−0.145** / −0.073 / −0.080 | **+0.027** / +0.003 / −0.004 | −0.162 / −0.079 | +0.008 / −0.003 | −0.204, −0.086; −0.145, −0.016 |
| N1-c11471 | **sub** | **−0.154** / −0.075 / −0.082 | **+0.016** / +0.002 / −0.005 | −0.157 / −0.077 | +0.011 / +0.001 | −0.219, −0.089; −0.145, −0.019 |
| N3c-3dc1cb | off | +0.045 / +0.045 / +0.049 | +0.109 / +0.104 / +0.070 | −0.035 / −0.035 | +0.015 / +0.024 | −0.103, +0.192; −0.093, +0.192 |
| N3c-3dc1cb | anchor | −0.020 / +0.006 / −0.007 | +0.068 / +0.062 / +0.032 | −0.091 / −0.048 | +0.044 / +0.023 | −0.142, +0.101; −0.137, +0.123 |
| N3c-3dc1cb | **sub** | **−0.064** / −0.031 / −0.026 | **+0.068** / +0.040 / +0.039 | −0.138 / −0.069 | +0.002 / +0.005 | −0.172, +0.043; −0.122, +0.071 |
| N6 | all three | +0.202 / +0.185 / +0.205 | +0.070 / +0.040 / +0.121 | +0.149 / +0.116 | +0.069 / +0.098 | +0.118, +0.287; +0.134, +0.275 |

- The plan's grid picks its largest λ (1e4) in every outer fold for every role at the new point, as at the
  grid's points; the wide grids lift every core's raw I by 0.03 to 0.08 and shrink I − I_ego.
- Raw I falls at the new point for the connectome (−0.035 against the anchor) and N3c (−0.044); N5 is
  unchanged (+0.003). The loss is in ω: its R² drops from 0.11 to 0.05 (connectome) and 0.10 to 0.04 (N3c).
  v_x stays below its mean everywhere.
- Under T4.2 every core's I − I_ego is 0.002 to 0.015 on the plan's grid; N6 keeps 0.069.
- T1 nominal streams at the new point: % of core neurons above 100 Hz 1.81 (connectome), 1.06 (N5), 1.30
  (N1), 1.80 (N3c), against 1.68, 1.00, 1.68 at the anchor; mean DN rate 10.3, 9.4, 10.7, 12.4 Hz against 8.4,
  5.5, 10.4; DNs with a mean at or above 1 Hz 0.64, 0.89, 0.63, 0.63 against 0.58, 0.65, 0.60.

### The grid record's decision rule at the new point

The rule as the grid record wrote it (rung mean = N5-1c555d and N3c-3dc1cb; N1 beside it).

| Item | Sub-threshold point | Verdict |
|---|---|---|
| 1 regime | 2 per rung: pass; 19 per rung: N1 17 of 19 | **fail** (as written at 19 per rung) |
| 2 rung-mean raw I ≥ +0.05, and ≥ +0.05 over the anchor (paired) | −0.105; −0.021 against the anchor (−0.084) | **fail** |
| 3 rung-mean I − I_ego ≥ 0.05 | +0.048 | **fail** (by 0.002; anchor +0.049) |
| 4 T4.2 lowers N6 and the rung mean by ≥ 10%, both above zero | N6 0.070 → 0.069 (2%); rung mean 0.048 → 0.005 | **fail** (N6, as at every grid point) |
| 5 wide per output: raw I; paired; I − I_ego | −0.053; −0.011; +0.018 | same verdict |

**The point carries nothing under the rule written before the run.** N1-c11471 adds nothing: raw I −0.154,
I − I_ego +0.016.

## 5. The diagnostic: does the scene reach more DNs?

All shares are over the 1,316 DNs of the pool, time-weighted over the twelve rooms, computed from the stored
states on the CPU.

### (a) DNs the scene never reaches, and how strongly it reaches the rest

"Never reached": the DN's feature is bit-identical between the nominal and the ego-only stream over the whole
room. S = var(x_nominal − x_ego) / (var x_nominal + var x_ego) per DN and room (0 identical, 1 for independent
traces of equal variance); S̄ is its time-weighted mean over rooms.

| Role | Never reached: off / anchor / **sub** | S > 0.1 (per room): off / anchor / **sub** | S̄ > 0.5: off / anchor / **sub** | Median S̄: off / anchor / **sub** | Mean rate moves (> 0.5 Hz and 10%): off / anchor / **sub** |
|---|---|---|---|---|---|
| connectome | 0.87 / 0.76 / **0.06** | 0.13 / 0.18 / **0.50** | 0.13 / 0.13 / **0.12** | 0 / 0 / **0.11** | 0.015 / 0.015 / **0.007** |
| N5-1c555d | 0.88 / 0.64 / **0.02** | 0.12 / 0.19 / **0.42** | 0.12 / 0.06 / **0.02** | 0 / 0 / **0.08** | 0.014 / 0.009 / **0.002** |
| N1-c11471 | — / — / **0.09** | — / — / **0.61** | — / — / **0.15** | — / — / **0.17** | — / — / **0.006** |
| N3c-3dc1cb | 0.82 / 0.70 / **0.05** | 0.18 / 0.23 / **0.59** | 0.18 / 0.17 / **0.17** | 0 / 0 / **0.15** | 0.015 / 0.015 / **0.012** |

The never-reached shares at the anchor and drive off reproduce the grid record's (0.76, 0.64, 0.70; 0.87, 0.88,
0.82) to two digits.

**The strongly reached DNs are largely the same DNs at all three points.** DNs with S̄ > 0.5:

| Role | sub / anchor / off (count) | sub ∩ anchor | sub ∩ off | anchor ∩ off |
|---|---|---|---|---|
| connectome | 158 / 170 / 170 | 135 | 131 | 151 |
| N5-1c555d | 32 / 74 / 159 | 29 | 28 | 73 |
| N3c-3dc1cb | 226 / 224 / 238 | 180 | 180 | 210 |

### (b) DNs at their drive-alone feature

The drive-alone feature can be reconstructed at the new point. The kicks no longer fire one for one, but they
are deterministic given the seed. So the drive alone is a deterministic function of them: each DN as an
unconnected LIF neuron under the run's own kicks. The reconstruction uses:
- the run's initial v (row 0 of the seeded uniform draw);
- the sync-free step's order: leak, threshold, kicks gated by not refractory and not spiking, reset, 2
  refractory steps;
- the same rng stream as `poisson_events`, drawn chunk by chunk over the 70,722 core neurons;
- the pilot's 50 ms filter.

The same reconstruction was run at the anchor, as a check. "At drive alone" means within 0.01 Hz of that
feature at every frame. R² is the squared correlation of each active DN's nominal feature with its drive-alone
feature: the share of its variance its own kicks explain (the K = 5 offline check's measure).

| Role | At drive alone: anchor (grid record's value) / **sub** | Mean R² on drive alone (active DNs): anchor / **sub** | Active DNs with R² > 0.9: anchor / **sub** |
|---|---|---|---|
| connectome | 0.76 (0.65) / **0.001** | 0.84 / **0.41** | 0.81 / **0.05** |
| N5-1c555d | 0.63 (0.54) / **0.001** | 0.79 / **0.37** | 0.70 / **0.04** |
| N1-c11471 | — / **0.001** | — / **0.30** | — / **0.01** |
| N3c-3dc1cb | 0.70 (0.59) / **0.000** | 0.80 / **0.37** | 0.75 / **0.03** |

- **A correction to the grid record.** Its drive-alone shares (0.65, 0.54, 0.59) understate the anchor's by
  0.09 to 0.11. Its reconstruction ("each kick fires its neuron one step later") ignored the refractory step
  that swallows a kick after a spike. With the refractory step modelled, the share at drive alone equals the
  never-reached share to two digits (0.763 against 0.765 for the connectome). So at the anchor, every DN the
  scene never reaches is exactly its own kick train.
- The drive-alone feature at the new point has a mean rate of 1.04 Hz per DN (anchor 1.01 Hz); 88% of DNs
  reach 1 Hz from the kicks alone (anchor 57%), none is silent.

### The test's outcome

The grid record wrote two outcomes:
- **reach set by connectivity**: the never-reached share stays near the drive-off values (above 0.7 for the
  connectome) and raw I stays under +0.05;
- **reach set by the background**: the share falls well below the anchor's 0.76 and raw I rises.

What happened matches neither as written:
- The never-reached share collapsed: 0.06, 0.02, 0.05 against 0.76, 0.64, 0.70.
- Raw I fell instead of rising (connectome −0.057 against −0.022).

**Did the sub-threshold background let the scene reach more DNs? Only weakly. It did not let the scene drive
more of them.**
1. **Why the bit-identity count collapses.** Without forced spikes, every DN integrates its synaptic input.
   Any change upstream shifts its voltage, and sooner or later one spike time. At the anchor the kicks pinned
   76% of the connectome's DNs to their own kick train. Here nothing pins them, so bit identity breaks for
   nearly every DN with any path from the visual neurons.
2. **Weak reach rose.** DNs with S > 0.1 rose from 0.18 to 0.50 (connectome), 0.19 to 0.42 (N5) and 0.23 to
   0.59 (N3c). The median S̄ is 0.08 to 0.17.
3. **Strong reach did not change.** The share of DNs with S̄ > 0.5 is 0.12 against 0.13 at both other points
   for the connectome, and 0.17 against 0.17 and 0.18 for N3c. N5 fell (0.02 against 0.06 and 0.12). These
   are largely the same DNs: 135 of the connectome's 158 are among the anchor's 170, and 131 among the
   drive-off point's 170.
4. **Mean rates.** The share of DNs whose mean rate the scene moves fell (0.007 against 0.015 for the
   connectome).
5. **The readout gained nothing.** The added weak reach brought no information a linear readout can use: raw
   I fell, and I − I_ego stayed within ±0.02 of the anchor.

So the reading is the connectivity branch, measured on S̄ > 0.5 and on raw I. The never-reached share, as the
grid record defined it, is a reach measure only under forced spikes. At a sub-threshold point it counts graph
reach, not functional reach.

**What this cannot tell.**
- No reference stream separates scene information from scene-triggered spike-time jitter that spreads through
  a network whose echo-state check fails. That would need a stream with the same scene and one perturbed spike.
- The CPU/GPU parity block (r_active 0.99998 over room e08) shows that float-level differences do not grow
  within a block. It does not show the same for spike-level ones.
- A share of the weak reach may be that jitter rather than scene content (open question 3).

## Reading

1. **One candidate point passes the 2-per-rung check, and it fails the 19-per-rung check by one N1 instance
   at one superclass.** At 0.5 × 20 Hz every rung sits nearer the band's lower edge than at the old point. The
   drive alone passes there (24 of 25), as it did at the old point. A sub-threshold background low enough not
   to fire by itself (0.25 at any rate, 0.5 up to 10 Hz) leaves 6 to 12 superclasses in band: the band still
   needs the kicks to fire neurons, now by summation instead of one for one.
2. **Gates (b) to (d) repeat the old point.** (b) and (c) fail everywhere; (d) is met on the connectome only,
   and N3c's (d) is lower than before.
3. **The cores still carry nothing on the twelve rooms.**
   - Raw I is −0.057 (connectome), −0.145 (N5), −0.154 (N1) and −0.064 (N3c), against N6's +0.202.
   - The rung-mean I − I_ego of 0.048 is the anchor's 0.049.
   - Under T4.2 the cores' I − I_ego drops to 0.002 to 0.015. N6's barely moves on these rooms, as at every
     grid point, so the entry read on a room subset stays uninformative (grid record, open question 3).
4. **The background changed the DN code but not its content.**
   - The kick clock is gone: 0.1% of DNs sit at their drive-alone feature, against 76%; R² on the drive alone
     is 0.41 against 0.84.
   - The scene's weak influence spreads to most DNs (S > 0.1 for half of them).
   - The set of DNs the scene drives strongly is the same 12 to 17% of the pool as with the kicks on or off,
     at g_fe 0.05.
   - The grid record proposed connectivity as the limit (open question 1 there). This run is consistent with
     that, and the CPU connectivity test the grid record wrote (are the strongly reached DNs the ones nearest
     the visual neurons?) is now the direct next step.
5. **The drive model was not what kept the cores near zero.** Shiu's kick at 1 Hz, no drive and the
   sub-threshold background give the same picture on raw I (−0.15 to +0.05 for every core) at g_fe 0.05.

## Cost ledger (from the logs and results)

| Item | Value |
|---|---|
| Regime, 2 per rung (54 network points, 9 drive-alone points) | 11:12:21 to 11:19:37: **7.3 min**, GPU peak 0.63 GB, card shared at 98 to 100% with another user's job |
| Chain launches | 11:21:50: refused (10.9 GB free, under the borrowed 12 GB bar, exit 3); 11:22:44: waited and was stopped; 11:33:34: lock taken 11:34:34, launched |
| Regime, 19 per rung (58 network points) | 11:34:34 to 11:44:59: **10.4 min** |
| Gates (b) to (d), 30 trials, 3 instances | 11:44:59 to 12:30:43: **45.7 min** (results at 12:30:43); per instance (b, c) 173 s and (d) 608 to 672 s, against 57 s and 213 to 221 s at the old point (17 min in all): about 3 times, on the shared card; GPU peak 6.28 GB (old 3.57) |
| Twelve-room read, first run | process started 12:16:05, held (SIGSTOP) until the gates exited, run line 12:31:24; g_fe calibration 110 s; core states per role (12 rooms × 4 streams, about 3,714 model s): connectome 2,586 s, N5 2,069 s, N1 2,523 s (0.56 to 0.70 wall s per model s per stream, against 0.17 to 0.31 at the grid's points); CPU parity block 13:22 to 13:29 (passed, r_active 0.99998); N3c 6 of 12 rooms (14:50 to 15:13) when the stage cap cut it at 15:16:05; spike capacity doubled on 3 N3c blocks |
| Twelve-room read, resume | 15:17:19 to 15:48:31: **31.2 min** (labels 10 s, front-end cache 315 s, g_fe 46 s, N3c's 6 remaining rooms 923 s, readouts 325 s for the cores and 102 s for N6); 4 capacity doublings |
| GPU 0 held by the chain | 11:34:34 to 15:16:05 and 15:17:19 to 15:48:31: **4.2 h** |
| Offline diagnostic (CPU, after the lock) | `reach.py` 15:55 to 16:02 (6.6 min wall, 6 cores: drive-alone reconstruction 61 s for 24 room × point pairs, shares 49 s, the 20 refits 283 s); `extra.py` about 2 min; a first launch at 15:54 was killed by the memory cap after 11 s (each worker loaded the connectome; fixed by loading the DN index once before the workers fork) |
| Disk | the twelve-room read 4.6 GB (four cores); regime runs 2.6 MB (2 per rung) and 11 MB (19 per rung) |

## Stale or reused outputs

Nothing has been deleted; nothing here was rerun to replace them.

1. **The orphaned gates process.** The chain wrapped the gates stage in a one-hour timeout. At about 12:16 that
   wrapper was killed by hand (log: `Killed timeout 3600 ...`). The chain's shell logged "stage gates exit 0"
   at 12:16:05 and started the read, while the gates' Python process ran on, orphaned inside the same
   polite_run scope, to 12:30:43. It wrote `D1_gates_bcd/79bb1b52ab7be8a8` normally (results, movies under
   `data/animations/D1_gates/d1-gates-bcd-30-subthreshold-f05-r20-smoke-79bb1b52ab7be8a8/`). The log's
   "exit 0" for the gates stage is therefore not the gates' exit code; the results file is the record of
   completion. The read's process was paused until then.
2. **The resumed read.**
   - The first run of `openloop_pilot/75ddd36324b8a800` (MLflow run 235cf0e261be4cba8ceb2ba6f5837094, git 42a606e
     with 6 dirty files) was cut at 15:16:05 by the stage's three-hour cap. It wrote no results; the log says
     "stage twelve exit 0".
   - The resume (MLflow run fc65953737ce475bb803550a7c7f77f3, git b52e1e6, clean) took the same directory.
     It **reused, not recomputed**, the stored states of the connectome, N5-1c555d and N1-c11471 (all 12 rooms;
     8 s each in twelve-sub.log), the CPU parity block (`states_cpu/connectome`, 13:28), and N3c-3dc1cb's
     first six rooms (e08, e00, e01, e04, e06, e07, written 14:50 to 15:13). It computed N3c's other six rooms
     (15:27 to 15:40) and all readouts.
   - The results.yaml `stage_wall_s` therefore shows the resume's 8 s per reused role, while
     `ledger.core_wall_s_per_block` keeps the first run's per-block times.
   - The first run's MLflow run is left without results.
   - Between 42a606e and b52e1e6 only `flybrain/config.py` and the dumps of three scripts changed (quality pass
     31: no hash, key or engine change; the output directory is the same hash). The step is deterministic, so
     the reused states are expected to equal a recomputation. This has not been checked bit for bit.
3. **The chain's first two launches** (11:21 and 11:22) wrote nothing under data/. The stopped one left its
   GPU lock behind, which was removed by hand at the time (docs/status/progress.md, 11:45).

## Figure

`data/figures/wp3-subthreshold-point/subthreshold_point.png` and `.svg` (dark: `subthreshold_point.dark.png`,
`.svg`).
- Four panels: raw I (top row) and I − I_ego (bottom row), nominal (left column) and T4.2 (right column).
- Each panel shows the three points: drive off, the anchor (Shiu's kick, 17.2 mV at 1 Hz) and the
  sub-threshold point (3.5 mV at 20 Hz).
- Roles: N5-1c555d, N1-c11471 (sub-threshold point only), N3c-3dc1cb, the connectome (star) and N6 (diamond).
- Filled markers use the plan's λ grid; hollow markers use the wide grid with one λ per output. Dashed line:
  0.05.
- Drawn by a scratch script in the project style; not a run of its own and without a manifest. Footer:
  "diagnostic, 2026-10-19".

![raw I and I − I_ego per role at the three points](../../data/figures/wp3-subthreshold-point/subthreshold_point.png)

## Open questions

1. **The point itself.** 0.5 × 20 Hz fails decision 20 at 19 per rung by one N1 instance (two at 19 of 25). It
   is also a drive-alone pass, and the cores carry nothing there.
   - A neighbouring point (rate between 10 and 20 Hz, or a fraction near 0.5) costs a seven-minute 2-per-rung
     run.
   - This record gives no reason to expect such a point to change the read.
   - Keep the sub-threshold background as decision 58's form, go back to Shiu's kick at 1 Hz, or hold both
     until the connectivity test (question 2)?
2. **The connectivity test, now on the CPU.** The grid record's CPU test asks whether the strongly reached DNs
   (S̄ > 0.5) sit nearer the visual neurons than the others. It needs only the stored states and the graph.
   The strongly reached set is about the same at all three points, so one set per core suffices. Should it run
   before any further GPU time on the drive?
3. **A jitter reference for S.** A stream with the same scene and one perturbed kick (or one spike moved) would
   give the floor of S that comes from spike-time spread alone, at this point and at the anchor. It is about
   one core block of GPU time per point. Is it worth running, or is the S̄ > 0.5 reading enough?
4. **The never-reached measure.** It means "pinned to the kick train" under Shiu's kick and "no path at all"
   under a sub-threshold background. Should the records report S-based shares beside it from now on? Should
   the grid record's drive-alone shares carry the correction above (0.76, 0.63, 0.70 instead of 0.65, 0.54,
   0.59)?
5. **Gates at this point.** (b) and (c) fail as before, and N3c's (d) falls. Does the gates run need anything
   further here, or does decision 31's carried status cover it?
6. **Stage caps in chains.** Both slips of the day were caps sized on the free-card figure. Should the caps
   go (the polite_run scope already bounds memory and CPU), or be set at three times the free-card estimate?
