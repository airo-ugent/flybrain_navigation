# WP3 record: the operating-point grid on twelve T1 rooms (2026-10-17)

Status: 2026-10-19. **A diagnostic on twelve T1 training rooms with one instance per rung, not the test;
nothing registered.** Every number below is a smoke or pilot value under the stand-ins of the runs (listed in
their results.yaml) and under decisions 3, 10, 20 and 23. Nothing here is a gate decision, a condition-entry
decision, an operating-point decision or a value of Delta. The grid asked why the cores carry almost nothing
at the current point (docs/decisions/wp3-t1-pilot-k5.md, question 1), not where to move the point; moving it
is a plan change that decision 58 has since taken in another direction (a sub-threshold background). This
record is the sequel of the K = 5 record. Authorities: docs/04 sections 1.3 (operating point, readout) and
1.6 to 1.9, E3 "Pilot (D2)"; docs/06 principle 6; PI decisions 20, 23 and 58 to 60
(docs/decisions/pi-decisions-2026-10-12.md).

Sources:
- Points: `data/derived/openloop_pilot/<hash>/` (results.yaml, run_card.yaml, manifest.yaml, states/,
  states_n6/, states_cpu/), one directory per point (table below).
- Regime runs: `data/derived/E1_regime_check/30a2aa2e247ae678` (g_fe 0.05), `6d59e6233398247d` (0.1),
  `0d3e3e78fdc608f3` (0.2).
- Configs: `experiments/E3_openloop/oppoint/` (commits ecd9251 and df7a7f3).
- Log: `~/data/flybrain/logs/oppoint.log` from line 156 (the third launch).
- Offline readouts: the scratch scripts `oppoint/analyse_grid.py` (its output `grid.json` and `grid.md`) and
  `oppoint-record/{anchor12.py, anchor12o.py, rule.py, tables.py, figure.py}` in the session scratchpad. These are CPU
  refits of the stored states, read only.

| Point (g_fe, Poisson drive) | Directory | Config |
|---|---|---|
| 0.05, 1 Hz (the anchor: decision 20's point) | `openloop_pilot/63b76c3d234b22a8` | `oppoint_g005_d1.yaml` |
| 0.05, off | `openloop_pilot/1342c036817b38a9` | `oppoint_g005_d0.yaml` |
| 0.1, 1 Hz | `openloop_pilot/4c86d66f978609b2` | `oppoint_g01_d1.yaml` |
| 0.1, off | `openloop_pilot/837df3bd3c1608f8` | `oppoint_g01_d0.yaml` |
| 0.2, 1 Hz | `openloop_pilot/62572a50cabcf1ac` | `oppoint_g02_d1.yaml` |
| 0.2, off | `openloop_pilot/ed4cd2936a720140` | `oppoint_g02_d0.yaml` |

## Settings

| Item | Value |
|---|---|
| Rooms | the twelve training rooms of batch `20261016T083157Z` whose teacher noise ceiling is at least 0.9 on both outputs: e08 (listed first), e00, e01, e04, e06, e07, e10, e11, e12, e13, e14, e15. That is 924.9 s of robot time: four arrivals (clean e08 and e14, DART e07 and e11) and eight timeouts. Pooled noise ceiling 0.987 and 0.982; the lowest room 0.94 and 0.919 |
| Ego streams | the ego-only re-render `20261016T112003Z`, paired per room |
| Conditions | nominal and T4.2 (C01, C03), each on the full and the ego render: 4 streams per room |
| Substrates | the connectome (identity `abdbef8f…`), N5-1c555d (seed 2) and N3c-3dc1cb (seed 4). These are the median K = 5 instances of their rungs on nominal I − I_ego. N6 (no core) runs beside them |
| Points | g_fe 0.05, 0.1 and 0.2 (one-point `g_fe_grid` each) × Poisson drive 1 Hz and off, at 0.06875 mV. The 0.3 Hz row (configs `*_d03.yaml`) was not run |
| Fixed | s = 1, the deterministic GPU step, warm-up 300 ms, kick seed 0 + block index, teacher seeds 0 and 1, label lag 0 |
| Kick seeds | e08 is block 0, so every room's kicks differ from the K = 5 pilot's (seed 0 + its own room order). At the anchor this gives a second kick realisation on the same rooms |
| Readout | RO-lin as in the K = 5 pilot: ridge from the 1,316 standardised DN rates to e⊥, nested CV over the 12 rooms (5 outer, 4 inner folds). "Plan" is the plan's grid, λ from 1e-4 to 1e4 (decision 60). Offline, as decision 60's sensitivity: "wide" is λ from 1e-2 to 1e6 with one λ; "wide per output" is the same grid with one λ per output |
| Regime runs | `run_regime_check.py frontend` per g_fe on decision 20's own stimuli, gain 0.06875 mV, rates 0, 0.3 and 1 Hz. Networks: the identity, N5 seeds 2 and 4 (1c555d, 46984d) and N3c seeds 2 and 4 (f8fe9c, 3dc1cb); the tables use 1c555d and 3dc1cb |

## The decision rule as written before the run

Copied from the scratch plan (oppoint/plan.md, 03:36 on 2026-10-17; the grid started at 06:35). A point
"carries something" if **all** of the following hold:

1. **Regime:** decision 20's criterion holds at the point for the connectome and both rung instances on the
   regime runs (band 0.5 to 10 Hz for at least 20 of the 25 superclasses; under 2% of core neurons above
   100 Hz). The pilot's T1 share above 100 Hz must also be under 2%.
2. **Raw I:** under the plan's readout, the mean of N5-1c555d's and N3c-3dc1cb's raw I nominal is at least
   +0.05, and at least 0.05 above the same mean at the anchor on the same rooms (paired).
3. **The ego correction:** the same mean of I − I_ego nominal is at least 0.05.
4. **Entry still works:** T4.2 still lowers I − I_ego of N6 and of that mean by at least 10%, and both stay
   above zero (docs/04 E3).
5. **Robustness:** the wide per-output readout gives the same verdict on items 2 and 3. This is a
   sensitivity, not a gate.

The connectome is run and reported but does not enter the rule (principle 6; E3 "Pilot (D2)"). With one
instance per rung, the mean of the two stands in for "the median instance".

## Regime per point (decision 20)

The regime runs use decision 20's stimuli and gain 0.06875 mV. "In band" counts superclasses out of 25 with
a mean rate between 0.5 and 10 Hz. The T1 columns come from the pilot's own nominal streams.

| Point (g_fe, drive) | Connectome: in band, % > 100 Hz | N5-1c555d | N3c-3dc1cb | T1 nominal streams: % > 100 Hz (conn.; N5; N3c) | T1: DNs at or above 1 Hz mean (conn.; N5; N3c) | Decision 20 |
|---|---|---|---|---|---|---|
| 0.05, 1 Hz (anchor) | 22 of 25, 1.65% (pass) | 23 of 25, 0.98% (pass) | 21 of 25, 1.66% (pass) | 1.68; 1.00; 1.68 | 0.58; 0.65; 0.60 | **pass** |
| 0.05, off | 6 of 25, 1.21% (fail) | 8 of 25, 0.97% (fail) | 7 of 25, 1.21% (fail) | 1.22; 0.99; 1.22 | 0.11; 0.11; 0.16 | **fail** |
| 0.1, 1 Hz | 20 of 25, 2.68% (fail) | 20 of 25, 1.84% (pass) | 21 of 25, 2.68% (fail) | 2.72; 1.84; 2.70 | 0.59; 0.68; 0.60 | **fail** |
| 0.1, off | 5 of 25, 2.24% (fail) | 8 of 25, 1.79% (fail) | 7 of 25, 2.21% (fail) | 2.24; 1.82; 2.23 | 0.16; 0.23; 0.20 | **fail** |
| 0.2, 1 Hz | 19 of 25, 4.80% (fail) | 18 of 25, 3.84% (fail) | 20 of 25, 4.78% (fail) | 4.87; 3.87; 4.81 | 0.59; 0.71; 0.61 | **fail** |
| 0.2, off | 6 of 25, 4.33% (fail) | 7 of 25, 3.76% (fail) | 7 of 25, 4.29% (fail) | 4.37; 3.81; 4.32 | 0.20; 0.36; 0.23 | **fail** |

- With the drive off, the band fails at every gain (5 to 8 of 25): most superclasses fall silent without the
  kicks. The 0.3 Hz row of the regime runs, which was not run as a grid point, gives 7 to 10 of 25 at every
  gain, so it fails as well.
- At 1 Hz, g_fe 0.1 keeps the band (20 to 21 of 25) but puts 2.7% of the connectome's and N3c's neurons
  above 100 Hz. Only N5 stays under the bar there (1.84%). At g_fe 0.2 every network is at 3.8% or more.
- The regime runs carry a drive-alone reference ("alone" in the log: no central synapses). At 1 Hz it puts
  23 of 25 superclasses in band at every g_fe, and at 0 and 0.3 Hz it puts 0 or 1 of 25. The anchor's pass
  of the band is therefore carried by the kicks, as wp1-relaxed-point.md said of decision 20's point.
- The other two regime instances agree with the ones in the table: N5-46984d passes at (0.05, 1 Hz) and
  (0.1, 1 Hz), and N3c-f8fe9c only at (0.05, 1 Hz).

## Readout per point and role

The table gives held-out R² on e⊥, nominal condition, with three λ settings: the plan's grid / the wide grid
/ the wide grid with one λ per output. The R² per output is given under the plan's grid; then under the wide
per-output grid. ĝ is refitted on the twelve rooms (R² of e on f_c −0.150 for v_x, so ĝ is set to zero
there, and 0.573 for ω). The labels and e⊥ are identical at every point.

- "DNs the scene never reaches" is the share of the 1,316 DNs whose features are bit-identical between the
  full and the ego-only render over the whole room, time-weighted over rooms.
- "DNs at the drive-alone feature" is the share within 0.01 Hz of their own reconstructed kick train at
  every frame. It applies only with the drive on.

| Point | Role | I nominal: plan / wide / wide per output | I − I_ego nominal: plan / wide / wide per output | R² v_x, ω: plan; wide per output | I − I_ego T4.2 (plan) | DNs the scene never reaches | DNs at the drive-alone feature |
|---|---|---|---|---|---|---|---|
| 0.05, 1 Hz | connectome | −0.022 / +0.010 / +0.007 | +0.041 / +0.045 / +0.030 | −0.154, +0.111; −0.126, +0.140 | +0.016 | 0.76 | 0.65 |
| 0.05, 1 Hz | N5-1c555d | −0.148 / −0.077 / −0.078 | +0.029 / −0.001 / −0.001 | −0.223, −0.073; −0.142, −0.014 | +0.023 | 0.64 | 0.54 |
| 0.05, 1 Hz | N3c-3dc1cb | −0.020 / +0.006 / −0.007 | +0.068 / +0.062 / +0.032 | −0.142, +0.101; −0.137, +0.123 | +0.044 | 0.70 | 0.59 |
| 0.05, off | connectome | +0.038 / +0.043 / +0.022 | +0.047 / +0.057 / +0.017 | −0.089, +0.164; −0.124, +0.169 | −0.042 | 0.87 | — |
| 0.05, off | N5-1c555d | −0.092 / −0.086 / −0.077 | +0.023 / −0.007 / +0.003 | −0.177, −0.006; −0.151, −0.003 | +0.022 | 0.88 | — |
| 0.05, off | N3c-3dc1cb | +0.045 / +0.045 / +0.049 | +0.109 / +0.104 / +0.070 | −0.103, +0.192; −0.093, +0.192 | +0.015 | 0.82 | — |
| 0.1, 1 Hz | connectome | −0.016 / +0.008 / +0.009 | +0.149 / +0.093 / +0.081 | −0.148, +0.116; −0.129, +0.146 | +0.069 | 0.72 | 0.60 |
| 0.1, 1 Hz | N5-1c555d | −0.124 / −0.062 / −0.068 | +0.055 / +0.017 / +0.010 | −0.212, −0.036; −0.147, +0.011 | +0.031 | 0.57 | 0.48 |
| 0.1, 1 Hz | N3c-3dc1cb | −0.011 / +0.019 / −0.006 | +0.153 / +0.101 / +0.060 | −0.152, +0.129; −0.165, +0.153 | +0.083 | 0.67 | 0.57 |
| 0.1, off | connectome | −0.004 / +0.019 / +0.000 | +0.116 / +0.106 / +0.052 | −0.176, +0.167; −0.175, +0.176 | +0.068 | 0.82 | — |
| 0.1, off | N5-1c555d | −0.011 / −0.011 / −0.033 | +0.108 / +0.080 / +0.048 | −0.104, +0.082; −0.149, +0.082 | +0.049 | 0.75 | — |
| 0.1, off | N3c-3dc1cb | +0.035 / +0.037 / −0.004 | +0.156 / +0.127 / +0.045 | −0.111, +0.181; −0.186, +0.177 | +0.140 | 0.78 | — |
| 0.2, 1 Hz | connectome | −0.063 / −0.020 / −0.003 | +0.093 / +0.056 / +0.058 | −0.250, +0.123; −0.152, +0.146 | +0.044 | 0.69 | 0.57 |
| 0.2, 1 Hz | N5-1c555d | −0.087 / −0.055 / −0.064 | +0.083 / +0.025 / +0.015 | −0.183, +0.008; −0.156, +0.028 | +0.046 | 0.52 | 0.44 |
| 0.2, 1 Hz | N3c-3dc1cb | +0.059 / +0.077 / +0.065 | +0.134 / +0.124 / +0.113 | −0.002, +0.121; −0.019, +0.149 | +0.074 | 0.65 | 0.54 |
| 0.2, off | connectome | −0.021 / −0.006 / +0.009 | +0.103 / +0.082 / +0.064 | −0.220, +0.179; −0.153, +0.171 | +0.022 | 0.78 | — |
| 0.2, off | N5-1c555d | −0.032 / −0.027 / −0.032 | +0.112 / +0.073 / +0.058 | −0.116, +0.053; −0.118, +0.053 | +0.095 | 0.62 | — |
| 0.2, off | N3c-3dc1cb | +0.069 / +0.080 / +0.080 | +0.129 / +0.137 / +0.149 | −0.007, +0.145; −0.001, +0.160 | +0.030 | 0.75 | — |
| every point | N6 | +0.202 / +0.185 / +0.205 | +0.070 / +0.040 / +0.121 | +0.118, +0.287; +0.134, +0.275 | +0.069 | — | — |

N6 does not depend on g_fe or the drive, and its stored values are bit-identical at all six points. With the
drive on, the median DN has a mean rate of 1.02 to 1.05 Hz and a feature SD of 3.20 to 3.25 Hz at every
gain: that is the 1 Hz kick train through the 50 ms filter. With the drive off, the median DN's mean rate is
0 Hz at every gain. The stored I and I − I_ego on the plan's grid equal the refits above to the printed digit.

### The decision rule per point

"Rung mean" is the mean of N5-1c555d and N3c-3dc1cb; all values use the plan's grid unless marked.

| Point | 1 regime | 2 rung-mean raw I; paired minus anchor | 3 rung-mean I − I_ego | 4 T4.2: N6; rung mean (I − I_ego) | 5 wide per output: raw I; paired; I − I_ego | Carries something |
|---|---|---|---|---|---|---|
| 0.05, 1 Hz | pass | −0.084; 0 (fail) | +0.049 (fail; 0.0486) | 0.070 → 0.069 (2%); 0.049 → 0.034 (31%) (fail) | −0.042; 0; +0.015 | **no** |
| 0.05, off | fail | −0.024; +0.061 (fail) | +0.066 (pass) | 0.070 → 0.069 (2%); 0.066 → 0.019 (72%) (fail) | −0.014; +0.029; +0.036 | **no** |
| 0.1, 1 Hz | fail | −0.068; +0.016 (fail) | +0.104 (pass) | 0.070 → 0.069 (2%); 0.104 → 0.057 (45%) (fail) | −0.037; +0.005; +0.035 | **no** |
| 0.1, off | fail | +0.012; +0.096 (fail) | +0.132 (pass) | 0.070 → 0.069 (2%); 0.132 → 0.095 (28%) (fail) | −0.019; +0.024; +0.047 | **no** |
| 0.2, 1 Hz | fail | −0.014; +0.070 (fail) | +0.109 (pass) | 0.070 → 0.069 (2%); 0.109 → 0.060 (45%) (fail) | +0.001; +0.043; +0.064 | **no** |
| 0.2, off | fail | +0.019; +0.103 (fail) | +0.120 (pass) | 0.070 → 0.069 (2%); 0.120 → 0.062 (48%) (fail) | +0.024; +0.066; +0.103 | **no** |

- No point passes. Item 2 (raw I at least +0.05) fails everywhere under both readouts; the highest rung mean
  is +0.019 on the plan's grid and +0.024 per output, both at (0.2, off).
- Item 1 passes only at the anchor, which then fails items 2 and 3.
- Item 4 fails at every point for a reason outside the grid. On these twelve rooms T4.2 lowers N6's
  I − I_ego only from 0.070 to 0.069 on the plan's grid, against 0.074 to 0.052 (30%) on the K = 5 pilot's
  sixteen rooms. With the wide per-output grid the drop is 0.121 to 0.098 (19%). Whether T4.2 enters
  therefore depends on the room set and the λ grid at these sample sizes (open question 3).

## The anchor against the K = 5 pilot on the same rooms

The K = 5 pilot (`openloop_pilot/cd38101e865fee9a`) ran the anchor's settings with different kicks: its
block index, and so its kick seed, follows its own sixteen-room order. Its stored states for the same three
instances were read on the grid's twelve rooms by the grid's own analysis (scratch `anchor12o.py`).

- **The blocks were taken in the grid's order (e08 first)**, so the outer and inner folds and ĝ are the
  grid's. Only the kick realisation differs.
- N6 has no kicks and comes out identical to the last digit, which confirms the match.

| Role | Source | I nominal: plan / wide per output | I_ego nominal: plan / wide per output | I − I_ego nominal: plan / wide per output | I − I_ego T4.2 (plan) | DNs never reached | DNs at drive alone |
|---|---|---|---|---|---|---|---|
| connectome | K = 5 pilot's kicks | −0.025 / +0.008 | −0.073 / −0.026 | +0.048 / +0.035 | +0.006 | 0.76 | 0.65 |
| connectome | grid anchor | −0.022 / +0.007 | −0.062 / −0.023 | +0.041 / +0.030 | +0.016 | 0.76 | 0.65 |
| N5-1c555d | K = 5 pilot's kicks | −0.158 / −0.081 | −0.193 / −0.077 | +0.035 / −0.004 | +0.024 | 0.64 | 0.54 |
| N5-1c555d | grid anchor | −0.148 / −0.078 | −0.177 / −0.077 | +0.029 / −0.001 | +0.023 | 0.64 | 0.54 |
| N3c-3dc1cb | K = 5 pilot's kicks | −0.030 / −0.006 | −0.125 / −0.048 | +0.095 / +0.042 | +0.055 | 0.70 | 0.59 |
| N3c-3dc1cb | grid anchor | −0.020 / −0.007 | −0.088 / −0.039 | +0.068 / +0.032 | +0.044 | 0.70 | 0.59 |
| N6 | both | +0.202 / +0.205 | +0.132 / +0.083 | +0.070 / +0.121 | +0.069 | — | — |

**The kick-seed spread** (grid minus K = 5, one second realisation per core, so a size and not an SD):
- Raw I differs by +0.003 to +0.010 on the plan's grid and by −0.001 to +0.003 per output.
- I − I_ego differs by −0.027 to −0.005 on the plan's grid (N3c the largest) and by −0.010 to +0.002 per
  output.
- For the rung means: raw I +0.010, I − I_ego −0.016.
- The never-reached and drive-alone shares agree to two digits.

**The fold assignment matters more than the kicks.** The same K = 5 states read in their own room order
(e00 first; scratch `anchor12.py`; ĝ R² −0.075 and 0.550 instead of −0.150 and 0.573) give the following,
against the grid anchor:
- raw I higher by 0.030 to 0.047 for the cores (connectome +0.025, N5 −0.104, N3c +0.009);
- I − I_ego of N6 at 0.040 instead of 0.070, although N6 has no kicks at all.

So on twelve rooms, which rooms share an outer fold moves I by up to about 0.05: as much as item 2's
threshold. Paired comparisons inside the grid share the folds, so this does not enter them, but it does
enter any comparison with a record that orders its rooms differently.

## Reading

1. **No point other than the anchor passes decision 20.** With the drive off, the band fails at every gain
   (5 to 8 of 25 superclasses). With it on, g_fe 0.1 puts 2.7% of the connectome's and N3c's neurons above
   100 Hz, and g_fe 0.2 puts 3.8 to 4.8% of every network's neurons there. The gain and drive grid cannot
   move the point inside the plan's criterion, as the stored regime grid predicted (plan.md, item 5).
2. **Raw I stays near zero for every core at every point.** No core's raw I nominal exceeds +0.07 at any
   point under any λ setting. The highest is N3c-3dc1cb with +0.069 on the plan's grid and +0.080 with the
   wide grids at (0.2, off). The connectome ranges from −0.063 to +0.038, with its best at (0.05, off).
   N5-1c555d is below zero at every point (−0.148 to −0.011). As at K = 5, the cores' only signal is in ω
   (R² up to 0.19). v_x is predicted worse than its mean everywhere, except N5's +0.011 under the wide
   per-output grid at (0.1, 1 Hz). N6 on the same rooms has +0.202.
3. **The best I − I_ego values (about 0.15) sit at points that fail the criterion.** They are N3c +0.156 at
   (0.1, off), N3c +0.153 and the connectome +0.149 at (0.1, 1 Hz). Each is a raw I near zero (−0.016 to
   +0.035) minus an ego-only readout far below zero (−0.12 to −0.17). Under the wide per-output grid they
   shrink to +0.045, +0.060 and +0.081. As in the K = 5 record (reading 4), they are differences of two
   readouts near or below the constant predictor, not information a readout can use.
4. **The visual path through the core reaches a minority of the DN pool at any gain tried.**
   - The share of DNs the scene never reaches stays between 0.52 and 0.88 across all points and cores (the
     dashboard's "0.57 to 0.88" left out N5's 0.52 at (0.2, 1 Hz)). It is 0.87 for the connectome at
     (0.05, off).
   - With the kicks on, 44 to 65% of DNs fire their own kick train and nothing else.
   - With the kicks off, the median DN is silent and only 11 to 36% of DNs reach a 1 Hz mean on the T1
     streams.
   - So without kicks most DNs are silent or constant, and with kicks most of them are a clock the scene
     never touches.
   - Raising g_fe from 0.05 to 0.2 with the drive off lowers the connectome's never-reached share only from
     0.87 to 0.78, and it breaks the 100 Hz bar on the way.
5. **The anchor's kick-seed spread** (section above) sets the scale for the paired differences between
   points.
   - With the folds matched, a second kick realisation moves the rung-mean raw I by 0.010 and the rung-mean
     I − I_ego by 0.016.
   - The paired raw-I gains over the anchor at (0.05, off), (0.1, off), (0.2, 1 Hz) and (0.2, off) are
     +0.06 to +0.10. They are larger than that spread, so the drive-off and high-gain points do move raw
     I. They move it from about −0.08 to about 0, not to +0.05.
   - Changing which rooms share a fold moves I by up to 0.05. Any comparison across records needs the same
     room order.

### What this says for the sub-threshold background (decision 58)

What a sub-threshold background can change:
- It removes the forced spikes. At 1 Hz the kicks are on average 84% of a DN's standardised feature variance
  (K = 5 offline check), and 44 to 65% of DNs are exactly their kick train. A background that depolarises
  without firing takes that noise out of the readout's input.
- It lifts membrane potentials toward threshold, so a visual input that is now sub-threshold at a DN or
  upstream of it could make it fire. That would lower the share of DNs the scene never reaches.

What it cannot change by itself:
- The drive-off points are the background-free limit of the same network. There, 82 to 88% of the DNs at
  g_fe 0.05 and 0.1 are never reached, and the highest rung-mean raw I is +0.019.
- Quadrupling the visual gain (0.05 to 0.2) moves the never-reached share only by about 0.1, and it fails
  the 100 Hz bar.
- So the reach of the visual path is at least partly a question of connectivity (how many DNs sit downstream
  of the VPNs within a few synapses, with enough weight) and of gain, not only of the background.

**Hypothesis**:
- A sub-threshold background will remove the clock noise but will lower the never-reached share only for
  DNs that already receive sub-threshold visual drive.
- If the visual path's reach is set by connectivity, the never-reached share at the new point will stay
  near the drive-off values (above 0.7 for the connectome at g_fe 0.05), and raw I will stay under +0.05.
- If it is set by the background, the share will fall well below the anchor's 0.76, and raw I will rise.

**Test**, written before the run:
- **At decision 58's new point:** on the same twelve rooms, the same three instances and the same streams,
  report:
  1. the never-reached share;
  2. the share of DNs with S(nominal, ego) above 0.1;
  3. raw I and I − I_ego on the plan's grid and the wide per-output grid;
  4. paired against the anchor and the (0.05, off) point;
  5. a background-alone reference with the front end off, which must show no forced spikes.
- **On the CPU, before the GPU day:** take the stored states of (0.05, off) and (0.2, off) and ask:
  - Is the set of reached DNs nested across gains?
  - Do the never-reached DNs sit further from the VPNs (shortest weighted path, or summed VPN-to-DN weight
    over two to three synapses) than the reached ones, in the connectome and in N3c?
- If they do, the background question and the connectivity question separate before any GPU time.

## Cost ledger (from the log)

| Item | Value |
|---|---|
| Final launch under the GPU 0 lock | 06:35:45 to 12:07:37: **5.53 h** (plan: 4.6 to 7.3 h) |
| Regime runs (three g_fe; 5 networks × 3 rates each, plus the drive-alone reference) | 4.6 min |
| Per point (wall) | 0.05 off 29.5 min (see the stale-output note); 0.1 1 Hz 60.6; 0.2 1 Hz 71.4; 0.05 1 Hz 53.7; 0.1 off 43.9; 0.2 off 68.3. Sum 5.46 h |
| Core states per role (log, 12 rooms × 4 streams, about 3,714 model s) | g_fe 0.05: 616 to 968 s; 0.1 off: 627 to 645 s; 0.1 1 Hz: 651 to 1,125 s; 0.2: 1,108 to 1,145 s. That is 0.17 to 0.31 wall s per model s per stream. At g_fe 0.1 (1 Hz) and 0.2, the spike buffer's capacity doubled on every block (24 and 36 doublings per point) |
| CPU parity block (connectome, e08, 4 streams) | 4.1 to 7.1 min per point. It passed at every point (r_active at least 0.99988) |
| Offline readouts (CPU, after the lock) | 12:07:37 to 12:59:00: 51 min |
| First launch (scratch configs, 06:04 to about 06:35) | about 30 min of GPU time, of which the anchor-off point's states were reused (below) |
| Disk | 3.7 GB per point, 22 GB for six. Regime runs about 1.4 MB each |

## Stale output from the aborted launches

The log records three launches (two slips, docs/status/progress.md 06:36).

**The first launch** started at 06:04 on the scratch configs (git c58b6ff, one dirty file).
- It meant to run the regime runs only, but went on to the grid. Its processes were still writing at
  06:34:59, after the second launch had started.
- It left complete regime runs from the scratch configs: `E1_regime_check/da2181375b8358e5`,
  `2fc9aaedef1f07d1` and `41e5f98e8f3079fa`. Their numbers equal the final runs' line for line.
- **Under openloop_pilot it left no separate directory.** The scratch and committed configs of (0.05, off)
  differ only in their first comment line, and the pilot's hash is taken over the settings. So both hash to
  the same `openloop_pilot/1342c036817b38a9`.
- The final launch resumed the following files from that directory instead of recomputing them:
  - the connectome's states for all twelve rooms (written 06:17 to 06:26);
  - N5-1c555d's states for e08, e00, e01, e04 and e06 (06:29 to 06:34);
  - the CPU parity block (06:29).

**The second launch** (06:33, scratch configs, git 3e44122) was stopped inside its first regime run. It left
the incomplete `E1_regime_check/14855445d6636e84` (no results.yaml; four of five rates files).

Nothing has been deleted. Notes on these directories:
- No flybrain/ or scripts/ file changed between c58b6ff and the final run's 98b34a1, and the step is
  deterministic. So the resumed states are expected to equal a recomputation. That has not been checked
  bit for bit.
- The board's phrase "a stale pilot directory for the scratch config's hash" does not match the disk. There
  is no such directory under openloop_pilot. The stale outputs are the four regime directories above, plus
  the first launch's files inside `1342c036817b38a9`, which the record uses.
- `find_runs.py` matches runs by config path, so it does not pick up the scratch-path regime directories.
- Whether to keep or remove them is for the orchestrator.

## Figure

`data/figures/wp3-oppoint-grid/oppoint_grid.png` and `.svg` (dark: `oppoint_grid.dark.png`, `.svg`).
- Top panel: I − I_ego nominal per point. Bottom panel: raw I nominal per point.
- Each panel shows N5-1c555d, N3c-3dc1cb, the connectome (star) and N6 (diamond).
- Filled markers use the plan's λ grid; hollow markers use the wide grid with one λ per output.
- Points that fail decision 20 are shaded and labelled "regime fail".
- The dashed line is the rule's 0.05.
- The first column is the K = 5 pilot's stored states read on the same twelve rooms in the grid's order
  (the kick-seed spread).
- Drawn by a scratch script in the project style; it is not a run of its own and has no manifest. Footer:
  "diagnostic, 2026-10-17".

![I − I_ego and raw I per point and role](../../data/figures/wp3-oppoint-grid/oppoint_grid.png)

## Open questions

1. **The connectivity test above.** Is the reach of the visual path limited by the background or by the
   wiring and gain? The CPU part needs only the stored drive-off states and the graph. Should it run before
   decision 58's GPU day?
2. **The rule for the new point.** Should the K = 5 read on the twelve rooms after the regime check (decision
   58) use this record's rule? That means items 2 and 3 paired against this anchor, on both λ settings
   (decision 60), with the never-reached share reported beside them.
3. **T4.2's entry on twelve rooms.** N6's I − I_ego drops by 2% under T4.2 here, against 30% on the sixteen
   rooms of the K = 5 pilot. Condition entry at K = 19 depends on the room set at this size, and on the λ
   grid (19% under the wide per-output grid). Should entry be read on the full room set only?
4. **v_x.** It is predicted worse than its mean by every core at every point, and ĝ is zero for it. Should
   the pilot records report I per output beside the mean (decision 60 already adds the wide grid)?
5. **The stale regime directories** (four under E1_regime_check) and the resumed states in
   `1342c036817b38a9`: keep them as they are, with this note, or rerun the (0.05, off) point clean for
   provenance (about 50 min of GPU time)?
6. **One instance per rung.** The grid cannot separate the operating point from instance variation. The
   instances were chosen as medians at the anchor, which is itself a point-dependent choice.
