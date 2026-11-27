# WP3 record: the K = 5 open-loop pilot on T1 streams (2026-10-17)

Status: 2026-10-17, morning. **A pilot at K = 5 on sixteen T1 training rooms, not the test; nothing
registered.** Every number below is a pilot value under the stand-ins of the run (listed in its
results.yaml) and under decisions 3, 10, 20 and 23. Nothing here is a gate decision, a condition-entry
decision or a value of Delta; it is what the pilot shows and what it does not. Authorities: docs/04
sections 1.2 (effect size), 1.6 to 1.9 (I, e⊥, N6, the ego correction), E3 "Pilot (D2)" (condition entry,
target variance, noise ceiling) and the "Reported with every H1 result" paragraph; PI decisions 20 to 23 and
53 (docs/decisions/pi-decisions-2026-10-12.md).

Source: `data/derived/openloop_pilot/cd38101e865fee9a/` (results.yaml, run_card.yaml, manifest.yaml,
states/, states_n6/, states_cpu/), MLflow run `89968b409e6e48b29bd3ff86c69c0e89`, log
`~/data/flybrain/logs/t1pilot.log` from line 98. Run 14:44:50 on 2026-10-16 to 02:34:21 on 2026-10-17, exit
0, 11.8 h under the GPU 0 lock.

## Settings

| Item | Value |
|---|---|
| Config | `experiments/E3_openloop/pilot_t1_k5_ego.yaml` (run card config hash e19bd72e…, git fdeefcc, clean) |
| Scene blocks | 16 training rooms of the timing batch `20261016T083157Z` (episode seeds 1,000,000 to 1,000,015, up to 90 s each; 1,163.9 s robot time, 58,195 frames of 20 ms per stream) |
| Ego streams | the ego-only re-render `20261016T112003Z` (clutter and people hidden), paired per room |
| Conditions | nominal; T4.1 (C01 lost); T4.2 (C01, C03); T4.3 (C01, C03, C04); each on the nominal and the ego render (8 streams per room). Covered share of the eye: nominal 0.917, T4.1 0.897, T4.2 0.563, T4.3 0.227 (log) |
| Substrates | the connectome (identity `abdbef8f…`), five instances each of N5, N1, N3c (ladder/0.3, ties_fixed, seeds 0 to 4), N6 beside them (all VPN currents, 50 ms filter, no core) |
| Operating point | g_fe 0.05 (one-point grid; VPN rate 23.4 Hz at calibration, 18.3 Hz mean on the connectome's nominal streams), Poisson 1 Hz at 0.06875 mV into every core neuron, warm-up 300 ms, s = 1, deterministic GPU step (decision 3), kick seed 0 + block index |
| Teacher | labels from seed 0, seed 1 for the noise ceiling; label lag 0 |
| Readout | RO-lin (`flybrain/readout/ridge.py`): ridge from the 1,316 standardised DN filtered rates to e⊥ (v_x, ω), nested CV over the 16 rooms as blocks (5 outer, 4 inner folds), λ from 1e-4 to 1e4 |
| Statistic | I − I_ego per instance and condition (decision 23); raw I secondary |

## What I is here

I = `ridge.information_retained` as `run_openloop_pilot.readouts` calls it: the nested-CV ridge predicts
e⊥ = e − ĝ(f_c) on each outer fold's held-out rooms from a fit on the other rooms (features standardised on
the training rooms, scale max(SD, 1 Hz)); the held-out predictions of all five folds are pooled and scored
as the **unclipped R² per output against the pooled mean of e⊥**, then averaged over v_x and ω. I = 0 means
the held-out predictions are as good as predicting the overall mean of e⊥; **I < 0 means they are worse
than that constant** on the held-out rooms (the fit transfers noise or room-specific structure that does
not hold in other rooms). I_ego is the same quantity with the features taken from the ego-only render of
the same rooms against the same e⊥. I − I_ego is how much better the full render's readout does than the
ego-only render's; when both are negative it measures how much less badly, not information retained in
absolute terms.

A recomputation from the stored states on the CPU (scratch, see "Side checks") reproduces the stored I to
6e-16 for five fits.

## Per-instance table

I (held-out R² on e⊥, full render):

| Instance | nominal | T4.1 | T4.2 | T4.3 |
|---|---|---|---|---|
| connectome | +0.021 | −0.008 | −0.050 | −0.126 |
| N5-a9f549 | −0.071 | −0.085 | −0.096 | −0.155 |
| N5-695045 | −0.112 | −0.115 | −0.118 | −0.138 |
| N5-1c555d | −0.117 | −0.111 | −0.119 | −0.146 |
| N5-bc57d5 | −0.091 | −0.100 | −0.115 | −0.156 |
| N5-46984d | −0.117 | −0.122 | −0.133 | −0.149 |
| N1-8b236d | −0.113 | −0.104 | −0.131 | −0.142 |
| N1-af82dc | −0.112 | −0.110 | −0.129 | −0.138 |
| N1-c11471 | −0.095 | −0.094 | −0.111 | −0.142 |
| N1-e9af50 | −0.081 | −0.086 | −0.102 | −0.145 |
| N1-95ca00 | −0.061 | −0.078 | −0.093 | −0.139 |
| N3c-8a1dad | +0.017 | −0.028 | −0.075 | −0.137 |
| N3c-6b2b2c | +0.012 | −0.017 | −0.071 | −0.131 |
| N3c-f8fe9c | +0.001 | −0.020 | −0.064 | −0.137 |
| N3c-02df61 | +0.022 | −0.013 | −0.064 | −0.124 |
| N3c-3dc1cb | +0.007 | −0.016 | −0.059 | −0.131 |
| **N6** | **+0.222** | **+0.243** | **+0.200** | **+0.083** |

I_ego (the same, ego-only render):

| Instance | nominal | T4.1 | T4.2 | T4.3 |
|---|---|---|---|---|
| connectome | −0.045 | −0.073 | −0.082 | −0.137 |
| N5-a9f549 | −0.115 | −0.121 | −0.111 | −0.160 |
| N5-695045 | −0.133 | −0.134 | −0.127 | −0.139 |
| N5-1c555d | −0.146 | −0.140 | −0.137 | −0.149 |
| N5-bc57d5 | −0.135 | −0.129 | −0.130 | −0.162 |
| N5-46984d | −0.137 | −0.138 | −0.133 | −0.150 |
| N1-8b236d | −0.139 | −0.139 | −0.139 | −0.146 |
| N1-af82dc | −0.135 | −0.133 | −0.132 | −0.143 |
| N1-c11471 | −0.123 | −0.127 | −0.128 | −0.143 |
| N1-e9af50 | −0.126 | −0.128 | −0.128 | −0.150 |
| N1-95ca00 | −0.102 | −0.119 | −0.107 | −0.148 |
| N3c-8a1dad | −0.072 | −0.096 | −0.104 | −0.151 |
| N3c-6b2b2c | −0.076 | −0.099 | −0.110 | −0.140 |
| N3c-f8fe9c | −0.064 | −0.098 | −0.113 | −0.141 |
| N3c-02df61 | −0.063 | −0.086 | −0.102 | −0.138 |
| N3c-3dc1cb | −0.079 | −0.106 | −0.119 | −0.140 |
| **N6** | **+0.148** | **+0.168** | **+0.148** | **+0.130** |

I − I_ego (decision 23's statistic):

| Instance | nominal | T4.1 | T4.2 | T4.3 |
|---|---|---|---|---|
| connectome | +0.067 | +0.065 | +0.032 | +0.011 |
| N5-a9f549 | +0.045 | +0.036 | +0.015 | +0.005 |
| N5-695045 | +0.021 | +0.019 | +0.009 | +0.002 |
| N5-1c555d | +0.029 | +0.030 | +0.017 | +0.003 |
| N5-bc57d5 | +0.045 | +0.029 | +0.014 | +0.006 |
| N5-46984d | +0.020 | +0.016 | −0.001 | +0.001 |
| N1-8b236d | +0.026 | +0.035 | +0.007 | +0.004 |
| N1-af82dc | +0.023 | +0.023 | +0.003 | +0.005 |
| N1-c11471 | +0.028 | +0.034 | +0.017 | +0.001 |
| N1-e9af50 | +0.045 | +0.042 | +0.026 | +0.005 |
| N1-95ca00 | +0.042 | +0.041 | +0.014 | +0.009 |
| N3c-8a1dad | +0.089 | +0.067 | +0.030 | +0.014 |
| N3c-6b2b2c | +0.088 | +0.082 | +0.038 | +0.009 |
| N3c-f8fe9c | +0.065 | +0.078 | +0.049 | +0.004 |
| N3c-02df61 | +0.085 | +0.074 | +0.038 | +0.014 |
| N3c-3dc1cb | +0.086 | +0.090 | +0.059 | +0.009 |
| **N6** | **+0.074** | **+0.074** | **+0.051** | **−0.046** |

## Rung medians and ranges (K = 5)

| Rung | Quantity | nominal | T4.1 | T4.2 | T4.3 |
|---|---|---|---|---|---|
| N5 | I | −0.112 [−0.117, −0.071] | −0.111 [−0.122, −0.085] | −0.118 [−0.133, −0.096] | −0.149 [−0.156, −0.138] |
| N1 | I | −0.095 [−0.113, −0.061] | −0.094 [−0.110, −0.078] | −0.111 [−0.131, −0.093] | −0.142 [−0.145, −0.138] |
| N3c | I | +0.012 [+0.001, +0.022] | −0.017 [−0.028, −0.013] | −0.064 [−0.075, −0.059] | −0.131 [−0.137, −0.124] |
| N5 | I_ego | −0.135 [−0.146, −0.115] | −0.134 [−0.140, −0.121] | −0.130 [−0.137, −0.111] | −0.150 [−0.162, −0.139] |
| N1 | I_ego | −0.126 [−0.139, −0.102] | −0.128 [−0.139, −0.119] | −0.128 [−0.139, −0.107] | −0.146 [−0.150, −0.143] |
| N3c | I_ego | −0.072 [−0.079, −0.063] | −0.098 [−0.106, −0.086] | −0.110 [−0.119, −0.102] | −0.140 [−0.151, −0.138] |
| N5 | I − I_ego | +0.029 [+0.020, +0.045] | +0.029 [+0.016, +0.036] | +0.014 [−0.001, +0.017] | +0.003 [+0.001, +0.006] |
| N1 | I − I_ego | +0.028 [+0.023, +0.045] | +0.035 [+0.023, +0.042] | +0.014 [+0.003, +0.026] | +0.005 [+0.001, +0.009] |
| N3c | I − I_ego | +0.086 [+0.065, +0.089] | +0.078 [+0.067, +0.090] | +0.038 [+0.030, +0.059] | +0.009 [+0.004, +0.014] |
| all 15 | I − I_ego median | +0.045 | +0.036 | +0.017 | +0.005 |

## The connectome against each rung

Descriptive at K = 5: rank among the six values (1 = highest), the rung's median and SD (ddof 1), D =
connectome − rung median and z = (connectome − rung mean) / rung SD as docs/04 1.2 defines it, and the
upper-tail rank p (smallest possible 1/6 = 0.167). **With five instances the SD is a crude estimate (its
own relative error is about 35%), so these z values are indicative only**; a z of 5 against an SD of 0.003
says the rung's five values are tight, not that the gap is large. The values equal the pilot's stored
`rank_test_descriptive` to 1e-9.

On I − I_ego (the statistic):

| Rung | Condition | Connectome | Rung median | Rung SD | Rank | D | z | p |
|---|---|---|---|---|---|---|---|---|
| N5 | nominal | +0.067 | +0.029 | 0.012 | 1 of 6 | +0.038 | +2.85 | 0.167 |
| N5 | T4.1 | +0.065 | +0.029 | 0.008 | 1 of 6 | +0.035 | +4.81 | 0.167 |
| N5 | T4.2 | +0.032 | +0.014 | 0.007 | 1 of 6 | +0.017 | +2.83 | 0.167 |
| N5 | T4.3 | +0.011 | +0.003 | 0.002 | 1 of 6 | +0.008 | +3.60 | 0.167 |
| N1 | nominal | +0.067 | +0.028 | 0.010 | 1 of 6 | +0.039 | +3.46 | 0.167 |
| N1 | T4.1 | +0.065 | +0.035 | 0.007 | 1 of 6 | +0.029 | +4.00 | 0.167 |
| N1 | T4.2 | +0.032 | +0.014 | 0.009 | 1 of 6 | +0.018 | +2.04 | 0.167 |
| N1 | T4.3 | +0.011 | +0.005 | 0.003 | 1 of 6 | +0.007 | +2.12 | 0.167 |
| N3c | nominal | +0.067 | +0.086 | 0.010 | 5 of 6 | −0.020 | −1.59 | 0.833 |
| N3c | T4.1 | +0.065 | +0.078 | 0.009 | 6 of 6 | −0.014 | −1.61 | 1.000 |
| N3c | T4.2 | +0.032 | +0.039 | 0.012 | 5 of 6 | −0.007 | −0.99 | 0.833 |
| N3c | T4.3 | +0.011 | +0.009 | 0.004 | 3 of 6 | +0.002 | +0.24 | 0.500 |

On raw I (secondary): the connectome ranks 1 of 6 against N5 and N1 in every condition (D +0.016 to
+0.134) and 1 or 2 of 6 against N3c (D +0.005 to +0.014; z +1.17 to +2.66).

The connectome on docs/04's axis from median N5 (0) to I(N6) (1), on I − I_ego: nominal 0.84, T4.1 0.79,
T4.2 0.46, T4.3 −0.16 (N6 below the N5 median there). dI_N6 = connectome − N6 on I − I_ego: −0.007,
−0.010, −0.020, +0.058; on raw I: −0.200, −0.251, −0.250, −0.209.

Delta by `analysis/sesoi.sesoi` on these rung medians (I − I_ego; N1 and N3c as the confirmatory rungs; for
reading only, since Delta is to come from the K = 19 pilot over the entering conditions): best rung N3c in
every condition; gap to the N5 median 0.057, 0.049, 0.024, 0.006; Delta 0.0115 (nominal) and the 0.01 floor
in T4.1 to T4.3.

## The N6 line

N6 (no core) has I 0.222 nominal, 0.243 T4.1, 0.200 T4.2, 0.083 T4.3: losing the front camera does not
lower it, losing front and left lowers it by 0.022 (10%), losing three lowers it by 0.138 (62%). Its ego-only
I is high on T1 (0.148, 0.168, 0.148, 0.130), so its I − I_ego is 0.074, 0.074, 0.051 and −0.046: under T4.3
the ego-only render predicts e⊥ better than the full render for N6.

## Condition entry

docs/04 E3: a held-out condition enters if it lowers I for N6 and for the median pilot instance by at least
10% of nominal and leaves both above zero; decision 23 reads I as I − I_ego. "Median pilot instance" is
taken as the median over the 15 rung instances; the per-rung medians give the same verdicts except where
noted.

| Condition | N6: nominal → condition (drop) | Median instance: nominal → condition (drop) | Enters (I − I_ego) |
|---|---|---|---|
| T4.1 | 0.0739 → 0.0742 (−0.4%, a rise) | 0.0446 → 0.0358 (20%) | **no**: N6 does not drop (N5 and N1 medians also do not, N3c drops 9%) |
| T4.2 | 0.0739 → 0.0515 (30%) | 0.0446 → 0.0165 (63%) | **yes**: both drop by more than 10% and stay above zero (per rung 49 to 55%) |
| T4.3 | 0.0739 → −0.0465 (163%) | 0.0446 → 0.0049 (89%) | **no**: N6 falls below zero |

On raw I (secondary) no condition enters: the median instance is below zero in every condition (−0.081
nominal), and N6's T4.2 drop is 9.8%, just under 10%.

So at this pilot only T4.2 would enter under decision 23's reading. docs/04 section 1.7 already foresees a
T4.1 too mild to enter; T4.3 failing because N6's I − I_ego goes negative is not foreseen there.

## Teacher target, noise ceiling, CPU parity, g_fe

- **Target variance** (docs/04 E3: Var(e⊥) at least 20% of Var(y) within 1.5 m of an obstacle or agent):
  0.951 (v_x) and 1.533 (ω) over 52,868 near steps of 58,195: passes. Var(e)/Var(y) overall 0.905 and
  3.609; e non-zero on 95.7% and 95.8% of steps.
- **ĝ(f_c)**: out-of-fold R² of e on f_c −0.043 for v_x (ĝ set to zero) and 0.576 for ω (ĝ used).
- **Noise ceiling** (R² of e between teacher seeds 0 and 1, bar 0.9): pooled 0.972 and 0.973: passes.
  Per room it is above 0.9 in 12 of 16 rooms for both outputs; room e03 is −0.151 and −0.256, room e09
  0.709 and 0.294, room e02 0.708 and 0.916, room e05 0.936 and 0.696.
- **CPU parity** (connectome, room e00, all 8 streams, GPU deterministic step against the CPU): pooled r
  0.999995 over 5,953 active DN-stream pairs, all 5,953 within tolerance, mean 8.399 against 8.398 Hz;
  passes at rate level (the spike trains diverge with the summation order, as stated in the results).
  CPU 977 s against GPU 145 s for that room.
- **g_fe**: fixed at 0.05 by a one-point grid (the 30 Hz target therefore without effect); VPN rate 23.4 Hz
  in the calibration; on the nominal streams the VPN mean is 18.2 to 21.9 Hz across the 16 cores and the
  DN mean 5.5 to 10.4 Hz; 1.0 to 1.7% of neurons above 100 Hz; 57 to 65% of DNs at or above 1 Hz mean
  (the loop-room pilot at 2 Hz drive: 98%).

## Figure

`data/figures/wp3-t1-pilot-k5/i_minus_i_ego.png` and `.svg` (dark: `i_minus_i_ego.dark.png`, `.svg`): per
condition, each instance's I − I_ego as a point, the rung medians as bars, the connectome as a star and N6
as an open diamond; footer "pilot, 2026-10-17". Drawn from results.yaml by a scratch script in the project
style (`flybrain/viz/style.py`), no run of its own, no manifest. The pilot's own figures are in
`data/figures/E3_pilot/e3-openloop-t1-k5-ego-smoke-cd38101e865fee9a/`.

![I − I_ego per instance and condition](../../data/figures/wp3-t1-pilot-k5/i_minus_i_ego.png)

## Beside the loop-room K = 5 pilot

From docs/decisions/wp3-d2-stats-k5-ego.md and `openloop_pilot/96de8aa9cbfbd787` (16 loop-room blocks of
30 s, nominal and T4.1 only, Poisson 2 Hz, g_fe 0.05 at VPN 24.3 Hz):

| Quantity | Loop room (96de8aa9) | T1 (this pilot) |
|---|---|---|
| Core I nominal, all 16 cores | −0.079 to −0.040 | −0.117 to +0.022 |
| Core I_ego nominal | −0.132 to −0.114 | −0.146 to −0.045 |
| Connectome I − I_ego nominal; T4.1 | 0.047; 0.044 (lowest of the 16 on T4.1) | 0.067; 0.065 (above every N5 and N1, below all five N3c on T4.1) |
| Rung medians I − I_ego T4.1: N5, N1, N3c | 0.061, 0.066, 0.058 | 0.029, 0.035, 0.078 |
| N6 I nominal; T4.1 | 0.120; 0.140 | 0.222; 0.243 |
| N6 I_ego nominal; T4.1 | −0.018; −0.006 | 0.148; 0.168 |
| N6 I − I_ego nominal; T4.1 | 0.138; 0.146 | 0.074; 0.074 |
| Var(e⊥)/Var(y) near (v_x, ω) | 0.397, 0.898 | 0.951, 1.533 |
| Noise ceiling pooled | 0.983, 0.978 | 0.972, 0.973 |
| DNs at or above 1 Hz (connectome) | 98% | 57% |

In the loop room the three rungs sat within 0.01 of one another and the connectome was lowest; on T1 N3c
sits about 0.05 above N5 and N1 and the connectome between them. N6's ego-only readout went from nothing to
0.15, which halves its I − I_ego. The settings differ in drive (2 Hz against 1 Hz), room set, episode
length and conditions, so the contrast says what changed together, not which change caused what.

## Reading: what the data support and what they do not

1. **Every core's readout retains near zero of the avoidance target on these streams.** Raw I on nominal
   is +0.001 to +0.022 for the connectome and the five N3c instances and −0.117 to −0.061 for N5 and N1;
   under camera loss every core falls below zero (T4.3: −0.156 to −0.124). Out of fold, no core's DN pool
   predicts e⊥ much better than a constant, and most predict it worse.
2. **The connectome and N3c sit above N5 and N1, all within a few hundredths of zero.** On raw I the gap is
   about 0.1 on nominal; on I − I_ego the N3c median is 0.086 against 0.029 (N5) and 0.028 (N1), and the
   connectome (0.067) is above all ten N5 and N1 instances in every condition (p 1/6, the smallest K = 5
   allows) and below the N3c median in nominal, T4.1 and T4.2. These are pilot orderings at K = 5 on 16
   rooms; they do not support a rung class or a claim about routing.
3. **N6 retains 0.22 on nominal and drops under T4.3** (to 0.083 raw, −0.046 as I − I_ego), with no drop
   under T4.1 and a 10% drop under T4.2.
4. **The ego correction for the cores is of the same size as I itself.** I_ego − I on nominal is −0.020 to
   −0.089 per core, while |I| is 0.001 to 0.117. The cores' I − I_ego is positive because the ego-only
   readouts are further below zero than the full ones, as in the loop room; it is a difference of two
   readouts that are both near or below the constant predictor.
5. **What the data do not support:** that any core transmits avoidance-relevant information to its DNs in
   a form RO-lin can use at this point (it may or may not; the readout cannot tell at these values), that
   the rung ordering reflects connectome structure rather than the operating point or the rate statistics
   of each rung (N3c's DNs fire 9.8 to 10.4 Hz against 5.5 to 7.4 Hz for N5 and N1), or any causal reading
   of the condition effects on the cores.

### Hypotheses for the near-zero core readouts (to test, not conclusions)

- **The operating point.** g_fe 0.05 is the edge of the relaxed regime band (decision 20 chose it from
  sweep rates; the VPN superclass is out of band at 18 to 22 Hz there). The visual drive into the core may
  be too weak relative to the background, or the gain may saturate the relevant paths. Test: the same
  readout over a short g_fe grid (for example 0.035, 0.05, 0.1) on a few rooms for the connectome and one
  instance per rung, on the CPU or one GPU night.
- **The 1 Hz Poisson drive dominating the DN rates.** The regime records warned that the point is a
  drive-alone pass (88.7 to 92.1% of neurons at the drive-alone rate; wp1-relaxed-point.md). Here the
  median DN mean rate is 1.01 to 1.02 Hz and the median DN feature SD 3.19 to 3.21 Hz in the five fits
  checked, which is what a 1 Hz Poisson train gives through the 50 ms filter (√(1 / (2 × 0.05 s)) = 3.16
  Hz). Test: a drive-alone readout (front end off) on the same rooms, and the share of DN feature variance
  shared between two kick seeds against that shared between two renders.
- **The readout's standardisation and λ grid.** The 1 Hz SD floor binds for only 0.3 to 2.1% of the DNs
  in the five fits checked, which makes it a weak candidate. In the same fits the inner CV picked λ = 1e4,
  the top of the grid, in all five outer folds: the ridge wants more shrinkage than the grid allows. A
  wider grid would most likely bring the negative I values toward zero from below; it would not by itself
  show information. Any change to RO-lin is the PI's call.
- **The teacher's target on T1 rooms.** The v_x part of e⊥ is predicted worse than the mean by every fit
  checked (R² −0.068 to −0.193; ĝ is zero for v_x), while ω is predicted at 0.11 to 0.12 by the connectome
  and N3c-02df61 (and −0.08 to −0.01 by N5-695045 and N1-95ca00). Room e03, where the teacher's own two
  seeds disagree (noise ceiling −0.15, −0.26), has per-room R² −0.6 to −1.1 in every fit checked. Test:
  report I per output and per room, and with the rooms below the 0.9 ceiling set aside as a sensitivity.
  N6's high ego-only I (0.15) suggests that much of what is predictable in e⊥ on T1 is in the room
  geometry the ego render keeps, not in clutter and people.
- **The 16-room sample.** 1,164 s of robot time per stream, five outer folds of three or four rooms each;
  below the 1,800 s per condition of decision 15. A room-level bootstrap of I would give the spread this
  record cannot.

## Side checks (scratch, CPU)

`scratchpad/t1pilot-analysis/diag.py` under `scripts/polite_run.sh -c 6 -m 32G -g none` (tmux `t1diag`,
log `~/data/flybrain/logs/t1diag.log`, 72 s, exit 0) recomputed five readouts from the stored states and
e⊥ (rebuilt as `run_d2_pilot_stats.perpendicular_error` does, with its check against the pilot's ĝ R²):

| Fit | I (stored) | R² v_x | R² ω | λ per outer fold | DN SD < 1 Hz | Median DN rate, SD |
|---|---|---|---|---|---|---|
| connectome nominal | +0.0214 (+0.0214) | −0.076 | +0.119 | 1e4 × 5 | 1.2% | 1.01 Hz, 3.19 Hz |
| connectome ego/nominal | −0.0453 (−0.0453) | −0.194 | +0.103 | 1e4 × 5 | 1.2% | 1.01 Hz, 3.19 Hz |
| N3c-02df61 nominal | +0.0220 (+0.0220) | −0.068 | +0.112 | 1e4 × 5 | 0.8% | 1.02 Hz, 3.20 Hz |
| N5-695045 nominal | −0.1124 (−0.1124) | −0.147 | −0.078 | 1e4 × 5 | 0.3% | 1.02 Hz, 3.21 Hz |
| N1-95ca00 nominal | −0.0606 (−0.0606) | −0.106 | −0.015 | 1e4 × 5 | 2.1% | 1.02 Hz, 3.20 Hz |

`scripts/run_d2_pilot_stats.py` was not run on this pilot: it reads T4.1 only, needs a leak-check run on
the same pilot (none exists for `cd38101e865fee9a`), assumes 30 s blocks for the replay rule and writes a
`D2_pilot_stats` output and an MLflow run. The decision-23 quantities above were computed directly from
results.yaml with the repository's `analysis.rank_test.effect` and `rank_p` and `analysis.sesoi.sesoi`
(`scratchpad/t1pilot-analysis/tables.py`), which reproduce the pilot's stored z, D and p.

## Cost ledger (from the run card and results.yaml)

| Item | Value |
|---|---|
| Wall under the lock | 11.8 h (14:44:54 to 02:34:21); stage sum 11.7 h |
| Front-end cache | 4,316 s (16 rooms × 8 streams; CPU 0.373 s per robot s) |
| Core states | 34,367 s (9.5 h) for 16 cores × 16 rooms × 8 streams on the GPU deterministic step: 1,674 to 2,802 s per core; 0.18 to 0.30 wall s per model s per stream (A1 assumes 0.1 GPU s per model s) |
| CPU parity room | 977 s |
| Readouts | 2,333 s cores, 192 s N6 |
| Labels | 13 s (stored, 0.0056 CPU s per robot s per seed) |
| Twin renders (earlier, for the ledger) | nominal batch 6.85 GPU s per robot s, ego batch 3.20 (A2 assumes 0.025; renderer-bound) |
| GPU peak allocated | 0.82 GB (own process) |
| Disk | 39 GB for the pilot directory (states 37 GB, states_n6 2.3 GB, states_cpu 0.18 GB); the loop-room pilot was 7.6 GB for 16 × 4 streams of 30 s |

## Questions for the PI

1. **Whether the K = 19 pilot proceeds at this point, or an operating-point check comes first.** At g_fe
   0.05 and 1 Hz drive every core's raw I is near or below zero, so the K = 19 pilot would fix Delta,
   replay lengths and condition entry on differences of near-constant readouts. A check first would cost
   little: the readout on a few rooms over a short g_fe grid and a drive-alone run, for the connectome and
   one instance per rung, before the K = 19 states (about 9.5 GPU-hours per 16 cores at this pilot's rate,
   and 37 GB) are spent.
2. **What docs/04's wording "the core transmits front-end information with rung-dependent loss" implies
   here.** By the rule it is the wording when dI_N6 does not exceed Delta; on I − I_ego that holds in
   nominal, T4.1 and T4.2 (dI_N6 −0.007 to −0.020). But on raw I the cores transmit almost nothing a linear
   readout can use (connectome 0.021 against N6 0.222), and under T4.3 dI_N6 is +0.058, above Delta, only
   because N6's own I − I_ego goes negative. Does the wording require a positive raw I (or a minimum
   I_nom) before it applies?
3. **Condition entry with N6's ego correction.** Only T4.2 enters on I − I_ego; T4.3 fails because N6's
   ego-only readout beats its full readout. Should entry read N6 on raw I (where T4.3 enters for N6 and
   T4.2 misses by 0.2 points) while the cores read I − I_ego, or stay as decision 23 has it?
4. **The readout.** λ sits at the top of its grid in every fit checked, and v_x is predicted worse than the
   mean throughout. Whether a wider λ grid, I reported per output, or a sensitivity without room e03
   belongs in the K = 19 plan.
