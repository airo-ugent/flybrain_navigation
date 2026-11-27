# WP3 record: the K = 5 open-loop pilot on T1 streams at the sub-threshold point (2026-10-20)

Status: 2026-10-20, afternoon. **A pilot at K = 5 on sixteen T1 training rooms at a candidate point, not the
test; nothing here is part of the registration; every number is a smoke until the registration note is
filed.** Every number below is a pilot value under the stand-ins of the run (listed in its results.yaml) and
under decisions 3, 10, 20, 23, 58 and 60. Nothing here is a gate decision, a condition-entry decision, an
operating-point decision or a value of Delta; it is what the pilot shows and what it does not. The point
(kicks of 0.5 of the rest-to-threshold distance at 20 Hz) is recorded with its caveat (decision 62): it passes
decision 20 at 2 per rung and fails it at 19 per rung by one N1 instance (17 of 19; N1-8b236d, one of this
pilot's five N1 instances, is one of the two failing). This record is the companion of
docs/decisions/wp3-t1-pilot-k5.md (the same pilot at the old point) and follows its sections, so the two read
side by side; old-point values are given in brackets. Authorities: docs/04 sections 1.2, 1.6 to 1.9, E3 "Pilot
(D2)" and the "Reported with every H1 result" paragraph; PI decisions 20 to 23, 53 and 58 to 62
(docs/decisions/pi-decisions-2026-10-12.md).

Source: `data/derived/openloop_pilot/f7564e8dd37e10ef/` (results.yaml, run_card.yaml, manifest.yaml,
states/, states_n6/, states_cpu/), MLflow run `2a27f734a8dd4330bdbb562ba5a30c7c` (the attempt that wrote the
results; six earlier MLflow runs are named under "Stale or reused outputs"), log
`~/data/flybrain/logs/t1pilot-sub.log`. Launched 16:53:56 on 2026-10-19, results 12:11:43 on 2026-10-20, exit
0 at 12:12:35, after five launches (the last one in four attempts). The old point:
`data/derived/openloop_pilot/cd38101e865fee9a/` (wp3-t1-pilot-k5.md). The twelve-room read at the same point:
`openloop_pilot/75ddd36324b8a800` (wp3-subthreshold-point.md).

## Settings

| Item | Value |
|---|---|
| Config | `experiments/E3_openloop/subthreshold/pilot_t1_k5_ego_f05_r20.yaml` (config hash 8203fea2…; run card git ae59593, clean). It differs from the old pilot's `pilot_t1_k5_ego.yaml` only in run_id, `drive_hz: 20.0` and `kick_frac: 0.5` |
| Scene blocks | the same 16 training rooms of the timing batch `20261016T083157Z` in the same order (e00 first; episode seeds 1,000,000 to 1,000,015; 1,163.9 s robot time, 58,195 frames of 20 ms per stream) |
| Ego streams | the ego-only re-render `20261016T112003Z`, paired per room |
| Conditions | nominal; T4.1 (C01 lost); T4.2 (C01, C03); T4.3 (C01, C03, C04); each on the nominal and the ego render (8 streams per room) |
| Front end | the stored front-end cache `data/derived/frontend_cache/68d9cf1e77830221` (written 2026-10-08 to 10-16; read, not rebuilt; the old pilot's cache) |
| Substrates | the connectome (identity `abdbef8f…`), five instances each of N5, N1, N3c (ladder/0.3, ties_fixed, seeds 0 to 4), N6 beside them (all VPN currents, 50 ms filter, no core): the old pilot's instances |
| Operating point | g_fe 0.05 (one-point grid; VPN rate 28.1 Hz at calibration [23.4 Hz]), gain 0.06875 mV, Poisson kicks of 0.5 × 7 mV = 3.5 mV at 20 Hz into every core neuron [Shiu's kick, 17.19 mV, at 1 Hz]; mean background depolarisation 1.40 ± 1.57 mV (wp1-subthreshold-drive.md); a single kick never fires a resting neuron, two or three within a few ms do (the drive alone fires unconnected neurons at 1.0 Hz). Warm-up 300 ms, s = 1, deterministic GPU step (decision 3), kick seed 0 + block index (the same block indices as the old pilot, so the same kick times, smaller and twenty times as many) |
| Teacher | labels from seed 0, seed 1 for the noise ceiling; label lag 0 (the labels, ĝ and e⊥ are bit-identical to the old pilot's: the `teacher` block of the two results files is equal) |
| Readout | RO-lin (`flybrain/readout/ridge.py`) as in the old pilot: ridge from the 1,316 standardised DN filtered rates to e⊥ (v_x, ω), nested CV over the 16 rooms as blocks (5 outer, 4 inner folds), λ from 1e-4 to 1e4 (decision 60; the wide grid as a sensitivity below) |
| Statistic | I − I_ego per instance and condition (decision 23); raw I secondary |

I is defined and computed exactly as in wp3-t1-pilot-k5.md ("What I is here"): the unclipped held-out R² on
e⊥ averaged over v_x and ω; I < 0 means worse than predicting the pooled mean on the held-out rooms. The room
order, the folds and e⊥ are the old pilot's, so every difference below is paired by instance and room and
comes from the drive alone. **N6 has no core and no kicks: its values are bit-identical in the two pilots**
(checked on all four quantities in all four conditions).

## Per-instance table

Each cell: the sub-threshold point, the old point in brackets.

I (held-out R² on e⊥, full render):

| Instance | nominal | T4.1 | T4.2 | T4.3 |
|---|---|---|---|---|
| connectome | −0.014 [+0.021] | −0.035 [−0.008] | −0.071 [−0.050] | −0.128 [−0.126] |
| N5-a9f549 | −0.092 [−0.071] | −0.099 [−0.085] | −0.115 [−0.096] | −0.142 [−0.155] |
| N5-695045 | −0.113 [−0.112] | −0.119 [−0.115] | −0.124 [−0.118] | −0.132 [−0.138] |
| N5-1c555d | −0.120 [−0.117] | −0.119 [−0.111] | −0.132 [−0.119] | −0.142 [−0.146] |
| N5-bc57d5 | −0.111 [−0.091] | −0.117 [−0.100] | −0.130 [−0.115] | −0.150 [−0.156] |
| N5-46984d | −0.119 [−0.117] | −0.123 [−0.122] | −0.135 [−0.133] | −0.136 [−0.149] |
| N1-8b236d | −0.116 [−0.113] | −0.113 [−0.104] | −0.126 [−0.131] | −0.131 [−0.142] |
| N1-af82dc | −0.114 [−0.112] | −0.112 [−0.110] | −0.126 [−0.129] | −0.133 [−0.138] |
| N1-c11471 | −0.103 [−0.095] | −0.109 [−0.094] | −0.123 [−0.111] | −0.131 [−0.142] |
| N1-e9af50 | −0.098 [−0.081] | −0.094 [−0.086] | −0.117 [−0.102] | −0.138 [−0.145] |
| N1-95ca00 | −0.084 [−0.061] | −0.099 [−0.078] | −0.112 [−0.093] | −0.128 [−0.139] |
| N3c-8a1dad | −0.009 [+0.017] | −0.035 [−0.028] | −0.083 [−0.075] | −0.128 [−0.137] |
| N3c-6b2b2c | −0.024 [+0.012] | −0.048 [−0.017] | −0.090 [−0.071] | −0.132 [−0.131] |
| N3c-f8fe9c | −0.029 [+0.001] | −0.048 [−0.020] | −0.087 [−0.064] | −0.131 [−0.137] |
| N3c-02df61 | −0.007 [+0.022] | −0.033 [−0.013] | −0.078 [−0.064] | −0.125 [−0.124] |
| N3c-3dc1cb | −0.020 [+0.007] | −0.040 [−0.016] | −0.087 [−0.059] | −0.139 [−0.131] |
| **N6** | **+0.222** [same] | **+0.243** [same] | **+0.200** [same] | **+0.083** [same] |

I_ego (the same, ego-only render):

| Instance | nominal | T4.1 | T4.2 | T4.3 |
|---|---|---|---|---|
| connectome | −0.074 [−0.045] | −0.093 [−0.073] | −0.104 [−0.082] | −0.138 [−0.137] |
| N5-a9f549 | −0.123 [−0.115] | −0.125 [−0.121] | −0.129 [−0.111] | −0.146 [−0.160] |
| N5-695045 | −0.123 [−0.133] | −0.129 [−0.134] | −0.131 [−0.127] | −0.133 [−0.139] |
| N5-1c555d | −0.137 [−0.146] | −0.133 [−0.140] | −0.130 [−0.137] | −0.144 [−0.149] |
| N5-bc57d5 | −0.137 [−0.135] | −0.127 [−0.129] | −0.132 [−0.130] | −0.152 [−0.162] |
| N5-46984d | −0.132 [−0.137] | −0.132 [−0.138] | −0.139 [−0.133] | −0.142 [−0.150] |
| N1-8b236d | −0.128 [−0.139] | −0.126 [−0.139] | −0.128 [−0.139] | −0.133 [−0.146] |
| N1-af82dc | −0.123 [−0.135] | −0.121 [−0.133] | −0.126 [−0.132] | −0.134 [−0.143] |
| N1-c11471 | −0.121 [−0.123] | −0.118 [−0.127] | −0.127 [−0.128] | −0.134 [−0.143] |
| N1-e9af50 | −0.125 [−0.126] | −0.121 [−0.128] | −0.126 [−0.128] | −0.139 [−0.150] |
| N1-95ca00 | −0.104 [−0.102] | −0.116 [−0.119] | −0.116 [−0.107] | −0.134 [−0.148] |
| N3c-8a1dad | −0.079 [−0.072] | −0.099 [−0.096] | −0.095 [−0.104] | −0.131 [−0.151] |
| N3c-6b2b2c | −0.082 [−0.076] | −0.098 [−0.099] | −0.114 [−0.110] | −0.138 [−0.140] |
| N3c-f8fe9c | −0.077 [−0.064] | −0.105 [−0.098] | −0.100 [−0.113] | −0.132 [−0.141] |
| N3c-02df61 | −0.077 [−0.063] | −0.097 [−0.086] | −0.105 [−0.102] | −0.133 [−0.138] |
| N3c-3dc1cb | −0.083 [−0.079] | −0.099 [−0.106] | −0.091 [−0.119] | −0.139 [−0.140] |
| **N6** | **+0.148** [same] | **+0.168** [same] | **+0.148** [same] | **+0.130** [same] |

I − I_ego (decision 23's statistic):

| Instance | nominal | T4.1 | T4.2 | T4.3 |
|---|---|---|---|---|
| connectome | +0.060 [+0.067] | +0.059 [+0.065] | +0.032 [+0.032] | +0.010 [+0.011] |
| N5-a9f549 | +0.032 [+0.045] | +0.026 [+0.036] | +0.015 [+0.015] | +0.003 [+0.005] |
| N5-695045 | +0.010 [+0.021] | +0.010 [+0.019] | +0.007 [+0.009] | +0.001 [+0.002] |
| N5-1c555d | +0.017 [+0.029] | +0.014 [+0.030] | −0.002 [+0.017] | +0.002 [+0.003] |
| N5-bc57d5 | +0.026 [+0.045] | +0.010 [+0.029] | +0.002 [+0.014] | +0.002 [+0.006] |
| N5-46984d | +0.013 [+0.020] | +0.009 [+0.016] | +0.005 [−0.001] | +0.006 [+0.001] |
| N1-8b236d | +0.012 [+0.026] | +0.013 [+0.035] | +0.002 [+0.007] | +0.001 [+0.004] |
| N1-af82dc | +0.009 [+0.023] | +0.009 [+0.023] | −0.000 [+0.003] | +0.001 [+0.005] |
| N1-c11471 | +0.018 [+0.028] | +0.009 [+0.034] | +0.004 [+0.017] | +0.003 [+0.001] |
| N1-e9af50 | +0.027 [+0.045] | +0.027 [+0.042] | +0.009 [+0.026] | +0.002 [+0.005] |
| N1-95ca00 | +0.020 [+0.042] | +0.017 [+0.041] | +0.004 [+0.014] | +0.006 [+0.009] |
| N3c-8a1dad | +0.070 [+0.089] | +0.065 [+0.067] | +0.011 [+0.030] | +0.003 [+0.014] |
| N3c-6b2b2c | +0.059 [+0.088] | +0.050 [+0.082] | +0.024 [+0.038] | +0.006 [+0.009] |
| N3c-f8fe9c | +0.049 [+0.065] | +0.056 [+0.078] | +0.012 [+0.049] | +0.001 [+0.004] |
| N3c-02df61 | +0.070 [+0.085] | +0.063 [+0.074] | +0.027 [+0.038] | +0.009 [+0.014] |
| N3c-3dc1cb | +0.063 [+0.086] | +0.059 [+0.090] | +0.004 [+0.059] | −0.000 [+0.009] |
| **N6** | **+0.074** [same] | **+0.074** [same] | **+0.051** [same] | **−0.046** [same] |

(−0.000 is a value between −0.0005 and 0: N1-af82dc T4.2 −0.00001, N3c-3dc1cb T4.3 −0.0003.)

## Rung medians and ranges (K = 5)

Median [min, max] at the sub-threshold point; the old point's median in brackets.

| Rung | Quantity | nominal | T4.1 | T4.2 | T4.3 |
|---|---|---|---|---|---|
| N5 | I | −0.113 [−0.120, −0.092] (−0.112) | −0.119 [−0.123, −0.099] (−0.111) | −0.130 [−0.135, −0.115] (−0.118) | −0.142 [−0.150, −0.132] (−0.149) |
| N1 | I | −0.103 [−0.116, −0.084] (−0.095) | −0.109 [−0.113, −0.094] (−0.094) | −0.123 [−0.126, −0.112] (−0.111) | −0.131 [−0.138, −0.128] (−0.142) |
| N3c | I | −0.020 [−0.029, −0.007] (+0.012) | −0.040 [−0.048, −0.033] (−0.017) | −0.087 [−0.090, −0.078] (−0.064) | −0.131 [−0.139, −0.125] (−0.131) |
| all 15 | I median | −0.098 (−0.081) | −0.099 (−0.086) | −0.117 (−0.102) | −0.132 (−0.139) |
| N5 | I_ego | −0.132 [−0.137, −0.123] (−0.135) | −0.129 [−0.133, −0.125] (−0.134) | −0.131 [−0.139, −0.129] (−0.130) | −0.144 [−0.152, −0.133] (−0.150) |
| N1 | I_ego | −0.123 [−0.128, −0.104] (−0.126) | −0.121 [−0.126, −0.116] (−0.128) | −0.126 [−0.128, −0.116] (−0.128) | −0.134 [−0.139, −0.133] (−0.146) |
| N3c | I_ego | −0.079 [−0.083, −0.077] (−0.072) | −0.099 [−0.105, −0.097] (−0.098) | −0.100 [−0.114, −0.091] (−0.110) | −0.133 [−0.139, −0.131] (−0.140) |
| N5 | I − I_ego | +0.017 [+0.010, +0.032] (+0.029) | +0.010 [+0.009, +0.026] (+0.029) | +0.005 [−0.002, +0.015] (+0.014) | +0.002 [+0.001, +0.006] (+0.003) |
| N1 | I − I_ego | +0.018 [+0.009, +0.027] (+0.028) | +0.013 [+0.009, +0.027] (+0.035) | +0.004 [−0.000, +0.009] (+0.014) | +0.002 [+0.001, +0.006] (+0.005) |
| N3c | I − I_ego | +0.063 [+0.049, +0.070] (+0.086) | +0.059 [+0.050, +0.065] (+0.078) | +0.012 [+0.004, +0.027] (+0.038) | +0.003 [−0.000, +0.009] (+0.009) |
| all 15 | I − I_ego median | +0.026 (+0.045) | +0.017 (+0.036) | +0.005 (+0.017) | +0.002 (+0.005) |

Paired change of the nominal values (sub-threshold minus old, per instance):
- **Raw I** fell for every core: connectome −0.035; N3c −0.026 to −0.036 (median −0.032); N5 −0.001 to
  −0.021 (median −0.001); N1 −0.002 to −0.023 (median −0.008).
- **I_ego** fell for the connectome (−0.028) and N3c (−0.003 to −0.014) and rose slightly for most N5 and N1
  instances (−0.008 to +0.012).
- **I − I_ego** fell for every core: connectome −0.007, N5 −0.007 to −0.019, N1 −0.010 to −0.022, N3c −0.015
  to −0.030; the 15-instance median from 0.045 to 0.026.

## The connectome against each rung

Descriptive at K = 5, as in the old record: rank among the six values (1 = highest), the rung's median and SD
(ddof 1), D = connectome − rung median, z = (connectome − rung mean) / rung SD, upper-tail rank p (smallest
possible 1/6 = 0.167). **With five instances the SD is a crude estimate (relative error about 35%), and the
rung SDs here are 0.002 to 0.013, so z values of 4 to 8 say the five values are tight, not that the gap is
large.** The values equal the pilot's stored `rank_test_descriptive` to 1e-9 (recomputed with
`analysis.rank_test.effect` and `rank_p`). The old rank is in the last column.

On I − I_ego (the statistic):

| Rung | Condition | Connectome | Rung median | Rung SD | Rank | D | z | p | Old rank |
|---|---|---|---|---|---|---|---|---|---|
| N5 | nominal | +0.060 | +0.017 | 0.009 | 1 of 6 | +0.042 | +4.40 | 0.167 | 1 |
| N5 | T4.1 | +0.059 | +0.010 | 0.007 | 1 of 6 | +0.048 | +6.15 | 0.167 | 1 |
| N5 | T4.2 | +0.032 | +0.005 | 0.006 | 1 of 6 | +0.028 | +4.28 | 0.167 | 1 |
| N5 | T4.3 | +0.010 | +0.002 | 0.002 | 1 of 6 | +0.008 | +4.02 | 0.167 | 1 |
| N1 | nominal | +0.060 | +0.018 | 0.007 | 1 of 6 | +0.042 | +5.97 | 0.167 | 1 |
| N1 | T4.1 | +0.059 | +0.013 | 0.008 | 1 of 6 | +0.046 | +5.79 | 0.167 | 1 |
| N1 | T4.2 | +0.032 | +0.004 | 0.004 | 1 of 6 | +0.029 | +8.14 | 0.167 | 1 |
| N1 | T4.3 | +0.010 | +0.002 | 0.002 | 1 of 6 | +0.008 | +3.53 | 0.167 | 1 |
| N3c | nominal | +0.060 | +0.063 | 0.009 | 4 of 6 | −0.003 | −0.27 | 0.667 | 5 |
| N3c | T4.1 | +0.059 | +0.059 | 0.006 | 4 of 6 | −0.000 | −0.00 | 0.667 | 6 |
| N3c | T4.2 | +0.032 | +0.012 | 0.009 | 1 of 6 | +0.020 | +1.77 | 0.167 | 5 |
| N3c | T4.3 | +0.010 | +0.003 | 0.004 | 1 of 6 | +0.007 | +1.74 | 0.167 | 3 |

On raw I (secondary): the connectome ranks 1 of 6 against N5 and N1 in every condition (D +0.004 to +0.099;
z +1.29 to +8.68) and 3, 2, 1 and 2 of 6 against N3c (D +0.003 to +0.015; z +0.39 to +2.96; old ranks 2, 1,
1, 2).

The connectome on docs/04's axis from median N5 (0) to I(N6) (1), on I − I_ego: nominal 0.75 [0.84], T4.1
0.76 [0.79], T4.2 0.60 [0.46], T4.3 −0.16 [−0.16] (N6 below the N5 median there). dI_N6 = connectome − N6 on
I − I_ego: −0.014, −0.016, −0.019, +0.057 [−0.007, −0.010, −0.020, +0.058]; on raw I: −0.236, −0.277, −0.271,
−0.211 [−0.200, −0.251, −0.250, −0.209].

Delta by `analysis/sesoi.sesoi` on these rung medians (I − I_ego; N1 and N3c as the confirmatory rungs; for
reading only): best rung N3c in every condition; gap to the N5 median 0.046, 0.049, 0.008, 0.001 [0.057,
0.049, 0.024, 0.006]; Delta at the 0.01 floor in every condition [0.0115 nominal, the floor in T4.1 to T4.3].

## The N6 line

N6 has no core and does not depend on the drive: its values are the old pilot's to the last digit. I 0.222
nominal, 0.243 T4.1, 0.200 T4.2, 0.083 T4.3; I_ego 0.148, 0.168, 0.148, 0.130; I − I_ego 0.074, 0.074, 0.051,
−0.046. Every statement of the old record's N6 section holds unchanged.

## Condition entry

docs/04 E3: a held-out condition enters if it lowers I for N6 and for the median pilot instance by at least
10% of nominal and leaves both above zero; decision 23 reads I as I − I_ego. "Median pilot instance" is the
median over the 15 rung instances, as in the old record.

| Condition | N6: nominal → condition (drop) | Median instance: nominal → condition (drop) [old] | Enters (I − I_ego) [old] |
|---|---|---|---|
| T4.1 | 0.0739 → 0.0742 (−0.4%, a rise) | 0.0258 → 0.0173 (33%) [0.0446 → 0.0358, 20%] | **no**: N6 does not drop [no] |
| T4.2 | 0.0739 → 0.0515 (30%) | 0.0258 → 0.0046 (82%) [0.0446 → 0.0165, 63%] | **yes**: both drop by more than 10% and stay above zero [yes] |
| T4.3 | 0.0739 → −0.0465 (163%) | 0.0258 → 0.0023 (91%) [0.0446 → 0.0049, 89%] | **no**: N6 falls below zero [no] |

- Per rung on I − I_ego: under T4.1 the N5 and N1 medians now drop (42% and 31%; at the old point they did
  not), N3c's drops 7% [9%]. Under T4.2 the rung medians drop 74%, 80% and 80% and stay above zero (0.0046,
  0.0036, 0.0124), although two instances go to zero or below (N5-1c555d −0.002, N1-af82dc −0.00001).
- On raw I (secondary) no condition enters, as before: the median instance is below zero in every condition
  (−0.098 nominal), and N6's T4.2 drop is 9.8%, just under 10%.

**The verdicts are the old point's: only T4.2 would enter under decision 23's reading.** They are set by N6,
which the drive does not touch; the cores only change how far above zero the median stays under T4.2 (0.0046
here against 0.0165).

## Teacher target, noise ceiling, CPU parity, g_fe, rates

- **Target variance, ĝ and noise ceiling**: the labels and e⊥ are the old pilot's (the `teacher` blocks are
  equal), so the values are unchanged. Var(e⊥)/Var(y) within 1.5 m 0.951 (v_x) and 1.533 (ω) over 52,868 near
  steps of 58,195 (passes the 20% bar); ĝ out-of-fold R² −0.043 (v_x, ĝ set to zero) and 0.576 (ω); noise
  ceiling pooled 0.972 and 0.973 (passes the 0.9 bar), per room above 0.9 in 12 of 16 rooms, with e03 at
  −0.151 and −0.256.
- **CPU parity** (connectome, room e00, all 8 streams, the deterministic GPU step against the CPU): pooled r
  0.999994 over 6,797 active DN-stream pairs [0.999995 over 5,953], all within tolerance, mean 10.270 against
  10.268 Hz; passes at rate level. CPU 1,511 s against GPU 267 s for that room [977 s and 145 s]. The parity
  block was computed in the first launch (18:21 on 2026-10-19) and read back by every later one (see "Stale
  or reused outputs").
- **g_fe**: fixed at 0.05 by the one-point grid. The calibration's VPN rate is 28.1 Hz [23.4]: the kicks
  reach the VPNs as well.
- **Core rates on the nominal streams** (mean over the 16 rooms; sub-threshold [old]):

| Role | Core mean (Hz) | VPN mean (Hz) | DN mean (Hz) | Core neurons above 100 Hz | DNs at or above 1 Hz mean |
|---|---|---|---|---|---|
| connectome | 7.84 [6.10] | 22.3 [18.3] | 10.3 [8.4] | 1.81% [1.68%] | 0.64 [0.57] |
| N5 (5) | 6.31 to 6.44 [4.42 to 4.54] | 24.9 to 25.6 [20.9 to 21.9] | 9.4 to 10.0 [5.5 to 6.3] | 1.06 to 1.09% [1.00 to 1.02%] | 0.88 to 0.90 [0.65] |
| N1 (5) | 7.01 to 7.36 [4.95 to 5.14] | 23.6 to 23.7 [19.9 to 20.2] | 10.0 to 11.1 [6.7 to 7.4] | 1.26 to 1.30% [1.11 to 1.14%] | 0.60 to 0.64 [0.58 to 0.59] |
| N3c (5) | 7.92 to 8.01 [6.11 to 6.20] | 22.2 to 22.3 [18.2 to 18.3] | 11.7 to 12.4 [9.8 to 10.4] | 1.81 to 1.82% [1.65 to 1.68%] | 0.63 to 0.65 [0.59 to 0.60] |

  Every core stays under decision 20's 2% bar on T1 streams, the connectome and N3c closest to it (1.81 to
  1.82%). The DN share at or above 1 Hz rose most in N5 (0.65 to 0.89), less elsewhere (by 0.02 to 0.07); the
  drive alone at this point brings 88% of DNs to 1 Hz (wp3-subthreshold-point.md, section 5b), so the share
  is not a measure of scene drive. These agree with the twelve-room read (connectome 1.81%, DN 10.3 Hz,
  share 0.64; N5 0.89).

## The wide λ grid (decision 60's sensitivity)

Decision 60 keeps the plan's grid for the pilots and asks for the wide grid beside it. Neither K = 5 pilot
had it, so both were refitted from their stored states on the CPU (scratch `k5sub-record/wide.py`, the
grid record's nested CV `oppoint/readouts.ncv` in one pass for the three λ settings; nominal and T4.2 with
their ego streams, every role, all 16 rooms in the pilots' own order, ĝ as the pilots fit it). "Plan" is
1e-4 to 1e4, "wide" 1e-2 to 1e6 with one λ, "wide per output" the same with one λ per output. The plan-grid
refits equal the stored I to within 1e-6 for all 136 fits (the largest difference is 7e-8, float
summation order). Run under `scripts/polite_run.sh -c 6 -m 32G -g none` (tmux `k5subwide`, log
`~/data/flybrain/logs/k5subwide.log`, 12:29 to 12:48, exit 0).

The plan's grid picks its top value, 1e4, in all 320 outer folds of the core fits at each point (16 cores ×
4 streams × 5 folds); only N6 picks lower values. The wide grids pick 3e4 to 1e6
almost everywhere. As at the grid's points, the ridge wants more shrinkage than the plan's grid allows.

Nominal, sub-threshold point [old point]:

| Role | I: plan / wide / wide per output | I − I_ego: plan / wide / wide per output | R² v_x, ω: plan | R² v_x, ω: wide per output | I − I_ego T4.2: plan / wide per output |
|---|---|---|---|---|---|
| connectome | −0.014 / +0.007 / +0.008 [+0.021 / +0.047 / +0.043] | +0.060 / +0.028 / +0.023 [+0.067 / +0.061 / +0.035] | −0.102, +0.075 [−0.076, +0.119] | −0.082, +0.098 [−0.058, +0.144] | +0.032 / +0.017 [+0.032 / +0.017] |
| N5 median | −0.113 / −0.053 / −0.057 [−0.112 / −0.053 / −0.056] | +0.017 / −0.002 / −0.007 [+0.029 / −0.001 / −0.007] | −0.148, −0.081 [−0.147, −0.078] | −0.103, −0.011 [−0.103, −0.011] | +0.005 / +0.000 [+0.014 / −0.000] |
| N1 median | −0.103 / −0.053 / −0.057 [−0.095 / −0.055 / −0.057] | +0.018 / −0.004 / −0.010 [+0.028 / −0.002 / −0.007] | −0.151, −0.066 [−0.129, −0.063] | −0.105, −0.010 [−0.102, −0.009] | +0.004 / −0.000 [+0.014 / +0.000] |
| N3c median | −0.020 / −0.000 / −0.003 [+0.012 / +0.035 / +0.030] | +0.063 / +0.028 / +0.021 [+0.086 / +0.067 / +0.047] | −0.090, +0.060 [−0.068, +0.101] | −0.072, +0.082 [−0.049, +0.121] | +0.012 / +0.009 [+0.038 / +0.015] |
| N6 (both) | +0.222 / +0.235 / +0.217 | +0.074 / +0.070 / +0.117 | +0.170, +0.274 | +0.167, +0.268 | +0.051 / +0.087 |

(Rung medians are taken per column, so a row need not be one instance. Per instance, wide per output: raw I
N5 −0.058 to −0.053, N1 −0.058 to −0.054, N3c −0.010 to +0.015; I − I_ego N5 −0.008 to −0.004, N1 −0.011 to
−0.009, N3c +0.018 to +0.039.)

- **The fall of raw I at the new point is not an artefact of the λ grid.** Per output, the connectome falls
  by 0.035 (+0.043 to +0.008) and the five N3c instances by 0.027 to 0.034, as on the plan's grid; N5 and N1
  move by at most 0.004 except N1-e9af50 (−0.008) and N1-95ca00 (−0.017). The loss is in ω on both grids
  (connectome 0.119 to 0.075 on the plan's grid, 0.144 to 0.098 per output; N3c median 0.101 to 0.060 and
  0.121 to 0.082), as the twelve-room read found; v_x stays below its mean everywhere except N6.
- **Per output, N5 and N1 carry nothing on I − I_ego at either point** (all ten instances −0.011 to −0.004
  here, −0.010 to +0.001 at the old point): the plan grid's +0.01 to +0.03 for those rungs is the over-shrunk
  ego readout falling further below zero than the full one. The connectome (+0.023) and N3c (+0.018 to +0.039)
  keep a few hundredths. The connectome is above all ten N5 and N1 instances and ranks 3 of 6 against N3c
  [6 of 6 at the old point].
- **Condition entry under the wide per-output grid**: N6 drops 25% under T4.2 (0.117 to 0.087), but the median
  instance's I − I_ego at nominal is below zero at both points (−0.007; old −0.005), so the rule has no
  nominal value to lose and T4.2 does not enter on that reading. On the plan's grid it enters at both points
  (above).

## Figure

`data/figures/wp3-t1-pilot-k5-subthreshold/i_minus_i_ego.png` and `.svg` (dark: `i_minus_i_ego.dark.png`,
`.svg`): per condition, each instance's I − I_ego as a point at the old point (hollow, median as a dashed
tick) and at the sub-threshold point (filled, median as a bar), the connectome as a star (hollow old, filled
new) and N6 as one open diamond (the same at both points); footer "pilot, 2026-10-20". Drawn from the two
results.yaml files by a scratch script in the project style (`flybrain/viz/style.py`), no run of its own, no
manifest. The pilot's own figures are in
`data/figures/E3_pilot/e3-openloop-t1-k5-ego-subthreshold-f05-r20-smoke-f7564e8dd37e10ef/`.

![I − I_ego per instance and condition, the sub-threshold point beside the old point](../../data/figures/wp3-t1-pilot-k5-subthreshold/i_minus_i_ego.png)

## Beside the twelve-room read at the same point

The twelve-room read (`openloop_pilot/75ddd36324b8a800`, wp3-subthreshold-point.md section 4) ran four roles
on twelve of these rooms (e08 first, the grid's order; nominal and T4.2) and compared them with the grid's
anchor (Shiu's kick at 1 Hz, same rooms and order). This pilot gives the same comparison on all sixteen rooms,
all fifteen rung instances and four conditions, against the old K = 5 pilot (same rooms and order). Changes
are sub-threshold minus the old point, plan's λ grid, nominal.

| Quantity | Twelve rooms (sub − anchor) | Sixteen rooms (sub − old K = 5) |
|---|---|---|
| Raw I, connectome | −0.035 (−0.022 → −0.057) | −0.035 (+0.021 → −0.014) |
| Raw I, N3c | −0.044 (3dc1cb) | −0.027 (3dc1cb); median −0.032, range −0.026 to −0.036 |
| Raw I, N5 | +0.003 (1c555d) | −0.003 (1c555d); median −0.001, range −0.001 to −0.021 |
| Raw I, N1 | — (N1-c11471 only at the new point: −0.154) | −0.008 (c11471); median −0.008, range −0.002 to −0.023 |
| I − I_ego, connectome | +0.013 (0.041 → 0.054) | −0.007 (0.067 → 0.060) |
| I − I_ego, N3c | +0.000 (3dc1cb, 0.068 → 0.068) | −0.023 (3dc1cb); median −0.023 |
| I − I_ego, N5 | −0.002 (1c555d) | −0.012 (1c555d); median −0.012 |
| I − I_ego T4.2, cores | 0.002 to 0.015 | −0.002 to +0.032 (medians 0.005, 0.004, 0.012; connectome 0.032) |
| N6 I − I_ego, nominal → T4.2 | 0.070 → 0.069 (2%) | 0.074 → 0.051 (30%) |

- **Raw I** shows the twelve-room pattern on all sixteen rooms and all fifteen instances: it falls on the
  connectome (by the same 0.035) and on N3c, and barely moves on N5 and N1.
- **I − I_ego** differs. On twelve rooms the connectome's rose by 0.013 and N3c's stayed flat; on sixteen
  every core's falls (by 0.007 for the connectome and 0.015 to 0.030 for N3c), because the ego-only readouts
  fall less than the full ones (connectome, N3c) or rise (most N5 and N1 instances). The grid record found
  that the room set and fold assignment move I by up to 0.05 on twelve rooms (wp3-oppoint-grid.md, "The fold
  assignment matters more than the kicks"); the two reads use different rooms and folds, and the
  sixteen-room one is the paired comparison by instance.
- **T4.2 for N6** drops 30% on sixteen rooms and 2% on twelve, as the grid record found; the entry read on
  the full sixteen is the plan's, and it is the old pilot's verdict (above).

## Reading: what the data support and what they do not

1. **Every core's readout still retains near zero of the avoidance target.** Raw I on nominal is −0.029 to
   −0.007 for the connectome and the five N3c instances and −0.120 to −0.084 for N5 and N1; under camera loss
   every core falls further below zero (T4.3: −0.150 to −0.125). No core's DN pool predicts e⊥ better than a
   constant on the held-out rooms; at the old point the connectome and all five N3c instances were at or just
   above zero (+0.001 to +0.022), here none is.
2. **The sub-threshold background lowered raw I where there was anything to lower, and lowered I − I_ego
   everywhere.** Paired by instance, raw I fell by about 0.03 on the connectome and N3c and by 0.001 to 0.023
   on N5 and N1; I − I_ego fell by 0.007 (connectome) to 0.030 (N3c-6b2b2c). The fall on the connectome and N3c
   is the twelve-room read's (−0.035, −0.044 there), now on sixteen rooms and all five N3c instances; that
   read placed the loss in ω (R² 0.11 to 0.05 on the connectome).
3. **The orderings are the old point's, a little sharper.** On I − I_ego the connectome is above all ten N5
   and N1 instances in every condition (p 1/6, the smallest K = 5 allows), and the N3c median is above the N5
   and N1 medians in nominal and T4.1 (0.063 against 0.017 and 0.018). The connectome now sits at the N3c
   median in nominal and T4.1 (rank 4 of 6) and above all five N3c instances in T4.2 and T4.3, where the N3c
   instances fell more. These are pilot orderings at K = 5 on 16 rooms of differences between two readouts
   that are both below the constant predictor; they do not support a rung class or a claim about routing.
4. **Condition entry is unchanged** (only T4.2 enters on I − I_ego; none on raw I), because N6 decides it and
   N6 does not see the drive. Delta at this pilot would sit at its 0.01 floor in every condition.
5. **What this says about decision 58's premise.** The K = 5 pilot at the old point was read as clock noise
   from the kicks masking the scene in the DNs (wp1-subthreshold-drive.md: 76% of the connectome's DNs
   identical with and without the scene). At this point the kicks no longer fire neurons one for one and the
   DN code is no longer the kick train (wp3-subthreshold-point.md, section 5), yet the readout has less, not
   more. **So, consistent with wp3-subthreshold-point.md, the drive model was not what kept the cores near
   zero**: Shiu's kick at 1 Hz and the sub-threshold background give the same picture on all sixteen rooms
   and five instances per rung, raw I near or below zero for every core and N6 at 0.22 above them all.
6. **What the data do not support:** that any core transmits avoidance-relevant information to its DNs in a
   form RO-lin can use at this point; that the sub-threshold point is better or worse for the plan than the
   old one beyond these readouts (it fails decision 20 at 19 per rung by one N1 instance, and the drive alone
   still passes the band there); any causal reading of why raw I fell (the scene's added weak reach may be
   spike-time jitter rather than content, wp3-subthreshold-point.md open question 3).

The old record's hypotheses for the near-zero readouts stand as follows. The operating point: the grid
(g_fe 0.05 to 0.2, drive on and off) and now this drive model have been tried; none lifts the rung-mean raw
I to +0.05. The 1 Hz Poisson drive dominating the DN rates: removed here, with no gain. The readout's λ grid: the
wide grids lift raw I toward zero (connectome +0.008 per output) and remove N5's and N1's I − I_ego, but not
the fall at the new point (above). The teacher's target on T1 rooms (v_x below its mean throughout, room e03 below
the noise ceiling) and the 16-room sample: unchanged, untested here. What remains open is the connectivity
reading (the grid record's open question 1; wp3-subthreshold-point.md open question 2): the scene drives the
same 12 to 17% of the DN pool strongly at every point tried.

## Cost ledger (from the log, the stored files' times and results.yaml)

| Item | Value |
|---|---|
| Elapsed | 16:53:56 on 2026-10-19 to 12:12:35 on 2026-10-20: **19.3 h**, GPU 0 lock held throughout except about 9 minutes between launches [11.8 h for the old pilot] |
| Core states (the per-block walls in `ledger.core_wall_s_per_block`, each block counted once, in the launch that wrote it) | 54,918 s (**15.3 h**) for 16 cores × 16 rooms × 8 streams [34,367 s, 9.5 h]: 2,600 to 4,118 s per core [1,674 to 2,802]; 0.28 to 0.44 wall s per model s per stream [0.18 to 0.30]. Per rung: connectome 2,600 s, N5 3,184 to 4,040 s, N1 2,741 to 3,644 s, N3c 3,617 to 4,118 s |
| Spike-buffer doublings | 34 "capacity x1 exceeded; doubling" lines, all on N3c blocks: a block that overflows is rerun from its start with twice the buffer, so it runs about twice; 24 of the 62 N3c blocks computed in the last attempt did |
| CPU parity room | 1,511 s CPU (first launch) [977 s] |
| Readouts | 2,421 s cores, 193 s N6 (last attempt) [2,333 s, 192 s] |
| Labels, front end | 12 to 17 s per launch (read); the front-end cache read in about 16 minutes per launch (664 s in the last attempt, its first rooms warm), never rebuilt [4,316 s to build in the old pilot] |
| Restart overhead | each launch or attempt spent 10 to 24 minutes before new core work (cache read, g_fe calibration, reading every stored instance at about 20 s each): about 2 h over the seven restarts (launches 2 to 5 and attempts 2 to 4), plus about 16 minutes of blocks cut part-way (below) |
| GPU peak allocated | 8.78 GB (own process) [0.82 GB]: the doubled spike buffers on the N3c blocks |
| Host memory | about 7.5 GB of RAM per reloaded instance and about 14 GB per freshly computed one, all held until the readout stage (board, 00:52 and 05:00); 113 GB at 04:54 with eleven instances done |
| Disk | 41.9 GB for the pilot directory (states 39.2 GB, states_n6 2.45 GB, states_cpu 0.19 GB) = 39.0 GiB, the same arrays as the old pilot's "39 GB" |
| Twin renders (earlier, for the ledger) | nominal batch 6.85 GPU s per robot s, ego batch 3.20 (unchanged) |

### The launches and attempts

| Launch (log) | Cap, git | Span | End | Core work done (blocks written, from the files' times) |
|---|---|---|---|---|
| 1 | 96 GB; d055428 with 3 dirty files | 16:53:56 to 00:09:53 | killed by the OOM killer in its polite_run scope (exit 143; the machine's load near 190 from other users' jobs) | connectome (17:17 to 17:56), the CPU parity block (18:21), N5-a9f549, -695045, -1c555d, -bc57d5, -46984d (18:24 to 23:26), N1-8b236d e00 to e09 (23:32 to 00:08) |
| 2 | 96 GB; 9d470a9 | 00:16:34 to 00:17:29 | ended after 55 s at the torch start-up, "k5 exit 0"; replaced by launch 3 | none |
| 3 | 128 GB, resume loop; 9d470a9 | 00:17:34 to 00:49:32 | stopped by hand to raise the cap ("attempt 1 exit 143") | N1-8b236d e10 to e12 |
| 4 | 160 GB; 6adc073 | 00:49:39 to about 04:54 | stopped by hand at 113 GB of RAM (no exit line in the log) | N1-8b236d e13 to e15, N1-af82dc, -c11471, -e9af50, -95ca00 (01:25 to 04:32), N3c-8a1dad e00 and e01 |
| 5, attempt 1 | 160 GB, 140 GB RSS watchdog, up to eight retries; 344a0dd | 04:55:45 to 05:51:48 | CUDA out-of-memory at the spike buffer's growth (8.2 GB asked, 6.1 GB free beside another user's 75 GB job) | N3c-8a1dad e02 to e09 |
| 5, attempt 2 | the same | 05:52 to 06:50:20 | the same CUDA out-of-memory (5.8 GB free) | N3c-8a1dad e10 to e15, N3c-6b2b2c e00 and e01 |
| 5, attempt 3 | the same | 06:50:54 to 07:00:51 | stopped by hand to pick up the fix (exit 143) | none (stopped in the front-end read) |
| 5, attempt 4 | the same; run card ae59593, clean, with d529eb6's fix | 07:01:23 to 12:12:35 | exit 0, results 12:11:43 | N3c-6b2b2c e02 to e15, N3c-f8fe9c, -02df61, -3dc1cb (08:14 to 11:22), N6 (11:22 to 11:23), all readouts |

- **The card incidents.** Both CUDA out-of-memory errors were at the same place: when an N3c block overflowed
  its spike buffer, the x2 engine (7.6 GB) was built while the x1 engine (3.8 GB) still held its memory, beside
  the run's base of about 9 GB, on a card where another user's job held 75 GB. Fixed in two lines in
  `scripts/run_openloop_pilot.py` at 07:00 (commit d529eb6: the overflowed engine is deleted and the CUDA
  cache emptied before the larger one is built); attempt 4 ran with it and had no card error over 24
  doublings. Under the deterministic step the fix does not change outputs.
- **The memory incidents.** The pilot keeps every instance's states in RAM until the readout stage. At this
  drive a fresh instance holds about 14 GB, so sixteen did not fit the 96 GB cap that held the old pilot. The
  cap went to 128 GB, then 160 GB, then a watchdog was added; the lean fix (write and drop each instance's
  states as they are made) is not done.

## Stale or reused outputs

Nothing has been deleted; nothing here was rerun to replace them.

1. **The reloaded states.** Every launch after the first reused every `states/<role>/<block>.npz` already
   written and computed only the missing blocks. So most instances' states were computed in one launch and
   read in later ones, and four instances' states were written by two or three launches: N1-8b236d (launches
   1, 3 and 4), N3c-8a1dad (launch 4, launch 5 attempts 1 and 2), N3c-6b2b2c (launch 5 attempts 2 and 4).
   The table above gives each block's origin. The launches ran at four commits (d055428 with three dirty
   files, 9d470a9, 6adc073, 344a0dd) and the results at ae59593. Between d055428 and ae59593 the only change
   under `flybrain/` and `scripts/run_openloop_pilot.py` is d529eb6's five lines; the config hash and output
   directory are the same throughout (which files were dirty at the first launch is not recorded; the
   config and records were committed in 0b1a10a right after). The step is deterministic and each block's
   kicks are seeded by its index, so a reloaded block is expected to equal a recomputation; this has not
   been checked bit for bit.
2. **The CPU parity block** (`states_cpu/connectome`) was computed once, in launch 1 at 18:21, and read back
   by every later launch; the stored `device_parity.wall_s` keeps its first-launch times (CPU 1,511 s, GPU
   267 s).
3. **`stage_wall_s` in results.yaml is the last attempt's**: 19 to 20 s per reloaded instance for the
   connectome, N5, N1 and N3c-8a1dad (and 1.4 s for the parity block), and the full compute times for the
   four N3c instances it computed (N3c-6b2b2c's 3,192 s covers only its blocks e02 to e15). The per-block
   times in `ledger.core_wall_s_per_block` keep each block's compute time from the launch that wrote it; the
   ledger above uses those.
4. **Six MLflow runs without results**: d308b3b091584255b15ec5c399cdbb2d (launch 1),
   cf7fb0f455944010b316a232a5c4ab84 (3), c2c0861d7dfa42b2b6b2496479710380 (4),
   638ba7528bb249829a44f7d40beace33, bb94607e04ec440f96009fabbf6d0915 and 17d53d3754194b6f8d611fabeac03a9a
   (launch 5, attempts 1 to 3). Launch 2 opened no MLflow run. Only 2a27f734a8dd4330bdbb562ba5a30c7c (attempt
   4) carries the results.
5. **Blocks cut part-way** (computed and not written, so lost): N1-8b236d e10 in launch 1 (about 1 minute) and
   e13 in launch 3 (under a minute), N3c-8a1dad e02 in launch 4 (about 4 minutes), e10 in attempt 1 (about 5
   minutes), N3c-6b2b2c e02 in attempt 2 (about 5 minutes); a cut block leaves no file.
6. The board's 00:52 entry says "ten minutes of the seventh instance lost" at the 00:49 restart: the stored
   files show that launch 3 wrote three of N1-8b236d's blocks (e10 to e12) and only the block in progress was
   lost.

## Questions for the PI

1. **Whether the drive question is closed.** At both drive models the five-arm table on sixteen rooms is the
   same null: raw I near or below zero for every core, N6 at 0.22, the connectome above N5 and N1 and level
   with or above N3c on I − I_ego. The sub-threshold point lowered raw I and I − I_ego slightly and is a
   candidate that fails decision 20 at 19 per rung. Keep it as decision 58's drive for the K = 19 pilot, go
   back to Shiu's kick at 1 Hz (the point that passes decision 20 as written), or record both and choose by
   decision 20 alone?
2. **The CPU connectivity test before any further GPU time.** The orchestrator recommended it before this run
   (decision 61, option B) and the twelve-room record named it the direct next step: are the DNs the scene
   drives strongly (the same 12 to 17% at every point) the ones nearest the visual neurons? It needs only the
   stored states and the graph. Does it run now, before the K = 19 pilot or option C (writing the null into the
   amendment and the note)?
3. **What "the core transmits front-end information with rung-dependent loss" means at this pilot**, as the
   old record's question 2 asked: on I − I_ego dI_N6 is −0.014 to −0.019 in nominal to T4.2 (below Delta, so
   the rule's wording would apply), while on raw I the cores are 0.21 to 0.28 below N6. The answer applies
   to both points.
4. **Condition entry with N6's ego correction** (the old record's question 3): unchanged here, since N6 does
   not see the drive; only T4.2 enters on I − I_ego, T4.3 fails because N6's ego-only readout beats its full
   one. Still open.
5. **The pilot's memory.** It holds every instance's states in RAM until the readout (about 14 GB per fresh
   instance at this drive). A K = 19 pilot (58 cores) would need the lean path (write and drop per instance,
   read back for the readout). Should that change go in before any K = 19 run, at either point?
