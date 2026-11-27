# WP3 record: which DNs the scene reaches, against the wiring from the VPNs (2026-10-22)

Status: 2026-10-22. **A smoke on stored open-loop states, on the CPU, with no new core run. It is not the test
and nothing here is part of the registration. Every number is a smoke until the registration note is filed.**
Every number below is read from the stored states of seven open-loop runs. Each was taken under its own
stand-ins (listed in its results.yaml) and under decisions 3, 10, 20, 23 and 58. Nothing here is a gate
decision, a condition-entry decision, an operating-point decision or a value of Delta.

This record runs the CPU connectivity test that the grid record wrote before its run
(docs/decisions/wp3-oppoint-grid.md, "Reading", the test) and that the sub-threshold record carried forward
(docs/decisions/wp3-subthreshold-point.md, section 5 and open question 2). PI decision 63 (2026-10-22) asked
for it before the registration note: is the set of DNs the scene reaches nested across gains, and do the
unreached DNs sit further from the VPNs in the graph? The question behind it: is the null of the open-loop
reads a property of the wiring (reach set by connectivity) or of the readout path?

Authorities: docs/04 sections 1.3 and 1.6 to 1.9, E3 "Pilot (D2)"; docs/06 principle 6; PI decisions 20, 58
and 63 (docs/decisions/pi-decisions-2026-10-12.md).

Sources:
- Script `scripts/run_dn_reach.py` and its test `tests/unit/test_dn_reach.py`.
- Output `data/derived/dn_reach/5da4fa8cb39cb4b9/`: results.yaml, reach.npz, manifest.yaml (the source hashes
  of the seven runs' results and manifests, git state).
- Log `~/data/flybrain/logs/dn-reach.log` (the third launch, from line 79).
- Tables and figure: the scratch scripts `sprint32/{tables.py, figure.py}` in the session scratchpad. They
  read the output only.

| Point (g_fe, drive) | Run | Decision 20 (the grid and sub-threshold records) |
|---|---|---|
| 0.05, off | `openloop_pilot/1342c036817b38a9` | fail |
| 0.1, off | `openloop_pilot/837df3bd3c1608f8` | fail |
| 0.2, off | `openloop_pilot/ed4cd2936a720140` | fail |
| 0.05, 1 Hz (the anchor: Shiu's kick) | `openloop_pilot/63b76c3d234b22a8` | pass |
| 0.1, 1 Hz | `openloop_pilot/4c86d66f978609b2` | fail |
| 0.2, 1 Hz | `openloop_pilot/62572a50cabcf1ac` | fail |
| 0.05, sub-threshold (kicks 0.5 × 7 mV at 20 Hz) | `openloop_pilot/75ddd36324b8a800` | pass at 2 per rung; fail at 19 per rung by one N1 instance |

## Settings and stand-ins

| Item | Value |
|---|---|
| Rooms | The grid's twelve T1 training rooms in the grid's order (`experiments/E3_openloop/oppoint/oppoint_g005_d1.yaml`): e08 first, then e00, e01, e04, e06, e07, e10, e11, e12, e13, e14, e15. The script checks that every run holds the same rooms in the same order, with the same input map |
| Roles | The connectome (identity `abdbef8f…`), N5-1c555d and N3c-3dc1cb at all seven points; N1-c11471 at the sub-threshold point only. These are the stored roles of the runs, one instance per rung |
| Scene share S | Defined as in wp3-subthreshold-point.md 5(a): per DN and room, S = var(x_nominal − x_ego) / (var x_nominal + var x_ego) on the 50 ms filtered rate. S is 0 for identical traces and 1 for independent traces of equal variance, and 0 when both traces are constant. S̄ is its mean over the twelve rooms, weighted by each room's frame count |
| Strongly reached | S̄ > 0.5, as in the sub-threshold record. The script reproduces that record's counts (connectome 170 / 170 / 158, N5 159 / 74 / 32, N3c 238 / 224 / 226 at off / anchor / sub) |
| Nestedness | For two points, the share of the smaller set that lies inside the larger ("nested"), and the Jaccard index |
| Weights | Each role's core weights from `instance_weights` (`flybrain/core/operating_point.py`, the pilot's loader): pre × post signed synapse counts over the 70,722 core neurons. The identity instance is the connectome |
| VPN set and DN pool | From the input map `data/derived/input_map/68d9cf1e77830221`: 8,726 VPNs (`vpn_neurons`, the pilot's `op.vpn_ids`) and 1,316 DNs (`dn_pool`). 8,676 of the VPNs receive column input in `column_to_vpn`; the other 50 are kept, as in the pilot |
| Distances per DN | **path 1/\|w\|**: the shortest directed path from any VPN, with edge cost 1 / \|w\| (w is the signed synapse count, so a strong edge is short). **hops**: the same path counted in hops. **w1, w2, w3**: the summed k-synapse weight from the VPN set, Σ over VPNs of \|(W^k)[vpn, dn]\|. The sign is kept along each path and the absolute value is taken per VPN–DN pair before summing over VPNs. W³ is computed as W[vpn] @ (W @ W[:, dn]), dense in the 1,316 DN columns only |
| Comparison | Per point and role, the strongly reached DNs against the rest: the medians, the two-sided Mann-Whitney p, and the AUC of each measure as a predictor of reach. The AUC is oriented so that 1 means the reached DNs are the nearer (path, hops) or the more heavily connected (w1 to w3); ties count half |

Stand-ins and limits carried from the two records:
- **S has no jitter reference.** No stream separates scene information from spike-time jitter triggered by
  the scene, which spreads through a network whose echo-state check fails (wp3-subthreshold-point.md, "What
  this cannot tell" and open question 3). S̄ > 0.5 is the threshold those records chose, not a calibrated
  one.
- **The drive-off points fail decision 20**: 5 to 8 of 25 superclasses are in band. So do the 1 Hz points at
  g_fe 0.1 and 0.2 (100 Hz bar), and the sub-threshold point at 19 per rung.
- **At the anchor, a DN the scene never touches is exactly its own kick train**
  (wp3-subthreshold-point.md 5b). With the drive off, the median DN is silent. At both kinds of point, "not
  reached" partly means "pinned" or "silent". At the sub-threshold point no DN's drive alone is silent, so
  that point is the cleanest of the seven for this question.
- One instance per rung. The instances were chosen as medians at the anchor.

## 1. Nestedness across gains and drives

### The strongly reached set per point and role

Cell: DNs with S̄ > 0.5 (their share of 1,316); share with S̄ > 0.1.

| Point (g_fe, drive) | connectome | N5-1c555d | N3c-3dc1cb | N1-c11471 |
|---|---|---|---|---|
| 0.05, off | 170 (0.13); 0.14 | 159 (0.12); 0.13 | 238 (0.18); 0.19 | — |
| 0.1, off | 234 (0.18); 0.19 | 330 (0.25); 0.26 | 288 (0.22); 0.22 | — |
| 0.2, off | 282 (0.21); 0.22 | 497 (0.38); 0.38 | 330 (0.25); 0.26 | — |
| 0.05, 1 Hz (anchor) | 170 (0.13); 0.18 | 74 (0.06); 0.19 | 224 (0.17); 0.23 | — |
| 0.1, 1 Hz | 231 (0.18); 0.24 | 234 (0.18); 0.31 | 286 (0.22); 0.29 | — |
| 0.2, 1 Hz | 285 (0.22); 0.28 | 447 (0.34); 0.42 | 327 (0.25); 0.31 | — |
| 0.05, sub-threshold | 158 (0.12); 0.52 | 32 (0.02); 0.42 | 226 (0.17); 0.61 | 197 (0.15); 0.64 |

- The set grows with gain at both drive settings. From g_fe 0.05 to 0.2 it grows by two thirds for the
  connectome (170 to 282 and 285), by about half for N3c, and three to six times for N5.
- At equal gain, the drive changes the set little for the connectome and N3c (170 against 170; 238 against
  224). N5 is the exception: with the 1 Hz kick its set halves at g_fe 0.05 (159 to 74) and falls by a
  third at g_fe 0.1 (330 to 234).
- The sub-threshold point raises the weak reach (S̄ > 0.1: 0.42 to 0.64 against 0.13 to 0.23 at g_fe 0.05)
  but not the strong reach, as the sub-threshold record found.

### Overlap between points

Cell: |a| / |b|: |a ∩ b|; **share of the smaller set inside the larger**; Jaccard.

| Pair (a / b) | connectome | N5-1c555d | N3c-3dc1cb |
|---|---|---|---|
| 0.05, off / 0.1, off | 170 / 234: 166; **0.98**; 0.70 | 159 / 330: 159; **1.00**; 0.48 | 238 / 288: 233; **0.98**; 0.80 |
| 0.1, off / 0.2, off | 234 / 282: 225; **0.96**; 0.77 | 330 / 497: 328; **0.99**; 0.66 | 288 / 330: 282; **0.98**; 0.84 |
| 0.05, off / 0.2, off | 170 / 282: 163; **0.96**; 0.56 | 159 / 497: 158; **0.99**; 0.32 | 238 / 330: 231; **0.97**; 0.69 |
| 0.05, 1 Hz / 0.1, 1 Hz | 170 / 231: 163; **0.96**; 0.68 | 74 / 234: 71; **0.96**; 0.30 | 224 / 286: 218; **0.97**; 0.75 |
| 0.1, 1 Hz / 0.2, 1 Hz | 231 / 285: 223; **0.97**; 0.76 | 234 / 447: 230; **0.98**; 0.51 | 286 / 327: 277; **0.97**; 0.82 |
| 0.05, 1 Hz / 0.2, 1 Hz | 170 / 285: 167; **0.98**; 0.58 | 74 / 447: 73; **0.99**; 0.16 | 224 / 327: 216; **0.96**; 0.64 |
| 0.05, off / 0.05, 1 Hz | 170 / 170: 151; **0.89**; 0.80 | 159 / 74: 73; **0.99**; 0.46 | 238 / 224: 210; **0.94**; 0.83 |
| 0.1, off / 0.1, 1 Hz | 234 / 231: 213; **0.92**; 0.85 | 330 / 234: 232; **0.99**; 0.70 | 288 / 286: 266; **0.93**; 0.86 |
| 0.2, off / 0.2, 1 Hz | 282 / 285: 261; **0.93**; 0.85 | 497 / 447: 445; **1.00**; 0.89 | 330 / 327: 304; **0.93**; 0.86 |
| 0.05, 1 Hz / 0.05, sub | 170 / 158: 135; **0.85**; 0.70 | 74 / 32: 29; **0.91**; 0.38 | 224 / 226: 180; **0.80**; 0.67 |
| 0.05, off / 0.05, sub | 170 / 158: 131; **0.83**; 0.66 | 159 / 32: 28; **0.88**; 0.17 | 238 / 226: 180; **0.80**; 0.63 |
| 0.2, 1 Hz / 0.05, sub | 285 / 158: 139; **0.88**; 0.46 | 447 / 32: 29; **0.91**; 0.06 | 327 / 226: 194; **0.86**; 0.54 |
| In all seven points / in any point | 120 / 332 | 27 / 504 | 168 / 388 |

- **Across gains the sets are nested.** In both drive chains (off, and Shiu's kick at 1 Hz), 96 to 100% of
  the smaller set lies inside the larger, for every role. Raising the gain adds DNs and loses almost none.
- **Across the 1 Hz kick at equal gain**, 89 to 100% of the smaller set is shared.
- **The sub-threshold set is the least nested**: 80 to 94% of it lies inside the other sets. The background
  swaps one strongly reached DN in five to ten; it does not move the set as a whole.
- The connectome has 120 DNs strongly reached at all seven points (of 332 reached at any point); N3c has 168
  of 388.

## 2. Reach against graph distance from the VPNs

### The distances of the whole DN pool per role

| Role | path 1/\|w\|: median | hops: 1 / 2 | Share with direct VPN input (w1 > 0) | w1 median | w2 median | w3 median |
|---|---|---|---|---|---|---|
| connectome | 0.0276 | 879 / 437 | 0.67 | 7.0 | 0.123 M | 0.316 G |
| N5-1c555d | 0.0147 | 1,316 / 0 | 1.00 | 197.0 | 0.261 M | 0.209 G |
| N3c-3dc1cb | 0.0204 | 895 / 421 | 0.68 | 9.2 | 0.181 M | 0.423 G |
| N1-c11471 | 0.0163 | 1,313 / 3 | 1.00 | 102.0 | 0.420 M | 0.623 G |

Every DN of every role lies within two synapses of some VPN. In N5 and N1, the rewiring gives every DN a
direct VPN synapse, so hops cannot separate DNs there (its AUC is 0.50 below).

### Reached against the rest, at the anchor and the sub-threshold point

| Point | Role | n reached | path 1/\|w\| median: reached / rest | AUC path | AUC hops | AUC w1 | AUC w2 | AUC w3 | w2 median: reached / rest | Largest p (path, w1 to w3) |
|---|---|---|---|---|---|---|---|---|---|---|
| anchor | connectome | 170 | 0.0124 / 0.0305 | 0.84 | 0.65 | 0.83 | 0.91 | 0.89 | 1.75 M / 0.08 M | 7e-46 |
| anchor | N5-1c555d | 74 | 0.0030 / 0.0162 | 0.91 | 0.50 | 0.90 | 0.87 | 0.86 | 1.10 M / 0.24 M | 6e-26 |
| anchor | N3c-3dc1cb | 224 | 0.0099 / 0.0237 | 0.86 | 0.65 | 0.83 | 0.92 | 0.90 | 1.68 M / 0.11 M | 1e-56 |
| sub | connectome | 158 | 0.0114 / 0.0305 | 0.88 | 0.65 | 0.83 | 0.94 | 0.93 | 2.13 M / 0.08 M | 4e-42 |
| sub | N5-1c555d | 32 | 0.0027 / 0.0152 | 0.91 | 0.50 | 0.90 | 0.90 | 0.90 | 1.24 M / 0.25 M | 2e-14 |
| sub | N3c-3dc1cb | 226 | 0.0094 / 0.0237 | 0.89 | 0.65 | 0.83 | 0.93 | 0.93 | 1.87 M / 0.11 M | 7e-57 |
| sub | N1-c11471 | 197 | 0.0085 / 0.0185 | 0.86 | 0.50 | 0.90 | 0.89 | 0.88 | 1.51 M / 0.33 M | 1e-59 |

AUC over all seven points (min to max):

| Role | path 1/\|w\| | hops | w1 | w2 | w3 |
|---|---|---|---|---|---|
| connectome | 0.84 to 0.88 | 0.65 to 0.66 | 0.83 to 0.84 | 0.91 to 0.94 | 0.89 to 0.93 |
| N5-1c555d | 0.89 to 0.91 | 0.50 | 0.90 to 0.94 | 0.87 to 0.92 | 0.86 to 0.91 |
| N3c-3dc1cb | 0.86 to 0.89 | 0.64 to 0.65 | 0.82 to 0.83 | 0.92 to 0.93 | 0.90 to 0.93 |
| N1-c11471 (sub only) | 0.86 | 0.50 | 0.90 | 0.89 | 0.88 |

- **The strongly reached DNs are the ones nearest the VPNs, in every role at every point.** Every weighted
  measure (path 1/\|w\|, w1, w2, w3) gives an AUC of 0.82 to 0.94. In the connectome and N3c, the reached DNs'
  summed two-synapse weight from the VPNs is 15 to 26 times that of the rest.
- **This holds most cleanly at the sub-threshold point**, where no DN's drive alone is silent. There the AUC
  of w2 is 0.89 to 0.94. The relation is therefore not only "heavily connected DNs are the active ones".
- **Direct input is almost a precondition in the connectome.** Of its 158 to 285 strongly reached DNs, 148
  to 260 (91 to 94%) have a direct VPN synapse. Of its 437 DNs without one, 2 to 6% are strongly reached at
  any point; of the 879 with one, 17 to 30% are.
- Among the DNs with direct VPN input alone, w2 still separates the reached from the rest (connectome AUC
  0.88 to 0.91, N3c 0.88 to 0.90, at the three g_fe 0.05 points; scratch check, not in results.yaml).
- **Proximity is not enough.** At the sub-threshold point, 18 connectome DNs with a summed two-synapse
  weight above 10⁶ have S̄ < 0.01 (DNa06, DNa16, DNb08, DNg16, DNg49, DNg75, DNp09, DNp55, pIP1 and others).
  16 of the 18 are silent in every room; the other two (DNb08, DNg49) fire a single spike in one room,
  identical in both streams. Presumably inhibition holds them below threshold; the signs
  enter w2 and w3 only per VPN–DN pair. At the anchor, 68 such DNs sit at about 1 Hz, their own kick train.
- Panel (c) of the figure shows S̄ against w2 per DN: S̄ stays near zero below about 10⁵ and spreads upward
  above it.

## 3. The connectome against the rungs

- **Larger? No.**
  - At the anchor, the connectome strongly reaches 170 DNs, against N3c's 224 and N5's 74.
  - At the sub-threshold point it reaches 158, against 226 (N3c), 197 (N1) and 32 (N5).
  - At g_fe 0.1 and 0.2, N5's set is larger than the connectome's (234 to 497 against 231 to 285).
  - The connectome's set is never the largest of the roles at any point.
- **Nearer? No.**
  - Its DN pool sits furthest from the VPNs of the four graphs: median path 1/\|w\| of 0.028, against 0.015
    to 0.020, and a direct VPN synapse for 67% of its DNs, against 100% in N5 and N1.
  - Its reached DNs are also the furthest: median path 0.0124 at the anchor, against 0.0099 (N3c) and 0.0030
    (N5).
- **The same rule in every role.** Proximity to the VPNs predicts reach as well in the rungs as in the
  connectome (AUC 0.82 to 0.94 in all). The rule "a DN is reached when it has strong one- and two-synapse
  input from the VPNs" is generic. It is not a route that only the connectome's wiring provides.
- **DN types in the connectome**, ranked by S̄ averaged over the seven points and then over the type's DNs.
  These are the input map's `dn_pool` type annotations. 106 of 480 types average below 0.01. The 480 types cover the 1,310 typed DNs; 6 DNs carry
  no type and are outside the ranking.
  - Most reached (every one a left and right pair, both strongly reached): DNg108 (0.93), DNa04 (0.90), DNp57
    (0.90), DNge099, DNg74_a, DNpe037, DNae004, DNa05, DNg01_b, DNge054, DNp104, DNge053, DNg33, DNg40 (0.89
    to 0.90), DNpe045 (0.87).
  - Least reached (count of DNs; mean S̄ at most 0.003): DNg75 (2), DNpe029 (4), DNge009 (7), DNge071 (10),
    DNge117 (4), DNge020 (6), DNpe036 (2), DNge179 (6), DNg10 (12), DNge061 (4), DNp28 (2), DNge180 (2),
    DNg12_b (10), DNg83 (2), DNpe018 (3).
  - The gate types (scratch check), S̄ at off / anchor / sub:

    | Type | S̄ at off / anchor / sub | Note |
    |---|---|---|
    | DNp01 (the giant fibre) | 0.75 / 0.79 / 0.78 | strongly reached throughout |
    | DNa02 | 0.98 / 0.59 / 0.55 | strongly reached throughout |
    | DNa01 | 0.49 / 0.26 / 0.42 | between the two |
    | MDN (4 DNs) | 0.00 / 0.06 / 0.32 | reached weakly, and only with the background |

    Gate (c)'s MDN fails on every instance; gate (d)'s DNa01/02 is met on the connectome only.

## Reading

**The question was whether the null of the open-loop reads is a property of the wiring (reach set by
connectivity) or of the readout path.** As far as these data allow, the answer has two parts.

1. **Which DNs the scene reaches is set by the wiring.**
   - The strongly reached set is nested across gain (96 to 100%) and nearly unchanged across the drive
     (80 to 100%).
   - In every role at every point, its members are the DNs with the strongest one- to three-synapse input
     from the VPNs (AUC 0.82 to 0.94).
   - Gain moves the edge of the set outward along that ranking. The drive and the background swap a fifth of
     it at most.
   - That is the connectivity branch the grid record wrote: the background is not what limits reach.
2. **The wiring does not explain the null.**
   - The scene does reach a DN set in every substrate, and the connectome's set is neither larger nor nearer
     than the rungs'.
   - Across the 22 point and role pairs of the grid and sub-threshold records, the size of the set ranges
     from 32 to 497 DNs, and raw I on the plan's grid from −0.154 to +0.069.
   - Larger sets go with higher raw I (Spearman 0.48 over the 22 pairs; this mixes roles and points, and
     rests on one instance per rung). The largest set (N5 at g_fe 0.2, drive off: 497 DNs, 38% of the pool)
     still gives raw I −0.032.
   - The two values above +0.05 are N3c at g_fe 0.2: +0.069 with the drive off and +0.059 at 1 Hz. Both
     points fail decision 20.
   - So reach is not what is missing. Up to 38% of the pool follows the scene strongly, and no core turns that
     into e⊥ much beyond the constant predictor.
3. **So the null sits between reach and readout.** These data cannot separate the two candidates:
   - the reached DNs' activity does not carry e⊥ (the scene is in them, but not the part the teacher's error
     needs);
   - or the linear readout over all 1,316 standardised DN columns on twelve rooms cannot extract it. At g_fe
     0.05, 82 to 98% of those columns are not strongly reached: kick trains, silence or weak jitter,
     depending on the point.
   One test that would separate them on the CPU, from the same stored states: RO-lin on the strongly reached
   columns only (open question 1).
4. **The connectome is not special here.** The rule that sets reach (strong VPN input within two synapses) is
   the same in N5, N1 and N3c. The connectome's DN pool is the furthest from the VPNs of the four graphs.
   Whatever separates the connectome from the rungs at H1 would have to come through what the reached DNs
   carry, not through how many there are.

What this cannot tell:
- **S has no jitter reference.** A share of S̄ > 0.5 could be spike-time spread that the scene triggers
  rather than scene content (open question 3 of the sub-threshold record). The nesting and the distance
  relation would hold for both readings, since jitter also needs a path from the VPNs.
- **Six of the seven points fail decision 20.** Only the anchor passes as written. The drive-off points'
  "not reached" is partly "silent", and at the anchor it is partly "pinned to the kick train". The
  sub-threshold point, with neither effect, gives the same AUC.
- **One instance per rung.** N5's sets swing most with the drive (74 at the anchor, 159 with the drive off,
  32 at the sub-threshold point). One instance cannot tell whether that belongs to the rung or to 1c555d.
- **Distances are counts of synapses, not currents.** w2 and w3 take the absolute value per VPN–DN pair, so
  the sign along a path cancels only within a pair, not across VPNs. The 18 near-silent, heavily connected
  connectome DNs show that the sign matters for some DNs.
- The DN type ranking rests on one instance and on types of mostly two DNs.

## Cost ledger (from the log)

| Item | Value |
|---|---|
| Final launch | 09:58:31 to 09:59:55 on 2026-10-22: **82 s** wall under `polite_run.sh -c 8 -m 48G -g none`. S̄ for 22 point–role pairs 22 s (the states were in the page cache from the earlier launches; 195 s in the first); the connectome load and the distances of four graphs 60 s |
| Earlier launches | 09:50:39 to 09:55:08 (S̄ 195 s, distances 73 s; failed while writing: a relative run path against the repo root) and 09:55:24 to 09:58:06 (failed at the DN type table: `.item()` on a float). Neither wrote under data/ |
| Memory | Not logged. A probe of the connectome load and one weight matrix peaked at 9.2 GB; the run holds one weight matrix at a time, plus about 2 GB of dense 70,722 × 1,316 products |
| Disk | 300 KB (results.yaml 35 KB, reach.npz 257 KB) |
| Figure and tables | The scratch scripts, a few seconds each |

## Stale or reused outputs

Nothing has been deleted or overwritten.
- `data/derived/dn_reach/5da4fa8cb39cb4b9/reach.npz` stores the DN `type` and `side` columns as object arrays.
  Reading them needs `allow_pickle=True`; the figure script does that, on this output only.
- The script was fixed after the run (`to_numpy(str)`) so that a rerun stores plain string arrays. A rerun
  hashes to the same directory, writes the same results.yaml, and replaces the npz with one that differs in
  those two columns only. It was not rerun, because it would overwrite a file under data/.
- The two failed launches left no output.
- The figure was drawn twice into `data/figures/wp3-dn-reach/` (a layout fix); the second drawing replaced
  the first, both from this session.

## Figure

`data/figures/wp3-dn-reach/dn_reach.png` (dark: `dn_reach.dark.png`).
- **(a)** The strongly reached set per point and role: the sub-threshold point on the left, then g_fe 0.05,
  0.1 and 0.2. Solid lines and filled markers: drive off. Dashed lines and hollow markers: Shiu's kick at
  1 Hz.
- **(b)** The AUC of each distance measure at the anchor (filled) and the sub-threshold point (hollow), per
  role. Dashed line: 0.5.
- **(c)** The connectome at the sub-threshold point: S̄ per DN against the summed two-synapse weight from the
  VPNs, with DNs coloured by whether they have direct VPN input. Dashed line: the 0.5 threshold.
- Drawn by a scratch script in the project style. It is not a run of its own and has no manifest. Footer:
  "diagnostic, 2026-10-22".

![The strongly reached DN set per point, the AUC of graph distance, and S̄ against two-synapse weight](../../data/figures/wp3-dn-reach/dn_reach.png)

## The readout on the reached columns

Open question 1, run on 2026-10-22 on the CPU from the stored states, with no new core run. **A smoke; every
number a smoke until the registration note is filed.**

**Question.** Does the ridge readout restricted to the strongly reached DN columns keep more of e⊥ (the part
of the teacher's error that the goal does not explain) than the readout over all 1,316 columns? If it does
not, the reached DNs do not carry it. If it does, the readout over all columns was the limit.

Sources:
- Script `scripts/run_dn_reach_readout.py` and its test `tests/unit/test_dn_reach_readout.py`.
- Output `data/derived/dn_reach_readout/74cc59ab9d4fe42f/`: results.yaml, columns.npz (the column indices of
  every set), manifest.yaml (the hashes of the three runs' results and manifests and of this record's
  results.yaml and reach.npz).
- Log `~/data/flybrain/logs/dn-reach-readout.log`.
- Tables and figure: the scratch scripts `sprint32b/{tables.py, figure.py}` in the session scratchpad. They
  read the output only.

| Item | Value |
|---|---|
| Points | The anchor (`63b76c3d234b22a8`), the sub-threshold point (`75ddd36324b8a800`) and the drive-off point at g_fe 0.05 (`1342c036817b38a9`); the twelve grid rooms in the grid's order |
| Roles | The connectome, N5-1c555d and N3c-3dc1cb at all three; N1-c11471 at the sub-threshold point. N6 as the reference, all columns only |
| Readout | RO-lin as in the grid record: ridge from the standardised DN features to e⊥, nested CV over the 12 rooms (5 outer, 4 inner folds), ĝ refitted on the 12 rooms. "Plan" is the plan's λ grid (1e-4 to 1e4, one λ for both outputs). "Per output" is the wide grid (1e-2 to 1e6) with one λ per output, the grid record's "wide per output" |
| Streams | Nominal and ego/nominal, so I and I − I_ego on the same columns |
| Column sets | **all**: the 1,316 columns. **reached**: S̄ > 0.5 at that point for that role, from this record's reach.npz. **random**: as many columns drawn from the unreached ones (numpy `default_rng(seed)`, seeds 0 to 2), the control. **fixed**: the role's reached set at the drive-off point, applied at the anchor and the sub-threshold point (none for N1, which has no drive-off run) |
| Reproduction | On all columns the plan's grid gives the runs' stored I to within 5e-16 for every core role and stream (N6 within 3e-9). The per-output values on all columns equal the grid record's "wide per output" to the printed digit |
| Floor | The intercept alone under the same folds gives I = −0.075 (R² −0.132 for v_x, −0.018 for ω; scratch check). This is what a readout with no information scores here |

### Raw I, nominal stream

Cell: plan / per output. Random: the mean of the three draws, with the range of the plan's values.

| Point | Role | All columns | Reached (n) | Random unreached (plan range) | Fixed set (n) |
|---|---|---|---|---|---|
| drive off | connectome | +0.038 / +0.022 | +0.038 / +0.022 (170) | −0.075 / −0.075 (−0.075 to −0.075) | = reached |
| drive off | N3c-3dc1cb | +0.045 / +0.049 | +0.045 / +0.049 (238) | −0.075 / −0.075 (−0.075 to −0.075) | = reached |
| drive off | N5-1c555d | −0.092 / −0.077 | −0.091 / −0.077 (159) | −0.075 / −0.075 (−0.076 to −0.075) | = reached |
| anchor | connectome | −0.022 / +0.007 | **+0.039 / +0.019** (170) | −0.085 / −0.075 (−0.086 to −0.083) | +0.037 / +0.017 (170) |
| anchor | N3c-3dc1cb | −0.020 / −0.007 | **+0.037 / +0.013** (224) | −0.090 / −0.075 (−0.092 to −0.088) | +0.036 / +0.013 (238) |
| anchor | N5-1c555d | −0.148 / −0.078 | −0.085 / −0.084 (74) | −0.078 / −0.077 (−0.080 to −0.074) | −0.077 / −0.080 (159) |
| sub-threshold | connectome | −0.057 / −0.024 | **−0.009 / −0.019** (158) | −0.067 / −0.062 (−0.084 to −0.054) | +0.003 / −0.010 (170) |
| sub-threshold | N3c-3dc1cb | −0.064 / −0.026 | **−0.013 / −0.013** (226) | −0.087 / −0.074 (−0.091 to −0.079) | −0.002 / −0.001 (238) |
| sub-threshold | N5-1c555d | −0.145 / −0.080 | −0.080 / −0.082 (32) | −0.078 / −0.075 (−0.079 to −0.078) | −0.080 / −0.080 (159) |
| sub-threshold | N1-c11471 | −0.154 / −0.082 | −0.087 / −0.086 (197) | −0.086 / −0.078 (−0.089 to −0.082) | — |
| all three | N6 (reference) | +0.202 / +0.205 | — | — | — |

### I − I_ego (the part the scene adds over the ego-only render)

| Point | Role | All columns | Reached | Random unreached (plan range) | Fixed set |
|---|---|---|---|---|---|
| drive off | connectome | +0.047 / +0.017 | +0.047 / +0.017 | +0.000 / +0.000 (−0.000 to +0.000) | = reached |
| drive off | N3c-3dc1cb | +0.109 / +0.070 | +0.109 / +0.070 | −0.000 / −0.000 (−0.001 to −0.000) | = reached |
| drive off | N5-1c555d | +0.023 / +0.003 | +0.025 / +0.003 | −0.000 / −0.000 (−0.001 to +0.000) | = reached |
| anchor | connectome | +0.041 / +0.030 | +0.039 / +0.028 | +0.002 / −0.000 (+0.000 to +0.003) | +0.039 / +0.026 |
| anchor | N3c-3dc1cb | +0.068 / +0.032 | +0.064 / +0.033 | +0.001 / +0.000 (+0.001 to +0.002) | +0.065 / +0.032 |
| anchor | N5-1c555d | +0.029 / −0.001 | +0.009 / −0.008 | +0.005 / −0.002 (+0.003 to +0.007) | +0.023 / −0.002 |
| sub-threshold | connectome | +0.054 / +0.025 | +0.045 / +0.032 | +0.010 / +0.008 (+0.004 to +0.014) | +0.051 / +0.031 |
| sub-threshold | N3c-3dc1cb | +0.068 / +0.039 | +0.049 / +0.043 | +0.007 / +0.002 (+0.003 to +0.013) | +0.061 / +0.053 |
| sub-threshold | N5-1c555d | +0.027 / −0.004 | +0.005 / −0.006 | +0.001 / +0.000 (−0.000 to +0.002) | +0.018 / −0.003 |
| sub-threshold | N1-c11471 | +0.016 / −0.005 | +0.010 / −0.009 | +0.007 / −0.002 (+0.006 to +0.009) | — |
| all three | N6 (reference) | +0.070 / +0.121 | — | — | — |

### R² per output, nominal stream

Cell: v_x, ω. The intercept alone gives −0.132, −0.018. One λ per output (the wide grid):

| Point | Role | All columns | Reached | Random unreached (mean) | Fixed set |
|---|---|---|---|---|---|
| drive off | connectome | −0.124, +0.169 | −0.124, +0.169 | −0.132, −0.018 | = reached |
| drive off | N3c-3dc1cb | −0.093, +0.192 | −0.093, +0.192 | −0.132, −0.018 | = reached |
| drive off | N5-1c555d | −0.151, −0.003 | −0.151, −0.002 | −0.132, −0.018 | = reached |
| anchor | connectome | −0.126, +0.140 | −0.130, +0.168 | −0.133, −0.017 | −0.131, +0.166 |
| anchor | N3c-3dc1cb | −0.137, +0.123 | −0.127, +0.153 | −0.132, −0.018 | −0.125, +0.151 |
| anchor | N5-1c555d | −0.142, −0.014 | −0.151, −0.018 | −0.136, −0.018 | −0.152, −0.007 |
| sub-threshold | connectome | −0.127, +0.079 | −0.131, +0.092 | −0.131, +0.007 | −0.131, +0.111 |
| sub-threshold | N3c-3dc1cb | −0.122, +0.071 | −0.114, +0.088 | −0.133, −0.014 | −0.106, +0.104 |
| sub-threshold | N5-1c555d | −0.145, −0.016 | −0.144, −0.021 | −0.132, −0.018 | −0.145, −0.015 |
| sub-threshold | N1-c11471 | −0.145, −0.019 | −0.152, −0.020 | −0.138, −0.017 | — |
| all three | N6 (reference) | +0.134, +0.275 | — | — | — |

The plan's grid (one λ for both outputs):

| Point | Role | All columns | Reached | Random unreached (mean) | Fixed set |
|---|---|---|---|---|---|
| drive off | connectome | −0.089, +0.164 | −0.089, +0.164 | −0.132, −0.018 | = reached |
| drive off | N3c-3dc1cb | −0.103, +0.192 | −0.103, +0.192 | −0.132, −0.018 | = reached |
| drive off | N5-1c555d | −0.177, −0.006 | −0.177, −0.005 | −0.132, −0.018 | = reached |
| anchor | connectome | −0.154, +0.111 | −0.091, +0.168 | −0.144, −0.025 | −0.092, +0.165 |
| anchor | N3c-3dc1cb | −0.142, +0.101 | −0.080, +0.153 | −0.147, −0.032 | −0.079, +0.151 |
| anchor | N5-1c555d | −0.223, −0.073 | −0.154, −0.016 | −0.132, −0.023 | −0.147, −0.007 |
| sub-threshold | connectome | −0.161, +0.047 | −0.109, +0.092 | −0.139, +0.005 | −0.104, +0.111 |
| sub-threshold | N3c-3dc1cb | −0.172, +0.043 | −0.114, +0.088 | −0.149, −0.025 | −0.107, +0.104 |
| sub-threshold | N5-1c555d | −0.204, −0.086 | −0.138, −0.021 | −0.136, −0.021 | −0.144, −0.017 |
| sub-threshold | N1-c11471 | −0.219, −0.089 | −0.145, −0.029 | −0.146, −0.026 | — |
| all three | N6 (reference) | +0.118, +0.287 | — | — | — |

- **λ.** The plan's grid picks its largest λ (1e4) in every outer fold for every set, role and stream, as on
  all columns in the grid and sub-threshold records. Per output, v_x takes 1e4 to 1e6 (shrunk to about the
  intercept) and ω 3e3 to 1e5 for the cores with any signal.
- **With the drive off, the restriction changes nothing.** The unreached columns there are silent (169 of 170
  drawn connectome columns are constant), so the readout on all columns already ignores them. The reached
  columns give the same I and I − I_ego within 0.002.
- **With a drive on, the restriction raises raw I.** At the anchor it lifts the connectome from −0.022 to
  +0.039 on the plan's grid and N3c from −0.020 to +0.037. At the sub-threshold point it lifts them from
  −0.057 and −0.064 to −0.009 and −0.013. That is up to the level of the drive-off point (+0.038 and +0.045),
  not beyond it. Per output the gain is smaller (+0.012 to +0.020 at the anchor, +0.005 to +0.013 at the
  sub-threshold point), because the per-output λ already damps the unreached columns.
- **On the plan's grid the gain splits between v_x and ω.** For the connectome at the anchor, v_x's R² goes
  from −0.154 to −0.091 (less overfitting of an output whose e⊥ has no goal part) and ω's from +0.111 to
  +0.168; N3c's from −0.142 to −0.080 and +0.101 to +0.153. Per output, the λ for v_x (1e4 to 1e6) holds it
  near the intercept on every set (−0.152 to −0.093, against −0.132), and the gain is ω's: 0.14 to 0.17
  (connectome, anchor), 0.08 to 0.09 (sub-threshold).
- **I − I_ego does not rise.** On the reached columns it is within −0.020 to +0.007 of the value on all
  columns for the connectome and N3c. It drops most on the plan's grid at the sub-threshold point (N3c +0.068
  to +0.049) and rises most per output there (N3c +0.039 to +0.043).
- **The random unreached columns carry no e⊥.** Their raw I sits near the intercept: −0.075 to −0.092,
  except the connectome's draws at the sub-threshold point (−0.054 to −0.084). For the connectome and N3c
  with a drive on, the mean of the three draws' I − I_ego is −0.000 to +0.010 (single draws up to +0.014),
  against +0.028 to +0.064 for the reached set of the same size.
- **The fixed set does as well as each point's own set.** The drive-off point's reached set, applied at the
  anchor and the sub-threshold point, gives raw I and I − I_ego within 0.013 of the point's own reached set
  (connectome and N3c; slightly higher at the sub-threshold point). That fits the nesting in section 1.
- **N5 and N1 carry nothing on any set.** Their reached sets score at the intercept (−0.077 to −0.091).
  Their I − I_ego is at most +0.025 on the plan's grid and at most +0.003 per output. With a drive on, their
  raw I on all columns (−0.145 to −0.154 on the plan's grid) is below the intercept, so for them the
  unreached columns only cost.

### Reading

**The answer splits along the two measures.**
1. **For raw I, the readout over all columns was a limit, but a small one.** With a drive on, the
   unreached columns (kick trains, background noise) cost the connectome and N3c 0.05 to 0.06 of raw I on the
   plan's grid; dropping them brings raw I back to the drive-off level. About half of that cost is v_x
   overfitting (its e⊥ has no goal part), not lost ω information. Even so, the best core reaches +0.039
   on the plan's grid, against +0.202 for N6 on the same rooms. Removing the uninformative columns does not
   bring the cores near N6.
2. **For the scene's own part (I − I_ego), it was not the limit.** All of what the readout finds of the scene
   is in the reached columns: their I − I_ego equals that of all columns, and an equal number of unreached
   columns gives about zero. The reached DNs do carry the scene's share of e⊥, but only that much: +0.03 to
   +0.06 for the connectome and N3c with a drive on (+0.02 to +0.11 with it off), about zero for N5 and N1.
3. So the null between reach and readout sits in what the reached DNs carry, not in the columns around
   them. The reached DNs follow the scene, and the readout reads them at the same small value with or
   without the rest of the pool. Of the two candidates in item 3 of the reading above, the data favour the
   first: the reached DNs' activity carries little of e⊥. They do not carry none of it.
4. The connectome is not set apart by this. N3c gives the same pattern at a similar size; N5 and N1 give
   none.

What this cannot tell:
- **Twelve rooms.** The outer folds hold two or three rooms each. Differences of 0.01 to 0.02 are within the
  spread between the random draws at the sub-threshold point (up to 0.03 in raw I).
- **One instance per rung**, chosen as medians at the anchor. N5's and N1's nothing could belong to the
  instance.
- **S has no jitter reference.** The reached set is defined by S̄ > 0.5. Part of it may be spike-time spread
  that the scene triggers rather than scene content. A set chosen by scene content could read more.
- The restriction uses S̄ from the same nominal and ego streams the readout is scored on, over all twelve
  rooms, so the set is chosen with the held-out rooms in view. The choice does not use e⊥, and the random
  control shows that the columns' variance alone gives nothing. Still, it is not a nested choice.
- The readout is linear on the 50 ms filtered rate, as the plan's RO-lin. A non-linear readout of the
  reached DNs is outside this check.
- Only g_fe 0.05. At g_fe 0.1 and 0.2 the reached sets are larger and the cores' raw I differs.

Cost: 498 s wall under `polite_run.sh -c 6 -m 32G -g none` (10:36:47 to 10:45:06 on 2026-10-22), about 30
to 42 s per role and point; 166 KB on disk. The output was produced with the then-uncommitted script on
68f66cb (manifest: git_dirty true); a rerun with the current working copy reproduces the connectome's anchor
cell to 6e-16, so the commit that lands the script is the one that pins the hash. The figure was drawn twice
into `data/figures/wp3-dn-reach/` (a layout fix); the second drawing replaced the first, both from this
session.

`data/figures/wp3-dn-reach/dn_reach_readout.png` (dark: `dn_reach_readout.dark.png`).
- **(a)** Raw I on the nominal stream per point and role, for the four column sets. Filled: the plan's λ
  grid; hollow: one λ per output. Bars: the range of the three random draws. Dashed line: the intercept alone.
- **(b)** I − I_ego, the same layout.
- N6 (all columns, plan's grid) is printed in each panel. Drawn by a scratch script in the project style; no
  manifest. Footer: "diagnostic, 2026-10-22".

![RO-lin on the reached DN columns against all columns and an unreached control](../../data/figures/wp3-dn-reach/dn_reach_readout.png)

## Open questions

1. **A readout restricted to the reached DNs.** RO-lin on the strongly reached columns only (about 120 to 330
   per role, from the stored states, on the CPU) would tell whether the many uninformative columns are what
   keeps raw I near zero, or whether the reached DNs carry no e⊥ either. It costs about the grid record's
   offline readouts (under an hour). Should it run before the note?
   *Run on 2026-10-22: see "The readout on the reached columns". Dropping the unreached columns restores raw
   I to the drive-off level (up to +0.039) but leaves I − I_ego unchanged; the reached DNs carry the scene's
   small share of e⊥ and the rest carry none.*
2. **The jitter reference for S** (the sub-threshold record's open question 3) remains the only way to tell
   scene content from scene-triggered spread inside the reached set. It needs about one core block of GPU
   time per point. Does decision 63's "no card time until it has spoken" now release it, or hold it?
3. **N5's sensitivity to the drive** (74 against 159 at g_fe 0.05; 32 at the sub-threshold point) is the
   largest effect of the drive in this record. With one instance it cannot be attributed to the rung. Is it
   worth reading the K = 5 pilots' stored N5 instances (CPU), or is it outside the note's needs?
4. **The npz's object columns.** Leave the output as it is (the results.yaml is final), or allow one rerun
   into the same directory so that the npz matches the committed script?
