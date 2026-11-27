# Stage 1 registration note (Paper A: H1, H2): draft for the PI, written around the null

Status: **a draft for the PI, not filed, not the OSF registration.** First drafted in sprint 26, task 4,
2026-10-12, and brought to PI decisions 20 to 50 in the quality passes of 2026-10-13 to 2026-10-16 (the
history is in git). **Rewritten on 2026-10-22 under PI decision 63** ("the CPU connectivity test first,
then the note"): the connectivity test has spoken (docs/decisions/wp3-dn-reach-connectivity.md, both
parts), so this draft states the evidence as of 2026-10-22, decisions 1 to 63, and is written around the
null that the two K = 5 open-loop pilots on T1 streams gave at both drive models.
**Every number in this note is a smoke**: it was measured under decisions the note has not yet filed, on
simulated replay only, with too few instances (K = 5 per rung in the pilots, one instance per rung in the
diagnostics), on sixteen (or twelve) T1 training rooms. No number here is a D2 outcome, and none may be
quoted as a result until the PI files the registration. No run was made for this note; every value is
copied from the record or decision named beside it, at that record's precision, and arithmetic done here
is marked "(computed here)" with its operands. Where the plan's rule needs a value no record gives, the
note says "[not yet measured: ...]". `preregistration/` is not edited by this draft: the PI files the
registration there (status words and fields as in `preregistration/README.md`).

**The null in four sentences.** At decision 20's point (Shiu's kick, 1 Hz) and at the sub-threshold point
of decisions 58 and 62 (kicks of 0.5 of rest to threshold at 20 Hz), every core's DN pool predicts the
avoidance target e⊥ on held-out rooms near or below what a constant predicts (raw I nominal −0.120 to
+0.022 over the connectome and fifteen rung instances at both drives), while the front end alone (N6) keeps
0.222. On H1's statistic, I − I_ego, the connectome sits above all ten N5 and N1 instances in every
condition, by a few hundredths in nominal and T4.1 and by under 0.01 in T4.2 and T4.3 at A, and within 0.020 of the N3c median, as a difference of two readouts both below the constant
predictor. Only T4.2 passes condition entry on I − I_ego, and on it the best rung's gap over N5 is small, so
Δ sits at its 0.01 floor at both drives. The connectivity test says the scene reaches a DN set fixed by the
wiring in every substrate, that the connectome's set is neither larger nor nearer to the visual neurons
than the rungs', and that the reached DNs carry little of e⊥ and the unreached none.

Form: docs/01 section 4.2 (Stage 1 holds H1 and H2, lodged after the D2 pilot; pilot scenes and null seeds
never enter a confirmatory test; primary configuration R1, RO-lin, HM-c, T1, RE0 for H1, RE2 for H2),
docs/04 section 1.11 (lodged by mid-March 2027, before any E3, E4 or E6-A main-run data, embargoed until
the Paper A preprint; it holds H1 and H2, sections 1.2 to 1.10, the Paper A protocols, the generator commit,
floor table and type-level rung, all hashes, instance counts, analysis scripts, the D2 outcomes, the
declared connectome-dependent choices and the disclosed pilot; deviations are dated amendments) and docs/06
section 6 (what the registration hashes in; analysis code tagged `prereg-v1`). The D1 items follow the D1
note's structure (docs/decisions/d1-note-draft.md section 3: weight rule, gain-grid centre, latency check of
s, operating-point targets, drive regime, front-end version, scale factors, H3's form, graph reports and
the type-level rung, replication gate); the D2 items follow the D2 note's (docs/decisions/d2-note-draft.md
section 1). The decisions are docs/decisions/pi-decisions-2026-10-12.md, items 1 to 63.

Status words used below: **decided (PI n)**: settled by PI decision n, not yet filed; **plan**: the
frozen plan text fixes it; **open (D1 k / D2 k)**: held by that note's item, with what settles it.
"Settles" names one of: the K = 19 pilot (decision 58: after the regime check and gates at the chosen
drive; at whichever drive the PI chooses, section 2.2); the real pilot session (E4, does not exist); the GPU
(decision 42: GPU 0 is shared and polled; the data drive is in, decisions 40 and 41); a CPU read of stored
states (no card time); or a PI ruling (no compute). Since 2026-10-19 the closed-loop five-arm batch, the
DAgger rounds, the IL-GRU and Nav2 stand-in arms and the localisation readout are parked unless the PI
says otherwise (the PI's refocus on the influence of connectivity, board 2026-10-19, 10:45).

The runs cited:
- **D1, decision 20's point** (g_fe 0.05, Shiu's kick 17.19 mV at 1 Hz, gain 0.06875 mV): regime check at
  19 per rung `E1_regime_check/b3a82b2897e05a5b` and gates (b) to (d) `D1_gates_bcd/76fdfe33ce4ae89c`
  (wp1-relaxed-point.md); the scale-factor fit `D1_scale_factors/feacfbdb4cdbf1d4` and the gate rerun under
  it `D1_gates_bcd/6aa9e69e1c0dfb5a` (wp1-d1-scale-factors.md); decision 13's point only where named
  (`E1_regime_check/d3e12b6885b2f85b`, `D1_gates_bcd/cda76540b76cf8cf`, wp1-gates-at-point.md).
- **D1, the sub-threshold point** (kick 0.5 × 7 mV = 3.5 mV at 20 Hz, same g_fe and gain): regime check at 2
  per rung over eight candidates `E1_regime_check/ef03794397b01b9e`, at 19 per rung
  `E1_regime_check/563f5cc9f2627b3e`, gates (b) to (d) `D1_gates_bcd/79bb1b52ab7be8a8`
  (wp3-subthreshold-point.md; the drive option in wp1-subthreshold-drive.md).
- **D2, the pilots**: the K = 5 pilot at decision 20's point `openloop_pilot/cd38101e865fee9a`
  (wp3-t1-pilot-k5.md) and at the sub-threshold point `openloop_pilot/f7564e8dd37e10ef`
  (wp3-t1-pilot-k5-subthreshold.md), both on the sixteen training rooms of the timing batch
  `20261016T083157Z` with the ego re-render `20261016T112003Z` (wp2-t1-timing-batch.md).
- **D2, the diagnostics** on twelve of those rooms, one instance per rung: the six-point gain and drive grid
  `openloop_pilot/63b76c3d234b22a8` (anchor), `1342c036817b38a9`, `4c86d66f978609b2`, `837df3bd3c1608f8`,
  `62572a50cabcf1ac`, `ed4cd2936a720140` (wp3-oppoint-grid.md); the twelve-room read at the sub-threshold
  point `openloop_pilot/75ddd36324b8a800` (wp3-subthreshold-point.md); the connectivity test
  `dn_reach/5da4fa8cb39cb4b9` and the readout on the reached columns `dn_reach_readout/74cc59ab9d4fe42f`
  (wp3-dn-reach-connectivity.md).
- Unchanged from the earlier drafts: the planner route, teacher and scene records (wp3-planner-route.md,
  wp2-t1-scenes.md, wp2-teacher-drive.md, wp2-teacher-clutter.md, wp2-people-yield.md, wp2-people-pass.md,
  wp2-walkers-width.md, wp2-standing-person.md, wp2-yield-hysteresis.md, wp2-backing-off.md); the ladder
  report under decision 14 (`ladder_report/4d66e2d3e5b003be`, `62f96d7626f5719c`,
  wp3-ladder-report-decided.md); the pSPL rescores of decision 21 (scratch `bf581a039b89a229`,
  `9cb3e019df11be1d`, wp3-pspl-reference.md).

## 1. Hypotheses, configuration and counts

| Field | Value | Status | Rests on |
|---|---|---|---|
| H1 (primary) | docs/01 4.2: under RE0 and held-out visual degradations, the male-CNS DN pool retains more refit information about e⊥ than N1 and the type-level rung; statistic I − I_ego per instance; if fitted scale factors are kept, H1 is reported with and without them (docs/01 section 2.3; docs/04 1.3) | plan; the sprint 29a factors are a smoke, fitted at decision 20's point only, and no config outside D1 reads them | docs/01 4.2, docs/04 E3; wp1-d1-scale-factors.md |
| H2 | docs/01 4.2: low-rank cross-modal transfer under RE2, male CNS above N1 and N4s; N3s for equivalence; exploratory if the entry rule fails | plan; no H2 pilot exists | docs/04 E6-A |
| Primary configuration | R1, RO-lin, HM-c, T1; RE0 (H1), RE2 (H2) | plan | docs/01 4.2 |
| Instance counts | K = 99 per rung open loop; closed loop K = 49 (N1, type-level) else 20; pilot 19 each of N5, N1, N3s and the type-level rung | decided (PI 4, 58): the K = 19 pilot first, then K = 99. Run so far: K = 5 (seeds 0 to 4 of N5, N1, N3c) at both drives | docs/04 E2; pi-decisions items 4, 58, 61 |
| Decision rule | rank tests at K = 99, Holm over N1 and the type-level rung, both open-loop arms; closed-loop directional criterion (80th percentile, K = 49) | plan | docs/01 4.2; docs/06 6 `rank_test.py`, `directional.py` |
| Outcome classes | above; significant below SESOI; equivalent; inferior; unresolved; "confirmed" ruled out with only N1; a class needs both open-loop arms | plan; the forecast from the pilots is in section 3.3 | `preregistration/outcome_skeletons.md`; docs/04 1.2, E3 "H1 decision" |
| Analysis code | tagged `prereg-v1` at lodging; ordered functions in `preregistration/analysis_plan.md` | open: tag at filing | docs/06 6 |
| Generator commit, floor table, hashes | ladder/0.3 (N9 ladder/0.4); commit null until the tag; floor table at K = 99 `ladder_floor/31e074741df015b7` | open: the tag | wp3-ladder-99.md |
| Input map | `68d9cf1e77830221` (the T1 pilots and the connectivity test read it); lost-camera W, RE2 set and REr pools outside it (open deviations) | open (D2 9): next map version | wp3-input-map-freeze.md; deviations.md; wp3-dn-reach-connectivity.md |

## 2. A priori targets: the D1 part (fixed before task data; docs/04 1.11 (D1: before task data exist) and 1.3)

| Field | Value | Status | Rests on (record, number) |
|---|---|---|---|
| Drive | **Option A (decision 20's point, decisions 1, 13, 20; the one point that passes decision 20 as written at 19 per rung):** Poisson background into every core neuron, 1 Hz, Shiu's kick (w_syn × f_poi = 17.19 mV at gain 0.06875 mV, 2.46 times rest to threshold). **Option B (decision 58's form at decision 62's point, decision 58 being the standing decision on the drive; a plan change, section 2.2):** a sub-threshold Poisson background, kick 0.5 × 7 mV = 3.5 mV at 20 Hz | A rests on PI 1, 13, 20 (the plan decided no kick drive); B decided by PI 58, its point recorded with its caveat (PI 62); **the choice is the PI's; the records' three-way question (keep B, return to A, record both and choose by decision 20) is open** | A: wp1-relaxed-point.md, `E1_regime_check/b3a82b2897e05a5b`; B: wp1-subthreshold-drive.md, wp3-subthreshold-point.md, `E1_regime_check/563f5cc9f2627b3e` |
| g_fe | 0.05 (one-point grid in every config at either drive; the 30 Hz target no longer acts). The K = 19 pilot config `pilot_k19_ego.yaml` still reads decision 13's 0.0125 and moves before it runs | decided (PI 20) | VPN mean on the connectome's nominal T1 streams 18.3 Hz (A), 22.3 Hz (B; the kicks reach the VPNs as well; calibration 23.4 against 28.1 Hz) (wp3-t1-pilot-k5-subthreshold.md) |
| Regime criterion | >= 80% of superclasses (20 of 25) in 0.5 to 10 Hz, < 2% of core neurons above 100 Hz, connectome and >= 90% of each rung (18 of 19) (relaxed from 0.5 to 5 Hz, < 1%; caveat 2) | decided (PI 1, 20) | A: connectome 22 of 25, 1.65%; N5, N1, N3c 19 of 19 each (pass). B: connectome 20 of 25, 1.80%; N5 19 of 19, **N1 17 of 19**, N3c 19 of 19 (fails as written; section 2.1) |
| Echo state | how a failure counts | open (D1 1, D2 2): PI ruling | passes at no network point of either drive: 0 of 1,392 at A, 0 of 45 at B (2 per rung); the drive alone passes it at B |
| Engine step | deterministic uncompiled GPU step, dt 1 ms; rate parity with the CPU step as the check | decided (PI 3) | wp1-deterministic-step.md; on the T1 pilots r 0.999995 (A) and 0.999994 (B), every active DN-stream pair within tolerance (room e00) |
| Poisson kick seed | one kick seed per run (configs: 0 + block index), a nuisance factor the note will register; its SD reported | decided (PI 3); SD open: the 9-seed sweep at the chosen drive (section 3.5) | wp1-poisson-seed-spread.md (caveat 5); wp3-oppoint-grid.md (one second realisation, section 3.5) |
| Weight rule | count x sign x one global gain; ties_fixed, no synapse threshold, histamine excitatory | decided (PI 11) | preregistration a_priori_targets `weight_rule` |
| Added units | LPi and Li units off; unit variants an E1 sensitivity row | decided (PI 11) | wp1-ol-units.md |
| Scale factors | per instance on LPLC2, LC4, DNp01 and MDN, fitted on D1 stimuli (fitting half, trials 0 to 14), never on task data, on the connectome and one instance per rung; the type set, factor form and grid [design] | decided (PI 27, 31): fitted (smoke) at drive A only; (b) and (c) still fail on the held-out half and are carried as failing with the fit's record; keep, drop or redo the factors stays open; a fit made with Shiu's kick does not apply at drive B (`POINT_FIELDS`, wp1-subthreshold-drive.md); another readout is a separate proposal, open and not blocking (loom-readout-proposal.md) | Factors (`D1_scale_factors/feacfbdb4cdbf1d4`): connectome DNp01 8; N1-8b236d LPLC2 8; N3c-8a1dad LPLC2 8, DNp01 0.5; the rest 1; no fitting-half evaluation met any criterion. Held out (`D1_gates_bcd/6aa9e69e1c0dfb5a`): LPLC2 R above all controls 7, 13, 20%; LC4 R 0%; GF loom / control raised 7 / 7% on each; MDN 87 / 87%, 13 / 13%, 0 / 7%. Under LPLC2 x8, LPLC2 R is tonic at about 233 and 248 Hz on N1 and N3c (loom-readout-proposal.md) |
| s | 1; s = 3 revisited after the real latency chain is measured | decided (PI 10) | wp1-time-scaling-measured.md: L_fe 47.9 ms, L_core 6.64 ms (sum 54.5 ms); s = 1 admissible up to 1.0 m/s² in every row; s = 3 passes the strictest row by 0.12 ms at the medians |
| Latency definition | time to half of the final pooled change, paired grey control | decided (PI 10) | same; ceiling run 5b03047bdc7d48ad9c7c3ed8f0ef33ed, `time_scaling/06730666e10c4836` |
| Readout constants | tau_r 50 ms, SD floor 1 Hz, DN pool 1,316, ridge 17 values 1e-4 to 1e4, 5 outer by 4 inner folds; the wide grid (1e-2 to 1e6, one λ per output) reported beside it as a sensitivity in every pilot record | plan; the wide grid as a sensitivity decided (PI 60) | a_priori_targets `readout`; on both T1 pilots the plan's grid picks 1e4, its top, in every outer fold of every core fit (320 of 320 at each drive, nominal and T4.2 with their ego streams) |
| Label lag | median E1 input-to-DN latency rounded to 20 ms (0 so far) | open (D2 3): [not yet measured: the input-to-DN latency at the chosen drive] | a_priori_targets `label_lag_ms` |
| g_hat, u_goal | gradient-boosted trees on (sin φ_c, cos φ_c, min(d_c, 2.5 m)); online y_free chain or the linear law; the floor-plan chain y_free keeps the driven robot's stall recovery (docs/05 6.4) | open (D2 5, 8): PI ruling; y_free's stall recovery decided (PI 30) | on the sixteen T1 rooms: out-of-fold R² of e on f_c −0.043 (v_x, ĝ set to zero) and 0.576 (ω, ĝ used) (wp3-t1-pilot-k5.md) |
| Label contract | the teacher's labels read the recorded people velocities (people_vel, float64), step 0 included, so the label reproduces the driven command at step 0; episodes without the stream fall back to backward differences; the labeller rebuilds the teacher's occupancy memory (grid.MEMORY_S) from the logged scans step by step, so offline labels reproduce the driven command bit for bit with it; the labeller also keeps the chain's own track, so a back-off is reproduced bit for bit | decided (PI 30); the memory [design] (sprint 29d); the back-off decided (PI 34) | wp2-people-pass.md rule 3; wp2-yield-hysteresis.md; wp2-backing-off.md |
| Task and scenes | T1 (docs/04 1.4): parametric office, laboratory, corridor and home-like rooms, 10 to 30 obstacles, up to six walking people, 10 to 25 m start to goal along the planner path, 90 s; training seeds 1,000,000 + i, evaluation 2,000,000 + i (disjoint); nominal and camera loss; walkers' paths stay out of floor-plan sections narrower than people.min_width_m 2.6 m; a plan with no walkable section keeps zero walkers (PI 32); people yield in a cone with hysteresis (people.yield.hyst_m 0.3, hyst_deg 15.0 [design]), and turn back after people.yield.turn_s 6.0 s to back_m 2.0 m (sprint 29e); every episode runs the plan's 90 s (PI 54) | decided (PI 24, 25, 28, 29, 32, 34, 54): the `t1_scenes.yaml` values accepted as the working set (PI 29), every distribution value [design] and registered only with the note; open: hashing the seed lists at filing | wp2-t1-scenes.md, wp2-walkers-width.md, wp2-yield-hysteresis.md, wp2-backing-off.md, `experiments/E3_closedloop/t1_scenes.yaml` (caveat 12) |
| Route and carrot | the planner's shortest path on the floor plan (walls, partitions, fixed furniture; clutter and people are obstacles) inflated by the bumper outline's 0.4817 m, 2.5 cm grid, the same search as pSPL's reference; carrot 2.5 m ahead, goal region 0.5 m | route source decided (PI 21, 24); grid, inflation and search window [design] | wp3-planner-route.md |
| Teacher | MPPI, 2 s horizon, 1,024 samples; the costs, standing-person routing, occupancy memory and backing off of sprints 28b to 29e [design] (label hash prefix b410a5331f6a5881, rule_version 2); bar: success >= 95%, no collision, people clearance p5 >= 0.5 m | open (D2 4): **the bar is not met**: on the CPU harness 12 of 24 rooms, no contact, p5 0.63 / 0.68 m (wp2-backing-off.md); on the first twin batch (sixteen training rooms) clean 2 of 8 succeed, no collision, p5 0.60 m; DART-noised 4 of 8, one person contact (wp2-t1-timing-batch.md); tuning stopped (PI 37), the clutter band left (PI 38), DART left as the plan has it (PI 55) | wp2-backing-off.md; wp2-t1-timing-batch.md; earlier rows in wp2-teacher-clutter.md, wp2-people-yield.md, wp2-people-pass.md, wp2-walkers-width.md, wp2-standing-person.md, wp2-yield-hysteresis.md |

### 2.1 The D1 part as decided

**The point (decision 20, 2026-10-13).** g_fe 0.05, gain 0.06875 mV, Poisson background 1 Hz into every core
neuron with Shiu's kick, the deterministic GPU step, s = 1, units off, ties_fixed, no synapse threshold,
histamine excitatory, under the relaxed regime criterion (band 0.5 to 10 Hz for every superclass, 20 of 25
in band, under 2% above 100 Hz). Decision 58 (2026-10-19) asked for a sub-threshold background as a plan
change; decision 62 records its one passing candidate, kick 0.5 × 20 Hz, "with the caveat; no neighbour
sweep, since the read says the point does not change the result". Section 2.2 holds the amendment; the
drive for the registration is the PI's choice between A and B.

**The regime criterion and its drive-alone caveat.** At both drives the regime pass is carried by the
background, not by the network:
- A: the drive plus the front end with no recurrence put 23 of 25 superclasses in band with 0.83% above
  100 Hz, and 88.9 to 91.2% of every network's neurons fire exactly at the drive-alone rate at their best
  point (wp1-relaxed-point.md). At the anchor every DN the scene never touches is exactly its own kick
  train (share at the drive-alone feature 0.763 against a never-reached share of 0.765 on the connectome;
  wp3-subthreshold-point.md 5b).
- B: the drive alone puts 24 of 25 in band (0.90% above 100 Hz, DN rate 1.02 Hz), now by summed kicks rather
  than one spike per kick; a sub-threshold background low enough not to fire by itself (0.25 at any rate,
  0.5 up to 10 Hz) leaves 6 to 12 superclasses in band on the networks (wp3-subthreshold-point.md section
  1). The grid record's requirement that a background-alone reference "must show no forced spikes" does not
  hold at B.
- Neither gain nor drive moves a point inside the criterion: with the drive off the band fails at every
  g_fe tried (5 to 8 of 25), at 1 Hz g_fe 0.1 puts 2.7% of the connectome's and N3c's neurons above 100 Hz,
  and g_fe 0.2 puts 3.8 to 4.8% of every network's there (wp3-oppoint-grid.md).

**The 19-per-rung result at B, with its N1 caveat (decision 62).** `E1_regime_check/563f5cc9f2627b3e`:
connectome pass (20 of 25, 1.80%); N5 19 of 19 (22 to 24 in band, 1.06 to 1.09%); **N1 17 of 19**, one short
of the 18 the rung needs: N1-8b236d and N1-c64a84 sit at 19 of 25 with 1.31% above 100 Hz, so they miss on
the band by one superclass, not on the bar; N3c 19 of 19 (20 or 21, 1.79 to 1.83%). At A all 19 N1 instances
passed (22 or 23 in band). N1-8b236d is also the N1 instance of the gates run and one of the K = 5 pilot's
five N1 instances. Every rung sits nearer the band's lower edge at B than at A except N5.
If B is chosen, docs/04 1.3's rule reads on it: "a rung with over 10% of its instances out of band differs
in dynamical regime, not in routing"; N1 has 2 of 19 out of band, 10.5% (computed here: 2 / 19 = 0.105),
just over that line.

**The gates at both drives.** (b) and (c) fail on every instance at both drives and are carried as failing
(decision 31); (d) is met on the connectome only.

| Gate | Criterion | A (`76fdfe33ce4ae89c`): connectome; N1-8b236d; N3c-8a1dad | B (`79bb1b52ab7be8a8`): connectome; N1; N3c |
|---|---|---|---|
| (a) T4/T5 DSI through the sampler | median DSI >= 0.8 of the flyvis reference | ratio 1.084, passes (provisional; front end only, cited from sprint 26) | not rerun (no core, drive or g_fe enters it) |
| (b) LPLC2 R | above recede, translate and dim in >= 80% of 30 trials | 20%; 13%; 7% (fail) | 0%; 33%; 3% (fail) |
| (b) LC4 R | the same | 0% everywhere (fail) | 0% everywhere (fail) |
| (c) GF DNp01 over its 300 ms lead-in (decision 22's scorer) | > 2 SD in >= 80% loom, <= 10% control trials | loom 0%, 3%, 3% (fail) | loom 7%, 0%, 7% (fail) |
| (c) MDN over its lead-in | the same | loom 30%, 17%, 10% (fail) | loom 0% everywhere (fail) |
| (d) DNa01/02 L − R at 15 / 30 / 60 deg/s | correct sign, above static and counterphase, >= 90% | 100 / 100 / 100% (meets); 15 / 12 / 22%; 60 / 72 / 83% | 95 / 100 / 100% (meets); 17 / 12 / 18%; 47 / 50 / 50% |

At A the giant fibre is tonic near 197 and 199 Hz on the connectome and N3c and falls after every disc; at B its
spike line reads 100% on every stimulus for every instance, so the spike criterion carries no information
there; N3c's (d) is lower at B, with its sign right in half the trials (wp3-subthreshold-point.md section 3).
Under the scale factors fitted at A (decision 27), (b) and (c) still fail on every instance, and (d) is met
on the connectome at all three speeds and on N3c-8a1dad at 60 deg/s only (97% held out). The D1 decision
point (docs/01 section 10) is not met as written for the loom gates; whether Paper A proceeds with (b) and
(c) carried as failing is open for the PI before registration (decision 53). H3's drop condition (gate (b)
failing in both front-end versions at every grid scale) is not met, since only the version without units
has run.

### 2.2 Amendment (dated 2026-10-19, PI decision 58; this paragraph drafted 2026-10-22): the sub-threshold Poisson background as a drive form

**What decision 58 decided.** "A sub-threshold background, a plan change: kicks scaled below threshold or a
constant sub-threshold current, so the background depolarises without firing; then the regime check
(decision 20's criterion, 19 per rung) and gates (b) to (d) at the new point, then the K = 19 pilot."
Afferent-only drive and the K = 19 pilot at the current point were offered and not taken.

**The definition (wp1-subthreshold-drive.md, "Proposed definition for the PI", as proposed there).**
*Sub-threshold Poisson background*: every core neuron receives independent Poisson kicks at rate r; each kick
raises v by f x (v_th − v_0) = f x 7 mV with f < 1 [design], so no kick alone fires a resting neuron; the size
does not depend on the synaptic gain, which sets the recurrent weights only. The kicks are drawn from the
run's kick seed by (seed, step) and shared by every stream of a room, as before. The point (f, r) is chosen
at g_fe 0.05 and gain 0.06875 mV under decision 20's criterion among f in {0.25, 0.5} and r in {5, 10, 20,
50} Hz, preferring a point whose drive alone stays below 0.1 Hz (0.25 to 20 Hz, 0.5 to 5 Hz).
The constant sub-threshold current, the other form decision 58 named, was not built into the frontend
regime mode or the pilot: it is the drive the plan already tried and dropped (best 3 of 25 in band on the
connectome, wp1-core-cpu-benchmark.md).

**Why it is a plan change.**
1. docs/04 E1 item 4 lists the drive forms in order: the constant current, then "Poisson background, or
   afferent-only drive as in the Shiu model". A kick scaled below threshold is a fourth form, not in that
   list.
2. docs/04 section 1.3 sets "Global gain, background drive" per instance on "one 4 × 4 grid (16
   evaluations), one loss, ties to the lower gain". The kick fraction f is a third quantity beside gain and
   rate; the record proposes it fixed a priori so the grid stays gain × rate (wp1-subthreshold-drive.md open
   question 2). docs/05's background-drive wording follows.
3. It was chosen after task data: decision 58 was taken on the K = 5 pilot's readouts ("every core near
   zero information"), while docs/04 1.11 (D1: before task data exist) and 1.3 fix the operating-point
   targets before task data. If B is chosen,
   the change and its timing are a dated amendment the PI enters in `preregistration/deviations.md`, and the
   choice is a connectome-dependent one to declare (section 5).

**What the drive change measured** (sections 3.1 and 3.4): at B the DN code is no longer the kick train
(0.1% of DNs at their drive-alone feature against 76% at A on the connectome; their R² on the drive alone
0.41 against 0.84), but the readout has less, not more (raw I nominal on the connectome −0.014 against
+0.021 at A, paired on sixteen rooms). The sub-threshold pilot record and the twelve-room read conclude:
"the drive model was not what kept the cores near zero" (wp3-t1-pilot-k5-subthreshold.md reading 5;
wp3-subthreshold-point.md reading 5).

**The choice, written as two options for the PI (not chosen here).**
- **Option A, decision 20's point (decisions 1, 13, 20):** Shiu's kick at 1 Hz. It is the one point that passes decision 20 as written at 19 per rung; no amendment for the drive form; the
  decision-58 work is reported as a disclosed pilot diagnostic.
- **Option B, decision 58's form at decision 62's point (decision 58 is the standing decision on the
  drive):** kick 0.5 × 20 Hz, with this amendment, the N1 caveat of
  decision 62 (17 of 19, so decision 20 is not met as written unless the PI rules on it), the drive-alone
  caveat, docs/04 1.3's out-of-band reading for N1 (section 2.1), and the pilot configs, gates and any scale
  fit redone at B.
- Recording both and choosing by decision 20 alone was offered in the sub-threshold pilot record (question
  1); under that rule A is the one that passes. The choice is the PI's; the records' three-way question
  (keep B, return to A, record both and choose by decision 20) is open.

## 3. The registration items of docs/06 section 6: the D2 part

| Item | Value or open | Status | Rests on, and what settles it |
|---|---|---|---|
| Type-level slot | **N3c** | decided (PI 2, 14) | Validity is the 30% floor: changed share 0.826 at K = 99 (`ladder_floor/31e074741df015b7`); N3s 0.0251 and N3t 0.025 below it. Block-relative edges changed 0.751 (absolute 0.676, cap 0.900); chance kept male-cns 0.3113 against N3c's 0.3234 (`ladder_report/4d66e2d3e5b003be`), FlyWire 0.3313 against 0.3442 (`62f96d7626f5719c`); no 90% gate for type-level nulls (N1 keeps it). The K = 19 pilot cannot change it |
| SESOI Δ | **0.01 at both drives (the floor binds)**, read from the K = 5 pilots | open (D2 1): the K = 19 pilot over the entering conditions | section 3.2: on I − I_ego at T4.2, the one entering condition, the gap is 0.024 (A) and 0.008 (B), 0.2 x gap 0.0048 and 0.0016 (computed here), both under the 0.01 floor |
| Δ_2 (H2) | [not yet measured: an H2 pilot under RE2] | open (D2 9): needs the per-neuron Poisson input; not the K = 19 pilot | d2 note section 1 |
| Reliability rule and cap | noise SD < 25% of max(null SD, Δ), at most 3 x the planned replay | plan; lengths decided (PI 5, 15) | [not yet measured: the split-half noise SD of paired differences on T1 streams, at either drive]; `run_d2_pilot_stats.py` was not run on the T1 pilots (it reads T4.1 only, needs a leak-check run and assumes 30 s blocks; wp3-t1-pilot-k5.md). The target is 0.25 x 0.01 = 0.0025 wherever Δ binds (computed here); the nuisance terms of section 3.5 are of that size or larger |
| Replay material | the sixteen T1 training rooms (episode seeds 1,000,000 to 1,000,015; 1,163.9 s of robot time per stream) with their ego re-render, the T4.7-dim-warm batch `20261017T003502Z` with ego `20261017T012448Z` (H1's lighting condition, decision 59) and the T4.8 batch `20261017T022536Z` with ego `20261017T033030Z`; poses repeat bit for bit against the nominal batch | the material for the K = 19 pilot's render conditions exists for these sixteen rooms (board, 2026-10-17 06:05); 1,163.9 s is below the 1,800 s per condition of decision 15 | wp2-t1-timing-batch.md; wp3-t1-pilot-k5.md; [not yet measured: how many further T1 twin batches the 1,800 s rehearsal length needs] |
| Minimum target variance | Var(e⊥) >= 20% of Var(y) near clutter, each arm | open (D2, real arm): the real pilot session | simulated on the sixteen T1 rooms: 0.951 (v_x), 1.533 (ω) over 52,868 near steps of 58,195; passes (the same labels at both drives) |
| Teacher noise ceiling | bar 0.9 per output (design) | open (D2 4): pooled or per block | pooled 0.972, 0.973 (passes); per room above 0.9 in 12 of 16 rooms; room e03 −0.151 and −0.256, e09 0.709 and 0.294, e02 0.708 and 0.916, e05 0.936 and 0.696 (wp3-t1-pilot-k5.md). The diagnostics use the twelve rooms at or above 0.9 (pooled 0.987, 0.982) |
| H2 floor | median pilot N1 and N3s: X >= 0.02, within R² >= 0.10, T >= 0.3, above N6; RE1 positive control T >= 0.5 | open (D2 9): H2 pilot under RE1, RE2 | not measured; floor per injection set N1 RE2 1.43, N3c 0.93, N4s 1.36 (`range_encoders/d463f43cb07cb3fe`) |
| Closed-loop floor | median pilot N1 and type-level instances against u_goal alone, at the chosen s and the next lower one | goal arm decided (PI 6, 24); floor open (D2 8): the five-arm T1 batch, parked since 2026-10-19 | no T1 closed-loop run; every earlier closed-loop number is on the retired loop room (caveat 6) |
| Closed-loop score and episode end | pSPL with l the shortest free-space path on the floor plan to the edge of the 0.5 m goal region (the straight line where no floor plan exists); progress is the share of l closed; the episode ends at the first contact or the first step within 0.5 m of the goal, no snap; goal-only arm in every batch; every episode runs to 90 s otherwise (PI 54) | decided (PI 6, 18, 21, 54; decision 21 withdrew decision 18's snap) | wp3-pspl-reference.md, wp3-planner-route.md; caveat 6 |
| T1 flow (demonstration and proxy-validity check, not the test) | five arms: u_goal alone, N6, N5, the connectome, IL-GRU at matched parameters; the declared stand-in nav2_standin and the teacher's own line as reference lines (decision 43, B plus C); success rate, pSPL and contacts per episode; a localisation readout as an open-loop diagnostic | decided (PI 24); parked since 2026-10-19 (the PI's refocus); H1's statistic stays the paper's test | the arms exist in code (wp3-arms-in-code.md, wp3-nav2-standin.md, wp3-localisation-readout.md); no T1 arm batch has run; caveat 11 |
| Closed-loop episode count | 30 to 90 by the reliability rule | open (D2 6): a closed-loop Δ in pSPL units | [not yet measured on T1] |
| Handicap calibration | Gaussian feature noise, DN subsampling fallback; 0.5 ± 0.1 both ways with four instances per direction | open (D2 6): the K = 19 pilot (needs >= 8 instances per rung) | not run on the T1 pilots (K = 5 gives k = 2 per direction) |
| Leak check (a) | refit R² under T4.4, RE0 < 0.01 for the connectome and every rung median, both arms, else Stage 1 blocked | plan; open: the K = 19 pilot, the real pilot session | [not yet measured on T1 streams: no leak-check run exists for either T1 pilot]; on the retired loop room it passed vacuously (nominal I < 0.01) |
| Leak check (b) and extended basis | harmonics of φ_c to 3rd order, bumps in d_c at 0.5 m spacing; once, then goal-confounded | plan; open (D2 5): the second round's scale, bump range and width | [not yet measured on T1 streams]; on the loop room the verdict flipped to pass for both rungs with the sensitivity subject N5-bc57d5 at K = 5 (wp3-d2-stats-k5-ego.md item 6) |
| Leak check (c) | I − I_ego per instance is the H1 statistic | plan | formed on both T1 pilots (section 3.1) |
| Forecast | uniform prior on z, 0 to 3; revise conditions, scenes or replay (never Δ) if P(unresolved) > 0.5 | plan; values open | [not yet measured: the docs/04 E3 forecast on the T1 pilots]; this draft's reading of the pilots is in section 3.3 |
| Condition entry | a condition enters if N6 and the median instance drop >= 10% and stay above zero, read on I − I_ego (E3's I_deg and I_nom); raw I secondary | statistic decided (PI 23); entry open: the K = 19 pilot | **at both drives only T4.2 enters on I − I_ego; none on raw I** (section 3.1); T4.7-dim-warm and T4.8 [not yet measured: no core states on those renders] |
| Pilot scene and seed lists | the T1 scene set (`t1.seed` lists: training 1,000,000 + i, evaluation 2,000,000 + i) rendered in the twin batches with ego renders; pilot instances seeds 0 to 18 of each rung | scene source decided (PI 25, 26); lists open | the K = 5 pilots used training seeds 1,000,000 to 1,000,015 and instance seeds 0 to 4, so these are pilot material and never enter a confirmatory test; a_priori_targets `pilot_scenes` still names the loop-room batch 20261009T083448Z, which decision 26 retires |
| Connectome-dependent choices and sensitivity run | see section 5 | open (D2 6): the form | no sensitivity run on the T1 pilots |
| Twin fidelity gate | docs/04 1.10 rows | open: the twin-gate recordings (WP5) | machinery only (`twin_gate/31e4942746d268af`) |
| D2 outcomes, disclosed pilot | this section and the D2 note | open: D2 | the T1 pilot records |
| Descoping | none; A5 (PPO at 20 M steps, about 490 h per seed on the rendered twin) the first candidate | open (D2 11): PI at D2 | d2 note section 1 |
| D1 gates as a Stage 1 input | (a) to (d) at 30 trials and the replication gates | section 2.1 | replication gate FlyWire 0.878 on 164; male CNS 0.835 on the mapped set (decided, PI 8, 16; caveat 7) |

### 3.1 The pilot data: the K = 5 pilots at both drives

Two pilots, identical but for the drive: the connectome, seeds 0 to 4 of N5, N1 and N3c (ladder/0.3,
ties_fixed), N6 beside them; the sixteen T1 training rooms in the same order (e00 first), nominal and
T4.1 (C01 lost), T4.2 (C01, C03), T4.3 (C01, C03, C04), each with its ego-only stream; RO-lin on the plan's
λ grid; the same labels, ĝ and e⊥; N6 has no core and no kicks and is bit-identical in the two. **A** is
`openloop_pilot/cd38101e865fee9a` (wp3-t1-pilot-k5.md; 11.8 h under the lock, 39 GB), **B**
`openloop_pilot/f7564e8dd37e10ef` (wp3-t1-pilot-k5-subthreshold.md; 19.3 h elapsed over five launches, the last in four attempts, 41.9
GB). Covered share of the eye: nominal 0.917, T4.1 0.897, T4.2 0.563, T4.3 0.227. I is the unclipped
held-out R² on e⊥ averaged over v_x and ω; I < 0 is worse than predicting the pooled mean.

Rung medians (K = 5), each cell A / B:

| Role | Quantity | nominal | T4.1 | T4.2 | T4.3 |
|---|---|---|---|---|---|
| connectome | I | +0.021 / −0.014 | −0.008 / −0.035 | −0.050 / −0.071 | −0.126 / −0.128 |
| N5 | I | −0.112 / −0.113 | −0.111 / −0.119 | −0.118 / −0.130 | −0.149 / −0.142 |
| N1 | I | −0.095 / −0.103 | −0.094 / −0.109 | −0.111 / −0.123 | −0.142 / −0.131 |
| N3c | I | +0.012 / −0.020 | −0.017 / −0.040 | −0.064 / −0.087 | −0.131 / −0.131 |
| all 15 | I | −0.081 / −0.098 | −0.086 / −0.099 | −0.102 / −0.117 | −0.139 / −0.132 |
| N6 | I | +0.222 | +0.243 | +0.200 | +0.083 |
| connectome | I − I_ego | +0.067 / +0.060 | +0.065 / +0.059 | +0.032 / +0.032 | +0.011 / +0.010 |
| N5 | I − I_ego | +0.029 / +0.017 | +0.029 / +0.010 | +0.014 / +0.005 | +0.003 / +0.002 |
| N1 | I − I_ego | +0.028 / +0.018 | +0.035 / +0.013 | +0.014 / +0.004 | +0.005 / +0.002 |
| N3c | I − I_ego | +0.086 / +0.063 | +0.078 / +0.059 | +0.038 / +0.012 | +0.009 / +0.003 |
| all 15 | I − I_ego | +0.045 / +0.026 | +0.036 / +0.017 | +0.017 / +0.005 | +0.005 / +0.002 |
| N6 | I − I_ego | +0.074 | +0.074 | +0.051 | −0.046 |

Ranges per rung (nominal I): A N5 −0.117 to −0.071, N1 −0.113 to −0.061, N3c +0.001 to +0.022; B N5 −0.120
to −0.092, N1 −0.116 to −0.084, N3c −0.029 to −0.007. Paired by instance, B lowered raw I by 0.035 on the
connectome, 0.026 to 0.036 on N3c and 0.001 to 0.023 on N5 and N1, and lowered I − I_ego on every core (by
0.007 to 0.030). Per output the cores' only signal is ω (connectome R² 0.119 at A, 0.075 at B); v_x is
predicted worse than its mean by every core.

**The connectome against each rung** (descriptive at K = 5: rank of six, D = connectome − rung median,
z = (connectome − rung mean) / rung SD; smallest p 1/6; with five instances each SD has a relative error of
about 35%, so z is indicative only). On I − I_ego, A / B:

| Rung | nominal: rank; D; z | T4.1 | T4.2 | T4.3 |
|---|---|---|---|---|
| N5 | 1 / 1; +0.038 / +0.042; +2.85 / +4.40 | 1 / 1; +0.035 / +0.048; +4.81 / +6.15 | 1 / 1; +0.017 / +0.028; +2.83 / +4.28 | 1 / 1; +0.008 / +0.008; +3.60 / +4.02 |
| N1 | 1 / 1; +0.039 / +0.042; +3.46 / +5.97 | 1 / 1; +0.029 / +0.046; +4.00 / +5.79 | 1 / 1; +0.018 / +0.029; +2.04 / +8.14 | 1 / 1; +0.007 / +0.008; +2.12 / +3.53 |
| N3c | 5 / 4; −0.020 / −0.003; −1.59 / −0.27 | 6 / 4; −0.014 / −0.000; −1.61 / −0.00 | 5 / 1; −0.007 / +0.020; −0.99 / +1.77 | 3 / 1; +0.002 / +0.007; +0.24 / +1.74 |

Rung SDs at T4.2: A N5 0.007, N1 0.009, N3c 0.012; B 0.006, 0.004, 0.009. On raw I the connectome ranks 1 of
6 against N5 and N1 in every condition at both drives and 1 to 3 of 6 against N3c.
dI_N6 = connectome − N6 on I − I_ego: A −0.007, −0.010, −0.020, +0.058; B −0.014, −0.016, −0.019, +0.057
(nominal to T4.3); on raw I A −0.200 to −0.251, B −0.211 to −0.277. On docs/04's axis from median N5 (0) to
I(N6) (1), on I − I_ego: A 0.84, 0.79, 0.46, −0.16; B 0.75, 0.76, 0.60, −0.16.

**Condition entry under decision 23, as both records apply it** (docs/04 E3: a held-out condition enters if
it lowers I for N6 and for the median pilot instance, the median over the fifteen rung instances, by at
least 10% of nominal and leaves both above zero; I read as I − I_ego):

| Condition | N6: nominal → condition (drop) | Median instance, A | Median instance, B | Enters, A / B |
|---|---|---|---|---|
| T4.1 | 0.0739 → 0.0742 (−0.4%, a rise) | 0.0446 → 0.0358 (20%) | 0.0258 → 0.0173 (33%) | no / no (N6 does not drop) |
| T4.2 | 0.0739 → 0.0515 (30%) | 0.0446 → 0.0165 (63%) | 0.0258 → 0.0046 (82%) | **yes / yes** |
| T4.3 | 0.0739 → −0.0465 (163%) | 0.0446 → 0.0049 (89%) | 0.0258 → 0.0023 (91%) | no / no (N6 below zero) |

The verdicts are set by N6, which the drive does not touch. On raw I no condition enters at either drive
(the median instance is below zero everywhere; N6's T4.2 drop is 9.8%). Under the wide per-output λ grid
(decision 60) T4.2 does not enter at either drive: N6 drops 25%, but the median instance's nominal
I − I_ego is below zero (−0.005 at A, −0.007 at B). docs/04 1.7 foresees a T4.1 too mild to enter; T4.3
failing because N6's ego-only readout beats its full readout is not foreseen there. So I_deg, the mean of
I_c over the entering conditions, is the T4.2 value alone at both drives.

**The wide λ grid (decision 60's sensitivity), nominal, A / B.** Raw I: connectome +0.043 / +0.008 per
output; N5 and N1 medians −0.056 to −0.057; N3c median +0.030 / −0.003. I − I_ego per output: connectome
+0.035 / +0.023, N3c median +0.047 / +0.021, N5 and N1 medians −0.007 to −0.010: per output N5 and N1 carry
nothing on I − I_ego at either drive, and the plan grid's +0.01 to +0.03 for them is the over-shrunk ego
readout falling further below zero than the full one (wp3-t1-pilot-k5-subthreshold.md).

### 3.2 What the pilots give for the SESOI, and the power at K = 19 and K = 99

**The SESOI by the plan's rule** (docs/04 1.2: Δ = 0.2 × (best pilot rung median − median N5) in I_deg, at
least 0.01; if that gap is not positive, 0.2 × (I(N6) − median N5), same floor). With T4.2 the only
entering condition, I_deg is I − I_ego at T4.2; N1 and N3c are the confirmatory rungs, and N3c is the best
rung at both drives (the records' `analysis/sesoi.sesoi` reading):
- A: 0.2 × (0.038 − 0.014) = 0.2 × 0.024 = 0.0048, under the floor, so **Δ = 0.01** (computed here from the
  record's medians; the record's gap at T4.2 is 0.024).
- B: the record's gap at T4.2 is 0.008 (its sesoi reading on the unrounded medians; the printed medians
  0.012 and 0.005 give 0.007); 0.2 × 0.008 = 0.0016, and 0.2 × 0.007 = 0.0014, both under the floor, so
  **Δ = 0.01** (computed here).
- The gap is positive at both drives, so the N6 fallback does not apply. Read in every condition, the
  records give Δ 0.0115 at A nominal and the floor everywhere else.
- These are K = 5 readings; the plan sets Δ from the 19-instance pilot. At either drive the floor binds by a
  factor of about 2 (A) and 6 (B) (computed here: 0.01 / 0.0048 and 0.01 / 0.0016).

**Power under the plan's own rule** (docs/04 1.2: p = (1 + #{k : s_k >= s_0}) / (K + 1); Holm at α 0.05 over
N1 and the type-level rung; the binomial power table by z):
- **K = 19:** the smallest p is 1 / (19 + 1) = 0.05; Holm's first step compares the smallest p with
  0.05 / 2 = 0.025 (computed here), so no rung can be classed above or significant at K = 19, whatever the
  data. The plan says the same of K = 20 ("estimation only"); the K = 19 pilot estimates Δ, noise and entry,
  it tests nothing.
- **K = 99:** the smallest p is 0.01, under 0.025, so the test can reject. Its power depends on z. The
  pilots' z at T4.2 (= I_deg) read against the plan's table (one open-loop arm; both arms; H1 decision):
  - N3c at A: z −0.99, below the table's first row (z 1.0: < 0.01, < 0.01, < 0.01).
  - N3c at B: z +1.77, between the rows z 1.5 (0.06, < 0.01, < 0.01) and z 2.0 (0.50, 0.25, 0.25).
  - N1 at A: z +2.04, at the row z 2.0 (0.50, 0.25).
  - N1 at B: z +8.14, beyond the row z 3.0 (> 0.99).
  - The H1 decision needs both rungs, so its power is bounded by N3c's: under 0.01 at A, under 0.25 at B.
- Three limits on this reading: the z values rest on K = 5 SDs (relative error about 35%) of 0.004 to 0.012;
  the table assumes connectome noise at 25% of the null SD, i.e. replay long enough by the reliability rule
  [not yet measured: the split-half noise SD on T1 streams]; and a class needs both open-loop arms, while the
  real arm has no data.

### 3.3 The outcome class the pilots forecast (a forecast, not a result)

The plan's classes (docs/01 sections 4.2 and 11; docs/04 1.2) are read on I_deg = I − I_ego at T4.2, with
Δ = 0.01. The plan's formal forecast (per-rung class probabilities and P(dI_N6 ≤ Δ) over a uniform prior on
z, 0 to 3) is [not yet measured on the T1 pilots]. This draft's reading of where the K = 5 values point:
- **N3c (the type-level rung): unresolved (class 5).** D is −0.007 at A (inside ±Δ, which points to
  *equivalent* if the 90% interval of D also falls inside ±0.01 [not yet measured: the bootstrap interval of
  D over blocks and instances]) and +0.020 at B (above Δ, at z +1.77, power under 0.50 per arm). The sign of
  D flips with the drive, and the nuisance terms of section 3.5 (a second kick realisation moved N3c's
  I − I_ego by up to 0.027 on twelve rooms) are larger than Δ, so neither *equivalent* nor *above* can be
  forecast; *unresolved* is the class the plan gives a rung that fits no class 1 to 4.
- **N1: above (class 1) if Holm p <= 0.05 and D >= Δ at K = 99; the nuisance terms of section 3.5 (0.005
  to 0.05) are of the size of D itself (0.018, 0.029), so they lower the power to reach p <= 0.05, and a
  rung that does not reach it with D inside ±Δ's interval is unresolved. docs/04 1.2: classes 1 to 4 take
  precedence over the cap.** D is +0.018 (A) and
  +0.029 (B), above Δ, with the connectome above all five N1 instances in every condition at both drives.
  But both terms of I − I_ego are below the constant predictor for every N1 instance (raw I −0.131 to
  −0.093 at T4.2 at A; I_ego −0.139 to −0.107), and under the wide per-output grid N1's nominal I − I_ego is
  below zero (−0.011 to −0.009 per instance at B) and its T4.2 median is −0.000. Whether a class can rest on that is open (section 7,
  question 3).
- **H1 as a whole: not "confirmed".** "Confirmed" needs above both rungs and the closed-loop criterion; the
  pilots point away from above against N3c, and no closed-loop T1 run exists.
- **The wording, whichever class:** dI_N6 at T4.2 is −0.020 (A) and −0.019 (B), not above Δ, so docs/04 E3's
  wording applies: "the core transmits front-end information with rung-dependent loss", and in docs/01
  section 11's skeletons "retains more" becomes "loses less of the front end's information".
- **The skeleton the pilots point to:** with N1 above and N3c unresolved, the rung-wise skeleton ("exceeds
  degree-level structure, not type-level") with N3c's class clause; with both unresolved, the *unresolved*
  skeleton ("The connectome lies at the [P]th percentile of N1 and [type-level rung] and at [position] on the
  axis from a matched random reservoir to the front end alone ..."). On the axis the connectome sits at 0.46
  (A) and 0.60 (B) at T4.2. docs/01 section 11 records the closing review's judgement that the most likely
  branch is "a null or unresolved ladder", and moves the venue choice to after the results, not the design.

### 3.4 The pilots' diagnosis: the grid's rule, the sub-threshold test and the connectivity test

**The decision rule written before the grid ran** (wp3-oppoint-grid.md, copied from the scratch plan of
03:36 on 2026-10-17; the grid started at 06:35). A point "carries something" if all of: (1) decision 20's
criterion holds for the connectome and both rung instances, and the pilot's T1 share above 100 Hz is under
2%; (2) the mean of N5-1c555d's and N3c-3dc1cb's raw I nominal is at least +0.05, and at least 0.05 above
the anchor's, paired; (3) the same mean of I − I_ego nominal is at least 0.05; (4) T4.2 still lowers
I − I_ego of N6 and of that mean by at least 10%, both above zero; (5) the wide per-output readout gives the
same verdict on items 2 and 3 (a sensitivity). The connectome is reported but does not enter the rule.

**Its outcome.** No point carries anything: g_fe 0.05, 0.1 and 0.2, each with the drive at 1 Hz and off, on
twelve rooms (the rooms with a teacher noise ceiling of at least 0.9). Item 1 passes only at the anchor
(0.05, 1 Hz), which fails items 2 and 3 (rung-mean raw I −0.084; I − I_ego 0.0486, short of 0.05 by 0.0014, computed here). Item 2
fails everywhere (best rung mean +0.019 at (0.2, off), +0.024 per output). Item 4 fails everywhere because
N6 drops only 2% under T4.2 on these twelve rooms. The best I − I_ego values (N3c +0.156, connectome +0.149,
at g_fe 0.1) sit at points that fail decision 20 and shrink to +0.045 to +0.081 per output. Applied at B on
the same twelve rooms (wp3-subthreshold-point.md), the rule fails every item: regime (N1 17 of 19), raw I
−0.105 (rung mean), I − I_ego +0.048, T4.2 N6 drop 2%; "the point carries nothing under the rule written
before the run".

**The sub-threshold test the grid record wrote before decision 58's run.** It named two outcomes: reach set
by connectivity (never-reached share stays near the drive-off values, raw I under +0.05) or by the
background (share falls well below the anchor's 0.76, raw I rises). What happened matched neither as
written: the never-reached share collapsed (connectome 0.76 to 0.06) and raw I fell (−0.022 to −0.057). The
record reads it on the strongly reached set (mean scene share S̄ > 0.5): 12 to 17% of the pool at all three
points, largely the same DNs (135 of the connectome's 158 at B among the anchor's 170), so "the background
changed the DN code but not its content", the connectivity branch.

**The connectivity test (decision 63; wp3-dn-reach-connectivity.md).**
1. **Which DNs the scene reaches is set by the wiring.** The strongly reached set is nested across gain (96
   to 100% of the smaller set inside the larger, every role, both drive chains), shared 89 to 100% between
   drive off and the 1 Hz kick at equal gain and 80 to 94% between B and the other points; in every role at
   every point its members are the DNs with the strongest one- to three-synapse input from the VPNs (AUC
   0.82 to 0.94 on the weighted measures). In the connectome 91 to 94% of the reached DNs have a direct VPN
   synapse. Proximity is not enough: at B, 18 connectome DNs with a summed two-synapse weight above 10⁶ stay
   at S̄ < 0.01, 16 of them silent in every room.
2. **The wiring does not explain the null, and the connectome is not special.** Its reached set is never the
   largest (anchor: 170 against N3c 224 and N5 74; B: 158 against N3c 226, N1 197, N5 32), its DN pool is
   the furthest from the VPNs of the four graphs (median path cost 0.0276 against 0.0147 to 0.0204; a direct
   VPN synapse for 67% of its DNs against 100% in N5 and N1), and the rule "strong VPN input within two
   synapses" holds in every role. Across 22 point-role pairs, sets of 32 to 497 DNs give raw I from −0.154 to
   +0.069 (Spearman 0.48); the largest set still gives −0.032.
3. **The readout on the reached columns (sprint 32b).** With a drive on, restricting RO-lin to the reached
   columns raises raw I on the connectome and N3c by 0.05 to 0.06 on the plan's grid, but only back to the
   drive-off level (anchor: connectome −0.022 to +0.039, N3c −0.020 to +0.037; B: −0.057 to −0.009, −0.064 to
   −0.013), never near N6 (+0.202); about half of that gain is less v_x overfitting. I − I_ego is unchanged
   by the restriction (within −0.020 to +0.007), and an equal number of random unreached columns gives about
   zero (−0.000 to +0.014 by draw). N5's and N1's reached sets score at or just below the intercept (−0.077 to
   −0.091); on all columns with a drive on they sit well below it (−0.145 to −0.154), so for them the
   unreached columns only cost.

**What the data settle.** The null is not a reach deficit of the connectome; reach is set by VPN proximity
alike in every substrate; the drive model was not what kept the cores near zero; the unreached DN columns
carry none of e⊥ and cost the plan-grid readout 0.05 to 0.06 of raw I with a drive on; the reached DNs carry
little of e⊥ (I − I_ego +0.03 to +0.06 for the connectome and N3c with a drive on, about zero for N5 and N1),
and the connectome and N3c look alike in this.

**What they cannot settle** (each record's own limits):
- **Twelve rooms**: outer folds of two or three rooms; differences of 0.01 to 0.02 are within the spread of
  the random draws at B (up to 0.03 in raw I).
- **One instance per rung**, chosen as medians at the anchor; N5's large swings with the drive (74, 159 and
  32 reached DNs) cannot be told apart from the instance.
- **No jitter reference for S**: part of the reached set may be scene-triggered spike-time spread in a
  network whose echo-state check fails, not scene content; a set chosen by content could read more.
- **A linear readout** on the 50 ms filtered rate (RO-lin); a non-linear readout of the reached DNs is outside
  the check. The reached set was chosen with the held-out rooms in view (not nested), though without e⊥.
- **g_fe 0.05 only** for the readout check; six of the seven reach points fail decision 20; distances are
  synapse counts, not currents, and signs cancel only within a VPN–DN pair.
- docs/04 1.9 item 6 (input-to-DN reachability and summed effective weight, on which the H1 statistic is
  regressed) is the plan's form of this diagnostic; the test's w1 to w3 are close to it but not the
  plan's in-strength-normalised effective weight.

### 3.5 Nuisance terms the records found

| Term | Size found | Where it enters | Record |
|---|---|---|---|
| Kick seed (one realisation per run, decision 3) | a second kick realisation on the same twelve rooms and folds moved raw I by +0.003 to +0.010 and I − I_ego by −0.027 to −0.005 (N3c the largest) on the plan's grid; rung means +0.010 and −0.016 (a size, not an SD). Nine seeds at the 2 Hz stand-in point on the loop room: SD 0.0043 / 0.0053 (connectome, nominal / T4.1), 0.0052 / 0.0031 (N1-8b236d) | against the 0.0025 reliability target and Δ 0.01; whether the split-half noise SD already holds it is untested | wp3-oppoint-grid.md; wp1-poisson-seed-spread.md |
| GPU step rounding | on the compiled step the connectome's I differed between stored pilots by up to 0.012 (fresh runs SD 0.0019); the deterministic step (decision 3) removes the run-to-run term (repeats bit-identical, shape-free at batch 1 and 4). Left: GPU and CPU spike trains diverge with the summation order (parity holds at rate level, r 0.999995 / 0.999994); the grid's, the twelve-room read's and pilot B's resumed or reloaded states are expected to equal a recomputation, not checked bit for bit | cross-device comparisons; resumed runs | wp1-gpu-step-spread.md; wp1-deterministic-step.md; wp3-oppoint-grid.md, wp3-subthreshold-point.md and wp3-t1-pilot-k5-subthreshold.md ("Stale or reused outputs") |
| Fold order (room order) | the same K = 5 states read with the rooms in another order moved the cores' raw I by 0.030 to 0.047 and N6's I − I_ego from 0.070 to 0.040, N6 having no kicks at all: up to about 0.05 on twelve rooms, more than the kick seed | any comparison across records that order rooms differently; paired readings must share the order | wp3-oppoint-grid.md ("The fold assignment matters more than the kicks") |
| The T4.2 entry read on a room subset | N6's I − I_ego drops 2% under T4.2 on the twelve rooms (0.070 to 0.069) against 30% on the sixteen (0.074 to 0.052); 19% under the wide per-output grid on the twelve | condition entry: at these sizes it depends on the room set and the λ grid; the entry read on the full room set is the plan's | wp3-oppoint-grid.md open question 3; wp3-t1-pilot-k5-subthreshold.md |
| λ grid (decision 60) | the plan's grid picks its top value (1e4) in every core fit; the wide grids lift raw I by 0.03 to 0.08 and shrink I − I_ego, removing N5's and N1's | every pilot reading; reported beside the plan's grid | wp3-t1-pilot-k5-subthreshold.md; wp3-subthreshold-point.md |

## 4. Caveats the decisions carry (to stand beside every row they touch)

1. **Drive-alone pass at both drives (PI 20, 62).** At A the drive plus the front end, with no recurrence,
   pass the regime criterion by themselves (23 of 25 in band, 0.83% above 100 Hz), and 88.9 to 91.2% of
   every network's neurons fire at the drive-alone rate at their best point. At B the drive alone passes too
   (24 of 25, 0.90%). The regime pass does not separate network from input at either drive
   (wp1-relaxed-point.md, wp3-subthreshold-point.md).
2. **The relaxed criterion (PI 20).** docs/04 E1 item 4's bar (under 1% above 100 Hz) and docs/04's design
   band of 0.5 to 5 Hz were relaxed to 0.5 to 10 Hz and under 2%, and the point moved to g_fe 0.05. The
   reason, as the decision gives it: the gates and the plan's criterion pull apart along the visual gain. At
   g_fe 0.0125 the connectome passed the criterion and failed gates (b) to (d); at 0.035 and 0.05 the
   plan's criterion fails the connectome, and the bar alone or the band alone still leaves it failing at
   0.05. Out of band at A: `visual_projection` (18.3 Hz), `efferent_ascending` (23.2 Hz),
   `descending_neuron_tbc` (0.25 Hz). The per-superclass form was offered and not taken. The bar is a
   departure from docs/04 E1 item 4 that the PI enters in `preregistration/deviations.md`.
3. **The point and criterion are chosen so that the connectome passes.** Decision 20 chose g_fe 0.05 with a
   criterion relaxed so that the connectome (and all ten networks of the stored sweep) pass there, scored on
   stored sweep rates, motivated by the D1 gate readouts at decision 13's point: a connectome-dependent
   choice, declared in section 5.
4. **N3c's check (PI 14).** N3c fails the 90% edges-changed check on every instance, absolute (0.676) and
   block-relative (0.751), while clearing the 30% floor everywhere; a random block-preserving graph keeps
   about as many edges by chance, so the instances are not under-mixed. Dropping the check as a gate for
   type-level nulls is a deviation the PI enters in `preregistration/deviations.md`.
5. **The seed as a nuisance factor (PI 3).** Inference is conditional on one kick draw. Its size is in section
   3.5; the SD to register comes from the 9-seed sweep at the chosen drive [not yet measured: no sweep at A
   or B; the nine-seed values are from the 2 Hz stand-in point on the loop room].
6. **The pSPL reference and the task (PI 6, 18, 21, 24).** Decision 21 withdrew decision 18's snap; l is the
   shortest free-space path on the floor plan, inflated by 0.4817 m [design], to the edge of the 0.5 m goal
   region. Every closed-loop number in the earlier drafts is on the retired loop room and the compiled step;
   none is on T1, and the T1 arm batch is parked.
7. **The replication gate's drive form and side rule (PI 16).** The male-CNS gate ran on Shiu's drive form
   (sets Poisson-driven, no background, from rest), a departure from docs/04 E1 ("all gates run at the
   matched operating point"); about a quarter of the core is active, P001 comes out reversed, and a silent
   engine would score 0.64. The pass (132 of 158, 0.835) is reported with the directional subset (40 of 57,
   0.70) and 0.805 over all 164 (wp1-shiu-malecns-gate.md).
8. **The engine's cost (PI 3).** On T1 streams the deterministic step took 0.18 to 0.30 wall s per model s
   per stream at A and 0.28 to 0.44 at B (core states 9.5 h and 15.3 h for 16 cores × 16 rooms × 8 streams);
   pilot B held about 14 GB of RAM per fresh instance, so a K = 19 pilot needs the lean write-and-drop path
   (wp3-t1-pilot-k5-subthreshold.md question 5).
9. **Latency at the stand-in point (PI 10).** L_fe and L_core were measured at g_fe 0.05, Poisson 2 Hz on the
   CPU step; neither decided drive shares that rate. The label lag needs the latency at the chosen drive.
10. **The loom-gate scorer (PI 7, 22).** A raise is the group's population mean rate change over its own
    300 ms lead-in above 2 SD across trials of the lead-in mean; no one-spike floor; MDN scored on its mean
    rate change over its baseline. No (b) or (c) row passes at either drive, nor under the scale factors;
    whether the background should reach the DNs is open (D1 1).
11. **The T1 flow is the demonstration, not the test (PI 24), and is parked.** The teacher's bar is not met
    (12 of 24 on the CPU harness; on the twin, clean 2 of 8 succeed with no collision and p5 0.60 m, DART 4 of
    8 with one person contact). Since 2026-10-19 the closed-loop five-arm batch, the DAgger rounds, the
    IL-GRU and Nav2 stand-in arms and the localisation readout are parked; none has a T1 number.
12. **The scene distribution (PI 25, 28, 29, 32).** Every value of `t1_scenes.yaml` is [design], accepted as
    the working set (decision 29) and registered only with the note; paths lean short (quartiles 11.7, 13.8,
    16.1 m over 200 training seeds, wp2-t1-scenes.md).
13. **The null itself.** Every core's raw I is near or below zero at every point tried (two drive models, g_fe
    0.05 to 0.2, drive on and off), against N6's 0.20 to 0.22. H1's statistic on these pilots is a difference
    of two readouts both near or below the constant predictor; its positive values for the cores come from
    the ego-only readout falling further below zero than the full one (wp3-t1-pilot-k5.md reading 4).
14. **The sub-threshold point fails decision 20 at 19 per rung (PI 62).** If B is chosen, every B-row carries
    the N1 caveat (17 of 19) and docs/04 1.3's out-of-band reading for N1 (section 2.1).

## 5. Declared connectome-dependent choices (docs/06 6, principle 6)

Declared: leak check (b) (named by docs/04); the RE1 positive control (connectome T >= 0.5; not run); the
operating point and the relaxed regime criterion (decision 20, caveats 2 and 3); the descriptor rank
threshold chosen on connectome data (wp3-descriptors.md); the g_fe target raise from 20 to 30 Hz after a
connectome run (it no longer acts). **New, to declare or argue away (open, D2 6):** the drive change of
decision 58, taken on the K = 5 pilot's readouts of every core, the connectome's included; if B is chosen it
joins this list. The grid's decision rule kept the connectome out of its verdict (principle 6), and its
instances were chosen as rung medians at the anchor, which is a point-dependent but not a
connectome-dependent choice. To declare or argue away (open, D2 6): the type-level floor and the H2 floor;
device parity checked on the identity. Not dependent: Δ (rung medians and N6 only); the goal arm; the
replication map. Sensitivity run: none on the T1 pilots; on the loop room one random subject (N5-bc57d5, K = 5) flipped leak (b)
to pass for both rungs, as N1-c11471 did on the uncorrected I of sprint 16, whose N1 revision trigger does
not recur under I − I_ego (wp3-d2-stats-k5-ego.md item 6), so the number of subjects is a PI ruling before filing.

## 6. What the K = 19 pilot can still change, and what it cannot

The K = 19 pilot (decision 58: after the regime check and gates at the chosen drive): the connectome and 19
instances each of N5, N1 and N3c, 1,800 s of replay per rung (decision 15) on T1 streams with ego renders,
nominal and the H1 conditions (T4.1 to T4.3, T4.7-dim-warm, T4.8), the D2 statistics on its states,
simulated arm only. Preconditions not yet met: the drive choice (section 2.2); the configs at that drive
(`pilot_k19_ego.yaml` still reads g_fe 0.0125); replay beyond the sixteen rooms' 1,163.9 s; the lean memory
path (caveat 8).

**It can still change** (fields whose values it measures; the rules are fixed):
- Δ (rung medians at K = 19 over the entering conditions; the floor 0.01 binds at K = 5 at both drives) and
  with it every class boundary.
- The K = 99 replay lengths per rung under decision 5 (the noise SDs come from it, decision 15).
- The handicap level and whether the calibration passes both ways (first time with >= 8 per rung).
- The forecast and the revision trigger: P(unresolved) > 0.5 revises conditions, scenes or replay within the
  cap before filing, never Δ. On the pilots so far, section 3.3 points to unresolved against N3c.
- Condition entry (T4.7-dim-warm and T4.8 have no core states yet), and leak checks (a) and (b) in the
  simulated arm.
- The readout source for the closed loop (decision 5).
- The pilot scene and seed lists.

**It cannot change** (structural, decided before task data, or excluded by principle 6):
- The regime criterion and g_fe (decisions 1, 13, 20); the drive form is the PI's choice of section 2.2, not
  the pilot's.
- Gate (c)'s scorer and the condition-entry statistic (decisions 22, 23).
- The type-level slot (decisions 2, 14).
- The engine and the seed's treatment (decision 3); the λ grid of the plan, with the wide grid beside it
  (decision 60).
- The weight rule, units off, s and the latency definition (decisions 10, 11).
- The replication mapping and gate form (decisions 8, 16); the closed-loop score and episode end
  (decisions 6, 21, 54).
- The T1 task, its arms and its scene distribution (decisions 24, 25, 28, 29, 32, 34); H1's lighting condition
  (decision 59).
- K = 99 for the confirmatory run (decision 4) and the pilot's own budget (decision 15).
- Operational rulings (decisions 9, 12, 17, 19, 26, 33, 39 to 42, 56) carry nothing the note will register.

**Not settled by it either way:** the real-arm items (target variance, leak checks, split-half reliability,
all on the real pilot session); H2's entry and Δ_2; the closed-loop floor and episode count (parked); the
twin gate; the teacher's bar; descoping; and, from section 3.4, whether the reached DNs' little information
is scene content or jitter (the jitter reference needs about one core block of GPU time per point).

## 7. Open for the PI before filing

1. **The drive (section 2.2):** A (decision 20's point, Shiu's kick at 1 Hz, the one point that passes decision 20
   as written) or B (decision 58's form at decision 62's point, decision 58 being the standing decision, with
   the amendment and the N1 caveat). The records' three-way question (keep B, return to A, record both and
   choose by decision 20) is open; the draft chooses neither.
2. **The loom gates (decision 53):** whether Paper A proceeds with (b) and (c) carried as failing at either
   drive.
3. **Classes on readouts below the constant predictor:** whether docs/04 E3's wording "the core transmits
   front-end information with rung-dependent loss", or a class at all, needs a positive raw I or a minimum
   I_nom (wp3-t1-pilot-k5.md question 2; wp3-t1-pilot-k5-subthreshold.md question 3).
4. **Condition entry with N6's ego correction:** whether entry reads N6 on raw I (T4.3 would enter for N6, T4.2
   misses by 0.2 points) or stays as decision 23 has it; and whether entry is read on the full room set only.
5. **The formal forecast:** whether the D2 machinery (`run_d2_pilot_stats.py`, adapted to T1 blocks and all
   four conditions, with a leak-check run) runs on the stored K = 5 states on the CPU before filing, or waits
   for the K = 19 pilot.
6. **The jitter reference for S** (about one core block of GPU time per point): decision 63 held card time
   until the connectivity test spoke; it has spoken.
7. **The connectome-dependent declaration** of decision 58's drive change (section 5), if B is chosen.

## Sources

docs/01 sections 3, 4.2, 7.4 and 11; docs/04 sections 1.2, 1.3, 1.7, 1.9, 1.11, E1, E2, E3; docs/05 (the
pipeline terms); docs/06 sections 1 (principle 6) and 6; preregistration/ (read only);
docs/decisions/pi-decisions-2026-10-12.md (items 1 to 63); d1-note-draft.md section 3; d2-note-draft.md
section 1; records wp3-t1-pilot-k5, wp3-oppoint-grid, wp1-subthreshold-drive, wp3-subthreshold-point,
wp3-t1-pilot-k5-subthreshold, wp3-dn-reach-connectivity, wp3-d2-stats-k5-ego, wp1-relaxed-point, wp1-registered-point-configs,
wp2-t1-timing-batch, wp1-d1-scale-factors, loom-readout-proposal, wp1-gates-at-point,
wp1-loom-gates-controls, wp1-shiu-malecns-gate, wp1-deterministic-step, wp1-gpu-step-spread,
wp1-poisson-seed-spread, wp1-time-scaling-measured, wp1-core-cpu-benchmark, wp3-ladder-99,
wp3-ladder-block-check, wp3-ladder-report-decided, wp3-pspl-reference, wp3-planner-route, wp2-t1-scenes,
wp2-backing-off and the earlier teacher records; the board docs/status/progress.md (from "2026-10-17 to
2026-10-19: the weekend gap" to the 2026-10-22 entries). Results directories under `data/derived/` were not
opened for this draft; every value is the record's.

## Changes in this draft (2026-10-22)

Stale sentences of the 2026-10-16 draft replaced (each quoted in short, with what replaced it):
1. Status: "brought to PI decisions 20 to 26 ... decisions 47 to 50 (the publishable package) touch nothing
   this note states" → the 2026-10-22 rewrite under decision 63, decisions 1 to 63.
2. Status: "with too few instances (K = 2 or K = 5 per rung), on a scripted 30 s route on which every core
   readout is below zero out of fold; the T1 task of decision 24 has no core run yet" → the K = 5 T1 pilots
   at two drives and the diagnostics on twelve T1 rooms.
3. Form: "The decisions are ... items 1 to 42 with the orchestrator rulings; the open items are the D1 note's
   section 5 ... and the D2 note's section 4" → items 1 to 63; the D1 and D2 notes' item structures.
4. "Settles" list: "the K = 19 rehearsal (on T1 streams, after the five-arm batch of sprint 30 and after the
   GPU wait ...)", "the batches wait for 20 GB free on GPU 0", "the five-arm T1 batch at K = 5 (sprint 30,
   decision 24)", "the 9-seed sweep (after the rehearsal ...)" → the K = 19 pilot of decision 58, the shared
   GPU, the CPU, a PI ruling; the T1 arms parked since 2026-10-19.
5. Runs cited: the sprint 26 runs, decision-21 rescores and decision-18 directories as the main sources → the
   D1 runs at both drives, the two T1 pilots, the grid, the twelve-room read and the connectivity test.
6. Section 1, Instance counts: "decided (PI 4): K = 19 rehearsal first, then K = 99" → PI 4 and 58, with K = 5
   run at both drives.
7. Section 2, Drive: "Poisson background into every core neuron, 1 Hz, gain 0.06875 mV" (one option) → A and
   B, the choice the PI's.
8. Section 2, g_fe: "The K = 19 pilot (pilot_k19_ego.yaml), seed-sweep and closed-loop configs still read
   decision 13's 0.0125 ...; the T1 K = 5 pilot (pilot_t1_k5_ego.yaml) reads 0.05" → the T1 VPN rates at both
   drives; only `pilot_k19_ego.yaml` named (the one checked for this draft).
9. Section 2, Regime criterion: the A values only → A and B, with N1 17 of 19 at B.
10. Section 2, Echo state: "passes at no point ... at decision 13's point and at decision 20's" → both drives.
11. Section 2, Engine step: "r 0.999995, 100% within, `det_step_parity/8f17371c7edfb66c`" → the parity on
    both T1 pilots.
12. Section 2, Poisson kick seed: "SD open: the 9-seed sweep (after the rehearsal)" → the sweep at the chosen
    drive and the grid's second realisation.
13. Section 2, Readout constants: the plan's grid only → the wide grid as decision 60's sensitivity, and λ at
    the top of the grid in every core fit.
14. Section 2, Label lag: "the latency at the decided point (PI 20)" → at the chosen drive, not yet measured.
15. Section 2, g_hat: "out-of-fold R² −0.119, −0.118 (zeroed)" (loop room) → the T1 values −0.043 and 0.576.
16. Section 2, Teacher: the CPU-harness history as the bar's evidence → the harness's 12 of 24 and the twin
    batch's clean 2 of 8 (wp2-t1-timing-batch.md); the long sprint-by-sprint history moved to the records.
17. Section 2, Scale factors: no drive qualifier → fitted at A only; a fit at Shiu's kick does not apply at B.
18. Section 3, SESOI: "0.01 at K = 2 and K = 5 ... the K = 19 rehearsal on T1 streams at the decided point" and
    the loop-room values (N5 0.0607, N1 0.0662, N3c 0.0578) → the T1 values at T4.2 at both drives, Δ 0.01.
19. Section 3, Reliability rule: "Rehearsal at 1,800 s ... K = 5 on I − I_ego asked N5 3,543 s, N1 the cap,
    N3c 1,800 s" → not yet measured on T1 streams; the loop-room lengths retired.
20. Section 3, Replay material: "16 distinct blocks (480 s) exist, all on the loop room; 1,800 s needs 60" →
    the sixteen T1 rooms (1,163.9 s) with ego, T4.7 and T4.8 renders.
21. Section 3, Minimum target variance: "simulated 0.397 (v_x), 0.898 (ω) on the scripted route" → 0.951 and
    1.533 on the T1 rooms.
22. Section 3, Teacher noise ceiling: "pooled 0.983, 0.978; lowest episode e01 −2.00" → 0.972, 0.973, 12 of 16
    rooms, e03.
23. Section 3, Closed-loop floor and score rows: the loop-room K = 1, goal-arm and rescore values → no T1
    closed-loop run; the arms parked.
24. Section 3, T1 flow: "the batch waits for 20 GB free on GPU 0 (PI 42; caveat 11)" → parked since
    2026-10-19.
25. Section 3, Handicap calibration: "K = 5, k = 2: fails every cell (wp3-d2-stats-k5-ego.md)" → not run on the
    T1 pilots.
26. Section 3, Leak checks (a), (b), (c): the loop-room values (connectome −0.1235; goal-confounded; T4.1
    connectome 0.0442) → not yet measured on T1 streams for (a) and (b); (c) formed on both T1 pilots.
27. Section 3, Forecast: "K = 5: N1 P(unresolved) 0.340, N3c 0.197; no trigger" (loop room) → not yet
    measured on T1; this draft's reading in section 3.3.
28. Section 3, Condition entry: "K = 5, scripted route: T4.1 and T4.7-dim-warm entered no on raw I ...; not
    recomputed on I − I_ego for this draft" → only T4.2 enters on I − I_ego at both drives.
29. Section 3, Pilot scene lists: the loop-room benchmark part (e02, e03, e10, e11) → the T1 training seeds
    used by the pilots as pilot material.
30. Section 3, D1 gates row: the long A-only text → section 2.1's table at both drives.
31. Caveat 1: "Drive-alone pass at the decided point" → at both drives.
32. Caveat 5: the nine-seed SDs as the seed's size → section 3.5, the grid's realisation beside them, the SD
    not yet measured at either drive.
33. Caveat 6: the loop-room rescore details → the closed-loop numbers are all on the retired loop room.
34. Caveat 8: "a K = 19 pilot on the 16 blocks takes 5.7 to 9.0 GPU-h ... about 350 GPU-h of states ... at
    K = 99 with the K = 5 per-rung lengths" (loop-room lengths) → the T1 per-stream rates at both drives and
    the memory precondition.
35. Caveat 9: "The label lag ... needs the latency at the decided point (PI 20)" → at the chosen drive.
36. Caveat 10: "At decision 20's point no (b) or (c) row passes ... GF DNp01 fires tonically near 197 Hz" →
    at both drives.
37. Caveat 11: the teacher's sprint-by-sprint bar history and "the batch waits for 20 GB free on GPU 0
    (decision 42), not for the disk" → the twin batch's bar and the parked arms.
38. Section 5: "Sensitivity run: at K = 5 one random subject (N5-bc57d5) flips the leak (b) verdict" → none on
    T1; the drive change of decision 58 added as a choice to declare or argue away.
39. Section 6 title and text: "What the K = 19 rehearsal can still change ... (after the five-arm T1 batch of
    sprint 30 and after the GPU wait ...)" and "The K = 19 pilot config ... moves to 0.05 before it runs; the
    T1 K = 5 pilot config ... reads 0.05" → the K = 19 pilot of decision 58 and its preconditions.
40. Section 6: "The drive, operating point and regime criterion (decisions 1, 13, 20): set on rates alone;
    principle 6 bars moving them on task readouts. Only a PI ruling can reopen them" → decision 58 is that
    ruling, taken on task readouts; the drive form is the PI's choice of section 2.2.
41. Section 6: "The rehearsal replays teacher-driven T1 episodes ... not the scripted route on which every
    core readout sat below zero; whether its readouts rise above zero is what it measures" → the T1 pilots
    measured it: they do not, at either drive.
42. Sources: "items 1 to 39", "sprints 23 to 29e" → items 1 to 63, the board from 2026-10-17 on.
43. Wording: "registered" removed where it did not quote the plan or name what the note will register (for
    example "the registered criterion" → "the plan's criterion"; "a registered nuisance factor" → "a
    nuisance factor the note will register"; "the registered K = 99" → "the confirmatory run").
44. Section 3.3, N1: the noise SD no longer reads as a class condition; above needs Holm p <= 0.05 and
    D >= Δ at K = 99, the nuisance terms lower the power, and docs/04 1.2 puts classes 1 to 4 before the cap.
45. Sections 2 (table), 2.2 and 7 item 1: option A is no longer "the plan's decided drive" or "the default";
    A rests on decisions 1, 13, 20, B on decision 58 (the standing decision) at decision 62's point, and the
    records' three-way question is stated as open.
46. Section 2 title and 2.2 reason 3: "before task data" cited to docs/04 1.11 (D1) with 1.3.
47. Section 2.2: the "drive model" sentence attributed to the sub-threshold pilot record and the twelve-room
    read, not to both pilot records.
48. Section 3.2, B: the 0.008 gap is the record's unrounded reading; the printed medians give 0.007.
49. Section 3.4: N5 and N1 at or just below the intercept on their reached sets, well below it on all columns.
50. Opening paragraph: the connectome's margin over N5 and N1 is a few hundredths in nominal and T4.1 only.
51. Section 3.1: pilot B's starts as five launches, the last in four attempts.
52. Section 3 table (leak row) and section 5: the leak (b) flip cited to wp3-d2-stats-k5-ego.md item 6 with
    its subject N5-bc57d5; the record added to Sources.
53. Section 2.1: the giant fibre near 197 and 199 Hz (connectome, N3c).
