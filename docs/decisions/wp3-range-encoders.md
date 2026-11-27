# WP3 record: range encoders RE0, RE1, RE2, the REr families and the H2 floor per injection set

Status: recorded 2026-10-09 (sprint 9, task 2); review fixes 2026-10-10. Authorities: docs/05 section 3 (RE0, RE1, RE2, REr),
1.4 (encoder target sets in the input map; deterministic encoders), 2.8 (scan degradations act at the
encoders); docs/04 E2 (floor per injection set), E6-A and E6-C (RE1 as H2's positive control, the
entry rule, REr with 99 draws open loop). Everything below runs under the sprint's stand-ins for the
PI's open decisions (s = 1, ties_fixed, no synapse threshold, histamine excitatory, N3c as the type-level
rung, the 16-room batch 20261009T083448Z as the pilot material) plus the encoder stand-ins listed under
"Design choices". Not a result.

## What exists

| Path | Content |
|---|---|
| `flybrain/interfaces/range_encoders.py` | `clusters`, `Track` and `step` (constant-velocity Kalman tracking), `objects` (per step d, phi, r, d_dot), `looming`, `coverage`, `re1`, `re2`, `re0`, `drive` (signals to the (T, n) input of an injection set), `onto` (RE1 currents added to cached VPN currents) |
| `scripts/run_e6_encoders.py` | the E6-encoders run (moved out of the interface module in the review pass; `polite_run ... python -I scripts/run_e6_encoders.py`) |
| `flybrain/interfaces/injection_sets.py` | `re1_targets`, `re2_targets`, `sha256` (set hash), `graph_features`, `matched_draw`, `family` (seeded REr draws), `draw_hashes`, `set_effective_weight` and `shares` (the floor code with an injection set in place of the VPN rows) |
| `tests/unit/test_range_encoders.py` | 8 tests (the eighth: invalid columns never count in a_j): a plate approaching at l/|v| = 0.5 s gives theta = 2 atan((l/v) / ttc) and theta_dot = 2 (l/v) / (ttc^2 + (l/v)^2) within 3% and 6% after the filter converges, d_dot within 0.03 m/s, and the RE1 currents equal coverage times G or [theta_dot]_+ times the gains; receding, far and small objects give no looming; RE2 rates from clearance; RE0 is the identity through `onto`; target tables; the random family matches DN-distance class and out-degree decile, draws are unique, from the pool, reproducible and hashed; an infeasible stratum raises |
| `data/derived/range_encoders/d463f43cb07cb3fe/` (schema 0.3, **the record**) | sets (`RE1.parquet`, `RE2.parquet`), `REr_draws.parquet` (99 draws per family, each row with its target), `floor.parquet`, one `<episode>.npz` per room (re1 (1500, 4), re2 (1500, 16), names, n_objects, t), `run_card.yaml`, `manifest.yaml` (sources, stand-ins, set sizes, every set hash, REr distance classes, floor medians, file hashes) |
| `data/figures/E6_encoders/d463f43cb07cb3fe/` | `signals_e00` (scans, sonar echoes and tracked objects at three steps beside the RE1 currents and the RE2 rates), `floor` (changed share per pilot instance and set), light and dark |

MLflow: experiment `E6-encoders`, run 06a2ad0f60124c95ad874af56b66e1c0 (git dirty: the code is not
committed). Wall time 207 s on 6 cores. The set hashes and the REr draw hashes are also in the run
card's config (`set_sha256`): the RE2 set and the REr pools are not in the frozen input map yet (docs/05
1.4; open below).

Review fix (2026-10-10): `coverage` divided by all 721 columns per eye, 48 of which are invalid zero
vectors that no disc contains, so a_j was 6.7% low (a 360 deg disc gave 0.933). It now takes the share
of the valid columns (`directions().valid`, passed to `re1`). RE1 currents rise by the factor 721 / 673
(median ratio 1.071 on e00); RE2, the sets, the draws and the floor are unchanged.

**Interface for the pilot.** `signals` are frame-aligned with the front-end cache (row k from the
scan and sonar sample of step k, as the cache stores frame k after image k). RE1 currents are in the
cache's units (I_k / g_fe), so `onto(currents, op.vpn_ids, drive(re1_signals, RE1), RE1.neuron_id)`
before `held` and the g_fe scaling adds them to the LPLC2 and LC4 inputs; an REr-1 draw goes the same
way (its neurons are VPNs). RE2 and REr-2 give Poisson rates in Hz for afferents that are not VPNs: the
engine needs a per-neuron Poisson input (rate per frame, the episode's shared seed) that it does not
have yet.

## Design choices (where the plan is silent)

1. **Clustering per scanner.** Merging both scanners by bearing from the eye interleaves points that
   parallax places on different surfaces and split every wall into single points (318 objects per
   frame on e00); clustering each scanner along its own ray order with the docs/05 split rule (a miss,
   beyond 5 m, or neighbours more than 0.1 m + 0.02 d apart) gives 23 to 40 per frame. Duplicates seen
   by both scanners count once through the maximum over objects.
2. **An object** is its nearest point to the eye (d, phi) with r = half the chord between its end
   points, at least 0.05 m; a sonar echo is an object on the sonar axis with r = 0.25 m.
3. **Tracking.** Constant-velocity Kalman filter in base_link: acceleration SD 2 m/s^2, measurement SD
   0.03 m, initial velocity SD 1 m/s, assignment by minimum total distance within 0.15 m per frame, a
   track dropped after 3 missed frames, each sonar its own track. With a 0.5 m gate a wall fragment
   whose nearest point jumped took over a track and gave d_dot = -2.7 m/s with nobody near (e00 at
   18.4 s, LC4 current 1,154); 0.15 m (about 4 times the fastest plausible relative speed per frame)
   removes it (e00 maximum 97). New tracks start at zero velocity, so they do not loom.
4. **G and theta_dot_ref** [stand-in; verify: Ache et al. 2019]: G Gaussian with peak 60 deg and SD
   30 deg; theta_dot_ref = 1 rad/s; s = 1 in theta_dot.
5. **Receptive field** [stand-in]: each LPLC2 or LC4 neuron's whole eye (its side), a_j the share of
   that eye's 673 valid columns within theta_j / 2 of (phi_j, 0). The input map's column assignment and
   receptive-field bins are placeholders, so per-neuron fields do not exist (the VPN currents are pooled
   per eye too); every neuron of a type and eye gets the same current.
6. **Gains** [stand-in]: g_theta = 145.7 and g_theta_dot = 1,310.7 (I_k / g_fe), the median
   grey-steady-state current of LPLC2 and of LC4 in the e00 nominal cache, so a fully covering object at
   G's peak adds one grey level. On the batch the RE1 currents reach 44 to 276 (per-episode maxima).
   With a_j over the valid columns a fully covering object now gives a_j = 1 (it gave 0.933).
7. **RE2 distance** [stand-in reading]: d_q is the clearance from the footprint rectangle (half-extents
   from the stream's `outline`) of the lidar points in sector q, or of sonar q's echo point, not the raw
   range: the scanners sit at the corners and the sonars on the bumpers, so raw ranges disagree by up to
   0.4 m for the same obstacle.
8. **RE2 targets.** S0: types `JO-C*` and `JO-E*` (335 neurons, both antennae). Legs: subclass
   `mechanosensory bristle` by entry nerve (ProLN fore, MesoLN mid, MetaLN hind) and root side; the
   subclass includes 74 neurons of class `unknown_sensory` (ProLN 26 left and 38 right, MesoLN 3,
   MetaLN 7), kept (the subclass names the bristles). The `leg bristle` subclass is gustatory and is not used. **S4 is empty**: male-cns v1.0
   annotates no abdominal bristle afferents (its abdominal-nerve afferents are `unknown_sensory`,
   types SNxx). Alternation lidar, sonar in bodyId order within each sector.
9. **REr matching.** Each target neuron is replaced by a pool neuron of the same stratum, drawn without
   replacement, so count and stratum distribution match exactly: DN-pool distance class (1, 2, 3, >= 4,
   unreachable, the N8 classes) and out-degree decile over pool and targets (out-degree to core neurons
   on the original graph). **DNp01 distance is not matched for REr-1**: all 311 LPLC2 and LC4 neurons
   synapse directly onto DNp01, and only 7 eligible VPNs do, so no draw can match it; the draws sit at
   class 2 (306 per draw on average) and 3 (5), and the manifest reports both distributions. REr-1 pool:
   7,126 typed VPNs with a side outside LPLC1, LPLC2, LC4, LC16 and the pursuit set (stand-in: `LC10*`
   and LoVP92); REr-2 pool: 9,765 core neurons of a sensory superclass, class not visual, not a VPN.
   Both exclude the DN pool and the other encoder's targets. A drawn REr-1 neuron gets its target's
   channel through its own eye; a drawn REr-2 neuron its target's sector and sensor. Seeds: one
   generator per (seed 0, family, draw).
10. **Floor per injection set.** `set_effective_weight` reuses `flybrain.ladder.floor.effective_weight`
    with the set's neurons in place of the VPN rows (one computation over the union of all sets per
    instance); the changed share is the L1 distance over the connectome's total on the set's rows.

## Outcome

Set sizes: RE1 311 (LPLC2 94 L, 91 R; LC4 71 L, 55 R). RE2 2,074: S0 335, S1 150, S2 322, S3 360,
S4 0, S5 398, S6 371, S7 138 (half lidar, half sonar; odd sets one more lidar). Set hashes: RE1
`e71c7330d56bf09b...`, RE2 `7ff06ba59ff9e220...`; 99 distinct draw hashes per family (manifest).

Changed share of the (set x DN) effective weight (median over instances; REr: median over draws):

| Rung (instances) | RE1 | RE2 | REr-1 | REr-2 |
|---|---|---|---|---|
| N1 (2) | 1.78 | 1.43 | 1.81 | 1.62 |
| N3c (2) | 0.79 | 0.93 | 0.83 | 1.03 |
| N4s (3) | 2.46 | 1.36 | 1.61 | 1.62 |

Every instance and every draw clears the 30% floor (minimum over REr draws 0.77, N3c REr-1); the
connectome scores 0 on every set. The shares exceed 1 because the L1 distance counts weight removed
and weight added. N3s, the rung the docs/04 per-set rule names for H2's equivalence test, was not in
this task's list; its pilot instances exist and run through the same code.

Encoders on the 16 rooms: 23.5 to 39.7 tracked objects per frame; per-episode RE1 maxima 44 to 276;
RE2 rates span 0 to 200 Hz in every sector with targets.

Stale directories (left in place, not deleted): `data/derived/range_encoders/17739e456a60dfab/`, the
first run (schema 0.1): it stored the signal names as object arrays (they need pickle to load) and
used the 0.5 m gate; `data/derived/range_encoders/8744f094359ab8d9/` (schema 0.2, MLflow
7553554206db4d50b70c0dac7ec863f6, figures `data/figures/E6_encoders/8744f094359ab8d9/`): a_j over all 721
columns (RE1 maxima 41 to 257).

## Open for the PI

1. REr-1 cannot match DNp01 distance (above): drop the criterion for RE1, or match on DNp01 distance
   and give up the DN-pool class or the out-degree decile (7 candidates for 311 targets either way).
2. S4 has no annotated abdominal bristle afferents in male-cns v1.0: leave S4 silent, or name a
   substitute set before E6-A.
3. G (peak, width), theta_dot_ref and the gains g_theta, g_theta_dot (stand-ins above); the gains are
   among the shared encoder gains set before task data (docs/05 1.4).
4. Per-neuron receptive fields for RE1 wait for the column assignment and receptive-field bins.
5. RE2 distance as clearance from the footprint (reading above) or the raw sensor range.
6. The pursuit set's members (stand-in `LC10*`, LoVP92).
7. Whether `mechanosensory bristle` afferents of class `unknown_sensory` belong in the leg sets.
8. Whether the RE2 target set and the REr pools (and draws) enter the next input-map version now
   (docs/05 1.4 puts encoder target sets in the hashed map, checked at run start; the RE2 set comes from
   the raw annotation table, the REr pools from `load_source('ties_fixed')`). Until then their hashes
   live only in this run's manifest and run card.
