# WP3: the T4 degradation table on the twin and in the open-loop cache (sprint 9, task 1)

Status: machinery and a smoke on the pilot batch, 2026-10-10; review fixes the same night (below). **No result, no registered value**: docs/04
1.7 registers the conditions, not their parameters, so every number below is a stand-in [design]. The
sprint-wide stand-ins of the board apply (Poisson background 2 Hz at 0.06875 mV, g_fe target 30 Hz,
ties_fixed, no synapse threshold, histamine excitatory, s = 1, units off, N3c as the type-level rung,
Shiu's signs, teacher at 1,024 samples with the 0.9 bar, g_hat zeroed where its out-of-fold R² <= 0,
HM-c coupling-preserving saturation, all-visible body masks, zero arm pose, the placeholder field set,
walking speeds 0.8 to 1.5 m/s, 64 samples per pixel at 16 environments per batch, GPU engine step with
rate-level parity, the 16-room batch 20261009T083448Z with its T4.7 and ego renders as pilot material).
Authorities: docs/04 1.7 (the table), 1.9 item 7 (pipeline check, ego correction), E5, E6-A, E6-C;
docs/05 2.3, 2.8, 3; docs/06 2.1, 4.4; docs/decisions/wp2-twin-gate.md (the injection module).

## What exists

| Path | What |
|---|---|
| `flybrain/interfaces/degradations.py` (new) | `REGISTRY`: one `Degradation` per condition id (definition, docs/04 "used in", seen or held out, stages, where it applies, lost cameras, the function, stand-in parameters, status); the functions `frame_loss`, `flicker`, `latency`, `scan_loss`, `lidar_off`, `lost_sampler`; `rng(id, seed, room_seed, people_seed)`; `table()` |
| `flybrain/openloop/conditions.py` (new) | the cache side: `stream_of` (which cached visual stream a condition reads), `build` (caches it through `cache.build`), `currents` and `scans` (read-time conditions) |
| `flybrain/openloop/cache.py` | additive: `build(..., sampler=None, degrade=None)` (a W for several lost cameras; a function on the sampled columns before adaptation, recorded under `sources.degradation`); `adapt` leaves an all-grey frame alone. Existing caches keep their sources and are reused |
| `flybrain/openloop/t4_run.py` (new) | the run: caches every configured condition of every set, checks the pairing by seeds, per-stream and read-time summaries, the table, one figure per condition class, MLflow E3-pilot (and WP2-twin for the render figures) |
| `flybrain/openloop/figures.py` | additive: `column_maps`, `traces`, `frames` (nominal beside degraded) |
| `experiments/E3_openloop/conditions.yaml` (new) | the run's config |
| `sim/randomisation/conditions.py` | `T4.7-bright-cool` added beside `T4.7-dim-warm` |
| `sim/randomisation/render_t4.sh` (new) | the GPU chain: two new renders of the 16 rooms and three ego re-renders, each logged with `sim/tasks/log_batch.py` |
| `sim/tasks/t1_batch.py` | `--condition` accepts only the registered render ids (`choices`) |
| `flybrain/frontend/eye_sampler/sampler.py` | **outside the task's area, two lines**: `assignment` with a single remaining camera gives it every column (it indexed a second-nearest boresight and raised); needed for T4.3; no existing W changes |
| `tests/unit/test_degradations.py` (new) | 10 tests: registry against the docs/04 ids and the renderer's conditions, pairing of patterns by seeds, hold, flicker gain on covered columns only (the grey fill stays grey), latency and scans, the all-lost sampler, `stream_of`, `adapt` without covered columns, `cache.build` with a degradation, one remaining camera |

## The table

Stages: `sampler` (lost cameras select their W, never a mask on nominal columns, docs/05 2.8), `columns`
(sampled luminance before adaptation and the front end), `currents` (cached I_k / g_fe), `scans` (what the
range encoders read, never L0), `render`, `scene`. "Both" means the same function serves the twin's closed
loop (L1 is shared) and the open-loop cache; "twin" means only the renderer can produce it, and the cache
holds its render as the nominal stream of that render.

| ID | Definition (docs/04 1.7) | Implementation | Stage | Applies | Seen | Stand-in parameters | Pilot batch (16 rooms; median current change, see below) | Figure |
|---|---|---|---|---|---|---|---|---|
| nominal | no degradation | `m.sampler()` | none | both | yes | none | 32 streams (16 nominal, 16 ego) | all |
| T4.S-lost-C02, -C03, -C04 | rear, left or right camera lost for the episode (T4.S) | `lost_sampler` = the map's W for that camera | sampler | both | yes | p = 0.2 per episode, one of the three uniform (`injection.lost_camera`) | 16 each; covered 1,322, 1,269, 1,269 of 1,442; change 0.033, 0.29, 0.45 | camera_loss |
| T4.S-frames | transient frame loss up to 200 ms, last frame set held | `frame_loss` (`injection.frame_loss` + `hold`) on sampled columns, front end re-run | columns | both | yes | Poisson 0.1 events/s, 1 to 10 frames each | 16; change 0.018 (0 to 0.058) | column_conditions |
| T4.S-flicker | 50 Hz mains flicker | `flicker`: covered columns times 1 + a cos(2 pi f t + phi) before adaptation; uncovered columns keep the fixed grey (docs/05 2.8); stream directory `T4.S-flicker.2` | columns | both | yes | a = 0.05, f uniform 0 to 1 Hz (beat of the 100 Hz ripple with the frame clock), phi uniform, per episode | 16; change 0.38 (0.23 to 0.65) | column_conditions |
| T4.S-latency | latency jitter | `latency`: currents delayed by the drawn latency in whole frames, grey before frame 0 (`injection`) | currents | both (closed loop: `CommandDelay`) | yes | L_cap 10 to 35, L_sync 0 to 21, L_ros 0 to 10 ms, uniform, once per episode | 16 at read time; change 0.17 | latency |
| T4.S-scans | transient scan loss (scan dropout) | `scan_loss`: the frame-loss rule on the scan pair, last scan held | scans | both | yes | as T4.S-frames | 16 at read time; 0.2 to 1.2% of steps changed | range |
| T4.1 | front camera lost | the map's W without C01 | sampler | both | no (H1) | none | 32 (nominal and ego); covered 1,294; horizon wedge +0 deg at 0.5 deg probes (docs/04: about 4 deg); change 0.33 (ego 0.39) | camera_loss |
| T4.2 | front and left lost | W built without C01, C03 | sampler | both | no (H1) | none | 32; covered 812; wedge +90.5 deg (docs/04: about 94); change 0.68 (ego 0.68) | camera_loss |
| T4.3 | three lost, rear kept | W built without C01, C03, C04 | sampler | both | no (H1) | none | 32; covered 328; wedge +181 deg (docs/04: about 184); change 0.83 (ego 0.82) | camera_loss |
| T4.4 | all cameras lost | every column grey (all W empty); the pipeline check's input | sampler | both | no (H2 range-only, pipeline check, E6-C, E10) | none | 16; covered 0; change 0.999 (currents at the grey steady state) | camera_loss |
| T4.5 | both lidars removed from L1 | `lidar_off`: no return reaches the range encoders; L0 untouched; cameras nominal | scans | both | no (E6-C) | none | 16 at read time; finite returns 0 | range |
| T4.6 | sonar only | T4.4's visual stream plus `lidar_off`; sonar kept. Reading: "sonar only" = T4.4 plus T4.5, so the sonars are the only sensor left (an interpretation of docs/04's wording) | sampler, scans | both | no (E6-C) | none | 16 at read time | range |
| T4.7-dim-warm | out-of-distribution lighting | render condition (dome 200; spheres 1,000 to 2,000; 2,000 to 2,700 K; radius 0.02 m, hard shadows) | render | twin | no (H1) | the render values | 32 (16 lit, 16 lit ego); mean grey C01 121 against 174; change 0.27 (ego 0.36) | lighting |
| T4.7-bright-cool | out-of-distribution lighting | render condition (dome 1,200; spheres 15,000 to 30,000; 8,000 to 10,000 K; radius 0.02 m) | render | twin | no (H1) | the render values | 32; mean grey C01 186; change 0.08 (ego 0.09) | lighting |
| T4.8-heldout-textures | out-of-distribution textures | render condition: the held-out texture set (bold checker, diagonal, blotch), nominal lighting | render | twin | no (H1) | the texture spec, `data/derived/twin_textures/815274d995c122ea/` | 32; change 1.18 (ego 1.61) | textures |
| T4.9 | glass partitions | **not built** | scene | twin | no (E6-C) | none | none | none |

The current change of a stream is ||I - I_nominal|| / ||I_nominal - I_grey|| over frames and VPNs (I =
I_k / g_fe), against the nominal stream of the same seeds and render kind (scene or ego); medians over the
16 episodes (ranges in `streams.yaml`). It is a size measure for the smoke, not a gate. The horizon wedge
is the azimuth whose nearest column (either eye, within 5 deg) is grey, minus the nominal 70 deg (rear
blind wedge and the eye map's margins), at 0.5 deg probes.

## Renders (GPU 0, detached `twin-t4`)

`sim/randomisation/render_t4.sh` under `polite_run -c 6 -m 48G -g 0 -t twin-t4`, 23:28 to 00:37 (GPU 0 had
21 GB free at the start; the card's other user was active). Seed 100, 16 environments, 64 spp, 30 s,
environment i in slot i as in 20261009T083448Z (texture-matched, wp2-render-parity.md). Every batch exit 0,
every environment's checks pass, GPU growth 8.3 GB (cap 12 GB). Log `$FLYBRAIN_DATA/logs/twin-t4.log`.

| Run | What | Loop wall | Disk | MLflow WP2-twin |
|---|---|---|---|---|
| 20261009T212840Z | T4.7-bright-cool, 16 rooms | 1,306 s | 6.0 GB | cee18332b32f46ffbc5bf06c82ae4e30 |
| 20261009T215242Z | T4.8-heldout-textures, 16 rooms | 605 s | 6.7 GB | d6429494836c44b29c65fb4cbd8b559c |
| 20261009T220502Z | ego of T4.7-dim-warm 20261009T125456Z | 514 s | 4.9 GB | 38784c0773ef445b9d458ca4e78d11dc |
| 20261009T221600Z | ego of T4.7-bright-cool | 513 s | 5.5 GB | 16bd3c54d2a04a45b91c1bafe7ae2cd5 |
| 20261009T222653Z | ego of T4.8-heldout-textures | 507 s | 6.4 GB | b941090ddc43473ea1332b10518605c5 |

Every episode pairs with its nominal episode by room and people seeds (`blocks.partner`, checked by the
run below for all 128 episodes). The ego renders of the lit conditions exist because docs/04 1.9 item 7c
scores I_ego "under the same degradation"; camera-loss and column conditions reach the ego streams through
the cache. T4.7-bright-cool came out only slightly brighter than nominal (mean grey of C01 186 against
174, no saturated pixels in every 50th frame of e00 and e05), so its shift is mainly colour temperature and hard
shadows.

## Cache on the pilot batch

`python -m flybrain.openloop.t4_run --config experiments/E3_openloop/conditions.yaml` under
`polite_run -c 6 -m 48G` (CPU flyvis), detached:

| Run | Sets | Streams | Wall | Outputs | MLflow |
|---|---|---|---|---|---|
| e3-t4-conditions-8847925508ab54e5 (**the record**, review pass) | as 3f42dd5faca50c5e; the 16 T4.S-flicker streams rebuilt with the gain on covered columns only (`T4.S-flicker.2`), every other stream reused | 320 (16 new) + 64 read-time rows | 01:44 to 01:55 (cache 501 s) | `data/derived/t4_conditions/8847925508ab54e5/` (as below; the manifest also records the SHA-256 of every lost-camera W, `lost_camera_W_sha256`) | E3-pilot 48eff50426c74d7f843c42be66687e73 (W hashes also as tags `W_sha256.<id>`); WP2-twin 6f40ad555a074cc2bd9d27c870591ae5 |
| e3-t4-conditions-3f42dd5faca50c5e (superseded by the review pass, left in place) | nominal batch (10 conditions), its ego (4), T4.7-dim-warm and its ego, T4.7-bright-cool and its ego, T4.8 and its ego | 320 cached (240 new across both runs) + 64 read-time rows | 00:57 to 01:30 (cache 1,810 s; reused the first run's) | `data/derived/t4_conditions/3f42dd5faca50c5e/` (table.yaml, streams.yaml, read_time.yaml, results.yaml, run_card.yaml, manifest.yaml with the 128 episodes' file hashes, the registry, git 4fc44f3 dirty) | E3-pilot e7c57e3291104926a9d3f52592e71f58; WP2-twin d3666f01d88c488c9b3f63cd2eaf6665 (render figures, table) |
| e3-t4-conditions-95f64bc03f82c478 (superseded, left in place) | the same without the five new renders, started while they rendered | 240 | 23:52 to 00:57 | `data/derived/t4_conditions/95f64bc03f82c478/` | E3-pilot 50dca52403d0435d9358a22fce9c3a26; WP2-twin a0cfb291344c4622ae08741dacdca4f8 |

Caches under `data/derived/frontend_cache/68d9cf1e77830221/<episode>/<condition>/` (ego renders of the
nominal batch under `frontend_cache/20261009T131417Z/`, the pilot's rule); each about 0.31 GB, the cache
now 98 GB. Multi-camera W: `data/derived/eye_sampler/d9d3d16033406e27/` (C01 + C03) and
`f0abee7022d6088a/` (C01 + C03 + C04). Figures (light and dark, png and svg):
`data/figures/E3_pilot/e3-t4-conditions-8847925508ab54e5/{camera_loss,column_conditions,latency,range,lighting,textures}`
(the record; `e3-t4-conditions-3f42dd5faca50c5e/` holds the first version, with the grey fill
flickering).

What the run shows: every condition except T4.9 is produced on the twin batch or its cache; the camera-loss
wedges at the horizon match docs/04's geometry (+90.5 and +181 deg against about 94 and 184; T4.1's 4 deg
wedge is below the 5 deg probe rule); T4.4 leaves the currents at the grey steady state (the pipeline
check's input); held-out textures change the currents more than any camera loss (1.18), the bright
lighting stand-in least (0.08); the flicker stand-in (0.38, from 0.42 before the review fix) still moves
the currents more than losing the front camera (0.33).

**Review fix (2026-10-10).** `flicker` multiplied every sampled column by the gain, including the 120 of
1,442 columns the sampler fills with grey (no direction or no camera); `cache.adapt` rescales only the
covered columns, so the grey fill flickered between 0.475 and 0.525 in nearly every frame of the first
T4.S-flicker caches. docs/05 2.8 keeps uncovered columns at the fixed grey. The column functions now take
the sampler's `covered` mask (`(cols, covered, rng, period_s)`) and `flicker` applies the gain to covered
columns only (checked on e00: all 120 uncovered columns at 0.5 in every frame). The stand-in parameters
gain `"columns": "covered"`, so the table and its hash change. The rebuilt streams live under
`<episode>/T4.S-flicker.2/` (`conditions.STREAM_DIR`); the 16 first-version directories
`data/derived/frontend_cache/68d9cf1e77830221/<episode>/T4.S-flicker/` are stale and left in place
(about 5 GB). Median current change 0.38 (0.23 to 0.65), from 0.42 (0.25 to 0.71).

## Deviations and notes

- `degradations.py` sits in `flybrain/interfaces/` beside `injection.py` (docs/06 2.1 puts dropout
  augmentation under `sim/randomisation`; `flybrain` must not import `sim`, and the open-loop cache needs
  it). The render conditions live in `sim/randomisation/conditions.py` under the same ids; a unit test
  keeps the two lists equal.
- The two-line fix in `flybrain/frontend/eye_sampler/sampler.py` is outside the task's area.
- Multi-camera W are built from the map's cameras, body masks, directions and kernel and checked against
  the map's calibration and direction hashes; rebuilding the single-camera W for C01 this way gives the
  map's W bit for bit (SHA-256 equal). They are cached by `cached_sampler` under
  `data/derived/eye_sampler/<key>/` (W.json carries the input hashes), not inside the frozen map.
- The VPN current operator still reads pooled type means per eye (the `column_assignment` placeholder,
  warned at every load), so a lost camera changes currents only through those means; the current changes
  below understate what a retinotopic interface would show.
- T4.S patterns are drawn per episode from (condition, seed, room seed, people seed), so an ego re-render
  is degraded exactly as its nominal episode (docs/04 1.9 item 7c, "under the same degradation").

## Not done

- T4.9 (glass): a Paper C scene class; the twin's ray casters would see glass as a wall, and RTX lidar and
  acoustic behaviour on glass are [verify] in docs/04. Registered with status "not built".
- The other T4.S training randomisations of docs/04 1.7 (lighting and texture within training ranges are
  the nominal renders; IMU bias, wheel slip, steering-rate limits) act in the simulated drive and odometry
  of closed loop, which open-loop replay does not use; they wait for closed loop (sprint 10).
- Nothing consumes the conditions yet: the pilot (`scripts/run_openloop_pilot.py`, outside this area) still
  names its own conditions; switching its `front_end` to `conditions.build` reuses every cache built here.
  The range encoders (sprint 9 task 2) read `conditions.scans`.
- Run cards carry no per-condition `degradation` identity (one run covers all conditions).
- The multi-camera W (T4.2, T4.3) are built at run time and cached under `data/derived/eye_sampler/`,
  outside the frozen input map (docs/05 1.4, docs/04 1.3 put W in the hashed map, checked at run start).
  Until the next map version carries them, their SHA-256 is recorded in the t4_run manifest and as
  MLflow tags.

## Open for the PI

1. Every T4 parameter: the T4.7 and T4.8 ranges (the bright stand-in is weak: mean grey 186 against 174),
   the flicker amplitude and beat (as set, flicker moves the currents more than T4.1), the frame-loss rate
   (0.1 events/s), the T4.S camera-loss reading (0.2 per episode, one of three).
2. Whether T4.S flicker belongs in the column stage (before adaptation, as here) or in the renderer.
3. T4.9: build a glass scene class for E6-C (needs the [verify] on RTX lidar and acoustics) or leave it to
   the real arm.
4. Storage: each condition stream costs about 0.31 GB per 30 s episode (flyvis activity is 90% of it);
   whether degraded conditions keep the activity array or only columns and currents.
5. The flicker beat is twin-specific: a 100 Hz ripple at the twin's 50 Hz frame clock aliases to a slow
   beat, while at the robot's 60 fps it aliases to 40 or 20 Hz. The beat should follow from the frame
   period rather than a uniform 0 to 1 Hz draw (review note; not changed here).
6. T4.6 read as T4.4 plus lidar off (the sonars the only sensor): confirm the reading.
7. Whether the lost-camera W (and the RE2 set and REr pools, wp3-range-encoders.md) enter the next
   input-map version now, so that a mismatching run does not start.

