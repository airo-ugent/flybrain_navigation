# WP2: the twin at campaign scale (2026-10-09)

Status: batched T1 episodes, domain randomisation for T4.7 and T4.8, the ego-motion-only re-render
(docs/04 section 1.9 item 7c); docs/06 issue 21 in part. **No gate, no registered value.** Builds on
wp2-twin-scene-first.md and wp2-twin-people.md (same twin, eyes, ray casters; Isaac Sim 6.1.0 with Isaac
Lab 3.0.0-EA, GPU 0, headless). Stand-ins for open PI decisions in force: placeholder field set,
all-visible body masks (shell hidden), zero arm pose, HM-c coupling-preserving saturation, kappa_c 0.25 m,
walking speeds 0.8 to 1.5 m/s, 64 samples per pixel; every room and condition value below is [design].

## What exists

| Path | Runs in | What |
|---|---|---|
| `sim/scenes/variants.py` | both | per-environment rooms from seeds: layout family (4), clutter, people, start, v_x jitter, appearance; `spawn` (Isaac) |
| `sim/randomisation/conditions.py` | both | conditions `nominal`, `T4.7-dim-warm`, `T4.8-heldout-textures`: dome, sphere-light intensity, colour temperature, light radius, texture set |
| `sim/randomisation/textures.py` | both | 7 procedural textures (4 training, 3 held out), written once to `data/derived/twin_textures/815274d995c122ea/` with a manifest |
| `sim/tasks/gpu_base.py` | both | the kinematic swerve base batched in torch (IK with flip, least-squares FK, integration, root pose and velocity) |
| `sim/tasks/t1_batch.py` | Isaac Lab | N environments in one InteractiveScene, recording, `--ego` re-render, `--dry` measurement; exit 0 pass, 1 check failed, 2 exception, 3 preflight refused |
| `sim/tasks/log_batch.py` | project | run card and MLflow (WP2-twin), rooms figure (light and dark), `--movie` 4-environment tile movie |
| `sim/tests/test_twin_batch.py` | project | 22 tests (torch base equals the numpy swerve to 1e-12, ideal path equals the script, seeds determine rooms, every layout holds the drive at both jitter extremes with 0.3 m, clutter and people clearances, conditions change only what they name, texture sets, the 2D model scan, route progress) |

Small changes elsewhere in the area: `commands.ideal_path`; `route.path(waypoints)`; `safety.obstacles(walls,
clutter)`; `people.people_cfgs(people)` and `people.targets(n)`; `range.model_scan` (2D ray cast for checks);
`fisheye.camera_cfg(..., spp)` and `update_latest_camera_pose=True` (see "What went wrong", item 2). The
single-environment episode `t1_episode.py` keeps its behaviour but was not re-run after these changes.

## Design

- **Rooms.** Layouts: `box-10x6`, `box-11x7`, `corridor-10x4.5`, `stub-10x7` (a 2 m partition from the north
  wall), walls 2.6 m, open at the top. Start 1 m from the west wall at y = -0.4 m. Clutter 6 to 12
  (boxes 0.3 to 1.0 m a side, cylinders r 0.12 to 0.3 m, 0.5 to 1.3 m tall, random colours), kept 0.35 m
  from the robot's ideal swept path as circumscribed circles and 0.3 m from each other. People 2 to 4
  (fewer when 1,000 tries fail: one environment of 16 got 1), straight back-and-forth paths across or along
  the room, 0.8 to 1.5 m/s, dwell 1 to 5 s, >= 0.25 m from the bumper outline on the ideal path every 0.1 s,
  0.7 m between axes, 0.35 m from walls and clutter. The drive is the sprint 6 scripted HM-c sequence (first
  30 s) with v_x scaled by a jitter in 0.8 to 1.2; the route is the ideal path every 0.5 s, so the carrot
  runs along the drive. Docs/04's T1 distribution (10 to 30 obstacles, up to six people, 10 to 25 m routes)
  is not met by these rooms; it is not registered yet.
- **Seeds.** Environment i: room seed `--seed + i` (streams [seed, 0] jitter and clutter, [seed, 1]
  appearance), people seed `--seed + 10000 + i` (stream [seed, 2]). The same room seed under another
  condition gives the same room, people and textures (tested; the paired T4.7 run below shows identical
  clearances and L0 counts).
- **Conditions.** One dome light per batch (a batch holds one condition; checked) plus two sphere lights
  per room 0.3 m below the wall tops, so no room lights another directly. nominal: dome 800, spheres
  3,000 to 10,000, 3,500 to 6,500 K, radius 0.3 m, training textures. T4.7-dim-warm: dome 200, spheres
  1,000 to 2,000, 2,000 to 2,700 K, radius 0.02 m (hard shadows). T4.8-heldout-textures: nominal lighting,
  held-out textures (bold checker, diagonal, blotch; not run yet). Floor and walls are OmniPBR with the
  texture projected in world space (walls therefore show the pattern along one axis), a per-channel tint
  0.75 to 1.0 and 0.5 to 1.5 repeats per metre. The condition id is in each episode's streams and manifest.
- **Equal target counts.** Isaac Lab's multi-mesh ray caster splits static target matches evenly across
  environments, so every room has 5 wall slots and 12 clutter slots; unused slots (and all clutter under
  `--ego`) are invisible 20 m below the floor. People: 4 tracked capsule slots, unused ones parked the same way.
- **GPU base.** Per 5 ms physics step the forward kinematics, integration and root writes run for all
  environments in torch (float64 pose, float32 writes); the host reads once per 20 ms control step
  (images, scans, sonars, pose, joints) and writes people poses once per control step. Command delay 0.
  L0, carrot and clearances are computed after the loop from the recorded streams with the sprint 6
  rules; an episode would end at its first contact (none happened).
- **Ego-motion re-render.** `--ego DIR ...` redraws each source's room from the seeds in its manifest
  (checked equal to the recorded room), parks all clutter and people, and per control step writes the
  logged base pose and steer angles, steps once with rendering and records the same cameras, scans and
  sonars. Output `<source>-ego/` with the manifest pointing at the source episode and its file hashes.
- **Format.** One directory per environment-episode, `data/derived/twin_batches/<run>/<run>-e<ii>/`:
  `cam_C01..C04.npz`, `streams.npz` with every stream name of 20261008T180823Z plus `env_id`,
  `condition`, `room_seed`, `people_seed`, `manifest.yaml` (sources with git SHA and dirty flag, the
  input map, URDF hash, textures id; parameters; the room; file SHA-256; no module bytes), `result.json`
  (that environment's checks). The batch directory holds `batch.yaml` and `result.json`.

## Runs (GPU 0, `polite_run -c 8 -m 48G -g 0`; the card's other user idle during all runs)

| Run | What | Exit | Notes |
|---|---|---|---|
| 20261009T083448Z | 16 environments x 30 s, nominal, seed 100 | 0, all checks pass | detached `twin-batch`, loop 601 s, total 711 s; 6.3 GB on disk; MLflow 5f490f16516740ac9dff1bea6148d862 |
| 20261009T084719Z | 4 environments x 30 s, T4.7-dim-warm, seed 100 (rooms of e00 to e03 above) | 0 | loop 263 s; 1.3 GB on disk; MLflow a49ddcc673a64b5686e8124107773b4d |
| 20261009T085231Z | ego-motion re-render of 20261009T083448Z-e00 and -e01 | 0 | loop 129 s; 636 MB on disk; MLflow 0bcce44ed4b74ab8993f07a43ea92e67 |
| 20261009T085938Z, 090110Z, 090149Z, 090232Z | `--dry` throughput: 32 x 64 spp, 16 x 16 spp, 32 x 16 spp, 64 x 16 spp | 0 | MLflow 1cbbac4f..., dd7dd14e..., c1807482..., fef0ec21... |

Figure `data/figures/wp2-twin/<run>/rooms{,.dark}.{png,svg}` for the three recorded runs; movie
`data/animations/WP2-twin/20261009T083448Z/tiles.mp4` (environments e00 to e03, four eyes each, 30 s at
25 frames/s, real time).

| Check or metric (16-environment batch) | Value |
|---|---|
| base pose read back against the written pose | 4.4e-5 (m or rad; float32 world positions up to 50 m) |
| each camera's optical origin against base pose + offset (steps 1 and 100) | 9.4e-7 m |
| lidar against the 2D scene model (walls, clutter, people), every 1 s | >= 0.99 of rays within 1 cm in every environment |
| contact, length | none; 1,500 steps in every environment |
| clearance minimum, static / people | 0.508 to 0.636 m / 0.239 to 0.607 m (the drawing checks 0.25 m on the ideal path at 0.1 s samples only; a person at 1.5 m/s moves 0.15 m between samples, so a minimum below 0.25 m at the 20 ms step is expected from the sampling, not from path error) |
| protective-field events (placeholder field) | 422 to 929 of 1,500 steps |
| twist tracking, median (p95) | v_x 5.6e-7 (4.7e-5), v_y 2.6e-8 (1.9e-4), omega 1.3e-7 (6.0e-4) |
| first C01 frames, smallest pairwise difference | 16.1 grey levels |
| mean grey | nominal 163.8 to 177.7; T4.7 on the same four rooms 116.9 to 122.5 (0.70 of nominal) |
| frame-to-frame change in the stand segment (0.2 to 1 s) | 13.8 to 15.9 grey levels (16 environments, people walking in some views); 7.1 to 7.7 (T4.7, 4 environments); 7.3 (ego re-render, 2 environments, no people) |
| ego re-render | rooms redrawn equal; pose 9.5e-7; lidar against walls only >= 0.99 within 1 cm; frames differ from the source by 14.0 and 15.6 grey levels |

## Throughput against A2 (2,000 environment control steps per second, docs/04 section 3)

| Environments | spp | Control steps/s | Environment steps/s | Of A2 | Camera frames/s | Render share | GPU growth |
|---|---|---|---|---|---|---|---|
| 2 (ego) | 64 | 11.6 | 23.3 | 0.012 | 93 | 0.78 | 6.8 GB |
| 4 | 64 | 5.70 | 22.8 | 0.011 | 91 | 0.60 | 6.7 GB |
| 16 | 64 | 2.49 | 39.9 | 0.020 | 160 | 0.82 | 8.3 GB |
| 32 | 64 | 1.30 | 41.5 | 0.021 | 166 | 0.89 | 10.6 GB |
| 16 | 16 | 5.43 | 86.8 | 0.043 | 347 | 0.61 | 6.8 GB |
| 32 | 16 | 3.61 | 115.5 | 0.058 | 462 | 0.72 | 8.3 GB |
| 64 | 16 | 2.15 | 137.5 | 0.069 | 550 | 0.76 | 9.9 GB |

64 environments at 64 spp were not run: extrapolated about 13 GB, over this task's 12 GB cap. The
path-traced eyes set the rate: the rest of the loop (physics steps including the render-flag step,
GPU base, people writes, ray casts) takes 0.07 to 0.08 s per control step whatever N (4.0 s for 50 steps
at 64 environments, about 800 environment steps/s if nothing else were read). At 64 spp the renderer is saturated at about 40 environment steps/s (165 frames of 240 x 150 per
second) from 16 environments on; the spike's 26 frames/s for 256 tiles (6,664 tiles/s) used the default
sample count. **A2 is missed by a factor of 50 at 64 spp and 15 at 16 spp.** At 64 spp one simulated
hour per environment costs 0.025 GPU-h per A2, here about 1.25 GPU-h; the ledger rows that use A2 grow
accordingly unless the render setting changes (fewer samples with denoising, raster rendering, or eyes
rendered at the sampler's needs only).

## What went wrong on the way

1. **Closed rooms were noisy.** The first design (ceiling, two sphere lights per room) gave 11 to 14
   grey levels of frame-to-frame change at 64 spp on 3 environments; the open top with a shared dome
   gave 7 to 10. A distant sun on top made it worse (10 to 12); untextured walls 6 to 8.6. The kept
   design is the open top with dome and sphere lights. The 16-environment batch then showed 14 to 16 on
   the same stand segment, against 7.3 for the same two rooms re-rendered alone without people: whether
   the per-tile noise grows with the number of environments, or the walking people account for it, is
   not separated [verify]. Sprint 6's single open room measured 4.8 to 5.6.
2. **Camera pose data were stale.** Isaac Lab 3.0 cameras report `data.pos_w` of their initialisation
   unless `update_latest_camera_pose=True`; the rendered images follow the body either way. The first
   batch smoke failed `camera_follows_base_link` by 4.0 m (the start offset). The sprint 5 and 6 check
   passed only because the robot was initialised at its start pose and moved little by step 1; it is
   now set in `fisheye.camera_cfg` and checked at steps 1 and 100.
3. **Uneven ray-cast targets.** The stub layout's fifth wall made 69 wall records for 16 environments,
   which the multi-mesh ray caster refuses; fixed with wall slots.
4. The first 16-environment batch (closed rooms) was stopped after 4 minutes for the noise redesign;
   its directory and the smoke runs were deleted.

## [verify]

- Per-tile render noise against the number of environments (item 1); the spp decision stands open.
- World-space texture projection on walls (pattern along one axis); whether textures should carry UVs.
- The 2D model check covers the scan plane only; sonar rays are not checked against a model.
- All earlier [verify] items stand (body masks and shell, steer-axis transposition, sonar,
  footprint offset, field set).

## Open for the PI

- **Render setting for campaigns** (A2): 64 spp gives 40 environment steps/s on this card, 16 spp 87 to
  138; A2 assumes 2,000. Options: accept and rescale the ledger, lower spp with a parity check of the
  column outputs, or another renderer mode.
- **Room family and T1 distribution**: these rooms hold 6 to 12 obstacles and up to 4 people along a
  scripted 30 s drive; register the T1 design distribution (obstacle count, people, speeds, route length)
  and, with the teacher online, replace the script.
- **Lighting and texture ranges** for T4.S, T4.7 and T4.8 (all [design] here), and whether the dome is
  shared per batch (current) or rooms are closed with their own lights (noisier).
