# WP2: the first T1 twin scene in Isaac Lab (2026-10-07)

Status: first working scene, smallest form of docs/06 issues 18 to 21; **no gate, no registered value**.
Plan: docs/06 sections 2.1 and 3.2, docs/05 sections 1.1, 1.2, 2.1, 3 and 6.3 to 6.7. Builds on the WP0
spike (docs/decisions/wp0-simulator-spike-plan.md section 6). Isaac Sim 6.1.0 with Isaac Lab 3.0.0-EA,
GPU 0, one environment, headless.

## What exists

| Path | Runs in | What |
|---|---|---|
| `sim/twin_import/swerve.py` | both | swerve geometry from the URDF (steer axes, wheel radius); HM-c (v_y = kappa_c omega); saturation, smoothing (docs/05 6.7); inverse kinematics with module flip; least-squares forward kinematics; planar integration |
| `sim/twin_import/twin_asset.py` | Isaac Lab | converts the twin URDF once (cached in `~/data/flybrain/sim/twin_usd/scene/`), applies `usd_fix.fix_mimics`; the articulation config (steer in position, drive in velocity, every other non-mimic joint held at 0) |
| `sim/sensors/fisheye.py` | both | the four eyes from the frozen input map's `cameras` record (68d9cf1e77830221); Isaac Lab camera config with the OpenCV fisheye distortion |
| `sim/sensors/range.py` | both | the two nanoScan3 and eight sonar ray patterns in base_link; ray-caster config; ranges |
| `sim/scenes/room.py` | both | 8 x 6 m room, four walls, six clutter items (boxes and cylinders, 0.6 to 1.2 m tall) crossing the 0.197 m plane; the scene config |
| `sim/tasks/commands.py` | both | the scripted HM-c sequence |
| `sim/tasks/t1_episode.py` | Isaac Lab | one 20 s episode, recorded; checks; exit 0 pass, 1 check failed, 2 exception, 3 preflight refused |
| `sim/tasks/log_episode.py` | project | run card and MLflow (experiment WP2-twin), figure (light and dark), movie |
| `sim/tests/test_twin_scene.py` | project | 17 tests (swerve identities and flips, docs/05 IK formula, script clearance, ray patterns, camera placement, odometry twist) |

The spike scripts start the app when imported, so their camera and ray-pattern code could not be imported;
it is re-expressed in `sim/sensors/` (same settings). The spike scripts could later import from there.

## How the episode runs

- **Twin.** The twin URDF (now `sim/assets/base/base.urdf`) converted by URDF importer 3.0 with fixed
  joints kept, mimic fix applied (no error), collisions and gravity off. Steer
  joints: position drive (100 N m/rad, 5 N m s/rad) [design]; drive joints: velocity drive (5 N m s/rad)
  [design]; the bumper slides held at 0 (1e5, 1e3).
- **Base: kinematic, floating [design].** Each 5 ms physics step the base pose is integrated from the
  forward kinematics of the measured steer angles and wheel rates and written with the matching velocity.
  There is no wheel-ground contact: the base moves exactly as the joints say. A dynamic base with friction
  belongs with system identification (issue 18).
- **Commands.** 20 ms control period, 200 Hz physics (docs/05 1.2). The script: stand 0 to 1 s;
  straight v_x = 0.3 m/s to 7 s; turn v_x = 0.25 m/s, omega = 0.3 rad/s to 12 s; lateral (HM-c pivot)
  v_x = 0, omega = -0.4 rad/s, so v_y = -0.1 m/s, to 17 s; stop to 20 s. Then saturation at 0.4 m/s,
  smoothing tau_cmd = 40 ms, and the IK delta_i = atan2(v_y + omega x_i, v_x - omega y_i).
  kappa_c = 0.25 m is a **placeholder** (docs/05 6.3: the fly's slope, unregistered). omega_max and the
  rate limits a_max and alpha_max are not registered and not applied.
- **Eyes.** 240 x 150, f = 57.5 px, principal point (119.5625, 74.5625), k = (0.07, 0.0061, -0.0018,
  -0.00037), optical origin 5.8 mm behind each front face, children of base_link; anti-aliasing and DLSS
  off; 64 path-tracing samples per pixel per frame [design] (below).
- **Range.** Two scanners at the base URDF's poses (0.197 m plane, 275 deg at 0.1667 deg,
  1,651 rays each, 40 m, recorded in base_link azimuth, counter-clockwise); eight sonars at z = 0.0385 m,
  cones of 25 rays at the 8 deg half-angle **placeholder**, 5 m placeholder range, reading = shortest ray.
  Targets: walls and clutter; the floor is not a sonar target [design] (an 8 deg cone at 38.5 mm meets
  the floor at 0.27 m [verify on the robot]).
- **Odometry.** The base pose read back from the simulator each control step (x, y, yaw in the room
  frame); the twist is its forward difference in the body frame (in the logger). The wheel forward
  kinematics (`twist_fk`) are recorded too. Every sensor is sampled at the 20 ms control period; the real
  33 Hz scanner rate and sensor latencies are not modelled yet.

## Run 20261007T172536Z (final)

`data/derived/twin_episodes/20261007T172536Z/` (189 MB): `cam_C01.npz` .. `cam_C04.npz` (1,000 x 150 x
240 x 3 uint8 and t; 45 to 51 MB each, compressed), `streams.npz` (t, raw and smoothed commands, segment
labels, steer and wheel targets and states, odometry pose, FK twist, scans 1,000 x 2 x 1,651 float32,
sonar 1,000 x 8), `manifest.yaml` (URDF SHA-256, input map id and
calibration hash, USD path, every parameter, file SHA-256), `result.json`. MLflow WP2-twin run
d548d564f3b14b2888d67598ee9de400 (`twin-episode-20261007T172536Z`), run card, 43 metrics, figure
`data/figures/wp2-twin/20261007T172536Z/episode{,.dark}.{png,svg}`, movie
`data/animations/WP2-twin/20261007T172536Z/episode.mp4` (20 s, 25 frames/s, real time).

| Check or metric | Value |
|---|---|
| exit status | 0; all 16 checks pass |
| input map | id 68d9cf1e77830221, calibration c1d0ea74...; front faces 0.2 mm from docs/05 (rounding) |
| base pose read back against the written pose | 1.2e-5 (m or rad), z 8.5e-7 m |
| camera optical origin against base pose + offset | 6.8e-9 m |
| commanded against FK twist, median (p95) | v_x 3.3e-7 (4.5e-6) m/s, v_y 6.3e-7 (6.1e-6) m/s, omega 1.8e-6 (2.4e-5) rad/s |
| final pose | (0.105, -0.154) m, -0.507 rad; the ideal script (no joint dynamics) gives (0.101, -0.145), -0.500 |
| top speed | 0.300 m/s (cap 0.4) |
| scans | every ray of both scanners hits every step (closed room) |
| static-scene frame-to-frame change (stand segment) | 4.6, 5.2, 4.5, 4.9 grey levels per pixel (C01 to C04) |
| throughput | 1,000 control steps in 122.9 s: 8.14 steps/s, 0.163 x real time; camera reads 54.9 s, ray reads 1.1 s, the rest physics and per-step host reads |
| GPU | growth 6,574 MiB on GPU 0 (cap 10 GB); 18 MiB on GPU 1 (other users) |
| app start | 5.3 s |

## What went wrong on the way (and what it says about 6.1 / Isaac Lab 3.0)

1. **Eyes rendered black.** The base shell's visuals enclosed the cameras, so every eye rendered black.
   The twin now has no visual geometry on the base (the base URDF is collision primitives only).
   **The eyes therefore see past the whole base shell**, which the real cameras do not: the docs/05
   body masks (placeholder, all visible) must bring the shell back. Until measured body masks are
   applied in the sampler, **no camera statistic of docs/04 section 1.10 is comparable** (review
   2026-10-08); the [verify] flags stay.
2. **Render noise.** Isaac Lab 3.0 selects RealTimePathTracing for determinism. With anti-aliasing off and
   the default sample count, a static frame changed by 32 to 39 grey levels per pixel between frames
   (deterministic across runs: two runs gave identical values). `/rtx/rtpt/spp` = 16 gave 8.3 to 9.8
   (camera reads 1.03 to 1.47 s per 50 frames), 64 gave 4.5 to 5.2 (2.9 s per 50 frames). 64 is used.
   The `samples_per_pixel` field of the renderer config (direct lighting) has no effect in this mode.
3. **A fixed base cannot be moved.** Importer 3.0 puts the articulation root on base_link, so the
   `root_joint` written for `fix_base=True` is a weld outside the articulation: `is_fixed_base` reads
   False and each physics step pulls a written pose back to the origin. `fix_root_link` raises (it cannot
   remove a property across the reference). The twin is converted with `fix_base=False`; a check refuses
   any `root_joint` in the stage.
4. **The converter reports a stale path.** After a settings change it wrote `<urdf name>_1/` beside
   the old folder but returned the old folder's path, so two runs used the welded twin unnoticed until the
   pose check failed. The cache was cleared; `twin_asset.py` says to clear it after any settings change.
5. **Ray-caster frames are never spawned.** A ray caster at a new child path under base_link failed
   ("No prim found"); Isaac Lab 3.0 EA spawns no frame for it. The casters sit on base_link itself
   (`spawn=None`), which the PhysX backend tracks.

## [verify] against docs/05 section 2.1 and the plan

- Fisheye poses: from the input map record (the base URDF's poses), 0.2 mm from the docs/05 front
  faces on every camera (rounding); orientation level, yaw 0, 180, 90, -90 deg. The optical origin sits on
  base_link in the simulator to 7e-9 m. Whether the renderer's image matches the record's projection on
  this mounted rig was not re-measured (spike s2 measured 0.94 px on a free camera).
- Steer axes: the URDF places them at x = +/-0.2475 m, y = +/-0.200 m; docs/02 section 1 says x = +/-0.200,
  y = +/-0.2475 (0.400 m front to rear, 0.495 m left to right). The twin uses the URDF; one of the two is
  transposed [verify with the platform owner].
- Footprint outline in the figures and movie: 0.727 x 0.632 m centred on base_link (the docs give no
  offset) [verify].
- Scanner origin at the scan plane and the optics-down mirror: as in spike s4/s5; the azimuth is recorded
  counter-clockwise in base_link, not in the scanner's own (mirrored) convention.
- Sonar half-angle, range and floor handling: placeholders (sonar data sheet not read).

## What the next scene needs

- **People.** Walking humans as kinematic capsules with tracked ray-cast targets (spike s5's
  `{ENV_REGEX_NS}/Ped_<i>` form, one target per capsule) plus a rendered body for the eyes; paths and
  speeds from the T1 design distribution; the minimum passage width from the field geometry.
- **The teacher.** The MPPI teacher in (v_x, omega) with v_y = kappa_c omega needs the registered kappa_c,
  omega_max and the rate limits, the lidar-plane occupancy (the scans here are in base_link already) and
  agent states; then the carrot from the floor-plan planner.
- **Body masks** for the four eyes before any image statistic is compared.
- **Episode logic:** L0 as a logger (protective-field breach or contact ends the episode; needs contact or
  clearance from the scans with collisions off), latency injection, sensor rates.
- **Speed.** One environment runs at 0.16 x real time; the host reads every physics step (joint states
  for the forward kinematics) and the 64-spp eyes dominate. Many environments need the base update on the
  GPU (torch, no host round trip) and a decided spp.
- The dynamic swerve base on the floor, and steering-rate limits and module-flip logic from system
  identification (issue 18); today the steer joints settle within one control step.

## Open for the PI

- **Render samples per pixel** for the eyes: 64 here (4.5 to 5.2 grey levels of frame-to-frame change on
  a static scene, half the camera time); 16 is 1.5 x faster with 8 to 10 grey levels. The eye sampler's
  5 deg kernels average much of this, and flyvis sees it as flicker. Recommend: measure the column outputs
  at 16 and 64 spp on this episode before choosing (a WP2 parity check like the render-resolution one).
- **kappa_c** (0.25 m placeholder), omega_max, a_max, alpha_max for HM-c.
- **Base shell**: body masks from the real images.
- The **steer-axis transposition** (above).
- **Sonar model** (half-angle, range, floor echo).
