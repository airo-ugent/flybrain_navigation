# WP0 record: simulator spike plan, install and twin preparation

Status: 2026-10-07. Isaac Sim 6.1.0 with Isaac Lab 3.0 (v3.0.0-EA) is installed with uv under
`~/data/flybrain/sim/`; the twin URDF variant is built and checked without a simulator; five spike
scripts are written and unit-tested up to the simulator boundary. Nothing has been imported from Isaac
Sim or run on a GPU: the NVIDIA Omniverse licence is not yet accepted for UGent
(docs/decisions/wp0-simulator-pair.md), and GPU use for the spike is not yet agreed. This record says
what each script measures, what it is compared against and the memory it must stay under. Items not
checked against the v3.0.0-EA source or the installed 6.1.0 files are marked [verify].

## 1. Install (done)

Route as in docs/decisions/wp0-simulator-route.md section 2.1, decided in wp0-simulator-pair.md.

| Item | Value |
|---|---|
| Disk before | NVMe root 3.7 TB, 1.3 TB free; after: 1.2 TB free (environment 29 GB, uv cache hard-linked) |
| Source | `git clone --depth 1 --branch v3.0.0-EA https://github.com/isaac-sim/IsaacLab.git ~/data/flybrain/sim/isaaclab-3.0`, commit `ae37b028ea415c91ea2bc32609efcd759ed2b974` (2026-09-16), `VERSION` 3.0.0 |
| Command | `scripts/polite_run.sh -c 8 -m 32G -t isaac-install -- bash -c 'UV_CACHE_DIR=~/data/flybrain/cache/uv; cd ~/data/flybrain/sim/isaaclab-3.0 && uv sync --frozen --python 3.12 --extra isaacsim'` (uv 0.12.23; Isaac Lab's own `uv.lock`, sha256 98570361a2f86abc...) |
| Outcome | 278 packages prepared in 2 min 26 s, installed, exit 0 (log `~/data/flybrain/logs/isaac-install.log`); 280 packages in `.venv` |
| Python | 3.12.15 |
| Isaac Sim | 6.1.0.0, 25 `isaacsim*` wheels from pypi.nvidia.com (`isaacsim`, `-app`, `-asset`, `-benchmark`, `-code-editor`, `-core`, `-cortex`, `-example`, `-extscache-kit`, `-extscache-kit-sdk`, `-extscache-physics`, `-gui`, `-kernel`, `-replicator`, `-rl`, `-robot`, `-robot-motion`, `-robot-setup`, `-ros1`, `-ros2`, `-sensor`, `-storage`, `-template`, `-test`, `-utils`); build string in the wheel's `VERSION`: `6.1.0-rc.26+release.49347.2d230af4.gl` |
| Kit, USD | Kit 110.3.0, USD 25.11 |
| Isaac Lab | isaaclab 17.0.2, isaaclab-physx 6.0.0, isaaclab-newton 5.4.1, isaaclab-tasks 18.0.1, isaaclab-rl 0.16.3 (others in sim/README.md) |
| torch | 2.11.0+cu128, torchvision 0.26.0+cu128, torchaudio 2.11.0+cu128 (the EA lock takes the CUDA 12.8 build on x86_64, not the CUDA 13.0 build named in the route record) |
| Others | warp-lang 1.16.0, newton 1.5.2, numpy 2.5.1, scipy 1.17.0, usd-exchange 2.3.0, opencv-python-headless-noffmpeg 4.14.0.94rc1 |
| Driver | 580.159.04: in no blocked range of Kit 110.3's `driver-requirements.json` (file read, checker not run); Isaac Sim's tested driver remains 595.58.03 [verify: compatibility checker] |

Verified by listing the installed packages and reading files only. This repository's `.venv`,
`pyproject.toml` and `uv.lock` are untouched; the simulator chain has its own torch.

## 2. Twin URDF (done)

The twin loads `sim/assets/base/base.urdf`, the navigating base with its sensors, without the
swerve modules' internal gear trains (docs/06 section 3.2); `sim/twin_import/check_twin.py` checks it:

| Quantity | Value |
|---|---|
| Links, joints | 68, 67 (39 fixed, 8 revolute, 12 prismatic, 8 continuous) |
| Mimic joints | 8, led by `bumper_{fl,fr,rl,rr}_{x,y}` (prismatic); none is continuous or itself a mimic |
| Pairs whose coefficient changes in USD units | 8: the eight bumper return levers (revolute, multiplier +/-18.15 rad/m, 1,040 deg/m in USD) |
| Driven joints | 20 (8 swerve steer and drive, 12 bumper) |
| Mesh references | none: primitive collision geometry only |
| Sensors | 31 (39 frames): 4 base fisheyes (link, origin, optical), 2 safety scanners, 8 sonars, 16 bumper switches, floor localiser |

Base fisheyes against docs/05 section 2.1 (enclosure front faces in `base_link`):

| Camera | Base URDF (m) | docs/05 (m) | Difference | Yaw | Optical frame |
|---|---|---|---|---|---|
| C01 front | (0.3248, 0, 0.246) | (0.325, 0, 0.246) | 0.2 mm | 0 | 5.8 mm behind, x right, y down, z forward |
| C02 rear | (-0.3338, 0, 0.246) | (-0.334, 0, 0.246) | 0.2 mm | 180 deg | same |
| C03 left | (0, 0.2838, 0.246) | (0, 0.284, 0.246) | 0.2 mm | 90 deg | same |
| C04 right | (0, -0.2838, 0.246) | (0, -0.284, 0.246) | 0.2 mm | -90 deg | same |

All level with roll 0; the centroid of the faces is (-0.00225, 0, 0.246), docs/05 `eye_origin`
(-0.002, 0, 0.246). Intrinsics are identical (f = 460 px, principal point (960, 600), OpenCV fisheye
(0.07, 0.0061, -0.0018, -0.00037), 1920 x 1200). The differences are docs/05's rounding to the
millimetre; the twin uses the URDF's 0.1 mm values.

## 3. Spike scripts

All under `sim/spike/`, run with the Isaac Lab environment's Python through `scripts/polite_run.sh -g
<one card>`. Each refuses to start (exit 3) without `OMNI_KIT_ACCEPT_EULA` or with other than one
visible GPU, writes `~/data/flybrain/sim/spike_results/<spike>/<run>/result.json`, and leaves with
`os._exit(status)` after writing it (0 pass, 1 a check failed, 2 exception), because Kit catches Python
exceptions and still exits 0 (docs/06 section 5); it does not call Kit's close, which may exit 0 itself
[verify]. Each polls `nvidia-smi` and fails if its own card grows by more than 24 GB or another card by
more than 512 MiB [design] (the renderer must stay on one card; the vLLM server's own changes also show
there, so a failure of that check is re-run before it is believed). `sim/spike/log_result.py` logs a
result to MLflow (experiment `WP0-sim-spike`) with a run card and draws the fisheye figure.

Expected numbers come from the platform simulator on Isaac Sim 6.0.1 (docs/02 section 4, docs/06
section 3.2) unless stated otherwise. Thresholds marked [design] are provisional and set here.

| Script | Measures | Expected | Pass | GPU memory |
|---|---|---|---|---|
| `s1_headless_render.py` | app start time; a 640 x 480 RTX pinhole render of a red cube on grey ground, headless, no display; RGB and depth finite and non-constant; render rate; max and mean absolute difference between repeated renders of the static stage (denoiser) | renders headless through Vulkan without `DISPLAY`; repeated renders differ on 6.0.1 (unconverged denoiser, 90 settle frames against about 200 recommended) | shape, finite, std > 1, cube > 100 px, depth > 30% finite; memory checks | about 4 to 6 GB (a sensor render peaked at 5.9 GB on 6.0.1); limit 24 GB |
| `s2_fisheye_field.py` (single) | one camera at 1920 x 1200 and one at 240 x 150, Isaac Lab `OpenCvFisheyeDistortionCfg` from docs/05 (scaled to the render), in a uniform dome with emissive markers at 0 to 88 deg off the boresight; rendered field limit per azimuth bin through the inverse model (median over bins), image-circle radius, its spread over 3 repeats; marker centroids against `cv2.fisheye.projectPoints` | field limit 90.1 deg, image-circle radius 845.7 px at f = 460 px (this repo's model gives 845.9 px at 90.1 deg); the lens itself reaches about 109 deg (218 deg diagonal) | background rendered within 80 deg (> 99%); field limit >= 88 deg (the sampler cut); 240 x 150 limit within 1 deg of 1920 x 1200; all markers found; max projection error <= 1.0 px [design] | about 5 to 7 GB; limit 24 GB |
| `s2_fisheye_field.py --mode tiled` | the four base fisheyes at their docs/05 poses in 64 environments at 240 x 150 (and, as a second run, 480 x 300): frame rate, tiles per second, every tile non-constant | route-record estimate 8 to 16 GB; 9.2 MP per frame at 240 x 150, 36.9 MP at 480 x 300 | every tile non-constant; memory checks | estimate 8 to 16 GB; limit 24 GB |
| `s3_urdf_import_mimic.py` | URDF import with Isaac Lab's `UrdfConverter` (fixed base, fixed joints kept, not instanceable); mimic rewrite in USD units and follower drives off (`sim/twin_import/usd_fix.py`; skipped with `--no_fix`); each of the 9 leaders alone driven to mid-range, 240 steps at 240 Hz without gravity, every follower against q_f = m q_l + c; every moving joint in the articulation; all 49 sensor frames present at their URDF pose | 18 followers, 10 needing the unit change; on 6.0.1 the importer wrote SI multipliers that PhysX read as degrees | every follower within 1 mm or 1 mrad (docs/06 section 3.2); no joint or frame missing; frames within 1 mm | about 3 to 5 GB (no camera); limit 24 GB |
| `s4_rtx_lidar.py` | Isaac Sim's SICK nanoScan3 RTX profile (`isaacsim.sensors.experimental.rtx` `Lidar.create(config="SICK_nanoScan3")`) at the front-left scanner pose (z 0.197 m, optics down, yaw 45 deg) in a closed 6 x 5 m room: points per scan, median range error against the walls (and which azimuth sign fits the inverted mount); with `--second` also the rear-right scanner; with `--stage building` 2,000 box meshes (or `--stage_usd` a real stage) | 275 deg at 0.1667 deg, 1,651 points, 40 m; a second RTX lidar on a building-sized stage (about 2,000 meshes) returned zero points without an error | every cloud non-empty (an empty cloud fails the run, docs/06 section 5); >= 90% of 1,651 points per scan in the room; median range error <= 0.03 m [design] | about 5 to 6 GB; limit 24 GB |
| `s5_raycast_64env.py` | Isaac Lab `MultiMeshRayCaster` in 64 environments: two planar nanoScan3 patterns (2 x 1,651 rays, 40 m, scan plane 0.197 m), eight sonar cones (25 rays each, half-angle 8 deg [verify: sonar data sheet]), eight kinematic capsules (r 0.25 m, 1.7 m), four walls, one glass pane in the sonar's target list only; correctness in every environment, then 600 steps at 60 Hz with all capsules moving: environment steps and rays per second | no platform figure (it used RTX sensors only) | lidar to a capsule at 1.5 m through the glass within 0.01 m (lidar passes glass); front sonar reads the glass at 0.665 m within 0.01 m; after the capsule moves to 2.5 m the lidar reads the new distance within 0.01 m (rigid-mesh tracking); throughput logged, not judged | small (Kit plus Warp buffers, no render products) [verify]; limit 24 GB |

Order: s1 (it also pulls the extensions; first start "can take upwards of 10 minutes", so launch it
detached), s2 single, s3 `--no_fix` then s3, s4 room, s4 `--second`, s4 `--second --stage building`,
s5, s2 tiled at 240 x 150 then 480 x 300. A failure in s1 stops the sequence.

What each result decides:

- s2: the sampler's 88 deg cut stands if the 6.1 field limit is >= 88 deg; if 6.1 renders the full lens,
  the PI may revisit the cut (docs/05 section 2.3), which stays for real data in any case. A projection
  error above 1 px means the renderer and `cv2.fisheye` disagree, and the eye sampler cannot share W
  between simulation and real data.
- s3: whether URDF importer 3.0 still needs the unit rewrite (`--no_fix` run) and whether the rewrite
  makes every follower track; until it passes, the twin is not accepted.
- s4: whether the "one RTX lidar per building-sized stage" rule of docs/02 still holds on 6.1.
- s5: whether the campaign route for range sensing works on the pinned release; the throughput sets the
  environment count of later campaigns.
- s2 tiled: whether four cameras in 64 environments fit under 24 GB at the sampler size.

## 4. Isaac Lab and Isaac Sim APIs used

Checked against the v3.0.0-EA source in the clone: `AppLauncher` (arguments `--device`, `--kit_args`,
`enable_cameras`; it adds `--/renderer/multiGpu/activeCudaGpus=<id>,` only with `multi_gpu` False);
`CameraCfg` (quaternion order x, y, z, w in 3.0; offset conventions `ros`, `opengl`, `world`;
`TiledCameraCfg` deprecated in favour of `CameraCfg`); `PinholeCameraCfg.distortion` with
`OpenCvFisheyeDistortionCfg(fx, fy, cx, cy, image_size, k1..k4)`, authored as
`OmniLensDistortionOpenCvFisheyeAPI`; `IsaacRtxRendererCfg` with
`IsaacRtxRendererGlobalSettingsCfg(antialiasing_mode, enable_dlssg)`; `UrdfConverterCfg`
(`merge_fixed_joints` defaults to True and would merge the sensor frames away, so the spike sets it
False; `convert_mimic_joints_to_normal_joints` is deprecated in importer 3.0); `Articulation`
(`data.joint_pos.torch`, `write_joint_position_to_sim_index`, `actuators.target_command.set_position_index`);
`ImplicitActuatorCfg`; `MultiMeshRayCasterCfg` with `RaycastTargetCfg(prim_expr, track_mesh_transforms)`,
capsule primitives supported, pattern starts offset but not rotated by the sensor offset;
`RigidObject.write_root_pose_to_sim_index`; `InteractiveSceneCfg`. Checked against the installed
Isaac Sim 6.1.0 files (read, not imported): `isaacsim.sensors.experimental.rtx` `Lidar.create(path,
config, positions, orientations)` (orientation order w, x, y, z), `LidarSensor(lidar,
annotators=["generic-model-output"])`, `get_data`, `parse_generic_model_output_data` (fields
`numElements`, `elementsCoordsType`, `x`, `y`, `z`); the nanoScan3 registry path in 6.1 is
`/Isaac/Sensors/SICK/nanoScan3/SICK_nanoScan3.usd` (in 6.0 the profile path was
`.../profiles/SICK_nanoScan3_Lidar.usd`).

[verify] on the first runs: the dome light fills every fisheye direction and the renderer leaves pixels
beyond its field black; emissive markers render unlit; the `ros` offset gives an image with x right and
y down; the renderer reads the principal point in OpenCV pixel-centre coordinates when `image_size`
equals the render size; the multi-GPU Kit settings keep rendering on one card; URDF importer 3.0 keeps
fixed-joint links as prims and lists mimic followers as articulation joints; the `NewtonMimicAPI` form
(q_f = coef0 + coef1 q_l) that `usd_fix.py` rewrites (the 6.0.1 `PhysxMimicJointAPI` encoding is not
handled and is reported as an error); the
nanoScan3 asset's origin is its scan plane; GMO spherical coordinates are (azimuth deg, elevation deg,
range m) in the sensor frame; the ray caster follows a kinematic body; a configclass scene accepts the
eight capsule fields declared in a loop.

## 5. Open decisions for the PI

1. **GPU window.** The vLLM server restarted at 13:13 today and now holds 89.7 GB on each card;
   6.6 to 6.8 GB is free per card (nvidia-smi memory.free at 13:49), not the 31 GB of the workstation
   record. The spike needs up to 24 GB on one card, so it needs the other user's agreement to a window,
   or a smaller vLLM footprint, before any GPU run.
2. **Licence.** Accept the Omniverse licence for UGent and record who and when in
   wp0-simulator-pair.md; until then no script runs.
3. **torch per chain.** The simulator environment has torch 2.11.0+cu128 (Isaac Lab's lock), this
   repository 2.14.1. Closed-loop runs that need flybrain inside the simulator process need one torch
   for both, or the narrow link between processes (docs/02 section 1). To be settled with the pin of
   VERSIONS.md.
4. **Camera poses.** docs/05 rounds the fisheye faces to the millimetre (0.2 mm off); no change
   proposed.
5. **Provisional thresholds** set here [design]: projection error 1.0 px, lidar range error 0.03 m,
   ray-cast readings 0.01 m, 512 MiB growth on another card, sonar half-angle 8 deg until the sonar data
   sheet is read.

## 6. Results (2026-10-07, first runs)

All runs on GPU 0 through `scripts/polite_run.sh -c 8 -m 32G -g 0`, `OMNI_KIT_ACCEPT_EULA=YES` (PI
acceptance recorded in wp0-simulator-pair.md), about 21 GB free on the card (vLLM on the rest), peaks
held under 16 GB for this session. Each result is in
`~/data/flybrain/sim/spike_results/<spike>/<run>/result.json` and logged to MLflow (`WP0-sim-spike`).
GPU memory is the growth of the card's nvidia-smi total over the run.

| Spike (run) | Status | Measured | Expected / 6.0.1 |
|---|---|---|---|
| s1 (`20261007T160011Z`) | pass | renders headless, no display; 640 x 480 at 108.8 frames/s; repeated renders of the static stage differ (max 30 to 33, mean 0.11 to 0.18 of 255); app start 4.6 s (245.5 s on the very first start, extension pull); 5.4 GB | renders headless; unconverged denoiser on 6.0.1; 4 to 6 GB |
| s2 single (`20261007T160020Z`) | pass | field limit 108.57 deg at 1920 x 1200 and 107.62 deg at 240 x 150 (0.95 deg apart), spread 0 over 3 repeats; image circle 1,032.7 px; 43 of 43 markers, max projection error 0.94 px, RMS 0.71 px; 6.0 GB | 90.1 deg and 845.7 px on 6.0.1; >= 88 deg; <= 1.0 px |
| s2 tiled 240 x 150 (`20261007T155727Z`) | pass | 4 cameras x 64 environments, 9.2 MP per frame: 26.0 frames/s (6,664 tiles/s), every tile non-constant; 8.0 GB | estimate 8 to 16 GB |
| s2 tiled 480 x 300, 64 env | not measured | stopped by this session's 16 GB watchdog during setup (growth 16.0 GB before the first frame) | estimate 8 to 16 GB; limit 24 GB |
| s2 tiled 480 x 300, 32 env (`20261007T155847Z`) | pass | 18.4 MP per frame: 14.9 frames/s (1,908 tiles/s); 11.5 GB | (extra point) |
| s3 `--no_fix` (`20261007T145058Z`) | fail (documented negative) | 8 bumper return levers off: actual 0.00088 rad against 0.0857 rad expected at 4.72 mm of slide; the other followers within tolerance | SI multiplier read in degrees on 6.0.1 |
| s3 (`20261007T155309Z`) | pass | all followers within 1 mm or 1 mrad, largest error 3.7e-9 (m or rad); all moving joints present; every sensor frame at its URDF pose (2e-10 m); 2.7 GB | within 1 mm or 1 mrad |
| s4 room (`20261007T155011Z`) | pass | non-empty cloud every frame; full scan 1,651 points; median range error 0.16 mm with the azimuth mirrored (optics-down mount); 5.5 GB | 1,651 points; <= 0.03 m |
| s4 room `--second` (`20261007T155027Z`) | pass | both lidars non-empty every frame, 1,644 points per full output each, median error 0.16 mm each; 5.5 GB | |
| s4 building `--second` (`20261007T155036Z`) | pass | 2,004 meshes; both lidars non-empty every frame (1,651 points per full output); 5.5 GB | second RTX lidar on a building stage returned zero points on 6.0.1 |
| s5 (`20261007T155622Z`) | pass | lidar to the capsule through the glass within 0.52 mm in all 64 environments (expected 1.0097 m); sonar reads the glass (0.6651 m) exactly; after the move within 0.39 mm (2.0013 m); 563 steps/s = 35,992 environment steps/s, 1.26e8 rays/s (3,502 rays per environment, both sensors every step, capsule poses written from Python each step); 2.8 GB | 0.01 m |

What failed on the first pass and what changed (script faults, not simulator findings):

- **s2 tiled.** The script made `env_<i>` Xforms by hand and gave the camera a regex path; with no
  clone plan the camera's own replication produced 1,984 camera prims against 31,744 "environments".
  The tiled mode now builds an Isaac Lab `InteractiveScene` (boxes and the four cameras as
  `{ENV_REGEX_NS}` entries). Also, Isaac Lab 3.0 renders a camera only when its data is read
  (`Camera.update` marks buffers outdated), so the timing loops of s1, s2 single and s2 tiled read the
  data every frame now; the first s1 figure of 4,263 frames/s was physics steps without rendering,
  and the first s2 single settle frames were not rendered. s1 and s2 single were re-run.
- **s3.** URDF importer 3.0 does not write `PhysxMimicJointAPI`. It writes the single-apply
  `NewtonMimicAPI` on the follower (`payloads/Physics/physics.usda`): `newton:mimicCoef1` = the URDF
  multiplier unchanged, `newton:mimicCoef0` = the offset (converted to degrees on revolute followers),
  `newton:mimicJoint` = the leader; form q_f = coef0 + coef1 q_l in USD units. PhysX runs it through
  the `omni.physics.isaacsimready` compatibility layer. The 6.0.1 unit fault therefore persists in a
  new schema: 18.15 rad/m written where USD needs 1,040 deg/m. The importer also leaves drives on the
  followers (stiffness 1,745 per degree). `usd_fix.py` now rewrites `newton:mimicCoef1` to USD units
  (keeping the sign) and `coef0`, and zeroes the follower drives; the PhysX path stays for 6.0.1
  assets. The Newton schema documents mixed angular/linear pairs as unsupported; the tracking check
  shows they work through PhysX on 6.1 (every pair to 1e-9).
- **s4.** `isaacsim.sensors.experimental.rtx` is a Kit extension in the isaacsim wheel
  (`exts/isaacsim.sensors.experimental.rtx`, 1.9.0) that Isaac Lab's app files do not enable; the
  script enables it through the extension manager after app start. Headless, Isaac Lab's
  `sim.step()` pumps the Kit loop only for its own cameras or a visualizer, so the script calls
  `app.update()` each frame (without it every output was empty).
- **s5.** The target expression `{ENV_REGEX_NS}/Ped_.*` is fullmatched against every descendant of
  the env_0 prototype, so it also took `Ped_i/geometry` and `Ped_i/geometry/mesh` (24 mesh slots per
  environment for 8 bodies) while the PhysX pose view tracked 8 bodies, which filled the wrong slots:
  the capsules were never where they were placed and the lidar read the wall. Now one tracked target
  per capsule (`.../Ped_<i>`) and `Wall_[^/]*` for the walls. The expected range now uses the
  capsule's section at the scan height (the 0.197 m plane cuts the bottom hemisphere: radius 0.244 m,
  not 0.25 m), which accounted for 5.7 mm of the first 6.2 mm residual.

What the results decide (section 3):

- s2: 6.1 renders the full lens (108.6 deg against 90.1 deg on 6.0.1). The sampler's 88 deg cut
  stands (>= 88 deg); the PI may revisit it for simulation (docs/05 section 2.3). The renderer and
  `cv2.fisheye` agree to 0.94 px (threshold 1.0 px [design]; close to it).
- s3: importer 3.0 still needs the unit rewrite; with it every follower tracks. The twin import is
  accepted on this check.
- s4: the "one RTX lidar per building-sized stage" rule of docs/02 does not reproduce on 6.1 with
  2,000 box meshes: both lidars return full clouds.
- s5: the ray-cast route works on the pinned release at about 36,000 environment steps/s for 64
  environments.
- s2 tiled: four cameras in 64 environments fit at 240 x 150 (8.0 GB); 480 x 300 needs more than
  16 GB at 64 environments (not run to the end; extrapolated from the two measured points, about
  18 to 19 GB [estimate]).

Remaining [verify]: the nanoScan3 asset's origin is its scan plane (a planar scan of vertical walls
cannot show a height offset); the building check used box clutter outside a closed room (the lidars
never hit it), not a real building stage (`--stage_usd`); the s2 field limit is flagged frame-bound
(image circle 1,032.7 px against a 960 px half-width), so 108.6 deg is a lower bound on some
azimuths; the s4 room run with two lidars gave 1,644 points per output rather than 1,651 (above the
90% floor); the URDF converter writes a new `<urdf name>_<n>` directory on each forced
conversion, so `~/data/flybrain/sim/twin_usd/` accumulates copies.

Open for the PI: whether the 88 deg sampler cut changes for simulation now that 6.1 renders to about
109 deg; whether to run s2 tiled at 480 x 300 x 64 with a 24 GB window (it exceeds this session's
16 GB cap); whether docs/02's one-lidar rule is withdrawn or re-tested on a real building stage.
