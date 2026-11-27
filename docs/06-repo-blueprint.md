# Repository blueprint

Status: Plan v0.4.1, 2026-09-29: v0.4 (revised after three internal review rounds; design frozen for PI revision) with the platform update.

This document proposes the GitHub repository for the research plan
([docs/01-research-plan.md](01-research-plan.md)). Francis wyffels (PI) revises it, creates a private
repository and moves the work to the simulation workstation (RTX PRO 6000 Blackwell, 96 GB
[@nvidia2026rtxpro6000]). The PI codes with AI assistance (Claude Code), so the layout favours few
moving parts, strict provenance and tests that run without a GPU. Hardware and versions are
in [docs/02-materials.md](02-materials.md); protocols, the storage estimate and the plan's only compute,
robot-hour and PI-day ledgers in [docs/04-experiment-protocols.md](04-experiment-protocols.md) section 3;
interface tables in [docs/05-interface-spec.md](05-interface-spec.md); the three review rounds behind
this version in [docs/07-review-log.md](07-review-log.md).

## 1. Principles

1. **Environment boundaries are directory boundaries.** `flybrain/` runs in a plain Python environment
   and inside the simulator's Python, and never imports Isaac Sim, ROS 2 or a GPL package; `sim/` runs
   only under Isaac Sim and Isaac Lab; `robot/` is a ROS 2 workspace for the research computer.
2. **Pinned versions.** `uv.lock` pins Python packages, images are referenced by digest, and
   `VERSIONS.md` records driver, CUDA, simulator, JetPack, ROS 2, GeNN and the flyvis release; once the
   repository exists it replaces docs/02 as the source of truth for versions.
3. **Data and platform files stay out of the main history.** `data/` is gitignored except
   `data/manifests/` (URL, version, licence, SHA-256) and a test fixture under 5 MB, a male-cns v1.0
   subgraph (CC-BY 4.0) with attribution. The base URDF is in `sim/assets/base/`; calibration and
   body masks live under `private/` (gitignored, section 2.2); tables derived from the GPL-3.0 eye map are
   regenerated at run time.
4. **Every run is traceable.** Each run writes a run card with config hash, input-map hashes, git SHA,
   container digest and measured qRTF (wall-clock time over robot time). Confirmatory runs refuse a
   dirty tree.
5. **The interface is frozen before any null exists.** The front end (flyvis plus the added LPi and Li
   units), the sensory input map, every edge onto a visual projection neuron (VPN), each VPN's
   receptive-field bin and the descending-neuron (DN) pool are built once from the original anatomy,
   hashed and reused by every rung, lesion and control. Ommatid re-derived its column map from each
   shuffled graph, which confounded its degree-preserving null [@ommatid2026repo].
6. **Every instance goes through one code path.** The connectome enters the ladder as the identity
   rewire, with the same operating-point procedure, budget, a priori targets and seed count as every null
   instance; its extra seeds feed only the reliability estimate. No function receives an argument that
   identifies the connectome, so a random pilot instance can play it in the D2 sensitivity run. s comes
   analytically from the registered T1 and T3 design distributions and g_fe from the front end with the
   central-to-VPN feedback cut, never from the connectome's responses; scale factors, if needed, are
   fitted per instance, and D2 design decisions use rung-pilot quantities only.
7. **Inference is a rank test against instances.** The connectome is ranked against 99 instances per
   stochastic rung in both open-loop arms (simulated and real replay), confirmatory against N1 and the
   type-level rung (the finest of N3s, N3t and N3c that clears the WP1 floor). Closed loop is a
   directional criterion at 49 instances of N1 and of the type-level rung, other 20-instance rungs are
   estimation, and N9 is tested for equivalence in both forms. Seeds are not samples of "the
   connectome". FlyWire v783, with its own mapping table, gates and N5 (simulated replay only), N1 and
   type-level rungs, is the replication.
8. **The platform computer is never touched.** Nothing is installed on, or reflashed onto, the
   platform's computer (a ZED Box Orin NX in the base, which captures the four base cameras) or the
   base stack, wherever it runs [verify]; the research stack runs in containers on a dedicated computer.
9. **Private history, clean public export.** The working history stays private; the public repository
   is a clean export with a fresh history. Base figures (geometry, sensor poses, heights, module
   positions) may appear in docs and code;
   paper-facing wording names the robot only as [ROBOT NAME]; no supplier project, budget, internal
   project number or colleague enters the history, and platform design files stay out of it. Only the
   navigating base and its sensors are described. Calibration, body masks and benchmark frames are
   released only after the platform owner has cleared them.
10. **Paper first.** Until D2 (end of February 2027) only Paper A's critical path is implemented:
    engine, front end, ladder, goal controller, readouts, teacher with the y_free chain, leak checks, the
    ego-motion replay and the minimal twin (the four base fisheyes with their body masks, the 2D scan
    plane, walking humans; sonar before E6-A, pet shapes for Paper C).

## 2. Directory layout

### 2.1 Tree

```text
flybrain_navigation/
├── README.md                 overview, status, reading order
├── LICENSE, LICENSE-docs     code licence (section 7); CC-BY 4.0 for docs and figures
├── THIRD_PARTY_LICENSES.md   every dependency, dataset, weight file and asset with licence and treatment
├── CITATION.cff              software citation; Paper A and the benchmark DOI added at preprint
├── VERSIONS.md               pinned stack: driver, CUDA, simulator, JetPack, ROS 2, GeNN, flyvis
├── pyproject.toml, uv.lock   core package, extras, locked dependencies
├── references.bib            verified bibliography
├── .github/workflows/        CPU CI and disclosure guard; GPU workflow on the self-hosted runner
├── flybrain/                 core package (L1 to L3 and the ladder)
│   ├── connectome/           loaders (male-cns v1.0, FlyWire v783, BANC v888), signs, raw counts,
│   │                         superclasses, FlyWire mapping table, VPN-input audit, path weights,
│   │                         reconstruction-edge sets, anatomical task-subgraph rule
│   ├── frontend/             shared, frozen visual front end (part of L1)
│   │   ├── eye_sampler/      fisheye ray models, eye lattices, kernels, seam feather, body masks
│   │   ├── flyvis_wrapper/   pinned flyvis ensemble at its native step
│   │   ├── ol_units/         graded LPi and Li units with a flyvis-derived synaptic scale
│   │   └── vpn_interface/    every edge onto a VPN; VPN receptive-field bins; frozen and hashed
│   ├── interfaces/           range encoders (RE0, RE1, RE2, REr), time scaling, engineered entries
│   │                         for X3 and X4 only, input_map (build, split, freeze, hash)
│   ├── core/                 L2: LIF engines behind one stepping API (torch_csr, genn,
│   │                         brian2_reference), rate_shadow, operating_point, regime_check,
│   │                         echo_state, optional LPTC-to-DN coupling
│   ├── ladder/               N5, N1, N3s (WP1); N4, N4s, N3c, N3t, N9, N2 (WP3); N6; N8 lesion
│   │                         sampler; validators; changed-share report; in-strength rescaling;
│   │                         subgraph restriction
│   ├── descriptors/          task-independent reservoir descriptors (docs/04 E2)
│   ├── readout/              goal controller, RO-bio, RO-lin, RO-all, low-rank transfer readout,
│   │                         nested-CV ridge, calibrated DN handicap, sanity checks
│   ├── teacher/              global planner, MPPI teacher, counterfactual y_free chain, cross-fitted
│   │                         ĝ, DAgger, DART-noise driving, offline labels and label-only checks
│   ├── training/             rungs R2 and R3 on the rate shadow (descriptive; R3 is used for X5)
│   ├── openloop/             replay driver, front-end cache, ego-motion-only replay, state collection
│   ├── metrics/              information retained, I_ego, cross-modal transfer, robustness without
│   │                         refit, navigation, detection, compute (qRTF, latency, cost, energy)
│   ├── provenance/           run cards and hashing
│   └── config.py             pydantic schemas for experiment YAML
├── benchmark/                real replay benchmark (C3): datasheet, schema, splits, loaders, scorer,
│                             reference results; data on Zenodo (section 4.4)
├── baselines/
│   ├── esn/                  tuned leaky echo state network [@jaeger2001echo; @lukosevicius2009reservoir]
│   ├── ngrc/                 next-generation reservoir computing [@gauthier2021next]
│   ├── dinov2_features/      DINOv2-small on the eye lattice, projected to the DN-pool dimension
│   ├── il_gru/               GRU by DAgger on the same teacher, matched and standard size; flyvis variant
│   ├── ppo_gru/              PPO in Isaac Lab, a residual on u_goal, matched and standard size
│   ├── nav2/                 configuration only (see below)
│   ├── reactive/             Braitenberg; optic-flow balance with a loom trigger
│   ├── learned_nav/          optional ViNT or NoMaD camera-only reference
│   └── detection/            pinned Ultralytics nano detector with tracker and box-expansion TTC,
│                             DR-SPAAM, late fusion, single-type LPLC2 model (Paper C), each separate
├── sim/                      Isaac Sim and Isaac Lab; runs under the simulator's Python
│   ├── assets/base/          the base URDF: the navigating base and its sensors (public)
│   ├── twin_import/          URDF reading, mimic correction, import checks
│   ├── sensors/              fisheye tiled cameras from measured intrinsics, body masks; ray-cast
│   │                         lidar and sonar; single-environment RTX lidar check
│   ├── scenes/               T1 layouts with waypoint routes, walking humans, rigid movers on paths
│   ├── tasks/                T1 and T3; T4 wrappers; ego-motion-only re-render; T2 only if X4 opens
│   ├── randomisation/        domain randomisation, dropout augmentation, latency injection
│   ├── safety/               L0 as an episode-ending logger; fixed speed cap
│   └── twin_gate/            per-sensor real-against-simulated statistics and thresholds
├── robot/                    ROS 2 workspace; runs only on the research computer
│   ├── link/                 narrow UDP or zenoh link to the workstation; latency and jitter log
│   ├── flybrain_node/        eye sampler and range encoders; onboard front end, core, readout (H5)
│   ├── command_limits/       saturation, smoothing, rate limit, fixed speed cap, software watchdog
│   ├── heartbeat/            command heartbeat to the drive controller or the safety PLC
│   ├── recorders/            rosbag2 (MCAP) with run-card sidecars and ethics-phase tags
│   ├── ground_truth/         external tracker ingest, time synchronisation, verification subset
│   └── launch/               bench, teacher-driven replay recording, tethered, onboard
├── private/                  platform material; gitignored, never in a public export
│   └── robot/                calibration, per-camera body masks, input-map calibration part
├── experiments/              E1_engine_gate/ ... E12_spinnaker2/ (E6 as E6A_shared_code/ and
│                             E6C_range_encodings/): YAML plus a README linking docs/04
├── analysis/                 the statistics of section 6, bootstrap, power, figures
├── preregistration/          OSF draft, a priori targets, SESOI, leak-check thresholds, z prior,
│                             handicap calibration, outcome skeletons, analysis plan, deviations log
├── docs/                     plan documents 01 to 07; decisions/ for D1 to D3 and WP0 records
├── data/                     gitignored except manifests/
├── containers/               workstation/, ros2/, research_computer/
├── scripts/                  fetch_data, verify_hashes, expand_sweep, arxiv_watch, release_check
└── tests/                    unit/, invariance/, golden/, benchmark/, gpu/
```

`sim/`, `robot/`, `baselines/` and `benchmark/` sit beside the package because each has its own
runtime or its own audience. Five design points follow from the v0.4 plan.

- **`frontend/` is frozen and shared.** It runs the published flyvis ensemble [@flyvisrepo2024;
  @lappalainen2024connectomeconstrained] at its native step. `ol_units/` adds the optic-lobe types that
  flyvis lacks but that synapse onto VPNs (at least LPi and Li; the WP1 audit sets the list) as graded
  units, driven through per-offset mean male-cns counts at the median fitted flyvis scale of their
  presynaptic type; D1 gate (b) takes the first passing scale in the order 1, 0.5, 2 times that scale,
  else the version without added units, else fails. `vpn_interface/` holds every edge onto a VPN or
  with most synapses in optic-lobe neuropils, and bins each VPN's receptive-field centre
  (the synapse-weighted mean direction of its interface synapses) per eye (6 azimuth × 3 elevation
  [design]).
- **`ladder/` rewires only from VPN axons onward.** Each generator returns a validated instance from the
  source graph, the frozen input map and a seed, with each neuron's in-strength per sign restored. N3s
  swaps VPN output edges only within (VPN type, receptive-field bin, post type, side), keeping the
  within-type synaptic gradients onto DNs [@dombrovski2023synaptic]; N3t, without bins, is the
  within-type topography step. WP1 builds N5, N1 and N3s for the D1 regime check and, from the
  block-swap code, the floor shares of N3t and N3c; the other rungs follow in WP3. The changed-share
  report (both N9 forms; VPN output edges separately; the weight also per injection set)
  applies the 30% floor of docs/04 E2: below it a rung is too close to the connectome to test, never
  sufficient, and an N9 form counts only as lossless compression for deployment. Nulls are generated on
  the full core, then restricted to the task subgraph; graph-tool cross-checks our generators.
- **The goal stays out of the core.** In Papers A and B the waypoint and twist reach only the shared
  goal controller in `readout/`: u_goal is the obstacle-free teacher chain (or the twist-free linear law
  on the carrot's sin φ_c, cos φ_c, min(d_c, 2.5 m) and a constant) plus ĝ, a gradient-boosted-tree
  regression of e on goal features cross-fitted once over scene-block folds of teacher data. The
  command is u_goal plus W'x, with 2(N_DN + 1) trained parameters under HM-c, and every learned policy
  (IL-GRU, PPO-GRU, IL-N5, IL-N6, every H4 arm) is a residual on the same u_goal. PEN, PFN, FC2 and P1
  entries exist only in X3 and X4 configurations.
- **`teacher/` serves simulation and real data.** A global planner on the floor plan gives every
  controller a carrot 2.5 m ahead; the privileged MPPI planner on lidar-plane occupancy and agent
  states acts in the student's action space and labels simulated rollouts and, offline, real replay
  [@ross2011reduction]. y_free is its counterfactual chain along the logged trajectory, with its own
  warm start, previous command and smoothing state and y's MPPI noise draws (or a deterministic
  solver); walls and fixed furniture stay in its map, so "obstacles" means clutter and agents, online and
  offline. The primary H1 target is e⊥ = e − ĝ, with e = y − y_free. With the simulated DART noise the
  same teacher drives the phase-1 courses, whose H1 scenes hold only static obstacles crossing the scan
  plane, and no glass.
- **Baselines** share one tuning budget. `baselines/nav2/` is a released configuration (holonomic MPPI,
  lidar and sonar costmap layers, collision monitor, velocity smoother) [@macenski2020marathon;
  @macenski2023desks]. PPO-GRU [@schulman2017proximal] and IL-GRU come at matched trainable parameters
  and at standard size, with a variant on pooled flyvis outputs; IL-N6 separates front end from
  reservoir; the ESN reads the full N6 vector, the NG-RC its 64 leading principal components;
  DINOv2-small [@oquab2023dinov2] is the frozen-features reference; ViNT [@shah2023vint] or NoMaD
  [@sridhar2024nomad] is optional [verify: availability for our camera set-up].

### 2.2 Public and private parts

| Material | Location | Public at release |
|---|---|---|
| Pipeline code, ladder generators and validators, analysis, scorer | repository | yes |
| Base URDF (the navigating base and its sensors: frame origin, module positions, nominal sensor poses; primitive collision geometry, no meshes) | `sim/assets/base/base.urdf` | yes |
| Calibrated camera intrinsics and extrinsics, per-camera body masks | `private/robot/`, referenced by hash | never, unless the platform owner clears it |
| Per-camera pixel-to-column sampling matrix W (docs/05 section 2.3), body mask applied | `private/robot/` | as the substitute for extrinsics, if cleared |
| Input map, anatomical part (column assignment, viewing directions, kernels, LPi and Li unit parameters, VPN receptive-field bins, afferents, every edge onto a VPN, DN pool) | built at run time; hash committed | generator code and hash; eye-map-derived tables regenerated by the user |
| Input map, calibration part | `private/robot/` | hash only |
| Real replay benchmark (column samples, downsampled phase 1 frames, range sectors, labels) | Zenodo (section 4.4) | yes, after clearance |
| Recordings with people (phases 2 and 3) | encrypted volume | no |
| `references.bib` | repository | yes, after its `note` and `verified` fields are stripped |

The base URDF describes the navigating base (rev 0.4) and its sensors only; `sim/twin_import/`
loads it into the simulator (section 3.2), and code reads robot geometry and nominal sensor poses from
it. A change to the base is a new URDF, after which the twin checks run (section 5).

The input map is hashed in two parts: an anatomical part every rung shares and a calibration part
that would disclose the sensor layout. The benchmark stores columns in the eye frame (`eye_origin`,
docs/05), range in sectors and frames per camera, without extrinsics; if cleared, W lets users resample
frames onto the eye lattice, and otherwise conventional encoders are scored per camera. Open-loop
results and closed-loop simulation results reproduce from public material; real-robot results need the
platform.

### 2.3 Machines and links

```mermaid
flowchart LR
  subgraph WS["Workstation (x86_64, RTX PRO 6000)"]
    SIM["Simulator process<br/>sim/ + flybrain, lockstep"]
    UV["uv environment<br/>open loop, ladder, analysis"]
    TET["Tethered core process<br/>front end, core, readout"]
    MLF["MLflow server"]
  end
  subgraph ROB["[ROBOT NAME]"]
    RC["Research computer<br/>dedicated Orin or Thor<br/>containers: drivers, eye sampler,<br/>range encoders, onboard core (H5)"]
    CAM["Four base fisheyes<br/>ZED X One S, GMSL2"]
    PC["Platform computer, untouched<br/>ZED Box Orin NX (base cameras)<br/>base stack [verify: host]"]
    DRV["Drive controller<br/>command timeout"]
    PLC["L0 safety PLC<br/>independent"]
    SCN["Two nanoScan3<br/>safety scanners"]
  end
  RC -- "narrow link (UDP or zenoh):<br/>columns, range sectors, odometry;<br/>three velocities back" --- TET
  RC -- "velocity commands + heartbeat<br/>[verify: command interface]" --> DRV
  CAM -- "GMSL2" --> PC
  CAM -. "frames, read-only<br/>[verify: capture arrangement]" .-> RC
  SCN --> PLC -- "cuts drive power" --> DRV
  SCN -. "measurement data, read-only<br/>[verify: Ethernet output]" .-> RC
  RC -- "bags, run cards" --> MLF
  PC --- DRV
```

## 3. Environments

### 3.1 Project environment and execution modes

uv manages the project environment, on the Python version bundled with the chosen simulator [verify:
bundled version; the Isaac Lab 3.0 early-access notes list 3.12]. Core dependencies are numpy, scipy,
pyarrow, pydantic, PyYAML, torch and flyvis. Inside the simulator the core is installed with
`python.sh -m pip install --no-deps -e .` on the bundled torch, which the project environment matches
[verify]. Extras: `dev`, `genn`, `reference` (Brian2), `explore` (navis,
flybrains), `baselines` (ESN, NG-RC, DINOv2 features, IL-GRU), and `detection`, whose Ultralytics
detector and DR-SPAAM run as separate processes (section 7).

Four execution modes exist:

1. **Open-loop replay** (the rank tests of H1 and H2, and of H3 in Paper C). No simulator runs.
   `openloop/` runs the front end once per stream and condition, the ego-motion-only re-renders
   included, then each core instance on the cached output.
2. **In-process lockstep** (closed-loop simulation). The simulator steps physics and rendering, then the
   front end and core step one control period on the same GPU, deterministically.
3. **Tethered** (hardware-in-the-loop and early robot runs). The research computer runs the eye sampler
   and range encoders; 1,442 column values per frame (about 0.17 MB/s in 16-bit floats, docs/05), range
   sectors and odometry cross the narrow link, and three velocities return, with latency and jitter in
   every run card; no wired tether is used while the robot moves.
4. **Onboard** (H5). Front end, core and readout run on the research computer.

### 3.2 Simulator choice and pins

The eye sampler needs only calibrated intrinsics and lens distortion, so simulated cameras are generic
tiled cameras (Isaac Lab `TiledCamera`) set from measured intrinsics. The four base cameras are
fisheyes under the OpenCV fisheye (equidistant) model, which the tiled cameras must render (table). On
Isaac Sim 6.0.1 fisheye renders stop at 90.1 deg off the boresight, so the eye
sampler uses each camera only to 88 deg, in simulation and real data alike [design], and each camera's
body mask (docs/05) gives the robot's own pixels zero weight in both. One simulator version, chosen for
Isaac Lab stability and sensor needs, serves every condition, because H4 compares PPO and the frozen
core under one domain randomisation. A WP2 parity check may lower the docs/05 render resolution if the
column outputs, T4 and T5 responses to moving gratings included, stay the same.

The twin enters the simulator from the base URDF (`sim/assets/base/base.urdf`), which leaves out the
swerve modules' internal gear trains (40 mimic joints led by the continuous steer and drive joints,
which PhysX refuses). `sim/twin_import/` rewrites each remaining mimic coefficient in USD units and
turns each follower's drive off, because the URDF importer writes SI multipliers that PhysX reads as
degrees, and fails the import unless every follower tracks its leader (each leader moved alone to mid-range, every follower within 1 mm or 1 mrad after settling). The swerve
model, with its own inverse kinematics, acts on the eight steer and drive joints. On 6.0.1
renders of an identical stage differ from run to run (an unconverged RT denoiser), so twin-gate
statistics and any image statistic compared across runs use fixed render settings and repeated renders.

| Component | Pin | Status |
|---|---|---|
| Simulator, preferred | Isaac Sim 6.0.1 (Kit 110.1.2) with Isaac Lab 3.0, if Isaac Lab 3.0 runs on it; image by digest | [verify: Isaac Lab 3.0 on Isaac Sim 6.0.1], settled in the WP0 spike's first week |
| Simulator, alternative | Isaac Sim 6.1 with Isaac Lab 3.0 GA, if GA is available by November 2026; image by digest | [verify: Isaac Lab 3.0 GA date] |
| Simulator, fallback | Isaac Sim 5.1 with Isaac Lab 2.3.x; sonar by ray casting | WP0 decision |
| Lidar and sonar in parallel environments | ray casting against rigid capsule proxies on pedestrians; glass by per-sensor target lists (lidar passes, sonar reflects); RTX lidar and RTX Acoustic only for the single-environment check [@nvidia2026isaacsim] | [verify: rigid-mesh tracking in the pinned ray caster] |
| RTX lidar, single-environment check | Isaac Sim's shipped SICK nanoScan3 profile (275 deg at 0.1667 deg, 40 m); one RTX lidar per building-sized stage, since a second returns zero points without error, and an empty cloud is a failed run | WP0 spike |
| Fisheye tiled cameras | OpenCV fisheye distortion in Isaac Lab `TiledCamera` at the docs/05 render resolution; rendered field measured on the pinned release (90.1 deg off the boresight on 6.0.1) | [verify: fisheye support in tiled cameras] |
| ZED Isaac Sim extension | not in the pipeline; version 5.2.0 targets Isaac Sim 6.0.1 (Kit 110.1.2) and serves hardware-in-the-loop demonstrations only | decided |
| flyvis | pinned release and ensemble checksum [@flyvisrepo2024] | [verify: release tag] |
| GeNN | 5.4.0 [@gennteam2026release] | Orin support [verify], measured in E1 |
| NVIDIA driver and CUDA, workstation | versions recommended for the chosen simulator, with compute capability 12.0 support for GeNN | [verify] |
| Research computer | dedicated Jetson AGX Orin 64 GB [@nvidia2026jetsonorin]; Jetson AGX Thor if D3 selects it [@nvidia2026jetsonthor] | need (quote needed) |
| JetPack, research computer | 7.2.x or 6.2.3, chosen for the research stack | WP0 decision [verify by test] |
| ROS 2 | one distribution for the research stack, in containers; the workstation follows the simulator bridge | WP0 decision |
| ZED SDK | release for the research computer's JetPack, if it reads the cameras | [verify] |

WP0 records the simulator pair and the one-version rule in `docs/decisions/`.

### 3.3 Research computer, containers and safety in code

`containers/workstation/` wraps the simulator image with the core, `sim/` and GeNN for headless
campaigns; `containers/ros2/` holds the workstation's ROS 2 with Nav2 and the baselines;
`containers/research_computer/` is an aarch64 JetPack image with ROS 2, the scanner and sonar drivers,
the ZED SDK if needed, GeNN, the core and `robot/`.

The research computer is a dedicated Jetson AGX Orin 64 GB (or Thor), so the platform computers and
the base stack never host research software; any change there needs the platform owner's written
agreement. The narrow link decouples the two ROS 2 distributions, so no DDS traffic
crosses them. Week one checks read-only the platform facts that decide whether this works (section 8):
how the research computer receives the frames of the four base cameras, which the platform's ZED Box
Orin NX captures over GMSL2 (the four cables moved to a ZED Link Quad on the research computer for
trial windows, or an Ethernet stream from the base stack with no software change on the platform
computers) [verify: capture arrangement; ZED Link driver support for the ZED X One S]
[@stereolabs2026zedxone], scanner data over Ethernet, and the command and heartbeat path.

Safety is layered in code. L0 (safety scanners and PLC) is independent and never overridden; the drive
controller or the PLC, outside the research computer, stops the base when no valid heartbeat arrives
within 100 ms [verify: platform support], with a software watchdog in `robot/command_limits/` as the
first layer. Evaluation uses a fixed speed cap and counts every protective stop as a failure, which
`sim/safety/` models as an episode-ending logger, never a brake. Each trial type's safety configuration,
reviewed with the platform's safety responsible [verify: who], enters the run card as a checksum.

### 3.4 Engines, drive and time

GeNN compiles CUDA code when a model is built [@knight2018gpus], so each machine needs the CUDA
toolkit. We build PyGeNN from the 5.4.0 tag in the x86_64 and aarch64 containers, keep wheels outside
git, and cache generated code per model hash and compute capability (12.0 for the RTX PRO 6000
[verify], 8.7 for the Orin [@nvidia2026jetsonorin]). E1 measures GeNN on the Orin, which no GeNN
document names; if it fails there, `torch_csr` becomes the onboard engine (D3).

The front end, the LPi and Li units included, runs in torch at its native step of 5 to 20 ms (dense, but
on the 721-column lattice); the LIF core runs event-driven at dt = 1 ms with Shiu parameters, the 1.8 ms
delay and 2.2 ms refractory period rounded to two steps and checked against dt = 0.1 ms. Background drive
is a constant current by default; if the D1 regime check fails, `core/` switches every instance to
independent Poisson background or to afferent-only drive. If silencing the LPTC set lowers the
DNa01/DNa02 asymmetry by less than 50% [design] (gate (d)), `core/` can add a declared electrical
LPTC-to-DN coupling, identical in every instance [@haag2007integration; @wertz2008nonlinear;
@suver2016array], or H3 becomes a single dissociation. `interfaces/time_scaling` computes s in October
2026 from the registered T1 and T3 design distributions, which WP2 checks against the twin as a dated
amendment, and only resamples the input stream; readout filter, label-shift grid, command smoothing and
echo-state window stay in robot time. An October microbenchmark times one front-end step and one LIF step
on each machine before the engine design is fixed.

## 4. Data management

### 4.1 Sources, download and hashes

| Dataset or weights | Version and source | Licence | Use |
|---|---|---|---|
| male CNS [@berg2026sexual] | male-cns v1.0, Feather files under `gs://flyem-male-cns/v1.0/connectome-data/flat-connectome/` [@malecns2026download] | CC-BY 4.0 | main substrate |
| FlyWire FAFB [@dorkenwald2024neuronal] | v783, Zenodo 10.5281/zenodo.10676866; Codex [@flywire2026codex] | connectivity CC-BY 4.0; annotations under FlyWire terms [verify] | E1 engine check [@shiu2024drosophila]; Paper A replication (N7) with the docs/05 section 1.4 table: per-type majority signs; typing and columns [@matsliah2024neuronal] [verify: left optic lobe coverage] |
| BANC [@bates2026distributed] | v888, Codex or Dataverse [verify: download route] | CC-BY | X2 only (Paper D); optic-lobe coverage [verify] |
| Eye map [@zhao2025eye] | `reiserlab/eyemap_T4` at a pinned commit [verify] | GPL-3.0 | eye sampler; downloaded at run time, derived tables never committed |
| Male optic-lobe columns [@nern2025connectomedriven] | reiserlab repository at a pinned commit [verify] | [verify] | column-mapping cross-check |
| flyvis ensemble [@flyvisrepo2024] | `TuragaLab/flyvis`, pinned release and checksum [verify] | MIT | shared front end |
| DINOv2-small [@oquab2023dinov2] | pinned checkpoint and checksum | [verify: licence of the weights] | frozen-features reference |
| Ultralytics nano detector [@ultralytics2024yolo11] | release pinned at Paper C registration, with checksum [verify] | AGPL-3.0 | E10 camera comparator with tracker (Paper C), optional extra |
| DR-SPAAM [@jia2020drspaam] | `RWTHVision/2D_lidar_person_detection`, pinned commit | GPL-3.0 | E10 baseline (Paper C), optional extra |
| FROG [@amodeo2025frog] | pinned release | [verify] | E10 lidar detector evaluation at knee height |
| JRDB [@martinmartin2023jrdb] | registration | CC BY-NC-SA 3.0 | E10 evaluation only, never redistributed |

The simulator needs only the flat-connectome tables; `syn-points` is fetched only for column mapping.
`scripts/fetch_data.py` downloads into `raw/<dataset>/<version>/` and computes SHA-256; upstream
publishes no hashes [verify], so the first download writes the manifest, committed once a second machine
agrees, and any later mismatch stops the pipeline. neuPrint serves exploration only (token in
`NEUPRINT_APPLICATION_CREDENTIALS`); every query result a run uses, the WP1 audit included, is exported
to a hashed file. Downloads come only from these sources; the verification sweep
found a lookalike "flybrain-robot-bridge" repository that sends users to an executable.

### 4.2 Storage on the workstation

```text
/data/flybrain/                    location is the PI's choice; symlinked as data/ in the clone
├── raw/<dataset>/<version>/       files as fetched, read-only after the hash check
├── derived/<source-hash>/         signed count matrices, VPN-interface and core edge masks, task
│                                  subgraph, eye-map-derived tables (regenerated), input maps
├── frontend_cache/<map-hash>/     front-end and LPi/Li unit output per replay stream (ego-motion-only
│                                  re-renders included), condition and s
├── ladder/<rung>/<hash>/          instances with validator reports, changed shares, operating points
├── states/<run-id>/               DN-pool states (and RO-all subset states) for open-loop fitting
├── descriptors/<hash>/            task-independent metrics per instance
├── recordings/phase1/             teacher-driven empty-zone recordings (no people), source of the
│                                  benchmark frames; pilot/ holds the D2 real pilot session
├── recordings/phase2/, phase3/    recordings with actors or pets, encrypted volume
├── benchmark_staging/             release candidate of the real replay benchmark
└── mlruns/                        MLflow store
```

Volumes are in the docs/04 section 3 storage estimate. Instances regenerate bit-identically from source
hash, generator version and seed, and lesions are masks, so only recordings, tracker streams and
checkpoints need a backup; RO-all states are kept only for the instances docs/04 names.

### 4.3 Recordings, ethics phases and GDPR

Ethics work is phased (docs/01 section 13).

1. **Phase 1, no people.** Calibration by teleoperation; replay courses driven by the frozen teacher
   with the simulated DART noise and no core on the robot, in empty, closed and signposted zones, each
   re-driven along its logged trajectory (AMCL) with the movable clutter removed for I_ego, plus one
   pilot session on separate courses for D2 only. They form the real replay benchmark (H1 and H2 in
   Paper A, the H3 repeat in Paper C), with static obstacles only. A bystander procedure applies
   (signage, a pause when a non-participant enters, deletion of incidental frames) [verify: the UGent DPO
   confirms that phase 1 needs no DPIA].
2. **Phase 2, consenting adult actors** (T1 among walking people, E7-lite's declared actor variant,
   Paper B and C trials). Application (1) to the faculty's Commissie Ethiek en Datamanagement is filed
   in October with the bystander procedure and the DPO's legal basis; actors come from outside the PI's
   line of supervision unless the committee accepts staff.
3. **Phase 3, pets** (the small consented dog session, Paper C), after application (2) with an
   animal-ethics opinion or exemption [verify: route]: robot stationary or at crawl speed, dog leashed,
   owner present.

The DPIA covers phases 2 and 3. Their recordings stay on the encrypted volume, with a copy on UGent
research storage [verify: which service fits the DPIA], and never reach a cloud tracker; MLflow runs
locally for the same reason.

### 4.4 Benchmark release plan

The real replay benchmark (C3), which ranks feature substrates, conventional encoders included, against
structural nulls, goes to Zenodo with a DOI at the Paper A preprint; `benchmark/` holds its code. The
target is at least 3 h of phase 1 recordings, 20 scene blocks per condition and two building zones; the
datasheet states the actual size, the calibration shipped and that the scenes hold static obstacles
only. The record contains:

- downsampled raw frames per camera (for example 240 x 150) from phase 1, which has no people by design;
  any frame showing a bystander is deleted;
- compound-eye column samples in the eye frame, range sectors from lidar and sonar, odometry, IMU and
  the waypoint stream, and W if cleared (section 2.2);
- the clutter-free re-drive of every course (same trajectory, movable clutter removed), in the same
  formats, so that the ego-corrected statistic I − I_ego can be reproduced (docs/04 section 1.9 item 7);
- teacher labels: the command y, the counterfactual y_free, e = y − y_free, ĝ and the H1 target e⊥;
- degradation splits separating dropout patterns seen in training from held-out perturbations (one to
  three cameras masked, recorded out-of-distribution lighting, a held-out zone for texture), with
  scene-blocked lists [design; docs/04 defines the perturbations];
- the anatomical input-map hash with the script that rebuilds the map from public sources, and the
  generator version and seeds of every reference instance with its results;
- the CPU scorer (information retained after refit, ego-corrected, with the registered nominal adjustment, low-rank
  cross-modal transfer, robustness without refit), which accepts states or features from any substrate.

Full-resolution frames, phase 2 and 3 recordings, the calibration part of the input map and twin assets
stay out, and the release needs the platform owner's written clearance for the data, photos, videos,
dimensions and sensor layout shown [verify]. We recommend CC-BY 4.0; eye-map-derived content is rebuilt
by the user from `eyemap_T4` [verify: licence position of derived tables and column samples]. At each
paper Zenodo also receives code, configs, manifests, ladder seeds, validator reports, run cards and
metrics.

`scripts/release_check.py` keeps this path ready from WP0 (disclosure scan, bibliography scrub, licence
inventory), so neither stage of the docs/01 scoop response (before E3, the design with the E2
validators; after E3, a preprint within four weeks) waits for clean-up.

## 5. Testing and CI

| Tier | Content |
|---|---|
| Lint and disclosure (GitHub Actions, every push) | ruff, type check, gitleaks, guards against data files and files over 1 MB; a disclosure scan against a denylist held as a CI secret; nothing tracked under `private/`, no eye-map-derived table |
| Unit and parity (GitHub Actions) | loaders, signs (FlyWire per-type majority), raw counts, subgraph rule, hashing; rank-test, Deming, handicap-calibration, equivalence and outcome-precedence arithmetic; `torch_csr` on CPU against `brian2_reference` on the fixture at dt 0.1 and 1 ms |
| Invariance and golden (GitHub Actions) | the invariants below; eye-sampler, flyvis-wrapper, optic-lobe-unit and stimulus goldens |
| Benchmark (GitHub Actions) | scorer on a synthetic split with known answers; schema validation; disjoint splits |
| GPU (self-hosted runner, nightly) | GeNN build and parity, qRTF regression, identical front-end cache across rungs, a regime-check smoke run, one headless T1 episode and its ego-motion re-render with the twin; the twin checks on the base URDF: every mimic follower tracks its leader, every sensor moves with its link under a base displacement (a referenced vendor sensor asset with its own rigid body stays behind silently), each fisheye's rendered body mask matches its measured mask, and an empty RTX lidar cloud fails the run |

Invariance tests:

- **All rungs:** neuron identities, both input-map hashes, the VPN interface, receptive-field bins and
  DN pool are unchanged, and only core edges from VPN axons onward differ; each neuron keeps its
  in-strength per sign; counts travel with their edges; every rung and N9 form has a changed-share
  report.
- **N5, N2, N6:** N5 matches size, density, sign ratio and weight distribution before rescaling; N2
  permutes weights on the connectome's edge set; N6 has no core and projects all filtered VPN front-end
  currents to N_DN dimensions with one seeded matrix; the ESN reads the full vector, the NG-RC its 64
  leading principal components.
- **N1, N4, N4s:** degrees per sign are preserved and the rewired fraction exceeds a set minimum; N4 also
  keeps each neuron's shortest-path distance to the inputs and the DN pool, so no shortcut appears
  [@flyconnectomenulls2026repo], and N4s keeps each swap within its (sign, distance class, side) class.
- **N3c, N3t, N3s:** edges and weights are preserved per block: (hemilineage or neuropil plus
  superclass, sign, side) for N3c, with no connectivity-based type label; (presynaptic type,
  postsynaptic type, sign, side) for N3t; for N3s, the N3t blocks plus body side, VPN output edges
  swapped only within (VPN type, receptive-field bin, post type, side) and other columnar types within
  the declared column-offset window.
- **N9:** each (type, type, sign, side, column offset) block keeps the connectome's edge count, sampled
  pairs carry the block-mean count, a fixed seed gives an identical hash, and both forms reproduce the
  block totals.
- **N8 and REr:** random lesions are whole VPN types matched on neuron count (within 10%), out-strength
  and distance class to the DN pool; the connectome's 19 wiring-specific lesions are drawn as each
  instance's are; random afferents match on superclass, count and path length to the DN pool.
- **Goal exclusion and teacher:** no Paper A or B configuration gives a core neuron waypoint, twist,
  FC2, PEN, PFN or P1 drive; y_free keeps walls and fixed furniture, its own solver state and y's noise
  draws; ĝ is shared by every controller.
- **Subgraph, RO-all and operating point:** one anatomical node set for every rung (VPNs; neurons with
  at least 20% of their synapses in AOTU, the central complex, LAL, GNG, PVLP, PLP, AVLP, IPS, SPS, VES,
  WED, GOR or EPA [verify: male-cns ROI names]; the DN pool; short VNC loops), its share of effective
  VPN-to-DN weight reported against 80% [design]; no RO-all neuron within two synapses of an injection
  site; a priori targets, 16 evaluations per instance, the spectral radius a descriptor only
  [@churchland2026determinants], and the echo-state check under every T4 condition.
- **Robot time and exchangeability:** readout filter, label-shift grid, command smoothing and echo-state
  window are identical in robot time for s = 1, 3 and 10; the identity rewire gives bit-identical tuning
  and states to the direct path; seed counts are equal; any pilot instance can play the connectome.

Goldens check that a point source at a known direction drives the expected column, that a panorama
rotated by one column spacing shifts the pattern by one column, that camera seams (a cosine feather over
±5 degrees) show no gap or double count, that no camera is sampled beyond 88 degrees off its boresight,
that body-masked pixels carry zero weight and that the cameras cover about ±68 degrees of elevation
before the body mask (docs/05); also T4 and T5 direction
selectivity against the pinned flyvis reference (D1 criterion a), the LPi and Li units against their
hashed response to moving edges, and the stimulus controls (frame locking, grey surround, matched
luminance and motion energy). Goldens change only through a regeneration flag in a reviewed pull request.

CPU CI runs the URDF-level twin tests; tests that need the simulator run only on the self-hosted
runner [verify: Actions and runners enabled on the UGent GitHub]. Check scripts under Kit leave
through an explicit exit status, because on Isaac Sim 6.0.1 Kit catches a Python exception and still
exits 0 (seen on 6.0.1). The public export carries only the CPU workflows, because
pull requests from forks could run code on a self-hosted runner [verify: current GitHub guidance].

## 6. Experiment tracking and provenance

We recommend MLflow on a local server, so recordings with personal data never leave UGent
infrastructure (Weights and Biases is an option for simulation-only sweeps). Configs are YAML validated
by `flybrain/config.py`; `scripts/expand_sweep.py` writes one resolved config per run, hashed as SHA-256
of its canonical JSON. Each run card (YAML, in MLflow) records:

- **identity:** run id, paper, experiment, hypothesis, task, degradation condition and whether it was
  seen in training;
- **substrate:** connectome manifest hash, rung (and N9 form) and whether it holds the type-level slot,
  instance hash, generator version and seed, trainability rung, range encoding, readout, holonomic mode,
  s;
- **front end and interface:** flyvis ensemble checksum, optic-lobe-unit parameter and scale hash, both
  input-map hashes, receptive-field-bin, DN-pool and task-subgraph hashes;
- **operating point:** target-file hash, drive type, gain and background drive, per-superclass rates
  and in-band flag, raw spectral radius, echo-state result per condition;
- **teacher and readout:** teacher, y_free-chain and ĝ hashes, MPPI noise seed, DAgger round, ridge λ
  from the inner folds, label lag, handicap type and level where used, readout weight hash;
- **provenance:** config hash, git SHA and dirty flag, base URDF path and SHA-256, container
  digest, `VERSIONS.md` hash, hardware and power mode;
- **timing and cost:** engine, dt, qRTF percentiles and periods over budget, latency, link jitter and
  inference cost per control step (synaptic events or MACs; J where measured), never matched;
- **robot runs:** ethics phase, driver (teacher with DART noise, operator or controller), pilot-session
  flag, safety checksum, protective stops, recording and tracker hashes, notes;
- run seeds, output hashes, twin-gate status per simulated sensor, the OSF registration [@osf2026] [OSF
  link: created in WP0] and the frozen git tag.

At lodging (after D2, before the E3 main runs) the analysis code is tagged `prereg-v1`. The
registration hashes in the a priori targets; the smallest effect size of interest (SESOI), Δ = 0.2
times the gap from the N5 median to the best pilot rung median in R² (at least 0.01; 0.2 times the
N6-over-N5 gap if that gap is not positive); the type-level slot; the reliability cap; the minimum
target variance; the H2 floor (median pilot N1 and N3s instances) and the closed-loop floor (N1 and
the type-level rung); the handicap calibration; the leak checks and extended goal basis; the teacher
noise ceiling; the forecast; and the pilot scene and seed lists, which no confirmatory test uses. Any
remaining connectome-dependent choice is declared there, with a sensitivity run in which a random
pilot instance plays the connectome. Deviations go to `preregistration/deviations.md`.

The analysis modules implement the v0.4 statistics; docs/04 is the authority for each rule.

- `rank_test.py`: p = (1 + number of instances at least as good as the connectome) / (1 + K), ties
  against the connectome (mid-ranks for H2), minimum 0.01 at K = 99. `directional.py`: the closed-loop
  criterion (above the 80th percentile of N1 and of the type-level rung, K = 49 each); outside the band
  at the registered open-loop handicap level, each instance's drop from nominal beside it; episodes set
  by the 25% reliability rule.
- `leak_checks.py`: docs/04 section 1.9. (a) The refit DN-pool R² on the H1 target under T4.4 (all
  cameras grey) stays below 0.01, else Stage 1 is blocked. (b) The connectome's goal decoding from
  nominal DN states is tested against each confirmatory rung's median: above one by more than Δ, ĝ's
  goal basis gains the registered nonlinear basis in bearing and distance and the test runs once more;
  a second failure makes H1 against that rung "goal-confounded" (unresolved, reason stated). (c) I_ego,
  same degradation and nested CV, from the ego-motion-only re-render in simulation and the clutter-free
  re-drives on the robot: I − I_ego per instance is always the H1 statistic, the uncorrected I a
  secondary. It reports the teacher noise ceiling and the R² of e on goal features.
- `nominal_adjust.py`: the one rule of docs/04 E3 (for H2 with the within-modality R² as covariate), a
  leave-one-out Deming residual of I_deg on I_nom within the rung's 5th to 95th nominal percentile
  (error ratio from the D2 test-retest reliability), quadratic as sensitivity. Outside the band
  `nominal_matched.py` ranks I_deg after the registered handicap brings the higher-nominal side to the
  other's level (a connectome above the band to the rung median; below it, each rung instance to the
  connectome's level), once the D2 null calibration passes both ways (highest-nominal pilot instances
  down to the median, median instances down to a low pilot level; each must average a percentile of
  0.5 ± 0.1 [design]). The nominal percentile accompanies every result.
- `equivalence.py`: the 90% interval of D against ±Δ, and the paired-difference reliability rule,
  keyed to max(null SD, Δ).
- `outcomes.py`: one class per confirmatory rung, by precedence: above (Holm p ≤ 0.05 and D ≥ Δ);
  significant, below the SESOI; equivalent; inferior (90% interval below −Δ, or a descriptive
  lower-tail rank p ≤ 0.05; N4 diagnoses shortcuts); unresolved, only if no other class holds at the
  reliability cap. It writes the abstract from the per-rung vector (docs/01 section 11, the inferior
  skeleton included), rules out "confirmed" when only N1 remains, adds the robotics sentence (the
  closed-loop no-refit pSPL drop under held-out camera loss for the connectome, IL-N6, IL-GRU and the
  best reference substrate; Nav2 separately), adds "[and on FlyWire]" only if FlyWire passes its own
  gates (a) to (d) and reaches the same classes, and keeps "navigation" in the title only if the
  closed-loop criterion holds. At D2 it forecasts the classes over a registered prior on z (0 to 3)
  from pilot null spreads and paired noise, never the connectome's pilot z, with the probability that
  dI_N6 ≤ Δ; if a rung's forecast probability of "unresolved" exceeds 0.5, the design is revised
  before lodging.
- `ladder_gap.py`: G_r when the connectome-over-N5 gap exceeds Δ and, in every branch, the axis from the
  N5 median to I(N6) with each rung median and the connectome on it. `core_value.py`: dI against N6 and
  the best reference substrate. `proxy_check.py`: the Spearman correlation over N1 and type-level
  instances, centred per rung and disattenuated by both reliabilities. `regime_report.py`: a rung with
  more than 10% out-of-band instances differs in dynamical regime.
- `select_robot_null.py` fixes the median type-level-rung and N5 instances before the first real trial.
  `sim2real.py` fits the H4 mixed model (seed nested in arm; twin score as a covariate unless a
  contrast's arms lie within 0.1 in twin pSPL), applies the three-level attribution ("connectome" if the
  core's drop beats both IL-N5's and IL-N6's, "frozen reservoir" if it beats IL-N6's but not IL-N5's,
  otherwise "the frozen flyvis front end") and sizes Paper B's trials.

## 7. Licences

We recommend Apache-2.0 for the code (explicit patent grant; MIT is the simpler alternative) and CC-BY
4.0 for docs, figures and benchmark data; the PI decides, with UGent tech transfer [verify].
`THIRD_PARTY_LICENSES.md` lists every dependency, dataset, weight file and asset with its licence.
`CITATION.cff` names Francis wyffels [verify: ORCID] and adds Paper A and the benchmark DOI at preprint.
Licences per component are in docs/02; the treatment groups are:

| Group | Examples | Treatment |
|---|---|---|
| Core dependencies | numpy, scipy, torch, flyvis (MIT), neuprint-python (BSD-3-Clause), GeNN (LGPL-2.1), Isaac Lab (BSD-3-Clause, `sim/` only) | declared in `pyproject.toml`; LGPL libraries installed separately and unmodified |
| Optional extras | Brian2 (CeCILL 2.1), Brian2CUDA (GPL-3.0), navis (GPL-3.0), flybrains, graph-tool (LGPLv3, test cross-check), DR-SPAAM (GPL-3.0), Ultralytics (AGPL-3.0) | never imported by `flybrain/`, never vendored; the Ultralytics detector (with its locally built TensorRT engine) and DR-SPAAM run as separate processes |
| Pretrained weights | flyvis ensemble (MIT), DINOv2-small [verify: licence], Ultralytics nano model (AGPL-3.0), DR-SPAAM checkpoints [verify], ViNT or NoMaD [verify] | fetched by script with checksums, never in git |
| Downloaded data | male-cns v1.0, FlyWire v783, BANC v888 (CC-BY); eyemap_T4 (GPL-3.0); JRDB (CC BY-NC-SA 3.0, evaluation only); FROG [verify] | fetched by script, never in git; eye-map-derived tables regenerated at run time [verify: licence position of derived tables] |
| Proprietary runtimes | Isaac Sim Kit runtime (NVIDIA Additional Software and Materials License), ZED SDK (EULA) | installed from the vendor; images containing them never go to a public registry; the NVIDIA Omniverse licence is read and accepted for UGent before any headless campaign, because headless Kit runs set `OMNI_KIT_ACCEPT_EULA=YES`, which bypasses the prompt without accepting the licence (nobody on the platform side has read it yet) |
| Platform material | calibration and body masks, photos and videos of the base | under `private/` or on encrypted storage; published only with the platform owner's written clearance [verify] |

Before the Paper A export is released, `scripts/release_check.py` and a manual list confirm the
disclosure scan, no platform figure without clearance, the stripped `references.bib`, a docs/07 with
only findings and resolutions, nothing from `private/`, a complete `THIRD_PARTY_LICENSES.md`,
flywire.ai terms that allow the release [verify], and
clearance for every figure, video and dataset field that shows the platform.

## 8. First-week checklist

The checklist covers the workstation and paperwork; the platform computers stay untouched.

- [x] Create the working repository (29 September 2026) and push the plan (v0.4 and v0.4.1 as
      separate commits).
- [ ] Protect `main`; add the CPU
      workflow and the disclosure guard [verify: Actions and runners enabled on the UGent GitHub].
- [ ] Record `nvidia-smi` (including the card count), RAM and free disk [verify: free space against the
      docs/04 section 3 storage estimate]; install Docker with the NVIDIA Container
      Toolkit, and uv.
- [ ] Have the NVIDIA Omniverse licence read and accepted for UGent before the first headless run
      (section 7).
- [ ] Simulator spike, first week: install Isaac Sim 6.0.1 and check whether Isaac Lab 3.0 runs on it
      (tiled cameras, parallel environments, PPO) [verify]; if it does not, pull the Isaac Sim 6.1 image
      by digest and check the Isaac Lab 3.0 GA status [verify]; keep 5.1 as the fallback; render one fisheye tiled camera headless [verify: fisheye support in tiled
      cameras] and measure its rendered field against the 90.1 deg limit found on 6.0.1; import the
      base URDF and run the mimic check; stand up the nanoScan3 RTX profile
      on a building-sized stage and check that one RTX lidar returns a non-empty cloud and whether a
      second still returns none;
      ray-cast lidar and sonar against capsule proxies on walking pedestrians in 64 environments; log
      throughput.
- [ ] Run `uv sync --extra dev --extra genn --extra reference` and the CPU tests.
- [ ] Fetch male-cns v1.0 (simulator subset), FlyWire v783, the pinned flyvis ensemble and eyemap_T4
      (run-time download, not committed); verify hashes on two machines; commit the manifests.
- [ ] E1 smoke test: `brian2_reference` and GeNN on FlyWire v783 at dt 0.1 ms, sugar-neuron stimulation
      read out at MN9 [@shiu2024drosophila]; `torch_csr` on the male-CNS fixture; the flyvis ensemble on
      a moving grating. Start MLflow and check the run card.
- [ ] Platform facts, read-only, with the platform owner, starting from the base URDF (rev 0.4),
      which settles sensor models, poses and scan heights; what it leaves open: whether the nanoScan3
      (Pro I/O variant) streams measurement data to `sick_safetyscanners2` over Ethernet [verify];
      which platform computer hosts the base stack [verify]; how the research computer receives the
      base cameras' frames [verify: capture arrangement]; the command interface and a drive-controller
      timeout or PLC heartbeat [verify]; the field sets per speed band and travel direction, lateral
      and backward included; the sonars' interface (analog 0 to 10 V, through an ADC) and their beam
      angle, range and rate [verify]; whether the bumper switch states are readable [verify].
- [ ] With the platform owner, record one image per base camera on the robot (stationary, no people) to
      measure each fisheye's unobstructed field and body mask before the input map is built [measure].
- [ ] Requests: a quote for the research computer (Jetson AGX Orin 64 GB developer kit); written
      clearance from the platform owner for photos, videos, dimensions and sensor layout in papers,
      preprints and the benchmark (frames and W included), and for naming the base "a four-wheel
      swerve-drive (holonomic) base"; robot windows; ethics application (1); the OSF project draft;
      the arXiv watch.

## 9. Initial GitHub issues and milestones

Milestones follow docs/01 section 10, dated by the PI-day ledger of docs/04 section 3: WP0 setup
(2026-10-31); WP1 and D1 (2026-11-30); WP2 minimal twin (2027-01-31); WP3 front end and ladder
(November 2026 to early February 2027); D2 pilot (2027-02-28); Stage 1 lodging (mid-March 2027); WP4
Paper A simulation, WP5 real replay and E7-lite, and D3 onboard route (2027-05-31); Paper A submission
(end of July 2027); WP6 with Paper B (H4, H5; RA-L, end of November 2027) and Paper C (H3, E6-C, E10;
RA-L, end of April 2028); WP7 optional work (Paper D). A decision milestone closes when its record is
merged in `docs/decisions/`.

| # | Issue | Milestone | Done when |
|---|---|---|---|
| 1 | Scaffold, pre-commit, CPU CI, disclosure guard; the base URDF under `sim/assets/base/` (in place) | WP0 | CI passes |
| 2 | Licence files, `THIRD_PARTY_LICENSES.md`, `CITATION.cff`, `release_check`; Omniverse licence accepted for UGent | WP0 | PI choice committed |
| 3 | Simulator pair (6.0.1 if Isaac Lab 3.0 runs on it, else 6.1, fallback 5.1), fisheye tiled cameras, ray-cast spike in 64 environments; the 6.0.1 problems re-checked (fisheye field, one RTX lidar per large stage, mimic joints) | WP0 | decision record with throughput and each problem's status |
| 4 | Research computer, JetPack and ROS 2 distribution; narrow-link specification | WP0 | decision record; quote requested |
| 5 | Platform facts beyond the base URDF (rev 0.4): scanner Ethernet output, base-stack host, camera capture, sonar interface, command interface, command timeout, field sets | WP0 | facts record; platform computer untouched |
| 6 | Data fetch and manifests (male-cns v1.0, FlyWire v783, flyvis; eyemap_T4 at run time) | WP0 | hashes match on two machines |
| 7 | Run cards and MLflow | WP0 | complete test card |
| 8 | Ethics application (1), DPO legal basis, clearance request, robot windows | WP0 | filed; blocks phase 2 |
| 9 | OSF draft; weekly arXiv watch with the staged scoop response of docs/01 | WP0 | link and first log |
| 10 | `brian2_reference`; Shiu replication on FlyWire v783 | WP1 | E1 engine criteria met |
| 11 | Loaders for male-cns v1.0 and FlyWire v783: signs, counts, superclasses, FlyWire mapping table, reconstruction-edge sets [@kopel2026preregistered], task-subgraph rule | WP1 | counts match release notes; subgraph hash and weight share |
| 12 | First-week VPN-input audit (DN-projecting VPN types, H3 targets, LC10a: flyvis, missing optic-lobe and core inputs); path weights LPTC to DNa01/DNa02, S0 to DNp01 and MDN; N5, N1, N3s generators; floor report | WP1 | tables in the D1 note |
| 13 | `core/`: `torch_csr`, GeNN on both machines, rate shadow, drive variants, October microbenchmark | WP1 | parity and qRTF on both machines |
| 14 | `frontend/`: flyvis ensemble, LPi and Li units, VPN interface with receptive-field bins; s fixed analytically in October | WP1 | goldens pass; s recorded |
| 15 | D1 criteria (a) to (e) with stimulus hygiene; gate (b) over the unit-scale grid, with and without the added units; gate (d) with the LPTC sub-check; regime check; gates (a) to (d) on FlyWire | WP1 | criteria fixed in docs/04 before the run |
| 16 | D1 report: engine, circuit and regime gates; floor table and type-level slot; label lag | D1 | record merged |
| 17 | Bench latency (one ZED X One S fisheye on the research computer, LED, logic analyser), by mid-December | WP1 | latency-budget rows filled |
| 18 | Swerve twin from the base URDF (mimic correction and check) with HM-c and HM-d commands; system identification on the real base | WP2 | twin reproduces logged responses |
| 19 | Minimal sensor bring-up: the four base fisheyes, both nanoScan3, the sonars; intrinsics and extrinsics against the base URDF's poses, in an empty room | WP2 | calibration in `private/`; twin-gate data |
| 20 | Sensor twins: fisheye tiled cameras with body masks, ray-cast lidar, render-resolution parity; sonar and glass before E6-A | WP2 | gate thresholds registered |
| 21 | T1 scenes: carrot, walking humans [@xia2026navisaaclab], rigid movers, passage width, L0 logger, latency injection, dropout augmentation, ego-motion re-render; s checked on the twin | WP2 | E3 smoke run; s amendment dated |
| 22 | `frontend/eye_sampler`; input-map freeze in two hashed parts | WP3 | goldens pass; stable hashes |
| 23 | Range encoders RE0, RE1 and RE2 (REr for Paper C); config schema that keeps goal and twist out of the core | WP3 | validators and goal-exclusion test pass |
| 24 | `ladder/` (E2): the remaining rungs, N6 and N8; rescaling; subgraph restriction; operating point; echo-state check | WP3 | invariance and exchangeability suites pass |
| 25 | `readout/` and `teacher/`: goal controller with ĝ, readouts, nested CV, handicap, sanity checks; MPPI teacher (HM-c, lidar-plane occupancy) with the y_free chain; DAgger; teacher-driven recording | WP3 | teacher frozen and hashed |
| 26 | `descriptors/`; `esn`, `ngrc`, `dinov2_features`; `il_gru` with its flyvis variant; IL-N6; `reactive` | WP3 | run on the pilot replay |
| 27 | D2 pilot on simulated replay and the real pilot session: SESOI, reliability, target variance, noise ceiling, leak checks, handicap calibration, floors, closed loop at two values of s, forecast, random-instance sensitivity; OSF lodging | D2 | registration lodged |
| 28 | Phase 1 replay recordings, teacher-driven with DART noise (no core on the robot): at least 3 h, 20 scene blocks per condition, two zones, the pilot session before D2; clutter-free re-drives for I_ego; label-only checks | WP5 | replay frozen and hashed |
| 29 | `benchmark/`: schema, splits, scorer, datasheet, frames, W if cleared, a conventional-encoder result, Zenodo draft | WP5 | scorer tests pass; clearance on file |
| 30 | Nav2 configuration and E7-lite (connectome, median type-level-rung instance, N6, Nav2; one environment; 15 trials each; static clutter, actors as a declared variant) | WP5 | E7-lite results logged |
| 31 | Body masks: one image per base fisheye on the robot; each camera's unobstructed field and mask measured (reproduced in the twin under issue 20) | WP0 | masks in `private/robot/` before the input-map freeze (issue 22) |

Issues for E3, E4 and E6-A open when D2 passes, with the docs/04 protocols as their bodies. Paper B
issues open at D3: PPO-GRU, the H4 2 x 2 with the IL-N5 and IL-N6 arms and three seeds per arm on the
robot, X1, E8 (H5) and the subgraph's open-loop I_deg against the full core before deployment. Paper C
issues open after the Paper A submission: E5 (loom set against the lobula plate tangential cells,
whole-type random lesions, the same lesions on 39 instances each of N1 and N3s; a single dissociation if
the gate (d) sub-check fails), E6-C (RE1, RE2 and REr; glass and low obstacles) and E10 (the tracked
Ultralytics detector on rectified perspective crops of the full-resolution fisheye frames, with
box-expansion time-to-contact, DR-SPAAM, late fusion, the single-type LPLC2
model; denser tiling, the pet-proxy carrier, the dog session under ethics application (2)). Paper D
work (X2, X3, X4, E12, HM-d) opens only when chosen. The docs/01 descoping order maps onto separate
issues or configs, so a cut closes an issue instead of editing shared code.
