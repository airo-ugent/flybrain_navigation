# Materials, data, compute and access

Status: Plan v0.4.1, 2026-09-29: v0.4 (revised after three internal review rounds; design frozen for PI revision) with the platform update.

This document lists everything the plan in [docs/01-research-plan.md](01-research-plan.md) needs to
run, from the robot to the access requests. Compute, storage, robot time and PI days are costed once,
in [docs/04-experiment-protocols.md](04-experiment-protocols.md) section 3. This document names the
machines, storage and bookings behind those figures and states no totals of its own (section 3). Each
item carries a status, the experiment (E), work package (WP), decision (D) or paper it serves, and notes
on version, licence and price:

- **have**: in hand and confirmed;
- **need**: to acquire, create or request;
- **verify**: believed in hand or true, but not yet confirmed;
- **optional**: used only if a descoping rule or a later decision keeps it.

Papers follow docs/01 section 11: Paper A (E1 to E4, E6-A, E7-lite and the real replay benchmark),
Paper B (the E7 2 × 2 and E8), Paper C (E5, E6-C, E10 and the dog session) and the optional Paper D
(E9, X2 and X3 in E11, E12 and the skin). Prices follow section 9. Protocols are in
[docs/04-experiment-protocols.md](04-experiment-protocols.md), the sensor-to-neuron tables in
[docs/05-interface-spec.md](05-interface-spec.md), and the repository layout, containers and data
folders in [docs/06-repo-blueprint.md](06-repo-blueprint.md).

## 1. Robot platform, research computer and sensors

The robot is a four-wheel swerve-drive (holonomic) base, [ROBOT NAME]. The L0 safety layer (the SICK
safety lidars plus the safety PLC) runs independently of the connectome controller and is never
overridden. The research stack runs on a dedicated computer of its own, so the platform's computers and
base stack are never reflashed or modified.

| Item | Status | Purpose | Notes |
|---|---|---|---|
| Base [ROBOT NAME] | have | All real-robot work; digital twin | Unpublished platform with third-party IP interests. Every base figure in this plan comes from the base URDF (`sim/assets/base/base.urdf`, revision 0.4), which supersedes earlier platform documents where they disagree. Frame base_link: origin at floor level in the centre of the rectangle through the four wheel centres, +x forward, +y left, +z up (REP 103). Footprint 0.727 × 0.632 m (outer bumper plates); ground clearance 9.5 mm; turning envelope 0.852 m in diameter for the base. Design maximum travel speed 0.4 m/s. Mass 125 kg or about 150 kg (two platform figures, not yet reconciled [verify]). The base URDF is public: the navigating base and its sensors, with primitive geometry and no meshes (section 6). Runtime per charge [verify]. Auxiliary power for the research computer [verify: rail voltage and capacity]. Access windows are booked with the platform owner (section 3.3). |
| Platform computer (ZED Box Orin NX in the base) | have | The base stack and the cameras' native capture | The base's Stereolabs ZED Box Orin NX takes the four base cameras over GMSL2. Whether it hosts the base stack [verify]. Its JetPack, carrier-board support packages and software stay as installed; no research software runs on it, and it is never touched. How the base stack accepts external velocity commands [verify: interface and protocol]. |
| Research computer | need (WP0) | E1 bench readings (October to November 2026), the teacher-driven phase 1 courses, E8 (H5), every onboard run and recording | Default: a dedicated Jetson AGX Orin 64 GB developer kit (2,048 Ampere CUDA cores, compute capability 8.7, 64 GB, 204.8 GB/s, 15 to 60 W) [@nvidia2026jetsonorin]. Alternative: a Jetson AGX Thor developer kit (Blackwell GPU with 2,560 cores and MIG, 128 GB at 273 GB/s, 40 to 130 W, JetPack 7 with CUDA 13.0) [@nvidia2026jetsonthor]. WP0 chooses; if the Orin is bought, a Thor follows only if D3 (May 2027) selects it. Bought or borrowed; mounting, a DC supply from the base and a 2 TB NVMe for recordings belong to the item. Prices in section 9. |
| Camera capture for the research computer | verify | L1 eye sampler; recordings | The four base fisheyes feed the ZED Box Orin NX over GMSL2, two per port group, at 1920 × 1200 and 60 fps. Two ways bring the frames to the research computer, and WP0 chooses by test: move the four cables to a ZED Link Quad capture card on the research computer for trial windows [verify: cables can move; ZED Link driver support for the ZED X One S], or have the base stack stream the frames to the research computer over Ethernet without software changes on the platform computers [verify]. Whether the base stack uses the cameras [verify]. ZED Link support on Thor [verify]. The driver follows the L4T release [verify]. A capture card: quote needed. |
| Swerve modules | have | Twin; HM-c (HM-d only if Paper D needs it) | Four swerve modules, each with a drive motor and a steer motor (eight motors). Steer axes at x = +/-0.200 m and y = +/-0.2475 m (0.400 m between the front and rear pairs, 0.495 m between the left and right pairs); wheel radius 0.0508 m (tread 33 mm wide); drive reduction 75/14 = 5.36:1, steering reduction 18.75:1. Per module an encoder on the drive train (it reads the drive rotor 1:1, not the wheel) and an absolute encoder on the steer axis. Command path from (vx, vy, omega) through the motor controllers to the modules [verify]. Steering-rate limits and module-flip logic are measured by system identification (section 3.3) and copied into the twin. Isaac Sim has no swerve template. |
| Safety PLC | have | L0 in every real-robot session | Takes the protective-field outputs of both scanners and gates drive power independently of the platform and research computers. Model and vendor [verify]. WP0 reads the fitted field sets (section 8). |
| Command-timeout watchdog | verify | L0 support in every real-robot session | The drive controllers or the safety PLC zero motion when no valid command heartbeat from the research computer arrives within 100 ms, so a hung research computer cannot keep the base moving. Whether the motor controllers offer a command timeout [verify]; otherwise a heartbeat monitored by the safety PLC, configured by the platform's safety responsible [verify: who]. The software watchdog on the research computer stays as the first layer. The stop is tested at the start of each session day by cutting the command link [design]. |
| Emergency stops | verify | L0 | On-body and wireless e-stops wired to the PLC [verify: fitted]. |
| SICK safety lidars (2) | have | L0; AMCL pose; teacher occupancy (driving the phase 1 courses; offline labels); RE1 and RE2 (E6-A); REr (E6-C); Nav2; DR-SPAAM (E10) | Two SICK nanoScan3 (NANS3-CAAZ30AN1, a Pro I/O variant without system plug) at the front-left and rear-right corners, diagonally opposed, hanging optics-down, with the scan plane at z = 0.197 m, which every real H1 obstacle must cross (section 2). Each has a 275-degree aperture with its 85-degree blind sector pointing into the body, and the two union to a 360-degree scan; 0.17-degree resolution at 33 Hz (30 ms cycle); protective-field range 3.0 m, warning-field range 10 m; measurement range 40 m (data sheet) or 27.4 m (operating instructions; 8.7 m at low remission). A slot in the base shell (z 0.169 to 0.221 m) leaves the scan planes free. `sick_safetyscanners2` covers microScan3, nanoScan3 and outdoorScan3; whether the Pro I/O variant streams measurement data over Ethernet, and whether the research computer can receive it alongside the base stack [verify]. Isaac Sim 6.0 ships a nanoScan3 RTX lidar profile (275 degrees at 0.1667 degrees, 1,651 points, 40 m, 903 nm against SICK's 905 nm), which the single-environment sensor check uses. On a building-sized stage (about 2,000 meshes) a second RTX lidar returns zero points without an error (seen on Isaac Sim 6.0.1), so the check keeps one RTX lidar on such a stage at a time and never accepts an empty cloud; campaigns use ray casting (section 4). |
| Ultrasonic sonars (8) | have | RE1 and RE2 (E6-A); REr and the glass condition (E6-C); Nav2 range layer | Eight ultrasonic sonars with analog 0 to 10 V output, transducer faces at z = 0.0385 m, one per bumper segment (headings 0, +/-45, +/-90, +/-135 and 180 degrees: side midpoints and corners), each looking out through a 30 mm bore in its bumper plate. Beam angle, range and rate [verify: SICK data sheet]. The analog output needs an ADC to reach the research computer [verify: interface]; readable by the research computer [verify]. Campaigns use ray casting with per-sensor target lists (sonar reflects from glass, lidar passes). The Isaac Sim 6.x RTX Acoustic sensor (fidelity undocumented) [@nvidia2026isaacsim] serves only the single-environment sensor check and is absent in the Isaac Sim 5.1 fallback. |
| Base fisheye cameras: ZED X One S with the 1.38 mm fisheye lens (4) | have | L1 eye sampler (every experiment); frames of the real replay benchmark (C3); the Paper C detector (E10) | Stereolabs ZED X One S (SKU ZED-414012): AR0234, 1/2.6 inch, 2.3 MP, global shutter; 1920 × 1200 at up to 60 fps; GMSL2 with power over coax [@stereolabs2026zedxone]. Field of view 204 × 137 degrees (218 diagonal). Rectified model from Stereolabs' Isaac Sim extension: f = 460 px, principal point (960, 600), OpenCV fisheye (equidistant) coefficients (0.07, 0.0061, -0.0018, -0.00037); the fisheye is the only ZED lens with a stated projection model. EUR 429 plus EUR 49 for the lens (Belgian store, 17 September 2026). Poses in base_link at the enclosure front face (image plane 5.8 mm behind it; entrance pupil unknown): C01 front (0.325, 0, 0.246) m facing +x, C02 rear (-0.334, 0, 0.246) m facing -x, C03 left (0, 0.284, 0.246) m facing +y, C04 right (0, -0.284, 0.246) m facing -y; all level, roll 0 assumed until a calibration image fixes it. Each looks out through a 26 × 20 mm window in the base's upper shell (z 0.221 to 0.300 m), hence the body masks below. Capture mode: 1920 × 1200 at 60 fps, area-downsampled for the eyes; the detector uses rectified perspective crops of the full-resolution frames [design]; a binned 120 fps mode only for the latency variant (docs/05) [verify: offered on the S]. |
| IMU (in each ZED X One S) | have | Body-twist estimate (docs/05 section 5.1); odometry fusion | A 6-axis IMU: 3-axis accelerometer (16-bit, up to 12 g) and 3-axis gyroscope (16-bit, up to 1,000 deg/s), both at 200 Hz [@stereolabs2026zedxone]. Which unit, or a fusion of the four, is a WP3 choice. Noise and bias come from a static recording in the twin fidelity gate. A base IMU is listed in the platform's sensor inventory with part and location to be decided and is absent from the base URDF [verify: fitted]. |
| Bumper contact switches (16) | have | Contact logging on real trials, alongside the external tracker | Eight bumper segments (four straight, four corners; straight segments travel 6 mm inward, corners 10 mm), each with two inductive switches (4 mm range). Inverse sense: at rest no target is under a switch and pressing brings it in, so a lost switch or cable reads "not pressed" and a clean log does not prove no contact; each segment is pressed once at the start of each session day [design]. Switch states readable by the research computer [verify]. |
| Floor localiser | optional [verify: fitted] | Not used; at most a pose cross-check for AMCL | Under the base plate, 40 mm above the floor, with a field of about 7 × 5 cm; it localises against floor texture with a map and needs a pose estimate. Provisional on the platform: whether it stays is unresolved. |

**Field of view.** Four fisheyes at 90-degree spacing and 204 degrees horizontal put every horizon
direction in two cameras' fields, and near objects shift between them by parallax (projection centres
0.28 to 0.33 m from the base centre). Each eye column therefore samples the camera whose boresight is
nearest in angle, with a cosine feather over +/-5 degrees around each seam (45 degrees from both
adjacent boresights), and a camera is used only up to 88 degrees off its boresight, in simulation and
real data alike, because the simulator renders the fisheye only to 90.1 degrees (section 4) [design].
Under loss of one camera its columns go to the two neighbours up to 88 degrees, and the thin wedge
around the lost boresight beyond that takes the grey value. Level, with 137 degrees vertical, the
fisheyes cover about -68 to +68 degrees of elevation of the eye's -90 to +90 degrees before the body
mask, so the dorsal field with the ceiling cues for the compass (X4, Paper D) is largely covered by
the fitted cameras; the remaining deviation is declared in
[docs/05-interface-spec.md](05-interface-spec.md).

**Body masks.** Each camera gets a fixed body mask, measured from images on the robot and reproduced in
the twin: robot pixels carry zero weight, and columns covered only by masked pixels take the grey value.
WP0 (October 2026) records one image per base camera on the robot to measure the unobstructed field
before the input map is built [measure]. Renders estimate that robot geometry within 150 mm fills 22%
of each fisheye's rendered field with box geometry, and 73% (front, C01), 40% (rear, C02) and 54%
(sides, C03 and C04) with the detailed base shell, rendered from the enclosure front face; the real lens stands
13.9 mm further out and its entrance pupil is unknown, so the renders may overstate the loss.

**Robot network and command path.** The research computer, the platform computers and the safety PLC
share an isolated robot network [verify: current set-up]. The research computer reads the cameras
(through the capture path WP0 chooses), the scanners' measurement data, the sonars and
the bumper switches, and sends (vx, vy, omega) to the base's command interface [verify]. It has no
write access to the PLC configuration or to the platform computers. Core-to-robot traffic uses a
narrow protocol (UDP or zenoh): column values, range sectors and odometry in, three velocities out.
The workstation's ROS 2 distribution can then follow the Isaac Sim bridge without matching the
research computer's. In the tethered option of D3,
the eye sampler and range encoders still run on the research computer, only their values cross a
Wi-Fi 6E link (well under 1 MB/s), link latency and jitter enter every run card, and no wired tether is
used while the robot moves.

## 2. Measurement, ground truth and test-environment equipment

| Item | Status | Purpose | Notes |
|---|---|---|---|
| External ground-truth tracker | need (chosen in WP0, installed before the phase 1 approach recordings in February 2027) | Agent tracks for the offline teacher and time-to-contact on phase 1 approach events; human clearance and time-to-contact on every trial with agents (H4, E10 and the dog session; E7-lite only in its declared variant with actors) | An externally mounted, calibrated 2D or 3D lidar on a tripod, or a ceiling camera, covering the trial area, with an automatic tracker; manually verified on a pre-specified subset. Robot-lidar tracks are a cross-check only, since DR-SPAAM is a baseline. Time-synchronised by chrony or PTP. The looming trolley and the pet-proxy carrier carry a tag or marker. Alternatives: motion capture where the volume allows; UWB tags as a fallback, with their error reported. Models and tracking software [verify]; quote needed. |
| Robot pose ground truth | have (sensors); need (map) | Success, progress and SPL on real trials; the carrot for the teacher-driven phase 1 courses; offline teacher labels for the real replay | AMCL on a prebuilt map from the two nanoScan3 safety lidars, through Nav2 [@macenski2020marathon]. The error is checked against surveyed floor markers in each environment and reported. The floor localiser, if it stays, serves at most as a cross-check [verify: fitted]. "Lidar off" removes lidar from the controller, never from ground truth. |
| Floor markers | need | AMCL check; start poses and waypoints | Tape grid and tape measure; negligible cost. |
| Latency rig | verify (needed by mid-December 2026) | Latency budget of docs/05: bench measurement in WP1, robot measurement in WP5; the latency ceiling on s (docs/04 E1) | An LED in camera view driven by a timestamped trigger, a logic analyser or oscilloscope on the command output [verify: available], and chrony or PTP clock synchronisation. The bench set-up is one ZED X One S fisheye on the research computer; the robot measurement uses the capture path WP0 chose (section 1). It covers capture and delivery, eye sampler, sync period, core pathway, readout filter, link and swerve steering response; simulation injects the measured distribution. |
| External DC power analyser or logger | need (by the E1 bench day) | E1 bench (energy per frame of YOLO11n against the task subgraph); E8 (H5); calibration of the INA3221 rails | The INA3221 sensors underestimate power by up to 50%, and calibration against an external meter brings the error within 3% [verify: source (Shalavi et al., IEEE EDGE 2023, arXiv:2306.13107), not yet in references.bib]. Needs the research computer's supply range [verify: rail voltage], logging at 1 kHz or faster and timestamps synchronised with the control loop. Candidates: Joulescope JS220, Otii Arc Pro, Keysight N6705C [verify: ranges]. Quote needed. |
| AC wall-socket power meter | need (Paper B) | E8, E12 | System-level energy as in the PD14 benchmark [@senk2025constructive] and NeuroBench [@yik2025neurobench]. Quote needed. |
| Twin fidelity gate kit | need (WP2) | Twin fidelity gate (docs/04) | A scripted-trajectory course with surveyed poses (optic-flow magnitude error); one static and one moving matched scene (column luminance and contrast statistics); flat lidar targets at surveyed distances, spanning the 0.197 m scan plane (range-error distribution); sonar targets of two materials plus the glass panel on an incidence-angle template, centred on the sonar faces at 0.0385 m and recorded with all eight sonars firing (detection probability against angle and material, cross-talk); the looming rig (loom response latency); a static IMU recording (noise and bias); a laser distance meter and a lux meter to document distances and lighting. Quote needed. |
| Camera calibration target | need | Intrinsics; camera, lidar and sonar extrinsics | Rigid ChArUco board. Quote needed. |
| Looming test rig | need | Fidelity gate (loom response latency); approach events in the phase 1 recordings (H2 in Paper A; H3 and E10 in Paper C) | Trolley with expanding targets and controls matched in luminance and motion energy, against a neutral grey backdrop (the fixed grey surround); a mannequin before any session with people; a motorised rail or second robot [verify: available] as a repeatable mover, since phase 1 recordings contain no people. Quote needed. |
| Obstacles | need | T1 (real replay, E7-lite, H4); low obstacles (E6-C) | Foam blocks or boxes of fixed sizes, chair and table legs and one dark low-reflectance obstacle, all crossing the lidar scan plane at 0.197 m, because real H1 scenes use only such obstacles and no glass (docs/04); a separate set below the scan plane for E6-C, within reach of the sonars (faces at 0.0385 m) [verify: beam angle]. Quote needed. |
| Glass panel | need | Fidelity gate (lidar and sonar glass statistics); glass condition (E6-C) | Floor-standing, framed laminated glass or acrylic, so a break leaves no shards; size [verify]. Never placed in real H1 scenes. Quote needed. |
| Pet proxy | need (Paper C) | E10 time-to-contact and response metrics | A programmable wheeled carrier with a pet-sized shell on scripted paths, carrying the tracker tag. It serves time-to-contact and response metrics only and stays the repeatable condition; pet-class detection is reported descriptively on real dogs in the Paper C dog session (section 8). Quote needed. |
| Home-like scene | need (Paper C) | E10 scenes | Sofa, table, chairs, rug, shelving and plants; existing lab furniture first [verify]. Quote needed. |
| Motion capture | optional | Tracker alternative; X4 homing error (Paper D) | [verify: availability in the lab]; quote needed if absent. |

**Energy measurement.** Every controller and detector is measured on the same research computer, in
the same power mode and on the same external meter: the connectome controller including the eye sampler
and front end, the IL-N5 and IL-N6 arms, IL-GRU and PPO-GRU at matched size (2(N_DN + 1) trainable
parameters, the RO-lin budget under HM-c) and at standard size, Nav2, the Ultralytics nano detector in
TensorRT [@ultralytics2024yolo11] and DR-SPAAM [@jia2020drspaam]. Results are given in joules per
control step or per detection, total and idle-subtracted. Synaptic operations count spikes delivered
plus graded front-end edge updates (NeuroBench effective synaptic operations [@yik2025neurobench]).
Energy is reported descriptively, and no success criterion depends on it (docs/04).

## 3. Workstation compute, storage and robot time

| Item | Status | Purpose | Notes |
|---|---|---|---|
| Workstation CPU | have | E1 Brian2 reference; ladder generation; Nav2 simulated episodes; ridge fits | AMD Threadripper, 32 cores [verify: model 9970X]. |
| Workstation GPU | have | Isaac Sim, core instances, ladder, learned baselines | RTX PRO 6000 Blackwell, 96 GB GDDR7 ECC, 1,792 GB/s, 600 W [@nvidia2026rtxpro6000]. Card count [verify: one or two]; MIG [verify]; shared with other group projects [verify: allocation]; exclusive windows in section 3.1. |
| RAM | have | Data loading; RO-all sufficient statistics | 256 GB [verify]. |
| Storage | verify | All WPs | 2 × 4 TB NVMe SSD plus a larger disk for recordings [verify]; docs/04 section 3.5 sizes the bulk volume, and section 3.2 gives the handling rules. |
| Isaac Sim fit | verify | Twin | Exceeds NVIDIA's "ideal" tier (RTX PRO 6000, 16 cores, 64 GB) [verify: requirements of the pinned Isaac Sim]. |

### 3.1 Compute

The compute ledger is docs/04 section 3.2. Its two throughput assumptions, quoted verbatim from docs/04
section 3.1:

- **A1, core throughput:** one core stream (an instance, lesion or seed on one replay segment) runs at
  qRTF 0.1 on one RTX PRO 6000 [@nvidia2026rtxpro6000], the D1 go threshold, with no gain from
  batching: 0.1 GPU-s per model second.
- **A2, simulator throughput:** 2,000 control steps per second on one GPU with four tiled cameras,
  physics, pedestrians, ray-cast range sensors and the front end: 0.025 GPU-s per second of simulated
  robot time at the 20 ms control period. A closed-loop core run costs A1 + A2 = 0.125 GPU-s per second.

E1, WP2 and the D2 pilot replace the planning values, and docs/04 then recomputes its ledgers.

**What costs what.** The shared front end (flyvis on a 721-column lattice per eye, at most 65 cell
types, native step 5 to 20 ms [@lappalainen2024connectomeconstrained], plus the LPi and Li graded units
added in docs/05) is dense but small, and because it is identical in every condition, its outputs are
computed once per replay stream and cached. The core (VPN axons onward: central brain and VNC) is LIF
at dt = 1 ms and event-driven, so its cost per step follows spikes rather than edges. WP1 counts its
edges at the primary threshold, with the 25.6 million edges of the whole male CNS [@berg2025sexual] as
an upper bound. Separate instances share no edge reads, and A1 assumes no gain from batching. The
ego-motion re-render (section 4) adds runs at the D2 pilot, for every E3 instance and for the E6-A
camera-only states, and the real re-drive recordings (section 3.3) add the matching runs on real
replay, since both arms always score I - I_ego.

**Work needed before D1.** Three items bring ladder and front-end work into WP1 (October to November
2026), ahead of the WP3 ladder build: (1) the D1 regime check on the connectome and pilot instances of
N5, N1 and N3s, so these three generators run before D1; (2) the interpretability floor of every rung
and of both N9 forms, computed from the graph alone (for N3t and N3c from the block-swap code; their
validated instances follow in WP3); (3) D1 gate (b), run with and without the added
LPi and Li units over the registered three-point scale grid (section 4). Their cost is in docs/04
section 3.2 (E1 and E2).

**GPU windows.** The confirmatory Paper A runs fall between the OSF lodging in March and the end of May
2027. WP0 books exclusive windows on the shared workstation for that period, sized from the docs/04
ledger [verify: allocation].

### 3.2 Storage

The storage estimate belongs to docs/04 section 3.5 and is sized from its run counts; this section keeps
only the handling rules [design]. Graph instances, the front-end output cache and DN-pool states
regenerate bit-identically from source hash, generator version and seed and need no backup, and the
benchmark candidate regenerates from the recordings. Recordings, external tracker streams, checkpoints
and logs cannot be regenerated and keep a second copy on UGent-managed storage. Recordings with people
are personal data: they stay on an encrypted volume, with the second copy on the UGent-managed storage
chosen in the DPIA (section 8), and never reach a cloud tracker. The research computer records to its
own 2 TB NVMe and is offloaded after each session day.

### 3.3 Robot-time bookings

The robot-hour ledger is docs/04 section 3.3, and the PI-day ledger of docs/04 section 3.4 sets the
dates. The trial and session factors, quoted verbatim from docs/04 section 3.1:

- **A7, real trials:** 4 min per trial with reset, a factor of 1.5 for set-up and repositioning and 1.4
  for aborted sessions (20%) and battery swaps (30 min per 3 h) [verify: runtime per charge]; trial
  blocks carry 2.1 and other sessions 1.4.

The table lists the blocks booked with the platform owner and who each needs; the hours are in the
ledger.

| Block | When | Paper | People per session |
|---|---|---|---|
| Sensor bring-up on the research computer: drivers, time sync, all streams recorded; no autonomy, empty room | November to December 2026 | A | PI |
| Calibration: camera intrinsics; camera, lidar and sonar extrinsics | November to December 2026 | A | PI |
| Swerve system identification: step, turn-in-place and module-reversal responses | December 2026 | A | PI, observer |
| Twin fidelity gate recordings (section 2) | December 2026 to February 2027 | A | PI |
| L0 checks: field sets per trial type, command-timeout stop test | before each phase | all | PI, platform's safety responsible |
| AMCL and external tracker checks against floor markers | February 2027 | A | PI |
| End-to-end latency on the robot | February 2027 | A | PI |
| Real pilot session, phase 1: one designated teacher-driven session on separate courses, used only at D2 (target variance, leak checks, split-half reliability, outcome forecast) | February 2027, before D2 | A | PI |
| Real replay recordings, phase 1: H1 and H2 courses driven by the frozen teacher with DART noise; at least 3 h of usable stream in at least two building zones, at least 20 scene blocks per condition, plus the trolley approach events | February to March 2027 | A (approach events also C) | PI |
| Real ego-motion re-drive, phase 1: each logged course re-driven along the same trajectory (AMCL tracking) with the movable clutter removed (walls and fixed furniture stay), recording the same camera streams for the real I_ego; no new equipment | February to March 2027, after each course | A | PI |
| E7-lite: four controllers × 15 trials in static clutter | May 2027 | A | PI, helper; two actors only in the declared variant after phase 2 approval |
| Environment B set-up and mapping; re-calibration and fidelity re-check after hardware changes | Paper B campaign | B | PI |
| H4 real 2 × 2 with the IL-N5 and IL-N6 arms: three seeds per arm, 10 courses × 1 repetition per seed | Paper B campaign | B | PI, two actors, helper |
| H5 onboard endurance: three runs of at least 30 min on the external meter | Paper B campaign | B | PI |
| E10 detection and response with actors and the pet-proxy carrier | Paper C campaign | C | PI, two actors, helper |
| Dog session, phase 3: small and consented, robot stationary or at 0.2 m/s or less | Paper C campaign, after phase 3 approval | C | PI, owner, observer |

Sessions with actors are booked as half days in advance, each with a trial-day helper (docs/01) and a
safety observer where the lab risk assessment requires one. X4 (E9) and E12 are booked only after D1 and
D3 decide them. All windows are booked in WP0 and shown in the Gantt chart of docs/01.

## 4. Software stack

The connectome engine (`flybrain/`) imports no Isaac Sim, ROS 2 or GPL package. Simulator, robot and
optional baselines run in their own environments ([docs/06-repo-blueprint.md](06-repo-blueprint.md)).
Five compatibility chains are settled in WP0 and recorded in `VERSIONS.md`.

| Chain | Facts | Break point | WP0 action |
|---|---|---|---|
| Simulator | Isaac Lab 3.0 (v3.0.0-EA, 16 Sep 2026) is built on Isaac Sim 6.1, with general availability expected at the end of October 2026 [verify]; Isaac Lab 2.3.x is built on Isaac Sim 5.1. The eye sampler needs only calibrated intrinsics and distortion, so the cameras are generic RTX cameras (Isaac Lab tiled cameras) with the measured fisheye intrinsics and OpenCV fisheye distortion, and the ZED Isaac Sim extension is not in the pipeline. Stereolabs' ZED extension 5.2.0 targets Isaac Sim 6.0.1 (Kit 110.1.2, Python 3.12); whether Isaac Lab 3.0 runs on 6.0.1 is not established [verify]. | Isaac Lab 3.0 does not run on Isaac Sim 6.0.1, which leaves 6.1 or a port [verify]; Isaac Lab 3.0 general availability after November 2026 [verify]; H4 needs PPO and the frozen core on one simulator version; tiled cameras without the fisheye model [verify: pinned release supports the OpenCV fisheye model in tiled cameras]. | Record one Isaac Sim and Isaac Lab pair, settled in the spike's first week: preferred Isaac Sim 6.0.1 with Isaac Lab 3.0 if Isaac Lab 3.0 runs on it (earlier 6.0.1 findings and fixes then hold as measured); alternative Isaac Sim 6.1 with Isaac Lab 3.0 if it is generally available by November 2026; fallback Isaac Sim 5.1 with Isaac Lab 2.3.x and ray-cast sonar. Spike: lidar and sonar ray casting against rigid capsule proxies on pedestrians in 64 parallel environments [verify: the multi-mesh ray caster supports rigid, not skinned, meshes on the pinned release], and glass through per-sensor target lists. The spike also re-checks, on the pinned release, the problems found earlier on 6.0.1: the fisheye renders only to 90.1 degrees off the boresight (image circle 845.7 px at f = 460 px; the lens's outer 12 degrees each side are missing, projection still works), which the 88-degree limit of section 1 absorbs; a second RTX lidar on a building-sized stage returns an empty cloud without an error; and renders of an identical stage differ from run to run through an unconverged RT denoiser (90 settle frames against about 200 recommended), so image statistics compared across runs use fixed render settings and repeated renders. |
| Research computer | JetPack 6.2.3: L4T 36.5.2, Ubuntu 22.04, Humble. JetPack 7.2 and 7.2.1: L4T 39.2.x, Ubuntu 24.04, CUDA 13.0, now with Orin support; Thor runs JetPack 7. Isaac ROS 5.0 (22 Sep 2026) targets JetPack 7.2 and Lyrical. The platform computers are not touched. | Camera, scanner and sonar drivers on the chosen release [verify]. | One JetPack and ROS 2 pair for the research computer, in containers, chosen by test: default JetPack 6.2.3 with Humble, unless the camera, scanner or GeNN checks force JetPack 7.2 with Jazzy or Lyrical [verify by test]. The workstation distribution follows the Isaac Sim bridge; the narrow link of section 1 removes the need to match. |
| Cameras | ZED SDK, ZED Link driver and ZED ROS 2 wrapper follow the L4T release [verify]. The four ZED X One S feed the ZED Box Orin NX in the base (section 1). | Capture path to the research computer: the four cables moved to a ZED Link Quad, or an Ethernet stream from the base stack; ZED Link driver support for the ZED X One S, and ZED X One S support on JetPack 7.2 and on Thor [verify]. | Capture all four cameras at 1920 × 1200 and 60 fps on the research computer through the chosen path before the research-computer chain is closed. |
| Engine | GeNN 5.4.0 adds compute capabilities 10 to 12 and fixes CUDA 13 builds; the Orin is 8.7 [@gennteam2026release]. | GeNN on the Orin is not documented [verify]. | E1 measures it on the research computer; the PyTorch CSR engine is the onboard fallback. |
| Scanner data | `sick_safetyscanners2` is a source build with no Debian release. | Ethernet measurement-data output on the fitted Pro I/O variant of the nanoScan3, and reception by the research computer alongside the base stack [verify]. | Week-one check: both nanoScan3 deliver measurement data to the research computer at 33 Hz. |

| Component | Pin or candidate | Licence | Status | Purpose | Decide in WP0 |
|---|---|---|---|---|---|
| Isaac Sim | 6.0.1 preferred if Isaac Lab 3.0 runs on it, else 6.1 under Isaac Lab 3.0, 5.1 as fallback (WP0 spike); 6.0.0 release notes [@nvidia2026isaacsim] | Apache-2.0 plus the NVIDIA Kit runtime licence (section 6) | need | Twin; every simulated experiment | simulator chain |
| Isaac Lab | 3.0 or 2.3.x (Python 3.12, PyTorch 2.11, Warp 1.16 in the 3.0 EA notes); tiled cameras for the eyes, ray casters for lidar and sonar [verify: pinned release] | BSD-3-Clause | need | Parallel environments; DAgger; PPO | simulator chain |
| Isaac Sim RTX sensors | RTX lidar and RTX Acoustic (6.x) in `isaacsim.sensors.experimental.rtx`; the shipped nanoScan3 RTX lidar profile, one RTX lidar per building-sized stage at a time (section 1). | as Isaac Sim | need | Single-environment sensor check in the twin fidelity gate | none |
| ZED Isaac Sim extension | 5.2.0 (targets Isaac Sim 6.0.1); runs as is if the plan pins 6.0.1, otherwise [verify] | Stereolabs terms [verify] | optional | Hardware-in-the-loop demonstrations only | none |
| Humans and randomisation | `isaacsim.replicator.agent` with rigid capsule proxies for ray casting; `omni.replicator.core` [verify: pinned release] | as Isaac Sim | need | T1 and T3 scenes; domain randomisation | none |
| NavIsaacLab | release for arXiv 2606.26265 [verify: tag] [@xia2026navisaaclab] | Apache-2.0 | optional | Pedestrian generator (humans only) | its pedestrians or replicator-agent scripts |
| Pets in simulation | Papers A and C: pet-sized rigid shapes on scripted paths as approaching objects, no asset; Paper C: appearance-realistic rigged dog and cat assets for E10 | marketplace licences [verify] | need (assets for Paper C) | Approach scenes (E6-A, E5); E10 | none |
| Base URDF | rev 0.4, `sim/assets/base/base.urdf`: the navigating base and its sensors, primitive geometry | project licence | have | The twin's URDF; sensor poses; the Nav2 footprint | released with the repository |
| Swerve model in the twin | own inverse kinematics on the eight steer and drive joints of the base URDF, which has no internal gear trains for the modules (40 mimic joints led by the continuous steer and drive joints, which PhysX refuses); the remaining mimic joints get their coefficients converted to USD units and their follower drives turned off, since the URDF importer writes SI multipliers that PhysX reads as degrees; with the measured steering-rate limits and module-flip logic | project licence | need | Twin; HM-c (HM-d only for Paper D) | none |
| Teacher | own GPU-vectorised privileged local planner: MPC on occupancy in the 0.197 m lidar plane (simulated or logged), agent states and the carrot, in the student's action space (HM-c without free vy). y_free is its counterfactual chain along the logged trajectory, with its own warm start, previous command and smoothing state; it shares y's MPPI noise draws, or both use a deterministic solver. Walls and fixed furniture stay in y_free and the shared goal controller, so only clutter and agents are removed (docs/04). It drives the phase 1 H1 and H2 courses on the research computer with DART noise [verify: control rate there] and relabels the real replay offline | project licence | need (WP2, 2 to 3 weeks [design]) | Labels and H1 targets for every learner; one option for the shared goal controller in closed loop | none |
| Ego-motion re-render | own code in `sim/`: re-renders each H1 episode along its logged camera poses with clutter and agents hidden and passes it through every instance, for the simulated I_ego behind the ego-corrected statistic I - I_ego and the ego-residualised H2 camera-only readout (docs/04) | project licence | need (before the D2 pilot) | D2 pilot; E3; E6-A camera-only states | none |
| Ladder generators | own code in `flybrain/`: the N5 random graph, swap generators for N1, N4, N4s, N3c, N3t and N3s (N3s swaps VPN output edges only within receptive-field bins, docs/05 section 2.5), the N2 weight shuffle, and N9 as a sparse expected-connectivity graph and in its compressed deployable form, each with exact and change checks; the interpretability floor from the graph alone, for every rung and both N9 forms (docs/04 E2) | project licence | need (N5, N1 and N3s in WP1 for the D1 regime check; the rest in WP3) | E2 and every rung | none |
| graph-tool | 3.9 (conda-forge) | LGPLv3 | optional | Cross-check of the swap generators [@maslov2002specificity] | own generators are primary |
| rosbag2 | the release of the chosen ROS 2 distribution, with the MCAP storage plugin (the default storage from Iron; a separate package on Humble [verify]) | Apache-2.0 [verify: MCAP plugin] | need | Every real-robot recording, with run-card sidecars and ethics-phase tags (docs/06 `robot/recorders/`) | follows the research-computer chain |
| ROS 2 | research computer: Humble, Jazzy or Lyrical; workstation: the distribution of the Isaac Sim bridge | Apache-2.0 | need | Robot I/O, drivers, Nav2 | research-computer chain |
| Core-to-robot link | UDP or zenoh with an own message set | [verify: zenoh licence] | need | Narrow link (section 1) | protocol |
| JetPack | research computer: 6.2.3 or 7.2.x (Orin), 7.x (Thor); the platform computers keep their own | NVIDIA licence | need | E1 bench, E8, onboard runs | research-computer chain |
| CUDA | workstation: a release with Blackwell support [verify]; research computer: the 12.x of JetPack 6.2.3 or 13.0 of JetPack 7.2 [verify] | NVIDIA EULA | need | Engine, rendering | follows the chains |
| TensorRT | the release shipped with the chosen JetPack [verify] | NVIDIA licence | need | Detector baselines (E1 bench, E10) | follows JetPack |
| Python | Isaac Sim's bundled interpreter [verify: version; the Isaac Lab 3.0 EA notes list 3.12] | PSF | need | All | one lock file (`uv.lock`) |
| Development tools | uv (project environment and `uv.lock`), ruff (lint) and gitleaks (secret scanning), versions pinned in `uv.lock` and the CI workflow (docs/06 section 5) | uv: MIT or Apache-2.0; ruff: MIT; gitleaks: MIT | need (WP0) | Every commit and CI run | none |
| PyTorch | Isaac Sim's bundled version [verify]; Jetson wheel for the chosen JetPack [verify] | BSD-3-Clause | need | CSR engine; rate shadow (R2, R3); IL-GRU; PPO | follows the simulator chain |
| scikit-learn | current release [verify] | BSD-3-Clause | need | Nested cross-validated ridge fits; CCA for the secondary H2 readout; the cross-fitted goal regression and the DN-state goal-leak test (docs/04) | none |
| GeNN | 5.4.0 (20 Jan 2026) [@gennteam2026release; @knight2018gpus] | LGPL-2.1 | need | E1 engine and cross-check; E8 | engine chain |
| Brian2 | current release [verify] | CeCILL 2.1 | need | E1 reference at dt 0.1 ms | none |
| Brian2CUDA | current release [verify] | GPL-3.0 | optional | E1 GPU reference | none |
| Shiu model code | `philshiu/Drosophila_brain_model` (FlyWire v630 and v783, Brian2 on CPU) [@shiu2024drosophila] | MIT | need | E1 engine check on FlyWire | none |
| Eon benchmark harness | `eonsystemspbc/fly-brain` [@eon2026flybrainrepo] | GPL-2.0-or-later | optional | E1 timing comparison | read, not imported |
| flyvis | `TuragaLab/flyvis` with pretrained ensembles [@flyvisrepo2024; @lappalainen2024connectomeconstrained] | MIT | need | L1 shared, frozen front end, identical in every condition | release [verify] |
| LPi and Li front-end units | own code in the front end: the optic-lobe intrinsic types presynaptic to VPNs that flyvis lacks (at least LPi and Li, set by the WP1 query), as graded units with the flyvis median time constant and resting potential and a synaptic scale equal to the median fitted flyvis scale of edges from the same presynaptic type, applied to per-offset mean male-cns counts; D1 gate (b) takes the first passing multiple in the order 1, 0.5, 2, else the version without them; frozen and hashed with the input map (docs/05) | project licence | need (WP1, before D1 gate (b), which runs with and without them) | Complete VPN input in the shared front end | none |
| ESN and NG-RC | own implementations in the core package: leaky ESN [@jaeger2001echo; @lukosevicius2009reservoir] on the full N6 input vector and NG-RC [@gauthier2021next] on its 64 leading principal components (docs/04 section 1.6), tuned with the same budget as every instance | project licence | need | Reservoir references outside the ladder (E3, E4) | none |
| DINOv2-small | ViT-S/14 pretrained weights [@oquab2023dinov2], sampled on the eye lattice and projected to the DN-pool dimension | [verify: licence of code and weights] | need (Paper A) | Frozen learned-features reference substrate (E3, E4) | checkpoint |
| ViNT or NoMaD | released checkpoints [@shah2023vint; @sridhar2024nomad] | [verify] | optional (Paper B) | Camera-only learned-navigation reference [verify: availability, inputs and goal modality for our camera set-up] | whether to include |
| neuprint-python | 0.6.4 (28 Sep 2026) [@neuprintpython2026package] | BSD-3-Clause | need | Queries in docs/05, first the WP1 front-end completeness query | none |
| navis | 1.12.0 | GPL-3.0 | optional | Morphology, transforms | none |
| flybrains | 0.6.3 (male CNS template JRCFIB2022M) | GPL-3.0 [verify] | optional | Eye-map registration | none |
| R or pyreadr | reads the eyemap_T4 `.RData` files | [verify] | need | WP3 eye sampler | R or pyreadr |
| Nav2 | release for the chosen distribution [@macenski2020marathon; @macenski2023desks]: MPPI controller with the Omni motion model; SmacPlanner2D as the shared global planner that supplies the waypoint to every controller [design]; robot footprint 0.727 × 0.632 m from the base URDF; local costmap with an obstacle layer from both scanners and a range layer from the eight sonars; velocity smoother and collision monitor; the same tuning budget as the other baselines | Apache-2.0 [verify] | need | Baseline; AMCL; waypoint supply | configuration frozen before E3 and released (docs/04) |
| `sick_safetyscanners2` | source build | [verify] | verify (Ethernet data output of the Pro I/O variant) | nanoScan3 driver | depends on the data-output check |
| ZED SDK and ZED ROS 2 wrapper | release for the chosen JetPack [verify] | SDK: proprietary EULA; wrapper [verify] | need | Capture and recording | camera chain |
| Ultralytics nano detector | YOLO11n for the E1 bench; for E8 and E10 the Ultralytics nano model pinned at the Paper C registration (YOLO11n is the current example) [verify]; exact package version, TensorRT export; COCO person, cat and dog classes [@ultralytics2024yolo11] | AGPL-3.0 | need, optional install | E1 bench; E8 energy list; E10 camera comparator (Paper C) | never vendored |
| Tracker and box-expansion time-to-contact | a multi-object tracker on the detector's boxes (candidates: ByteTrack or BoT-SORT in the Ultralytics package) and own code for tau = h / (dh/dt), under the E10 trigger rule (docs/04) | as the chosen tracker [verify: choice and licence] | need (Paper C) | E10 camera comparator | at Paper C registration |
| DR-SPAAM | `RWTHVision/2D_lidar_person_detection` (moved from VisualComputingInstitute) [@jia2020drspaam]; ROS 2 node [verify] | GPL-3.0 | need, optional install | E10 baseline (Paper C) | never vendored |
| RL library | PPO from one of the libraries Isaac Lab ships wrappers for [verify] | [verify] | need (Paper B) | H4 PPO arms | yes |
| External tracker software | product or open-source tracker for the chosen sensor [verify] | [verify] | need | Ground truth for agents | with the tracker |
| Time synchronisation | chrony or PTP | [verify] | need | Every real session | none |
| OSF | OSF Registries [@osf2026] | service terms | need | Pre-registrations per paper (docs/04) | template |
| Experiment tracking | local MLflow server (docs/06) or Weights and Biases; hashed YAML configs | Apache-2.0; proprietary service [verify] | need | Every experiment | yes |
| NIR, py-spinnaker2, NeuroBench | NIR 1.0.8 (dense weights only) [@pedersen2024neuromorphic]; NeuroBench [@yik2025neurobench] | [verify] | optional | E12 (Paper D) | not in WP0 |

Containers (Docker with the NVIDIA Container Toolkit, images pinned by digest) are specified in
[docs/06-repo-blueprint.md](06-repo-blueprint.md).

## 5. Data

| Dataset | Version and size | Licence | Status | Purpose | Notes |
|---|---|---|---|---|---|
| male-cns flat connectome | v1.0 (8 Jun 2026). Feather: connectome-weights 1.1 GB, body-annotations 13 MB, body-neurotransmitters 42 MB, body-stats 780 MB, syn-points 12.7 GB, syn-partners 6.8 GB, tbar-neurotransmitters 2.7 GB; about 24 GB of tables, 1.2 GB needed by the simulator | CC-BY 4.0 [@berg2026sexual] | need | Core; front-end-to-VPN interface; every experiment | `gs://flyem-male-cns/v1.0/connectome-data/flat-connectome/` [@malecns2026download; @janelia2026malecns]. Neuron counts differ by source (166,691 preprint, 166,700 Cell, 164,838 Cell Type Explorer): hash the files and record the counts. |
| male-cns via neuPrint | `male-cns:v1.0` | CC-BY 4.0 | need (token before WP1 week one) | Exploration; docs/05 queries, first the WP1 front-end completeness query (docs/04 E1) | The pipeline builds from files; every query result a run uses is exported to a hashed file (docs/06). |
| Medulla column assignments | pale, yellow, DRA and edge columns, in the preprint's companion repository [@berg2025sexual] [verify: repository and licence] | [verify] | verify | WP3 mapping of front-end columns onto male-CNS VPN inputs | 892 columns per eye, five inputs per column [@hoeller2026organization]. |
| Eye map | `reiserlab/eyemap_T4`: `data/eyemap.RData`, micro-CT `.RData`, `lens.csv`, `cone.csv` [@zhao2025eye] | GPL-3.0 | need | WP3 eye sampler | Derived tables are regenerated at runtime, never committed. Mapping onto male-cns columns by nearest viewing direction is WP3 work [verify]. The Cell Type Explorer is not an eye-map source. |
| Male optic lobe | `reiserlab/male-drosophila-visual-system-connectome` and `-code` [@nern2025connectomedriven] | [verify] | optional | Column and type cross-check, including the LPi and Li types added to the front end | Right optic lobe, about 53,000 neurons. |
| flyvis pretrained ensembles | 50-model ensemble on a 721-column lattice [@lappalainen2024connectomeconstrained] | MIT | need | L1 shared front end | The members used are fixed in WP3 and hashed with the input map [design]. Size [verify]. |
| FlyWire FAFB | v783, Zenodo 10.5281/zenodo.10676866 [@dorkenwald2024neuronal] | CC-BY 4.0 (not CC-BY-NC); check the flywire.ai terms before release | need (WP1) | E1 engine check; N7, the Paper A replication substrate (E4) | Female brain with optic lobes, 139,255 neurons, no VNC, so H2 (RE2) runs on the male CNS only. Own hashed input map and DN pool, built by the mapping table of docs/05 section 1.4: signs from the per-type majority of the per-neuron predictions [@eckstein2024neurotransmitter]; VPN types and columns from Matsliah et al. [@matsliah2024neuronal] [verify: left optic lobe coverage], other types from the FlyWire annotations [@schlegel2024wholebrain]; the mirrored right-eye map only where no left-eye assignment exists. D1 gates (a) to (d) also run on FlyWire, and its rungs include 99 N5 instances (docs/04 E2). Size [verify]. |
| BANC | v888: 158,262 neurons and 3,037,361 connections in Codex; the 188k figure is the row count of the metadata table [@bates2026distributed; @flywire2026codex] | CC-BY; pipeline code GPL-3.0 | optional (Paper D) | X2 (E11) | Optic-lobe coverage [verify]. Codex, CAVE or Dataverse [verify: download route]; `banc` (PyPI), `bancr` (R). |
| DINOv2-small weights | ViT-S/14 [@oquab2023dinov2] | [verify] | need (Paper A) | Frozen learned-features reference substrate | Pinned by SHA-256. |
| ViNT or NoMaD checkpoints | [@shah2023vint; @sridhar2024nomad] | [verify] | optional (Paper B) | Camera-only reference | Pinned by SHA-256. |
| JRDB | 54 scenes with 360-degree cameras and lidars [@martinmartin2023jrdb] | CC BY-NC-SA 3.0 | need (Paper C; registration [verify]) | E10 detector evaluation | `jrdb.erc.monash.edu`; evaluation only, never redistributed. |
| FROG | knee-high (35 cm) 2D lidar, 413k scans, 1.02 million person labels [@amodeo2025frog] | [verify] | need (Paper C) | E10 lidar detector near scanner height | People only. Recorded at 35 cm, against our scan plane at 0.197 m [verify: detector transfer to that height]. |
| Pet imagery | No robot-viewpoint pet benchmark found; the detector uses its COCO cat and dog classes | n/a | gap | E10 | Our own recordings; pet-class results on real dogs come only from the Paper C dog session, descriptively. |
| Simulation assets | Isaac Sim assets; appearance-realistic pet assets for E10 only | NVIDIA materials licence; marketplace licences [verify] | need | Twin; E10 (Paper C) | Never redistributed in the repository; quote needed for the pet assets. |
| Our recordings | Phase 1: sensor bring-up, fidelity gate, the real pilot session and the teacher-driven real replay in at least two building zones (no people). Phase 2: H4 and E10 with actors, and E7-lite only in its declared variant with actors. Phase 3: the dog session (Paper C). Recorded with rosbag2 in MCAP. | release licence set after the DPIA and the publication clearance | need | E4, E6-A, E7, E8, E10; approach events for E5; the pilot session at D2 only | Personal data in phases 2 and 3 (section 8). |
| Real replay benchmark (C3) | At least 3 h of phase 1 recordings in at least two building zones, with at least 20 scene blocks per condition (size stated at release): downsampled raw fisheye frames (240 × 150 per camera, area-downsampled by 8 from 1920 × 1200, about 1.0 degree per pixel at the image centre; the sampler image of docs/05), compound-eye column samples, range sectors, odometry, teacher and obstacle-free labels, degradation splits, the frozen input map, ladder generators and the scorer, so that conventional encoders can be scored against the ladder | set after the DPIA and the publication clearance (CC-BY 4.0 recommended, docs/06) | need (release with the Paper A preprint) | C3 | Calibration: none by default, since camera intrinsics and extrinsics stay private (docs/06 section 2.2); column samples are already in the eye frame. If the platform owner clears it, the per-camera pixel-to-column sampling matrix W (docs/05 section 2.3) is released as the public substitute for extrinsics, so frames can be resampled onto the eye lattice. Phase 1 has no people by design, and frames with a bystander are deleted before release; column samples are non-identifying at about 4.5 degrees per column [verify: DPIA confirms]. Frames, input map and range-sector geometry show the environment and encode the sensor layout, so the release is contingent on the platform owner's clearance (section 8). Hosted as a Zenodo record with a DOI (docs/06) [verify: size limit per record]. |

## 6. Licences and implications for the repository

| Item | Licence | Implication |
|---|---|---|
| male-cns v1.0; FlyWire FAFB connectivity; BANC v888 | CC-BY 4.0; CC-BY 4.0; CC-BY | Attribution in README and papers; files fetched by script, not committed. |
| JRDB | CC BY-NC-SA 3.0 | Evaluation only; no redistribution of data or derived annotation files. |
| eyemap_T4; BANC pipeline code | GPL-3.0 | Fetched at build time; derived tables regenerated locally until their licence position is checked [verify]. |
| Brian2 | CeCILL 2.1 | Optional reference extra. |
| Brian2CUDA; navis; flybrains [verify]; DR-SPAAM; Eon harness (GPL-2.0-or-later) | GPL-3.0 | Optional, separately installed; DR-SPAAM runs as its own ROS 2 node. |
| Ultralytics package (detectors, and the tracker if taken from it) | AGPL-3.0 | Optional baseline dependency, own process, never vendored. |
| GeNN; graph-tool | LGPL-2.1; LGPLv3 | Used unmodified as installed libraries. |
| flyvis; Shiu model code; NavIsaacLab; rosbag2 | MIT; MIT; Apache-2.0; Apache-2.0 [verify] | Compatible with a permissive code licence. |
| uv; ruff; gitleaks | MIT or Apache-2.0; MIT; MIT | Development tools only; none ships with the package. |
| DINOv2 weights; ViNT or NoMaD checkpoints; FROG | [verify] each | Downloaded by script and pinned by hash; never committed until their terms are read. |
| Isaac Sim | Apache-2.0 plus the NVIDIA Isaac Sim Additional Software and Materials License | Images that contain the Kit runtime are never pushed to a public registry. Headless Kit runs set `OMNI_KIT_ACCEPT_EULA=YES`, which bypasses the prompt rather than accepting the NVIDIA Omniverse licence, and nobody on the platform side has read it; the licence is read and accepted for UGent before any headless campaign. |
| Isaac Lab; neuprint-python; scikit-learn | BSD-3-Clause | Compatible. |
| ZED SDK | Proprietary EULA | Installed from the vendor; EULA text read before release [verify]. |

The core package stays under a permissive licence only if no AGPL or GPL component is imported,
linked or vendored into it: every such tool remains an optional, separately installed dependency
reached through a process boundary (a ROS 2 node or a command-line call). The choice of code licence
is the PI's. [docs/06-repo-blueprint.md](06-repo-blueprint.md) gives a recommendation, and
`THIRD_PARTY_LICENSES.md` records every dependency, dataset and asset.

The platform is not ours to publish in full. The public repository carries only the navigating base
and its sensors, as the base URDF (`sim/assets/base/base.urdf`: module positions and sensor poses,
primitive geometry, no meshes). Camera calibration, body masks and the sampling matrix W stay out of
it unless the platform owner has cleared them (docs/06).

## 7. Accounts and access requests

| Account or request | Status | Purpose | Notes |
|---|---|---|---|
| neuPrint | need (before WP1 week one) | docs/05 queries, first the front-end completeness query | Token in the `NEUPRINT_APPLICATION_CREDENTIALS` environment variable, never committed [@neuprintpython2026package]. |
| FlyWire Codex | need (WP1) | FAFB v783 for Paper A; BANC v888 for X2 | Codex serves data under the FlyWire terms of service [@flywire2026codex]; login requirement [verify]. |
| OSF | need | Paper A registration after the D2 pilot (end of February 2027) and before the E3 main runs; Papers B and C registered separately before their runs, Paper C with its pinned detector (docs/04) | Project under the PI's account, embargoed until the preprint; the embargo is lifted early only by the staged scoop response of docs/01. |
| Zenodo | need (before the Paper A preprint) | Real replay benchmark record with a DOI; code, configs and run cards at each paper (docs/06) | Record size limit and quota for the frames [verify]. |
| GitHub private repository | need | Code, CI, issues | The working history stays private (PI's decision); the public repository is a clean export with a fresh history that carries only the navigating base and its sensors (section 6, docs/06); GitHub secret scanning on, and gitleaks in CI (docs/06). |
| Robot access windows | need (WP0) | Every block of section 3.3 | Booked with the platform owner; shown in the Gantt chart of docs/01. Every window runs with a speed cap at or below the platform's 0.4 m/s design maximum [design]. |
| Exclusive GPU windows | need (WP0) | Confirmatory Paper A runs, March to May 2027 (section 3.1) | [verify: allocation on the shared workstation]. |
| NVIDIA developer and NGC | need | JetPack SDK Manager; containers | [verify: which downloads need a login]. |
| JRDB registration | need (Paper C) | E10 | Non-commercial terms. |
| arXiv submitter account | verify | Preprints | cs.RO with a q-bio.NC cross-list. |
| SpiNNaker2 outreach | need (WP0 mail) | E12 (optional) | E12 goes ahead only with a written commitment from SpiNNcloud or TU Dresden that includes mapping support, checked at D3 (May 2027). No published academic access route on 29 September 2026; contact SpiNNcloud (`info@spinncloud.com`) or the TU Dresden chip group [@scholze2026spinnaker2chip; @gonzalez2024spinnaker2]. |
| Loihi 2 | not planned | none | Loihi 2 is out of scope: the Lava SDK was archived in May 2026 [@lavanc2026archived] and research access carries an IP licence and pre-publication review. |
| EBRAINS | optional (free) | Neuromorphic tests | Offers first-generation SpiNNaker and BrainScaleS, not SpiNNaker2. |

## 8. Ethics, safety, legal and publication documents

Real-robot work runs in three phases. Phase 1 has no people (empty building zones: the real pilot
session, the real replay for H1 and H2, the approach events for H3 and the benchmark). Phase 2 adds
consenting lab-member actors (Papers B and C, and E7-lite's declared variant). Phase 3 adds pets (the
small consented dog session of Paper C). The DPIA covers phases 2 and 3.

| Document | Status | Needed before | Notes |
|---|---|---|---|
| Phase 1 procedure: recordings without participants | need (WP0: ask the committee whether review is needed [verify]) | Sensor bring-up (November 2026, empty room), the real pilot session and the real replay recordings (from February 2027, at least two empty building zones) | No participants. Bystander procedure: signage, a pause when anyone enters, deletion or blurring of incidental footage; frames with a bystander never enter the benchmark. Robot motion, including the teacher-driven courses with DART noise, is covered by the lab risk assessment. |
| Ethics application, phase 2 (actors) | need; requested in WP0 (October 2026, docs/01) and completed once the trial field set, speed cap and stop rule are fixed (target December 2026 [design]) | Every session with actors: H4, E10 and E7-lite's declared variant | UGent Faculty of Engineering and Architecture, Commissie Ethiek en Datamanagement [verify: scope for robot trials with people]. Closed, signposted areas; consenting adult actors; recruitment outside the PI's line of supervision, or the committee explicitly accepts the procedure for staff participants. E7-lite needs no actors (static clutter, docs/04); its variant with actors runs only once approval has arrived. |
| Ethics and animal-ethics documents, phase 3 (pets) | need (Paper C; filed before the dog session) | The dog session (Paper C) | Opinion or exemption from the UGent animal ethics committee [verify: required for non-invasive sessions]. Robot stationary or at 0.2 m/s or less [design], dog on a leash, owner present throughout, operator on the e-stop, stop criteria on signs of stress. L0's detection capability is certified for its specified test object, not for animals. |
| DPIA (phases 2 and 3) | need (request in WP0) | Any recording of identifiable people | Camera recordings are personal data, including bystanders and pet owners. Fixes storage, retention, face blurring, the GDPR legal basis as confirmed by the UGent data protection officer [verify: DPO route], and the release form of the real replay benchmark, including whether its phase 1 frames need review [verify: DPO]. |
| Participant information and consent form | need | Phase 2 sessions | Video use, blurred frames in publications, withdrawal, retention. |
| Pet-owner consent form | need (Paper C) | Phase 3 | The owner is the data subject, stays with the animal and can stop at any time. |
| Lab risk assessment | need, one section per trial type | First robot motion (WP2) and first session with people | Trial types: bring-up without autonomy; phase 1 recordings (teacher-driven with DART noise, teleoperated or by Nav2); autonomous trials with actors; pet sessions. Speed cap, protective fields, e-stops, operator and a safety observer where required; filed with the UGent prevention service [verify: route]. References ISO 13482 (replacement at final-draft stage) and ISO 3691-4 [verify]. |
| Safety configuration sheet per trial type | need | The first session of each trial type | Fields, a fixed speed cap at or below the platform's 0.4 m/s design maximum (no range-based speed governor during evaluation), operator, e-stop, command-timeout stop test, and the stop rule of docs/04 (protective stops are a metric of their own); reviewed with the platform's safety responsible [verify: who]. |
| Safety PLC field configuration record | need (read-out in WP0) | The choice of s in October 2026 (its speed cap) and the latency ceiling on s (docs/04 E1); WP2 | WP0 reads the fitted field sets: speed bands and travel directions, including lateral and backward travel. The trial speed cap, at or below the 0.4 m/s design maximum, is set so that the active field set covers every direction HM-c produces (and HM-d, if Paper D builds it); if none fits, a trial field set is requested from the platform's safety responsible. Per field set: protective and warning fields, checksum (logged per run), date, verifier by role and test-object check. The stopping time at the speed cap, which bounds s through the latency ceiling of docs/04 E1, follows from the fitted field set and the drive's deceleration limits [verify]. WP2 derives a minimum passage width from the field geometry plus a margin, for the real courses and the scene generator. SICK configuration software for the nanoScan3. |
| Publication clearance from the platform owner | need (request in WP0) | Any paper, preprint, talk or dataset that shows or describes the platform | Written clearance for photos, video, dimensions, sensor layout and the wording used for the base ("a four-wheel swerve-drive (holonomic) base") [verify]. Nothing about the platform's design is published before it. The repository stays private, so the clearance governs what is released (papers, talks and the clean export with the Paper A preprint), and the arm on the left is described nowhere beyond those words. The real replay benchmark needs it too: its input map encodes the sensor layout, its fisheye frames can show parts of the base's shell, and the sampling matrix W is released only under it. |
| Pre-registrations | need | Paper A: the E3 main runs, after D2; Papers B and C: before their runs | OSF [@osf2026]; protocols in [docs/04-experiment-protocols.md](04-experiment-protocols.md). |
| Third-party licence inventory | need | Public release | Section 6. |
| Data management plan | optional | Benchmark release | Consistent with the DPIA. |

## 9. Minimal shopping list

Prices are verified list prices only, and everything else needs a quote. P1 serves Paper A, P2 Papers
B and C, and P3 Paper D and other options.

| Priority | Item | Serves | Price |
|---|---|---|---|
| P1 | Research computer: Jetson AGX Orin 64 GB developer kit, or a Jetson AGX Thor developer kit, with mounting, DC supply from the base and a 2 TB NVMe for recordings | E1 bench (October to November 2026); every onboard run | Orin: quote needed; Thor: USD 3,499 at launch [@nvidia2026jetsonthor] [verify: current price] |
| P1 | ZED Link Quad capture card for the research computer, only if WP0 moves the four ZED X One S cables from the ZED Box Orin NX for trial windows [verify: cables can move; driver support for the ZED X One S] | Camera capture | quote needed |
| P1 | ADC for the eight analog sonars (0 to 10 V), only if the interface check shows one is needed [verify: interface] | Sonar ranges (E6-A, E6-C, Nav2) | quote needed |
| P1 | External DC power analyser | E1 bench day; E8 | quote needed |
| P1 | Latency rig parts (LED trigger; logic analyser if none is available) | Bench latency by mid-December 2026; latency ceiling on s | quote needed |
| P1 | Command-timeout watchdog parts, only if the drive controllers lack a timeout [verify] | L0 support | quote needed |
| P1 | Bulk storage and backup space on UGent-managed storage, sized in docs/04 section 3.5 | Section 3.2 | quote needed |
| P1 | ChArUco calibration board | Calibration | quote needed |
| P1 | Twin fidelity gate kit: sonar and lidar targets, angle template, laser distance meter, lux meter | Fidelity gate | quote needed |
| P1 | Obstacle set crossing the lidar scan plane, a low-obstacle set, glass or acrylic panel, floor markers | T1; fidelity gate; E6-C | quote needed |
| P1 | Looming trolley, target panels, grey backdrop, mannequin | Fidelity gate; phase 1 approach events | quote needed |
| P1 | External ground-truth tracker: sensor, tripod or ceiling mount, tracking software | Phase 1 approach events; every session with actors | quote needed [verify: models] |
| P2 | Pet-proxy carrier (programmable wheeled carrier with a pet-sized shell) | E10 (Paper C) | quote needed |
| P2 | Appearance-realistic rigged dog and cat assets for Isaac Sim | E10 (Paper C) | quote needed |
| P2 | Home-like furniture set | E10 scenes (Paper C) | quote needed |
| P2 | AC wall-socket power meter | E8 (Paper B); E12 | quote needed |
| P2 | Jetson AGX Thor developer kit, only if the Orin was bought and D3 selects Thor | D3; E8 | USD 3,499 at launch [@nvidia2026jetsonthor] [verify: current price] |
| P2 | Wi-Fi 6E access point, only if D3 selects the tethered option | D3 | quote needed |
| P2 | UWB tags and anchors, only as a tracker fallback | Ground truth | quote needed |
| P3 | Motion capture, only if the lab has none | Tracker alternative; X4 | quote needed |
| P3 | SpiNNaker2 board or cloud access, only with a partner commitment | E12 | quote needed |

## 10. Security note

- Download connectome data only from the official sources in section 5 (Janelia bucket and site,
  neuPrint, Zenodo, Codex). Record the SHA-256 of every file in a manifest committed to the
  repository, and verify it at every load.
- Pin Python dependencies with hashes in `uv.lock`, container images by digest, and pretrained
  weights (flyvis, DINOv2, ViNT or NoMaD, the Ultralytics detectors, DR-SPAAM) by SHA-256.
- Never use unofficial mirrors: `github.com/verniermicrometerbookfair7800/flybrain-robot-bridge` clones
  another repository and points users to an `.exe` download, a probable malware lure. The unreviewed
  repositories cited in [docs/03-related-work.md](03-related-work.md) are read, not run. Code taken
  from them runs only after review, in a container without credentials.
- Credentials (neuPrint token, NGC key, tracker keys) live in environment variables, never in files or
  commits; gitleaks checks every push (docs/06 section 5).
- With AI coding assistance (Claude Code), third-party READMEs and issues are data, not instructions,
  and a dependency the assistant proposes goes through the same review and pinning.
- The research computer, the platform computers and the safety PLC stay on an isolated robot network,
  and nothing on the research computer can write to the PLC configuration or to the platform computers
  [verify: current network set-up].

## 11. Changes from v0.3, and the v0.4.1 platform update

- v0.4.1 (2026-09-29): section 1 follows the base URDF (rev 0.4). The four base ZED X One S
  fisheyes, captured by the platform's ZED Box Orin NX, replace the assumed ZED X One GS; scanner,
  sonar, bumper-switch, drive and envelope facts replace [verify] markers. Added: the body masks, the Isaac Sim 6.0.1 findings for
  the WP0 spike and the Omniverse licence; Isaac
  Sim 6.0.1 is the preferred simulator if Isaac Lab 3.0 runs on it. The P3 fisheye purchase is dropped.
- A1, A2 and A7 are quoted verbatim from docs/04 section 3.1, without the descoping rule and batching
  gain that docs/04 lacks, and the storage figures move to docs/04 section 3.5.
- New items: the teacher-driven phase 1 courses, the ego-motion re-render and real re-drive, the real
  pilot session, IL-N6, the pinned Paper C detector with a tracker, and the dog session, now in Paper C.
- Updated items: N3s receptive-field bins, the floor for both N9 forms, the LPi and Li synaptic scale
  with its gate (b) grid, the N6 input to the ESN (full) and NG-RC (64 principal components), the
  FlyWire sign and typing sources with 99 N5 instances, the benchmark's calibration (W only if
  cleared), and uv, ruff and gitleaks as development tools.
- Earlier changes are recorded in the review log, docs/07.
