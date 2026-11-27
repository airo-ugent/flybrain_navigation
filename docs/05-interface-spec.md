# Interface specification

Status: Plan v0.4.1, 2026-09-29: v0.4 (revised after three internal review rounds; design frozen for PI revision) with the platform update.

This document specifies how sensor data reach the frozen core and how commands leave it on [ROBOT NAME], a four-wheel swerve-drive (holonomic) base. L1 holds the shared front end (eye sampler, flyvis optic lobe, added LPi and Li units) and the declared encoders; L2 is the male-CNS core from the visual projection neurons (VPNs) onward, central brain and ventral nerve cord (VNC) included; L3 holds the readouts, which read only the descending-neuron (DN) pool and add to a shared goal controller. Companion documents are [docs/01](01-research-plan.md), [docs/02](02-materials.md), [docs/04](04-experiment-protocols.md) and [docs/06](06-repo-blueprint.md).

The front end and every edge onto a VPN are identical in every condition, so rungs and lesions change only the central wiring. The fly has no lidar, sonar, wheels, waypoint or sidestep command, so every mapping below is a modelling choice frozen before the main runs (section 9); the core is a connectome-constrained reservoir, not a model of fly behaviour.

```mermaid
flowchart LR
  CAM["4 x base fisheye (ZED X One S)"] --> EYE["Eye sampler (L1)"] --> FE["flyvis plus LPi and Li units, frozen (L1)"]
  FE -->|"fixed edges onto VPNs"| CORE["L2 core: VPN axons onward"]
  RS["Lidar and sonar"] --> RNG["RE1, RE2, REr (L1)"] --> CORE
  CORE --> DN["DN pool"] --> RO["L3 readout W'x"] --> SUM(("+"))
  WPT["Carrot, twist, floor plan"] --> GC["Shared goal controller"] --> SUM
  SUM --> CMD["Limits, speed cap"] --> DRV["Swerve drive, timeout"]
  RS --> PLC["L0 safety PLC"] --> DRV
```

## 1. Conventions

### 1.1 Frames, signs and units

| Frame | Origin | Axes |
|---|---|---|
| `map`, `odom` | building floor plan; start pose | x, y horizontal, z up |
| `base_link` | centre of the rectangle through the four wheel centres, at floor level | x forward, y left, z up; commands (v_x, v_y, omega) |
| `cam_k_optical` (k = 0..3) | image plane of base fisheye C01 to C04 (front, rear, left, right), 5.8 mm behind its enclosure front face | z optical axis, x right, y down |
| `eye_origin`, `eye_R`, `eye_L` | centroid of the four fisheye front faces, (-0.002, 0, 0.246) m in `base_link` | parallel to `base_link`; `eye_L` mirrors `eye_R` in the x-z plane |

Axes follow ROS REP 103 (phi = atan2(y, x) positive to the left, omega counter-clockwise), and fly-paper angles are converted at load time under a unit test. Geometry follows the base URDF (`sim/assets/base/base.urdf`, platform revision 0.4), which supersedes earlier platform documents where they disagree. The repository is private, so platform figures appear here; the public release at the Paper A preprint is a clean export without them unless the platform owner clears them, and the calibration part of the input map (section 1.4) is hashed separately because the public benchmark must not disclose the sensor layout without that clearance.

### 1.2 Timing and time scaling

**Steps.** The core integrates the Shiu leaky integrate-and-fire (LIF) model [@shiu2024drosophila] at dt = 1 ms with exact exponential updates; the 1.8 ms delay and 2.2 ms refractory period round to 2 steps, tested by E1 at dt = 0.1 ms. The front end steps at Delta t_fe = 5, 10 or 20 ms of model time (flyvis was trained at 20 ms [@lappalainen2024connectomeconstrained]; default 10 ms [design; verify: flyvis below 20 ms]), fixed at D1 and held between steps.

**Time-scaling factor s.** Robot scenes are slow for fly circuits: at the platform's design maximum travel speed of 0.4 m/s, an object passed 1 m abeam moves across the eye at most about 23 deg/s (0.4 rad/s), and looms have l/|v| of hundreds of milliseconds, so the slow base calls for a large s. One model millisecond therefore stands for s ms of robot time, so the core sees angular speeds and expansion rates multiplied by s and model-time delays last s times longer; qRTF is measured against robot time. WP1 fixes s in October 2026, analytically from the registered T1 and T3 design distributions (speed cap, clearances, obstacle and agent sizes and speeds), and every instance shares it:

```math
s = \arg\min_{s \in \{1,\,3,\,10\}} \sum_q \bigl|\ln(s\,\rho_q)\bigr| ,
```

over the values meeting the latency ceiling (section 1.3), with q over T4/T5 angular speed and LPLC2 and giant-fibre l/|v|, and rho_q the design value over the published tuning optimum, inverted for l/|v| [verify: optima and sources]. The ceiling uses declared upper bounds until E1 measures L_fe and L_core; if these exclude the chosen s, the next lower admissible value is registered at D1, and WP2 checks rho_q on the twin as a dated amendment. The D1 note lists L per value; the D2 closed-loop pilot runs the chosen s and the next lower one, the others being sensitivity runs.

**Robot time.** Readout and harness constants are set in robot time, unscaled by s: tau_r = 50 ms (section 6.1), the label lag and its grid (section 6.4), tau_cmd = 40 ms (section 6.7), the sync period and the 1 s echo-state window (docs/04); neuron constants, delays, Delta t_fe and flyvis dynamics are model time.

**Sync.** Core and body exchange data every round(20 / s) core steps (20 or 21 ms of robot time), or round(50 / s) if the research computer cannot hold qRTF <= 1 (H5). Encoders take the newest sample older than each stream's measured pipeline delay; the nanoScan3 scanners run at 33 Hz and the fisheye IMUs at 200 Hz [verify: base odometry and sonar rates]. Simulation runs in lockstep with 200 Hz physics [design]; on the robot the core runs free, and a backlog above two sync periods zeroes the command and flags the run.

### 1.3 Latency budget

```math
L = L_{cap} + L_{link} + L_{sync} + s\,(L_{hold} + L_{fe} + L_{core}) + \tau_r + L_{cmd} + L_{ros} + L_{steer}
```

| Term | Stage | Value |
|---|---|---|
| L_cap | exposure, GMSL2, ISP, ZED SDK on the capture computer (ZED Box Orin NX or research computer), plus Ethernet transfer if the ZED Box streams the frames [verify: capture path] | 10 ms plus [measure] |
| L_link | wireless link, tethered mode only | [measure] |
| L_sync | wait for the sync boundary | 0 to 21 ms |
| L_hold | front-end hold (model time) | 0 to Delta t_fe |
| L_fe | front-end dynamics (model time) | [measure: step response] |
| L_core | VPN-to-DN path (model time) | [measure] |
| tau_r | readout filter (robot time) | 50 ms |
| L_cmd | command smoothing (robot time) | 40 ms |
| L_ros | ROS 2 transport | [measure] |
| L_steer | swerve module reorientation | [verify: slew rate] |

**Latency ceiling.** A candidate s is admissible only if

```math
s\,(L_{fe} + L_{core}) \le t_{stop} - L_{rest}(s),
```

with t_stop the stopping time from the speed cap at the base's braking limit [verify: braking limit] and L_rest(s) the other terms. L_fe and L_core are medians over the connectome and the D1 regime-check instances (section 4.1), so the ceiling favours no instance; other terms take declared upper bounds until measured.

E1 measures the chain on the docs/02 bench rig by mid-December 2026, WP5 on the robot; simulation injects each controller's measured latency, and the H5 target is registered with Paper B. In tethered mode (before D3) only the 1,442 column values per frame (about 0.17 MB/s in 16-bit floats), range sectors and twist cross a wireless link; no wired tether is used while the robot moves.

### 1.4 The frozen, hashed input map

The input map holds every point where the core meets the outside: the flyvis member, the added units and their scale, column directions, interface synapses, g_fe, VPN receptive-field centres and bins, encoder target sets, the P1, PEN, PFN and FC2 targets (X3 and X4 only), the DN pool and RO-bio types, each core neuron's side, column or glomerulus and hemilineage or neuropil class (N3c, N3t, N3s, N4s, N9), the lesion-exclusion set, the task-subgraph nodes, Delta t_fe, s, the label lag and all defaults. It is hashed (SHA-256) in two parts (docs/06), an anatomical part shared by every rung and a private calibration part (camera poses and intrinsics, body masks and W, which disclose the sensor layout) published as a hash only; both hashes enter every run log and the OSF pre-registration [@osf2026], and a mismatching run does not start.

The map is derived once from the original male-cns v1.0 anatomy, never from a null graph (Ommatid's degree-preserving control re-derived its column map from each shuffled graph [@ommatid2026repo]), and every rung, lesion and reference substrate reuses it; BANC (X2) [@bates2026distributed] gets its own map from the same code. The FlyWire v783 replication (N7) [@dorkenwald2024neuronal] follows the table below, with a brain-only core, no RE2 targets and the brain-only male-CNS core as comparator; a FlyWire model failing D1 gates (a) to (d) is not a replication.

| Item | male-cns v1.0 | FlyWire v783 |
|---|---|---|
| Signs | `consensusNt`, else `celltypePredictedNt` where it names GABA or glutamate (docs/01) | per-type majority of per-neuron predictions [@eckstein2024neurotransmitter], same GABA and glutamate rule; per-neuron calls for untyped neurons |
| Columns per eye | male-cns annotations [@hoeller2026organization] | Matsliah et al. [@matsliah2024neuronal] with `eyemap_T4` directions [@zhao2025eye]; mirrored right eye only where no left-eye assignment exists [verify: left optic lobe coverage] |
| VPN and DN types | male-cns types and superclasses | VPNs from Matsliah et al., others from FlyWire annotations [@schlegel2024wholebrain; @flywire2026codex]; DNs matched across datasets [@sturner2025comparative] |
| Side (N3c, N3t, N3s, N4s) | `somaSide`, `rootSide` for DNs | FlyWire side field [verify] |
| Column or glomerulus (N3s, N9) | male-cns fields [verify] | Matsliah et al. columns; glomeruli from FlyWire annotations [verify] |
| VPN receptive-field bin (N3s) | section 2.5 | same rule |
| Class (N3c) | hemilineage, else the neuropil with most synapses | same rule |

Replay is exact across instances (docs/04 section 1.4): open-loop sets are teacher rollouts on registered seeds, DAgger rollouts [@ross2011reduction] fit closed-loop readouts only, encoders are deterministic, and Poisson afferents share one seed per episode across instances.

Shared and set before task data (docs/04 section 1.3) are s, g_fe (with central-to-VPN edges cut), Delta t_fe, the added units' scale, encoder gains, P1 levels and the label lag; per-superclass scale factors, if D1 gates (b) to (d) need them, make the core partly tuned, and H1 is reported with and without them.

## 2. Vision: the shared front end

### 2.1 Cameras

The eyes are the four base cameras C01 to C04, Stereolabs ZED X One S with the 1.38 mm fisheye lens [@stereolabs2026zedxone] (AR0234 sensor, global shutter, 204 x 137 deg in the 1920 x 1200 frame, an IMU in each). They are level at 0.246 m and look out through 26 x 20 mm windows in the base's upper shell: C01 front at (0.325, 0, 0.246) m facing +x, C02 rear at (-0.334, 0, 0.246) m facing -x, C03 left at (0, 0.284, 0.246) m facing +y and C04 right at (0, -0.284, 0.246) m facing -y (enclosure front faces in `base_link`, roll 0 until a calibration image fixes it; base URDF, rev 0.4). Stereolabs' Isaac Sim extension gives the lens as an OpenCV fisheye (equidistant) model with f = 460 px, principal point (960, 600) and coefficients (0.07, 0.0061, -0.0018, -0.00037); these values seed W and the twin until the on-robot calibration replaces them [measure].

The four feed the platform's ZED Box Orin NX over GMSL2, two per port group, at 1920 x 1200 and 60 fps [verify: whether the four cables can move to a ZED Link Quad on the research computer for trial windows, with ZED Link driver support for the ZED X One S, or whether the base stack streams the frames to the research computer over Ethernet without software changes on the platform computer]. This one mode is area-downsampled for the eyes and used at full size for the detector's rectified crops (section 6.5); 960 x 600 binned at 120 fps is a latency variant for flicker-free light only [verify: trial-room lighting; binned mode on the ZED X One S]. Exposure and gain are fixed; the 10 ms exposure spans one 50 Hz mains flicker period. Simulated eyes are generic RTX cameras with the OpenCV fisheye model and the measured intrinsics at the same poses, without Stereolabs' ZED extension [@nvidia2026isaacsim], temporal anti-aliasing and DLSS off [verify: Isaac Sim defaults]. On Isaac Sim 6.0.1 the fisheye renders only to 90.1 deg off the boresight (the lens's outer 12 deg each side is missing), hence the 88 deg cut of section 2.3, and that an unconverged ray-tracing denoiser makes repeated renders of one stage differ, so image statistics compared across runs use fixed render settings and repeated renders; the WP0 simulator spike re-checks both on the pinned release.

### 2.2 Lattice and viewing directions

The front end is flyvis as published: a 721-column hexagonal lattice whose 734 parameters were fitted to optic flow [@lappalainen2024connectomeconstrained; @flyvisrepo2024]. One declared ensemble member [verify: member and ranking], copied for the two eyes (1,442 columns), serves every condition; these are the only trained parameters upstream of the readout.

Viewing directions come from the micro-CT eye map of Zhao et al. (`reiserlab/eyemap_T4`, GPL-3.0, downloaded at run time), measured in another animal and spanning about -90 to +90 deg of elevation and 20 deg contralateral to 160 deg behind [@zhao2025eye]; flyvis hex coordinates are anchored on its equator row and central meridian, and facets outside flyvis's hex radius stay unsampled [verify: coordinate fields]. Male-cns columns, about 892 per eye [@hoeller2026organization; @nern2025connectomedriven], get directions the same way [verify: existing correspondence] and take the nearest flyvis column; one farther than a column spacing from all of them is held at the grey-field output and counted.

The mapping is accepted before E2 only if the lattice axes align within a pre-set angle [design: 15 deg] with the per-column dendritic orientations of male-cns T4 neurons, and the mapped LPLC2 receptive-field centres tile the covered field without gaps.

### 2.3 Sampling

Each pixel i of a camera's 240 x 150 sampler image (area-downsampled by 8 from 1920 x 1200, so f = 57.5 px and about 1.0 deg per pixel at the image centre under the equidistant model [design]) has a ray u_i, computed through the camera's calibrated OpenCV fisheye model and pose and expressed in `eye_origin` axes, and column c with direction v_c takes

```math
p_c = \frac{\sum_i w_{ci} Y_i}{\sum_i w_{ci}}, \qquad
w_{ci} = \Omega_i\, m_i\, a_{c k_i} \exp\!\left(-\frac{\angle(u_i, v_c)^2}{2\sigma^2}\right), \qquad
\sigma = \frac{\mathrm{FWHM}}{2\sqrt{2\ln 2}},
```

with Omega_i the pixel solid angle, k_i the camera of pixel i, m_i a fixed pixel mask and a_ck the assignment of column c to camera k. Each column samples the camera whose boresight is nearest to v_c in angle (a_ck = 1, else 0), with a cosine feather over +/-5 deg around each seam, the direction 45 deg from two adjacent boresights [design]; blending whole overlaps would double near objects, which shift between neighbouring cameras by parallax (section 2.6). m_i is 0 on the camera's body mask (the pixels that see the robot) and beyond 88 deg off its boresight, and 1 elsewhere; the 88 deg cut applies to simulation and real data alike, because the simulator renders only to 90.1 deg (section 2.1) [design]. Each body mask is measured from one image per base camera taken on the robot in WP0, before the input map is built [measure], and reproduced in the twin. The FWHM is 5 deg [verify: value], narrower than the measured acceptance angles of 7.7 to 9.5 deg [@juusola2017microsaccadic], which are sensitivity variants. W is sparse (about 130 pixels per column near a boresight, more towards the seams, where fisheye pixels subtend less), built offline per calibration with a 3-sigma cut; a column less than half covered by unmasked pixels, including every column that sees only masked pixels, takes the fixed grey value. Online and in Isaac Sim, frames are linearised [verify: ZED SDK transfer function], area-downsampled and multiplied by W.

The real replay benchmark (docs/04 E4) releases these 1,442 values per frame and each camera's 240 x 150 sampler image, so conventional encoders can be scored against the ladder; bystander frames are deleted [verify: DPIA]. It states which calibration it ships, and if the platform owner clears it, each camera's W is the public substitute for extrinsics.

### 2.4 Luminance, spectral channels and resampling

Luminance is Y = w_R R + w_G G + w_B B, weighted to the Rh1 sensitivity over the camera response [verify: sources], divided by the frame-mean luminance low-passed at tau_ad = 1 s [design] and scaled to the mean of flyvis's training stimuli [verify: flyvis input range], so out-of-distribution lighting (T4) arrives as changes of contrast and structure. The resampler holds the newest frame when a front-end step (s Delta t_fe) is shorter than a frame and averages the frames it spans when longer.

flyvis is achromatic [verify: flyvis input convention]. R8 is blue-sensitive in pale (Rh5) and green-sensitive in yellow ommatidia (Rh6), not ultraviolet [@salcedo1999blue]; a chromatic X4 variant drives R8 from the matching camera channel [verify: male-cns pale and yellow labels] and holds R7 at grey. The dorsal rim, HB eyelet and ocelli are not modelled, so the compass loses the dorsal MeTu input [@garner2024connectomic]. Open-loop probes follow the stimulus hygiene of docs/04 section 1.9 (frame-locked stimuli, grey surround, matched controls), since Ommatid's looming response was an artefact of surround fill [@ommatid2026repo].

### 2.5 Front-end outputs onto the VPNs

Front-end output types are the flyvis types (T4, T5, Tm, TmY, photoreceptors and others) and the added units below, wherever they synapse onto VPN dendrites in male-cns. A male-cns neuron n of a flyvis type is represented by the flyvis cell phi(n) of its type in the column assigned to n's column, or, without a column annotation, per synapse by position [verify: male-cns column fields]; an added unit represents itself. VPN k receives

```math
I_k(t) = g_{fe} \sum_{n} \mathrm{sgn}_n \, c_{nk} \, f\big(V_{\phi(n)}(t)\big),
```

with c_nk the male-cns synapse count, sgn_n the core's transmitter sign (docs/01; disagreements with flyvis are listed), f the flyvis release nonlinearity and g_fe one gain, set at D1 with every central-to-VPN edge cut so that VPN mean rates under the D1 stimuli reach a preset target [design]; the current enters through the core's 5 ms synaptic filter.

**Added optic-lobe units.** A first-week WP1 query (section 7) finds the optic-lobe types missing from flyvis among the inputs of each DN-projecting VPN type, the H3 targets and LC10a. Lobula plate intrinsic (LPi) neurons likely give LPLC2 its inhibition by inward motion [@klapoetke2017ultraselective] [verify: LPi synapses onto LPLC2 and LPLC1], without which D1 gate (b) would probably fail; lobula intrinsic (Li) neurons feed LC4, LC16 and LC10a, and Li22 carries a state mechanism behind X3 [@schretter2024social] [verify]. Missing types presynaptic to VPNs, at least LPi and Li, therefore run as graded front-end units, one per male-cns neuron, with the flyvis median time constant and resting potential. As flyvis weights are sign times a fitted scale per type pair times mean counts per column offset [@lappalainen2024connectomeconstrained], an edge into an added unit takes the median fitted scale of flyvis edges from its presynaptic type (between added units, of same-sign flyvis edges [design]) times per-offset mean male-cns counts; the units' outputs enter I_k. Gate (b) runs on D1 stimuli only, with the units at 1, 0.5 and 2 times that scale, in that order, and the first passing scale is registered; if none passes, the version without added units is registered if it passes, and otherwise gate (b) fails and its registered consequence applies (docs/04 E1). The shared front end favours no instance. Other missing types are not simulated; papers list the VPN types with under 50% of their input synapses covered [design].

**Fixed interface.** Every edge onto a VPN (from the front end, another VPN or a central neuron) and every core edge with most synapses in optic-lobe neuropils belong to the interface, so rungs rewire only from VPN axons onward. Central edges onto VPNs stay active, but no central feedback reaches the front end; all VPNs, graded HS and VS cells included, are LIF units. Nothing in the interface is rewired, lesioned or retuned; open-loop front-end output is cached per stream, condition and s (docs/06). The front end (two copies of about 45,700 units and 1.5 million synapses [verify: flyvis network size], plus the added units) steps densely and the core is event-driven, so docs/04 section 3 costs them separately.

**Receptive-field bins (N3s).** A VPN neuron's receptive-field centre is the synapse-weighted mean direction v_c of its interface synapses from columnar front-end neurons, in the eye supplying most of them, binned per eye into 6 azimuth by 3 elevation bins [design]. N3s swaps VPN output edges only within (VPN type, bin, post type, side), because LPLC2 and LC4 form retinotopic synaptic gradients onto their DN targets [@dombrovski2023synaptic] and camera loss removes part of the field; N3t, without bins, is the within-type topography step, and the changed share of VPN output edges is reported separately (docs/04 E2).

### 2.6 Coverage limits

**Elevation.** Level fisheyes cover about -68 to +68 deg of the eye's -90 to +90 deg [@zhao2025eye] at the boresights and about -63 to +63 deg at the seams, limited by the frame height, before the body mask (covered columns: <computed in WP3>); uncovered columns take the grey value in every condition. Most of the dorsal field with the compass's ceiling cues is therefore sampled. **Body mask.** Self-occlusion is a coverage risk: renders from the enclosure front face estimate that robot geometry within 150 mm fills 22% of each fisheye's rendered field with box geometry, and 73% (front, C01), 40% (rear, C02) and 54% (sides, C03 and C04) with the detailed base shell. The real lens stands 13.9 mm further out and its entrance pupil is unknown, so the renders may overstate the loss; the WP0 images fix the masks, and WP3 reports covered columns after masking. **Rear.** The wedge |phi| > 160 deg stays blind, as in the fly. **Parallax and seams.** The fisheyes' front faces lie r_c = 0.28 to 0.33 m from `eye_origin`, along their boresights (entrance pupils unknown). A point at distance d seen alpha off a boresight is displaced by about r_c sin(alpha) / d rad, away from that boresight; nearest-camera assignment keeps alpha at or below about 45 deg (50 deg within the feather), so the displacement reaches one column (0.079 rad) at about 9 r_c (2.6 to 3.0 m). At a seam the two cameras displace a point in opposite directions, so a wedge of about (r_1 + r_2) sin(45 deg) / d, or 0.43 / d rad, of the scene at distance d falls outside both cameras' assigned columns (about 25 deg at 1 m, one column spacing at 5.5 m), and within the feather the two displaced views cross-fade. WP3 logs both errors against distance.

### 2.7 Denser lattice for detection range (E10, Paper C)

At 4.5 deg per column a 0.45 m wide person spans two columns at 2.9 m and reaches LC10a's lower size bound of about 8 deg [@hindmarshsten2021sexual] at 3.2 m; a 0.25 m tall pet spans two columns at 1.6 m (geometric estimates, unchanged at the 0.246 m camera height, where such a pet spans about -9 to 0 deg of elevation at 1.6 m). For E10 only, flyvis runs on a lattice of half the spacing [verify: flyvis support for other lattice sizes] and each male-cns front-end neuron takes the mean of its four nearest dense cells, which doubles these distances and leaves interface and core unchanged.

### 2.8 Degradations at the interface

T4 acts in L1, so every substrate receives the same degraded input. A dropped camera contributes no pixels: its columns pass to the two neighbouring cameras, each used up to 88 deg off its boresight with the larger parallax of section 2.6 (one precomputed W per lost camera [design]), and the wedge around the lost boresight that neither reaches (about +/-2 deg at the horizon, wider away from it and after the body masks) takes the grey value. Transient frame loss repeats the last frame set; lighting and texture shifts act in the renderer or the recorded scene; 'lidar off' and 'sonar only' act at the range encoders, never at L0. No degradation touches the carrot or the twist.

## 3. Range

Flies neither measure range nor echolocate, so every route from lidar or sonar into the core is a sensor substitution, as in FLYNN [@wang2026flynn] and an earlier male-CNS robot [@noyanov2026malecnsrobot]. Encoders read `sensor_msgs/LaserScan` and `sensor_msgs/Range`, so they run unchanged on Isaac Sim data (RTX lidar with the shipped nanoScan3 profile, RTX Acoustic sensor or raycast fallback [@nvidia2026isaacsim]) and on the robot [verify: nanoScan3 profile on the pinned release].

Two SICK nanoScan3 safety laser scanners at the front-left and rear-right corners, diagonally opposed, scan the plane z = 0.197 m, each over 275 deg with its 85 deg blind sector towards the body; together they cover 360 deg at 0.17 deg and 33 Hz, and both scans are expressed in `base_link` before clustering and sectoring [verify: whether the Pro I/O variant streams measurement data to sick_safetyscanners2 over Ethernet]. On Isaac Sim 6.0.1 a second RTX lidar returned zero points without error on a building-sized stage, so the WP0 spike re-checks two lidars on the pinned release and an empty scan is never accepted. Eight ultrasonic sonars, one per bumper segment, look out through 30 mm bores in the bumper plates at z = 0.0385 m, below the scan plane, at headings 0, +/-45, +/-90, +/-135 and 180 deg [verify: beam angle, range and rate; interface for the analog 0 to 10 V output]. Sectors S0 to S7 are 45 deg wide, centred on phi = 0 (front), 45, ..., 315 deg, so each holds one sonar on its axis.

### 3.1 RE0: none (primary for H1 and H3)

Range reaches only the L0 protective fields, the localisation that places every controller's carrot (section 5.2), the teacher (section 6.4), the Nav2 and DR-SPAAM baselines [@jia2020drspaam] and the logs (u_goal's walls come from the floor plan). With no range-based speed governor anywhere, the core and its readouts get no range information under RE0.

### 3.2 RE1: synthetic looming

Lidar clusters (split at range jumps above 0.1 m + 0.02 d) are tracked by a constant-velocity Kalman filter, giving each object j a distance d_j, bearing phi_j and half-width r_j (at least 0.05 m); each sonar gives one object on its axis with a 0.25 m half-width prior [design]. Then

```math
\theta_j = 2\arctan\frac{r_j}{d_j}, \qquad
\dot\theta_j = -\frac{2\, s\, r_j\, \dot d_j}{d_j^2 + r_j^2}, \qquad
I^{\mathrm{LPLC2}}_n = g_\theta \max_j a_{nj}\, G(\theta_j), \qquad
I^{\mathrm{LC4}}_n = g_{\dot\theta} \max_j a_{nj}\, [\dot\theta_j]_+ / \dot\theta_{\mathrm{ref}},
```

with G a Gaussian in angular size [verify: peak and width from Ache et al. 2019] and a_nj the share of neuron n's receptive field covered by a disc of diameter theta_j at (phi_j, 0). LPLC2 carries angular size and LC4 angular velocity to the giant fibre [@ache2019neural], and LPLC2 is looming-selective [@klapoetke2017ultraselective]. Receptive fields here use each neuron's T4/T5 (LPLC2) or lobula columnar (LC4) interface synapses (section 2.5). The maximum keeps one obstacle seen by both sensors from doubling the drive; objects beyond 5 m or below 2 deg are ignored.

LPLC2 and LC4 serve escape; in walking flies LPLC1 slows the animal for objects on a collision course [@tanaka2022neural] and LC16 drives backing through the moonwalker DNs (MDN) [@sen2017moonwalker], which RE1 reaches only through the core. RE1 makes range and camera looming converge by where it injects, identically in every instance, so it tests routing of a substituted signal, not fusion, and is H2's positive control (docs/04 E6-A).

### 3.3 RE2: mechanosensory entry (primary for H2)

Per sector q, proximity is p_q = clip((d_max - d_q) / (d_max - d_min), 0, 1), with d_min = 0.2 m, d_max = 3.0 m [design] and d_q the minimum lidar or sonar range. A sector's afferents fire Poisson spikes at 200 p_q Hz, within the 20 to 220 Hz Shiu et al. used for Johnston's organ (JO) input [@shiu2024drosophila], and alternate between lidar and sonar in bodyId order, so the core combines the sensors. The pre-registered body-level somatotopic map follows the JO subgroups, which separate near-field sound from gravity and wind [@kamikouchi2009neural; @yorozu2009distinct], and the central map of leg touch receptors [@elabbady2026central].

| Sector | Target set (half lidar, half sonar) |
|---|---|
| S0 front | JO deflection-sensitive subgroups (C and E), both antennae [verify: male-cns JO annotation] |
| S1 front-left, S7 front-right | ipsilateral foreleg bristle afferents |
| S2 left, S6 right | ipsilateral midleg bristle afferents |
| S3 rear-left, S5 rear-right | ipsilateral hindleg bristle afferents |
| S4 rear | abdominal bristle afferents, both sides [verify: annotation] |

Set sizes: <query result>. Vision and range enter different superclasses, so a shared obstacle code across modalities (H2) can only come from the core. Documented convergence of looming and touch lies on the backing DNs: MDN integrates antennal touch [@liessem2026control] and LC16 recruits MDN [@sen2017moonwalker] [verify: convergence with LC16 targets]. The documented JO input to the giant fibre comes from the sound-sensitive A and B subgroups through mixed electrical and chemical synapses [@pezier2014engrailed] [verify: subgroups], while RE2 drives C and E. WP1 therefore reports the chemical path weight from the S0 targets to DNp01 and to MDN; if the giant-fibre weight is negligible, the H2 rationale rests on MDN alone, and the target set stays unchanged, since choosing targets by their wiring would build convergence into the connectome. The slow-or-back component is H2's primary target (docs/04 E6-A). E6-C adds a head-bristle map [@calleschuler2026comprehensive] and a wind variant feeding the repulsion vector F = sum_q p_q u_q into LNa after the ventral P-FN airflow code [@currier2020encoding] [verify: male-cns LNa and P-FN names]; wind also shifts the compass [@okubo2020neural].

### 3.4 REr: random afferents

REr injects an encoding's signal into random neurons of its targets' superclass, matched on count, on shortest-path distance to the DN pool (for RE1 also to DNp01) and on out-degree decile, all on the original graph. REr(RE1) draws from VPN types that are not looming-selective (excluding LPLC1, LPLC2, LC4, LC16 and the pursuit set), each neuron driven through its own receptive field; REr(RE2) draws from other non-visual sensory afferents. Both exclude every other input-map neuron and come as 99 hashed draws for open loop and 20 for closed loop, with distance distributions reported in E6-C.

## 4. Core

### 4.1 Neurons, weights and drive

The core holds every male-cns v1.0 neuron that is neither an optic-lobe intrinsic neuron nor a photoreceptor (count: <query result>), as LIF units with the Shiu parameters [@shiu2024drosophila] (V_rest = V_reset = -52 mV, V_th = -45 mV, 20 ms membrane time constant, 2.2 ms refractory period, 5 ms exponential synapses, 1.8 ms delay, 0.275 mV per synapse), rounded as in section 1.2. Weights are w_ij = g sgn_i c_ij, raw counts times sign times one global gain, as in the Shiu model that E1 validates; input normalisation is a sensitivity variant (docs/01).

Rewirable edges have both ends in the core, a postsynaptic partner that is not a VPN and most synapses outside optic-lobe neuropils; our own generators rewire only these (graph-tool is a cross-check, docs/06), counts travelling with edges and per-sign in-strength restored afterwards (docs/01). A rate shadow with identical wiring serves R2, R3 and the reservoir descriptors.

Background drive, a constant current into every core neuron, is tuned with g per instance (docs/04 E2). If the D1 regime check on the connectome and pilot N5, N1 and N3s instances fails (docs/04 E1), independent Poisson background, or drive into the afferent superclasses only as in the Shiu model, replaces it; the Shiu port and the D1 gates run at the matched operating point.

**Electrical coupling (Paper C option).** The connectome has no gap junctions, although lobula plate tangential cells (LPTCs) drive descending neurons largely electrically in blowflies [@haag2007integration; @wertz2008nonlinear] and Drosophila has similar descending neurons [@suver2016array] [verify: electrical share in Drosophila]. WP1 reports the chemical effective weight from the LPTC set to DNa01 and DNa02. If silencing the LPTC set lowers their asymmetry by less than 50% (gate (d) sub-check [design]), Paper C registers H3 as a single dissociation (docs/04 E5) or adds a declared electrical term g_el (V_i - V_j) on registered LPTC-DN pairs, identical in every instance [design].

### 4.2 Task subgraph for onboard runs

For H5 an anatomical rule without edge weights restricts the core to all VPNs; neurons with at least 20% [design] of their synapses in the task's neuropils, namely AOTU, the central complex (PB, EB, FB, NO), LAL and GNG, plus PVLP, PLP, AVLP, IPS, SPS, VES, WED, GOR and EPA for the obstacle routes (optic glomeruli, LPTC outputs, most DN dendrites) [verify: male-cns ROI names]; the DN pool; and VNC neurons on DN-to-ascending loops of at most two synapses. The rule is written before E2 and sized to the D3 budget (count: <WP1 query>); nulls are generated on the full core and restricted to the same nodes. WP1 reports the share of the connectome's effective VPN-to-DN weight (docs/04 E2) the subgraph keeps, at least 80% for deployment [design], and D3 reports its open-loop I_deg against the full core. The other D3 option, N9, is the sparse expected-connectivity graph (docs/04 E2); its dense one-unit-per-type-per-column form, for the rate shadow and compressed deployment, is also tested for equivalence, which below the interpretability floor counts only as lossless compression for deployment (docs/04 E2).

### 4.3 Tonic P1 arousal drive (X3, declared)

Pursuit is state-gated in flies (P1 activity sets LC10a gain [@hindmarshsten2021sexual], arousal raises AOTU019 gain [@collie2026specialized], social state alters vision [@schretter2024social]) and the core has no neuromodulation, so X3 (Paper D) declares a tonic current into the male-specific P1 neurons [verify: P1 type names in male-cns v1.0]: off or at two levels set by the P1 mean rate on the D1 pursuit stimulus (a small dark target at about 75 deg/s [@hindmarshsten2021sexual]) [design], fixed before X3 is registered and identical in every instance. For the male-specific route LoVP92 -> VES200m -> DNg13 [@berg2025sexual], LoVP92's receptive field is first checked against the camera band of about +/-68 deg (section 2.6), and DNg13 is read directly, not through RO-lin.

## 5. Self-motion, goal and central-complex inputs

### 5.1 Body twist and reafference

Module i sits at (x_i, y_i), x_i = +/-0.200 m and y_i = +/-0.2475 m (base URDF); its steer angle delta_i comes from the absolute encoder on the steer axis and its wheel speed u_i = r_w omega_d,i / 5.36 from the encoder on the drive rotor (rate omega_d,i) through the 75/14 = 5.36:1 drive reduction, with wheel radius r_w = 0.0508 m; u_i cos delta_i = v_x - omega y_i and u_i sin delta_i = v_y + omega x_i are solved for (v_x, v_y, omega) by least squares, with the yaw rate from the fisheyes' IMU gyroscopes (200 Hz). The base URDF has no base IMU; the platform's sensor inventory lists one [verify: part and location]. The twist reaches the teacher, u_goal (section 6.4) and the learned baselines, never the core in Papers A and B; nerve-cord afferents stay silent except RE2 targets, so ascending self-motion neurons [@chen2023ascending] reflect descending drive only.

**Visual reafference.** The robot's own motion does reach the core, as optic flow, which in teacher-driven replay predicts the H1 target e_perp (section 6.4) with no obstacle seen. Each arm therefore has an ego-motion-only replay, passed through every instance under the same degradation and scored as I_ego with the same nested cross-validation. In simulation each H1 episode is re-rendered along the same camera pose trajectory with clutter and agents hidden; on the robot each logged phase-1 course is re-driven along the same trajectory under AMCL tracking with the movable clutter removed (walls and fixed furniture stay), recording the same camera streams. In both arms the H1 statistic is I - I_ego per instance, the uncorrected I a secondary, and H2's camera-only readout is always fitted on ego-residualised states (docs/04 E3, E6-A).

### 5.2 Carrot (T1) and the goal and twist rule

For T1, waypoint-conditioned local navigation, a shared global planner (Nav2 SmacPlanner2D, frozen configuration [@macenski2023desks]) runs on the floor plan only (walls, doors, fixed furniture) and every sync period publishes a carrot on the path 2.5 m ahead [design], or the goal when closer. Pose comes from ground truth in simulation and AMCL on the robot for every controller and condition ('lidar off' included), as localisation is a harness function. The carrot, as bearing phi_c and distance d_c in `base_link`, reaches the teacher, u_goal and the learned baselines as the goal features f_c = (sin phi_c, cos phi_c, min(d_c, 2.5 m)); Nav2 follows the same path, and arrival is within 0.3 m.

**Goal and twist rule.** In Papers A and B no FC2, PEN or PFN drive and no carrot or twist input enters the core; engineered entries exist only for X3 and X4. A goal written into FC2 would reach the DNs through PFL3 and the EPG ring, which N1, N3t and N3s scramble or blur by construction, giving the connectome a goal share no degradation removes. The DN pool is scored instead on e_perp (section 6.4). Two checks run at this interface (docs/04 section 1.9). Under T4.4 (all cameras grey, RE0) the refit DN-pool R^2 on e_perp must stay below 0.01 for the connectome and every rung median, or Stage 1 is blocked. In the goal leak test, the R^2 of f_c decoded from the connectome's nominal DN states is compared with each confirmatory rung's median; if it exceeds a rung median by more than Delta, g_hat's goal basis is extended by a fixed nonlinear basis in phi_c and d_c (harmonics of phi_c to third order and Gaussian bumps in d_c at 0.5 m spacing [design]) and the test is repeated once, and if it still fails, H1 against that rung is reported as goal-confounded (class 5, unresolved), with the reason stated. The R^2 of e on f_c is a descriptor.

### 5.3 Central-complex inputs (X4 only, gated)

These inputs serve X4 (Paper D) only, if D1 gate (e) shows an EPG bump that forms, persists and rotates under PEN drive (Biswas et al. needed four cell-type scale factors for this [@biswas2024fly]). Their gains and phases are calibrated on the original graph, an asymmetry in the connectome's favour that X4 declares.

- **PEN (angular velocity)** shifts the bump [@green2017neural; @seelig2015neural; @kim2017ring]: I_PEN,L/R = g_PEN [+/- s omega]_+ + b, sides fixed at D1 [verify: sign; which PEN types].
- **PFN (translational velocity)** feeds the travel-direction estimate in hDeltaB [@lu2022transforming; @lyu2022building]: population k with preferred direction alpha_k near +/-45 or +/-135 deg receives I_PFN,k = g_v [b_v + s v_body . (cos alpha_k, sin alpha_k) / v_ref]_+ [verify: side-to-angle assignment].
- **FC2 (goal).** PFL3 compares the FC2 goal with heading to steer [@mussellspires2024converting] and synapses onto DNa02 [@westeinde2024transforming]. The goal or home bearing phi_g enters as a bump I_FC2,j = g_g exp((cos(phi_g + delta - beta_j) - 1) / sigma_g^2), with beta_j calibrated through PFL3 steering and delta measured per episode from the EPG phase; E9's control writes it into a size-matched random set of fan-shaped-body neurons.

The visual compass needs plastic ring-to-EPG synapses [@fisher2019sensorimotor], an inhibitory Hebbian rule registered with X4 and identical for every instance. Homing uses the core's own path integration [@stone2017anatomically] only if gate (e) passes, else a declared engineered integrator outside the core, delivered as phi_g.

## 6. Readouts

### 6.1 Features and the DN pool

Every L3 head reads only the DN pool, the male-cns descending superclass (count: <query result>; FAFB, FANC and MANC hold 1,315 to 1,347 DNs [@sturner2025comparative]), named after Namiki et al. [@namiki2018functional] and shared by every instance; no head reads a VPN, a lesion target or an injection site. Features are filtered rates in spikes per model second, updated every model step dt as r-bar_i(t + dt) = r-bar_i(t) exp(-s dt / tau_r) + s S_i(t) / tau_r (S_i the spike indicator), with tau_r = 50 ms of robot time, or 50/s ms of model time. Command-like DNs recruit wider DN networks [@braun2024descending], so trained readouts use the whole pool.

### 6.2 RO-bio

RO-bio applies fixed formulas to named types (r-bar_(t,S), the mean over type t on side S), in HM-c only.

- **Yaw.** Rotation is close to linear in the left-right difference of DNa01 and DNa02 [@rayshubskiy2025neural]: omega_bio = g_omega [(r-bar_(DNa01,L) + r-bar_(DNa02,L)) - (r-bar_(DNa01,R) + r-bar_(DNa02,R))] [verify: sign, by unilateral stimulation in E1]. DNg13 [@yang2024finegrained] is read only for X3.
- **Forward.** P9 (DNp09) and BPN start distinct forward programmes [@bidaye2020two] and oDN1 promotes walking [@sapkal2024neural]: f = sum over {P9, BPN, oDN1} of (r-bar_L + r-bar_R), v_fwd = v_max tanh(g_v f).
- **Reverse.** MDN drives backward walking [@bidaye2014neuronal; @sen2017moonwalker], scaled by the number of active MDNs [@liessem2026control] [verify: scaling result]: v_back = v_back,max n_MDN / N_MDN, with n_MDN the MDNs above r_on.
- **Stop.** A drop of DN-population activity, d = 1 - R(t) / R-bar (R the pool-mean filtered rate, R-bar its calibration median), sets h = clip((d - d_0) / (d_1 - d_0), 0, 1); then v_x = (1 - h) v_fwd - v_back and omega = (1 - h) omega_bio, so MDN activity offsets forward drive even during a halt. Foxglove, Bluebell and BRK, which halt walking in feeding and grooming [@sapkal2024neural], are not DNs and are only logged.
- **Escape.** A giant-fibre (DNp01) spike [@ache2019neural] latches (v_x, v_y, omega) = 0 for 0.5 s, since the base cannot jump.

In T1, u_goal (section 6.4) replaces the forward term: v_x = (1 - h) v_x,goal - v_back and omega = (1 - h)(omega_goal + omega_bio) [design]. Gains and thresholds follow one percentile rule per instance on a shared calibration set.

### 6.3 Holonomic modes

No sidestep DN is known, and DNa01 and DNa02 also predict sideways velocity, strongly correlated with rotation [@rayshubskiy2025neural]. In **HM-c** (primary), v_y = kappa_c omega, putting the centre of rotation at x = -kappa_c, with kappa_c the fly's slope of sideways on rotational velocity scaled by body length [verify: slope, sign and body lengths] (kappa_c = 0 as a sanity check); RO-lin trains v_x and omega, and every label and u_goal obey the same coupling (docs/04). In **HM-d** (engineered, built only if Paper D needs it), v_y is a free RO-lin output. No mode reads hDeltaB, which encodes the fly's estimated travel direction, not a command [@lu2022transforming].

### 6.4 Goal controller, RO-lin and RO-all

**Teacher chains.** The frozen teacher (docs/04 section 1.5) labels every T1 step with its command y and with y_free, its counterfactual chain along the logged trajectory. y_free takes the logged pose, twist and carrot; sees floor-plan occupancy (walls, doors, fixed furniture) instead of lidar-plane occupancy, and no agents; keeps its own warm start, previous command and smoothing state, never the executed command; and shares y's MPPI noise draws at every step, unless the solver is deterministic [design]. "Obstacles" thus means clutter and agents only, online and offline. Both replay arms label from lidar-plane occupancy (docs/04), so the chains need no new recordings; on the robot the teacher itself, with DART noise and clean labels [@laskey2017dart], drives the phase-1 H1 and H2 courses (docs/04 E4). The D2 note reports a teacher noise ceiling (e across two MPPI seeds).

**Target.** The obstacle-attributable command e = y - y_free keeps sustained avoidance and removes walls, dynamics and most goal dependence without a fitted nuisance model. g_hat, gradient-boosted trees of e on f_c [design] (basis extended only under the section 5.2 leak rule), cross-fitted once on teacher data over scene-block folds and frozen, removes the rest: the primary target is the goal-orthogonal e_perp = e - g_hat(f_c) = y - u_goal. The twist enters no nuisance model; the partial R^2 of DN features beyond the measured twist is a secondary (docs/04).

**Shared goal controller.** In closed loop u(t) = u_goal(t) + W^T x(t) + b, with u_goal = y_free + g_hat and the chain run online along the actual trajectory; it uses the floor plan, harness pose, twist and f_c, never clutter or agent states. If it does not fit the D3 onboard budget, a twist-free linear law (a ridge regression of y_free on (sin phi_c, cos phi_c, min(d_c, 2.5 m), 1), fitted once on teacher data) replaces the chain for every Paper B controller, declared, and labels stay y - u_goal. Every controller (connectome, rungs, N6, reference substrates, RO-bio and every learned policy: IL-GRU, PPO-GRU, IL-N5, IL-N6, every H4 arm) is a residual on this one frozen u_goal, which has no trainable parameters and alone is the floor controller all must beat.

**DN path.** Features are standardised, x_i = (r-bar_i - mu_i) / max(sd_i, 1 Hz), with training-fold statistics, and each output has a bias:

```math
(W^\ast, b^\ast) = \arg\min_{W,\,b} \sum_t \lVert e_\perp(t) - W^\top x(t + \ell) - b\rVert^2 + \lambda \lVert W\rVert^2 .
```

lambda comes from nested, scene-blocked cross-validation over 17 log-spaced values from 10^-4 to 10^4, with the information retained reported on the outer folds. One rule fixes the label lag ell for every instance: the median latency from an input step at the eyes to half-maximum of the filtered DN-pool response, measured in E1 at the chosen s over the connectome and the D1 regime-check instances pooled, in robot time and rounded to the sync period; shifts of 0 to 200 ms (robot time, 40 ms steps) are a sensitivity analysis. Open loop refits the DN path on degraded states for H1 (docs/04); closed loop fits W per instance on its DAgger data, labelled y - u_goal.

**Budget.** Under HM-c the trained navigation outputs, v_x and omega, each have N_DN weights and a bias: 2(N_DN + 1) parameters, about 2,600 for N_DN near 1,300, detection heads excluded. Baselines are matched on trainable parameters; compute is reported separately, never matched.

**N6 and RO-all.** N6 (no core) is defined once, in docs/04 section 1.6: "all VPN front-end currents, filtered by τ_r (plus the four-kernel variant), reduced to N_DN dimensions by one fixed, seeded random projection (as for DINOv2); the random subset is a sensitivity. ESN and NG-RC take the same full vector." The currents are the I_k of section 2.5; under RE1 or RE2 the filtered encoder drive is appended unprojected [design]. N6 is the encoder-only baseline with matched temporal filtering [@kuklev2026survives], the reference for the core's value added, dI = I(connectome) - I(N6), and H2's negative control, as its features share nothing across modalities. RO-all fits the same problem on a hashed, superclass-stratified subset of 10,000 core neurons from streamed sufficient statistics, excluding neurons within two synapses (edges of at least 5 synapses) of any injection site (the VPNs and the RE1, RE2, REr, X3 and X4 targets), so it cannot read near-copies of the input; the exclusion falls back to one synapse if fewer than 20,000 neurons remain eligible [design].

### 6.5 Detection heads and sanity checks

Labels come from simulation ground truth and, on the robot, from the external tracker (docs/02).

- **Loom head (trained; H3, E10):** per sector, the time-to-contact class of the nearest approaching object [design: class bins].
- **Optomotor read (H3):** the DNa01/DNa02 difference of section 6.2 under imposed yaw, a steering function the LPTCs (HS, VS and others) carry, partly through electrical synapses (section 4.1); it is the second function of H3's double dissociation (docs/04 E5).
- **Target-bearing head (trained, X3):** bearing of the nearest small moving target.
- **Presence and class heads (E10):** per-sector agent presence and a softmax over none, human and pet.
- **Fixed loom alarm (RO-bio family, E10 only):** a DNp01 spike, or MDN rate above the 99th percentile of agent-free calibration runs.

Detection baselines are the Ultralytics nano model pinned at the Paper C registration [verify] (YOLO11n [@ultralytics2024yolo11] as the current example) on TensorRT, running on rectified perspective crops of the full-resolution fisheye frames [design], with a multi-object tracker and a box-expansion time-to-contact estimate tau = h / (dh/dt) under the same trigger rule and matched false alarms; DR-SPAAM on lidar [@jia2020drspaam]; late fusion; and a single-type LPLC2 looming model [@zhao2023fly]. "Connectome" wording in C5 needs the median-N5 heads as comparator (docs/04 E10). Every run reports the readout sanity checks of docs/04 section 1.9 (DN activity, since a fly-inspired controller had zero descending output [@guan2026humanoid]; state substitution; N6) and both map hashes.

### 6.6 Baseline and reference observations

IL-GRU and PPO-GRU [@schulman2017proximal], at matched trainable parameters and at standard size, observe the normalised column luminance of section 2.4 (64 sectors [design] at matched size, all 1,442 columns at standard size), range per configuration (none under RE0, theta and theta-dot per sector under RE1, p_q under RE2), the measured twist and f_c. A front-end variant of each takes the flyvis outputs pooled into the same sectors instead of luminance (projected to 64 inputs by a fixed, seeded matrix at matched size [design]), so GRU and core differ only after the front end. IL-N6 feeds the N6 vector (section 6.4) through the core's 2(N_DN + 1)-parameter readout on the same DAgger schedule. All add their output to u_goal, and the degradations of section 2.8 apply unchanged.

Reference substrates use the same interface, goal controller and DN-path solver: a small tuned leaky ESN [@jaeger2001echo] on the full N6 vector, NG-RC [@gauthier2021next] on its 64 leading principal components, and DINOv2-small patch features [@oquab2023dinov2] sampled at the 1,442 column directions with the section 2.3 kernel and projected to N_DN dimensions by a fixed, seeded random matrix [design]. An optional ViNT or NoMaD model [@shah2023vint; @sridhar2024nomad] takes the camera images [verify: availability for this camera set-up].

### 6.7 Command path, watchdog and safety

1. **Saturation:** |omega| <= omega_max; (v_x, v_y) scaled by min(1, v_cap / ||v||), with v_cap the trial type's fixed speed cap, at or below the platform's design maximum travel speed of 0.4 m/s.
2. **Smoothing:** c_k = c_(k-1) + (T_sync / tau_cmd)(c_raw - c_(k-1)), tau_cmd = 40 ms of robot time [design]; it only removes steps at sync boundaries.
3. **Rate limit:** |Delta v| <= a_max T_sync, |Delta omega| <= alpha_max T_sync.
4. **Swerve inverse kinematics** in the base controller: delta_i = atan2(v_y + omega x_i, v_x - omega y_i).

The teacher's closed-loop commands pass the same stages.

**Watchdog.** The base drive controller, or the safety PLC monitoring a heartbeat, stops the base when no valid command arrives within 100 ms [verify: base command timeout, else a PLC heartbeat]; the backlog check of section 1.2 is the first layer.

**L0.** The two SICK nanoScan3 safety laser scanners (protective fields up to 3.0 m) and the safety PLC stay active on the robot and are never overridden; they are certified for the specified test object, not for animals, and each trial type has a documented safety configuration (docs/04). A contact is a collision; a protective stop ends the trial as a failure and is logged separately. Sixteen inductive switches, two per bumper segment, detect contact on all eight segments, so the robot logs a contact as well as the tracker [verify: switch states readable by the research computer]; a failed switch reads "not pressed", so a missing bumper event does not rule out contact. In simulation L0 is a logger: a breach of the modelled field, or a contact, ends the episode as a failure and never brakes the robot.

## 7. neuPrint query cookbook

neuprint-python 0.6.4 [@neuprintpython2026package] serves exploration only (token in `NEUPRINT_APPLICATION_CREDENTIALS`); annotation strings are listed first, never assumed.

```python
from neuprint import Client, NeuronCriteria as NC, fetch_neurons, fetch_adjacencies
c = Client('neuprint.janelia.org', dataset='male-cns:v1.0')
vpn, _ = fetch_neurons(NC(superclass='<visual projection>'))
_, iface = fetch_adjacencies(NC(type='T4[a-d]|T5[a-d]|Tm.*|TmY.*|<other flyvis types>', regex=True),
                             NC(bodyId=vpn.bodyId.tolist()), omit_rois=True)   # interface synapses
dn, _ = fetch_neurons(NC(superclass='<descending>'))                           # DN pool
pre, vin = fetch_adjacencies(None, NC(type='LPLC1|LPLC2|LC4|LC16|LC10a|<DN-projecting VPN types>',
                                      regex=True), omit_rois=True)   # WP1 week 1: flyvis, missing or core input
```

Angle brackets mark strings from the annotation listing [verify: male-cns names of the VPN superclass, BPN, oDN1, P1 and the JO subgroups]. The map is built from the flat-connectome Feather files (annotations 13 MB, transmitters 42 MB, weights 1.1 GB) [@malecns2026download; @janelia2026malecns], downloaded and hashed once [verify: file names]. Simulation never queries neuPrint. Counts differ between the preprint (166,691 neurons), the Cell paper (166,700 neurons, 11,710 types [@berg2026sexual]) and web tools, so each count names its source and version.

## 8. Future skin (WP7, Paper D)

The skin reuses the RE2 machinery with the group's tactile sensors [@proesmans2022modular; @proesmans2023unfoldir] and the touch maps that aim grooming [@calleschuler2026comprehensive; @elabbady2026central]: taxels map onto the body map [verify: mapping rule], pressure taxels drive bristle afferents, ToF taxels use a proximity code (an engineering analogy), and a DN-pool head moves the touched surface away, against random taxel assignment.

## 9. Declared deviations

| Deviation | Test or report |
|---|---|
| flyvis as published (734 fitted parameters), shared | D1 gate (a); favours no rung |
| Eye directions from another animal; nearest-direction mapping; mirrored left eye | T4-orientation and LPLC2-tiling checks; gate (b) |
| LPi and Li at a flyvis-derived scale; other missing optic-lobe types absent; HS and VS as LIF | gate (b) without the units and over the scale grid; coverage per VPN |
| No gap junctions; optional electrical LPTC-to-DN term (Paper C) | gate (d) sub-check |
| Every edge onto a VPN fixed; no central feedback to the front end | changed input-to-DN weight per rung (docs/04 E2) |
| Four projection centres 0.28 to 0.33 m from `eye_origin`, one camera per column by nearest boresight (feathered +/-5 deg at the seams), each cut at 88 deg; elevation about +/-68 deg | parallax displacement and seam wedge against distance (WP3) |
| Fixed per-camera body masks, measured on the robot and reproduced in the twin | covered columns after masking (WP0, WP3) |
| Achromatic input; R7, dorsal rim, HB eyelet and ocelli not driven; FWHM 5 deg [verify: value] | chromatic R8 variant (X4); 7.7 and 9.5 deg kernels (E3) |
| Delta t_fe with hold; luminance normalisation; fixed exposure | gate (a) at three steps; T4 lighting |
| s from design distributions; robot-time constants; 2 ms rounding | L per candidate s; WP2 twin check; next lower s at D2; 0.1 ms parity |
| Constant background drive; scale factors if D1 needs them | regime check and fallback; H1 with and without factors |
| Range as looming (RE1) or touch (RE2) | REr (E6-C); RE1 as H2's positive control |
| Carrot and twist outside the core; walls in u_goal | e_perp; leak checks (docs/04 section 1.9) |
| Visual reafference without efference copy | ego-motion replay in both arms; I - I_ego |
| Anatomical onboard subgraph (H5) | kept effective weight; I_deg against the full core (D3) |
| FlyWire rules of section 1.4 | gates (a) to (d) on FlyWire |
| PEN, PFN and FC2 drive calibrated on the original graph (X4) | gate (e); random fan-shaped-body target (E9) |
| Tonic P1 current without neuromodulation (X3) | drive level as a factor (E11) |
| RO-bio fixed rules; HM-c pivot scaled from the fly | RO-bio against RO-lin |
| Nerve-cord afferents silent except RE2 targets; trained human-pet class head | declared; E10 baselines |
| Raw-count weights; PLC fields and speed cap outside the core | normalised inputs; protective stops as failures |
