# Experiment protocols

Status: Plan v0.4.1, 2026-09-29: v0.4 (revised after three internal review rounds; design frozen for PI revision) with the platform update. PI: Francis wyffels (Ghent University, IDLab-AIRO).

This protocol authority fixes how E1 to E12 are run and analysed before any main-run data exist; section 3 holds the plan's only compute, robot-hour, PI-day and storage ledgers, and the PI-day ledger sets the dates. Rationale is in [docs/01](01-research-plan.md), interfaces in [docs/05](05-interface-spec.md), hardware and ethics in [docs/02](02-materials.md), code in [docs/06](06-repo-blueprint.md). In the reservoir-computing paradigm with a connectome as a fixed dynamical substrate [@jaeger2001echo; @maass2002realtime; @verstraeten2007experimental], a shared, frozen front end (eye sampler, flyvis optic lobe, added graded optic-lobe units; L1) drives a frozen male-CNS core (L2, from the visual projection neuron (VPN) axons onward), and only the readout (L3) is trained; in Papers A and B no waypoint, goal or twist signal enters the core. [verify] marks unverified facts, "(design)" our own choices. Paper A holds E1 to E4, E6-A and E7-lite; WP6 carries Papers B and C, WP7 the optional Paper D.

## 1. General rules

### 1.1 Units of inference

The male-cns v1.0 connectome [@berg2026sexual] is one instance; scenes, episodes and seeds describe variability within it, never samples of "the connectome". Wiring claims rest on rank tests against the structure ladder (E2) on simulated and real robot sensor replay (K = 99 each), with a registered directional criterion in closed-loop simulation; on the physical robot the connectome meets one median rung instance and baselines, which tests transfer and deployment, not wiring. Replication means another animal: FlyWire v783 [@dorkenwald2024neuronal] in Paper A (N7, rule in E4) and BANC v888 [@bates2026distributed] as exploratory X2. Analyses on the same reconstruction are robustness analyses, never replications.

### 1.2 Rank tests, effect size, outcome classes and power

For a statistic s where larger is better, `p = (1 + #{k : s_k >= s_0}) / (K + 1)`, with ties counted against the connectome s_0 (H2 uses mid-ranks). Statistics are unclipped R² or task scores. The minimum p is 0.01 at K = 99, 0.02 at K = 49, 0.025 at K = 39 and 0.048 at K = 20, so a K = 20 comparison is estimation only.

- **Multiplicity.** Holm's procedure [verify: add Holm 1979 to references.bib] at α = 0.05 within each family (H1: N1 and the type-level rung of E2, per open-loop arm; H2: N1 and N4s); requiring several arms to pass is an intersection of tests and needs no correction.
- **Effect size.** Every result reports `z = (s_0 - mean(s_k)) / sd(s_k)`, the percentile, the null histogram and the raw difference D = s_0 − median(s_k).
- **SESOI**, set at D2 in task units from rung-pilot medians only: Δ = 0.2 × (best pilot rung median − median N5) in I_deg, at least 0.01 in R²; if that gap is not positive, Δ = 0.2 × (I(N6) − median N5), same floor. Δ_2 follows the same rule for H2.
- **Outcome classes**, one per confirmatory rung, exclusive and exhaustive, in order of precedence: (1) *above*: Holm-adjusted p ≤ 0.05 and D ≥ Δ; (2) *significant, below the SESOI*: Holm-adjusted p ≤ 0.05 and D < Δ; (3) *equivalent*: the 90% interval of D (bootstrap over held-out scene blocks and instances) within ±Δ; (4) *inferior*: that interval entirely below −Δ, or a descriptive lower-tail rank p ≤ 0.05, with N4 (whose swaps add no shortcuts) as the registered diagnostic; (5) *unresolved*: everything else, including a rung at the reliability cap that fits no class 1 to 4, and a goal-confounded rung (section 1.9, item 7b).
- **Reliability rule.** The pilot measures each paired connectome-minus-instance difference (common random numbers) on two disjoint sets of test blocks, in simulation and on the real pilot session (E4); replay is lengthened until its noise SD is below 25% of max(the rung's null SD, Δ), up to three times the planned replay; classes 1 to 4 take precedence over the cap. The same rule on the pilot closed-loop subset sets the episode count (at most 90 per condition).
- **Seeds.** Every instance, the connectome included, enters a test with one core seed; nine more seeds of the connectome and both N9 forms serve only the reliability estimate.
- **Power.** As p approaches 1 − Φ(z), more instances cannot rescue a small z. Binomial power (normal nulls, independent rungs and arms, connectome noise at 25% of the null SD; both rungs required):

| z | 1 − Φ(z) | One open-loop arm | Both open-loop arms | Closed-loop criterion | H1 decision |
|---|---|---|---|---|---|
| 1.0 | 0.16 | < 0.01 | < 0.01 | 0.54 | < 0.01 |
| 1.5 | 0.067 | 0.06 | < 0.01 | 0.96 | < 0.01 |
| 2.0 | 0.023 | 0.50 | 0.25 | > 0.99 | 0.25 |
| 2.5 | 0.006 | 0.93 | 0.87 | > 0.99 | 0.87 |
| 3.0 | 0.001 | > 0.99 | > 0.99 | > 0.99 | > 0.99 |

Power reaches 0.8 at about z = 2.3 for one open-loop arm, 2.4 for the H1 decision, 1.2 for the closed-loop criterion and 2.0 for a single K = 99 test; if the closed-loop cap binds, that column is recomputed with the measured noise.

### 1.3 Exchangeability: fixed and tuned quantities

The rank test assumes exchangeability: every free parameter is shared interface derived once from the original anatomy, or set by one a priori procedure and budget for every instance, the connectome included.

| Quantity | Set on | Rule |
|---|---|---|
| Front end (eye sampler, flyvis ensemble [@lappalainen2024connectomeconstrained; @flyvisrepo2024], LPi and Li units), eye map, edges onto VPNs, range targets, DN pool, RO-bio types | Original anatomy | Frozen and hashed (SHA-256); a mismatching run does not start |
| Added-unit scale; g_fe | D1 stimuli (g_fe with central-to-VPN edges cut) | Scale rule, first value passing gate (b) in the order 1, 0.5, 2, else no added units (E1); VPN rates at a preset target |
| Weight rule, gain-grid centre | E1 | Count × sign × one global gain [@shiu2024drosophila]; normalised inputs as sensitivity |
| s | T1 and T3 design distributions, October 2026 | Analytic rule, latency ceiling (E1) |
| Scale factors, only if gates (b) to (d) fail | Per instance | Gate responses as a priori targets, same budget, connectome included; H1 with and without |
| Operating-point targets | D1 note | Per-superclass rate bands (0.5 to 5 Hz, design) under the D1 stimuli; DN criterion (section 1.9, item 1a) |
| Global gain, background drive | Per instance | One 4 × 4 grid (16 evaluations), one loss, ties to the lower gain |
| Encoder gains; readout features | Sensor statistics; a priori | One rule (docs/05); DN rates filtered with τ_r = 50 ms of robot time, standardised by max(SD, 1 Hz) |
| Label lag ℓ | E1 latency | One value (section 1.13) |
| Ridge λ | Per instance and outer fold | Nested CV over 17 log-spaced values (1e-4 to 1e4) |
| y_free, ĝ, u_goal | Teacher data | Shared (sections 1.5 and 1.6) |

Out-of-band instances stay in the test; a secondary H1 uses in-band instances only, and a rung with over 10% of its instances out of band differs in dynamical regime, not in routing. The raw spectral radius is a descriptor only [@rajan2006eigenvalue; @churchland2026determinants; @caluwaerts2013spectral]; the E1 regime check and the supplementary E3 grid test operating-point dependence [@costi2025drosophila].

### 1.4 Task, datasets and common random numbers

**T1, waypoint-conditioned local navigation among walking people.** Office, laboratory, corridor and home-like layouts with ten to 30 obstacles and up to six walking people (NavIsaacLab [@xia2026navisaaclab] or `isaacsim.replicator.agent` [@nvidia2026isaacsim]), 10 to 25 m between start and goal, 90 s limit; the T1 and T3 design distributions (speed cap, at or below the platform's design maximum travel speed of 0.4 m/s; clearances, obstacle and agent sizes and speeds) are registered in the scene configuration (docs/06) in October 2026. Obstacles are clutter and agents; walls and fixed furniture form the floor plan, on which a frozen Nav2 SmacPlanner2D gives every controller a carrot 2.5 m ahead each sync period. H1 and H2 scenes hold only obstacles crossing the nanoScan3 scan plane at 0.197 m, no glass (glass and low obstacles, which stay below that plane, are Paper C classes). Pose is ground truth in simulation and AMCL on the robot; courses keep a minimum passage width derived from the footprint (0.727 × 0.632 m over the bumper plates), the geometry of the trial protective fields and a margin (docs/02; design). Simulation has a fixed speed cap, no range-based governor, one pinned simulator version, a robot loaded from the base URDF (rev 0.4, `sim/assets/base/base.urdf`; docs/06), and L0 as a logger that ends the episode as a failure.

**Seeds and scene blocks.** An episode seed fixes layout, textures, lighting, agent paths, start and goal; a core seed fixes the initial core state and any background noise. A scene block is one episode in simulation and one course run through one clutter arrangement on the robot; folds and bootstraps resample whole blocks. Seed lists are disjoint, hashed and shared by all instances (common random numbers); pilot scenes and pilot null seeds never enter a confirmatory test.

**Datasets.** Open-loop sets are teacher-driven rollouts in both arms (E4), half with DART-style action noise under clean labels [@laskey2017dart] (Gaussian, 20% of the command range, design), replayed identically to every instance with front-end outputs cached. DAgger data [@ross2011reduction] serve only closed-loop readouts (a teacher-data fit, then three rounds of 20 episodes per instance). Offline command prediction correlates imperfectly with closed-loop driving [@codevilla2018offline; @codevilla2019exploring], hence the closed-loop criterion and the proxy-validity check.

### 1.5 Teacher

The teacher is a privileged local planner in the student's action space [@chen2020learning], an MPPI-style sampling controller in PyTorch that sees, within 5 m, lidar-plane occupancy (simulated or logged, so both open-loop arms label from the same input), agent states (ground truth in simulation, the external tracker on the robot) and the carrot. Costs are progress, clearance, social clearance, smoothness and the speed cap (2 s horizon, design). It acts in (v_x, ω) with v_y = κ_c ω (HM-c; HM-d only if Paper D needs it), keeps a chosen passing side until abeam, and in closed loop passes the student's saturation, smoothing and rate limits. After a quality bar (success at least 95%, no validation collision, 5th-percentile human clearance at least 0.5 m; design) it is frozen and hashed. It drives the phase-1 courses and labels real replay; Nav2 never labels.

**Obstacle-free chain.** y_free is a counterfactual chain of the same teacher along the logged trajectory: from the logged pose, twist and carrot it sees floor-plan occupancy only (walls, doors, fixed furniture; on the robot, the map made before clutter is placed), no clutter and no agents, and it keeps its own warm start, previous command and smoothing state, never the executed command. It shares y's MPPI noise draws at every step, or the solver is deterministic. Run online along the actual trajectory, the same chain is the teacher part of u_goal. E6-C's glass and low-obstacle classes use a declared ground-truth-occupancy variant.

### 1.6 Controllers and baselines

**Target.** H1 and H2 fit the goal-orthogonal command e⊥ = e − ĝ(f): e = y − y_free is the obstacle-attributable command, f = (sin φ_c, cos φ_c, min(d_c, 2.5 m)) the carrot's goal features and ĝ gradient-boosted trees of e on f, cross-fitted once on teacher data over scene-block folds and frozen (design). e keeps sustained avoidance without goal, wall or dynamics terms; no twist enters e⊥, and the R² of e on f is a descriptor.

**RO-lin (primary).** Command `= u_goal + W'x` (docs/05 section 6.4): x the standardised DN-pool features, W fitted to e⊥ with 2(N_DN + 1) trained parameters under HM-c (about 2,600 [count from WP1], detection heads excluded), and u_goal = y_free + ĝ(f), the online chain plus the frozen ĝ, identical for every controller and alone the floor controller. If the chain misses the D3 budget, a twist-free linear law on (sin φ_c, cos φ_c, min(d_c, 2.5 m), 1), fitted once to y_free, replaces it for every Paper B controller, declared. RO-all (secondary) reads a hashed, superclass-stratified 10,000-neuron subset excluding neurons within two synapses of any injection site; RO-bio (R0) is descriptive.

**N6 (no core)**, defined here once: all VPN front-end currents, filtered by τ_r (plus the four-kernel variant), reduced to N_DN dimensions by one fixed, seeded random projection (as for DINOv2); the random subset is a sensitivity. ESN and NG-RC take the same full vector. The currents are the I_k of docs/05 section 2.5 and the kernels 20, 50, 200 and 1,000 ms [@kuklev2026survives]; under RE1 or RE2 the filtered encoder drive is appended unprojected. IL-N6 is N6 under the closed-loop procedure (same 2(N_DN + 1) readout, same DAgger schedule), IL-N5 the same on the median N5 instance.

**Reference substrates** (same target, readout and CV): N6; a leaky-tanh echo state network of 1,300 units tuned in 16 evaluations [@lukosevicius2009reservoir]; NG-RC [@gauthier2021next] on the 64 leading principal components of the N6 input (design); DINOv2-small features [@oquab2023dinov2] sampled on the eye lattice and projected to N_DN dimensions.

**Learned baselines.** IL-GRU (RO-lin's teacher, DAgger schedule and data) and PPO-GRU [@schulman2017proximal], at matched trainable parameters (about ten units) and at about one million, take the docs/05 section 6.6 observations; a front-end variant of each (-fv) sees pooled flyvis outputs instead of luminance, so it differs from the core only after the front end. PPO has progress, collision, clearance and smoothness rewards, a privileged critic and 16 hyperparameter evaluations. Five seeds each, reported as interquartile means [verify: add Agarwal et al. 2021 to references.bib]. Every learned policy, H4 arms included, adds its output to u_goal; "matched" means matched trainable parameters, and inference cost is reported, never matched.

**Other references.** A Braitenberg vehicle; optic-flow balance plus a looming trigger [@serres2017optic; @zhao2023fly]; optionally ViNT or NoMaD [@shah2023vint; @sridhar2024nomad] [verify: availability for our camera set-up]; Nav2 [@macenski2020marathon; @macenski2023desks] (MPPI, omnidirectional model, shared path, lidar and sonar layers (eight sonars, one per bumper segment [verify: beam angle and range]), common speed cap, 16 tuning evaluations; frozen, released and reported as omnidirectional, with its lidar kept in every condition).

### 1.7 Degradation battery T4

Training randomisation (every learner and closed-loop readout) covers lighting and texture within training ranges, 50 Hz flicker, IMU bias, wheel slip, steering-rate limits, latency jitter and the seen dropout set T4.S (frame loss up to 200 ms; persistent loss of the left, right or rear camera with probability 0.2 per episode, design). Held-out perturbations never enter training or DAgger data. A dropped camera contributes no pixels: its columns pass to the two neighbouring fisheyes up to 88 deg off their boresights, and only columns no remaining camera covers (a thin wedge about the lost boresight, and columns left with body-masked pixels only) take the fixed grey value (docs/05 sections 2.3 and 2.8).

| ID | Perturbation | Used in |
|---|---|---|
| T4.S | Seen in training (above) | Beside held-out results |
| T4.1 | Front camera lost | H1 |
| T4.2 | Front and left cameras lost | H1 |
| T4.3 | Three cameras lost, rear kept | H1 |
| T4.4 | All cameras lost | H2 range-only set, pipeline check, E6-C, E10 |
| T4.5 | Both lidars removed from L1 | E6-C |
| T4.6 | Sonar only | E6-C |
| T4.7 | Out-of-distribution lighting (illuminance, colour temperature, hard shadows) | H1 |
| T4.8 | Out-of-distribution textures | H1 |
| T4.9 | Glass partitions [verify: RTX lidar and acoustic behaviour on glass] | E6-C |

Under RE0 range never enters the core, so H1 and H3 use vision perturbations only. On real replay, T4.1 to T4.3 act in the eye sampler (checked against physical covers), T4.7 is a lighting state excluded from the nominal set and T4.8 a held-out building zone. With four fisheyes every horizon direction lies in two cameras' fields, so camera loss removes less of the field than the number of lost cameras suggests: at the horizon and before the body mask, T4.1 leaves a wedge of about 4 deg uncovered, T4.2 about 94 deg and T4.3 about 184 deg, and in T4.1 the side cameras take over the front at the edge of their image circles, with parallax from projection centres 0.28 to 0.33 m from the base centre, and only where the body mask measured in WP0 leaves them a view. The patterns stay as registered. A T4.1 too mild to pass the pilot's condition-entry rule (E3) leaves H1 without a change of design, T4.2 and T4.3 remaining the strong camera-loss conditions; since Δ comes from rung-pilot medians over the entering conditions, a milder T4.1 changes Δ's value, not its rule.

### 1.8 Metrics

| Metric | Definition |
|---|---|
| Information retained I | Unclipped R² of a readout refit on an instance's states (nested, scene-blocked CV) predicting e⊥; mean over v_x and ω |
| pSPL | π · min(1, ℓ_π / p): π the completed fraction of the global path, ℓ_π its length, p the executed length [verify: add Anderson et al. 2018 to references.bib] |
| Success | Within 0.5 m of the goal in time, with no collision and no protective-field event |
| Collisions, protective-field events per km | Contact (on the robot from the bumper switches and the external tracker, section 1.12); simulated L0 breach or real protective stop; each ends the episode as a failure |
| Human clearance | From the external tracker; 5th percentile and share below 0.5 m |
| TTC at response onset | Range over closing speed when a response (slowing, backing, stop) or alarm starts; a miss scores 0 s |
| Optomotor asymmetry | Left-right difference of DNa01 and DNa02 rates under imposed yaw at three speeds |
| qRTF | Wall time over robot time per control period with I/O [@senk2025constructive] |
| Energy, inference cost | External-meter energy per step, total and idle-subtracted; spikes and front-end updates, or multiply-accumulates |

Impairment of an error metric is its relative increase, so larger is always worse.

### 1.9 Validity checks

Reported for every configuration entering a comparison.

1. **Readout sanity** [@guan2026humanoid]: (a) at least 20% of the DN pool is task-modulated (Mann-Whitney p < 0.01) at a mean rate of at least 1 Hz; (b) another episode's core state changes commands beyond the seed spread and at least halves closed-loop pSPL. Failing configurations are reported as encoder-driven.
2. **Encoder-only control:** N6 and its four-kernel variant, with E3's core value added.
3. **Reconstruction edges:** nearly closed sets and truncated neurons [@kopel2026preregistered]; H1 to H3 are repeated without them, and a flipped conclusion is reported as fragile.
4. **Echo state, input-dependent** [@manjunath2013echo]: two runs from different replay states on the same input must bring the RMS difference of z-scored DN rates below 5% of their SD within 1 s of robot time and keep it there; a failing condition is flagged degenerate, and a secondary H1 uses conditions passed by the connectome and 95% of each family.
5. **Stimulus hygiene** (D1 gate, E5, E10, E11): frame-locked stimuli, fixed grey surround, and matched-luminance and matched-motion-energy controls, since Ommatid's looming response came from surround fill [@ommatid2026repo]; a response counts only if it exceeds both.
6. **Wiring diagnostics:** input-to-DN reachability within one to six synapses (degree-preserving swaps can add shortcuts [@flyconnectomenulls2026repo]) and summed effective weight from each injection set to the DN pool, on which H1 and H2 statistics are regressed; without a positive connectome residual, an advantage is attributed to feedforward routing, not recurrent dynamics.
7. **Leak checks.** (a) *Pipeline check:* under T4.4 and RE0 (all cameras grey) the refit DN-pool R² on e⊥ stays below 0.01 for the connectome and every rung median in both arms (the real arm on its pilot session), or Stage 1 is blocked. (b) *Goal leak test:* the connectome's R² for f decoded from nominal DN states is compared with each confirmatory rung's median, in both arms; if it exceeds a rung median by more than Δ, f in ĝ's gradient-boosted trees is extended by a fixed nonlinear basis in bearing and distance (harmonics of φ_c to third order and Gaussian bumps in d_c at 0.5 m spacing; design, registered now) and the test is repeated once; if it still fails, H1 against that rung is reported as "goal-confounded" (class 5, unresolved) with the reason. No twist-inclusive version is gated. (c) *Ego-motion correction*, for visual reafference, a route to causal confusion [@dehaan2019causal]: each simulated H1 episode is re-rendered along the same camera pose trajectory with clutter and agents hidden, and each real H1 course and the real pilot session are re-driven along the logged trajectory (AMCL tracking) with the movable clutter removed, walls and fixed furniture kept, recording the same camera streams (E4). Every instance runs on these streams under the same degradation and is scored as I_ego with the same nested CV; in both arms the statistic is I − I_ego per instance and condition, the uncorrected I a secondary.

### 1.10 Twin fidelity gate

Registered in Stage 1 and evaluated at D2 on the twin-gate recordings against matched simulated scenes; thresholds by design. Render settings are fixed and hashed [verify: denoiser settle frames on the pinned release], and every simulated gate scene is rendered three times (design), because earlier Isaac Sim 6.0.1 runs showed run-to-run differences between renders of an identical stage from an unconverged RT denoiser (90 settle frames against about 200 recommended); the simulated side pools the repeats, and the render-to-render distance is reported beside each camera statistic. Camera statistics use, in both arms, the columns the eye sampler builds: each fisheye used to 88 deg off its boresight (the simulator renders it only to 90.1 deg) and robot pixels removed by the measured body mask (docs/05 section 2.3).

| Sensor | Statistic | Threshold |
|---|---|---|
| Cameras (four base fisheyes) | Per-column adapted-contrast distribution (Kolmogorov-Smirnov), temporal power spectrum | KS ≤ 0.1; band power within ±25% |
| Motion | Front-end optic-flow magnitude | Median relative error ≤ 20% |
| Lidar (two nanoScan3) | Range error on targets crossing the scan plane at 0.197 m; glass return rate | Median ≤ 3 cm, 95th percentile ≤ 10 cm; within ±0.2 |
| Sonar (eight) | Detection probability against incidence angle, two materials and glass, targets at the transducer height of 0.0385 m | Within ±0.2 per 10° bin |
| Looming | LPLC2 population onset latency to a scripted approach | Within ±20 ms |
| Base, IMU | Swerve step response; Allan variance | Rise time within ±20%; noise within a factor of 2 |

Lidar and sonar are ray-cast in the parallel environments (A2); a single-environment check compares them with Isaac Sim's RTX lidar on the nanoScan3 profile shipped since Isaac Sim 6.0 [verify: on the pinned release] and with RTX Acoustic [@nvidia2026isaacsim], one RTX lidar per building-sized stage at a time, since a second one there returns zero points without error, and an empty cloud counts as a fault, never as a reading.

A failing sensor or condition leaves the confirmatory simulation conditions and is tested on real replay only; if the nominal camera gate fails, H1 is decided on real replay alone. Pending items are dated amendments before any main-run statistic. The twin injects the E1 latency, and the WP5 distribution for E7.

### 1.11 Decision points, pre-registration and descoping

```mermaid
flowchart LR
  E1 --> D1{"D1 end Nov 2026"} --> E2 --> P["Pilot"] --> D2{"D2 end Feb 2027"}
  D2 --> S1["OSF Stage 1"] --> E3 & E4 & E6A["E6-A"]
  E3 --> AM["Amendment 1"] --> L["E7-lite"]
  E1 --> E8 --> D3{"D3 May 2027"} --> S2["OSF Stage 2"] --> H4["E7 2 x 2"]
  S2 --> SC["Paper C registration"] --> E5 & E6C["E6-C"] & E10
```

- **D1 (end of November 2026)**, E1: weight rule, gain-grid centre, the latency check of s, operating-point targets, drive regime, front-end version and added-unit scale, any scale factors and H3's form (gate (d) sub-check), before task data exist; the FlyWire gates decide whether N7 can replicate.
- **D2 (end of February 2027)**, E3 pilot: the items listed there, the twin gate, A1 and A2 against the WP4 window, and descoping. Registered runs execute in full whatever the pilot shows; no venue change is pre-committed.
- **D3 (May 2027)**, E8: the onboard route for Paper B (task subgraph, N9, Jetson AGX Thor [@nvidia2026jetsonthor] (quote needed) or tethered workstation), which also sets the Paper B title; E12 go or no-go.

**OSF** [@osf2026]. Stage 1 is lodged by mid-March 2027, after the label-only checks on the main phase-1 recordings and before any E3, E4 or E6-A main-run data, embargoed until the Paper A preprint. It holds H1 and H2 (H2 exploratory if its entry rule fails), sections 1.2 to 1.10, the Paper A protocols, the generator commit, floor table and type-level rung, all hashes, instance counts, analysis scripts, the D2 outcomes, the declared connectome-dependent choices and the disclosed pilot; a structure ladder on a connectome without a robot appearing before E3 lifts the embargo (docs/01 section 12). Real replay may be recorded and hashed earlier, but no core state is collected on it before Stage 1 except on the real pilot session (E4). Amendment 1, before E7-lite, fixes the median type-level-rung instance and courses. Stage 2 (by the end of July 2027) registers H4, H5 and X1; the Paper C registration (H3, E6-C, E10; November 2027) and those of X2 to X5 precede their analyses. Deviations are dated amendments (docs/06).

**Descoping** follows the order of docs/01 section 10; cuts are made at D2 and recorded in Stage 1; later cuts are dated amendments before the affected data exist.

### 1.12 Logging, exclusions and safety

**Run cards** (MLflow; contents in docs/06, hashes including the male-cns files [@malecns2026download]) are required for every analysed run, and confirmatory runs refuse a dirty tree.

**Exclusions.** Simulator faults are rerun with the same seed; nothing else is excluded, and no instance is added after results are seen. Real trials aborted for external reasons are repeated (up to 20% per condition); controller-caused aborts are failures.

**Safety and ethics.** L0 (the two SICK nanoScan3 safety lidars and the safety PLC) is never overridden; the drive controller or PLC zeroes motion without a valid heartbeat within 100 ms [verify: which the platform supports]; each trial type's safety configuration is reviewed with the platform's safety responsible [verify: who], and contact with a person halts the campaign until a root-cause review is logged. Every trial and simulation episode runs under the fixed speed cap of section 1.4. Contacts are logged by the base's 16 bumper switches (two per bumper segment) [verify: switch states readable by the research computer] as well as by the external tracker. Phase 1 uses empty building zones, phase 2 consenting lab-member actors and phase 3 pets (E10's dog session, robot stationary or at 0.2 m/s or less, design), the last two under ethics approval and the DPIA (docs/02). Platform images need the owner's clearance [verify]; a spot-checked external tracker gives ground truth for people and the pet proxy.

### 1.13 Model time and robot time

One model millisecond represents s ms of robot time (docs/05 section 1.2), so the core runs 1000/s steps per robot second; readout and harness constants (τ_r = 50 ms, ℓ, τ_cmd = 40 ms, the 20 ms sync period, the 1 s echo-state window, episodes, replay durations, qRTF) are in robot time and do not scale with s. The state at t is labelled with e⊥(t − ℓ), ℓ being the median E1 input-to-DN latency pooled over the connectome and the D1 regime-check instances, in robot time, rounded to the sync period; shifts of 0 to 200 ms are a sensitivity analysis. Section 3 costs core runs per model second, so core rows divide by s.

## 2. Protocols

### E1. Engine, Shiu replication and D1 circuit-validation gate

**Purpose.** Validate the engine and show that the model actually run has complete VPN input, a low-rate regime and the circuit properties later tests need. WP1, October to November 2026.

**Design.**
1. Shiu replication on FlyWire v783 [@shiu2024drosophila] with Brian2, GeNN [@gennteam2026release; @knight2018gpus] and PyTorch CSR at dt = 0.1 ms [verify: predictions recoverable]; dt parity at 1 ms, delay and refractory period rounded to 2 steps.
2. Front-end completeness, first week: a neuPrint query splits the input synapses of every DN-projecting VPN type, the H3 targets and LC10a into flyvis types, missing optic-lobe types and core neurons. Missing intrinsic types presynaptic to VPNs (at least LPi and Li) become graded front-end units (flyvis median time constant and resting potential), each edge scaled by the median fitted flyvis scale of edges from the same presynaptic type (from an added unit, of all flyvis edges of that sign; design) times per-offset mean male-cns counts.
3. Graph reports: the interpretability floor on pilot instances (E2); the task subgraph's share of the connectome's effective VPN-to-DN weight (docs/05 section 4.2; at least 80%, design); the chemical effective weight from the LPTC set to DNa01 and DNa02 (E5) and from the S0 targets to DNp01 and MDN (E6-A).
4. Regime check on the connectome and 19 pilot instances each of N5, N1 and N3s over the gain-drive grid: it passes if, for the connectome and at least 90% of each rung's pilot instances, some grid point puts at least 80% of superclasses in band with under 1% of neurons above 100 Hz; otherwise Poisson background, or afferent-only drive as in the Shiu model, replaces the constant current and the check reruns. All gates run at the matched operating point.
5. qRTF over platform × engine × network × steps per launch × drive × s; bench latency by mid-December (docs/02 rig), which sets the simulated latency range and ℓ; energy per frame of the current Ultralytics nano model (YOLO11n) on the Orin.
6. The gate below, and gates (a) to (d) on the FlyWire model (docs/05 section 1.4); a substrate that fails is not a replication.

| Check | Pass criterion (design) | If it fails |
|---|---|---|
| Fraction reproduced on v783; Brian2 agreement | ≥ 0.85 (0.91 published on v630); ≥ 0.95 | Fix the engine |
| dt parity, FlyWire and male CNS | r ≥ 0.95; ≥ 90% of active neurons within max(2 Hz, 0.2 r) | Rate shadow becomes the core |
| Workstation qRTF, full core with front end and I/O | ≤ 0.1 | Rate shadow becomes the core |
| Male-CNS Shiu predictions via `flywireType` | ≥ 0.8 reproduced | Revisit the weight rule |
| (a) T4/T5 direction selectivity through our sampler | Median DSI ≥ 0.8 of the flyvis reference | Fix sampler or mapping |
| (b) LPLC2, LC4 loom selectivity against receding, translating and dimming; added units at 1, 0.5, 2 times the scale rule, in that order, then without | Above both controls in ≥ 80% of 30 trials; first passing version registered | Scale factors; else H3 dropped before Paper C's registration |
| (c) Giant fibre (DNp01) and MDN on looms | GF spikes in ≥ 80% of loom and ≤ 10% of control trials; MDN above controls | As (b) |
| (d) DNa01/DNa02 asymmetry, rotating panoramas; LPTC sub-check | Correct sign in ≥ 90% of trials at three speeds; ≥ 50% lower with the LPTC set silenced | Scale factors, declared; the sub-check sets H3's form (E5) |
| (e) X4 only; (f) X3 only | (e) EPG bump persists 10 s in darkness (drift ≤ 30°) and rotates with PEN drive, PFN home vector decodable after 10 s; (f) a dark target at about 75 deg/s raises LC10a, AOTU019/025 and ipsilateral DNa02 | (e) compass factors [@biswas2024fly] or engineered integrator; (f) tonic P1 drive |

**Time scaling.** s is fixed in October 2026, before any gate, by the docs/05 section 1.2 rule (retinal angular speeds and l/|v| of the registered T1 and T3 design distributions against published T4/T5, LPLC2 and giant-fibre tuning optima [verify: optima and sources]) under the latency ceiling s(L_fe + L_core) ≤ t_stop − L_rest (docs/05 section 1.3), which uses declared bounds until E1 measures L_fe and L_core; if the measurements exclude the chosen s, D1 registers the next lower admissible value. The platform's design maximum travel speed is 0.4 m/s and the trial speed cap lies at or below it, so an object 1 m abeam gives at most about 23 deg/s of optic flow (0.4 rad/s). Slow flow favours a large s, while the short t_stop of a low cap tightens the ceiling; WP1 sets s from both, and no value is assumed here. t_stop is the stopping time at the speed cap, from the fitted field set and the drive's deceleration limits (docs/02 section 8) [verify]; the robot's mass (125 kg in an earlier figure, about 150 kg in a later one used for safety and traction) is not yet reconciled [verify], and until it is the ceiling takes the shorter of the two stopping times. WP2 rechecks the ratios on twin streams, and a different choice is a dated amendment before the pilot, with gates (b) to (d) re-run. The D1 note lists L per candidate; the others are sensitivity runs. Failing gates (b) to (d) bring scale factors (section 1.3); the Orin result does not gate D1.

**Sample size, cost and outputs.** Thirty 1 s trials per Shiu condition and gate stimulus, at least ten per parity condition [@wang2025neuromorphic]. About 35 GPU-hours, one CPU-day of Brian2 [@eon2026flybrainrepo] and two Orin bench days; the reports above and the D1 note.

### E2. Ladder generators, operating point and descriptors

**Purpose.** Generate and verify the ladder, match operating points, compute descriptors. WP3, November 2026 to early February 2027 (section 3.4); the N5, N1 and N3s generators and pilot instances, and the floor shares of N3t and N3c from the block-swap code, in WP1; validated N3t and N3c instances follow in WP3.

**Design.** Rungs rewire only core edges from the VPN axons onward; every edge onto a VPN, or with most of its synapses in optic-lobe neuropils, is fixed interface. Counts travel with edges, and each neuron's excitatory and inhibitory inputs are then rescaled to its original in-strength per sign. Our generators are primary (at least ten swaps per eligible edge, no self-loops or multi-edges [@maslov2002specificity]); graph-tool cross-checks them.

| Rung | Operation (the exact check tests what it keeps) | Change check |
|---|---|---|
| N5 random reservoir | Directed random graph on the core nodes keeping counts, sign ratio, count multiset and in-strength per sign | Degree correlation reported |
| N1 degree-preserving | Signed double-edge swaps keeping degrees and in-strength per sign | ≥ 95% of edges differ |
| N4 path-length-preserving | N1 swaps within (sign; each end's distance from the inputs and to the DN pool) classes | As N1 |
| N4s side-preserving | N4 swaps that keep each edge ipsilateral or contralateral | As N1 |
| N3c coarse class | Swaps within (pre class, post class, sign, side relation) blocks, a class being the hemilineage, else primary neuropil plus superclass [verify: hemilineage field] | ≥ 90% of edges differ |
| N3t type-pair | As N3c with cell types as classes | ≥ 90% of edges between multi-instance types differ |
| N3s topography-preserving | N3t with sides fixed; VPN output edges swap only within (VPN type, receptive-field bin, post type, side), 6 azimuth × 3 elevation bins per eye (design) [@morimoto2020spatial; @dombrovski2023synaptic]; other columnar types within one column [verify: column fields] | Share changed, VPN outputs separately |
| N9 canonical circuit | Sparse: each (type, type, sign, side, column offset) block keeps its connection probability, sampled pairs its mean count (fixed seed) | Floor share |
| Compressed N9 | One unit per type per column, dense block means (rate shadow, D3) | Floor share |
| N2 (secondary) | Counts permuted across existing edges within sign | Input-strength correlation reported |

N4 and N4s swaps keep each edge's distance pair, so no shortcut appears. A VPN's receptive-field centre is the synapse-weighted mean direction of its interface synapses (docs/05 section 3.2); N3t, without these bins, is the within-type topography step. N3c classes come from development and anatomy, not connectivity; untyped neurons are singleton types (share reported). Instances are generated on the full core and restricted to the task subgraph where needed.

**Interpretability floor.** From the graph alone (WP1 on pilot instances, E2 on final ones), each rung and both N9 forms report the fractions of core edges, synapses and effective VPN-to-DN weight that actually change. Effective weight sums, per VPN-DN pair, the products of in-strength-normalised absolute weights along paths of at most three synapses; the changed share is the L1 distance between an instance's matrix and the connectome's over the connectome's total, median over instances (design). A rung is confirmatory only if at least 30% of effective VPN-to-DN weight changes, else it is "too close to the connectome to test", never sufficiency. H1's **type-level rung** is the finest of N3s, N3t and N3c that clears the floor, in the pilot, the main runs and on FlyWire, named in Stage 1; if none does, H1's family is N1 alone and "confirmed" is ruled out. Below the floor an N9 equivalence reads as lossless compression for deployment (D3), never type-level sufficiency. For H2 the floor is computed per injection set: an N3s equivalence needs at least 30% of the RE2-to-DN effective weight to change. An N3s equivalence reads "which partner a neuron has within a multi-neuron type and receptive-field bin does not matter", with the changed share beside it.

**Sample size and procedure.** K = 99 per rung in open loop; in closed loop the first 49 (N1 and the type-level rung, whichever of N3s, N3t and N3c fills the slot) or 20 (N5, N4, other N3 rungs) by generator seed; N4s and N2 open loop only; 19 pilot instances each of N5, N1 and N3s (and the type-level rung if different); 99 each of N5, N1 and the type-level rung for FlyWire. Each instance is checked, scored for the floor, matched (section 1.3), checked for echo state, frozen and hashed; the retained-edge fraction must change by under 1% over the last 10% of swaps.

**Descriptors.** The docs/01 section 5.9 set [@dambre2012information; @legenstein2007edge] for the connectome and all N1, N3s and N5 instances, compared with @kalajdzic2026flybrainreservoir; full information processing capacity for the connectome and 20 each of N1 and N3s. About 40 GPU-hours and 150 CPU-core-hours.

### E3. Simulated ladder (H1, simulated arm)

**Purpose.** H1 on simulated replay and in closed loop. WP4, mid-March to April 2027; pilot in February.

**Hypothesis H1** (RE0, R1, RO-lin, HM-c, s from E1). Under the held-out degradations T4.1 to T4.3, T4.7 and T4.8, the male-CNS DN pool retains more information about obstacle-attributable commands after refit, the precondition for robustness, than N1 and the type-level rung (the finest of N3s, N3t and N3c that clears the WP1 floor).

**Substrates.** Open loop: every rung (E2), N6, the VNC-removed core ("whole-CNS" wording rule) and the section 1.6 references; closed loop adds Nav2, the reactive references, u_goal alone, IL-N6, IL-GRU and IL-GRU-fv.

**Open-loop statistic.**
1. Target e⊥ per step (v_x and ω) at label lag ℓ; per condition, nested scene-blocked CV (five outer folds by scene block, four inner folds choosing λ) gives I_c from the pooled outer-fold predictions.
2. I_deg is the mean of I_c over the entering H1 conditions, I_nom the same on nominal states (both ego-corrected, I − I_ego, section 1.9, item 7c).
3. Nominal adjustment (`analysis/nominal_adjust.py`): within the rung's 5th to 95th nominal percentile, leave-one-out Deming residuals of I_deg on I_nom over the connectome-plus-rung set (error-variance ratio from the D2 test-retest reliability; quadratic as sensitivity), the connectome's residual ranked among the instances'.
4. Outside that band, a nominal-matched test: a registered handicap (Gaussian noise on the standardised DN features; DN subsampling as sensitivity), set on nominal training blocks, brings the higher side down: a connectome above the band to the rung median, or, below it, each rung instance to the connectome's nominal level; the unadjusted I_deg is ranked. It decides only if the D2 null calibration passes in both directions: the four highest-nominal pilot instances per rung (design), handicapped to their rung median, and the four lowest, ranked against median instances handicapped to their level, each average a percentile of 0.5 ± 0.1 (design); if noise fails, subsampling is tried, and with both failing a rung outside the band is unresolved.

**Closed-loop criterion.** Controller u_goal + W'x (W from DAgger per instance), 30 test episodes (or the reliability-rule count) per condition; the statistic is mean pSPL over the H1 conditions, adjusted as in step 3 within the band and at the registered open-loop handicap level outside it, each instance's drop from nominal reported beside it. It holds against N1 or the type-level rung if the connectome exceeds that rung's 80th percentile (K = 49 each); it is directional, not a rank test.

**H1 decision.** Each confirmatory rung gets the class (section 1.2) that both open-loop arms reach (E4 for the real arm), else it is unresolved, with both arm classes reported. H1 is confirmed if both rungs are above and the closed-loop criterion holds against both; an above rung whose closed-loop criterion fails is above on replay only. The abstract follows the per-rung vector (docs/01 section 11, slot "[finest type-level rung above the floor]"), and "navigation" stays in the title only if the closed-loop criterion holds and the proxy-validity correlation is at least 0.5.

**Reported with every H1 result.** Per rung: class, z, percentile, D, nominal percentile and interpretability share; the rung medians and the connectome on a connectome-independent axis from median N5 (0) to I(N6) (1); and, when I_0 − median_N5 exceeds Δ, the gap closed `G_r = (median_r - median_N5) / (I_0 - median_N5)` with intervals, C2's headline. dI_N6 = I_0 − I(N6) and dI_ref (best reference substrate) are registered primary descriptors: "carries" or "retains more" only if dI_N6 exceeds Δ, else "the core transmits front-end information with rung-dependent loss". Robotics estimates: the closed-loop no-refit pSPL drops under held-out camera loss (T4.1 to T4.3) of the connectome, IL-N6, IL-GRU and the best reference substrate, with Nav2 apart since it keeps its lidar.

**Secondary analyses.** FLYNN's comparison [@wang2026flynn]: the connectome against IL-GRU at both sizes and the front-end controls IL-GRU-fv and IL-N6, all trained with the T4.S augmentation, closed loop on held-out perturbations without refit (difference in pSPL drop, one-sided). Robustness without refit in open loop, whose rung-centred Spearman correlation with the closed-loop statistic over N1 and type-level instances, disattenuated by both reliabilities, is the proxy-validity check. Also the remaining docs/01 section 7.4 secondaries, per-condition and T4.S results, RO-all, echo-state-passing conditions, and both N9 forms for equivalence within ±Δ (floor wording, E2). No H1 skeleton carries a lesion clause unless the regression's routes are lesioned and re-ranked.

**Robustness analyses** (simulated arm, K = 39 for N1 and the type-level rung, re-matched), registered for docs/01 section 14: five draws of per-type multipliers on LIF threshold and membrane time constant (log-normal, CV 0.2, design), two sign variants (monoaminergic outputs removed; glutamate excitatory) and the edge-cleaned graph; since connectome-constrained dynamics are degenerate [@beiran2025prediction], wiring is credited only if z keeps its sign in at least four draws and both variants. Supplementary, and first to be descoped: a 3 × 3 operating-point grid (gain 0.8 to 1.25, drive 0.5 to 2 times the band centre) for the connectome and 20 each of N1 and N3s, the task subgraph and the mirrored map.

**X5 (Paper D; in Paper A only if time allows).** R3 on the task subgraph for the connectome and five instances each of N1 and N3s, closed loop on the H1 conditions, ranges only. FLYNN's blind condition has no counterpart here, because its target cue enters the network; T4.4 under RE1 or RE2 is the nearest analogue and is compared qualitatively.

**Pilot (D2).** The connectome and 19 pilot instances each of N5, N1, N3s and, if different, the type-level rung on pilot seeds, open loop, in a closed-loop subset at the chosen s and the next lower one, and on the real pilot session (E4). Design decisions use rung-pilot quantities only; choices using the connectome's pilot values (leak check (b), the RE1 positive control) are declared in Stage 1 with a sensitivity run in which a random pilot instance plays the connectome. The pilot fixes Δ and Δ_2, replay lengths and the closed-loop episode count; condition entry (a held-out condition must lower I for N6 and the median pilot instance by at least 10% of nominal and leave both above zero); the minimum target variance (Var(e⊥) at least 20% of Var(y) within 1.5 m of an obstacle or agent in each arm, else denser scenes) and the teacher noise ceiling (e from two MPPI seed streams); the leak checks and handicap calibration; the closed-loop floor (closed loop becomes estimation if the median pilot N1 and type-level instances do not beat u_goal alone in median pSPL); the forecast stated in Stage 1 (per-rung class probabilities and P(dI_N6 ≤ Δ) over a registered uniform prior on z from 0 to 3, with pilot null spreads and paired noise; if the forecast probability of unresolved exceeds 0.5 for a rung, the design is revised before lodging (conditions, scenes or replay length within the cap), never Δ); and the measured A1 and A2.

**Cost and outputs.** About 1,030 GPU-hours at s = 1 with the ego-motion replay and 210 more for the supplementary analyses; the ladder figure, the D2 note and the Amendment 1 median type-level-rung instance (closest to its family median of nominal closed-loop pSPL).

### E4. Real-replay ladder (H1, real arm), FlyWire replication and benchmark

**Purpose.** H1 on real sensor streams, the FlyWire replication and the benchmark (C3). WP5, phase 1: twin-gate recordings and the real pilot session by February 2027, main recordings by mid-March; analysis April to May.

**Recordings.** At least two empty building zones, one held out for T4.8, with clutter placed after mapping. The frozen teacher drives the H1 and H2 courses from the research Orin with the simulated DART noise (lidar-plane occupancy and the carrot suffice, as these courses have no agents), and the Orin logs all sensors, odometry and AMCL pose: the four base fisheyes at 1920 × 1200 and 60 fps [verify: capture route, a ZED Link Quad on the research computer or streaming from the base's ZED Box Orin NX], both nanoScan3 scans, the sonars, the bumper switch states [verify: readable by the research computer]. With only static obstacles crossing the scan plane at 0.197 m and no glass, the real arm scores static obstacles only, as Paper A states; each condition has at least 20 independent scene blocks (nominal 1 h; lighting change, held-out zone and H2 scenes 0.5 h each). A designated real pilot session on separate courses (0.5 h, design) serves only D2 (target variance, leak checks, split-half reliability of paired differences, outcome forecast), and label-only checks (target variance, the R² of e on f) run on all recordings before Stage 1. Once an arrangement's clutter is cleared, its H1 courses (and the pilot session's) are re-driven for I_ego under the same lighting (section 1.9, item 7c; about 2.5 h of stream). Operator-driven sessions add the twin-gate recordings and Paper C's scenes (approaches with the pet carrier [verify: equipment in docs/02], glass, low obstacles below the scan plane). The total, at least 3 h, grows under the reliability rule.

**H1 real arm.** The E3 open-loop statistic at K = 99 for N5, N1, N4, N3c, N3t and N3s, confirmatory against N1 and the type-level rung, with the connectome, N9, compressed N9 and the VNC-removed core (ego-corrected: section 1.9, item 7c). The decision is E3's.

**FlyWire v783 replication (N7).** The docs/05 section 1.4 mapping: per-type majority signs from per-neuron predictions [@eckstein2024neurotransmitter] (per-neuron calls for untyped neurons only), same GABA and glutamate rule; VPN typing and columns from @matsliah2024neuronal [verify: left optic lobe coverage], the mirrored right-eye map only where no left-eye assignment exists. Brain only, RE0; K = 99 for N5, N1 and the type-level rung (same floor rule) on simulated replay (primary), and for N1 and the type-level rung on real replay (secondary); Δ and the ladder axis come from FlyWire's own N5 and N6. FlyWire replicates if its model passes gates (a) to (d) and reaches the same class against the same rungs; only then does a skeleton say "[and on FlyWire]". Failure is reported beside the VNC-removed male CNS.

**Benchmark release (C3)** with the Paper A preprint, subject to the platform owner's clearance: downsampled raw frames (the eye sampler's images, 240 × 150 per base fisheye, area-downsampled by 8 from 1920 × 1200; phase 1 has no people, and any bystander frame is deleted), column samples, range sectors, odometry, teacher labels, splits, the frozen interface, ladder generators and the scorer, so conventional encoders can be scored against the ladder. The release states its size and the calibration it ships; if cleared, the per-camera pixel-to-column sampling matrix W substitutes for extrinsics. About 800 GPU-hours with the ego-motion replay.

### E5. Loom lesions as a double dissociation (H3, Paper C)

**Hypothesis H3.** Under RE0, silencing the loom set impairs responses to approaching objects more than whole-type random VPN lesions do and more than it impairs optomotor steering, while silencing the lobula plate tangential cells (LPTC) does the reverse. Registered with Paper C (November 2027), run in WP6.

**Design.** Loom set: LPLC1 (slowing [@tanaka2022neural]), LC16 (backing via the moonwalker DNs [@sen2017moonwalker]), LPLC2 and LC4 (to the giant fibre [@klapoetke2017ultraselective; @ache2019neural]). LPTC set: HS, VS and the other LPTCs. Both sides [verify: type strings in male-cns v1.0]. Much LPTC-to-DN coupling is electrical [@haag2007integration; @wertz2008nonlinear; @suver2016array] and the connectome has no gap junctions, so the gate (d) sub-check (E1) sets the form at D1: if it fails, H3 is registered as a single dissociation (loom set against random whole-type lesions, optomotor steering as the spared check), or a declared electrical LPTC-to-DN coupling term, identical in every instance, is added. A lesion clamps neurons at rest; the acute lesion keeps the intact readout (primary), the chronic one refits it. The 99 random lesions per set are whole VPN types outside both sets, matched on neuron count and out-strength (each within 10%, design) and distance class to the DN pool (1, 2, 3, ≥ 4), never drawing the DN pool or RO-bio types; neuron-level draws are secondary.

**Metrics.** A loom head (RO-lin on the intact DN pool, fitted to the teacher's slowing, backing and stopping on approach events) sets response onset by a threshold fixed on intact data. I_loom is the relative loss in median TTC at response onset on held-out approaches, receding and passing controls scored alike; I_opt is the relative loss of the optomotor asymmetry under imposed yaw. Each becomes z against its own random-lesion distribution, the SD floored at 0.1 (10% of the intact value); SI_loom = z(I_loom) − z(I_opt) under the loom set, SI_opt = z(I_opt) − z(I_loom) under the LPTC set.

**Decision.** H3 is confirmed if I_loom under the loom set ranks above its random lesions at p ≤ 0.05 and the 95% bootstrap intervals of SI_loom and SI_opt both lie above zero (SI_loom alone in the single-dissociation form). For wiring specificity the targeted lesions run on 39 instances each of N1 and N3s, and every z in that rank, the connectome's included, uses the same 19 random whole-type lesions (the first 19 in registered order); the connectome's 99-lesion z serves H3 itself. "Wiring-specific" requires the connectome's z(I_loom) to rank above both rungs' at p ≤ 0.05; otherwise H3 is worded as the necessity of these pathways in the connectome-driven controller. Secondary: per-type sets and the giant fibre alone (each against 39 matched lesions), chronic refits, the RE1 repeat ("loom set plus range-channel removal"), closed-loop estimation and the real-replay repeat. About 190 GPU-hours.

### E6. Shared obstacle code across modalities (E6-A, H2, Paper A) and range encodings (E6-C, Paper C)

**Hypothesis H2 (E6-A).** Under RE2 (range into mechanosensory afferents, vision into the eyes, so no encoder makes them converge), a low-rank readout of the obstacle-attributable command fitted on camera-only DN states transfers to range-only states, and back, better in the male CNS than in N1 and N4s. N3s is expected to be equivalent, because the documented convergence (LC16 and antennal touch onto the backing DNs [@sen2017moonwalker; @liessem2026control]) is type-level [verify: bristle input to MDN], unless docs/01 names a sub-type mechanism before Stage 1. Johnston's-organ input to the giant fibre comes from the sound-sensitive A and B subgroups through mixed electrical and chemical synapses [@pezier2014engrailed] [verify: subgroups and synapse types], whereas RE2 drives C and E; if the WP1 chemical path weight from the S0 targets to DNp01 is negligible, the rationale is stated for MDN only, and the targets stay unchanged. WP4, April to May 2027.

**Design.** RE2 uses the pre-registered somatotopic map of docs/05 section 3.3 [@kamikouchi2009neural; @yorozu2009distinct; @elabbady2026central]. The H2 scenes give three input sets: all sensors, camera-only (range afferents silent) and range-only (T4.4). Camera-only states are ego-residualised: each DN feature is replaced by its residual from a ridge fit, on training blocks, to the instance's features on the ego-motion streams: the clutter-free re-render in simulation and the clutter-free re-drive of the same course on the robot (section 1.9 item 7). The target is e⊥ on steps with an obstacle or agent within 1.5 m; its slow-or-back (v_x) component is primary, since convergence onto MDN is documented there, and turning is secondary.

**Statistic and decision.** A reduced-rank ridge regression (rank two to four by inner CV) fitted on one standardised input set is scored, unclipped, on held-out blocks of the other; the transfer statistic X is the mean of both directions, with the within-modality R² as the nominal covariate (E3 steps 3 and 4). K = 99 for N1, N4s and N3s on simulated and real replay; Holm over N1 and N4s for superiority, and N3s tested for equivalence within ±Δ_2 under the per-injection-set floor (E2). H2 is confirmed if both superiority tests pass in both arms (simulated alone if the real arm is descoped before Stage 1, as the paper then states); the transfer ratio T = X / within-modality R² is reported.

**Controls and entry rule.** The positive control is RE1, where range and camera looming converge on LPLC2 and LC4 by construction (connectome T of at least 0.5, design); the negative control is N6, whose modality features are disjoint. H2 stays confirmatory only if, at D2, the positive control passes and the median pilot N1 and N3s instances reach X ≥ 0.02, within-modality R² ≥ 0.10 and T ≥ 0.3, above N6; otherwise it becomes exploratory before Stage 1. The number of null instances at the floor is reported. Secondary: turning; a CCA readout; superadditivity `F = I(all) - max(I(camera-only), I(range-only))` against N1 and N4s ("fusion" needs F > 0 ranked above both); head-bristle and wind variants [@calleschuler2026comprehensive; @currier2020encoding; @okubo2020neural]. About 110 GPU-hours.

**E6-C, range encodings (Paper C).** RE0, RE1 (synthetic looming at the LPLC2 and LC4 dendrites), RE2 and two random-entry families (99 draws open loop, 20 closed loop): REr-1 and REr-2 put the RE1 signal into matched non-looming VPN types or sensory afferents (docs/05 section 3.4). Scene classes are standard, glass, low obstacles (below the 0.197 m scan plane and tall enough to meet the sonar beams, transducers at 0.0385 m [verify: beam angle]; the fisheyes, level at 0.246 m, see them from above) and T3 approaches, labelled by the ground-truth-occupancy teacher. RE1 and RE2 are each ranked against their REr family on near steps of the glass and low-obstacle classes (Holm over two); closed-loop collisions and protective-field events per km are compared with RE0 by Cliff's delta [verify: add Cliff 1993 to references.bib]. About 95 GPU-hours.

### E7. Real closed loop: E7-lite (Paper A) and the sim-to-real 2 × 2 (H4, Paper B)

**E7-lite (WP5, May 2027).** A demonstration and the source of variance components for H4's power analysis: environment A, T1 in static clutter (primary; a declared variant with phase-2 actors only if approval exists and the robot ledger has room), H1 configuration. The connectome, the median type-level-rung instance, N6 and Nav2 get 15 real trials each (five courses by three repetitions, counterbalanced) and 100 twin episodes; all metrics are estimates with intervals.

**H4 design (WP6).** Learner {DAgger, PPO} × architecture {frozen core with linear readout, GRU at matched trainable parameters}, plus IL-N5 and IL-N6 (section 1.6); the standard-size PPO-GRU is the robot reference, and the -fv GRUs run in the twin only. The core is the one D3 deploys; its PPO cell trains a 2(N_DN + 1)-parameter head, and both RL cells get 20 million steps per seed (design). Five seeds are trained per arm; the first three in registered order go to the robot, each on ten courses (five in each of environments A and B, with twins) in Latin-square order, and the reference runs one seed. Each twin injects its arm's measured latency.

**H4 statistic and decision.** The absolute drop δ = pSPL(twin) − pSPL(real) per arm comes from a mixed model of per-trial pSPL with arm × domain fixed effects, random intercepts for course within environment and for seed nested in arm, and a seed-by-domain term, so the claim covers training runs rather than single policies. H4 is confirmed if δ(GRU, IL) − δ(core, IL) > 0 and δ(GRU, RL) − δ(core, RL) > 0, each one-sided at α = 0.05. Arms of a contrast must lie within 0.1 of each other in mean twin pSPL, or the contrast uses the twin score as a logit-scale covariate; an arm below 0.6 of the teacher's twin pSPL makes its contrast untestable. Attribution, one-sided at α = 0.05: "connectome" if the core's drop is smaller than both IL-N5's and IL-N6's; "frozen reservoir" if smaller than IL-N6's only; "the frozen flyvis front end" otherwise. The title says "connectome-derived" if D3 deploys N9 or a subgraph.

**Power.** Before Stage 2 the mixed model is simulated from E7-lite's course and trial variance components plus the seed variance of the five simulated seeds; if the minimum detectable contrast at 80% power exceeds 0.1 pSPL (design), trials are added within the ledger or H4 is registered as underpowered.

**X1 (exploratory, Paper B).** Closed-loop twin pSPL against minutes of teacher data (1 to 60) for the connectome, the median N5 instance, N6 and IL-GRU; PPO against environment steps. H4 and X1 cost about 175 GPU-hours.

### E8. Onboard execution, latency and energy (H5, Paper B)

**Hypothesis H5.** The deployed controller (task subgraph or an N9 form) runs closed loop on the research Orin with qRTF at most 1 including I/O at the 99th percentile over at least 30 minutes, within the latency budget of docs/05 section 1.3 (targets in the D1 note). E8 starts in WP5 (May 2027) and feeds D3.

**Design.** Three 30 min closed-loop runs in environment A in MAXN, plus one lower power mode [verify: power modes of the pinned JetPack] and bench replay. An external DC meter on the Orin supply [verify: meter model] calibrates the INA3221 [verify: add Shalavi et al. 2023 to references.bib]. Every controller (the deployed core with sampler and front end, IL-N5, IL-N6, IL-GRU and PPO-GRU at both sizes, Nav2, the Ultralytics nano model pinned at the Paper C registration on TensorRT (currently YOLO11n), DR-SPAAM) is measured on the same Orin, mode and meter, in J per control step or detection, total and idle-subtracted, with inference cost [@yik2025neurobench; @senk2025constructive].

**Decision (D3).** H5 is confirmed if the criterion holds in all three runs. The task subgraph (docs/05 section 4.2, its neuropils including PVLP, PLP, AVLP, IPS, SPS, VES, WED, GOR and EPA [verify: male-cns ROI names]) is deployable only if it keeps at least 80% of the connectome's effective VPN-to-DN weight (WP1 report, design), and D3 reports its open-loop I_deg against the full core first. D3 chooses the task subgraph, N9, Thor or a tethered workstation, whose link latency then enters every Paper B real result; the 50 ms sync fallback is used only if 20 ms fails. About 5 GPU-hours and two bench days.

### E9. Compass and homing (X4, Paper D, conditional)

Runs only if D1 gate (e) passes, else with a declared engineered integrator writing into FC2: homing after 6 to 12 m routes and point-goal steering in HM-c and HM-d (100 simulated routes per mode and task, 20 real routes and 20 point-goal trials per mode), the ring-to-EPG rule shared by all instances [@fisher2019sensorimotor], home-vector decoding against 39 instances each of N1 and N3s, and the 16 cm benchmark of [@stone2017anatomically] [verify: figures against the paper].

### E10. Agent detection and response (C5, Paper C)

**Systems.** (0) A TTC threshold on the RE1 tracker's objects; (1) connectome RO-lin detection heads under RE0 at fly resolution; (2) the same with denser tiling (docs/05); (3) an RO-bio giant-fibre alarm under RE0 [@ache2019neural]; (4) the Ultralytics nano model pinned at the Paper C registration (YOLO11n [@ultralytics2024yolo11] is the current example) on rectified perspective crops of the full-resolution fisheye frames (design), zero-shot and fine-tuned, with a multi-object tracker and a box-expansion TTC estimate τ = h / (dh/dt) (design), each crop's vertical field holding a standing adult at 1 m, who spans about −14 to +56 deg of elevation from the fisheyes' height of 0.246 m (design); (5) DR-SPAAM [verify: checkpoint licence; JRDB is non-commercial, @martinmartin2023jrdb]; (6) late fusion of 4 and 5; (7) a single-type LPLC2 looming model [@zhao2023fly]. RE1 versions of 1 and 3 are fusion systems beside 6. One trigger rule (thresholds at matched false-alarm rate) and one response policy (yield, stop or retreat).

**Agents and trials** (WP6, January to March 2028). Simulated pedestrians; phase-2 actors (60 approaches, 40 crossings); a wheeled pet-proxy carrier (60 approaches), the repeatable pet condition; the dog session (phase 3), at least 30 descriptive encounters with lab members' dogs, which backs "pets" in Paper C's title; at least 2 h each of agent-free and mixed driving, so zero false alarms bound the rate at 1.5 per hour. Recall is scored per 22.5° sector and range bin (1 to 3, 3 to 5, 5 to 10 m).

**Criterion.** C5 is supported if the primary system, named in Paper C's registration (system 1 or 3), is non-inferior to system 7 in median TTC at trigger (margin 0.2 s, design) and gives a longer lead time than system 4 in the 1 to 3 m bin on actor approaches only, both at matched false-alarm rates, one-sided at α = 0.05 by bootstrap over approaches; proxy approaches are reported for the fly pathways, system 0 and system 7. If system 7 matches the fly pathway, the result reads "a single-type looming model suffices". "Connectome" wording also requires the primary system to beat the median-N5 heads under the same readout, and an RE1 system supports a core claim only if it beats system 0. Energy is descriptive. About 25 GPU-hours.

### E11. BANC replication (X2) and state-gated pursuit (X3) (Paper D)

X2 runs BANC v888 [@bates2026distributed] where its optic-lobe coverage allows [verify: BANC optic-lobe coverage], with 99 instances each of N1 and N3s on simulated replay; it replicates if the same rungs reach the same classes. X3 ranks the LC10a, AOTU019 and AOTU025 lesion [@ribeiro2018visual; @collie2026specialized] against 99 matched random lesions at three levels of a declared tonic P1 drive shared by all instances [@hindmarshsten2021sexual; @schretter2024social], with impairment predicted to grow with drive; the male-specific LoVP92 to VES200m to DNg13 route [@berg2025sexual] [verify: type strings] is probed, read at DNg13, once LoVP92's receptive field lies in the fisheyes' elevation band (about ±68°, before the body mask), with 20 real following trials each for the intact core and the LoVP92 lesion; a comparison with BANC is a dataset difference, not a sex effect.

### E12. SpiNNaker2 port (stretch, Paper D)

Only with a written commitment from SpiNNcloud or TU Dresden including mapping support (D3): the task subgraph's spiking core on SpiNNaker2 [@scholze2026spinnaker2chip; @gonzalez2024spinnaker2] against the Orin in real-time operation and energy per control step, the only route to an unconventional-computing claim proper (Loihi 2 is out of scope since its Lava SDK was archived [@lavanc2026archived]). Export uses our sparse format (NIR stores dense weights [@pedersen2024neuromorphic]); open-loop parity at the E1 thresholds precedes three 30 min hardware-in-the-loop runs with wall-socket energy.

## 3. Ledgers

This section holds the plan's single compute, robot-hour, PI-day and storage ledgers; docs/02 and docs/06 cite them and state no totals of their own. E1, WP2 and the D2 pilot replace the planning values, and the ledgers are then recomputed.

### 3.1 Assumptions

- **A1, core throughput:** one core stream (an instance, lesion or seed on one replay segment) runs at qRTF 0.1 on one RTX PRO 6000 [@nvidia2026rtxpro6000], the D1 go threshold, with no gain from batching: 0.1 GPU-s per model second.
- **A2, simulator throughput:** 2,000 control steps per second on one GPU with four tiled cameras, physics, pedestrians, ray-cast range sensors and the front end: 0.025 GPU-s per second of simulated robot time at the 20 ms control period. A closed-loop core run costs A1 + A2 = 0.125 GPU-s per second.
- **A3, replay per run and arm:** H1 12,600 s (1 h nominal with T4.S, 0.5 h per held-out condition); H2 and E6-C 5,400 s (three input sets of 0.5 h); lesions 1,800 s; the reliability rule can triple a rung's replay.
- **A4, closed loop per core run:** 3,600 s of DAgger plus 30 test episodes of 60 s on nominal and each H1 condition: 14,400 s.
- **A5, learners:** five training seeds per learned arm; PPO at 20 million control steps per seed (100 million for the reference); 1 GPU-h of IL-GRU updates per seed; 8 GPU-h per R2 or R3 run [assumption].
- **A6, time scaling:** core rows are costed at s = 1, the most expensive candidate, and divide by s once D1 fixes it.
- **A7, real trials:** 4 min per trial with reset, a factor of 1.5 for set-up and repositioning and 1.4 for aborted sessions (20%) and battery swaps (30 min per 3 h) [verify: runtime per charge]; trial blocks carry 2.1 and other sessions 1.4.
- **A8, PI time:** two PI days per week [verify: PI time allocation], one in the January and June exam months, none in two Christmas and three August weeks (design); a robot day of about seven robot hours costs one PI day, GPU runs are unattended, and estimates assume AI coding assistance (docs/06).

The card is shared with other projects [verify: allocation]; whether a second machine serves this project is open [verify].

### 3.2 Compute ledger

GPU-hours are runs × robot time per run × rate; "est." marks estimates.

| Block | Runs × time × GPU-s per s | GPU-h |
|---|---|---|
| A: E1; E2 on 1,151 graphs (853 male CNS, 298 FlyWire) | est. + 1,151 × 1,360 s × 0.1 | 79 |
| A: E3 open loop (eight rungs at K = 99; connectome and N9 forms at 10 seeds; VNC-removed core) | 823 × 12,600 s × 0.1 | 288 |
| A: E3 closed loop (E2 counts, connectome at 10 seeds, N9) and learned baselines | 189 × 14,400 s × 0.125 + 25 | 120 |
| A: D2 pilot with ego-motion replay and real pilot session (re-driven) | 298 runs, mixed, + est. | 85 |
| A: E3 registered robustness, other values of s | 714 × 12,600 s × 0.1 | 250 |
| A: E4 real replay and FlyWire (N5 on simulated replay) | 1,140 × 12,600 s × 0.1 | 399 |
| A: ego-motion replay, E3 and E4 | 1,963 × 12,600 s × 0.1 | 687 |
| A: E6-A (two arms) with camera-only ego-motion replay | 640 × 5,400 s × 0.1 + 320 × 1,800 s × 0.1 | 112 |
| A: fits, handicaps, leak checks, references, twin gate, E7-lite twin | est. | 25 |
| **Paper A** | | **about 2,050** |
| A, supplementary: operating-point grid, task subgraph, mirrored map | 606 × 12,600 s × 0.1 | 212 |
| B: H4 core, IL-N5 and IL-N6 with DAgger; core with PPO | (10 × 14,400 s + 5 × 400,000 s) × 0.125 + 1 | 75 |
| B: H4 PPO-GRU, both sizes | 5 × 2,400,000 s × 0.025 | 83 |
| B: twin evaluation with the -fv GRUs, E8, X1, D3 check | est. | 20 |
| **Paper B** | | **about 180** |
| C: E5 (connectome lesions; 78 rung instances × 40 runs; repeats) | 3,579 × 1,800 s × 0.1 + 13 | 192 |
| C: E6-C (two arms, closed loop) and E10 | 496 runs + est. | 120 |
| **Paper C** | | **about 310** |
| D: X2 and X3 | (208 × 12,600 s + 327 × 1,800 s) × 0.1 | 89 |
| D: R2, X5, E9, E12 | 14 × 8 GPU-h + est. | 137 |
| **Paper D (optional)** | | **about 225** |
| **Total, supplementary block excluded** | | **about 2,760** |

Paper A's main runs from mid-March to May 2027 (E3, E4, E6-A, registered robustness) need about 1,860 GPU-hours at s = 1 with the ego-motion replay, one card around the clock for 11 weeks, so WP0 books exclusive windows [verify: allocation]. Core rows divide by s, scale with measured qRTF over 0.1 and grow with any replay or episodes the reliability rule adds; the first two descoping steps free about 250 GPU-hours.

### 3.3 Robot-hour ledger

Robot hours are base hours × the A7 factor; windows are booked with the platform owner in WP0 [verify: access calendar], and docs/02 section 3.3 lists who each block needs.

| Block | Base h × factor | Robot h |
|---|---|---|
| A: bring-up, calibration (with the WP0 body-mask images, one per base camera), system identification, L0 and AMCL checks, latency | 26 × 1.4 | 36 |
| A: twin-gate recordings | 8 × 1.4 | 11 |
| A: teacher-driven phase-1 recordings (6.5 h of stream at a driving overhead of 2, with the real pilot session, reserve and Paper C's scenes) | 13 × 1.4 | 18 |
| A: ego-motion re-drives of the H1 courses and the pilot session (2.5 h of stream at a driving overhead of 2) | 5 × 1.4 | 7 |
| A: E7-lite (four controllers × 15 trials) | 4 × 2.1 | 8 |
| **Paper A** | | **about 80** |
| B: re-calibration, environment B, L0 checks for phase 2 | 10 × 1.4 | 14 |
| B: H4 (six arms × three seeds × ten courses, plus ten reference trials) | 13 × 2.1 | 27 |
| B: H5 endurance | 3 × 2.1 | 6 |
| **Paper B** | | **about 47** |
| C: external tracker set-up and validation | 4 × 1.4 | 6 |
| C: E10 (160 trials, 4 h of detection driving) | 15 × 2.1 | 32 |
| C: dog session (phase 3) | 5 × 1.4 | 7 |
| **Paper C** | | **about 45** |
| D: E9 and X3 (120 trials) | 8 × 2.1 | 17 |
| D: E12 hardware-in-the-loop runs | 4 × 1.4 | 6 |
| **Paper D (optional)** | | **about 23** |
| **Total** | | **about 195** |

Trials proper take about 45 of the 195 hours. Paper A's real part needs no actors; actor sessions need the PI as operator, two actors, a helper and, where the risk assessment requires it, a safety observer, about 120 actor-hours for H4 and E10.

### 3.4 PI-day ledger and dates

PI days follow A8 and are planning values (design); each WP end replaces its row with booked days.

| Window (days available) | Work, in PI days | Needed | Reserve |
|---|---|---|---|
| Oct-Nov 2026 (17) | WP0 2; WP1 11.5 (engines, front end, pilot generators, graph reports, s, benchmarks, gates, D1 note); other generators 1; robot bring-up 2.5 | 17 | 0 |
| Dec 2026-Feb 2027 (17) | WP2 twin, teacher, y_free chain, ego-motion replay 6; WP3 rest 3; bring-up 2.5; twin-gate and pilot-session recordings and re-drive 2; D2 pilot 3.5 | 17 | 0 |
| Mar-May 2027 (25) | Main recordings and re-drives 3; Stage 1 2.5; E3, E6-A 5; E4, FlyWire 3; E7-lite 2; figures 2; E8, D3 2 | 19.5 | 5.5 |
| Jun-Jul 2027 (12) | Paper A writing 10; Stage 2 2 | 12 | 0 |
| Aug-Nov 2027 (28) | Paper B 22 (training 3, environment B 2, H4 campaign 5, H5 1, analysis 3, writing 8); Paper C registration 2 | 24 | 4 |
| Dec 2027-Apr 2028 (34) | Paper C 25.5 (E5 3, E6-C 3, detector comparator 2.5, E10 campaign 5, dog session 1, analysis 3, writing 8) | 25.5 | 8.5 |

Paper A needs about 61 PI days, Paper B 26 and Paper C 28; Paper D gets none and starts after Paper C or with added people. The windows before D2 have no reserve and bind: an overrun triggers the docs/01 section 10 rule (D2 to mid-March), whose two weeks the March to May reserve absorbs without moving Paper A. Dates set by the ledger: s by the end of October 2026; D1 at the end of November; teacher-labelled twin replay by 31 January 2027; WP3 done in early February; D2 at the end of February; Stage 1 by mid-March; E3 mid-March to April; E4 and E6-A April to May; E7-lite and D3 in May; Paper A to RA-L at the end of July 2027, when RA-L has no deadline, with Stage 2 registered by then. Paper B: H4 training from August, the robot campaign in September and October, RA-L at the end of November 2027; the ICRA 2028 option (deadline about mid-September 2027 [verify: ICRA 2028 deadline]) does not fit and is not taken. Paper C: registration in November 2027, the E10 campaign and dog session January to March 2028, RA-L at the end of April 2028; IROS 2028 (about early March 2028 [verify: IROS 2028 deadline]) does not fit.

### 3.5 Storage

Bulk volumes from the run counts above (handling rules in docs/02 section 3.2): graphs (about 1,400 at up to 0.2 GB, 25.6 million edges × 8 B [@berg2025sexual]) 0.28 TB; front-end cache (67 GB per stream hour, 65 flyvis types × 721 columns × 2 eyes at 100 Hz in fp16, about 16 h of streams with the ego-motion re-renders) 1.2 TB; DN-pool states (0.47 GB per instance-hour, 10,000 instance-hours, then streamed sufficient statistics) 4.7 TB; RO-all states 0.8 TB; simulated streams, labels and Paper C detector crops 0.3 TB; real recordings (120 h: the four fisheyes at about 50 GB/h [verify: bitrate at 1920 × 1200 and 60 fps]) 6.0 TB; benchmark candidate 0.5 TB; tracker streams (20 GB/h, 50 h) 1 TB; connectome data [verify: sizes] 0.1 TB; software, checkpoints and logs 0.8 TB. The working set is about 15.7 TB, of which about 7 TB (graphs, cache, states) regenerates from hashes and seeds; the bulk volume is at least 20 TB usable (design).
