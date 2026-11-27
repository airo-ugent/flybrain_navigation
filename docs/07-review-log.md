# Internal critical review log

**Status:** Plan v0.4.1, 2026-09-29 (v0.4 with the platform update of section 3.5). The design is frozen for the PI's own revision.

This log records how the plan was reviewed before the PI's revision, what each round found, and what changed as a result. The reviews were internal. AI reviewer agents (Claude models run through Claude Code) each took one reviewer lens and were told to judge the plan as a demanding RA-L associate editor or referee would. This is not a human peer review. The PI's revision is the next step, and a human reading may overturn any conclusion here.

## 1. Process

1. **Research sweep.** Seven lanes, all with primary sources:
   - the male CNS connectome as data;
   - running a connectome as a dynamical system, and embodiment;
   - fly circuits for navigation;
   - prior art and the novelty gap;
   - neuromorphic and GPU compute;
   - simulation stack, baselines and venues;
   - the group's own record.
2. **Verification pass.**
   - Venues, camera and computer specifications, and licences were checked on official pages.
   - A targeted novelty search found two unreviewed September 2026 projects that already run the male CNS on physical robots. This narrowed the claims before any drafting.
   - Every entry in [references.bib](../references.bib) was checked against Crossref, DataCite or arXiv, or the publisher. Its `verified` field records how.
3. **Draft v0.1:** six documents written in parallel from one set of identifiers.
4. **Round 1:**
   - Six reviewer lenses: editor and methodologist; robot learning and sim-to-real; systems and feasibility; connectomics and neuroscience; novelty and claims; reservoir and neuromorphic computing.
   - A separate skeptic agent then tried to refute each critical or major finding. None was dropped: 66 were sharpened into concrete fixes and 5 kept as written.
5. **Redesign v0.2:** a design brief that resolved the convergent critiques together, followed by a rewrite of every document.
6. **Round 2:** three lenses (editor, novelty, connectomics) plus a consistency audit, then the v0.3 delta and revision.
7. **Round 3:** the same three lenses plus an audit, then the v0.4 delta and revision.
8. **Closing check:** an editor pass on v0.4 that reported only critical problems, plus an audit, then the targeted fixes F1 to F23.
9. **Platform update v0.4.1:** the base's measured geometry and sensors (rev 0.4) and the Isaac Sim 6.0.1 findings, brought in on the PI's decisions without a review round (section 3.5).

## 2. Verdicts per round

| Round | Version | Lens | Verdict | Score (1 to 10) |
|---|---|---|---|---|
| 1 | v0.1 | Editor and methodologist | major revision | 5 |
| 1 | v0.1 | Robot learning and sim-to-real | major revision | 5 |
| 1 | v0.1 | Systems and feasibility | major revision | 5 |
| 1 | v0.1 | Connectomics and neuroscience | major revision | 5 |
| 1 | v0.1 | Novelty and claims | major revision | 6 |
| 1 | v0.1 | Reservoir and neuromorphic computing | major revision | 6 |
| 2 | v0.2 | Editor and methodologist | minor revision | 7 |
| 2 | v0.2 | Novelty and claims | minor revision | 7 |
| 2 | v0.2 | Connectomics and neuroscience | minor revision | 7 |
| 3 | v0.3 | Editor and methodologist | minor revision | 7 |
| 3 | v0.3 | Novelty and claims | minor revision | 7 |
| 3 | v0.3 | Connectomics and neuroscience | minor revision | 7 |
| Closing | v0.4 | Editor (critical items only) | four critical items, fixed by F1 to F4 | not scored |

Findings per round:
- Round 1: 87 findings (10 critical, 61 major, 16 minor).
- Round 2: 30 remaining or new items (2 critical, 25 major, 3 minor).
- Round 3: 24 (1 critical, 16 major, 7 minor).

After round 1, most findings were new problems in material that the previous revision had introduced. The critical items in rounds 2 and 3 were cross-document contradictions or new safeguards that could pass or fail by construction. None of them reopened the design.

## 3. What changed and why

### 3.1 From v0.1 to v0.2 (round 1)

- **H1 could pass by construction.**
  - Problem: the looming range signal was injected one synapse from the readout neurons. The goal and self-motion channels were never degraded. The degraded-over-nominal ratio rewarded low-capacity representations.
  - Change: H1 now runs vision-only (RE0). It uses an information-retained statistic after refit, a goal-free target and a nominal adjustment.
- **The optic lobe was tuned for the real wiring only.**
  - Problem: the pretrained flyvis optic lobe was co-adapted to the true wiring but applied to rewired nulls.
  - Change: the eye and optic lobe became a shared, frozen front end, and nulls rewire only the core, from the visual projection neuron axons onward.
- **The null tests could not isolate the finer structure.**
  - Problem: degree-preserving and type-pair nulls destroyed laterality and retinotopy.
  - Change: a structure ladder of null families (N5, N1, N4, N3t, N3s, N9) replaced the binary test.
- **The lesion test was circular.**
  - Problem: lesions deleted the entry and exit points of the declared interface.
  - Change: lesions run under RE0 and are read from the DN pool only. Random lesions are matched on distance to the readout.
- **The navigation task could not be imitated.**
  - Problem: the teacher had the map and the student did not.
  - Change: T1 became waypoint-conditioned local navigation, with a privileged local teacher in the student's action space.
- **Nothing measured fusion.**
  - Change: a cross-modal transfer test (H2) was added.
- **Paper A was three papers and the schedule did not close.**
  - Change: Paper A was cut down, and sim-to-real moved to Paper B as a 2 x 2 design of learner by architecture.
- **Reservoir technicalities.**
  - Operating points are now fixed a priori with an equal tuning budget per instance.
  - The echo-state check depends on the input.
  - Task-independent reservoir descriptors were added, and a tuned ESN and NG-RC were added as references.
- **Systems and safety.**
  - A range-based speed governor would have leaked lidar into the "lidar off" conditions, so it was removed.
  - The watchdog moved off the research computer.
  - Added: a latency budget, a twin fidelity gate, external ground truth, phased ethics, publication clearance, and a dedicated research computer.
- **Framing.**
  - The "unconventional computing" claim is kept for a physical substrate only.
  - Claims were narrowed, and "matched compute" and "low-compute" were removed.

### 3.2 From v0.2 to v0.3 (round 2)

- **Goal and body twist entered the core.** They stay out of the core in Papers A and B in every document, backed by registered leak checks.
- **The H1 target changed:**
  - it became the obstacle-attributable command;
  - formal rank tests run in the two open-loop arms and closed loop is a directional criterion;
  - the smallest effect of interest is expressed in task units;
  - the reliability rule works on paired differences;
  - every instance gets an equal number of seeds.
- **Ladder validity:**
  - an interpretability floor on the share of wiring each rung actually changes;
  - a coarse class rung, N3c, and a side-preserving N4s;
  - a sparse N9.
- **H2 renamed.** It is now "a shared obstacle code across modalities", with positive and negative controls and an entry rule.
- **H3 moved.** It became a double dissociation (looming set against a lobula-plate tangential set) and moved to Paper C together with agent detection.
- **Exchangeability:** the time-scaling factor, the scale factors and the front-end gain are no longer set on the connectome's own circuits.
- **D1 additions:** a regime check, a latency ceiling, and the missing LPi and Li optic-lobe units.
- **FlyWire:** a mapping table for the replication.
- **Paper B:** seeds as a random effect and an IL-N5 arm.
- **Benchmark:** downsampled raw frames added.
- **Related work:** the liquid-network robustness papers added.

### 3.3 From v0.3 to v0.4 (round 3)

- **The target, again.** The obstacle-free teacher became a counterfactual chain that keeps walls and fixed furniture. The target became goal-orthogonal, and the leak test uses DN states.
- **Ego-motion.** A replay with the obstacles hidden guards against the robot's own motion reaching the readout as optic flow (visual reafference).
- **D2 decisions** now use rung-pilot quantities only.
- **Outcome classes.** Five classes with a precedence order: above, significant but below the smallest effect of interest, equivalent, inferior, unresolved. The ladder is also reported on an axis that does not depend on the connectome, and a FlyWire N5 rung was added.
- **Ladder rules:**
  - an ordered substitute when N3s cannot serve as the type-level rung;
  - receptive-field bins so that N3s keeps within-type retinotopy;
  - one definition of the no-core readout N6.
- **Front-end control.** An IL-N6 arm and a three-level attribution rule (connectome, frozen reservoir, flyvis front end).
- **Robotics framing.** A registered robotics sentence in every abstract skeleton.
- **Real arm.** The phase-1 real courses are driven by the teacher itself, with a real pilot session.
- **Handicap.** A null calibration for the handicap test.
- **Schedule.** A PI-day ledger that sets the dates; Paper A moved to the end of July 2027.
- **Onboard subgraph.** It now keeps the obstacle neuropils.
- **H3.** Repairs for electrical coupling in the optomotor arm, and a defined scale for the added front-end units.
- **Paper C.** Its comparator gained a tracker and a time-to-contact estimate, and the consented dog session moved into Paper C.

### 3.4 Final fixes after the closing check (F1 to F23)

- F1: the ego-corrected statistic is always used in both arms. The real arm measures ego-motion by re-driving each logged course with the movable clutter removed. The goal leak test compares against each rung, not against N6.
- F2: the reliability rule is keyed to the smallest effect of interest, and outcome classes take precedence over the replay cap.
- F3: the closed-loop comparator and the proxy check are slot-generic ("the type-level rung"), at K = 49 whichever rung fills the slot.
- F4: the higher-nominal side is always handicapped down to the other's level, and the calibration covers both directions.
- F5 to F22: dates follow the ledger; one attribution rule; one NG-RC input; symbol and wording alignments; the dog session in Paper C; the Morimoto citation corrected; straight apostrophes in the bibliography.
- F23: a venue-realism rule in [docs/01](01-research-plan.md) section 11.
- After the closing audit, six small follow-ups:
  - The E7-lite robot null is the median instance of the type-level rung, not of N3s.
  - The Paper A venue is chosen once its results are in.
  - docs/01 and docs/04 name the same extended goal basis (harmonics of the carrot bearing to third order and Gaussian bumps in carrot distance).
  - H2's real-arm residualisation uses the clutter-free re-drive.
  - The benchmark ships the re-drives.
  - The README's Paper A line carries the venue rule.
- The closing audit also raised two flags that were not defects. The "2 to 3 m" it flagged is the pet detection range, a different quantity from the 2.5 m carrot distance. The Kuklev title is correct as registered with DataCite: the paper applies frozen flyvis nulls to architectural drawings.

### 3.5 Platform update, v0.4 to v0.4.1 (not a review round)

On 2026-09-29 the plan took in the base's measured geometry and sensors (rev 0.4, 28 September 2026) and what had been found in Isaac Sim 6.0.1. No reviewer lens ran; the PI took four decisions and the documents were updated to match.

- **Eyes.** The fitted cameras are four ZED X One S fisheyes on the base (204 x 137 degrees, level, one per side), not the four ZED X One GS the plan assumed. The PI chose the base fisheyes for the eyes, the benchmark frames and the Paper C detector. Each column samples the nearest camera with a narrow feather at the seams, each camera is used to 88 degrees off its axis in both simulation and real data (the simulator renders the fisheye only to 90 degrees), and a per-camera body mask removes the base shell around each lens window. Elevation coverage grows from about +-40 to about +-68 degrees, which retires the dorsal-field fisheye option of X4 and its purchase.
- **Range and contact.** The scanner and sonar models, the scan plane (0.197 m), the sonar height (0.0385 m) and their layout replace [verify] markers. Sixteen bumper switches can log contacts.
- **Base and speed.** Module positions, reductions, wheel radius and encoders are known, and the 0.4 m/s design maximum replaces the 0.5 to 1 m/s the time-scaling argument assumed, so the factor s rises; WP1 still sets it.
- **Simulator.** Isaac Lab decides the release: the plan needs it for parallel environments, DAgger and PPO, and Isaac Lab 3.0 is built on Isaac Sim 6.1, while Stereolabs' ZED extension needs 6.0.1. Isaac Sim 6.0.1 is preferred if Isaac Lab 3.0 runs on it, which the WP0 spike settles in its first week; 6.1 with Isaac Lab 3.0 is the alternative and 5.1 the fallback. The spike re-checks the problems found on 6.0.1: the fisheye render limit, an empty second RTX lidar on large stages, and mimic joints in the URDF import.
- **Disclosure.** The repository and its history stay private, so platform figures now appear in the documents; the release at the Paper A preprint is a clean export, and the platform owner's clearance still gates every publication.
- **New risks.** Renders suggest the base shell may take a large share of each fisheye's field (from about a fifth up to nearly three quarters for the front camera, depending on the unknown entrance pupil). WP0 measures the unobstructed field with one image per camera on the robot before the input map is built. A second one comes from parallax: the fisheyes sit 0.28 to 0.33 m from the eye origin, so under nearest-camera sampling a near object on a diagonal can fall outside both neighbours' columns (about 25 degrees at 1 m); WP3 measures it in the twin and settles the seam rule before the input map is frozen.

## 4. Closing assessment

This is the closing editor's assessment, quoted in substance so that the PI can weigh it:

- **The design is now unusually well controlled.** Exchangeability, rung-based pilot decisions, exhaustive outcome classes and a connectome-independent ladder axis give Paper A a reportable result in every branch, and the benchmark stands on its own.
- **The most likely Paper A result is modest.** It is a null or unresolved ranking of an open-loop statistic: the core transmits front-end information with rung-dependent loss, and in closed loop it loses to frozen DINOv2 features and to IL-GRU. Under that branch, a strong RA-L reviewer would credit the rigour and the benchmark but probably ask for major revision or reject. Framed as a negative result plus a benchmark, it fits Bioinspiration and Biomimetics or Neural Networks better. The plan now chooses the venue after the Stage 2 results (F23).
- **Paper B** needs the frozen DN readout to drive competently in closed loop. Nothing yet shows that a 0.5 to 5 Hz LIF DN pool filtered at 50 ms can support such a controller.
- **Paper C** asks a 4.5-degree-per-column looming pathway to warn earlier than a tracked full-resolution detector at 1 to 3 m. The editor expects it to fail, leaving "a single-type looming model suffices" or a negative result.
- **Expected output:** with about two PI days per week and no reserve before D2, one or two accepted papers is the realistic expectation.

**Three checks the closing editor recommends before the design is frozen for execution:**
1. Run the teacher in the WP2 twin early and measure four things:
   - the R² of the target on the goal features;
   - the share of target variance on obstacle-free steps;
   - how much the goal correction weakens the shared goal controller;
   - the connectome-minus-N1 difference in ego-motion information under camera loss.
2. Measure the information budget in the first weeks of WP1. A smoke test on synthetic flow and loom stimuli with the connectome, N6 and a few N1 and N3s instances shows whether a low-rate DN pool can reach the effect sizes the tests need. If it cannot, change the readout (filter constant, RO-all or the rate shadow) before the twin is built.
3. Check the feasibility envelope:
   - The platform facts are a single point of failure for H1's mandatory real arm: camera capture, scanner data and the command path on the research computer.
   - The PI-day ledger has no reserve before D2.
   - Decide what leaves Paper A to fit eight pages.

## 5. Open items for the PI

- Replace [ROBOT NAME], and confirm the platform owner's clearance for any photos, video, dimensions or sensor layout.
- Fill the [verify] markers, which are concentrated in [docs/02](02-materials.md):
  - platform facts: the base URDF (rev 0.4) settled the camera lens, the scanner and sonar models and their layout (v0.4.1); still open are the scanners' measurement-data output, the camera capture arrangement for the research computer, which platform computer hosts the base stack, the sonar interface, beam and range, the command path and heartbeat, and the body mask of each base camera;
  - PI time allocation;
  - ethics and DPIA routes;
  - venue deadlines;
  - male-cns query results.
- Confirm or change the design choices marked (design) or [design]. These are the thresholds and bin counts that the reviews introduced.
- Choose the repository licence (see [docs/06](06-repo-blueprint.md)).
- Decide whether to add people (thesis students or group members). The plan assumes the PI with AI coding assistance only.

## Appendix A. Round 1 findings (v0.1)

Resolution shows how the v0.2 rewrite handled each finding, per document. Later rounds refined several of these resolutions (sections 3.2 to 3.4).

| Lens | ID | Severity | Skeptic | Issue (first sentence) | Resolution in v0.2 |
|---|---|---|---|---|---|
| Editor and methodologist | C1 | critical | modify | T1 is start-goal navigation (SPL, 10 to 25 m). The goal enters only as the FC2 bump (decision 11, docs/05 5) and self-motion enters through PEN/PFN, and no T4 condition ever degrades these ... | applied (docs/05); superseded by the v0.2 redesign (docs/01) |
| Editor and methodologist | C2 | critical | modify | Each targeted lesion removes an entry or exit of the declared interface, so the matched impairment is guaranteed by construction. | applied (docs/05); superseded by the v0.2 redesign (docs/01) |
| Editor and methodologist | M1 | major | modify | The only confirmatory evidence for H1 is open loop: the R^2 of readout commands against a privileged teacher, on replayed teacher trajectories. | superseded by the v0.2 redesign (docs/01) |
| Editor and methodologist | M2 | major | modify | A degraded-over-nominal ratio rewards representations that are low-dimensional or heavily regularised: they lose less in relative terms because they held less feature-specific structure to ... | superseded by the v0.2 redesign (docs/01) |
| Editor and methodologist | M3 | major | modify | The rank test assumes the connectome is exchangeable with the null instances under the pipeline, but every free parameter is set on the connectome. | applied (docs/01, docs/05) |
| Editor and methodologist | M4 | major | modify | (a) Weights are normalised per neuron into input fractions before rewiring and then travel with their edges. | addressed (docs/01) |
| Editor and methodologist | M5 | major | modify | The plan claims 'sensor fusion', but no metric measures fusion. | superseded by the v0.2 redesign (docs/01, docs/05) |
| Editor and methodologist | M6 | major | keep | The teacher is a holonomic planner, but the primary configuration is HM-c, in which vy is slaved to omega. | applied (docs/01, docs/05) |
| Editor and methodologist | M7 | major | modify | The speed governor slows the robot from lidar range in every condition, 'lidar off' and 'sonar only' included, and the L0 protective fields are simulated as on the robot. | applied (docs/05); superseded by the v0.2 redesign (docs/01) |
| Editor and methodologist | M8 | major | modify | delta = (sim - real) / sim favours the controller with the lower simulation ceiling, since it has less to lose: a small-readout controller can 'transfer better' simply by being worse in ... | applied (docs/05); superseded by the v0.2 redesign (docs/01) |
| Editor and methodologist | M9 | major | modify | Paper A bundles E1 to E7: an engine replication, a null-generator suite, a substrate x null x rung study (R0 to R3, X1), the H1 battery, the H2 lesion study, the range-encoding study (C3) ... | superseded by the v0.2 redesign (docs/01) |
| Editor and methodologist | M10 | major | modify | The plan says Stage 1 'may raise K' if the pilot predicts z below 2. | applied (docs/01) |
| Editor and methodologist | M11 | major | modify | The REr control for RE1 draws from sensory superclasses, but RE1 targets LPLC2 and LC4: visual projection neurons one synapse from the giant fibre (DNp01) and only a few from the rest of ... | applied (docs/01, docs/05) |
| Editor and methodologist | m1 | minor | not checked (minor) | Novelty claim 1 says the connectome is evaluated 'on a physical mobile robot ... | applied (docs/01, docs/03) |
| Editor and methodologist | m2 | minor | not checked (minor) | The compute estimates disagree. docs/02 gives about 805 GPU-h for Paper A, with A1 = qRTF 0.1 per instance and 18,000 s of replay per instance. | applied (docs/01, docs/02, docs/06) |
| Robot learning and sim-to-real | L1 | critical | modify | T1 is global point-goal navigation (office, laboratory, corridor and home layouts; | applied (docs/01, docs/05) |
| Robot learning and sim-to-real | L2 | major | modify | Five teacher-student mismatches go unaddressed. (a) Action space: a holonomic teacher emits free vy, but the primary configuration (HM-c) cannot execute it. | applied (docs/01, docs/05) |
| Robot learning and sim-to-real | L3 | major | modify | The confirmatory H1 test is open-loop R² of commands against the teacher, and the plan never states whose rollouts supply the replay states. | applied (docs/01, docs/05) |
| Robot learning and sim-to-real | L4 | major | modify | H3 contrasts 'frozen core plus ridge and DAgger imitation from a privileged teacher' with 'PPO trained by RL'. | applied (docs/05); superseded by the v0.2 redesign (docs/01) |
| Robot learning and sim-to-real | L5 | major | modify | The only learned baseline is PPO-GRU trained from scratch, and the related work contains no learned-navigation or navigation sim-to-real literature. | applied (docs/01, docs/02, docs/03) |
| Robot learning and sim-to-real | L6 | major | modify | The Nav2 baseline has no configuration: no controller, planner or motion model (holonomic or not), no costmap layers or dynamic-obstacle handling for walking people, no sonar input for ... | applied (docs/01, docs/02) |
| Robot learning and sim-to-real | L7 | major | modify | δ is a relative loss, so a controller that is weak in simulation has little to lose and wins H3. | superseded by the v0.2 redesign (docs/01) |
| Robot learning and sim-to-real | L8 | major | modify | The randomisation includes sensor dropout, yet the T4 battery treats dropout as out-of-distribution at test time; | superseded by the v0.2 redesign (docs/01) |
| Robot learning and sim-to-real | L9 | major | modify | The digital-twin check has no quantitative acceptance criteria and no consequence if it fails, and several gaps specific to this front end are not covered. | applied (docs/01, docs/02, docs/05) |
| Robot learning and sim-to-real | L10 | major | modify | The flyvis per-type parameters (resting potentials, time constants, per-connection-type scales) were trained by task optimisation on the real FAFB optic-lobe wiring. | superseded by the v0.2 redesign (docs/01) |
| Robot learning and sim-to-real | L11 | minor | not checked (minor) | X1 ('sample efficiency of readout-only training') compares only reservoirs against each other, on open-loop CF learning curves. | applied (docs/01) |
| Robot learning and sim-to-real | L12 | minor | not checked (minor) | The lidar speed governor and simulated L0 fields also run in the simulation campaigns. | superseded by the v0.2 redesign (docs/01, docs/05); addressed (docs/06) |
| Robot learning and sim-to-real | L13 | minor | not checked (minor) | The PPO budget is inconsistent across documents (3 against 10 seeds; | applied (docs/02) |
| Robot learning and sim-to-real | L14 | minor | not checked (minor) | The detection comparison is sim-to-real in disguise. The connectome heads and the fine-tuned baselines learn on simulated humans, pets and 2D-lidar legs of unknown fidelity. | resolved in the v0.2 rewrite |
| Systems and feasibility | F1 | critical | modify | Paper A's critical path cannot close by spring 2027. The chain runs serially. | superseded by the v0.2 redesign (docs/01, docs/06) |
| Systems and feasibility | F2 | critical | modify | The L0 concept is right, but four gaps would stop or endanger real trials. | applied (docs/01, docs/02, docs/05, docs/06) |
| Systems and feasibility | F3 | major | modify | The bandwidth argument ('event-driven propagation at 5 Hz reads about 0.5% of edges per step, under 1 GB/s') holds only for the LIF part. | applied (docs/01, docs/06); superseded by the v0.2 redesign (docs/02) |
| Systems and feasibility | F4 | major | modify | There is no end-to-end latency budget. The chain includes the camera exposure and GMSL2/ISP/ZED SDK delivery, the eye sampler, the 20 ms sync period (the command at the end of a period ... | applied (docs/01, docs/02, docs/05, docs/06) |
| Systems and feasibility | F5 | major | modify | The speed governor limits speed from 'the minimum lidar range in a 60 deg cone around the travel direction' and is 'identical for all conditions'. | superseded by the v0.2 redesign (docs/01, docs/05) |
| Systems and feasibility | F6 | major | modify | The twin effort is under-specified and partly aimed at the wrong tools. | applied (docs/01, docs/02, docs/06) |
| Systems and feasibility | F7 | major | modify | Robot pose from AMCL is adequate, but human and pet-proxy positions come from 'manual annotation of panoramas and scans on a pre-specified subset'. | applied (docs/01, docs/02, docs/06) |
| Systems and feasibility | F8 | major | modify | In simulation the labels come from 'a holonomic planner with ground-truth map and agent states'; | applied (docs/01) |
| Systems and feasibility | F9 | major | modify | The robot-hour ledger counts trials only. It leaves out bring-up, calibration, extrinsics, field checks, the sensor-model check, failed or aborted sessions and battery swaps, and it ... | applied (docs/01, docs/02, docs/06) |
| Systems and feasibility | F10 | major | modify | The plan files one ethics application and one DPIA in October covering everything, from recordings in 'two building zones' to actors, a second environment used 'outside office hours' and ... | applied (docs/06); superseded by the v0.2 redesign (docs/01, docs/02) |
| Systems and feasibility | F11 | major | modify | C5 claims a 'low-compute early-warning channel', and E10 requires the connectome to 'use less energy per frame' than the baselines. | applied (docs/01, docs/02, docs/05) |
| Systems and feasibility | F12 | major | modify | The WP0 distro spike ('try Lyrical, then Jazzy, on JetPack 7.2; | applied (docs/06); superseded by the v0.2 redesign (docs/01, docs/02) |
| Systems and feasibility | F13 | minor | not checked (minor) | The compute ledgers disagree: docs/02 gives about 805 GPU-hours for Paper A, while docs/04 gives about 485 for E3 to E6 and assumes 20 simulated seconds per wall-second in aggregate against ... | applied (docs/01, docs/02) |
| Systems and feasibility | F14 | minor | not checked (minor) | The repository is currently clean of platform-owner names, budgets and colleagues. | applied (docs/01, docs/02, docs/05, docs/06) |
| Connectomics and neuroscience | M1 | critical | modify | The graded optic lobe runs on pretrained flyvis parameters: per-type resting potentials, time constants and per-filter synapse scale factors, fitted by gradient descent to Sintel optic flow. | applied (docs/03, docs/05); superseded by the v0.2 redesign (docs/01); addressed (docs/06) |
| Connectomics and neuroscience | M2 | critical | modify | The open-loop H2 loom metric is "time-to-contact at trigger of the loom-alarm head", and the untrained loom alarm is defined as the summed rates of LPLC2 and LC4. | applied (docs/05); superseded by the v0.2 redesign (docs/01) |
| Connectomics and neuroscience | M3 | major | modify | Male-cns types are bilateral: left and right instances share a type name. | superseded by the v0.2 redesign (docs/01) |
| Connectomics and neuroscience | M4 | major | modify | (a) Dividing by n_j makes every neuron's total input equal to g. | applied (docs/01) |
| Connectomics and neuroscience | M5 | major | modify | Beiran and Litwin-Kumar show that a connectome leaves recurrent dynamics degenerate: the result depends on single-neuron parameters the wiring does not fix. | applied (docs/01, docs/03) |
| Connectomics and neuroscience | M6 | major | modify | Under RE1, range enters LPLC2 and LC4, which project to the giant fibre and other DNs in about one synapse. | applied (docs/01, docs/05) |
| Connectomics and neuroscience | M7 | major | modify | The task subgraph keeps neurons whose effective weight on the real connectome's input-to-DN paths exceeds a threshold, and the nulls are then rewired within that node set. | superseded by the v0.2 redesign (docs/01); addressed (docs/06) |
| Connectomics and neuroscience | M8 | major | modify | Fly circuits are tuned to fly-scale kinematics. A walking fly at 1 to 3 cm/s passing an object 5 mm away sees roughly 100 to 300 deg/s; | applied (docs/05); superseded by the v0.2 redesign (docs/01) |
| Connectomics and neuroscience | M9 | major | modify | The fly literature does not assign avoidance of static obstacles during forward walking to LPLC2 and LC4. | applied (docs/03); superseded by the v0.2 redesign (docs/01) |
| Connectomics and neuroscience | M10 | major | keep | (a) A single stable EPG bump is not guaranteed in a frozen model with uniform LIF parameters and one global gain. | applied (docs/05); superseded by the v0.2 redesign (docs/01) |
| Connectomics and neuroscience | M11 | major | modify | Pursuit is state-gated in flies. P1 arousal sets LC10a gain (Hindmarsh Sten et al.), arousal and forward speed raise AOTU019 gain (Collie et al.), and Schretter et al. | applied (docs/05); superseded by the v0.2 redesign (docs/01, docs/03) |
| Connectomics and neuroscience | m12 | minor | not checked (minor) | hDeltaB encodes the fly's estimate of its actual allocentric travel direction, computed from PFN (Lyu et al., Lu et al.). | superseded by the v0.2 redesign (docs/01, docs/03, docs/05) |
| Connectomics and neuroscience | m13 | minor | not checked (minor) | This is a factual error. R8 photoreceptors are not UV-sensitive: pale R8 express Rh5 (blue) and yellow R8 express Rh6 (green) [verify: add a spectral-sensitivity source to references.bib]. | applied (docs/01, docs/03, docs/05) |
| Connectomics and neuroscience | m14 | minor | not checked (minor) | Any hexagonal interpolation passes a median neighbour-angle check, so the check cannot detect a wrong correspondence between the micro-CT eye of another animal and the 892 male-cns columns, ... | applied (docs/05) |
| Connectomics and neuroscience | m15 | minor | not checked (minor) | The two documents disagree on whether DNg13 enters RO-bio yaw. | applied (docs/01, docs/03, docs/05) |
| Novelty and claims | M1 | critical | modify | The primary H1 configuration (RE1) is dominated by an engineered bypass. | applied (docs/05); superseded by the v0.2 redesign (docs/01) |
| Novelty and claims | M2 | critical | modify | The plan's own risk table rates 'H1 fails' as High likelihood. | applied (docs/01) |
| Novelty and claims | M3 | major | keep | The null ladder jumps from 'type-pair blocks' (N3) to 'the actual connectome'. | applied (docs/05); superseded by the v0.2 redesign (docs/01, docs/03) |
| Novelty and claims | M4 | major | modify | Two of the three H2 lesion sets are circular. (1) Loom: LPLC2 and LC4 are the RE1 injection site, so lesioning them under RE1 deletes the lidar input itself. | applied (docs/05); superseded by the v0.2 redesign (docs/01) |
| Novelty and claims | M5 | major | modify | H3 compares a frozen core with a ridge readout trained by DAgger from a privileged teacher against PPO-GRU trained by RL for 200 million steps. | superseded by the v0.2 redesign (docs/01) |
| Novelty and claims | M6 | major | modify | The summary claims comparison 'at matched trainable parameters and compute'. | applied (docs/01, docs/03, docs/06) |
| Novelty and claims | M7 | major | keep | The untrained loom alarm sums filtered LPLC2 and LC4 rates per sector. | applied (docs/01, docs/05) |
| Novelty and claims | M8 | major | modify | Claim 1 stacks qualifiers ('first ... frozen whole-CNS ... physical mobile robot ... | applied (docs/01, docs/03) |
| Novelty and claims | M9 | major | modify | Paper A claims a wiring effect from leg 1 only; the replication (BANC, E11) sits in Paper B, and BANC's optic-lobe coverage is unknown. | superseded by the v0.2 redesign (docs/01) |
| Novelty and claims | M10 | major | modify | FLYNN's headline claim (its arXiv abstract) is that a trained fly-connectome RNN has 'superior resistance to OOD data and tolerance to sensory loss without further training'. | applied (docs/01) |
| Novelty and claims | M11 | major | keep | The compass lesion, T2 homing, HM-d and the goal interface all assume that the frozen male-CNS LIF core, with Shiu parameters and one global gain, forms a persistent EPG heading bump that ... | applied (docs/05); superseded by the v0.2 redesign (docs/01) |
| Novelty and claims | M12 | major | modify | Paper B combines onboard real time and energy (E8), homing with HM-c against HM-d (E9), agent detection against YOLO11 (E10), and BANC replication plus the male pursuit probe (E11). | superseded by the v0.2 redesign (docs/01) |
| Novelty and claims | M13 | major | modify | The scoop risk is rated Medium, the trigger is 'matching preprint appears' and no response is defined. | applied (docs/01, docs/06) |
| Novelty and claims | M14 | major | modify | The plan's title and framing promise 'connectome-constrained sensor fusion', but no hypothesis or metric measures fusion. | applied (docs/01, docs/03, docs/05); superseded by the v0.2 redesign (docs/06) |
| Novelty and claims | M15 | minor | not checked (minor) | Several phrases read as self-promotion, or are unfair to competitors. | applied (docs/01, docs/03) |
| Reservoir and neuromorphic computing | RC1 | critical | modify | The primary H1 statistic (mean over T4 of CF(degraded)/CF(nominal), with a readout fitted on intact data only and CF = max(0, R^2)) mixes three effects. | applied (docs/05); superseded by the v0.2 redesign (docs/01) |
| Reservoir and neuromorphic computing | RC2 | major | modify | Operating-point matching uses quantities that do not set the dynamics the readout sees. | applied (docs/01); superseded by the v0.2 redesign (docs/05) |
| Reservoir and neuromorphic computing | RC3 | major | modify | Two null-construction details change each neuron's operating point in ways a single global gain cannot correct. | superseded by the v0.2 redesign (docs/01) |
| Reservoir and neuromorphic computing | RC4 | major | modify | The echo state check ('two initial states under the same input converge to 1% of their initial distance within 2 s', intact T1 replay only) is under-specified and tested on the wrong inputs. | applied (docs/01) |
| Reservoir and neuromorphic computing | RC5 | major | modify | No task-independent reservoir characterisation is planned. The diagnostics are rate, radius, gain, DN activity and structural reachability. | applied (docs/01) |
| Reservoir and neuromorphic computing | RC6 | major | modify | Standard reservoir-computing baselines are missing, and parameter count is the wrong fairness axis. | applied (docs/01) |
| Reservoir and neuromorphic computing | RC7 | major | modify | H3 compares a frozen core with a ridge readout trained by supervised DAgger on a privileged teacher against PPO-GRU trained by reinforcement learning. | superseded by the v0.2 redesign (docs/01) |
| Reservoir and neuromorphic computing | RC8 | major | modify | Several compute and energy claims do not hold for the hybrid model. | applied (docs/01, docs/02) |
| Reservoir and neuromorphic computing | RC9 | major | modify | The SpiNNaker2 stretch assumes a connectome-scale mapping that nobody has published. | applied (docs/01, docs/02) |
| Reservoir and neuromorphic computing | RC10 | major | modify | 'Unconventional computing' is claimed for work that runs as a GPU simulation. | applied (docs/01) |
| Reservoir and neuromorphic computing | RC11 | major | modify | T2 homing needs integrator or ring-attractor memory over tens of seconds to minutes. | applied (docs/05); superseded by the v0.2 redesign (docs/01) |
| Reservoir and neuromorphic computing | RC12 | minor | not checked (minor) | RO-all excludes only externally driven neurons ('cannot bypass the core by reading the encoders'). | applied (docs/01, docs/05); addressed (docs/06) |
| Reservoir and neuromorphic computing | RC13 | minor | not checked (minor) | At dt = 1 ms, the Shiu 1.8 ms synaptic delay and 2.2 ms refractory period cannot be represented exactly, and the plan does not state the rounding. | applied (docs/01) |
| Reservoir and neuromorphic computing | RC14 | minor | not checked (minor) | The bibliography lacks the core reservoir-computing literature that an RC referee checks, much of it from the PI's own Ghent lineage. | applied (docs/01, docs/03) |

## Appendix B. Round 2 items (v0.2)

These were resolved by the v0.3 delta (section 3.2).

| Lens | Severity | Issue (first sentence) |
|---|---|---|
| Editor and methodologist | critical | The documents disagree on whether the waypoint and body twist enter the core in Paper A. |
| Editor and methodologist | major | The Theil-Sen adjustment of I_deg on I_nom is exact under exchangeability. |
| Editor and methodologist | major | The nuisance model that defines the H1 and H2 targets includes the measured body twist. |
| Editor and methodologist | major | H1 needs all three arms to pass, and the weakest arm is weaker than the power table says. |
| Editor and methodologist | major | The SESOI is z = 1.0 in units of each rung's own spread after adjustment, not in task units as round-1 M10 asked. |
| Editor and methodologist | major | Neither H2 comparator isolates fusion. - N3s: N3t and N3s preserve every (pre type, post type, sign, side) block. |
| Editor and methodologist | major | H3 is no longer circular, but it no longer tests the central wiring either. |
| Editor and methodologist | major | Four quantities are still set on the connectome, or measured differently for it. |
| Editor and methodologist | major | Paper A still carries: - three confirmatory hypotheses (H1 in three arms, H2 in two, H3 in two); |
| Editor and methodologist | major | This finding concerns Paper B. (a) Five seeds are trained per arm, but only the median-twin seed goes to the robot, and the mixed model has no seed term. |
| Novelty and claims | major | The plan names two outcomes; at least four are likely. - Inconclusive band. |
| Novelty and claims | major | No registered interpretation covers the outcome the closest precedent predicts: N6 matches or beats the connectome. |
| Novelty and claims | major | Paper A opens with FLYNN's claim. Per its abstract, FLYNN shows 'tolerance to sensory loss without further training', against conventional networks that failed 'even when specifically ... |
| Novelty and claims | major | H3 is close to guaranteed by construction, so it validates the pipeline rather than reporting a finding. |
| Novelty and claims | major | Three problems with H2: - Its motivation is type-level convergence (LC16 onto MDN, antennal touch onto MDN). |
| Novelty and claims | major | The documents contradict each other on the goal entry. - 01 and 04 send the carrot bearing into the core as an FC2 bump in Paper A: 'the closed-loop estimate inherits it'. |
| Novelty and claims | major | Paper B is still bundled: four questions in 8 pages. - It holds H4 (a 2 x 2 plus references, in two environments), H5, E10 (eight detection systems; |
| Novelty and claims | major | The C5 criterion was weakened after round 1. - The adjudicated criterion was: the RE0 fly pathway is non-inferior to the single-type LPLC2 model (system 7), and gives a longer lead time ... |
| Novelty and claims | major | C4 is one of the stated reasons the equivalence case is 'still RA-L material', but as specified it is thin: - About 1.5 h of recordings: three 0.5 h sets plus the H2 and H3 scenes. |
| Novelty and claims | minor | (a) Claim 1 still stacks qualifiers behind 'first': frozen male-CNS, robot navigation substrate, a pre-registered ladder listing eight rung types, one frozen front end. |
| Connectomics and neuroscience | critical | The documents disagree on whether the carrot and body twist enter the core in Paper A. |
| Connectomics and neuroscience | major | A double-edge swap inside a block (a→b, c→d becomes a→d, c→b) changes nothing when the block has only one postsynaptic or one presynaptic neuron per side, and N9's block mean equals the ... |
| Connectomics and neuroscience | major | VPN input is neither complete nor fixed across rungs. (a) Not complete. |
| Connectomics and neuroscience | major | Several quantities are fitted so that the connectome's own circuits work, then copied to every rung. |
| Connectomics and neuroscience | major | The validated Shiu model is silent at rest and is driven only through a few stimulated afferents. |
| Connectomics and neuroscience | major | The transfer statistic is likely to sit at its floor for every substrate. |
| Connectomics and neuroscience | major | Time scaling fixes the mismatch with fly tuning, but it multiplies every model-time delay by s in robot time, and the plan defines non-biological readout choices in model time as well. |
| Connectomics and neuroscience | major | The specificity criterion asks that the loom lesion impair loom responses more than 'waypoint following', which is measured by a DN-pool head fitted to the teacher's ω on free-space steps. |
| Connectomics and neuroscience | minor | FlyWire replication is a headline claim (C2), but the pipeline pieces it needs are specific to male-cns. |
| Connectomics and neuroscience | minor | Replacing each (type, type, sign, side, column offset) block by its mean gives fractional counts to every pre-post pair in the block, so sparse strong connections become dense weak ones. |

## Appendix C. Round 3 items (v0.3)

These were resolved by the v0.4 delta (section 3.3), with the residual points closed by F1 to F23 (section 3.4).

| Lens | Severity | Issue (first sentence) |
|---|---|---|
| Editor and methodologist | critical | The v0.3 target e = y − y_free is not goal-free. As specified, it is also not guaranteed to keep sustained avoidance, and the Stage 1 blocker built on it fails by construction. |
| Editor and methodologist | major | Three D2 decisions condition on the connectome's own pilot values, yet the confirmatory test ranks the same instance. |
| Editor and methodologist | major | The four registered H1 branches are neither exclusive nor exhaustive. |
| Editor and methodologist | major | N6 decides the core-value-added wording ('carries' or 'retains more' only if dI > Δ) and is the answer to Kuklev's result. |
| Editor and methodologist | major | The H1 decision requires the real-replay arm, yet that arm is set up as the weaker construct and is never piloted. |
| Editor and methodologist | major | The binding resource has no ledger. GPU-hours and robot-hours are costed once, but PI days are not, although the plan assumes about two days per week [verify] with January and June as ... |
| Editor and methodologist | major | The nominal handling v0.3 added for the expected case is unvalidated in open loop and absent in closed loop. |
| Editor and methodologist | minor | Several cross-document statements still disagree. (a) The round-2 audit fix N is incomplete. |
| Novelty and claims | major | The four registered H1 branches assume the connectome sits at or above the rungs, but the plan's own precedents predict the opposite case. |
| Novelty and claims | major | The IL-GRU and PPO-GRU baselines observe normalised column luminance, pooled into 64 sectors at matched size or all 1,442 columns at standard size. |
| Novelty and claims | major | The likely Paper A has no robotics result, and section 1 supplies the out-of-scope objection. |
| Novelty and claims | major | FlyWire gets only N1 and N3s rungs, with no N5. - Neither Δ (0.2 x the connectome-over-N5 gap) nor G_r can be computed on FlyWire. |
| Novelty and claims | major | Paper C's comparator and title do not match what is measured. |
| Novelty and claims | minor | The priority sentence is contradicted by the plan's own sources: - flyconnectome-nulls shows standard nulls beating the connectome while boundary-preserving nulls give equivalence, which is ... |
| Novelty and claims | minor | The title and skeletons promise more than the evidence shows. |
| Novelty and claims | minor | Two pointers in the plan lead nowhere or disagree. - docs/07-review-log.md is linked three times and described as listing 'every finding and its resolution', but the file does not exist. |
| Connectomics and neuroscience | major | The new target e = y - y_free keeps sustained avoidance but ignores visual reafference. |
| Connectomics and neuroscience | major | With the optic lobe frozen, the only retinotopy left inside the core is how the neurons of one VPN type, each with its own receptive field, distribute their synapses onto targets. |
| Connectomics and neuroscience | major | Many DN types have one neuron per side, and N3s adds column constraints (and receptive-field bins under the previous item), so N3s may fail the 30% floor at WP1. |
| Connectomics and neuroscience | major | The anatomical rule keeps all VPNs; neurons with at least 20% of their synapses in the AOTU, central complex, LAL or GNG; |
| Connectomics and neuroscience | major | Both arms of H3 rest on parts that the model lacks or leaves undefined. |
| Connectomics and neuroscience | minor | dI against N6 is a registered primary descriptor, and it decides whether the paper may say the core 'carries' or 'retains more' information. |
| Connectomics and neuroscience | minor | The floor is computed only on VPN-to-DN weight, but H2's expected N3s equivalence concerns the routes from the RE2 afferents to the DNs. |
| Connectomics and neuroscience | minor | The male-cns sign rule works at type level (consensusNt, then celltypePredictedNt). |
