# Testing a frozen male Drosophila connectome against matched null networks for robot navigation under sensor loss

**Status:** Plan v0.4.1, 2026-09-29: v0.4 (revised after three internal review rounds; design frozen for PI revision) with the platform update.

**PI:** Francis wyffels (Ghent University, IDLab-AIRO). The PI carries out the work with AI coding assistance (Claude Code), so the scope is lean and paper-first; thesis students and group members are optional additions.

**Companion documents:** [docs/02](02-materials.md) (hardware, software, data, licences), [docs/03](03-related-work.md) (bibliography and novelty matrix), [docs/04](04-experiment-protocols.md) (protocols E1 to E12; the compute, robot-hour and PI-day ledgers in its section 3), [docs/05](05-interface-spec.md) (interface tables), [docs/06](06-repo-blueprint.md) (repository) and [docs/07](07-review-log.md) (the three review rounds and how each finding was handled). Citations resolve against [references.bib](../references.bib). [verify] marks facts not confirmed at the time of writing; [design] marks values we chose and will revisit.

**Main changes from v0.3:** a counterfactual, goal-orthogonal H1 target and new leak checks; rung-pilot D2 decisions; five outcome classes and a connectome-independent axis; a type-level slot, a retinotopic N3s and IL-N6; robotics sentences in the skeletons; a teacher-driven real arm; a PI-day ledger; the dog session in Paper C.

**v0.4.1 platform update:** the platform facts now come from the base URDF (rev 0.4); the four base fisheyes are the eyes, with nearest-camera sampling, an 88-degree cut and body masks; the 0.4 m/s design maximum raises *s*; the plan prefers Isaac Sim 6.0.1 if Isaac Lab 3.0 runs on it (docs/07 section 3.5).

---

## 1. Summary

The male Drosophila central nervous system (CNS) connectome, male-cns v1.0, maps 166,700 neurons of 11,710 types across the central brain, both optic lobes and the ventral nerve cord (VNC) [@berg2026sexual; @googleblog2026malecns]. FLYNN, a fully trained FlyWire network, reports "superior resistance to out-of-distribution (OOD) data and tolerance to sensory loss without further training" for a simulated robot [@wang2026flynn]. We ask which level of structure, if any, keeps the information such robustness needs when the wiring is frozen: the exact wiring, or a property that matched null networks already share? We test whether a connectome's structure is a useful inductive bias for a robot under sensor loss; if frozen DINOv2 features or a tuned echo state network beat it, we report that as a result.

**Approach.** We use the reservoir-computing paradigm with a connectome as a fixed dynamical substrate. A shared, frozen front end (four base fisheye cameras, two virtual compound eyes and the pretrained flyvis optic lobe [@lappalainen2024connectomeconstrained]) drives a frozen core, the male CNS from the visual projection neurons (VPNs) onward, run as a leaky integrate-and-fire (LIF) network with the parameters of the FlyWire whole-brain model [@shiu2024drosophila]. A linear readout on the descending-neuron (DN) pool is added to a shared goal controller, which alone receives the waypoint and the body twist. Null networks rewire only the core, so each comparison asks what the central wiring adds to a fixed visual system. The platform, [ROBOT NAME], is a four-wheel swerve-drive (holonomic) base with four fisheye cameras, two safety laser scanners and eight sonars (section 5.1).

**Hypotheses** (section 4). Paper A: **H1 (primary)**, with vision as the only sensor input and under held-out degradations, the DN pool of the male-CNS core retains more information about obstacle-attributable commands after refit than the degree-preserving rung (N1) and the type-level rung (the finest of N3s, N3t and N3c that clears the WP1 floor), the precondition for robustness; **H2**, cameras and range sensors entering through different neurons share an obstacle code in the DN pool more than in N1 and a side-preserving path-length rung (N4s). Paper B: **H4** (sim-to-real transfer) and **H5** (onboard real time). Paper C: **H3**, a wiring-specific double dissociation of looming and optomotor pathways. Exploratory analyses X1 to X5 never support confirmatory claims.

**Inference and output.** Each claim ranks the single connectome against 99 instances per rung in open-loop replay of simulated and real robot sensor streams, with a directional criterion in closed-loop simulation. A smallest effect size of interest (SESOI) from rung medians turns a null result into an equivalence statement, five outcome classes per rung generate the abstract, and FlyWire v783 replicates H1. Paper A is submitted at the end of July 2027 with a real replay benchmark that includes raw frames; section 11 sets its venue from the outcome.

---

## 2. Motivation

### 2.1 The connectome milestone

Janelia released male-cns v1.0 on 8 June 2026 under CC-BY 4.0 [@janelia2026malecns; @malecns2026download], and the *Cell* paper followed in September [@berg2026sexual]. The preprint reports 25.6 million edges between 166,391 neurons (166,691 neurons in total) and matches 97.5% of neurons to a type in FlyWire, the hemibrain or MANC [@berg2025sexual], so work on the female brain [@dorkenwald2024neuronal; @schlegel2024wholebrain] and the male nerve cord [@takemura2024connectome; @marin2024systematic] carries over, and 892 medulla columns per eye are mapped [@hoeller2026organization]. Postsynaptic completion is 42%, octopamine and serotonin calls [@eckstein2024neurotransmitter] are "unclear", and gap junctions and neuromodulation are absent. The data appeared as v0.9 in October 2025, so using them is no contribution in itself.

### 2.2 Why a robot is the right test bed

An LIF model of the FlyWire brain matched 91% of 164 testable predictions [@shiu2024drosophila], and a connectome-constrained optic lobe recovered the tuning of dozens of cell types [@lappalainen2024connectomeconstrained]. A robot adds a closed loop, real sensor noise, a non-fly body and engineering baselines, and fly circuits map onto its needs: in walking flies, LPLC1 slows the animal on a collision course [@tanaka2022neural], LC16 drives backing through the moonwalker DNs [@sen2017moonwalker], and LPLC2 and LC4 drive the giant fibre for escape [@klapoetke2017ultraselective; @ache2019neural]; LC10a and the AOTU support state-gated pursuit [@ribeiro2018visual; @collie2026specialized]; a few DNs set speed, turning, backing and stopping [@rayshubskiy2025neural; @bidaye2020two; @bidaye2014neuronal; @sapkal2024neural]. The EPG ring holds heading [@seelig2015neural; @kim2017ring] and PEN neurons update it [@green2017neural].

### 2.3 The reservoir-computing lens

We treat the core as a reservoir in the sense of echo state networks and liquid state machines [@jaeger2001echo; @maass2002realtime; @lukosevicius2009reservoir], the setting in which Ghent work unified reservoir methods [@verstraeten2007experimental] and defined information-processing capacity [@dambre2012information]. The lens keeps the claim about structure, because no core weight is trained (FLYNN trains every weight under the mask, so its evidence concerns topology as an inductive bias [@wang2026flynn]); ridge readouts on stored states make 99-instance rungs affordable; and task-independent descriptors [@legenstein2007edge; @manjunath2013echo] explain an H1 result in either direction. The flyvis front end has 734 parameters fitted to optic flow on 45,669 units in 721 columns [@lappalainen2024connectomeconstrained], so "frozen and untrained" refers to the core, and per-superclass scale factors, if D1 needs them, make even the core partly tuned (H1 is then reported with and without them). An unconventional-computing claim proper (physical substrate, measured energy) is reserved for the neuromorphic port (E12).

### 2.4 The group's record and its gaps

The group fused distance sensors and a camera through a modular reservoir for a simulated e-puck, evaluated qualitatively [@waegeman2009modular], generated sequences with reservoirs [@wyffels2013sequence], closed a spiking loop of FORCE-trained LIF populations with a simulated quadruped [@vandesompele2020closed], found the spectral radius a weak echo-state indicator in sparse networks (violations rose from 0.031% at full density to 3.8% at 1% connectivity) [@caluwaerts2013spectral], and raised transferable quadruped gaits from 2 of 5 to 16 of 20 by body randomisation [@vandesompele2019body]. It has no connectome, Drosophila, neuromorphic, indoor-navigation or Isaac Sim publication, and its spiking record ends in 2020 [@vandesompele2020dendritic]. Hence E1 replicates a published whole-brain model first, the baselines are standard, and the neuromorphic port stays a stretch goal.

---

## 3. State of the art and gap

This section is condensed; [docs/03](03-related-work.md) holds the annotated bibliography and the full novelty matrix.

### 3.1 Embodied connectome controllers

**FLYNN** trains all weights, biases and leaks of the 139,255-neuron FlyWire network as a leaky RNN controlling a simulated differential-drive robot from two grey cameras, a wind-coded target cue and touch: 92.9% success in training, 42.1% under out-of-distribution textures and 44.3% when blind [@wang2026flynn]. **Jin et al.** (FlyGM, our label) steer a simulated fly with the FlyWire graph as a message-passing network, with heading errors of 8.29 degrees against 13.55 for a degree-preserving rewire and 125.36 for an Erdős-Rényi graph [@jin2026wholebrain], the closest embodied precedent for H1.

Unreviewed 2026 repositories run the male CNS on physical robots. **Ommatid** runs it frozen with a fixed DN readout on a hexapod, with pre-registered degree-preserving and sign-scrambled nulls [@ommatid2026repo], but its looming response was a surround-fill artefact and its null re-derived the input column map per shuffled graph; we adopt its pre-registration and remove that confound. **MaleCNS-Driving-Robot** injects sonar into array indices without controls [@noyanov2026malecnsrobot]; frozen cores with trained readouts exist in simulation [@microcatfly2026repo; @connectomepilot2026repo; @haltere2026repo]; hand-designed insect models [@stone2017anatomically; @gattaux2025routecentric] and LPLC2-inspired detectors [@zhao2023fly] run on robots without connectome wiring [@webb2020robots]. Neural circuit policies steered a car [@lechner2020neural] and liquid networks flew drones out of distribution [@chahine2023robust], with robustness credited to bio-inspired neuron models and wiring motifs but no structural null.

### 3.2 Null results as the reason for our design

| Finding | Design requirement here |
|---|---|
| Male-CNS echo state network: no wiring advantage over four control wirings, 8 to 11 times lower memory capacity than random rewiring [@kalajdzic2026flybrainreservoir] | Memory capacity per instance; information retained; an inferior class |
| Random nulls often match or beat *C. elegans* connectome reservoirs [@reimers2026benchmarking] | 99 instances per rung; SESOI and equivalence |
| The flyvis topology advantage largely disappears under degree-preserving nulls [@dhiman2026topological] | Shared frozen front end; core-only rewiring |
| Rewiring costs accuracy, but the intact circuit does not beat its own moving retina [@kuklev2026survives] | N6, IL-N6, frozen-feature references, core value added dI |
| One spectral radius for all variants applies a different gain to each [@churchland2026determinants] | A priori operating-point targets |
| Male-CNS slow modes come from nearly closed sets at reconstruction edges [@kopel2026preregistered] | Reconstruction-edge sensitivity analysis |
| The reservoir advantage appears at radius 0.99 and reverses at lower radii [@costi2025drosophila] | Equal tuning budget; regime check; operating-point grid |
| Degree-preserving swaps add sensory-to-motor shortcuts [@flyconnectomenulls2026repo] | Path-length-preserving N4 and N4s; N4 diagnoses an inferior result |
| Looming response from surround fill; input map re-derived per null [@ommatid2026repo] | Stimulus hygiene; frozen, hashed input map |

### 3.3 Comparison with the closest work

FLYNN controls only against a Watts-Strogatz network, FlyGM uses unsigned degree-preserving and Erdős-Rényi nulls, Kuklev degree- and type-pair-preserving nulls without a body, and Ommatid a confounded degree-preserving null. This plan has two rows in the novelty matrix: the full structure ladder and a FlyWire replication on simulated and real replay, and, on the closed-loop robot, a median type-level-rung instance, N6 and Nav2, which test transfer, not wiring.

### 3.4 Novelty statement

1. We rank a frozen connectome core against a pre-registered structure ladder whose rungs share one frozen front end, input map and readout, on simulated and real robot sensor streams, and replicate on FlyWire; unlike Kalajdzic [@kalajdzic2026flybrainreservoir], the targets are robot commands read from the DN pool and each rung has 99 instances [verify: Kalajdzic's inputs and controls]; unlike Kuklev [@kuklev2026survives], the rewired part is the central brain.
2. We test whether cameras and range sensors that enter through different neurons share an obstacle code in the DN pool, against a positive control that converges by construction (Paper A); Paper C varies how lidar and sonar enter (looming stage or mechanosensory pathways) against random-entry controls matched on superclass, count and path length to the DN pool.
3. We release a real-robot replay benchmark that ranks feature substrates against structural nulls, with downsampled raw frames for scoring conventional encoders. Paper B measures the sim-to-real loss and onboard execution of a frozen-core controller against a frozen random reservoir, the frozen front end alone, trained recurrent policies and Nav2 [@macenski2020marathon]; Paper C tests the looming pathways as an early-warning channel for people and pets against a single-type looming model, a tracked camera detector and DR-SPAAM [@jia2020drspaam].

Controllers are compared at matched trainable parameters, with inference cost reported separately. We do not claim to be the first to run the male CNS or any fly connectome on a physical robot, to use the male CNS, to feed range sensors through a connectome, or to control a robot with a frozen connectome and a trained readout.

---

## 4. Research questions, hypotheses and contributions

### 4.1 Research questions

- **RQ1 (structure, Paper A):** which level of connectome structure, if any, keeps information about obstacle-attributable commands in the DN pool, available to a refit readout, when cameras fail or lighting and texture shift?
- **RQ2 (shared code, Paper A):** does an obstacle code learned from one modality transfer to another that enters through different neurons?
- **RQ3 (mechanism, Paper C):** does the real wiring route loom responses and optomotor steering through separable visual pathways?
- **RQ4 (deployment, Paper B):** does a frozen core cross the sim-to-real gap better than trained recurrent policies, a frozen random reservoir and the frozen front end alone, and run onboard?

### 4.2 Confirmatory hypotheses

Each paper has its own embargoed OSF registration [@osf2026]: Stage 1 (Paper A: H1, H2) after the D2 pilot, Stage 2 (Paper B: H4, H5) after D3, and a Paper C registration (H3, E6-C, E10). Pilot scenes and null seeds never enter a confirmatory test. The primary configuration is R1 (readout only), RO-lin, HM-c and T1, with RE0 for H1 and H3 and RE2 for H2; docs/04 holds the protocols.

**Goal and twist rule.** The waypoint and the measured body twist reach only the shared goal controller (section 5.6); outside X4, no FC2, PEN or PFN drive and no twist input enters the core. Leak check (a) blocks Stage 1 if it fails at D2 for the connectome or any rung median: with all cameras grey (T4.4, RE0), the refit DN-pool R² on the H1 target stays below 0.01. Leak check (b) compares the connectome's decoding of goal features (carrot bearing φ_c and distance d_c) from nominal DN states with each confirmatory rung's median: if it exceeds one by more than Δ, the goal basis of ĝ is extended by a fixed nonlinear basis in bearing and distance (harmonics of φ_c to third order and Gaussian bumps in d_c at 0.5 m spacing; registered now) and the test runs once more; a second failure makes H1 against that rung "goal-confounded" (class 5, unresolved), with the reason stated. Visual reafference, the robot's own avoidance seen as optic flow, is a route to causal confusion [@dehaan2019causal; @codevilla2019exploring], so the H1 statistic is always I − I_ego per instance (same degradation and nested cross-validation; the uncorrected I is secondary). In simulation, I_ego comes from each H1 episode re-rendered along the same camera trajectory without clutter and agents; on the robot, from each logged phase-1 course re-driven along the same trajectory (AMCL tracking) with the movable clutter removed, walls and fixed furniture kept and the same camera streams recorded.

**H1 (primary): the structure ladder under degradation.** In the vision-only configuration (RE0), under held-out visual degradations (loss of 1 to 3 cameras in unseen patterns; out-of-distribution lighting and texture), the DN pool of the male-CNS core retains more information about obstacle-attributable commands after refit than N1 and the type-level rung: the precondition for robustness, not robustness itself. The type-level rung is the finest of N3s, N3t and N3c that clears the WP1 floor (section 5.8), named in Stage 1 and used in the pilot and on FlyWire; with only N1 left, "confirmed" is ruled out.
- *Target and statistic.* e = y − y_free, with y_free a counterfactual teacher chain along the logged trajectory (own warm start, previous command and smoothing state; MPPI noise shared with y, or a deterministic solver). Floor-plan walls and fixed furniture stay in y_free and u_goal, so "obstacles" means clutter and agents, online and offline. The primary target is e⊥ = e − ĝ(goal features), ĝ cross-fitted once on teacher data and added to u_goal. Information retained I is the nested cross-validated R² on held-out scene blocks of a ridge readout refit on degraded (I_deg) or nominal (I_nom) DN-pool states.
- *Nominal adjustment* (docs/04 E3). Within the rung's 5th to 95th nominal percentile, a reliability-corrected Deming adjustment; outside it, a handicap on the higher-nominal side: a connectome above the band is brought to the rung median, and below it each rung instance is brought to the connectome's nominal level. It is valid only if a D2 null calibration in both directions (the highest-nominal pilot instances handicapped to their rung median, median instances to a low pilot level) leaves their mean I_deg percentile at 0.5 ± 0.1 [design]. Closed loop applies the registered open-loop handicap level and reports each instance's drop from nominal beside it.
- *Decision and SESOI.* Rank tests at K = 99, Holm over N1 and the type-level rung, in both open-loop arms (simulated and real replay), plus a directional closed-loop criterion (the connectome's adjusted statistic above each rung's 80th percentile, K = 49 for N1 and the type-level rung). Δ = 0.2 × (best pilot rung median − median N5) in R², at least 0.01, or 0.2 × (I(N6) − median N5) if that gap is not positive.
- *Outcome classes*, per confirmatory rung in order of precedence: (1) **above**, Holm p ≤ 0.05 and D ≥ Δ; (2) **significant, below the SESOI**; (3) **equivalent**, the 90% interval of D within ±Δ; (4) **inferior**, that interval entirely below −Δ or a descriptive lower-tail rank p ≤ 0.05, with N4 as the shortcut diagnostic; (5) **unresolved**. A class needs both open-loop arms. **Confirmed** means above both rungs with the closed-loop criterion met (otherwise a replay-only claim); a result above N1 alone is worded by rung ("exceeds degree-level structure, not type-level").
- *Ladder quantities.* Per rung z, percentile, D and the connectome's nominal percentile, with every rung median and the connectome on a connectome-independent axis from median N5 (0) to I(N6) (1); the gap closed G_r = (median_r − median_N5) / (I_connectome − median_N5) is added when the connectome-over-N5 gap exceeds Δ.
- *Core value added.* dI = I(connectome) − I(N6), and dI against the best reference substrate (DINOv2 features, a tuned echo state network, next-generation reservoir computing or NG-RC), are primary descriptors that govern the wording (section 14).
- *Secondary.* FLYNN's comparison: the connectome against IL-GRU and IL-N6, all trained with dropout augmentation, on held-out perturbations without refit, in closed loop.

**H2: a shared obstacle code across modalities.** Under RE2, range enters mechanosensory afferents and vision the eyes, so no encoder makes them converge. A low-rank transfer readout (rank 2 to 4, fitted between camera-only and range-only DN responses to the same scene events) predicts the obstacle-attributable command across modalities better in the male CNS than in N1 and N4s; the statistic is the unclipped cross-modal R² over both directions, adjusted for within-modality R² as in H1, with the camera-only readout on ego-residualised states. The primary target is slowing or backing, where looming and antennal touch converge on MDN [@sen2017moonwalker; @liessem2026control]; turning is secondary. The giant fibre's Johnston's-organ input comes from the sound-sensitive A and B subgroups through mixed electrical and chemical synapses [@pezier2014engrailed] [verify: subgroups and synapse types], not from the C and E subgroups that RE2 drives; if WP1 finds a negligible chemical path weight from the RE2 targets to DNp01 (reported beside MDN's), the rationale rests on MDN, with the targets unchanged. Holm runs over N1 and N4s at K = 99 in both replay arms; N3s is tested for equivalence (margin Δ_2, by the H1 rule), the expected result unless a named sub-type mechanism predicts otherwise, stated only if at least 30% of the RE2-to-DN effective weight changes. RE1 (convergent by construction) and N6 are the positive and negative controls. H2 stays confirmatory only if at D2 the positive control passes and the median pilot N1 and N3s instances reach the floor (cross-modal R² ≥ 0.02, within-modality R² ≥ 0.10, transfer ratio ≥ 0.3 and above N6). "Fusion" requires superadditivity F > 0 against the rungs. Experiment E6-A.

**Paper B (Stage 2).**
- **H4 (sim-to-real).** Learner {DAgger, PPO} by architecture {frozen core with linear readout, GRU at matched trainable parameters}, plus IL-N5 (the median N5 instance), IL-N6 (the N6 vector, same readout and DAgger) and a standard-size GRU reference, each a residual on the same u_goal. The metric is the absolute drop in progress-weighted SPL (pSPL) from nominal twin to robot: three seeds per arm, each run once on 10 courses, seed a random effect nested in arm. Twin pSPL must reach 0.6 of the teacher's and lie within 0.1 across each contrast's arms, or it enters as a logit-scale covariate; E7-lite variance components set the power. Confirmed if, under each learner, the one-sided 95% interval of the frozen-core-minus-GRU difference in drop lies below zero. Attribution: "connectome" if the core's drop beats both IL-N5's and IL-N6's, "frozen reservoir" if it beats IL-N6's but not IL-N5's, else "the frozen flyvis front end".
- **H5 (onboard).** The deployed controller (task subgraph, N9 or compressed N9) runs in closed loop on the research Orin with qRTF at most 1 including I/O (99th percentile over at least 30 minutes, against robot time), within the latency budget (section 8.4).

**Paper C: H3, a wiring-specific double dissociation.** Under RE0, silencing the loom set (LPLC1, LC16, LPLC2, LC4) impairs loom responses (slowing, backing, stopping, read from the DN pool by heads fitted on the intact core) more than optomotor steering (DNa01/DNa02 asymmetry under imposed yaw), and silencing the lobula plate tangential cells (HS, VS and other LPTCs) does the reverse. Each impairment is a z against 99 random whole-type lesions (section 5.10). Confirmed if each set ranks above its random lesions on its own function at p ≤ 0.05 and both SI_z (own-function minus other-function z) have 95% bootstrap intervals above zero, in simulated open loop and then on real replay. "Wiring-specific" requires the connectome's z, computed from 19 random lesions like each instance's, to rank above those of 39 instances each of N1 and N3s at p ≤ 0.05; otherwise the paper says "necessity of these pathways in the connectome-driven controller". Lobula-plate cells couple electrically to DNs in blowflies [@haag2007integration; @wertz2008nonlinear], Drosophila has DNOVS-like neurons [@suver2016array] [verify: electrical share in Drosophila], and the connectome has no gap junctions: if the gate (d) sub-check fails, H3 becomes a single dissociation (loom set against random lesions, optomotor steering spared) or gains a declared electrical coupling term, identical in every instance. Experiment E5.

### 4.3 Exploratory analyses

- **X1 (Paper B):** closed-loop sample efficiency (twin success against minutes of teacher data) for the connectome, N5, N6 and IL-GRU, with PPO against environment steps.
- **X2 (Paper D):** replication on BANC v888 [@bates2026distributed] where its optic-lobe coverage allows [verify: BANC optic-lobe coverage].
- **X3 (Paper D):** with a declared tonic P1 drive [@hindmarshsten2021sexual; @schretter2024social], the effect of an LC10a/AOTU lesion on target orienting should grow with the drive, including the male-specific LoVP92 -> VES200m -> DNg13 route [@berg2025sexual].
- **X4 (Paper D):** compass and homing (T2), conditional on D1 gate (e), otherwise with a declared engineered integrator; ring attractors can need type-level scale factors [@biswas2024fly], and the ring-to-EPG rule [@fisher2019sensorimotor] is shared by every instance.
- **X5 (Paper D, or Paper A if time allows):** FLYNN's setting with all weights trained, R3 on the task subgraph for the connectome and five N1 and N3s instances each, on T4, descriptive.

### 4.4 Contributions and the evidence each needs

| ID | Contribution and evidence | Paper | Stands if H1 fails? |
|---|---|---|---|
| **C1** ladder pipeline | Open, versioned pipeline from male-cns v1.0 to a closed-loop controller, with ladder generators and validators (E1, E2) | A | As a released tool |
| **C2** structure-ladder evidence and shared obstacle code | Which level of structure keeps obstacle-attributable command information under sensor loss, replicated on FlyWire (H1; E3, E4), and whether the modalities share an obstacle code (H2; E6-A) | A | Yes: every branch places rungs and connectome on the N5-to-N6 axis |
| **C3** real replay benchmark | Raw frames, column samples, range sectors, teacher labels, splits, ladder generators and scorer (E4), subject to clearance | A | Yes |
| **C4** deployment | Sim-to-real against IL-N5 and IL-N6 (H4) and onboard execution (H5) (E7, E8) | B | Yes |
| **C5** looming early-warning channel for people and pets | Range interfaces, the circuit double dissociation, agent detection and response with a dog session (H3; E5, E6-C, E10) | C | Yes |

---

## 5. System and methods

### 5.1 Platform

The platform's navigating base is defined by the base URDF (`sim/assets/base/base.urdf`, revision 0.4), which supersedes earlier platform documents where they disagree. On its swerve base (design maximum 0.4 m/s), [ROBOT NAME] carries four Stereolabs ZED X One S cameras with the 1.38 mm fisheye lens (204 x 137 degrees, 1920 x 1200 at up to 60 fps, global shutter) [@stereolabs2026zedxone], level at 0.246 m and facing front, rear, left and right, the only cameras Papers A to C use; two SICK nanoScan3 safety laser scanners at diagonally opposite corners, whose scan plane at 0.197 m covers 360 degrees together; eight ultrasonic sonars at 0.0385 m, one per bumper segment [verify: beam angle, range, rate and interface]; sixteen bumper switches; wheel odometry from the module encoders; and the camera IMUs. A **dedicated** Jetson AGX Orin 64 GB [@nvidia2026jetsonorin] (or Thor [@nvidia2026jetsonthor]) runs the research stack, so the platform's own computer (a ZED Box Orin NX in the base, which captures the base cameras) is never touched [verify: camera access from the research computer]; a safety PLC gates motion independently of every computer. The workstation has an RTX PRO 6000 Blackwell (96 GB, 1.8 TB/s) [@nvidia2026rtxpro6000] [verify: one or two cards]. docs/02 section 1 lists the sensors and their open checks; docs/05 section 2 gives the camera poses and the sampling.

### 5.2 Layered architecture

L0 is the independent safety layer; L1 the shared frozen front end plus the range encoders; L2 the frozen core, the only part that rungs rewire; L3 the DN-pool readout, the shared goal controller and the holonomic mode.

```mermaid
flowchart LR
  CAM[4 base fisheyes] --> EYE[Eye sampler<br/>2 x 721 columns]
  subgraph L1[L1 shared frozen front end]
    EYE --> FV[flyvis plus LPi and Li units] --> MAP[Frozen hashed input map<br/>every edge onto a VPN]
    RE[Range encoding<br/>RE0, RE1, RE2 or REr]
  end
  subgraph L2[L2 frozen core from VPN axons onward]
    VPN[VPNs] --> CB[LIF central brain and VNC<br/>the only edges rungs rewire] --> DN[DN pool]
  end
  subgraph L3[L3 readout and goal controller]
    GC[Shared goal controller u_goal] --> HM[Sum, then HM-c or HM-d]
    RO[RO-lin, RO-bio or RO-all] --> HM
  end
  MAP --> VPN
  DN --> RO
  RNG[Lidar and sonar] --> RE
  RE -->|RE1, REr-1| VPN
  RE -->|RE2, REr-2| CB
  WPT[Waypoint and body twist] --> GC
  HM --> CAP[Speed cap, rate limits] --> DRV[Drive controller<br/>stops without heartbeat]
  RNG --> PLC[L0 safety PLC] -->|protective stop| DRV
```

*Figure 1. Controller layers on [ROBOT NAME]. Rungs rewire only core edges; waypoint and body twist reach only the goal controller; under RE0, range reaches only L0 and localisation; the PLC and the heartbeat stop act outside L1 to L3.*

### 5.3 Connectome processing

**Files, weights and signs.** The pipeline builds offline from the male-cns v1.0 Feather files [@malecns2026download] (neuprint-python [@neuprintpython2026package] for exploration), with each file's SHA-256 hash as the reference, since published neuron counts differ. Weights are *w_ij* = *g* · *s_i* · *c_ij* (synapse count, presynaptic sign, one global gain), as in the FlyWire LIF model [@shiu2024drosophila] and validated at D1; normalised input fractions are a sensitivity variant, because postsynaptic completion varies [@berg2025sexual]. Signs come from `consensusNt` (acetylcholine and monoamines excitatory, GABA and glutamate inhibitory, as in the Shiu model), with `celltypePredictedNt` for unclear neurons where it names GABA or glutamate; the rest stay excitatory, with a sensitivity run that removes their outputs.

**Order of operations, subgraph and reconstruction edges.** Threshold at 5 synapses (as in FLYNN [@wang2026flynn]; 1 and 10 as sensitivity); generate each rung on counts travelling with core edges; compute weights; rescale each neuron's excitatory and inhibitory in-strength separately to its original values. The onboard subgraph follows a task-chosen anatomical rule without edge weights, written before E2: VPNs; neurons of the PVLP, PLP, AVLP, IPS, SPS, VES, WED, GOR, EPA [verify: male-cns ROI names], AOTU, central complex, LAL and GNG; the DN pool; and VNC neurons closing DN-to-ascending loops. It must keep at least 80% [design] of the connectome's effective VPN-to-DN weight (WP1), D3 compares its open-loop I_deg with the full core's, and rungs are generated on the full core and restricted to its nodes. Truncated neurons [@berg2025sexual] and nearly closed sets, which carry the slow modes [@kopel2026preregistered], are removed in primary analyses and kept in a repeat.

### 5.4 Front end, core and time scaling

**Front end.** The flyvis optic lobe runs as published (a fixed member of the pretrained ensemble [@flyvisrepo2024], native step of 5 to 20 ms, one network per eye), mapped onto the 892 male-CNS medulla columns by nearest viewing direction, and drives the VPNs through male-CNS synapse counts. A first-week WP1 neuPrint query splits the inputs of each DN-projecting VPN type, the H3 targets and LC10a by source (flyvis types, missing optic-lobe types, core neurons). Missing intrinsic types presynaptic to VPNs, at least the lobula plate (LPi) and lobula (Li) intrinsic neurons, become graded front-end units with the flyvis median time constant and resting potential; their synaptic scale is the median fitted flyvis scale of edges from the same presynaptic type on per-offset mean male-cns counts, times the first of 1, 0.5 and 2 that passes gate (b), else the version without these units if it passes. Every edge onto a VPN (or with its synapses in optic-lobe neuropils) belongs to the fixed, hashed interface, so rungs rewire only from VPN axons onward; feedback into the optic lobe is cut, and one D1 rule sets the boundary gain g_fe with central-to-VPN feedback cut.

**Core.** VPNs and everything downstream are LIF units with the Shiu parameters [@shiu2024drosophila] at dt = 1 ms, the 1.8 ms delay and 2.2 ms refractory period rounded to 2 steps, with rate parity checked against 0.1 ms as for FlyWire on Loihi 2 [@wang2025neuromorphic]. A rate shadow with identical wiring serves R2, R3, the descriptors and the fallback core. Without gap junctions, neuromodulation or per-type physiology, and with dynamics the connectome does not pin down [@beiran2025prediction], our claims stay computational.

**Time scaling.** Robot optic flow (at most about 23 deg/s past an object 1 m abeam at the platform's design maximum of 0.4 m/s) and looms (l/|v| of hundreds of milliseconds) sit well below fly tuning. A declared factor *s* presents one second of world time as 1/*s* seconds of model time (1,000/*s* core steps per robot second; model delays last *s* times longer in robot time; qRTF is against robot time). *s* is fixed a priori in October 2026 from the registered T1 and T3 design distributions (speed cap, clearances, obstacle and agent sizes and speeds): the value in {1, 3, 10} closest, on a log scale, to the factor mapping the implied retinal angular speeds and l/|v| onto published T4/T5, LPLC2 and giant-fibre tuning optima, under a latency ceiling (*s*(L_fe + L_core) at most the stopping time at the speed cap minus the other latency terms). WP2 checks it against the twin as a dated amendment; the other values are sensitivity runs. Readout filter, label lag, command smoothing and echo-state window are defined in robot time.

### 5.5 Sensor encoders

**Virtual compound eyes.** The four fisheye images are resampled onto two eyes of 721 columns, with viewing directions from the micro-CT eye map [@zhao2025eye] and male-CNS column data [@nern2025connectomedriven; @hoeller2026organization] [verify: column correspondence]; each column is a 5-degree Gaussian [verify: kernel width] on a lattice of about 4.5 degrees [@juusola2017microsaccadic], at 60 Hz. Each column samples the camera whose boresight is nearest in angle, feathered over +/-5 degrees around each seam, and no camera is used beyond 88 degrees off its boresight, because the simulator renders the fisheye only to about 90 degrees (section 6.1) [design]. A fixed body mask per camera gives robot pixels zero weight, and a column that sees only masked pixels takes the grey value. Before the mask, the level fisheyes cover elevations of about -68 to +68 degrees of the eye's -90 to +90, so most of the dorsal field, which feeds the compass [@garner2024connectomic], is sampled; the rest stays grey. Colour is not used (R8 is blue or green; R7 and the dorsal rim are UV [@salcedo1999blue]). Pets are detectable within about 2 to 3 m and people within 3 to 5 m. docs/05 section 2 holds the sampling rules and the mask.

**Range encodings** (research variable):
- **RE0:** none; lidar and sonar feed only L0 and localisation. Primary for H1 and H3.
- **RE1:** range and range rate per sector become angular size and expansion rate at the LPLC2 and LC4 dendrites [@klapoetke2017ultraselective; @ache2019neural]; the H2 positive control, a Paper C encoding and an E10 fusion system.
- **RE2:** one pre-registered somatotopic map onto Johnston's organ afferents at the front [@kamikouchi2009neural; @yorozu2009distinct], leg bristle afferents at the sides [@elabbady2026central] and abdominal bristle afferents at the rear; head-bristle [@calleschuler2026comprehensive] and P-FN airflow [@currier2020encoding; @okubo2020neural] variants belong to Paper C. Primary for H2.
- **REr (Paper C):** random entry matched on superclass, count and distance to the DN pool, from non-looming VPN types (REr-1) or other sensory afferents (REr-2).

**Engineered entries and stimulus hygiene.** PEN, PFN and FC2 entries exist only for X4, and a tonic P1 drive only for X3 (docs/05). The input map is derived once from the original anatomy, hashed and reused for every rung, and looming and lesion tests use frame-locked stimuli, a fixed grey surround and controls matched in luminance and motion energy, which remove both failure modes reported for Ommatid.

### 5.6 Readouts, goal controller and sanity checks

**DN pool.** FAFB, FANC and MANC hold 1,315 to 1,347 DNs [@sturner2025comparative]; a WP1 query gives the male-CNS count [verify: male-CNS DN count]. Names follow [@namiki2018functional], and DN identities are shared across rungs.

- **RO-bio (fixed, R0):** omega from DNa01 and DNa02 asymmetry [@rayshubskiy2025neural], vx from P9, BPN [@bidaye2020two] and oDN1 [@sapkal2024neural], reverse from MDN [@bidaye2014neuronal; @sen2017moonwalker], stop from a drop in DN-population activity; a simplification, since command-like DNs recruit wider networks [@braun2024descending].
- **RO-lin (trained, primary):** ridge regression from filtered DN rates to e⊥ (vx and omega under HM-c) plus two detection heads, with nested, scene-blocked cross-validation. In closed loop the command is u_goal + W'x, with u_goal, identical for every controller, the obstacle-free teacher chain run online plus ĝ; if the teacher part exceeds the D3 budget, a twist-free linear law on (sin φ_c, cos φ_c, min(d_c, 2.5 m), 1), fitted to y_free, replaces it for every Paper B controller. u_goal alone is the floor controller. The trainable budget counts navigation outputs only: 2(N_DN + 1), about 2,600 parameters under HM-c.
- **RO-all (secondary):** the same regression on a hashed, superclass-stratified set of 10,000 neurons, none within two synapses of an injection site.

**N6**, as defined in docs/04 section 1.6:

> all VPN front-end currents, filtered by τ_r (plus the four-kernel variant), reduced to N_DN dimensions by one fixed, seeded random projection (as for DINOv2); the random subset is a sensitivity. ESN and NG-RC take the same full vector.

**Sanity checks.** Task-modulated DN activity must exceed registered minima, where a fly-inspired controller had zero descending output [@guan2026humanoid]; substituting the core state from another episode must change actions, or the result is encoder-driven; N6 and dI test whether the "retina" alone carries the effect [@kuklev2026survives].

### 5.7 Holonomic modes and trainability

No sidestep DN is known, and steering DNs predict sideways velocity correlated with rotation [@rayshubskiy2025neural]. **HM-c** (primary) couples vy to omega through a fitted gain, as in flies; in **HM-d**, vy is a free RO-lin output, an engineered choice that does not read hDeltaB, which encodes the estimated travel direction, not a command [@lyu2022building; @lu2022transforming]. HM-d is built only if Paper D needs it.

R0 trains one global gain and the RO-bio scales, as with the single tuned weight of [@shiu2024drosophila]; **R1** trains the readout only (primary). R2 adds per-cell-type parameters through the rate shadow [@lappalainen2024connectomeconstrained] and R3 trains all weights under the mask [@wang2026flynn]; both are descriptive, run on the task subgraph and belong to Paper D unless time allows in Paper A. R3 on T4 is X5.

### 5.8 The structure ladder

All rungs share the frozen front end and input map, the VPN and DN node identities, the readout procedure and per-neuron in-strength per sign (section 5.3), and rewire only core edges, from VPN axons onward.

| Rung | Preserves | K open / closed |
|---|---|---|
| **N5** matched random reservoir | Size, density, sign ratio, weight distribution | 99 / 20 |
| **N1** degree-preserving signed rewire | In- and out-degree per sign [@maslov2002specificity] | 99 / 49 |
| **N4** path-length-preserving rewire | N1 plus each neuron's shortest-path distance to the inputs and the DN pool [@flyconnectomenulls2026repo] | 99 / 20 |
| **N4s** side-preserving N4 | N4 plus each edge's side relation (ipsi or contra); H2 comparator | 99 / none |
| **N3c** coarse class blocks | Edges per (pre class, post class, sign, side) block, a class being a hemilineage or a neuropil plus superclass; no connectivity-based typing | 99 / 20 (49 in the type-level slot) |
| **N3t** type-pair rewire | Edges and weights per (pre type, post type, sign, ipsi or contra) block; the within-type topography step | 99 / 20 (49 in the type-level slot) |
| **N3s** topography-preserving type-pair rewire | N3t plus side, VPN-output retinotopy (swaps within VPN type, receptive-field bin, post type and side) and column or glomerulus neighbourhood | 99 / 20 (49 in the type-level slot) |
| **N9** type-averaged canonical circuit | Each (type, type, sign, side, column offset) block's connection probability, sampled pairs carrying the block-mean count (fixed seed) | 1 (equivalence test) |
| **Connectome** | male-cns v1.0 | 1 |

Also: **N2**, a weight shuffle on the true topology (99, open loop only, secondary); **N6**, no core (section 5.6); **references** outside the ladder (section 7.2), namely a tuned leaky echo state network, NG-RC [@gauthier2021next] and frozen DINOv2-small features [@oquab2023dinov2] projected to the DN-pool dimension; **N7**, FlyWire v783; **N8**, the lesions of section 5.10.

**Construction.** Our own generators are primary; graph-tool is a cross-check. N1 uses signed double-edge swaps (no self-loops or multi-edges, at least ten per edge); N4 and N4s swap within classes that keep every shortest-path distance; N3c, N3t and N3s take side from `somaSide` (`rootSide` for DNs). N3s bins each VPN neuron's receptive-field centre (the synapse-weighted mean direction of its interface synapses) per eye (6 azimuth × 3 elevation [design]), because LPLC2 and LC4 synapses onto their DN targets form gradients that read out object position [@dombrovski2023synaptic], much as LC6 targets read out looming position [@morimoto2020spatial]; columnar types swap within one column or glomerulus [verify: column annotation fields], and the changed share of VPN output edges is reported separately. A dense mean-field N9 serves only the rate shadow and the compressed deployment (one unit per type per column, also tested for equivalence). Each generator ships validators for what it preserves.

**Interpretability floor.** A swap inside a block with one neuron per side at either end changes nothing, and many DN types and their inputs form such blocks [verify: share in male-cns v1.0]. In WP1, from the graph alone, each rung reports the fraction of core edges, synapses and effective VPN-to-DN weight that change; it is confirmatory only if at least 30% of the effective VPN-to-DN weight changes. Below that it is "too close to the connectome to test", never evidence of sufficiency, and the H1 type-level slot passes to the next coarser rung; an N9 or compressed-N9 equivalence below the floor reads as lossless compression for deployment (D3), never type-level sufficiency; for H2 the floor is computed per injection set. An N3s equivalence reads "which partner a neuron has within a multi-neuron type and receptive-field bin does not matter", with the changed share beside it.

**Operating point and regime** (docs/04 section 1.3 and E1). Every instance, the connectome included, is tuned by one procedure and budget (global gain and background drive; 16 evaluations) to a priori per-superclass rate targets in the quiescent-to-low Shiu regime under the D1 stimuli, plus a floor on DN-pool responsiveness. A D1 regime check on the connectome and pilot N5, N1 and N3s instances fixes the drive (constant, Poisson or afferent-only); out-of-band instances stay in the test, a secondary H1 uses in-band instances, and a rung with more than 10% out of band is described as differing in dynamical regime, not routing. DN rates are reported, not matched; the full-matrix spectral radius is a descriptor only [@rajan2006eigenvalue; @churchland2026determinants].

**Exchangeability.** Every free parameter is shared interface derived once from the original anatomy or set by one procedure and budget for every instance, connectome included (docs/04 section 1.3; *s* and g_fe as in section 5.4; scale factors per instance or once on pooled N1 and N3s pilot instances). Readout features, filters and encoder gains are fixed a priori; a D2 pilot objective counts the connectome as one instance or leaves it out; extra connectome seeds serve only the reliability estimate.

**Echo state and descriptors.** An input-dependent echo-state check [@manjunath2013echo] runs under every T4 condition (z-scored DN rates from two replay states must converge within 1 s of robot time [design], or the condition is flagged degenerate). Descriptors per instance are memory and information-processing capacity [@dambre2012information], kernel and generalisation rank [@legenstein2007edge], participation ratio, a conditional Lyapunov exponent, path-length profiles and the Laplacian spectral gap [@pex2026stability].

### 5.9 The D1 circuit-validation gate

The gate runs on the model actually used, at its matched operating point, with criteria registered before any task data exist: (a) T4/T5 direction selectivity against the flyvis reference; (b) LPLC2 and LC4 loom selectivity against receding, translating and dimming controls, with and without the LPi and Li units over their scale grid (the first passing version is registered); (c) giant-fibre (DNp01) and MDN responses to looms; (d) DNa01/DNa02 asymmetry under rotating panoramas, with an H3 sub-check that it falls by at least 50% when the LPTC set is silenced [design], beside that set's chemical effective weight onto DNa01 and DNa02; (e) an EPG bump that forms, persists and rotates under PEN drive, for X4 only. Gates (a) to (d) also run on FlyWire (section 7.4). Engine checks accompany it: the Shiu replication on FlyWire v783, two Shiu predictions ported through `flywireType`, dt parity and throughput. If (b) to (d) fail, scale factors are fitted on D1 stimuli, never on task data, under the exchangeability rule. The D1 note also records the regime check and the latency per candidate *s*.

### 5.10 Lesions (Paper C)

H3 silences the loom and LPTC sets under RE0, so looming reaches the loom set only through the cameras; silencing clamps neurons at rest. The primary random lesions (99 per set) are whole VPN types outside both targeted sets, matched on neuron count (within 10%), out-strength and distance class to the DN pool; neuron-level draws are secondary, the DN pool and injection sites are never drawn, and engineered entry neurons are excluded only from the X3 and X4 draws. The untrained LPLC2/LC4 alarm reads the lesioned neurons, so it is an E10 system only. Secondary analyses are per-type sets, a giant-fibre-alone lesion and an RE1 version labelled "loom set plus range-channel removal". If gate (b) fails in both front-end versions at every grid scale, H3 is dropped before its registration.

---

## 6. Simulation

### 6.1 Digital twin, scenes and teacher

The twin loads the base URDF (`sim/assets/base/base.urdf`, rev 0.4), without the swerve modules' internal gear-train mimic joints, which PhysX refuses. The swerve base (four steering and four drive joints under the real base's inverse kinematics) is identified from step, turn-in-place and module-reversal responses [verify: platform command path]; the base cameras are generic RTX cameras with the measured fisheye intrinsics, without Stereolabs' ZED extension. One simulator version serves every condition, settled in the first week of the WP0 simulator spike: Isaac Sim 6.0.1 is preferred if Isaac Lab 3.0 runs on it [verify: Isaac Lab 3.0 on Isaac Sim 6.0.1], because earlier sensor findings and fixes then hold as measured; otherwise Isaac Sim 6.1 with Isaac Lab 3.0 GA if available by November 2026 [verify: Isaac Lab 3.0 GA]; the fallback is Isaac Sim 5.1 with Isaac Lab 2.3.x and ray-cast sonar [@nvidia2026isaacsim]. Lidar and sonar use ray casting or RTX sensors (Isaac Sim 6.0 ships a nanoScan3 RTX profile); glass passes lidar and reflects sonar [verify: pedestrian ray casting]. On 6.0.1 the fisheye renders only to about 90 degrees off the boresight, which the 88-degree limit of section 5.5 absorbs, and further lidar and render problems; the WP0 simulator spike re-checks them on the pinned release (docs/02 section 4, docs/06 section 3.2).

Scenes are parametric offices, laboratories, corridors and home-like rooms with clutter, doors and glass, with disjoint training and evaluation layouts. For T1 a frozen global planner (Nav2 SmacPlanner2D) on the floor plan gives every controller a carrot 2.5 m ahead each sync period, from ground-truth pose in simulation and AMCL on the robot. Walking humans come from NavIsaacLab [@xia2026navisaaclab], with social-navigation evaluation following [@francis2025principles]; realistic pet assets (quote needed) serve E10 only.

**Teacher.** A privileged sampling-based model-predictive planner in PyTorch acts in the student's action space (vy = kappa omega for HM-c; holonomic only for HM-d), sees local occupancy and agent states within 5 m plus the carrot, and keeps a chosen passing side until the obstacle is abeam. Both open-loop arms label H1 and H2 from occupancy in the lidar scan plane at 0.197 m (simulated or measured), and real H1 and H2 scenes contain only obstacles that cross that plane, no glass. y_free is the same teacher as a counterfactual chain without clutter and agents (section 4.2). The teacher passes a registered quality bar in the nominal twin (for example success at least 95%, zero collisions [design]) before it is frozen; the same code labels real replay, and Nav2 never labels.

### 6.2 Data, randomisation, fidelity and timing

Open-loop sets are teacher-driven rollouts on registered seeds, half with action noise under clean labels [@laskey2017dart], replayed identically to every instance (common random numbers); DAgger rollouts [@ross2011reduction] fit only closed-loop readouts, as in privileged teacher-student imitation [@chen2020learning]. Offline command prediction can correlate poorly with closed-loop driving [@codevilla2018offline], hence the proxy-validity check (section 7.4). Every instance uses one label lag, the median E1 input-to-DN latency pooled over the connectome and the D1 regime-check instances, in robot time and outside the cross-validation that reports I; a 0 to 200 ms grid is a sensitivity analysis.

Replicator randomises textures, lighting (mains flicker included), exposure, noise, latency, frame loss of up to 200 ms, friction, slip, steering-rate limits, IMU bias and pedestrians; every learner gets dropout augmentation from a declared set of seen patterns, kept apart from the held-out perturbations of H1. A registered **twin fidelity gate** compares real and simulated statistics per sensor (docs/04 section 1.10), and a failing sensor or condition is tested on real replay only. Simulation runs in lock-step (20 ms control period, 50 ms if the Orin cannot hold qRTF at most 1) with the measured latency injected, a fixed speed cap and no range-based governor; L0 is a logger that ends the episode as a failure, never a brake.

---

## 7. Tasks, baselines, metrics and statistics

### 7.1 Tasks and experiments

- **T1:** waypoint-conditioned local navigation among walking people, with a shared carrot 2.5 m ahead.
- **T2 (Paper D):** compass and homing (X4), conditional on D1 gate (e).
- **T3 (Paper C):** moving-agent detection and response (humans, pet proxy, dogs): slowing, stopping or backing on approach; orienting to or following a target.
- **T4:** the degradation battery, with seen dropout patterns kept apart from held-out perturbations (unseen camera-loss patterns, out-of-distribution lighting and texture). Loss of all cameras serves the H2 range-only set and leak check (a); lidar off, sonar only and glass serve E6-C and act on L1 only.

Paper A runs **E1** (engine, D1 gate), **E2** (ladder, floor, descriptors), **E3** and **E4** (H1 on simulated and real replay, FlyWire, benchmark), **E6-A** (H2) and **E7-lite**; Paper B the **E7** 2 x 2 (H4) and **E8** (H5); Paper C **E5** (H3), **E6-C** (range encodings) and **E10** (agent detection, with the dog session); Paper D **E9** (X4), **E11** (X2, X3) and **E12** (SpiNNaker2).

### 7.2 Baselines

- **Nav2** [@macenski2020marathon; @macenski2023desks]: MPPI with an omnidirectional motion model on the shared carrot path, obstacle layers from both scanners and the sonars, the common speed cap, an equal tuning budget and a released configuration; every comparison states that Nav2 is omnidirectional, unlike HM-c, and keeps lidar in every condition.
- **Learned policies:** IL-GRU (RO-lin's teacher, DAgger schedule and data) and PPO-GRU [@schulman2017proximal], at matched trainable parameters (about 2,600) and at about one million, observing column contrast, twist, carrot and, where configured, range sectors, plus a variant fed the flyvis outputs pooled into the same sectors; IL-N6 (section 4.2); in Paper B, IL-N5. Every learned policy is a residual on the same u_goal. ViNT or NoMaD [@shah2023vint; @sridhar2024nomad] is an optional Paper B reference only, as the cameras are monocular and the task gives waypoints, not image goals [verify: availability for our camera set-up].
- **References:** a tuned leaky echo state network as large as the DN pool [@jaeger2001echo; @lukosevicius2009reservoir] on the full N6 vector, NG-RC [@gauthier2021next] on its 64 leading principal components, and frozen DINOv2-small features on the eye lattice; a Braitenberg vehicle and optic-flow balance with a loom trigger [@serres2017optic; @zhao2023fly].
- **Detection (Paper C):** the Ultralytics nano detector pinned at Paper C registration (YOLO11n today [@ultralytics2024yolo11]) [verify: current Ultralytics nano model] in TensorRT on rectified perspective crops of the full-resolution fisheye frames [design], with a multi-object tracker and box-expansion time-to-contact τ = h / (dh/dt) under the common trigger rule; DR-SPAAM on lidar [@jia2020drspaam], checked on JRDB [@martinmartin2023jrdb] and FROG [@amodeo2025frog]; late fusion; a time-to-contact threshold on the RE1 tracker's objects; a single-type LPLC2 model on the panorama [@zhao2023fly].

### 7.3 Metrics

**Navigation:** success, SPL, progress-weighted success, collisions per km (contacts only), minimum human clearance, protective stops (each a failure), time to goal, jerk. **Detection:** time-to-contact at response onset against stopping time plus latency, frame-to-alarm latency, recall in 1, 3, 5 and 10 m bins, false alarms per hour. **Inference cost**, a column in every results table: synaptic operations (spikes plus graded front-end updates [@yik2025neurobench]) or multiply-accumulates, qRTF, latency and measured energy per control step. **Diagnostics:** rates, gain, DN activity, state substitution, echo-state convergence and the section 5.8 descriptors.

### 7.4 Statistics and inference

**Rank test and multiplicity.** The connectome and each rung draw are one instance each, with equal seed counts. The one-sided p is (1 + number of rung instances scoring at least the connectome) / (n + 1), at least 0.01 at n = 99; ties count against the connectome, except in H2, which uses mid-ranks. Holm applies within each hypothesis family; requiring both open-loop arms is an intersection-union rule that needs no further correction. Equivalence intervals are bootstrapped over test scene blocks and instances.

**Reliability, not more instances.** At K ≥ 99 the rank p approaches the tail probability of z, so more instances cannot rescue a small z. At D2 we estimate the test-retest reliability of the paired connectome-minus-instance difference under common random numbers and lengthen test replay until its noise SD is below 25% of max(rung null SD, Δ), up to three times the planned replay; classes 1 to 4 take precedence over the cap, so a rung is "unresolved" only if none of them can be assigned at the cap. The same rule on the pilot closed-loop subset sets the closed-loop episode count, or the power column is recomputed with the measured noise.

**Pilot and robot.** The D2 pilot uses its own scenes and null seeds (the connectome and 19 instances each of N5, N1 and N3s, plus the type-level rung if it differs) and one real pilot session on separate courses; every design decision rests on rung-pilot quantities. It registers Δ, Δ_2, replay lengths and the closed-loop episode count; the minimum target variance (Var(e⊥) at least 20% of command variance within 1.5 m of an obstacle) and a teacher noise ceiling (e across two MPPI seeds); the leak checks, the handicap calibration and the real split-half reliability of paired differences; the H2 entry decision and the closed-loop floor on the median pilot N1 and type-level instances (closed loop becomes estimation if they do not beat u_goal alone at the chosen *s* and the next lower one); and forecasts over a registered prior on z (0 to 3), from pilot null spreads and paired noise, of each outcome class and of dI_N6 ≤ Δ. If an unresolved result is forecast as more likely than not, conditions, scenes or replay length are revised before lodging, never Δ. A remaining connectome-dependent choice is declared in Stage 1 with a sensitivity run in which a random pilot instance plays the connectome. Label-only checks (target variance; the R² of e on goal features, a reported descriptor) run on all real recordings before Stage 1. Given FlyGM [@jin2026wholebrain], we plan for equivalence as a real outcome; on the robot each rung is the instance closest to its simulation median, fixed before any trial.

**Proxy validity.** Closed loop tests a readout that is not refit on degraded states, so it is paired with the no-refit open-loop statistic, which measures the same construct: their Spearman correlation over N1 and type-level instances, after centring each rung and disattenuating by both reliabilities, must reach 0.5, or claims are scoped to DN-pool information. "Navigation" stays in the Paper A title only if this check passes and the closed-loop criterion holds; otherwise it becomes "obstacle-avoidance commands".

**Replication and robustness.** Replication means another animal: FlyWire v783, open loop on the same replay sets, with its own N1 and type-level rungs at K = 99 and its own N5 on simulated replay only (so it has its own Δ and axis), a brain-only male-CNS core for comparison and the docs/05 section 1.4 mapping (per-type majority signs from per-neuron predictions [@eckstein2024neurotransmitter]; VPN typing and columns from @matsliah2024neuronal [verify: left optic lobe coverage]; a mirrored right-eye map only where no left-eye assignment exists). It replicates if FlyWire passes its own gates (a) to (d) and reaches the same class against the same rungs; only then may a skeleton say "[and on FlyWire]". The edge-cleaned graph, the task subgraph and a mirrored input map are robustness analyses on the same reconstruction.

**Registered secondary analyses** (docs/04 E3): (1) the no-refit comparison with IL-GRU and IL-N6; (2) the uncorrected I, without I_ego; (3) H1 on in-band instances and without fitted scale factors; (4) five draws of per-type multipliers on LIF threshold and membrane time constant, and two sign variants (monoaminergic outputs removed; glutamate excitatory), at K = 39; (5) a core without the VNC; (6) a regression of the H1 statistic on path and reservoir descriptors; (7) an operating-point grid, a fixed regularisation value and readouts fitted on simulated and scored on real replay. Section 14 requires (4) to (6); the rest can be descoped.

---

## 8. Real-robot protocol and sim-to-real

### 8.1 Bring-up and safety

WP5 covers the research computer, time synchronisation, calibration and swerve identification. The research stack runs in containers on the dedicated Orin [verify: ROS 2 distribution by test], and a narrow link (UDP or zenoh) carries column values, range sectors and odometry in and three velocities out, with no wired tether while moving. A week-one check confirms that both scanners deliver measurement data [verify: data output on the fitted scanner variant].

L0 is never overridden: scanners and PLC keep their protective fields in every condition, and nothing in L1 to L3 writes to the PLC. The drive controller (or the PLC), not the research computer, zeroes motion without a valid heartbeat within 100 ms [verify: heartbeat support on the platform]. Every controller runs under a fixed speed cap, never a range-based governor, and a protective stop ends the trial as a failure. Each trial type has a documented safety configuration (fields covering every travel direction, speed cap, operator, emergency stop), reviewed with the platform's safety responsible [verify: who] and logged by checksum. An operator holds a wireless emergency stop in every session; dog sessions keep the robot stationary or at most 0.2 m/s [design], because L0 is not certified to detect animals.

### 8.2 Real replay dataset and benchmark

Phase 1 recordings (section 13) cover registered courses in at least two empty building zones, nominal and with physical degradations (covered cameras, lighting changes), plus glass panels and pet-carrier approaches for Paper C. The frozen teacher itself drives the H1 and H2 courses with the simulated DART noise (lidar-plane occupancy and the carrot suffice without agents), with at least 20 independent scene blocks per condition, each H1 course re-driven without its movable clutter for I_ego (section 4.2), and a designated pilot session on separate courses serves only D2. Paper A states that the real arm scores static obstacles only. The **real replay benchmark** (C3), released with the Paper A preprint, adds downsampled raw frames (for example 240 x 150 per camera; phase 1 has no people by design, and bystander frames are deleted) to the column samples, range sectors, odometry, teacher labels, degradation splits, ladder generators and scorer. It targets at least 3 h and states its final size and the calibration it ships; if the platform owner clears it, the per-camera pixel-to-column sampling matrix W is the public substitute for extrinsics. Frames wait for the same clearance (section 11).

### 8.3 Ground truth, trials and campaigns

Robot pose comes from AMCL ("lidar off" acts on the controller only); people, the pet carrier and dogs are tracked by an external, calibrated lidar or ceiling camera with an automatic tracker, verified manually on a subset; the robot's bumper switches log contacts beside the tracker [verify: switch states readable by the research computer]. Trials use fixed courses in counterbalanced blocks with paired analysis, and actors walk scripted crossing, head-on and overtaking paths. The robot-hour ledger is in docs/04 section 3.

| Campaign | Controllers and conditions | Paper |
|---|---|---|
| E7-lite | Connectome (R1, RO-lin, RE0, HM-c), median type-level-rung instance, N6, Nav2; T1 in static clutter (actors a declared variant), one environment, 15 trials each | A |
| E7 (H4) | Frozen core and matched GRU, each trained by DAgger and by PPO, IL-N5, IL-N6, standard-size GRU, Nav2; T1, two environments; three seeds per arm, 10 courses x 1 repetition per seed | B |
| E8 (H5) | Deployed controller onboard for at least 30 minutes | B |
| E10 | Fly-pathway readouts under RE0, RE1 fusion systems and detection baselines on T3, with actors, the pet carrier and a consented dog session | C |

E7-lite runs in static clutter as primary, with actors as a declared variant. The pet carrier (a programmable wheeled base with a pet-sized shell) is E10's repeatable condition; because a proxy biases class comparisons against appearance-based detectors, the dog session (ethics phase 3) backs "pets" in Paper C's title [verify: animal-ethics requirement].

### 8.4 Sim-to-real procedure and latency budget

For H4, readouts and policies transfer without real-world retraining (a refit on real replay is a labelled secondary), and twin scores come from the nominal twin with the speed cap, the L0 logger and each controller's measured latency. The latency budget (rows in docs/05 section 1.3, from camera exposure to swerve steering, with core delays multiplied by *s*) is measured on a bench in WP1 (one ZED X One S fisheye on the Orin, an LED in view, a logic analyser on the command output) and on the robot in WP5; simulation injects the measured distribution, and the end-to-end target is set in WP1, before the Paper B registration.

---

## 9. Compute plan

**Workstation.** The RTX PRO 6000 runs the simulator, the front end and the core. The primary engine is an event-driven sparse (CSR) PyTorch kernel with CUDA graphs; GeNN 5.4 [@gennteam2026release; @knight2018gpus], fastest in an unreviewed FlyWire benchmark [@eon2026flybrainrepo], is the cross-check, and Brian2 at dt = 0.1 ms the replication reference. One core instance needs at most about 154 MB. An October microbenchmark replaces the planning estimates in the docs/04 section 3 ledgers.

**Onboard Orin.** The Orin offers 64 GB and 204.8 GB/s at 15 to 60 W [@nvidia2026jetsonorin]. At 5 Hz about 0.5% of core neurons spike per 1 ms step, so even the full edge set is read at under 1 GB/s (our estimate), and time scaling divides steps per robot second by *s*; kernel-launch latency (at least 2.5 µs [@senk2025constructive]) is the binding risk, addressed by CUDA graphs [verify: GeNN on Orin, measured in E1]. D3 chooses between the task subgraph, a smaller subgraph, compressed N9, a Jetson AGX Thor (273 GB/s, 128 GB) and a tethered workstation. Every controller and detector is measured on the same Orin, power mode and external meter (quote needed), in joules per step or detection.

**Neuromorphic stretch (E12, Paper D).** A SpiNNaker2 chip handles more than 150,000 neurons and 1.8 × 10^9 synaptic events per second at a 1 ms step [@scholze2026spinnaker2chip; @gonzalez2024spinnaker2], but no connectome-scale run or academic access route is published, so E12 needs a written mapping commitment from SpiNNcloud or TU Dresden (go or no-go at D3). Loihi 2, which ran the FlyWire brain faster than real time [@wang2025neuromorphic], is out of scope: its Lava repositories were archived in May 2026 [@lavanc2026archived], and access carries an IP licence and pre-publication review.

---

## 10. Work packages and timeline

**Capacity assumptions.** The PI's research time is not recorded; we plan with about two days per week [verify: PI time allocation], reduced in January and June (UGent exam periods) and in teaching semesters. A PI-day ledger in docs/04 section 3, with the authority of the compute and robot-hour ledgers, sets the dates; the months below are planning values. A trial-day helper joins every session with actors, robot windows are booked with the platform owner in WP0, and each work package ends in a tagged repository state and a results note.

| WP | Months | Content | Decision |
|---|---|---|---|
| **WP0** setup | Oct 2026 | Repository, hashes, pins (the base URDF), OSF draft, ethics and DPIA requests, research Orin, robot windows, read-only platform check starting from the base URDF, one image per base camera on the robot for the body mask, simulator spike, safety review, clearance request, SpiNNaker2 inquiry | ROS 2 distribution |
| **WP1** engine | Oct-Nov 2026 | E1, first-week coverage query, *s* fixed (October), N5, N1 and N3s generators, floor shares (N3t and N3c from the block-swap code) and subgraph share, microbenchmarks, bench latency (by mid-December), circuit and regime checks | **D1** end Nov 2026 |
| **WP2** minimal twin | Dec 2026-Jan 2027 | Twin from the base URDF (swerve base, fisheyes with the body mask, lidar), humans, scenes, teacher and y_free, randomisation, fidelity gate, twin check of *s* (dated amendment); sonar and pets later | |
| **WP3** front end and ladder | Nov 2026-early Feb 2027 | E2 with the remaining rungs (validated N3t and N3c instances), eye sampler, LPi and Li units, input map, encoders, readouts, goal controller, HM-c | |
| **WP4** Paper A simulation | Feb-May 2027 | D2 pilot and its checks, OSF Stage 1 (by mid-March), E3 (mid-March to April), E6-A (April to May) | **D2** end Feb 2027 |
| **WP5** Paper A robot | Nov 2026-May 2027 | Sensor bring-up (November to December), teacher-driven phase 1 recordings and pilot session (from February), E4 (April to May), E7-lite (May) | |
| Paper A writing | Jun-Jul 2027 | June at exam-period capacity; submission at the end of July 2027, when RA-L has no deadline | |
| **WP6** Papers B and C | From Jun 2027 | Paper B: E7 2 x 2, E8, X1; Paper C: E5, E6-C, E10 with the dog session; Paper B to RA-L at the end of November 2027, Paper C at the end of April 2028 | **D3** May 2027 |
| **WP7** Paper D, optional | 2027-2028 | Reservoir atlas, E9, E11, E12 with a partner, skin, HM-d if needed | |

- **D1 (end November 2026):** go if the engine checks (section 5.9; workstation qRTF at most 0.1 for the full core), the regime check and gates (b) to (d) pass, after scale factors if needed. If the engine fails, the rate shadow becomes the core; if gate (b) fails in both front-end versions at every grid scale, H3 is dropped, and a failed gate (d) sub-check sends H3 to its section 4.2 fallback; gate (e) decides whether X4 uses the core's compass or a declared integrator.
- **D2 (end February 2027):** the section 7.4 registrations. Whatever the pilot shows, Paper A proceeds as the ladder paper with its registered outcome classes and no pre-committed venue downgrade, for the primary configuration only (R1, RO-lin, RE0, HM-c), with no rescue by other configurations.
- **D3 (May 2027):** onboard route for Paper B (section 9), after the subgraph check of section 5.3, and the E12 go or no-go.

**Dated triggers.** D1 not passed by 15 December 2026: the D1 fallbacks apply and descoping starts. No teacher-labelled twin replay by 31 January 2027: D2 moves to mid-March and the PI-day ledger re-dates the later work. OSF Stage 1 not lodged by 31 March 2027: the first three descoping steps apply.

**Descoping order** (docs/04 section 1.11; protects H1 on simulated and real replay): the reservoir-atlas extras and the robustness analyses that section 14 does not require; N2; X5, if it runs in Paper A; closed-loop K = 49 (then K = 20 with the same criterion); the H2 real-replay arm (H2 then rests on simulated replay, and the paper says so); E7-lite.

---

## 11. Publication strategy

**Paper A** (submission at the end of July 2027, venue by the rule below, arXiv preprint at submission): "Testing a frozen male Drosophila connectome against matched null networks for robot navigation under sensor loss" (working title; "navigation" is conditional, section 7.4). Content: E3 and E4 (H1 with the FlyWire replication), E6-A (H2), E7-lite as a demonstration and variance source for Paper B, and the benchmark; E1 and E2 go to the supplement, X5 only if time allows. The no-refit comparison with IL-GRU and IL-N6 is the comparison with FLYNN. FLYNN's blind condition has no counterpart here, because its target cue enters the network; T4.4 under RE1 or RE2 is the nearest analogue and is compared qualitatively. IROS 2027 (deadline about 1 March 2027 [verify: IROS 2027 deadline]) is not realistic.

**Abstract skeletons**, written now so that D2 changes the framing, not the venue, follow the per-rung vector: above both rungs gives the confirmed sentence, above N1 alone the rung-wise one, otherwise each rung gets its class sentence, N1 first. [type-level rung] is the finest type-level rung above the floor; [streams] reads "in simulated replay and in real replay, with camera loss applied to recorded streams in static clutter". Each skeleton places the rungs on the N5-to-N6 axis and ends with the registered robotics sentence: "Without refit, under held-out camera loss in closed-loop simulation, pSPL drops by [a] for the connectome, [b] for the front end alone, [c] for a trained GRU and [d] for [best reference substrate]; Nav2, which keeps its lidar, drops by [e]."
- *Confirmed:* "Under camera loss and shifted lighting, the descending-neuron pool of a frozen male-CNS core retains more information about obstacle-attributable commands after refit than degree-preserving and [type-level rung] nulls [streams]; the difference points the same way in closed loop [and on FlyWire], and the ladder closes [G]% of the gap to a matched random reservoir by [rung]." If dI does not exceed Δ, "retains more" becomes "loses less of the front end's information".
- *Rung-wise:* "The frozen male-CNS core exceeds degree-level structure, not type-level: its descending-neuron pool retains more information about obstacle-attributable commands than degree-preserving nulls, while [type-level rung] nulls [class clause] [streams]."
- *Significant, below the SESOI:* "The connectome exceeds [rung] by less than the pre-registered SESOI [streams]."
- *Equivalent:* "Exact male-CNS wiring retains no more information about obstacle-attributable commands under camera loss and shifted lighting than [rung], which matches it within the pre-registered SESOI [streams] [and on FlyWire][; a type-averaged canonical circuit matches it at [ratio] of the inference cost][, as a lossless compression for deployment]."
- *Inferior:* "Exact male-CNS wiring retains less information about obstacle-attributable commands under camera loss and shifted lighting than [rung] [streams]; the path-length-preserving N4 [removes | does not remove] the gap, so added sensory-to-DN shortcuts [explain | do not explain] it."
- *Unresolved:* "The connectome lies at the [P]th percentile of N1 and [type-level rung] and at [position] on the axis from a matched random reservoir to the front end alone, beside rung medians at [positions]; effects beyond the SESOI in either direction cannot be excluded."
- *Proxy failure* (on top of any branch): claims are scoped to DN-pool information, and "navigation" leaves the title.

The closing internal review judged that under the most likely outcome branch (a null or unresolved ladder with the core losing to frozen DINOv2 features and IL-GRU in closed loop) an RA-L reviewer would probably ask for major revision or reject, and that such a result fits Bioinspiration and Biomimetics or Neural Networks better. The venue for Paper A is therefore chosen once the Paper A results are in, from the registered outcome class and the robotics sentence: RA-L when a class-1 result or a robotics result holds, otherwise one of those journals, with the same registered analysis. The rule concerns the venue after results, not the design; the D2 no-pivot rule stands.

**Paper B** (RA-L at the end of November 2027, per the PI-day ledger): "Sim-to-real transfer and onboard execution of a frozen connectome controller on a holonomic robot" (working title): H4 and H5, with X1 as its only exploratory analysis; the title follows H4's three-level attribution and reads "connectome-derived" if D3 deploys N9 or a subgraph.

**Paper C** (RA-L at the end of April 2028, per the PI-day ledger): "Looming pathways as an early-warning channel for people and pets" (working title): H3 (E5), the range-encoding study (E6-C) and E10 with the dog session, which backs "pets", while the pet proxy stays the repeatable condition. Registered criterion: the RE0 fly pathway (one primary system, named in the registration) is non-inferior to a single-type LPLC2 model (system 7 of docs/04 E10) and gives a longer lead time than the tracked camera detector in the 1 to 3 m bin at matched false alarms, on actor approaches only; proxy approaches are reported for the fly pathways, system 0 and system 7. If the single-type model matches it, the paper says "a single-type looming model suffices".

**Paper D and optional work:** the reservoir atlas (PLOS Computational Biology or Nature Communications), E9 (X4), E11 (X2, X3), E12 (only with a partner who does the mapping) and the skin as a separate robotics paper.

**Openness and disclosure.** The working history stays private; the public repository is a clean export with a fresh history, and its documents carry only the navigating base's figures. At the Paper A preprint the OSF registration becomes public and we release the pipeline, ladder generators, hashed input maps, derived connectome files (CC-BY 4.0), trained readouts, the benchmark and notebooks. The platform has third-party IP interests: the export carries only the navigating base and its sensors, as the base URDF (`sim/assets/base/base.urdf`, primitive geometry, no meshes), and no export or paper shows its photos, videos, benchmark frames or calibration before the platform owner's clearance [verify: clearance route; licence compatibility]. Paper-facing text names the robot [ROBOT NAME].

**Scoop response.** The two watch-hit rows of section 12 apply.

---

## 12. Risks and mitigations

| Risk | Likelihood / impact | Mitigation (trigger) |
|---|---|---|
| H1 unresolved, or rungs match or beat the connectome | High / Medium | Outcome classes, axis and robotics sentence in every branch (sections 4.2, 11); redesign if the forecast favours an unresolved result (D2) |
| Type-level rungs barely change the input-to-DN paths | Medium / Medium | Interpretability floor and type-level slot (WP1) |
| Goal, twist or self-motion information reaches the DN pool | Medium / High | No goal or twist entry into the core; the ego-corrected statistic; leak checks (D2) |
| Structure ladder on a connectome without a robot appears | Medium / High | Before E3, lift the OSF embargo and post the design with the E2 validators; after E3, an E1 to E3 preprint within four weeks (watch hit) |
| Physical-robot connectome navigation with sensor dropout, or a matched null ladder on a robot, appears | High / Medium | Position Paper A as the controlled ladder test, led by N3s, N9, real replay, the benchmark and FlyWire (watch hit) |
| Circuit or regime gate fails | Medium / High | Scale grid and scale factors, drive fallbacks, H3 fallbacks, X4 integrator (D1) |
| Readout ignores the core, or the core adds nothing to the front end; artefacts | Medium / High | Sanity checks, N6, IL-N6 and the dI wording rule, hygiene controls, edge sensitivity (checks fail) |
| Time scaling adds closed-loop lag; the 0.4 m/s cap slows the scenes and raises *s* | Medium / Medium | Latency ceiling in the *s* rule; closed-loop floor at two values of *s* (D1, D2) |
| The base shell's camera windows hide a large share of each fisheye's field (renders estimate 22% to 73%, possibly an overestimate) | Medium / High | One image per base camera measures the unobstructed field; fixed body mask on real and simulated frames, covered columns re-derived before the input map is built, covered-column count reported (WP0) |
| Parallax at the seams: the fisheyes sit 0.28 to 0.33 m from the eye origin, so near objects on the four diagonals partly fall outside both neighbouring cameras' columns (about 0.43/d rad, roughly 25 degrees at 1 m) | Medium / Medium | WP3 logs the seam wedge and displacement against distance in the twin; the seam rule (feather width, or stitching at a fixed depth [design]) is settled before the input map is frozen (docs/05 section 2.6) |
| Schedule for one PI with teaching | High / High | PI-day ledger, Paper A cut to H1, H2 and the benchmark, dated triggers, descoping, Claude Code, optional students (a WP two weeks late) |
| Ethics phase 2 delay; robot access | Medium / Medium | Phase 1 needs no people; E7-lite in static clutter; windows booked in WP0 (no approval by end of April 2027) |
| Onboard real time fails, or the subgraph loses obstacle routes | Medium / Medium | Subgraph weight minimum; smaller subgraph, compressed N9, Thor, tether (WP1, D3) |
| Platform disclosure | Low / High | Repository and history private; releases are clean exports without platform figures or assets; clearance before any paper or benchmark release, frames and calibration included (preprint) |
| Twin fidelity; version churn and licences | Medium / Medium | Real replay for failing conditions; containers, pinned versions, hashes; Ultralytics models never vendored (fidelity gate) |
| Overclaiming | Medium / Medium | Section 14 wording rules tied to registered analyses |

---

## 13. Ethics, safety, data protection and licences

**Phased ethics.** Phase 1 covers recordings in empty building zones under a bystander procedure (signage, a pause when a non-participant enters, deletion of incidental footage), phase 2 consenting lab-member actors (Papers B and C), phase 3 the dog session (Paper C). In WP0 we ask the Commissie Ethiek en Datamanagement of the UGent Faculty of Engineering and Architecture whether it reviews robot trials with bystanders and animals [verify: committee scope for HRI trials]; phase 2 is filed in October 2026, phase 3 with an animal-ethics opinion or exemption before any dog session.

**Data protection and consent.** The DPIA covers phases 2 and 3 [verify: UGent DPIA procedure], with the GDPR legal basis confirmed by the UGent data protection officer: signposted trial areas, consenting actors only, project-only storage, face blurring before any sharing and a fixed retention period. Actors give written informed consent and are recruited outside the PI's line of supervision unless the committee accepts the procedure for staff; pet owners consent for their animal and their own image, stay with it and can stop at any time.

**Safety and licences.** The safety configuration changes only through the per-trial-type configurations of section 8.1; the platform's own safety case [verify: applicable standard] is outside this research. [docs/02](02-materials.md) keeps the licence list: the connectome releases are CC-BY, the eye-map repository GPL-3.0; JRDB (CC BY-NC-SA 3.0) is never redistributed; Ultralytics models (AGPL-3.0) stay an optional, never vendored dependency; model checkpoints are checked before use [verify: model licences]; the NVIDIA Omniverse licence is read and accepted for UGent before any headless simulator campaign.

---

## 14. Scope and non-claims

**We will not claim:**
- biological fidelity (predicted transmitter signs, no gap junctions, no neuromodulation, uncalibrated physiology): our claims concern a connectome-constrained dynamical substrate;
- that the fly's behaviour is reproduced, that an insect nervous system controls the robot, or that the whole substrate is untrained (the front end has 734 fitted parameters, and fitted scale factors would make the core partly tuned);
- that H1 shows robustness: it shows information available to a refit readout, and FLYNN's claim of tolerance without further training is tested only by the no-refit comparison with IL-GRU and IL-N6;
- that exact wiring helps, unless H1 is confirmed, the sanity checks pass, FlyWire replicates, and z keeps its sign in at least four of five parameter draws and both sign variants (otherwise the result is conditional on the parameter set); a rung-wise result is worded by rung, never as H1 confirmed in part;
- that the core "carries" or "retains more" information unless dI against N6 exceeds Δ (otherwise: "the core transmits front-end information with rung-dependent loss");
- that a level of structure suffices when its rung falls below the interpretability floor ("too close to the connectome to test"), that an N9 equivalence below the floor shows type-level sufficiency (it shows lossless compression for deployment), or that a rung with more than 10% out-of-band instances differs in routing rather than in dynamical regime;
- recurrent reservoir dynamics as the mechanism unless the connectome's residual in the path-descriptor regression is positive (otherwise: feedforward input-to-DN routing), or "whole-CNS" unless the core without the VNC loses performance (otherwise: "the eye-to-neck pathway of the male CNS");
- "fusion" unless superadditivity F > 0 against the rungs (H2 is "a shared obstacle code across modalities"), practical robustness except relative to the dropout-augmented learned baselines, or real-arm results beyond static obstacles;
- that a lesioned pathway is "wiring-specific" unless the connectome's lesion z ranks above those of the N1 and N3s instances (otherwise: "necessity of these pathways in the connectome-driven controller");
- "connectome" for Paper B's transfer result unless the core's drop beats both IL-N5's and IL-N6's, or "frozen reservoir" unless it beats IL-N6's (otherwise "the frozen flyvis front end"; "connectome-derived" when N9 or a subgraph is deployed), or "connectome" for C5 unless the median-N5 detection heads are the comparator;
- unconventional computing for Papers A to C, parity of compute with the baselines (only trainable parameters are matched), or a low-compute detection channel: C5 is an early-warning channel with measured latency, recall and false alarms, reported against the tracked camera detector without an energy criterion;
- that flies recognise people or pets (we say motion- and looming-based agent detection), energy efficiency without externally measured power, priority beyond section 3.4, or any role of the controller in the robot's safety function.

**Out of scope:** fitting to neural recordings; plasticity beyond the compass binding in X4; leg control through the VNC; SLAM and global mapping; a human-versus-pet classifier inside the connectome; custom hardware for the whole CNS; certification or commercial deployment of the platform.
