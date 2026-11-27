# flybrain_navigation

Status: Plan v0.4.1, 2026-09-29: v0.4 (revised after three internal review rounds; design frozen for PI
revision) with the platform update for the base (rev 0.4).
The repository holds the research plan and, from 2026-10-07 (sprint 1, simulation, branch sprint-1-sim), the
`flybrain` package scaffold: uv project (`uv sync --extra dev --extra reference`), run cards logged to MLflow,
CPU CI and the disclosure guard (`scripts/check_disclosure.py`).

## Project

We test whether a connectome's structure is a useful inductive bias for a robot under sensor loss; if
frozen DINOv2 features or a tuned echo state network beat it, we report that as a result. The question
is which level of connectome structure, if any, keeps the information a robot needs to avoid obstacles
when cameras fail or lighting and texture shift. We use the male-cns v1.0 connectome (166,700 neurons
across the central brain, both optic lobes and the ventral nerve cord [@berg2026sexual]) as a fixed
dynamical substrate in the reservoir-computing paradigm: sensor data enter through declared encoders,
the core's weights stay frozen, and only a readout from the descending neurons (the DN pool) is trained.
The robot is [ROBOT NAME], a four-wheel swerve-drive (holonomic) base (0.727 x 0.632 m, 0.4 m/s design
maximum) with four ZED X One S fisheye cameras (204 x 137 degrees, one level on each side), two SICK
nanoScan3 safety scanners, eight ultrasonic sonars and sixteen bumper switches.
The controller never overrides the base's independent safety layer (safety scanners and a safety PLC).

Camera images pass through a shared, frozen front end (virtual compound eyes, the published flyvis
optic-lobe model [@lappalainen2024connectomeconstrained] and graded units for optic-lobe types that
flyvis lacks), which includes every edge onto a visual projection neuron. The waypoint and the robot's
own motion never enter the core: a shared goal controller steers towards the waypoint around walls and
fixed furniture, and the readout adds the part of the command that clutter and people cause.

The connectome is a single instance, so we rank it against a structure ladder of rewired cores that share
the front end, the input map, the DN pool and each neuron's input strength: a matched random reservoir
(N5); degree-preserving (N1), path-length-preserving (N4) and side-preserving path-length (N4s) rewires;
coarse class-block (N3c), cell-type-pair (N3t) and topography-preserving cell-type-pair (N3s, which also
keeps receptive-field position) rewires; and a sparse type-averaged canonical circuit (N9). Controllers
are compared at matched trainable parameters; inference cost is measured and reported, not matched.

## Four papers

- **Paper A** (submission at the end of July 2027 to RA-L or, by the venue rule in docs/01 section 11, a journal; arXiv preprint at submission): "Testing a frozen
  male Drosophila connectome against matched null networks for robot navigation under sensor loss"
  (working title; "navigation" stays only if the closed-loop criterion holds). H1 (primary): under
  held-out camera loss and shifted lighting and texture, the connectome's DN pool retains more
  information about obstacle-attributable commands after refit than N1 and the finest type-level rung
  above the interpretability floor (N3s, else N3t or N3c), rank-tested at 99 instances per rung in
  simulated replay and in real replay (camera loss applied to recorded streams in static clutter), with
  a directional closed-loop criterion. H2: a readout of the slow-or-back command fitted on camera-only
  states transfers to range-only states, and back, better in the connectome than in N1 and N4s, with N3s
  expected to be equivalent. Each rung gets one of five registered classes (above, significant below the
  smallest effect size of interest, equivalent, inferior, unresolved), and every abstract reports the
  closed-loop drop under camera loss for the connectome and the baselines. Paper A also replicates H1 on
  FlyWire v783 [@dorkenwald2024neuronal], runs a small real closed-loop arm and releases the real replay
  benchmark.
- **Paper B** (RA-L, submission at the end of November 2027). H4, sim-to-real transfer in a 2 x 2
  design (imitation or reinforcement learning, frozen core or trained GRU) plus a frozen
  random-reservoir arm (IL-N5) and a front-end-only arm (IL-N6), with three training seeds per arm on
  the robot; H5, onboard execution on a Jetson AGX Orin.
- **Paper C** (RA-L, submission at the end of April 2028). Looming pathways as an early-warning
  channel for people and pets. H3 is a double dissociation: silencing the looming pathways (LPLC1, LC16,
  LPLC2, LC4) should impair responses to approaching objects more than optomotor steering, and silencing
  the lobula plate tangential cells the reverse, with the same lesions in N1 and N3s. The paper adds the
  range-encoding study, agent detection against a tracked Ultralytics nano detector with box-expansion
  time-to-contact, DR-SPAAM, late fusion and a single-type LPLC2 model, and a small dog session.
- **Paper D** (optional): the reservoir atlas, compass and homing, BANC replication, state-gated
  pursuit, a SpiNNaker2 port with a partner who does the mapping, and a time-of-flight skin.

Unreviewed projects already run the male CNS on physical robots, one with a confounded degree-preserving
null [@ommatid2026repo], another without controls [@noyanov2026malecnsrobot]. FLYNN trains all weights of
a FlyWire network for a simulated robot [@wang2026flynn], and liquid and neural-circuit-policy networks
gained robustness from bio-inspired neuron models and wiring motifs without a structural null
[@lechner2020neural; @chahine2023robust]. We rank a frozen connectome core against a pre-registered
structure ladder sharing one frozen front end, input map and readout, on simulated and real robot sensor
streams, and replicate on FlyWire. Unlike Kalajdzic et al. [@kalajdzic2026flybrainreservoir], the
targets are robot commands read from the DN pool and each rung has 99 instances; unlike Kuklev et al.
[@kuklev2026survives], the rewired part is the central brain [verify: Kalajdzic's inputs and controls].
The real-robot replay benchmark ranks feature substrates against structural nulls and includes
downsampled raw frames, so conventional encoders can be scored against the ladder too.

## Reading order

| Document | Content |
|---|---|
| [docs/01-research-plan.md](docs/01-research-plan.md) | the plan: question, hypotheses, structure ladder, architecture, tasks, statistics, work packages, papers, risks |
| [docs/02-materials.md](docs/02-materials.md) | hardware, software versions, data, licences and access requests, each marked have, need or verify |
| [docs/03-related-work.md](docs/03-related-work.md) | annotated related work and the novelty table |
| [docs/04-experiment-protocols.md](docs/04-experiment-protocols.md) | pre-registration-ready protocols for E1 to E12; the storage estimate and the single compute, robot-hour and PI-day ledgers |
| [docs/05-interface-spec.md](docs/05-interface-spec.md) | front end, sensor-to-neuron and neuron-to-actuator tables, the FlyWire mapping, declared deviations |
| [docs/06-repo-blueprint.md](docs/06-repo-blueprint.md) | the proposed repository: layout, environments, data and benchmark release, CI, provenance, first issues |
| [docs/07-review-log.md](docs/07-review-log.md) | the three internal review rounds: findings, adjudications and how each point was handled |
| [references.bib](references.bib) | the verified bibliography; the documents cite only its keys |

## Key decisions so far

- **Front end and ladder.** The eyes, flyvis, the added LPi and Li units and every edge onto a visual
  projection neuron are frozen and shared; rungs rewire only from those neurons' axons onward. A rung
  that changes less than 30% of the effective input-to-DN weight is too close to the connectome to test.
- **Goal entry.** In Papers A and B no waypoint, body-twist or central-complex drive enters the core.
  A pipeline leak check can block the pre-registration, a goal leak test can mark a rung
  goal-confounded, and the information that clutter-free replays carry (the robot's own motion) is
  subtracted in both arms.
- **H1 statistic.** The target is the teacher's command minus a counterfactual obstacle-free run of the
  same teacher (walls kept, noise draws shared), with its goal-predictable part removed. Information
  retained after refit is adjusted for nominal level by one Deming rule, or by a calibrated handicap
  test outside the rung's range; the smallest effect size of interest comes from rung medians at D2.
- **Exchangeability.** Every instance, the connectome included, gets the same tuning procedure, budget
  and seed count; the time-scaling factor comes from the registered task design, a D1 regime check
  precedes all task data, and no D2 decision uses the connectome's own pilot values.
- **Task and base.** T1 is waypoint-conditioned local navigation among walking people, with a waypoint
  2.5 m ahead for every controller and a privileged local planner as teacher, which also drives the
  real recordings. Lateral velocity is coupled to turning, as in flies (HM-c).
- **Eyes.** The four base fisheyes feed the compound eyes: each column samples the camera nearest in
  angle, each camera is used to 88 degrees off its axis in simulation and on the robot alike (the
  simulator renders the fisheye only to 90 degrees), and a per-camera body mask removes the robot's own
  shell, measured on the robot in WP0. The eyes cover about -68 to +68 degrees of elevation. The 0.4 m/s
  design maximum slows the scenes, so the time-scaling factor rises.
- **Compute and safety.** Isaac Sim and Isaac Lab run on an RTX PRO 6000 workstation; a dedicated
  Jetson AGX Orin 64 GB on the robot (Thor as the upgrade path [@nvidia2026jetsonthor]) carries the
  research stack, so the platform's computer (a ZED Box Orin NX in the base) is never touched; a command timeout outside them, a speed cap at or below 0.4 m/s and a
  reviewed safety configuration per trial type apply. The twin loads the base URDF
  (`sim/assets/base/base.urdf`). Isaac Sim 6.0.1 is preferred if Isaac Lab 3.0 runs on it (WP0 settles this), else 6.1, with 5.1 as fallback.
- **Ethics and disclosure.** Phase 1 records without people (the replay data and benchmark frames),
  phase 2 uses consenting actors, phase 3 the dog session of Paper C. The repository is
  published as a clean export with a fresh history that carries only the navigating base and its
  sensors; the benchmark release waits for the platform owner's clearance.
- **Staffing.** The PI, Francis wyffels, does the work with AI coding assistance (Claude Code), at about
  two days per week [verify: PI time allocation]; the PI-day ledger sets the dates.

## What changed after three internal review rounds

Round 1 (six reviewer lenses) asked for a major revision of v0.1: H1 could pass by construction, the
pretrained optic lobe was applied unchanged to rewired graphs, and Paper A bundled three papers; v0.2
introduced the shared frozen front end, the structure ladder and a separate sim-to-real paper. Round 2
(three lenses and an audit) asked for a minor revision; v0.3 kept the waypoint out of the core, targeted
the obstacle-attributable command and split the work into four papers. Round 3 (the same lenses and an
audit, minor revision) found that the target still depended on the goal and the walls. Version 0.4
redefines it, tests the DN states for goal leaks and ego-motion, bases D2 decisions on rung-pilot
quantities, registers five outcome classes per rung, makes N3s retinotopic, adds a front-end-only arm, a
teacher-driven real arm and a PI-day ledger, and moves Paper A to the end of July 2027.
[docs/07-review-log.md](docs/07-review-log.md) lists every finding and its resolution.

Version 0.4.1 is not a review round. It brings in the base's measured geometry and sensors (rev 0.4,
28 September 2026) and what was found about mimic joints in Isaac Sim 6.0.1. The
fitted cameras are fisheyes on the base, not the ZED X One GS the plan assumed, so the base fisheyes
became the eyes, with the nearest-camera assignment, the 88-degree cut and the body mask above. The scanner and
sonar models, heights and layout, the module geometry and the 0.4 m/s speed maximum replace [verify]
markers; and the body mask is a new risk.

## Next steps

1. The PI revises docs/01 to docs/07; the design is frozen until then.
2. The work moves to the workstation with the docs/06 first-week checklist; this public repository is
   a clean export with a fresh history.
3. WP0 (October 2026): data download with hashes, the simulator pair, the research-computer decision and
   quote, a read-only check of the platform facts the base URDF does not settle (scanner data
   output, camera capture, command path, sonar interface), one image per base camera for the body mask,
   the clearance request to the platform owner, ethics application (1), the OSF draft and a weekly arXiv
   watch.
4. WP1 (October and November 2026): the time-scaling factor; a neuPrint query that splits the inputs of
   each DN-projecting visual projection neuron type into modelled, missing optic-lobe and core types;
   and the changed-share report per rung, which names the type-level rung, all before any simulation.
5. The staged scoop response of docs/01 stands ready: if a structure-ladder study appears before E3,
   the design and the E2 validators go public; after E3, a preprint follows within four weeks.
6. The closing internal review expects major revision or rejection at RA-L under the most likely
   outcome branch, so Paper A's venue is chosen once its results are in: RA-L if a class-1 or robotics result
   holds, otherwise Bioinspiration and Biomimetics or Neural Networks, with the same registered analysis.

## Running on another machine

Nothing outside this repository is private. The robot model is `sim/assets/base/base.urdf`, the
navigating base with its sensors; the data are public downloads pinned by `data/manifests/`.

```bash
uv sync --frozen --extra dev --extra frontend --extra reference
python3 -I scripts/fetch_data.py all                       # into data/raw/, checked against the manifests
uv run --frozen python -I -m flybrain.connectome.neuropils --variant all
uv run --frozen python -I -m flybrain.frontend.vpn_interface.run
uv run --frozen python -m flybrain.interfaces.input_map --no-mlflow   # rebuilds map 68d9cf1e77830221
uv run --frozen python -m sim.twin_import.check_twin       # the base URDF against docs/05
CUDA_VISIBLE_DEVICES="" uv run --frozen pytest tests/unit tests/invariance tests/golden tests/benchmark sim/tests
```

`data/` holds the large files and is not tracked; point its subfolders at a larger drive with symlinks
if needed. To continue from earlier runs instead of recomputing them, copy `data/derived/`,
`data/states/` and `data/ladder/` from the machine that made them; every run checks the hashes it was
registered with. The simulator runs need Isaac Lab 3.0 installed as in `sim/README.md` (`FLYBRAIN_SIM`
sets its location).

## Licence and contact

The licence is the PI's choice; docs/06 recommends Apache-2.0 for code and CC-BY 4.0 for documents and
benchmark data. The connectome data (male-cns v1.0 and FlyWire, CC-BY 4.0) and the eye map (GPL-3.0) are
downloaded by script, never stored in this repository.

Francis wyffels, Ghent University, IDLab-AIRO.
