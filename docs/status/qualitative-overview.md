# Qualitative overview: the main experiment, what it shows so far, and what to decide

> **Superseded in part (note added 2026-10-12, after sprint 23).** This page describes the state before
> the PI decisions of 2026-10-12 (docs/decisions/pi-decisions-2026-10-12.md) and the sprint 23 runs. Since
> then: ties_fixed, no threshold, histamine excitatory, units off (decision 11), s = 1 (decision 10), N3c
> with the block-relative check (decision 2; it fails that check at 0.751 and 0.737) and the deterministic
> GPU step (decision 3) are decided, not yet registered. The receding disc is energy matched (ratio
> 1.000), and the GF control half is now met (0 to 7%) while its loom half fails. The gates readout is
> run 0ab525d54ba5f3d9, not 97d1c90d. Every item in section 4 is now a taken decision (decisions 1 to
> 26); the storage cleanup is done (388 to 335 GiB). For the current state read the board
> (docs/status/progress.md) and pi-decisions-2026-10-12.md.
>
> **Sprint 24 (added 2026-10-12, after sprint 24; every number a smoke).** Decision 1 run: by the rule
> stated before the run the operating point is g_fe 0.0125, 0.06875 mV, 1 Hz on the deterministic step;
> there the connectome passes (23 of 25 superclasses in band, 0.51% above 100 Hz) and N5, N1 and N3c pass
> 19 of 19 each. It is a drive-alone pass (the drive plus front end alone pass, 94 to 97% of neurons fire
> at the drive-alone rate), the VPNs fire about 5 Hz against the old 30 Hz target, and echo state passes
> nowhere (`E1_regime_check/d3e12b6885b2f85b`, wp1-operating-point-sweep.md). Decision 8 run: 158 of 164 predictions map (`shiu_malecns_map/24842ecd25572ec1`),
> 132 of 158 reproduce (0.835), a pass at the 0.8 bar on the mapped set, with the directional subset at 40 of
> 57 (0.70) and "down" at 7 of 17, under Shiu's no-background drive
> (`E1_engine_gate/e1-shiu-malecns-gate_d3e285ce48db36df`, wp1-shiu-malecns-gate.md).
>
> **Sprint 25 and decisions 13 to 16 (added 2026-10-12, after the quality pass of sprint 25; every number a
> smoke).** Decision 13 accepts the sprint 24 point (g_fe 0.0125, 0.06875 mV, 1 Hz, deterministic step),
> which decision 20 supersedes on 2026-10-13 (band 0.5 to 10 Hz, under 2% above 100 Hz, g_fe 0.05, rerun
> at 19 per rung in sprint 27a); its two caveats (VPNs about 5 Hz against the old 30 Hz target; the
> drive plus front end pass by themselves there) go into the registration note and beside every regime
> row. Decision 14 keeps N3c, its
> validity the 30% floor, with the absolute changed share, the block cap and the chance level reported
> together; the 90% edges-changed rule is no gate for type-level nulls. Decision 15 runs the K = 19
> rehearsal at 1,800 s of replay for every rung, the per-rung rule from K = 99. Decision 16 keeps the
> male-CNS gate as run (0.835 on the mapped set, the directional subset at 0.70 and the spread of activity
> beside it). Sprint 25 implemented decision 6: a closed-loop episode ends at its first contact or at the
> carrot's 0.3 m arrival, and a goal-only arm (zero readout) joins every bundle. Its smoke (goal arm,
> nominal, 14 rooms, `closed_loop_batch/20261012T145003Z`) arrives in 12 of 14 rooms with pSPL 0.58 to 0.66,
> e01 and e09 ending in a people contact; a read-only preview of the cut on the one-rule streams turns
> every arm's T4.1 drop positive (connectome +0.018). The pilot gained a per-rung `replay_s` field (no run;
> only 16 distinct blocks exist), and seven configs sit at the decided point (wp3-closed-loop-arrival.md,
> wp3-replay-per-rung.md, wp1-registered-point-configs.md). Decisions 17 to 19 (18:45) follow: storage
> for the rehearsal waits on a data disk (the K = 19 pilot moves to sprint 28), the episode ends at the
> scorer's 0.5 m radius (sprint 26; decision 21 withdraws the snap and sets the reference to the shortest
> free-space path to the region's edge), and the closed-loop share is 12 GB.
>
> **Sprint 26 (added 2026-10-12, after the quality pass of sprint 26; every number a smoke).** Gates at
> decision 13's point (g_fe 0.0125; superseded by decision 20, rerun at g_fe 0.05 under decision 22 in
> sprint 27a; `D1_gates_bcd/cda76540b76cf8cf`, wp1-gates-at-point.md): (a) passes,
> provisional; (b), (c) and (d) fail on every network. The loom set moves no LPLC2 spike (0%; LC4 0%), the
> giant fibre stays tonic (loom raises it in 0 to 3% of trials), MDN fires three fixed spikes after every
> onset (raised in 100% of loom and control trials under the one-spike floor, which decision 22 drops;
> MDN is now scored on its population mean rate change), and the connectome's rotation row falls to
> 48 / 53 / 67% at 15 / 30 / 60 deg/s (an offset swamps the sign). The regime check
> at the point is the sprint 24 confirmation (same config). Decision 18 was applied (episodes end at the
> scorer's 0.5 m goal region with progress snapped; rescores `closed_loop_scores/2eefe33a5bbafaeb` and
> `f8f85ab80892ca99`, wp3-closed-loop-arrival.md) and then withdrawn by decision 21 (no snap, the shortest
> free-space path as the reference); the loop-room chain rerun is dropped from the queue (decision 26).
> Decision 14 applied: the ladder reports (`ladder_report/4d66e2d3e5b003be`
> male-cns K = 99, `62f96d7626f5719c` FlyWire 19 seeds; wp3-ladder-report-decided.md) give N3c's
> edges-changed check as reported, not a gate, beside the 30% floor (cleared 99 of 99, 19 of 19) and a
> computed chance level (0.3113 and 0.3313 kept). Its two open questions were answered on 2026-10-13 by
> decisions 20 and 21.
>
> **Decisions 20 to 26 (added 2026-10-13).** Decisions 20 to 26 relax the regime criterion at g_fe 0.05,
> set the pSPL reference, gate (c)'s scoring and the entry rule, and make the campaign aim the full T1
> flow with five arms (docs/decisions/pragmatic-picture-2026-10-13.md); sprint 27a runs the regime check
> and the gates at the new point. Nothing is registered, and every number stays a smoke until the
> registration note is filed.
>
> **Decisions 27 to 39 (added 2026-10-15; every number a smoke).** The body was brought to this state on
> 2026-10-15. On the brain side the regime passes at g_fe 0.05 (a drive-alone
> pass), gate (d) holds on the connectome, and the scale factors fitted on D1 stimuli (decision 27) did not
> rescue gates (b) and (c), which are carried as failing (decision 31) with a readout proposal for the PI to
> judge separately. On the task side, through a run of people-rule and teacher corrections (decisions 28
> to 30, 32, 34, 36), the teacher went from unsafe among people to no contact with the clearance held, and
> reaches 12 of 24 rehearsal rooms against a 95% bar. The
> PI stopped the tuning there (decision 37) and left the clutter band (decision 38). The data drive has not
> arrived, so the twin batches, the five-arm batch and the K = 19 rehearsal wait (decisions 33 and 39); the
> next work is the arms, as far as code and the stored streams allow.
>
> **Decisions 40 to 53 (added 2026-10-16; every number a smoke or pilot).** The body below was brought to
> this state on 2026-10-16; the notes above stand as history. The team's data drive arrived on 2026-10-15 (15 TB at
> /data): the set-aside loop-room data (about 230 GiB) moved to it, checked by checksum, with symlinks so
> every recorded path still resolves, and new batches and pilot states land there (decisions 40 to 42).
> The five arms, a declared Nav2 stand-in and the teacher's own line are in code, the batched runner's
> people yield as the teacher's do, and the DAgger driver takes the seen set by name (decisions 43 to 45,
> sprints 30a and 30c); the localisation readout is in code with route quintiles and the gain over the
> clock (decision 46, sprint 30b). A publishable package shipped on 2026-10-16, with the demonstration video
> held for a richer environment that waits for an asset download (decisions 47 to 52). Decision 53 puts
> experiments first. The first sixteen-room T1 twin batch matched the CPU rehearsal room by room; the
> camera-loss conditions come offline from one nominal batch and one ego render (sprint 30d); and the K = 5
> open-loop pilot on T1 streams started at 14:45 on 2026-10-16. It landed on 2026-10-17 (section 2).
>
> **Decisions 54 to 60 and the refocus (added 2026-10-19; every number a smoke or pilot).** The body below
> is brought to this state. The K = 5 pilot put every core near zero; after a weekend gap the PI chose a
> sub-threshold background (decision 58, a plan change), dim-warm as H1's lighting condition (59) and the
> plan's λ grid with the wide grid beside it (60), and at 10:45 narrowed the work to the connectivity
> comparison, parking the rest. At the sub-threshold point the cores still carry nothing; what runs next
> waits on the PI's answer to the evening question (section 4).
>
> **Decisions 61 to 63 (added 2026-10-22; every number a smoke or pilot).** The body below is brought to
> this state. The full K = 5 pilot at the sub-threshold point (decisions 61 and 62) repeats the old point's
> null; the CPU connectivity test (decision 63) places it: not a reach deficit of the connectome, not a
> readout-width artefact. The registration note is drafted around the null and waits on the PI's reading;
> the first open item is the drive for the registration (section 4). Nothing runs on the card.

Written 2026-10-12 for the PI, brought to decision 63 on 2026-10-22. Every number and picture on this page is a smoke (a run that shows a stage
works end to end; not a result) or a pilot under stand-ins (placeholder values held until the PI registers each open
decision). Since 2026-10-12 these are decided, not registered: Poisson background 1 Hz at 0.06875 mV
(decision 13; decision 58 adds a sub-threshold background, its point kick 0.5 × 20 Hz recorded with an N1
caveat by decision 62; which drive the registration uses is open, section 4), the band 0.5 to 10 Hz with under 2% of neurons above 100 Hz at the front-end gain g_fe 0.05
(decision 20), the ties_fixed interface rule, no synapse threshold, histamine excitatory, units off, N3c
as the type-level rung, s = 1, the deterministic GPU step (decision 3). Most figures below were made under
the weekend's stand-ins (2 Hz, band 0.5 to 5 Hz, the GPU step with rate-level parity); the regime, gates,
T1 room and teacher-bar summaries are from 2026-10-13 and 14, the first T1 twin batch from 2026-10-16, the T1
open-loop reads from 2026-10-17 to 20, the connectivity tests from 2026-10-22. The drive, gain
and band together are the operating point: the setting that fixes the network's firing rates. Nothing is
registered and nothing is a gate
decision. The records named below live in `docs/decisions/`.

## The question in one paragraph

A frozen fly connectome (the male central nervous system, male CNS) is used as a reservoir: the robot's
cameras are resampled onto the fly's eye lattice, flyvis (a pretrained model of the fly's optic lobe,
Lappalainen 2024) turns that into visual projection neuron (VPN) currents, the connectome is simulated as
spiking units, and a small readout fitted on the descending neuron (DN) pool steers a wheeled base through
indoor rooms, also when a camera is lost. The claim under test (H1) is that the real wiring carries
something a scrambled wiring does not. So every number is a comparison between the connectome and a
**ladder of null wirings** (N5, N1, N3c and others) built from the same cells and the same input map, and
the readout is refit for each one. Two views: **open loop**, the information (I, a held-out R²) a refit
readout retains from the DN pool about the commands of the teacher (the scripted planner that drives the
twin and labels every step); the registered statistic is I minus I_ego, where I_ego is the same measure on
a re-render of the same path with the clutter and people removed, so what the robot's own motion explains
is subtracted. And **closed loop**, the robot driving in the twin (the simulated robot and rooms) with that
readout in the loop, scored by pSPL (progress-weighted path efficiency; decision 21: the share of the shortest
free-space path to the 0.5 m goal region that the robot closed, times that path over the path driven),
with the success rate and the contacts beside it (decision 24).

**The focus since 2026-10-19, 10:45.** The PI restated the aim: the influence of connectivity, the male CNS
against N3c, N1, N5 and N6. The open-loop statistic on T1 streams is that comparison, and it is the one line
of work kept. Parked unless the PI says otherwise: the closed-loop five-arm batch, the DAgger rounds, the
IL-GRU and Nav2 stand-in arms, the localisation readout, the demonstration video and its assets, and further
package work. They stay in code as they were; none has driven a T1 room. The closed loop below is described
as it stood.

## What was done, step by step

The three diagrams below are the whole experiment on one screen each: the pipeline, the ladder of nulls it
is tested against, and the gates and loops that turn the pipeline into a claim. Read them top to bottom
before the figures in sections 1 and 2.

![The pipeline. Blue boxes are frozen and shared by every network; the green core is the only part the nulls rewire; the orange readout is the only trained part, refit for each network; grey is the shared controller and simulator.](diagrams/pipeline.svg)

![The structure ladder. Each rung keeps less of the wiring; K instances are drawn per rung; the connectome is ranked against them.](diagrams/ladder.svg)

![How the claim is tested. The D1 checks (D1 is the decision point that asks whether the model is worth testing) must pass before any task data count; then the open loop (the primary statistic) and the closed loop (directional) each rank the connectome against its rungs.](diagrams/evaluation.svg)

**What the weekend built and ran, stage by stage.** "Smoke" means the stage runs end to end on the
stand-in operating point and its outputs are recorded; it is not a result.

| Stage | What exists now | Status | Waits on |
|---|---|---|---|
| Connectome ingest and the ladder generators | male-cns v1.0 fetched, hashed and loaded; N5, N1, N3c and the other rungs generated with their validators; the ladder at docs/04's 99 per rung (structure only); FlyWire at 19 | smoke done | decided: ties_fixed, no threshold (decision 11), N3c as the type-level rung (decisions 2, 14) |
| Front end: eye sampler, flyvis, input map | the sampler clears the direction-selectivity gate (a) provisionally (no registered reference yet); flyvis pinned, frozen, on the GPU; the VPN input map frozen and hashed | smoke done | the gate (a) reference and the column assignment (D1 items 7 and 8); the added units are off (decision 11) |
| Core engine | spiking male CNS on the GPU with a CPU reference; rate-level parity measured; run-to-run rounding and the Poisson seed quantified; a sub-threshold kick option (sprint 31), Shiu's kick bit for bit when it is absent | smoke done | decided: the deterministic step, one seed per run (decision 3); the drive for the registration (section 4), and for the sub-threshold drive the dated amendment (decision 58) |
| Regime check | passes at g_fe 0.05 at 19 per rung (sprint 27a): connectome 22 of 25 in band, 1.65% above 100 Hz; N5, N1, N3c 19 of 19; still a drive-alone pass. At the sub-threshold kick 0.5 × 20 Hz (2026-10-19) the connectome, N5 and N3c pass and N1 passes 17 of 19, one short; the drive alone is in band there too | smoke done | the point recorded with its N1 caveat (decision 62); the drive for the registration (section 4); the drive-alone caveat is in the note draft |
| Gates (b) to (d) | 30 trials through the whole chain; (a) passes, provisional; at g_fe 0.05 (d) holds on the connectome, also under the fitted scale factors; (b) and (c) fail on every network, with and without the factors; the same verdicts at the sub-threshold point (2026-10-19) | (b), (c) failing | carried as failing (decision 31); the readout proposal is the PI's to judge |
| Replication gate | FlyWire: 144 of 164 predictions of Shiu's published whole-brain model reproduced (Shiu's signs), a pass only on the all-164 denominator; male CNS: 158 of 164 mapped, 132 of 158 reproduce (0.835), the directional subset 40 of 57 | smoke done | kept as run (decisions 8, 16); the registration note |
| Twin and conditions | 16 loop rooms with people in Isaac Sim (archived on the data drive, decision 40); the T4 degradation table; render parity measured (no sample count passes the stand-in criterion); the T1 scene set (decisions 25, 29); the first sixteen-room T1 batch and its ego re-render (2026-10-16, decision 42); the camera losses applied offline to those frames (sprint 30d); the dim-warm lighting (H1's T4.7, decision 59) and held-out-texture renders with their ego streams, poses bit-identical (2026-10-17) | smoke done | nothing for K = 19: the sixteen training rooms carry every render condition; a free card is untimed |
| T1 teacher and its quality bar | the MPPI teacher on a cost-to-go field with stall recovery and back-off; the people rule declared and tested; on the 24-room CPU rehearsal 12 arrive, no contact, people clearance held; in the twin 2 of 8 clean rooms arrive, no collision, p5 0.60 m, room by room as in the rehearsal | fails the 95% bar | tuning stopped (decision 37); the gap is the teacher's, not the rehearsal's |
| Open-loop pilot and the D2 statistics (D2 is the pilot decision point that fixes the registered statistic) | K = 5 (five null instances per rung) with ego streams; the registered statistic, leak checks, reliability, handicap, forecast, role swap; on T1 the K = 5 pilots at both drives (2026-10-17 and 20), the six-point operating-point grid, the twelve-room read at the sub-threshold point (2026-10-19), the reach-by-connectivity test and the readout on the reached columns (CPU, 2026-10-22) | done; every core near zero at every point | decided (decisions 5, 15, 23, 60); the stored loop-room pilots are stale under the teacher's label hash; the K = 19 pilot waits on the drive decision, the note and the pilot's write-and-drop change (section 4) |
| Closed loop | controller inside Isaac Lab, 16 rooms batched, 22 arm-condition batches scored; the steer-wrap bug fixed and the chain rerun | smoke done; parked | pSPL decided (decisions 6, 18, 21) and the goal arm exists (sprint 25); the loop-room chain rerun is dropped; the five-arm T1 batch (decision 24) is parked since 2026-10-19 |
| Baselines and arms | echo state, NG-RC and DINOv2 features (open loop); IL-N5 and IL-N6 (imitation); PPO-GRU (reinforcement) built, its 50,000-step smoke exited 1 on the GPU-cap check; in code since sprints 30a and 30c: the N6 arm with no core, a batched IL-GRU arm, the declared stand-in nav2_standin (decision 43; never called Nav2) and the teacher's own line, the core DAgger driver with the seen set by name (decision 45), the runner's people yielding (decision 44) | code done; parked | parked since 2026-10-19; no arm has driven a T1 room; the real Nav2 line stays owed on the research computer |
| Localisation readout | decision 24's diagnostic beside H1, never a gate: route progress, route quintiles and the room read from the DN state with the H1 readout's ridge and nested CV, a window against the current state, the gain over the clock (decision 46); a pipeline smoke on the stale loop-room pilot only | code done; parked | parked since 2026-10-19 |
| Real robot, real replay benchmark | the benchmark schema, splits and scorer on stand-in data; no real session | stand-in only | the platform and the clearance |
| Lesions (Paper C) and the shared-code test (H2) | lesion machinery and a 27-condition smoke (no dissociation at this point); the H2 encoders built, RE2 waits on a per-neuron Poisson input the engine lacks; no H2 run | partly | the LPTC set and lesion form (D1 item 9); the H2 encoders (D2 item 9) |

**17 to 22 October, step by step.** Each step is a pilot or a diagnostic, not a result; section 2 has the
numbers.

1. **Saturday 17 October:** the K = 5 pilot on T1 streams (wp3-t1-pilot-k5.md) and the operating-point
   grid (wp3-oppoint-grid.md); every core near zero, the front end alone 0.22. The render nights ran beside
   them (decision 57). The question then waited over the weekend; nothing ran.
2. **Monday 19 October:** decisions 58 to 60 and the refocus (above); sprint 31, the sub-threshold kick; the
   GPU day on a card shared at 100% (the regime check at eight candidates, one passing; the 19-per-rung
   check there; the gates; the twelve-room read), which repeated the old point. Two stage caps set from
   free-card estimates cut runs; the rule since: no stage cap on a shared card, or three times the free-card
   figure. Decisions 61 and 62 at 16:45: the full K = 5 pilot at the point overnight, the point recorded
   with its N1 caveat.
3. **The night to Tuesday 20 October:** the pilot was killed at 00:09 by the out-of-memory killer at its
   96 GB cap, restarted under 128 and 160 GB with a memory watchdog, and twice hit a CUDA out-of-memory
   beside another user's 75 GB job; the cause (the old and the doubled spike engine on the card together)
   was fixed in five lines, and every restart resumed from the stored blocks. It landed at 12:11 after seven
   starts, 19.3 h elapsed: the old point's null (wp3-t1-pilot-k5-subthreshold.md).
4. **A lost day and a half.** The midday question went through the blocking prompt at 12:50 on Tuesday and
   was answered on Thursday at 09:40; nothing of ours ran in between, the second such gap. The rule since: a
   question goes on the dashboard with its recommendation, the blocking prompt only when the PI is known to
   be present, never with independent work left unlaunched. And since Thursday morning the board's time
   stamps are read from the clock, not estimated (they had run 20 to 35 minutes ahead).
5. **Thursday 22 October, CPU only:** decision 63; sprint 32, the connectivity test (09:50 to 10:32);
   sprint 32b, the readout on the reached columns (to 11:26; both in wp3-dn-reach-connectivity.md, each
   with its quality pass); sprint 33, the registration note drafted around the null (11:50,
   registration-note-draft.md, 725 lines, reviewed).

## 1. The simulation side

The digital twin renders sixteen rooms for the robot's four cameras in Isaac Sim; the eye sampler turns
each frame into the fly's eye lattice. The batches draw single rooms from four layouts (boxes of 10 x 6
and 11 x 7 m, a 10 x 4.5 m corridor, a 10 x 7 m room with a stub) with 2 to 4 walking people; the route
is the scripted drive turned into waypoints, 6.0 to 8.3 m long, its end 3.3 to 5.1 m from the start, in
30 s episodes. This loop-room task is set aside for the plan's T1 (decision 24), because the goal
controller solves it alone and so it asks nothing of the brain. The tile movie shows four of the sixteen
rooms (e00 to e03) of the batch the whole weekend ran on, through the four eyes, for the full 30 s; the
room figure shows all sixteen.

![The twin batch 20261009T083448Z: rooms e00 to e03, four eyes each, 30 s](animations/WP2-twin/20261009T083448Z/tiles.mp4)
![The sixteen rooms of the batch: walls and clutter in grey, people paths in colour, the base path in blue](figures/wp2-twin/20261009T083448Z/rooms.png)

The degradation condition used everywhere this weekend is T4.1, the front camera (C01) lost; the ego
re-renders of the same rooms give the ego-motion control stream. In the **closed loop** the controller
runs inside Isaac Lab: the connectome (or a null instance) reads the sampled view, its readout proposes a
velocity, and a goal controller blends it into the base command. The movie shows rooms e00 to e03 of the
connectome's nominal batch under the one steer rule (the Saturday fix, rerun overnight); these weekend
episodes ran the full 30 s. Episodes now end at the 0.5 m goal region (decisions 6 and 18), and this
loop-room task is set aside for the plan's T1 (decision 24).

![Closed loop, connectome nominal, rooms e00 to e03, one-rule rerun](animations/E3-closedloop/20261010T201213Z/tiles.mp4)
![Per-episode outcomes per arm (pSPL, protective events, people clearance, readout share of omega): dots rooms, ticks means, nominal and T4.1](figures/E3_closedloop/scores-fa7693e98700cc28/outcomes.png)
![The closed-loop criterion at K = 5: each arm's T4.1 pSPL against the rung's 80th percentile (left), the drop from nominal per arm (right)](figures/E3_closedloop/scores-fa7693e98700cc28/criterion.png)
![Why the drops are negative: per room the path term outweighs the progress term; per arm the drop is negative over the whole episode and positive before 10 s](figures/E3_closedloop/drops-a972dbb2fa99611e/drops.png)

**What the closed loop says qualitatively.** At this operating point the goal controller carries the
robot: every refit readout is below zero out of fold, so the share of the turning command it supplies
(about 0.4) is noise, not navigation. Over the whole 30 s episode T4.1 scored higher than nominal, an
artefact of turning after arrival; cut at arrival the drops turn positive (wp3-closed-loop-arrival.md).
The task asks nothing of the brain, which is why the aim moves to T1 (decision 24). The connectome
sits below both rungs' 80th percentile; at K = 5 the criterion is descriptive (it holds or
fails only at K = 49) and nothing separates the connectome from its nulls. The steer-wrap bug found on
Saturday (modules spinning at the joint wrap, pushing the base off its written pose) was fixed and the
whole chain rerun; the picture did not move. Records: wp3-closed-loop-k5.md, wp3-closed-loop-drops.md,
wp3-pose-check-bound.md.

**The T1 task and its teacher (sprints 28 to 29e).** The plan's T1 replaces the loop room (decisions 24,
25, 29): parametric office, laboratory, corridor and home-like rooms of 12 to 18 by 8 to 12 m, a planner
route of 10 to 25 m on the floor plan (median 13.8 m; the spread leans short), 10 to 30 clutter items with
half within 1 m of the route beyond a clutter-free corridor of 0.58 m each side, 1 to 6 walkers (none
where the plan has no walkable section), 90 s episodes, disjoint training and evaluation seeds. The teacher
(an MPPI planner on a cost-to-go field over its own 5 m scan grid, with stall recovery) drives the twin and
labels every step; its bar (docs/04 1.5) asks at least 95% success, no collision and a 5th-percentile
people clearance of 0.5 m. A two-room Isaac smoke showed the pipeline works on T1 rooms; the bar is
judged on a CPU kinematic rehearsal of 16 training and 8 evaluation rooms. Qualitatively the teacher
went from unsafe among people to safe. With people who never reacted it made 13 person contacts in 24 rooms (sprint 28b). Then people yielded and
walked round, walkers kept off sections narrower than 2.6 m (decision 28), the teacher routed its field
round a standing person (decision 32), a spin cost for walking people only was tried and reverted, a
per-step trace found the people rule itself looping at the edge of the yield cone (read from one 20 ms step
as a phantom walker), hysteresis and a guarded step back fixed it, and both sides learned to back off
(decision 34, with two safety guards acknowledged in decision 36). Since sprint 29d no room has a contact,
the clearance holds (0.63 / 0.68 m), and 12 of 24 rooms arrive, half the bar. The 12 failures split 2
sealed within the teacher's view by a standing person, 6 open only through the clutter band beside the
route, and 4 open; the teacher's own back-off started in 7 rooms and freed none (its trigger flickers, and
the sampler drives back into the stand-off). Decision 37 stops the tuning there. Decision 38 leaves the clutter band; its rooms count as failures of the task and the arms are compared on the same rooms.
Every stored label directory, the open-loop pilots and the two-room smoke are stale under the teacher's
current label hash (prefix b410a5331f6a5881). Records: wp2-t1-scenes.md, wp2-teacher-clutter.md,
wp2-walkers-width.md, wp2-standing-person.md, wp2-spin-walking.md, wp2-yield-hysteresis.md,
wp2-backing-off.md.

**The first T1 twin batch (2026-10-16).** Sixteen training rooms, 90 s, the teacher driving, with DART
noise on the odd rooms (8 clean, 8 noised; batch 20261016T083157Z, ego re-render 20261016T112003Z). The
question it settles is whether the CPU rehearsal was a faithful proxy, and it was. All eight clean rooms end
as in the rehearsal; six stay within 0.34 m of its path with stall times within 1.9 s, and two diverge late
(one from 19 s, one with a 1.8 m excursion that rejoins). Six of sixteen rooms arrive in each, five the
same rooms; one DART room arrives only in the twin, and the twin loses one to its only contact, a standing
person hit when the noise pushed the teacher's own right turn to the limit. Against the bar: clean rooms 2
of 8 arrive, no collision, people clearance p5 0.60 m; noised rooms 4 of 8 with that one contact. The
failed rooms hover after the point where the rehearsal cut them (27% of the clean episode time), with the
protective field on for 88 to 100% of those steps. So the gap to the bar is the teacher's among people,
not the rehearsal's. The step costs 2.19 s at sixteen rooms on a card shared at 100% with another job
(2.74 h for the loop; reading the cameras back is 64% of it); the ego re-render took 1.28 h. Open for the
PI then, now settled (decisions 54 to 56): the plan's 90 s episode is kept, DART stays as the plan has it,
and the GPU checks read per-process memory. The lighting (dim-warm, H1's T4.7 by decision 59) and
held-out-texture renders of the same rooms followed on the next two nights, with ego streams and poses
bit-identical to the nominal batch. Record: wp2-t1-timing-batch.md.

![A T1 room: walls, clutter, people paths, start, goal and the planner route](figures/pi/t1_room.png)
![The teacher's quality bar step by step, sprints 28b to 29e: success, contacts and people clearance on the 24-room rehearsal](figures/pi/teacher_bar.png)
![The first sixteen-room T1 twin batch: rooms, clutter, people paths and the teacher's driven paths](figures/wp2-twin/20261016T083157Z/rooms.png)

## 2. The brain side

**Regime.** The connectome is driven by a Poisson background and, with the front end on, by the visual
currents. The regime criterion (docs/04 E1) asks at least 80% of the cell superclasses to sit in the band
0.5 to 10 Hz with under 2% of neurons above 100 Hz (decision 20; 0.5 to 5 Hz and 1% were the plan's
values, under which the weekend grid below was scored), at some grid point. On the weekend grid,
with the front end on, the connectome failed at every grid point; N5 passed at 15 of 19 instances (the
rule asks 18), but only at the one grid point where the drive alone passes; N1 and N3c passed at 0 of 19.
At decision 20's point (g_fe 0.05) the connectome and every rung pass at 19 per rung (sprint 27a): the
connectome has 22 of 25 superclasses in band and 1.65% of neurons above 100 Hz (the three out of band
include the VPNs at 18.3 Hz), and N5, N1 and N3c pass 19 of 19 each (`E1_regime_check/b3a82b2897e05a5b`,
wp1-relaxed-point.md). It is still a drive-alone pass (about 90% of neurons sit at the drive-alone rate),
so the count does not separate the network from its input. Echo state passes at no point. At decision
58's sub-threshold kick 0.5 × 20 Hz, the one candidate of eight that passes on the connectome and two
instances each of N5 and N3c, the 19-per-rung check gives the connectome 20 of 25 in band and 1.80% above
100 Hz, N5 and N3c 19 of 19, and N1 17 of 19, one short of the 18 the rung needs
(`E1_regime_check/563f5cc9f2627b3e`); decision 62 records the point with that caveat. Two of 19 N1 instances
out of band is 10.5%, just over docs/04 1.3's 10% line, above which a rung "differs in dynamical regime, not
in routing". The drive alone is in band there too (24 of 25), now from summed kicks.

![The regime check at g_fe 0.05, 19 per rung: the connectome's superclass rates against the band, instances passing per rung, neurons above 100 Hz](figures/pi/regime.png)

![Front-end-on regime grid at 19 per rung: each network's best grid point, superclasses in band and neurons above 100 Hz (filled front end on, open drive only)](figures/E1_regime/e1-regime-frontend-19-frontend-1c713a7a260d5662/best_shift.png)

**Gates (b) to (d)**, looms and rotating panoramas through the whole chain at 30 trials, with the
receding disc energy matched (decision 7) and MDN scored on its population mean without the one-spike
floor (decision 22). At g_fe 0.05 (sprint 27a, `D1_gates_bcd/76fdfe33ce4ae89c`, wp1-relaxed-point.md)
the rotation gate (d) holds on the connectome at all three speeds (100% each) and not on N1 (15 / 12 / 22%)
or N3c (60 / 72 / 83%). The loom gates fail on every network: LPLC2 beats all three controls in 20 / 13 /
7% of trials (connectome / N1 / N3c), LC4 in 0%; the giant fibre is tonic near 197 to 199 Hz and loom
raises it in 0 to 3% of trials; MDN rises in 10 to 30% of loom trials against controls up to 27%.
The per-instance scale factors fitted on D1 stimuli (decision 27; `D1_scale_factors/feacfbdb4cdbf1d4`,
gates rerun `D1_gates_bcd/6aa9e69e1c0dfb5a`, wp1-d1-scale-factors.md) changed no verdict on the
held-out trials: (b) and (c) fail on every instance, and the connectome's (d) survives. Qualitatively the
loom pathway responds to the loom set but not selectively, and a gain cannot create the missing
selectivity. Decision 31 carries (b) and (c) as failing. The readout proposal (loom-readout-proposal.md),
scored post hoc on the stored rates, recommends registering neither candidate: LC4's suppression loses to the dimming control
(loom lowers LC4 by 4.2 Hz, dim by 4.4 Hz), and LPLC2 by time course passes against the recede by
construction while the connectome fails against dim where both null instances pass. H3 stays open,
because its drop condition (gate (b) failing in both front-end versions) has not been run. At the
sub-threshold point (`D1_gates_bcd/79bb1b52ab7be8a8`) the verdicts are the same: (b) and (c) fail on every
instance, and (d) holds on the connectome (95, 100, 100%) and fails on N1 and N3c (N3c at 47 to 50%).

![The gates at g_fe 0.05: share of 30 trials meeting each readout for the connectome, N1 and N3c, with the sprint 26 and old points as markers](figures/pi/gates.png)

The movies and figures below are the weekend run (97d1c90d7d0a5bce) at the stand-in point. The movies
follow a loom and a panorama through the chain: the stimulus on both eyes, the T4/T5 maps of the right
eye, and the LPLC2, LC4 and DN rates of the connectome, trial means.

![Loom (gate b): stimulus on both eyes, T4/T5 maps, VPN and DN rates, connectome](animations/D1_gates/d1-gates-bcd-30-97d1c90d7d0a5bce/bc_loom_lv40ms.mp4)
![Panorama at 30 deg/s (gate d): the same panels](animations/D1_gates/d1-gates-bcd-30-97d1c90d7d0a5bce/d_panorama_d0_v30.mp4)
![Gate (d) at 30 deg/s, connectome: DNa01 plus DNa02 left minus right, and each DN, for the panorama and its controls](figures/D1_gates/d1-gates-bcd-30-97d1c90d7d0a5bce/d_timecourses_v30_connectome.png)
![Gates (b) and (c), connectome: LPLC2 and LC4 right, the giant fibre and MDN under the loom set](figures/D1_gates/d1-gates-bcd-30-97d1c90d7d0a5bce/bc_timecourses_connectome.png)

**The structure ladder.** Each null keeps a different amount of the wiring (docs/04 E2). N5 keeps the
edge counts, the sign ratio, the count multiset and each neuron's input strength per sign, and redraws
every edge at random. N1 keeps every neuron's degrees and input strength per sign, and swaps edge
endpoints. N3c keeps each edge within its class block (hemilineage or neuropil plus superclass, sign,
side relation) and swaps only inside the block. The changed-share figure shows how far each null moves
the effective input-to-DN weight, at docs/04's count of 99 per rung (the run is a smoke, not a
registration): N5 by about three times the connectome's total, N1 by about twice, N3c by 0.83 of it.
N3c clears the 30% floor but fails its own 90% edges-changed check (0.68) on every seed; decisions 2 and
14 keep N3c as the type-level rung, its validity the 30% floor, with the edges-changed check reported
beside it and not a gate. The FlyWire ladder at 19 seeds gives the same ordering.

![Changed share of effective VPN-to-DN weight per rung at 99 instances per rung, with the 30% floor](figures/WP1_ladder/wp3-ladder-e2-99-merged-20261011-0335/changed_share.png)

**The readout and information retained.** The pilot with ego streams at K = 5 is the first with the
registered statistic. I itself is below zero for every network at this operating point (the refit readout
carries no held-out information), while I minus I_ego is positive for every instance, with the connectome
the lowest of the sixteen (0.044 against instances from 0.054 on T4.1). Nothing separates the connectome
from its nulls: the rung medians differ by 0.0055, under the 0.01 floor of the SESOI (the smallest effect
size of interest, Delta, set at D2 from rung medians), and the split-half noise
is two to four times the reliability target, so N1 asks for the 5,400 s replay cap. With the two
nuisance terms below, that ranking is one draw and not a property of the connectome. These pilots are
on the loop room and stale under the teacher's labels. The first pilot on T1 streams (the connectome against
five instances each of N5, N1 and N3c on the sixteen twin rooms, nominal and under the camera losses T4.1 to
T4.3, each with its own ego stream; a camera loss is a change of the eye sampler's matrix, so the family
comes from one nominal batch and one ego render) landed on 2026-10-17 (wp3-t1-pilot-k5.md). Every core keeps
close to nothing: raw I nominal is 0.021 for the connectome, 0.012 for the N3c median, −0.112 for N5 and
−0.095 for N1, against 0.222 for N6. On I minus I_ego the connectome (0.067) sits above every N5 and N1
instance and below the N3c median (0.086), but each core's value is the difference of two readouts near or
below a constant predictor, not information a readout can use.

**The drive, and how far the scene reaches (17 to 19 October).** The pilot's stored states show why the
cores sit at zero. Shiu's 1 Hz kick at the decided gain is 17.2 mV, about 2.5 times the 7 mV from rest to
threshold, so every kick fires its neuron; and the kicks are drawn per room and shared by every stream of
it, full and ego render alike. So most DNs carry the kick train: 76% of the connectome's DNs are identical
between the full and the ego render, 65% fire their own kick train and nothing else, and on average 84% of
a DN's feature variance is its kicks. The operating-point grid (g_fe 0.05, 0.1 and 0.2, drive on or off;
wp3-oppoint-grid.md) asked whether gain or drive changes that. Under the rule written before the run no
point carries anything: the rung-mean raw I never reaches +0.05, the best I minus I_ego values (about 0.15
at g_fe 0.1) sit at points that fail the regime criterion and shrink under the wide λ grid, and the share of
DNs the scene never reaches stays at 0.52 to 0.88 at every point (0.87 for the connectome with the drive
off). Without kicks most DNs are silent; with them most are a clock the scene never touches. The visual path
through the core reaches a minority of the DN pool at any gain tried.

**The sub-threshold drive (19 and 20 October).** Decision 58's background (sprint 31,
wp1-subthreshold-drive.md) makes each kick a fraction of the threshold distance, so no single kick fires a
resting neuron; the kicks are still shared by the streams of a room. At kick 0.5 × 20 Hz the twelve-room
read (`openloop_pilot/75ddd36324b8a800`) changed the DN rates (DNs above 1 Hz from 0.58 to 0.64 on the
connectome, from 0.65 to 0.89 on N5) and not what the readout can take from them. The reach diagnostic on
its states (wp3-subthreshold-point.md) says why: the share of DNs the scene never touches collapses (0.76 to
0.06 on the connectome), since without forced spikes every DN with a path from the VPNs integrates
something, but the set the scene drives strongly stays the same 12 to 17% of the pool, mostly the same DNs.
The scene touches most DNs weakly and drives no more of them strongly. The full K = 5 pilot at that point
(decision 61; `openloop_pilot/f7564e8dd37e10ef`, wp3-t1-pilot-k5-subthreshold.md) repeats the old point's
table one to four hundredths lower: raw I nominal −0.014 for the connectome, −0.020 for the N3c median,
−0.113 for N5 and −0.103 for N1, against 0.222 for N6; I minus I_ego 0.060, 0.063, 0.017, 0.018 and 0.074.
The connectome ranks first of six against the N5 and N1 instances in every condition and sits among the N3c
instances; only T4.2 enters, as before, and under the wide λ grid not even that. The drive alone brings 88%
of DNs to 1 Hz, so the higher DN rates are not scene drive. The drive model was not what kept the cores
near zero.

**The connectivity test (22 October, CPU; wp3-dn-reach-connectivity.md).** Decision 63 asked whether the
wiring explains the null. It gave two answers, then a check that separates the two readings left open.
(1) Which DNs the scene reaches is set by the wiring: the strongly reached set is nested across gain (96 to
100% of the smaller set inside the larger), largely shared between drives, and in every network at every
point the reached DNs are those with the strongest one- to three-synapse input from the VPNs (AUC 0.82 to
0.94). (2) The wiring does not explain the null: the connectome's reached set is neither larger nor nearer
than the rungs' (170 DNs at the old point against N3c's 224; its DN pool is the furthest from the VPNs of
the four graphs), and reached sets of 32 to 497 DNs give raw I from −0.154 to +0.069, far below N6. (3) A ridge readout
restricted to the reached columns raises the connectome's and N3c's raw I by 0.05 to 0.06, but only back to
the drive-off level (+0.039 and +0.037 at the old point, against +0.202 for N6); I minus I_ego does not
move, an equal number of random unreached columns gives about zero, and N5 and N1 carry nothing on any set.
In plain words, as the report puts it: the null is not a reach deficit of the connectome and not a
readout-width artefact; the reached DNs carry little of the avoidance component and the unreached none; and
the connectome and N3c pass the same little. Caveats carried: twelve rooms, one instance per rung, a linear
readout, g_fe 0.05 only, no jitter reference for the reach measure, six of the seven points failing the
regime criterion, and the reached set chosen with the held-out rooms in view.

![I itself (no ego correction) per instance and for N6, nominal and T4.1, K = 5 pilot with ego streams](figures/E3_pilot/e3-openloop-k5-ego-96de8aa9cbfbd787/information_retained.png)
![I minus I_ego per instance and for N6, nominal and T4.1](figures/E3_pilot/e3-openloop-k5-ego-96de8aa9cbfbd787/ego_corrected.png)
![Rung medians and the connectome: K = 2, K = 5 uncorrected, K = 5 with ego streams, and the role swap](figures/E3_d2_stats/d2-stats-k5-ego-comparison/rung_medians.png)
![Split-half paired differences (connectome minus instance) on even against odd blocks, with the noise SD per rung](figures/E3_d2_stats/d2-pilot-stats-92ab88f6a7bfcc2c/split_half.png)
![The T1 K = 5 pilot: I minus I_ego per instance and condition, rung medians as bars, the connectome a star, N6 a diamond](figures/wp3-t1-pilot-k5/i_minus_i_ego.png)
![The operating-point grid on twelve T1 rooms: I minus I_ego (top) and raw I (bottom) per point and role, points failing the regime criterion shaded](figures/wp3-oppoint-grid/oppoint_grid.png)
![I minus I_ego per instance and condition, the sub-threshold point beside the old point (K = 5, sixteen T1 rooms)](figures/wp3-t1-pilot-k5-subthreshold/i_minus_i_ego.png)
![The strongly reached DN set per point, the AUC of graph distance, and the scene share against two-synapse weight](figures/wp3-dn-reach/dn_reach.png)
![The ridge readout on the reached DN columns against all columns and an unreached control](figures/wp3-dn-reach/dn_reach_readout.png)

**Two nuisance terms the pilot statistic carries.** The GPU step rounds differently run to run (its SD
on I is about a fifth of Delta on fresh runs, a third with the stored pilots, which sit 0.012 apart), and
the Poisson kick seed moves I by half to nearly all of Delta; the connectome's seed SD on the registered
statistic equals the K = 5 SESOI gap. The batch shape is not the cause of either. The grid added a third:
which rooms share a fold moves I by 0.03 to 0.05, more than the kick seed, so paired readings must share the
room order; and on its twelve rooms T4.2 hardly lowers N6's I minus I_ego (2%, against 30% on the sixteen),
so a condition entry read on a room subset is not the plan's. Records: wp1-gpu-step-spread.md,
wp1-poisson-seed-spread.md, wp3-oppoint-grid.md.

![Spread of I over nine Poisson seeds, connectome and one N1 instance](figures/E1_engine_gate/gpu-step-spread-c391143f66281030/seed_spread.png)

**Time scaling and the replication gate.** The measured front-end plus core latency is about 55 ms at
the medians (62 ms with the largest values), so s = 3 sits at the edge of the declared ceiling and s = 10
is out. The Shiu replication on FlyWire reproduces 144 of 164 predictions (0.878 against the 0.85 bar)
under Shiu's signs, a pass only with all 164 as the denominator, since 107 of them expect no response. On
the male CNS, with flywireType plus identical type names (decision 8), 158 of 164 predictions map and 132
of 158 reproduce (0.835, a pass at the 0.8 bar on the mapped set), with the directional subset at 40 of 57
(0.70); decision 16 keeps the gate as run. s = 1 is decided (decision 10).

![Latency ceiling for s = 1, 3 and 10 against braking deceleration, with the measured median and upper latencies](figures/E1_time_scaling/time-scaling-measured-20261010T191455/latency_ceiling.png)
![Coverage of the 164 Shiu predictions on the male CNS](figures/E1_shiu_malecns/83bce279641cf3bb/coverage.png)

## 3. What K means here

K is the number of independent null instances drawn per rung. The H1 test places the connectome against
the rung's distribution, so K sets what the comparison can say:

- **K = 2** (the sprint 8 pilot): machinery only.
- **K = 5** (the loop-room pilots and the closed loop; the T1 open-loop pilots at both drives): the rung's
  80th percentile is set by five draws, so the criterion is descriptive; it is enough to see where the cores
  sit at a point, and to measure the noise terms. The first T1 pilot took 11.8 h under the lock and 39 GB;
  the one at the sub-threshold point 19.3 h elapsed over seven starts on a shared card and 41.9 GB.
- **K = 19** (the rehearsal, decisions 4 and 15; the K = 19 pilot of decisions 53 and 58): estimation only,
  under the plan's own power rule. Its smallest p is 1/20 = 0.05, above the 0.025 of Holm's first step over
  two rungs, so no rung can be classed at K = 19 whatever the data (the note's section 3.2); it estimates
  Δ, the noise and condition entry. Its render conditions are in hand; it waits on the drive decision and on
  the pilot's write-and-drop change (section 4).
  A T1 step costs more than a loop-room step: 2.19 s per control step at sixteen rooms on a card shared at
  100% (0.505 s at 2 rooms in the smoke; 0.61 to 0.82 s on the nearly free card at night), against 0.40 s
  at 16 loop rooms on a free card; a free card is untimed, so the costing below is still the loop room's.
- **K = 99** open loop, and in closed loop the first 49 of N1 and the type-level rung (20 of the other
  rungs) by generator seed (docs/04 E2, registered): the ladder at 99 is built (structure only). The
  activity is not. Its smallest p is 0.01, so the test can reject; its power rests on the pilots' z at T4.2
  read against the plan's table (the note's section 3.2, z from K = 5 SDs, about 35% relative error). Per
  open-loop arm: N3c under 0.01 at drive A (z −0.99) and between 0.06 and 0.50 at drive B (z +1.77); N1
  about 0.50 at A (z +2.04) and above 0.99 at B (z +8.1). The H1 decision needs both rungs, so its power is
  bounded by N3c's: under 0.01 at A, under 0.25 at B. Δ sits at the 0.01 floor at both drives (the pilots
  give 0.0048 at A and 0.0016 at B). At the weekend's measured pace (computed here): the open-loop states
  cost about 41 s per instance and stream on the GPU (163 s per instance for the pilot's four streams over
  16 blocks, wp1-poisson-seed-spread.md), so about 4.5 GPU-hours per rung of 99 and about 13.5 for the three
  rungs and the connectome, plus about 3 hours of readouts, before the registered replay of 1,800 s per
  held-out condition (3.75 times the 16 blocks) and the other held-out conditions. The closed loop at
  K = 49 (about 40 GPU-hours and 320 GB for two rungs, wp3-closed-loop-k5.md) is parked. All of it is wasted
  if the drive, the tie rule or threshold, the type-level rung, the teacher's labels or the readout rule
  change afterwards.

## 4. Decisions this qualitative evaluation points to

Decisions 1 to 63 are taken (docs/decisions/pi-decisions-2026-10-12.md). What is open is the registration
note's section 7 (docs/decisions/registration-note-draft.md), on the dashboard and in the report
(docs/status/pi-report.md), not through the blocking prompt; nothing runs on the card before the PI's
answers.

- **The drive for the registration** (the note's section 2.2). A: decision 20's point with Shiu's kick at
  1 Hz, the plan's own drive form and the one point that passes the regime criterion as written at 19 per
  rung. B: decision 62's sub-threshold point under decision 58, which removes the clock-like kicks, fails
  the criterion by one N1 instance (10.5% out of band) and needs the dated amendment the note drafts. Or
  both recorded, chosen by the regime criterion. The pilots give the same null at both; Δ is at the floor at
  both; at K = 99 N3c's power is lower at A and N1's higher at B. Decision 58 stands until the PI says
  otherwise. The orchestrator recommends A for the registration, with B kept in the note as the sensitivity
  drive and the amendment as a declared change.
- **The note's other open items**, in one batch after reading the draft: whether Paper A proceeds with gates
  (b) and (c) carried as failing at either drive (decision 53, the D1 go condition not met as written);
  whether an outcome class, or docs/04 E3's wording, can rest on I minus I_ego when every core's raw I is
  below the constant predictor; whether condition entry reads N6 on raw I and on the full room set only;
  whether the formal D2 forecast runs on the stored K = 5 states before filing (about an hour of CPU); the
  jitter reference for the reach measure (one core block of card time per point); the connectome-dependent
  declaration of the drive change if B is chosen; and the pilot's write-and-drop change before any K = 19
  run (a small CPU sprint; the night's memory kill).
- **The loom-readout proposal** stays open and blocks nothing (loom-readout-proposal.md).
- **Parked, not open** (2026-10-19, 10:45): the five-arm batch with the stand-in's config and the teacher
  line's u_goal, DAgger, IL-GRU, the localisation readout, the demonstration and its asset download, package
  work. They come back only if the PI says so.

## 5. Novelty: what would be new, and can this be published

**What the plan claims as new** (docs/01 section 3.4, docs/03 section 12). Three things, none of which the
closest work does together (the table below is read from the plan's novelty matrix, not from the papers
themselves): (1) a frozen connectome core ranked against a pre-registered structure ladder
whose rungs share one frozen front end, one hashed input map and one readout rule, on simulated and real
robot sensor streams, with 99 instances per rung and a FlyWire replication; (2) a test of whether two
senses that enter through different neurons share one obstacle code in the DN pool (H2, not started); (3)
a real-robot replay benchmark with raw frames that ranks any feature substrate against structural nulls,
and the sim-to-real and onboard measurements of Paper B. The plan says plainly what is not claimed: being
first to run the male CNS, to put a fly connectome on a robot, to feed range sensors through one, or to
train a readout on a frozen core.

| Closest work | What it does | What it lacks that this plan adds |
|---|---|---|
| FLYNN (FlyWire, simulated robot) | trains all weights under the wiring mask; reports tolerance to texture change and blindness | the wiring is not frozen; one Watts-Strogatz control; no structural ladder; no real sensor streams |
| FlyGM (simulated fly) | message passing on the FlyWire graph; beats a degree-preserving rewire | unsigned, unit-weight nulls; a simulated fly, no robot; no real sensor streams |
| Kuklev (optic lobe, no body) | frozen flyvis, trained readout, pre-registered degree- and type-pair nulls, scored on two held-out tasks | the rewired part is the optic lobe, not the central brain; no body, no robot sensor streams |
| Kalajdzic (male-CNS echo state network) | memory capacity against four control wirings; found no wiring advantage | the targets are not robot commands read from the DN pool, and the rungs have no 99 instances [verify: the plan's own flag on Kalajdzic's inputs and controls] |
| Ommatid (physical hexapod) | the male CNS frozen with fixed DNs; pre-registered nulls | no task metric; the null re-derived the input map (a confound this plan removes) |

**What the evidence supports today.** Nothing registered, so no scientific claim yet: every number on
this page is a smoke, H1 is undetermined, and the primary statistic sits where its noise terms are as
large as the gap between rungs. The regime check passes at g_fe 0.05 under decision 20's relaxed
criterion, as a drive-alone pass, and gate (d) holds on the connectome; the loom gates (b) and (c) fail at
every point the criterion admits, with and without the scale factors, and are carried as failing
(decision 31), so the D1 decision point is not met as written for them and what Paper A does with that is
the PI's call. On the task side the teacher is safe but meets half its bar on a kinematic rehearsal, the first twin
batch reproduces that room by room (2 of 8 clean rooms arrive), and no arm has driven a T1 room. On T1
streams every core's readout keeps close to nothing at both drives and every gain tried while the front end
alone keeps about 0.2, and the connectivity tests place that null: not a reach deficit of the connectome
and not a readout-width artefact; the reached DNs carry little of the avoidance component, and the
connectome and N3c pass the same little. The registration note is drafted around this null (725 lines,
reviewed) and waits on the PI's reading and the drive decision; it is not filed.

**What could be published without H1, and as what.** The pipeline itself is contribution C1 in the
plan's table, and its column "stands if H1 fails" says "as a released tool": an open, versioned path from
male-cns v1.0 to a closed-loop controller with ladder generators and validators, a frozen hashed input map,
a CPU reference and a GPU step with measured parity, and run cards that hash inputs. The weekend added
method findings that belong with that tool or in Paper A's supplement (where the plan puts E1 and E2): the
GPU step's run-to-run rounding and the Poisson seed as nuisance terms of the pilot statistic, with costed
remedies (wp1-gpu-step-spread.md, wp1-poisson-seed-spread.md); the pSPL artefact where a lost camera
scores higher because the loop turns hard about half as often after arrival (wp3-closed-loop-drops.md);
the steer-wrap bug behind the pose residual (wp3-pose-check-bound.md); and, from the T1 work, a per-step
trace that showed a teacher failure to be the people rule looping at its yield cone
(wp2-yield-hysteresis.md). None of these is a claim about
the connectome. A first public package (an infographic, six plots and a video on perception, brain and
actuation) shipped on 2026-10-16 as a pilot-stage post that claims no result and shows the failing loom
gates; it shows no platform, and the demonstration video waits for a richer environment, parked since
2026-10-19 (docs/public/package-2026-10-16.md). The plan does not name a separate methods note, and it releases the pipeline only at the
Paper A preprint, with the repository private until then and nothing platform-related before the owner's
clearance (docs/01 section 11); an earlier tool or methods paper is possible but would need that rule
amended.

**What Paper A still needs, in order.** First the drive decision (A, B, or both; section 4) and the
answers to the note's section 7, then the note's filing with its D1 part (D1 note section 5: the drive and
grid, items 1 to 3, with decision 58's dated amendment if B; the tie rule and threshold, item 4; s, item 5;
the engine step and the seed rule, item 6; the loom controls, item 9; the type-level rung, item 10; the
mapping rule and denominators, item 11), with (b) and (c) carried as failing (decision 31) if the PI lets
Paper A proceed so (decision 53). Then the K = 19 pilot on T1 streams (D2, estimation only), its renders in
hand, after the pilot's write-and-drop change; one real pilot session (the robot sessions have not
started), then the Stage 1 registration (D2 note section 4); the open loop at K = 99 on simulated and on
real replay, with the FlyWire replication; H2 (E6-A) and the E7-lite robot runs; the real replay benchmark
with its clearance. Parked by the refocus, and so not next: the five-arm closed-loop batch (decision 24)
and with it the closed-loop criterion at K = 49; its arms are in code and none has driven, under a teacher
whose gap to its bar the twin confirms (decision 37).
The plan's submission target is the end of July 2027 (docs/01 section 1). Every outcome class is written
up by design: above both rungs, above N1 only, significant but under the SESOI, equivalent within it, or
inferior with N4 and memory capacity as the diagnosis, each with its abstract skeleton (docs/01 section
11). What the T1 pilots forecast, a forecast and not a result (the note's section 3.3; the formal D2
forecast has not been run on them): N3c unresolved, since the connectome's gap to it flips sign with the
drive (−0.007 at A, +0.020 at B) and the nuisance terms are larger than Δ; N1 above at face value
(+0.018 at A, +0.029 at B, the connectome above all five instances in every condition) or unresolved under
the nuisance terms, with both of its terms below the constant predictor; H1 as a whole not confirmed. Since
the front end alone does not beat the cores by more than Δ at T4.2, the plan's wording "the core transmits
front-end information with rung-dependent loss" applies, and the likely skeleton is the rung-wise one
("exceeds degree-level structure, not type-level") or the unresolved one. An equivalence is a null result
with an effect bound, which the field's recent null results (docs/01 section 3.2) make worth publishing,
but only with the gates passed first.

**How to review qualitatively.** The movies above and under "Latest animations" are the raw material;
every MLflow run without a `pi_review` tag is in the review queue on this page; the per-room tables are in
the scores directories named in the records.
