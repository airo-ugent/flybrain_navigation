# PI decisions of 2026-10-12 (Monday morning Q&A)

Status: **decisions taken by the PI; not yet the OSF Stage 1 registration.** They replace the stand-ins the
weekend ran on (docs/status/weekend-summary.md, docs/decisions/d1-note-draft.md section 5,
d2-note-draft.md section 4). Each item names the sprint that implements it and what it costs. The
registration note is drafted after the K = 19 rehearsal (item 4) reports.

| # | Decision | Chosen | Implements |
|---|---|---|---|
| 1 | Drive and operating point (D1 item 1) | Keep the Poisson drive and the registered criterion (80% of superclasses in the 0.5 to 5 Hz band, under 1% above 100 Hz). Run a short sweep of g_fe and the Poisson gain with the front end on at 19 per rung on the deterministic step (about 2 GPU-hours); register the first passing point. If none passes, come back to the PI with the grid. | sprint 24 |
| 2 | Type-level rung (D1 item 10) | N3c stays. Its 90% edges-changed check is made relative to the maximum its block structure permits (computed per instance from the block sizes); the check and the floor are both reported. No regeneration. | sprint 23 |
| 3 | Engine step and seed (D1 item 6, D2 item 7) | The deterministic uncompiled GPU step becomes the engine option (bit-reproducible at any batch shape, about 2x the state time). One registered Poisson kick seed per run, a registered nuisance factor; its SD is reported from a 9-seed sweep on the connectome and one instance per rung at the registered point. | sprint 23 (engine), sprint 24 (sweep) |
| 4 | K for the first registered open-loop run | K = 19 per rung as a rehearsal at the registered point (gates, noise terms, replay lengths), then the registered K = 99. | sprint 27, then the K = 99 campaign |
| 5 | Replay length and the readout source (D2 item 7) | Replay per rung by the reliability rule with the 5,400 s cap; the closed loop takes its readouts from the pilot at the registered point. | sprint 25 (pilot script), sprint 27 |
| 6 | Closed-loop score (D2 items 6 and 7) | pSPL stays as registered, but the episode ends at goal-region arrival so the after-goal path no longer counts; a goal-controller-only arm (no readout) joins every batch as the floor. The chain is rerun under the new scorer. | sprint 25, chain rerun in sprint 27 |
| 7 | Loom gates (D1 item 9) | Gates (b) and (c) stay. The receding disc is energy matched as the translating disc is; the giant fibre is scored as a rate change over its background baseline; MDN likewise. Then the 30-trial run at the registered point. | sprint 23 (stimuli, scorer), sprint 26 (run) |
| 8 | Male-CNS replication mapping (D1 item 11) | flywireType plus identical type names (158 of 164 mapped). The 0.8 bar is scored on the mapped set; the directional subset is reported beside it, as on FlyWire. Then the gate run. | sprint 24 |
| 9 | Storage | The inventoried cleanup groups and the superseded run directories named in the records may be deleted, each path listed to the PI once before deletion. | orchestrator, 2026-10-12 |
| 10 | Time scaling (D1 item 5, D2 item 1) | s = 1. The latency definition (time to half of the final pooled change, paired grey control) and the measured values are the registered method; s = 3 is revisited after the real latency chain is measured. | registration note |
| 11 | Remaining stand-ins (D1 item 4 and the units row) | ties_fixed, no synapse threshold, histamine excitatory, units off become the registered values. The unit variants stay an E1 sensitivity row. | registration note |
| 12 | Working mode this week | Unattended sprint loop with one summary per day on the status page; the PI answers only the decisions the runs raise. | orchestrator |

## Sprint queue this implies (each followed by its quality pass)

1. **Sprint 23**: the deterministic uncompiled GPU step as the engine option with parity and tests; the
   block-relative change check for N3c; the loom-gate controls (energy-matched receding disc) and the
   background-baseline scoring of the giant fibre and MDN. CPU except the parity check.
2. **Sprint 24**: the front-end-on sweep at 19 per rung on the deterministic step and the operating point
   it gives; the male-CNS replication gate under the mapping rule.
3. **Sprint 25**: the closed-loop batch runner ending at goal-region arrival with the goal-only arm and
   the registered seed; the pilot script's per-rung replay rule; the regime and gate configs at the
   registered point.
4. **Sprint 26**: at the registered point, the regime check at 19 per rung, gates (a) to (d) at 30
   trials, the 9-seed sweep, the ladder report with the block-relative check; the registration note draft.
5. **Sprint 27**: the K = 19 rehearsal: the open-loop pilot with ego streams and per-rung replay, the D2
   statistics, the closed loop at K = 5 under the new scorer (descriptive); the summary for the PI.

Every number stays a smoke until the registration note is filed.

## Decisions 13 to 16 (2026-10-12, 17:40, batched after sprints 23 and 24)

| # | Decision | Chosen | Implements |
|---|---|---|---|
| 13 | The operating point (item 1's outcome) | The sweep's point is accepted: g_fe 0.0125, Poisson gain 0.06875 mV, rate 1 Hz, deterministic step. The two caveats (VPNs about 5 Hz against the old 30 Hz target; the drive plus front end pass by themselves there) go into the registration note and beside every regime row. | sprints 26 and 27 run at this point |
| 14 | N3c as the type-level rung (item 2's outcome) | N3c stays. Its validity is the 30% floor; the absolute changed share, the block cap and the chance level are reported together; the 90% edges-changed rule is no gate for type-level nulls (N1 keeps it). No new run. | records and the registration note |
| 15 | The K = 19 rehearsal budget (amends item 5 for the rehearsal only) | The rehearsal runs at 1,800 s of replay for every rung; the per-rung reliability rule with the 5,400 s cap applies from K = 99, with the noise SDs the rehearsal gives. | sprint 27 |
| 16 | The male-CNS replication gate (item 8's outcome) | Kept as run: Shiu's drive form with no background and the soma-side-else-root-side rule; the spread of activity under that drive (about a quarter of the core active) and the directional subset (0.70) are reported beside the pass (0.835 on the mapped set). | record and the registration note |

Orchestrator rulings after sprint 25 (17:50): the deterministic step at 16 rooms needs 10.3 GB, above the
10 GB share, so the closed-loop batch runner's own-memory check moves to 12 GB (the card's other user
holds about 76 of 98 GB; the hard rule stays GPU 0 only and under the free memory); the K = 19 rehearsal at
1,800 s needs 60 distinct scene blocks and only 16 exist, so sprint 26 renders three more 16-room twin
batches with their ego renders (new room seeds) before the pilot; the 9-seed sweep needs a pilot at the
registered point, so it moves after the K = 19 pilot. Open for the PI (next batch): the episode-end
radius (the carrot's 0.3 m, implemented, or the 0.5 m success radius) and whether progress snaps to the
route's end at arrival.

## Decisions 17 to 19 (2026-10-12, 18:45, batched after sprint 25)

| # | Decision | Chosen | Implements |
|---|---|---|---|
| 17 | Storage for the 1,800 s rehearsal (about 205 GB more: three twin batches, their caches, the K = 19 states) | Postponed: a team member is checking a data hard drive the project can use; to be picked up on Wednesday 2026-10-14. Until then no new twin batch and no K = 19 states; the work that fits under the 400 GiB line goes first (the regime check and gates at the decided point, the registration note draft, the closed-loop chain at K = 5 under the new scorer, a small reference pilot and the 9-seed sweep). | sprints 26 and 27 reshaped; the K = 19 rehearsal after Wednesday |
| 18 | The episode-end rule (decision 6's form) | Episodes end at the scorer's 0.5 m goal radius, and progress snaps to the route's end at arrival, so pSPL measures path efficiency only. Decided on the plan's definition, not on the preview. | sprint 26 (runner and scorer), rescore of the smoke |
| 19 | The closed-loop GPU share | The orchestrator's 12 GB ruling is confirmed: 16 rooms per batch on the deterministic step; the runner still refuses if the card's free memory would drop under 2 GB. | in place since the quality pass after sprint 25 |

Reshaped queue: sprint 26 = the 0.5 m end rule with snapped progress and the rescore; the regime check at
19 per rung and gates (a) to (d) at the decided point; the ladder report under decision 14; the
registration note first draft. Sprint 27 = the closed-loop chain at K = 5 under the new scorer (24
batches); a small reference pilot at the decided point (connectome plus the seed-0 instances) and the
9-seed sweep on it. Sprint 28 (from Wednesday, after the disk) = the three twin batches with ego renders
and the K = 19 pilot at 1,800 s with the D2 statistics.

## Decisions 20 to 23 (2026-10-13, 08:00 to 08:30, batched after sprint 26)

| # | Decision | Chosen | Implements |
|---|---|---|---|
| 20 | The operating point against the gates (sprint 26's first question) | **The regime criterion is relaxed and the point moves to g_fe 0.05** (the old stand-in's value, VPNs about 18 Hz): the band becomes 0.5 to 10 Hz for every superclass (80% in band kept) and the bar on neurons above 100 Hz becomes 2%. Chosen from a table scored on the stored sweep rates at 0.06875 mV, 1 Hz: this form passes all ten networks at g_fe 0.035 and 0.05 (connectome at 0.05: 22 of 25 in band, 1.65% above 100 Hz; the VPN and efferent-ascending superclasses stay out of band at 18 and 23 Hz); the bar alone or the band alone leaves the connectome failing at 0.05. The relaxation and its reason (the gates and the registered criterion pull apart along the visual gain) go into the registration note. Sprint 27 reruns the regime check at 19 per rung and gates (a) to (d) at the new point on the deterministic step before anything else runs there; the per-superclass form (sensory-like superclasses to 30 Hz) was offered and not taken. | sprint 27, first; code: band in the configs, bar in `flybrain/core/criteria.py` |
| 21 | The pSPL reference length (sprint 26's second question) | The plan's definition: the shortest free-space path on the floor plan to the edge of the 0.5 m goal region (docs/04 1.8, docs/05), the straight line as the stated approximation where no plan exists; progress is the share of that reference closed; the episode ends at 0.5 m; no snap. Decision 18's snap is withdrawn. | sprint 27 (scorer and runner), then the chain rerun |
| 22 | Gate (c) scoring | Keep the 2 SD margin and the 300 ms window; drop the one-spike floor; score MDN on its population mean rate change over its baseline, as the giant fibre. Stated in the note before the gate rerun. | sprint 27 (scorer), with the gate rerun of decision 20 |
| 23 | Which I the condition-entry rule reads | I minus I_ego, as E3 defines I_deg and I_nom; stated in the note. Raw I stays secondary. | registration note; the D2 statistics |

The PI's answer to the fifth question (the real robot) was not a date but a direction: *"I would like to
see first the full flow on simulation in a realistic setting. What would be a pragmatic baseline to compare
with? Don't we need navigation as well? [three references] The high level pragmatic picture is not yet
clear and should be [the] aim."* The references: He et al. 2026, "A comprehensive review of brain-inspired
navigation", ACM Computing Surveys 58(8); Antonelo, Schrauwen and Stroobandt 2008, "Event detection and
localization for small mobile robots using reservoir computing", Neural Networks 21(6); Chahine et al.
2023, "Robust flight navigation out of distribution with liquid neural networks", Science Robotics 8. The
orchestrator answers this in docs/decisions/pragmatic-picture-2026-10-13.md and on the dashboard, and puts
the aim to the PI as the next batched question; the sprint 27 items that depend on the task design (the
chain under the new scorer, the reference pilot, the seed sweep) wait for it; the regime and gate rerun of
decision 20 does not.

## Decisions 24 to 26 (2026-10-13, 09:10, on the pragmatic picture)

| # | Decision | Chosen | Implements |
|---|---|---|---|
| 24 | The aim of the simulation campaign (docs/decisions/pragmatic-picture-2026-10-13.md) | **The full T1 flow in the twin with five arms and three numbers**: the plan's T1 (10 to 25 m start to goal with a planner carrot and walking people, 90 s), nominal and camera loss; arms u_goal alone, N6 (front end only), N5 (random core), the connectome and IL-GRU at matched parameters, Nav2 as the reference line; success rate, pSPL under decision 21 and contacts per episode. A localisation readout (Antonelo's task: where am I, from the DN state history) runs beside it as a cheap open-loop diagnostic against N5 and N6. Navigation inside the brain (X4) is deferred until the T1 flow runs. The registered H1 statistic stays the paper's test; the T1 flow is the demonstration and the proxy-validity check. | sprints 28 to 30 (scene set, planner and teacher; DAgger readouts, IL-GRU, N6 and Nav2 arms; the five-arm batch at K = 5 and the localisation readout), then the K = 19 rehearsal on T1 streams |
| 25 | The scene set | Parametric rooms per docs/04 1.4: office, laboratory, corridor and home-like layouts from the registered T1 distribution (10 to 30 obstacles, up to six walking people, disjoint training and evaluation layouts). No asset dependency. | sprint 28 |
| 26 | Wednesday's twin batches | They render the T1 scenes once sprint 28 has them; the K = 19 rehearsal runs on T1 streams one sprint later than planned. No further batch of the loop room. | sprint 28 (after the disk) |

Queue after these decisions: sprint 27a (running) = decisions 20 to 22 with the regime check and gates at
the new point; sprint 28 = the T1 scene set, the grid planner on the floor plan, the teacher with its quality
bar, then (from Wednesday, after the disk) the three twin batches on T1 scenes with ego renders; sprint 29 =
DAgger readouts per instance, the IL-GRU, N6 and Nav2 (or declared stand-in) closed-loop arms; sprint 30 =
the five-arm batch at K = 5 under decision 21 (the first full-flow figure), the localisation readout; then
the K = 19 rehearsal on T1 streams, the reference pilot and the seed sweep, and the registration note on
the T1 task. The chain rerun on the loop room is dropped.

## Decisions 27 to 30 (2026-10-13, 17:20, the evening batch after sprints 27a to 28d)

| # | Decision | Chosen | Implements |
|---|---|---|---|
| 27 | Gates (b) and (c) at the decided point | **Fit the per-instance scale factors on D1 stimuli (docs/01 5.9), never on task data**, on the connectome and one instance per rung, and rerun gates (b) to (d) under decision 22. If (b) and (c) still fail, the other branch (another readout) comes back to the PI as a plan change. About 1 GPU-hour for the fit (estimate) plus the 17-minute gate rerun. | sprint 29a |
| 28 | The corridor stand-off (robot and person cannot pass at the bar's 0.5 m in sections under about 2.5 m) | **People's paths stay out of sections narrower than 2.6 m**: narrow passages stay in the rooms, walkers' paths avoid them, so no head-on meeting where passing is impossible. A scene value ([design], registered with the note in October). Backing off (the person turns back, or the teacher reverses) was offered and not taken for now. | sprint 29a (scene rule, the bar rerun on the same 24 rooms) |
| 29 | The T1 scene values | **Accepted as the working set**, as proposed in experiments/E3_closedloop/t1_scenes.yaml: footprints 12 to 18 by 8 to 12 m, paths 10 to 25 m (the spread leans short, median 13.8 m), 10 to 30 clutter items with half within 1 m of the route and a clutter-free corridor of 0.58 m each side of it, 1 to 6 walkers at 0.5 to 1.4 m/s (rooms with nobody left out), a 1.2 m minimum passage (a stand-in until the protective-field set is read), people that yield within 1.5 m and walk round at 0.5 m, a teacher that passes a standing person (under 0.1 m/s) at 0.5 m instead of its 0.8 m social distance. Registered only with the note; any value can change before then. | the configs stay as they are |
| 30 | Two small ones | The floor-plan chain y_free keeps the driven robot's stall recovery (docs/05 6.4 to the letter; wp2-teacher-clutter.md open question 4 closed). The teacher's labels read the recorded people velocities so the label reproduces the driven command at step 0 (wp2-people-pass.md rule 3) is accepted as the contract. | records and the note |

Queue after these decisions: sprint 29a = walkers' paths off sections under 2.6 m and the bar rerun (CPU);
the scale-factor fit on D1 stimuli and the gate rerun (GPU 0, about 1.5 GPU-hours); then sprint 29 =
DAgger readouts per instance, the IL-GRU, N6 and Nav2 arms; Wednesday (after the disk) the three T1 twin
batches with ego renders, timed first on a free card; sprint 30 = the five-arm batch at K = 5 under
decision 21 and the localisation readout; then the K = 19 rehearsal on T1 streams and the note.

## Decisions 31 to 33 (2026-10-14, 08:05, the morning batch after sprint 29a)

| # | Decision | Chosen | Implements |
|---|---|---|---|
| 31 | The loom gates after the scale factors (decision 27's outcome: (b) and (c) fail held out on every instance; the connectome's (d) survives) | **Carry (b) and (c) as failing and keep the campaign moving.** The D1 decision point (docs/01 section 10) is not met as written for the loom gates; the registration note carries them as failing with the fit's record (D1_scale_factors/feacfbdb4cdbf1d4, D1_gates_bcd/6aa9e69e1c0dfb5a). The orchestrator writes a one-page readout proposal (LC4's suppression; LPLC2 against the recede by another statistic) for the PI to judge separately; it does not block the T1 flow. A larger fit was offered and not taken. | sprint 29b (the proposal and the note rows); no GPU |
| 32 | The teacher's remaining stand-offs | **The teacher routes round a standing person**: a person slower than V_STILL enters the teacher's own cost-to-go field as occupancy with the pass clearance; the carrot stays the floor-plan planner's, so y_free is untouched (a teacher cost setting, not a method change; the label hash changes, smokes only). Plans with no walkable section keep zero walkers, so the corridor family keeps its narrow corridors. Backing off was offered as the next step if the bar still fails. | sprint 29b (CPU, the bar rerun on the same 24 rooms) |
| 33 | Storage (decision 17's pick-up) | **Not yet: the 400 GiB line stays and the data drive is awaited.** No new twin batches and no K = 19 states until it arrives; the CPU work continues. Raising the line on the root disk (885 GB free) was offered and not taken. | orchestrator |

Queue after these decisions: sprint 29b (CPU) = the standing-person routing and the bar rerun; the readout
proposal; the note rows for (b) and (c) as failing. Then sprint 29 = DAgger readouts per instance, the
IL-GRU, N6 and Nav2 arms (CPU where possible; the DAgger rollouts need the twin and wait for the disk
if they need new batches). The three T1 twin batches, the K = 19 rehearsal and the five-arm batch wait
for the drive (decision 33).

## Decisions 34 and 35 (2026-10-14, 16:55, the evening batch after sprint 29d)

| # | Decision | Chosen | Implements |
|---|---|---|---|
| 34 | Backing off (decision 32's named next step) | **Go, on both sides**: the teacher reverses along its own trail, bounded, when stalled with the way sealed in view (its stall recovery already allows reversing to 0.2 m/s), until the way round is in view; a person whose detour fails turns back after a longer wait; the yield cone is anchored where the person first yielded, and the wait time is kept for a person standing on their path (the two rule gaps the trace and the quality pass found). A new label hash (smokes). | sprint 29e (CPU), the bar rerun on the same 24 rooms |
| 35 | The clutter band beside the route (4 rooms open only through it) | **Leave it until backing off has run**; decide on what remains after the next rerun. Widening the clutter-free corridor to the robot plus a person was offered and not taken. | after sprint 29e |

## Decisions 36 to 39 (2026-10-15, 08:05, the morning batch after sprint 29e)

| # | Decision | Chosen | Implements |
|---|---|---|---|
| 36 | The two safety guards sprint 29e added beyond decision 34 (a back-off stops when its held command would hit occupancy or a person; a person turning back keeps pass_m from the robot on every step) | **Acknowledged, both.** Safety rules on existing clearances, not new behaviour. | nothing to rerun |
| 37 | The teacher after 29e (its back-off freed no room: the stall recovery's slow-speed test flickers; the sampler re-enters the stand-off) | **Stop tuning on the rehearsal at 12 of 24.** The first twin batch after the drive shows the gap to the bar; the hold-back and window-counted rules were offered and not taken. The teacher's constants are as committed in 29e (label hash prefix b410a5331f6a5881, rule version 2). | the arms next; the bar stays unmet and is said so |
| 38 | The clutter band beside the route (6 of the 12 failures open only through it) | **Leave it.** Those rooms count as failures of the task; the arms are compared on the same rooms. Widening the corridor and lowering the near-path share were offered and not taken. | nothing |
| 39 | The data drive (decision 33) | **Not yet; keep waiting.** CPU sprints only, the arms as far as stored batches allow; nothing on the GPU; the 400 GiB line stays. | the twin batches, the five-arm batch and the K = 19 rehearsal wait |

## Decisions 40 to 42 (2026-10-15, 12:05, on the data drive's arrival)

The team's data drive is mounted at /data (15 TB ext4 on a spinning disk, about 250 MB/s sequential, shared
with other users; ours under /data/fwyffels/flybrain). Decision 39's wait is over.

| # | Decision | Chosen | Implements |
|---|---|---|---|
| 40 | Freeing the shared SSD | **Move the set-aside and stale loop-room data to the drive and leave symlinks**: derived/frontend_cache (98 GiB), twin_batches (63 GiB), closed_loop_batch (48 GiB), openloop_pilot (15 GiB), closed_loop (5.6 GiB) are copied to /data/fwyffels/flybrain/archive/derived/, verified by checksum, then removed from the SSD with a symlink in their place so every recorded path and config still resolves. About 230 GiB freed. | the orchestrator, today |
| 41 | Where new large outputs go | **The drive, through those symlinks**: twin batches, front-end caches, closed-loop batches and pilot states land on the drive; raw, cache, ladder, figures and logs stay on the SSD; the 400 GiB SSD line stays as a courtesy to the other users. | from the first T1 batch |
| 42 | The GPUs (both cards hold about 91 GB of 98 GB from another job's two vLLM workers; about 6 GB free each) | **Wait and poll**: check hourly; launch the sixteen-room T1 timing batch on GPU 0 under the 12 GB share as soon as 20 GB is free; CPU sprints meanwhile. | the loop's hourly check |

## Decisions 43 to 46 (2026-10-15, 16:20, the evening batch after sprints 30a and 30b)

| # | Decision | Chosen | Implements |
|---|---|---|---|
| 43 | The Nav2 line of the five-arm T1 figure (docs/decisions/nav2-standin-proposal.md) | **B plus C**: a declared stand-in `nav2_standin`, the frozen teacher's MPPI chain driven online from the lidar scan and the floor-plan carrot with people seen only as scan occupancy, named and worded as a stand-in and never as Nav2; beside it, C, the privileged teacher's own driving scored on the same rooms. The real Nav2 line stays owed on the research computer. | sprint 30c (CPU): the arm class and a test; the teacher-driven batches scored by the same scorer |
| 44 | The batched runner's people | **The runner adopts the teacher's yield rule** (sim/scenes/people.py unchanged), so every arm and the DAgger states see the people the labels were made with; before the first T1 batch. | sprint 30c (CPU) |
| 45 | DAgger readings | **Confirmed**: 20 episodes per fitted readout per round; the target y minus the bundle's fixed law, not refitted; held-out conditions refused, the seen set declared by name in the run config (prefix T4.S); the N6 and IL-GRU state stays under the streams' dn_hz key with the kind in the manifest. | sprint 30c: the seen set in the run config |
| 46 | The localisation readout's definition (wp3-localisation-readout.md) | **Accepted as the working set**, with route quintiles added as a class target and the diagnostic reported as the gain over the clock; it runs on the first T1 open-loop pilot. | sprint 30c (CPU); the diagnostic after the pilot |

## Decisions 47 to 50 (2026-10-16, 09:00, on the publishable package's disclosure review)

| # | Decision | Chosen | Implements |
|---|---|---|---|
| 47 | The twin's ego camera frames show robot parts beyond the base shell | **Paint them out with the eye mask** (a display mask built from the frames, since the repository holds no measured body mask); the room, people and clutter stay. | every public video and still |
| 48 | The simulator's product name in title cards | **Omit it** ("digital twin"); it may be named in the post text. | the demonstration video and storyboard |
| 49 | The eye-column overlay on a camera frame (from the private calibration) | **Drop it**; keep the eye lattice by viewing direction from the public eye map. | the insights video and the perception still |
| 50 | The "proper environment" for the demonstration video | **Hold the demonstration video for a richer render**: the parametric test rooms (checker walls, box clutter, capsule walkers) are not what the PI wants published as the environment. The rest of the package ships at 10:30; the demonstration follows once a card has 20 GB free and scene assets (textured floor and walls, furniture props, person models) are placed in the twin as a visual skin that leaves the scene distribution unchanged. The current cut is kept as an internal preview. | a twin-assets sprint when a card frees; the package README |

## Decisions 51 and 52 (2026-10-16, 09:50, on the richer environment for the demonstration)

| # | Decision | Chosen | Implements |
|---|---|---|---|
| 51 | Assets for the twin's visual skin (offline the twin has only procedural textures, box-and-cylinder props and a grey mannequin walker) | **Download assets first**: the PI or a colleague places CC0 furniture, material and person packs (or NVIDIA packs the PI clears) under /data/fwyffels/flybrain/assets; the orchestrator maps them into the skin (geometry, people's paths, scans and contacts stay bit-identical, proved by the CPU tests and the plain-versus-skin GPU check) and renders when a card is free. | the assets folder with a README of what is needed; the skin sprint after the download |
| 52 | Which controller the demonstration films | **The teacher now, an arm later**: the first cut with the teacher as the driver (captioned as the label source, since it reads scans and never pixels); a second cut with the connectome arm once the five-arm batch exists. | the demo render after decision 51 |

## Decision 53 (2026-10-16, 11:50, on priorities after the package)

| # | Decision | Chosen | Implements |
|---|---|---|---|
| 53 | Priorities after the publishable package | **Experiments first**: the card goes to the T1 data and the open-loop statistic, not to polish. After the timing batch: the T4 camera-loss batch and the ego re-render tonight; the K = 5 open-loop pilot on T1 streams (the connectome against N5, N1 and N3c; I minus I_ego per instance) with a table and figure early next week; then the K = 19 pilot (D2), the closed-loop five-arm batch for the proxy-validity check, the registration note, and the confirmatory K = 99 run. The demonstration's richer environment waits for the asset download and takes no card time. Open for the PI before registration: whether Paper A proceeds with the loom gates (b) and (c) carried as failing. | the queue from today |

## Decisions 54 to 57 (2026-10-16, 16:45, the evening batch after the first twin batch)

| # | Decision | Chosen | Implements |
|---|---|---|---|
| 54 | The twin's episodes after a stall (five of six failed clean rooms hover 172 s, 27% of the clean episode time) | **Keep the plan's 90 s episode for every batch**, so every arm sees the same episodes as the teacher. | nothing |
| 55 | DART noise near standing people (the one contact in sixteen rooms) | **Leave DART as the plan has it**; the contact is recorded as what DART does; the arms' batches show whether it recurs. | nothing; the record |
| 56 | The post-hoc GPU checks read whole-card totals | **Per-process memory, the same 12 GB share as the bar.** | sprint 30e (CPU) |
| 57 | The lighting (T4.7) and held-out texture (T4.8) renders for the K = 19 pilot | **Run them the next two nights after the K = 5 pilot**, one render batch and its ego render per night on whatever the card allows; their pose repeatability against the nominal batch is checked first, since a T1 render condition is a re-drive. | tonight and tomorrow night, under the lock after the pilot |

## Decisions 58 to 60 (2026-10-19, 10:20, the morning batch after the K = 5 T1 pilot; asked 2026-10-17 08:00, answered after the weekend)

| # | Decision | Chosen | Implements |
|---|---|---|---|
| 58 | The drive model after the K = 5 pilot (every core near zero information; each 1 Hz Poisson kick fires its neuron; no other gain or drive point passes decision 20) | **A sub-threshold background**, a plan change: kicks scaled below threshold or a constant sub-threshold current, so the background depolarises without firing; then the regime check (decision 20's criterion, 19 per rung) and gates (b) to (d) at the new point, then the K = 19 pilot. Afferent-only drive (the plan's listed fallback) and the K = 19 pilot at the current point were offered and not taken. | sprint 31 (CPU: the drive option), then a GPU day for the regime check and the gates, then the K = 5 read on the twelve rooms before K = 19 |
| 59 | Which T4.7 is H1's lighting condition | **dim-warm, as rendered** (night 1's batch 20261017T003502Z and ego 20261017T012448Z). | nothing further |
| 60 | The ridge readout's λ grid | **Keep the plan's grid (1e-4 to 1e4) for the pilots and the registration; report the wide grid (to 1e6, one λ per output) beside it as a sensitivity in every pilot record.** | the pilot records |

## Decisions 61 and 62 (2026-10-19, about 16:45, the evening batch after the sub-threshold day)

| # | Decision | Chosen | Implements |
|---|---|---|---|
| 61 | What runs after the null at both drive models (the twelve-room read at kick 0.5 × 20 Hz repeats the old point: raw I connectome −0.057, N3c −0.064, N5 −0.145, N1 −0.154, N6 0.202; I − I_ego 0.054, 0.068, 0.027, 0.016, N6 0.070; options: (A) the full K = 5 pilot at the point overnight, (B) the CPU connectivity test first, the orchestrator's recommendation, (C) stop and write the null into the amendment and note) | **A: the full K = 5 pilot at the sub-threshold point overnight** (connectome, seeds 0 to 4 of N5, N1 and N3c, N6; sixteen rooms; nominal and T4.1 to T4.3 with the ego re-renders): the complete five-arm table at a drive without clock noise; about 12 h on a quiet card, 25 to 35 h shared as today; about 40 GB on the drive. | experiments/E3_openloop/subthreshold/pilot_t1_k5_ego_f05_r20.yaml, launched 2026-10-19 16:54 |
| 62 | The sub-threshold point of record (0.5 × 20 Hz passes decision 20 at 2 per rung, fails at 19 per rung by one N1 instance: 17 of 19, two at 19 of 25) | **Record it with the caveat**; no neighbour sweep, since the read says the point does not change the result. | docs/decisions/wp3-subthreshold-point.md |

## Decision 63 (asked 2026-10-20 12:50, answered 2026-10-22 about 09:40, the midday question after the K = 5 pilot at the sub-threshold point)

| # | Decision | Chosen | Implements |
|---|---|---|---|
| 63 | The path after the null at both drives (the K = 5 pilot at kick 0.5 × 20 Hz repeats the old point's null on sixteen rooms: raw I negative for every core, N6 0.22; I − I_ego connectome 0.060, N3c 0.063, N5 0.017, N1 0.018, N6 0.074; only T4.2 enters; options: (1) the registration note around the null now, (2) the CPU connectivity test first, (3) the plan amendment first) | **(2) the CPU connectivity test first, then the note**: is the set of DNs the scene reaches nested across gains, and do the unreached DNs sit further from the VPNs in the graph; no card time until it has spoken. | sprint 32 (CPU), launched 2026-10-22 09:50 |
