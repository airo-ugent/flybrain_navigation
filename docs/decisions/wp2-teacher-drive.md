# WP2: the teacher drives the T1 batches (2026-10-13, sprint 28)

Status: **a smoke, not a result.** Nothing here is registered; every number stays a smoke until the
registration note is filed. Implements PI decision 24 (the T1 flow) for docs/04 sections 1.4 and 1.5:
T1 episodes are teacher-driven, 90 s, and end at the goal region or a contact. No Isaac run in this task
(the Smoke task runs two rooms next); the figures below are from the old batches' manifests and a CPU
kinematic rehearsal.

## What changed

| Path | Lines (before, after) | What |
|---|---|---|
| `flybrain/teacher/drive.py` | new, 67 | `Driver` (per environment: floor plan, MPPI chain, seed, DART flag; `step` gives the driving command and the clean label y), `noised` (the noise schedule), `people_states`, `end` (the end rule) |
| `sim/tasks/t1_batch.py` | 732, 832 | the scripted drive replaced by the teacher; T1 rooms from `sim/scenes/t1.py` (`draw(env_id, episode_seed, condition)`), route and carrot from `sim/scenes/route.py` (`of_room`, `Carrot`); end rule in the loop; manifest `teacher` block; `--ego` re-renders episodes of different lengths |
| `scripts/teacher_quality_bar.py` | new, 103 | the docs/04 1.5 bar on a batch, clean and DART-noised episodes apart; reported, not enforced |
| `tests/unit/test_teacher_drive.py` | new, 124 | 7 tests without Isaac: noise schedule, noise moves the drive and not the label, DART SD, end rule, people states, the teacher reaching a goal round clutter it sees only in the scan (synthetic room), offline labels reproducing the driven y exactly |
| `tests/unit/test_teacher_quality_bar.py` | new, 64 | 2 tests on a synthetic batch |

### The loop (per 20 ms control step, every environment)

1. Observe: four fisheyes, both scans, sonars, pose (as before).
2. People: ground-truth positions at t and t - 20 ms from their paths (velocity by backward difference).
3. Clearances to walls, clutter and people (bumper outline, `safety.clearance`) and the carrot
   (`route.Carrot` on the room's route: carrot, progress).
4. Teacher: floor plan plus the off-plan scan hits as occupancy, people, carrot, measured twist; MPPI
   (1,024 samples, 2 s) gives y; odd environment ids drive with `mppi.dart(y, seed, k)`.
5. End rule (`drive.end`): contact first, else within `navigation.GOAL_M` = 0.5 m of the goal; that step is
   the episode's last recorded one. Ended environments brake to a stand (zero command, nothing recorded);
   the loop stops when every environment has ended, else at 90 s.
6. The command passes `hmc.saturate`, `hmc.hm_c`, `hmc.smooth` as the scripted drive did, then the IK.

Streams per episode: the old names without the script's `label`/`labels`, plus `y` (clean label),
`carrot`, `progress`, `goal`, `ended_by`, `episode_seed`, `route` (route.of_room). The manifest's
`teacher` block holds `seed`, `noise`, `ended_by`, `end_t`; the batch parameters hold the teacher
parameters (`labels.PARAMS`), the DART SD, the noise schedule and the end rule.

### Where the scripted drive of sim/tasks/commands.py stays

`t1_batch.py` no longer uses it. It stays for: `sim/scenes/variants.py` (the old loop rooms place clutter
and people round its ideal path; tests `sim/tests/test_twin_batch.py`), `sim/tasks/t1_episode.py` (the
single-episode runner and its records 20261007T172536Z and 20261008T180823Z), `sim/tasks/closed_loop.py`
and `sim/tasks/rl_env.py` / `closed_loop_batch.py` (the old rooms' routes via `ideal_path`),
`sim/tests/test_twin_scene.py` (`command`, `EPISODE_S`). `CONTROL_PERIOD_S`, `PHYSICS_DT_S` and
`CommandDelay` are timing constants, not the script.

## Values proposed for the PI (none registered)

| Value | Proposed | Where | Note |
|---|---|---|---|
| DART noise | Gaussian, SD 20% of the command range: (0.08 m/s, 0.4 rad/s) | `mppi.DART_SD` (existing) | docs/04 1.4 "design"; range = (V_CAP, 2 OMEGA_MAX), OMEGA_MAX 1 rad/s is a placeholder |
| Noise schedule | odd environment ids (half of an even batch) | `drive.noised` | alternatives: a seeded half per batch |
| Teacher seed | the episode seed | `t1_batch.drivers` | so a relabel needs no extra seed record |
| End rule | contact, else 0.5 m from the goal, else 90 s | `drive.end`, `--seconds` | docs/04 1.4, 1.8; decision 18 |
| Success for the bar | ended at the goal without contact; protective events counted, not failed | `teacher_quality_bar.py` | the protective field set is a placeholder (3 m deep) and fires most steps in T1 rooms |
| People clearance step set | steps with a person within 5 m (the teacher's view), pooled over clean episodes, 5th percentile | `teacher_quality_bar.py` | docs/04 1.5 does not say which steps |
| Bar | success >= 95%, no collision, p5 clearance >= 0.5 m | `teacher_quality_bar.BAR` | docs/04 1.5 "design" |

## CPU kinematic rehearsal (scratch, not a twin run)

16 T1 rooms (episode seeds 1,000,000 to 1,000,015, `sim/scenes/t1.py` as it stood at 10:25, while
another agent was still changing it), the loop above with ideal twist tracking and 2D model scans
(`range.model_scan`), 6 CPU processes, 204 s wall. Teacher step 10 to 25 ms per environment (median about
16 ms, one thread).

| | Clean (8) | DART-noised (8) |
|---|---|---|
| Goal | 2 (40 s, 83 s) | 0 |
| Contact | 5 (4 static, 1 person) | 8 |
| Time limit | 1 | 0 |

**The teacher fails its bar on T1 rooms by a wide margin (2 of 8 clean successes).** The traces show it
hovering near the start (room 0: 61 s within 1.5 m of the start, then a wall contact; room 10: progress
0.45 m in 88 s) rather than colliding while driving. Two causes, both measured:
- The route (`route.of_room`) is on the floor plan only, so it runs through clutter: in all 16 rooms the
  route touches clutter, and 66 to 98% of its points lie closer than 0.88 m to walls or clutter, the
  clearance the teacher's costs want (R_BODY 0.48 + MARGIN 0.4). The carrot sits behind or inside clutter;
  a 2 s horizon (0.8 m at 0.4 m/s) with a carrot-distance goal cost finds no way round, and the clearance
  cost on a 1.2 m minimum passage (t1_scenes.yaml) outweighs the progress a rollout can make.
- People never react and cross tight corridors; one clean contact is a person, two others end with a
  person within 0.3 m.

Options for the PI (none applied; the teacher's settings and the scene set are not this task's): a
cost-to-go goal term on a clutter-aware grid (the teacher sees clutter in its scan grid; Dijkstra on that
grid within 5 m, or the old `planner.cost_to_go` replanned on the scan grid), a longer horizon, a margin
fitted to the minimum passage (e.g. MARGIN 0.2 for a 1.2 m passage), and people paths kept off the planner
path's corridor sections. Any of these changes `labels.PARAMS` and so the stored labels' hashes.

## GPU cost estimate for one 16-room, 90 s batch

From the old batch manifests (`data/derived/twin_batches/*/result.json`, read with `python -I`):

| Batch | Mode | Envs x steps | Loop s | Render s | Physics s | Total s | GPU growth |
|---|---|---|---|---|---|---|---|
| 20261009T083448Z | nominal | 16 x 1,500 | 601 | 492 | 106 | 711 | 8.3 GB |
| 20261009T215242Z | T4.8 | 16 x 1,500 | 605 | 489 | 112 | 732 | 8.3 GB |
| 20261009T125456Z | T4.7 (card shared) | 16 x 1,500 | 1,037 | 790 | 223 | 1,142 | 8.3 GB |
| 20261009T212840Z | T4.7 (card shared) | 16 x 1,500 | 1,306 | 988 | 283 | 1,435 | 8.3 GB |
| 20261009T220502Z | ego | 16 x 1,500 | 514 | 484 | 27 | 653 | 8.3 GB |

Estimate (uncontested card):
- Render and physics: 0.40 s per control step at 16 environments; 4,500 steps = 1,800 s.
- Teacher: 16 drivers in 8 threads, 135 ms per control step (measured on a synthetic room; numpy holds the
  GIL in part), plus clearances and carrots, about 0.15 s per step = 680 s. The GPU idles meanwhile.
- The loop runs to the last episode's end: in the rehearsal one clean room ran the full 90 s, so count
  4,500 steps.
- Build and save: about 110 s per 30 s batch, scaled by the steps, about 330 s.
- **Total about 2,800 s, 47 min (0.8 GPU-hours) per batch; 80 to 100 min on a shared card** (the T4.7
  batches ran 1.7 to 2.2 times slower). An ego re-render of the batch: about 1,540 s loop, 28 min.
- Memory: images in RAM 6.9 MB per control step, 31 GB at 90 s (the Run line's `-m 48G` is tight; use
  `-m 64G` or 8 environments per batch). Disk up to 20 GB per batch and as much per ego re-render (6.7 GB
  per 30 s batch scaled; less when episodes end early). GPU growth 8.3 GB at 16 old rooms; T1 rooms carry
  more ray-cast targets (30 clutter, 6 people, 8 wall slots) and a 22 m spacing, unmeasured.
- Cheaper teacher options: the MPPI in torch on the GPU, batched over environments (docs/04 1.5 says
  "in PyTorch"), would remove most of the 680 s.

## Deliberately left alone

- `flybrain/teacher/mppi.py`, `labels.py`, `planner.py`: the teacher's settings and the stored labels'
  hashes stay; the double smoothing (the teacher's y is its smoothed command and the twin smooths it again,
  as the student's output will be) is noted, not changed. Review fix (2026-10-13): `t1_batch` now records
  `twist_obs`, the twist the driver read at the observation, and `labels.label` reads it before
  `twist_fk` (the twist after step k's physics, kept for the tracking metric), so an offline relabel of a
  T1 batch stream gives y exactly (tested on streams built the way the twin records them). Stored
  open-loop streams carry no `twist_obs` and keep their labels and hashes. `ended_by` of an arrival is
  `navigation.ARRIVAL` ("arrival"), the closed-loop runner's word, not "goal"; `--seed` became
  `--split {train,eval}` and `--first`, through `t1.seed`.
- `sim/scenes/t1.py`, `route.py`, `variants.py`: other agents' files. `t1_batch.py` now needs
  `t1.spawn(env, room, textures, hide_clutter)` and `t1.SPACING`, `PEOPLE_RGB`, `PEOPLE_SLOTS`,
  `WALL_SLOTS`, `CLUTTER_SLOTS` (all present by 10:50; `spawn` names its prims Wall_<k> and Clutter_<k> as the ray casters expect), and Room's `seed`, `family`, `shape`,
  `path_m`, `goal`, `size`, `floor_rects`, `scan_shapes`, `record`.
- Old episodes: `--ego` on the loop-room batches no longer works (their rooms come from `variants.draw`);
  decision 26 ends that room.

## Open questions

1. The teacher fails the bar on T1 rooms (above): which fix, and is it a teacher setting (rehash) or a
   scene-set change (people, clutter near the route)?
2. Downstream readers key T1 streams by `room_seed` and `people_seed` (`flybrain/openloop/blocks.py`,
   `conditions.py`, `t4_run.py`, `flybrain/interfaces/degradations.rng`, `scripts/render_parity.py`); the
   new streams carry `episode_seed` only. Sprint 29 needs them keyed by the episode seed.
3. `sim/tasks/log_batch.py` reads `environment.variant.walls` and `clutter` (kept under that key); its
   rooms figure draws no goal or route yet.

## Two-room smoke (pipeline test)

2026-10-13, 13:17 to 14:14. **A pipeline test of the Isaac path, not a measurement of the teacher**: two
rooms, the teacher as it stood at 13:17 while sprint 28b was changing `flybrain/teacher` (uncommitted;
`git_dirty` in the manifests). Nothing here is registered; the quality-bar line below is two episodes.

Run: `scripts/polite_run.sh -c 6 -m 48G -g 0 -t t1-smoke -- env OMNI_KIT_ACCEPT_EULA=YES timeout 3600
~/data/flybrain/sim/isaaclab-3.0/.venv/bin/python -I sim/tasks/t1_batch.py --num_envs 2 --split train
--first 0 --condition nominal --seconds 90` (the project's uv environment has no `isaaclab`; Isaac runs
in its own venv, with the licence variable on the command as in the earlier batches). Batch
`data/derived/twin_batches/20261013T111719Z`, ego re-render of e00 `.../20261013T115701Z`. GPU 0 shared
with another user's job at 99% utilisation throughout.

| | Batch (2 rooms) | Ego re-render (e00) |
|---|---|---|
| Wall (whole run) | 2,348 s | 1,018 s |
| Control steps, loop | 4,500 in 2,271 s: 0.505 s per step for both rooms | 3,578 in 963 s: 0.269 s per step |
| Render / ray / people / physics / teacher | 749 / 147 / 219 / 1,177 / 153 s | 502 / 179 / 0 / 262 / 0 s |
| GPU growth (peak) | 6,758 MiB (83,743 MiB card total) | 6,666 MiB |
| Disk | 2.2 GB | 0.94 GB |
| Checks | all pass (scan matches the scene model 0.9996 of rays, both scans non-empty, rooms differ, end rule, speed cap, base and cameras follow) | all pass (room matches its source, scan matches the walls-only scene) |

| Room | Seed | Family, shape | Clutter, people | DART | ended_by | end_t | Route | Driven | Progress | Static clearance min / p5 | People clearance min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e00 | 1,000,000 | corridor, L | 10, 2 | no | arrival | 71.54 s | 19.64 m | 21.06 m | 19.26 m | 0.072 / 0.127 m | 0.25 m |
| e01 | 1,000,001 | laboratory, island | 29, 4 | yes | time | 89.98 s | 13.05 m | 12.53 m | 1.94 m | 0.073 / 0.100 m | 1.10 m |

No contact in either room. e01 drove 12.5 m for 1.9 m of progress (the hovering the CPU rehearsal saw).
Protective field (placeholder set) on in 2,725 of 3,578 and 4,433 of 4,500 steps.

Quality bar (`scripts/teacher_quality_bar.py`, pipeline test of two rooms, one clean and one DART-noised,
not a bar measurement): clean 1 episode, success 1.0, 0 collisions, people clearance p5 0.375 m (min 0.25 m,
2,489 steps with a person within 5 m), so the p5 line fails; noised 1 episode, 0 successes, 1 timeout, p5
1.46 m.

What works on T1 rooms: spawn with 8 wall, 30 clutter and 6 people slots (unused ones parked) and 22.2 m
spacing; the ray casters hit the T1 prims (scan check per room 0.9996); people show in the fisheyes; the
90 s teacher loop with the end rule; per-episode lengths in the ego re-render; manifests with the
`teacher` block (the quality bar reads them and their SHA-256).

What does not:
- `sim/tasks/log_batch.py` (the old batches' `rooms.png` and `tiles.mp4`) stops at `batch["seed"]` (T1
  batches carry `split` and `first`); past that, `rooms_figure` reads the old rooms' `variant["layout"]`
  and `["jitter"]` (T1 rooms have `family` and `shape`) and draws no goal or route. No figure or movie was
  written under data/. `tiles_movie` alone works on the batch unchanged (checked into the scratchpad, 90 s,
  people visible). **Fixed 2026-10-13, 14:21** (sprint 28c): `log_batch.py` reads both batch kinds (the
  run card carries `seed` or `split` and `first`, whichever the batch has); a T1 panel draws walls and
  partitions, clutter, people paths, start (circle), goal (star), the planner route (`streams.route`,
  dashed), the driven path and the end footprint, titled `env <id>: <family>, <shape>, <condition>`. The
  old batch 20261009T083448Z redrawn into the scratchpad is pixel-identical to its stored `rooms.png` and
  `rooms.dark.png`. Written: `data/figures/wp2-twin/20261013T111719Z/rooms.png` (and `.svg`, `.dark.*`),
  `data/animations/WP2-twin/20261013T111719Z/tiles.mp4` (1280 x 720, 2,250 frames, 90 s); MLflow run
  `6983f4e104bb445fba17c1574c57aa46` (WP2-twin, 54 metrics, 4 figures). The ego batch 20261013T115701Z
  draws too (scratchpad, walls only) but was not logged.
- Cost per step: 0.505 s at 2 environments against 0.40 s at 16 for the old rooms (0.69 to 0.87 s on a
  shared card). Ray casting (0.033 s per step, 0.050 s in the ego run with walls only) and people
  placement (0.049 s) are 2 to 3 times the old shared-card batches' per-step cost at an eighth of the
  environments, and physics (0.26 s per step, which includes the render step) is above them too. The card
  was shared, so the split between the T1 slots and contention is not measured; a 16-room batch at this
  rate is not estimated here.
