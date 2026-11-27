# WP2: people, the route and the L0 logger in the twin (2026-10-08)

Status: second twin scene, docs/06 issues 20 and 21 (people, carrot, L0 logger, latency injection);
**no gate, no registered value**. Builds on docs/decisions/wp2-twin-scene-first.md (same twin, room,
eyes, ray casters, Isaac Sim 6.1.0 with Isaac Lab 3.0.0-EA, GPU 0, one environment, headless).

## What exists

| Path | Runs in | What |
|---|---|---|
| `sim/scenes/people.py` | both | three walking people as kinematic capsules (r 0.25 m, 1.7 m tall, no collision, own colour) on registered paths: back and forth at a constant speed with a pause at each end; poses; Isaac Lab configs; ray-cast targets `{ENV_REGEX_NS}/Ped_<i>` (one per capsule, spike s5) |
| `sim/scenes/route.py` | both | the room's waypoint route (straight segments over the floor plan), the carrot 2.5 m ahead with forward-only progress, arrival, goal features f_c |
| `sim/tasks/safety.py` | both | L0 as a logger: the placeholder field set, field events from the scan hits, clearance of the bumper outline to walls, clutter and people, contact |
| `sim/tasks/commands.py` | both | the 60 s scripted HM-c sequence (replaces the 20 s one, which stays in the first episode's manifest); `CommandDelay`, the command-path latency hook |
| `sim/sensors/range.py` | both | ray casters now also take tracked (moving) targets; `hits` gives the scan points in base_link |
| `sim/scenes/room.py` | both | `scene_cfg` takes the people |
| `sim/tasks/t1_episode.py` | Isaac Lab | the episode with people, route, L0, delay (`--cmd_delay_s`, default 0); a contact ends it |
| `sim/tasks/log_episode.py` | project | figure (path, route, people; twist; goal features and L0) and movie (four eyes, scan with people, carrot and fields, commands over the L0 flags) |
| `sim/tests/test_twin_people.py` | project | 10 tests (walk and pause, speeds, clearances among robot, people and room, route off the walls, carrot and arrival, f_c equal to `flybrain.readout.goal.goal_features`, polygon geometry, contact, field events, delay) |

## Design

- **People [design].** Paths, speeds and timing were searched by hand under the scripted drive so that
  nobody touches the robot or each other: "cross" walks across the robot's lane at x = 0.8 m
  (1.0 m/s, 8 s pauses), "approach" walks head-on beside the lane at y = 0.75 m (1.2 m/s), "stopped"
  approaches the robot's final stop from the north at x = -3.45 m (1.4 m/s). Margins (tested): capsule to
  bumper outline >= 0.25 m (0.2498 m in the run), axes >= 0.7 m apart, axis >= 0.35 m from walls and
  clutter. Speeds lie in the 0.8 to 1.5 m/s range of the task brief; **docs/04 registers no T1 agent
  speed distribution yet**, and wp1-time-scaling.md proposes 0.5 to 1.4 m/s. People do not react to
  the robot. The capsule is both the ray-cast target and the rendered body (no human mesh).
- **Pose updates.** Sensors are read only at control steps, so each person is placed once per control
  step, before the last physics step, at the next control step's time (writing every physics step cost
  four times the host syncs for nothing the sensors see).
- **Route and carrot [design].** Waypoints (-2.5, -0.8), (-1.3, -0.16), (2.85, -0.16), (-1.4, -0.16),
  (-2.75, -0.85): out along the lane, back after the pivot, to the goal; straight segments at 2 cm.
  The floor plan (walls only) has no interior walls, so this is what a grid planner returns between
  the waypoints; it stands in for the frozen SmacPlanner2D. Progress: the nearest path point within
  1 m ahead of the last progress (the route doubles back). Carrot: 2.5 m further along the path, or the
  goal. Arrival: carrot is the goal and within 0.3 m. Streams: carrot (room frame), phi_c, d_c, f_c,
  progress, arrived. Nothing here reaches a core. The teacher task's `flybrain/teacher/planner.py`
  (Dijkstra on the floor-plan grid) is the general planner; this route is the scripted episode's.
- **L0 [design].** Field events from the lidar hits of both scanners in base_link (union, not per
  scanner); clearance and contact from the ground-truth geometry (collisions are off), bumper outline =
  the 0.727 x 0.632 m footprint centred on base_link [verify], people as 0.25 m circles. The episode ends
  on contact; a protective-field event is recorded as the failure time (`l0_failure_t`) but does not
  end the recording, so the 60 s episode stays whole under the placeholder field. docs/05 6.7 ends the
  episode on either; the switch is one line once the trial field set exists.
- **Field set: placeholder.** Protective: from the front bumper 3.0 m ahead (the nanoScan3's protective-
  field range, docs/02 section 1), 0.1 m wider than the outline each side. Warning: 4.0 m ahead, 0.4 m
  wider each side. No speed bands, no direction switching (lateral and backward travel unguarded). Both
  polygons are in the manifest and streams.npz.
- **Latency hook.** `CommandDelay`: the smoothed twist sent at t reaches the base controller (swerve IK)
  at t + delay, resolved to the 5 ms physics step; before the first arrival the base holds zero. Stream
  `cmd_applied`. Default 0, which reproduces the first episode's timing exactly.

## Runs

- Smoke, 2 s, `--cmd_delay_s 0.04`: `data/derived/twin_episodes/20261008T153935Z/` (kept as the delay
  check): `command_delay_steps` pass (applied = command two steps earlier, exactly; zero before).
- **Episode 20261008T154509Z** (60 s, delay 0): `data/derived/twin_episodes/20261008T154509Z/` (641 MB:
  four cam files 3,000 x 150 x 240 x 3, streams.npz, manifest.yaml, result.json). Exit 0, all 24 checks
  pass. MLflow WP2-twin run 59e9310202cc4a8792c01947d6bc3955 (`twin-episode-20261008T154509Z`), run card,
  66 metrics; figure `data/figures/wp2-twin/20261008T154509Z/episode{,.dark}.{png,svg}`; movie
  `data/animations/WP2-twin/20261008T154509Z/episode.mp4` (60 s, 25 frames/s).

| Check or metric | Value |
|---|---|
| length, contact | 3,000 control steps, no contact |
| people in the scans | each seen on 2,920 to 2,995 of 3,000 steps; hits on the capsule section within 0.61 mm of its radius (check <= 1 cm) |
| sonar | 3,463 sonar readings within 0.15 m of a person's surface |
| eyes | person axis projected into the image lands on person-coloured pixels in 1,388 of 1,443 cases (0.962; C01 298/312, C02 401/411, C03 274/298, C04 415/422) |
| route | 11.28 m; progress monotone; arrival at 45.2 s; d_c capped at 2.5 m |
| L0 | warning events 2,894 steps (first at 0.0 s), protective events 2,246 steps (first at 2.98 s); min clearance static 0.336 m, people 0.250 m |
| base | pose read back 1.3e-5; camera on base_link 6.8e-9 m; twist tracking median <= 4.1e-7; top speed 0.31 m/s |
| throughput | loop 861 s, 3.48 steps/s, 0.07 x real time (camera reads 283 s, physics and render 390 s, people writes 45 s, rays 39 s); total wall 15 min 7 s |
| GPU 0 | card-total growth 9,271 MiB (includes other users' load; cap 10 GB); GPU 1 18 MiB |

The 3.0 m protective field is breached on 75% of the steps in this 8 x 6 m room, by walls and clutter as
well as people: **a 3.0 m front field cannot be a trial field set here**, and the passage width of
docs/04 follows from the real field set.

## Review fixes (sprint 6 quality pass)

- **Scene streams.** `streams.npz` now also holds `lidar_origin` (scanner xy in base_link, S01 then
  S02), `floor_rects` (the four walls as cx, cy, sx, sy) and `floor_bounds` (the room plus 0.5 m), so the
  teacher (`flybrain.teacher.labels.scene`) and the open-loop pilot read the floor plan, scanner origins
  and goal (`route[-1]`) from the episode; flybrain/ and scripts/ no longer import sim/.
- **One HM-c rule.** `hm_c`, `saturate`, `smooth` and `KAPPA_C`, `V_CAP`, `TAU_CMD` moved from
  `sim/twin_import/swerve.py` to `flybrain/readout/hmc.py` (numpy only; the Isaac Python imports it), shared
  with the teacher. Saturation is now the coupling-preserving form (omega kept, v_x cut so that
  ||(v_x, kappa_c omega)|| <= 0.4 m/s) instead of the docs/05 6.7 text (scale (v_x, v_y)); stand-in,
  open for the PI. The script never reaches the cap (top speed 0.31 m/s).
- **polygon_distance** declared overlap only when a vertex of one polygon lay inside the other; it now
  also tests for crossing edges (`_edges_cross`), with a unit test of a thin box straddling the outline.
  Harmless for the recorded episodes (8 mm per step against >= 0.1 m walls, no contact).
- **Episode 20261008T180823Z** (60 s, delay 0, the same script and people): re-recorded for the scene
  streams, `data/derived/twin_episodes/20261008T180823Z/` (streams SHA-256 8763edca...). GPU 0 only,
  `polite_run -c 8 -m 32G -g 0 -t twin-scene`, exit 0, all 24 checks pass, loop 397 s (7.55 steps/s, the
  card less busy), GPU growth 6,508 MiB. Against 20261008T154509Z every recorded stream is identical
  except 19 of 9,906,000 lidar ranges (ray-cast ties), the camera frames identical; arrival 45.2 s, min
  clearance 0.336 m static and 0.250 m people, no contact. Logged with `sim.tasks.log_episode`: MLflow
  WP2-twin run 6a933d86a4ad428891ce78c276289632, figure `data/figures/wp2-twin/20261008T180823Z/`, movie
  `data/animations/WP2-twin/20261008T180823Z/episode.mp4`. 20261008T154509Z stays as recorded (its
  front-end caches and the first pilot use it) but cannot be labelled by the teacher any more.

## Deviations and what went wrong

1. **Run length.** The task allowed 15 minutes in the foreground; the GPU was 80 to 99% busy with
   another user's server, so the episode ran at 0.41 to 0.48 s per step in the smoke runs (0.123 s in the
   first episode). The 60 s run went detached (`polite_run -t twin-people`, timeout 2,700 s) and took
   15 min 7 s; the 10 GB cap held.
2. tmux does not pass the caller's environment: the first detached start refused (exit 3, no licence
   variable); it ran with `env OMNI_KIT_ACCEPT_EULA=YES` in the command.
3. The `static_frame_noise_grey` metric now includes people walking in view during the stand segment;
   it is no longer a pure renderer-noise number.
4. `log_episode` needs the new streams; the first episode (already logged) can no longer be redrawn
   with it.

## [verify]

- Footprint offset on base_link (unchanged from the first scene); bumper height and the 16 switches
  are not modelled (contact is geometric).
- The fitted field sets (docs/02 section 8): shape, speed bands, direction switching, per-scanner
  evaluation.
- Capsules as legs at the scan plane: a person's real section at 0.197 m is two legs, not a 0.244 m disc.
- All earlier [verify] items stand (body masks and shell, steer-axis transposition, sonar).

## Open for the PI

- **T1 agent speeds**: register the walking range (task brief 0.8 to 1.5 m/s; wp1-time-scaling proposal
  0.5 to 1.4 m/s) and the crossing and approach mix.
- **Field set** for simulation until the fitted one is read; and whether a protective event ends the
  recording (docs/05) or only marks the failure (this run).
- **Throughput**: under the shared card's load one 60 s episode takes 15 minutes; campaigns need the GPU
  base update and the spp decision (first scene's open items).
