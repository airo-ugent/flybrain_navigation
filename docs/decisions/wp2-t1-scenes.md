# WP2: the T1 scene set as parametric rooms (2026-10-13, sprint 28)

Status: PI decision 25 (docs/decisions/pi-decisions-2026-10-12.md), implementing docs/04 section 1.4's T1
distribution. **A smoke: no value here is registered.** docs/04 registers the T1 scene configuration in
October 2026; every value below is a [design] proposal for the PI, and every room drawn from it stays a
smoke until the registration note is filed. CPU only; no Isaac, no GPU was used.

## What exists

| Path | What |
|---|---|
| `experiments/E3_closedloop/t1_scenes.yaml` | every distribution value, one comment each; the code reads it |
| `sim/scenes/t1.py` | `draw(env_id, episode_seed, condition)` returns a `Room` (floor plan, start and goal poses, the planner path and its length, clutter, people, lights, appearance); `seed(split, i)` gives the disjoint training and evaluation seed lists; `spawn` builds the room in Isaac Lab with the T1 slots (not run here) |
| `sim/tests/test_t1_scenes.py` | 7 tests over 50 training rooms: determinism and all four families present; seed lists disjoint; planner path 10 to 25 m, from start to goal, off the floor plan; floor-plan gaps of at least the minimum passage; start and goal clear and joined at the minimum passage through the clutter; every clutter item's clearances; every person path's clearances (walls and clutter, start and goal, 0.7 m between axes every 0.1 s of 90 s) |
| `scripts/t1_scenes_figure.py` | plan view per room (walls, clutter, people paths, start, goal with its 0.5 m region, the planner path, the lights) |

`sim/scenes/variants.py`, `route.py` and `people.py` are unchanged. The old loop-room batches, their
records and `sim/tests/test_twin_batch.py` still need `variants.py` and the scripted drive of
`sim/tasks/commands.py` (`ideal_path` places the old clutter and people and gives their route); T1 rooms
do not use it.

## How a room is drawn

One episode seed fixes the room (docs/04 1.4): stream [seed, 0] the family, floor plan, start and goal;
[seed, 1] lights and textures (`sim/randomisation/conditions.appearance`, as the old rooms); [seed, 2] the
clutter; [seed, 3] the people.

1. **Family and floor plan.** A family uniformly from office, laboratory, corridor and home-like, then
   one of its shapes: a box (no block), an L corridor, a U corridor (round a block on one side), a
   corridor into a room, or a room with a central island. Each shape is one block inside four outer
   walls round the footprint, reflected at random, plus partitions grown from the outer walls. A
   partition is kept only if its gap to every other floor-plan piece (except its own wall) is at least
   the minimum passage width. Corridor widths and the island margin are at least that width too, so
   every gap in the floor plan either touches or leaves at least 1.2 m.
2. **Start, goal and the planner path.** Start and goal are cells where the bumper's circumscribed
   circle keeps 0.3 m from the floor plan. A target length is drawn uniform on 10 to 25 m. From a random
   start, the grid planner (`flybrain/teacher/planner.cost_to_go`, the teacher's 0.48 m inflation on
   0.05 m cells) gives the path length to every cell, and the goal is a cell within 0.5 m of the target.
   If there is none, the start moves to the cell farthest from it; if there is still none, the floor plan
   and the length are both drawn again. The stored path is the route's: `planner.path` on the floor plan
   inflated by the footprint radius, as `sim/scenes/route.of_room` builds it. That path is any-angle and
   0.4 to 1 m shorter than the grid path, and its own length must lie in 10 to 25 m. Start and goal face
   along it (over its first and last metre).
3. **Clutter.** 10 to 30 items, half centred within 1.0 m of the planner path and the rest anywhere:
   boxes 0.3 to 1.0 m a side, cylinders of radius 0.12 to 0.3 m, all 0.5 to 1.3 m tall (crossing the
   0.197 m scan plane, no glass). Each item keeps 0.3 m from the floor plan and the other items
   (circumscribed circles), keeps the start and goal clear (the bumper circle plus 0.3 m), and must leave
   start and goal joined through free space at least the minimum passage wide. Clutter may block the
   planner path; the controllers go round it.
4. **People.** 1 to 6 people, each walking a polyline of 2 to 4 random free-space points back and forth,
   with legs of at least 2 m, at 0.5 to 1.4 m/s, pausing 1 to 5 s at each end. The clearance rules are
   those of people.py: the capsule axis keeps 0.35 m from walls and clutter, and capsule axes keep 0.7 m
   apart at every 0.1 s of the 90 s episode. The robot's path is not known in T1, so the third rule (0.25 m
   from the bumper outline) is held at the start and goal poses, at any yaw. A person with no valid path
   after 200 draws is left out; a room left with nobody is redrawn (review fix, 2026-10-13: the review's 100
   rooms, 50 training and 50 evaluation, all held 1 to 6, so none of them changes; a smoke). People never react to the robot.
5. **Lights.** The two sphere lights move to the free points nearest (+-x/4, 0), so that no light sits
   inside a block.

## Proposed values for the PI (all [design], none registered)

| Value | Proposed | Source or reason |
|---|---|---|
| Episode length | 90 s | docs/04 1.4 |
| Footprint (inner) | x 12 to 18 m, y 8 to 12 m, uniform | large enough for 25 m paths in U and L shapes; Isaac spacing follows |
| Walls | 2.6 m high, 0.1 m thick | as the old rooms |
| Planner path, start to goal | 10 to 25 m, drawn uniform with the floor plan, both redrawn until the plan offers it; goal within 0.5 m of the drawn length | docs/04 1.4 (the range); the drawing rule is design |
| Minimum passage width | 1.2 m | footprint's circumscribed diameter 0.96 m plus 0.12 m a side; docs/02 derives it from the fitted protective fields plus a margin, and no fitted field set has been read (sim/tasks/safety.py's fields are placeholders) |
| Start and goal clearance | bumper circle plus 0.3 m from the floor plan and the clutter | design |
| Families and shapes | office: box, corridor into a room, U (1 each), 1 to 3 partitions; laboratory: island 2, box 1, 0 to 1 partitions; corridor: L, U, no partitions; home-like: corridor into a room, L, box, 1 to 2 partitions | docs/04 1.4 names the families; the shapes per family are design |
| Corridor width | 1.8 to 3.0 m | design |
| Corridor into a room | the corridor runs 35 to 60% of the footprint's x | design |
| Island | 30 to 55% of the footprint in x and y | design |
| Partition length | 25 to 50% of the extent it reaches into | design |
| Clutter count | 10 to 30, uniform | docs/04 1.4 |
| Clutter sizes and heights | boxes 0.3 to 1.0 m a side, cylinders radius 0.12 to 0.3 m, 0.5 to 1.3 m tall | as the old rooms |
| Clutter gaps | 0.3 m from the floor plan and other items | as the old rooms |
| Clutter near the path | half the items centred within 1.0 m of the planner path | design, so that routes meet clutter |
| People | 1 to 6 | docs/04 1.4 ("up to six"); 0 left out, which the PI may want |
| People paths | 2 to 4 corners, legs at least 2 m | design |
| Walking speed | 0.5 to 1.4 m/s | wp1-time-scaling.md's proposal (the old rooms used 0.8 to 1.5) |
| Pause at each end | 1 to 5 s | as the old rooms |
| People clearances | 0.35 m from walls and clutter, 0.7 m between axes, 0.25 m from the bumper outline at start and goal | people.py's rules |
| Seeds | training 1,000,000 + i, evaluation 2,000,000 + i, i below 1,000,000 | disjoint ranges; docs/04 1.4 asks for disjoint, hashed lists, and hashing the lists belongs to the registration |

## What the distribution gives (200 training seeds, CPU)

Remeasured on 2026-10-13 after sprint 28c's corridor rule, which redraws rooms (wp2-people-yield.md), in the
quality pass after sprint 28d (`sim.scenes.t1.draw` on training seeds 1,000,000 to 1,000,199, CPU, read only; still a
smoke). The first measurement, before the rule, gave shapes U 47, box 43, island 42, corridor into a room
35, L 33; path quartiles 11.8, 13.8, 16.1 m; clutter quartiles 12, 17, 21; people counts 36, 29, 32, 38,
35, 30; draw time 0.8 s mean, 4.2 s max.

- Families: home 58, laboratory 51, corridor 46, office 45. Shapes: box 48, U 46, island 41, corridor
  into a room 35, L 30.
- Path (the route's): min 10.1, quartiles 11.7, 13.8, 16.1, max 24.3 m. Per family, median and max:
  office 13.5 and 23.1, laboratory 13.1 and 18.2, corridor 15.8 and 24.3, home-like 13.5 and 19.8. The
  draw is uniform, but a box or an island rarely offers a path over 19 m, so long paths come mostly from
  U and L shapes and the distribution leans short. A uniform length would need larger footprints or
  longer shapes; that is a question for the PI.
- Clutter: 10 to 30 placed (quartiles 14, 19, 23). In the first measurement 69 of 200 rooms placed fewer
  than drawn (mean shortfall 2.0 items; not remeasured) when the gap or passage checks ran out of tries,
  most often for items meant near a path that runs close to the walls.
- People: 1 to 6 placed (counts 36, 28, 36, 42, 27, 31 for 1 to 6).
- Walls, blocks and partitions per room: at most 8. Draw time: 0.8 s per room on average, 6.4 s at
  most (people's 90 s gap check; wall times on a shared CPU).

Figures for 8 training seeds (1,000,000 to 1,000,007) were made with `scripts/t1_scenes_figure.py` into
the session scratchpad. They are not in the repository; rerun the script to reproduce them.

## Isaac Lab slots and what they cost

`spawn` keeps the slot arrays, so that every environment has as many ray-cast targets. Unused slots are
parked 20 m below the floor, as in `variants.spawn`.

| | Old rooms (`variants.py`) | T1 (`t1.py`) |
|---|---|---|
| `WALL_SLOTS` (outer walls, block, partitions) | 5 | 8 |
| `CLUTTER_SLOTS` | 12 | 30 |
| Static ray-cast meshes per environment | 17 | 38 |
| Static meshes in a 16-environment batch | 272 | 608 (2.2x) |
| `PEOPLE_SLOTS` (tracked targets per environment) | 4 | 6 |
| Tracked targets in a 16-environment batch | 64 | 96 |
| Environment spacing | 15 m | 22.2 m (largest footprint plus walls plus 4 m) |

Every scanner ray is tested against all of these meshes, so the ray-cast cost per scan grows by about
2.2x for static targets and 1.5x for tracked ones. The cameras render the parked slots too (they sit out
of view). None of this was measured: the first T1 twin batch measures it.

## Not done, and open questions

- The stored path comes from `planner.path` and `free_space.plan_of`, which another agent added this
  sprint (uncommitted when this ran). The test holds the path at the footprint radius less one 0.025 m
  cell from the floor plan. If the route's planner changes, the stored path follows it, and so does the
  length check.
- Nothing here hashes the seed lists or registers the configuration; that is the registration note.
- T3, rigid movers and glass and low obstacles (Paper C classes) are out of scope.
- `spawn` repeats `variants.spawn` with the T1 slots and light positions, so `variants.py` stays as the
  old batches need it. Once the loop-room batches retire, `variants.spawn` can go.
- `PEOPLE_RGB` holds 6 colours; raising the people maximum in the config needs more.
- For the PI: the footprint range, and with it whether path lengths should be uniform on 10 to 25 m;
  whether rooms without people belong in the distribution; the minimum passage width before the fitted
  field set is read; the share of clutter near the path.
