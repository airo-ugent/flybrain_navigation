# Proposal for the PI: the Nav2 line of the five-arm T1 figure (sprint 30a, 2026-10-15)

Status: a proposal, nothing built, nothing ran. **Not registered**; any number a chosen line later gives is
a smoke until the registration note is filed. Context: PI decision 24 asks for Nav2 as the reference line
of the T1 flow, "Nav2 (or declared stand-in)" in the sprint plan. docs/04 ("Other references") defines
the real line: Nav2 with MPPI, the omnidirectional model, the shared path, lidar and sonar layers, the
common speed cap, 16 tuning evaluations, frozen and reported as omnidirectional, its lidar kept in every
condition. **Nav2 cannot run here**: no ROS 2 on the workstation; `baselines/nav2/nav2_params.yaml` exists
as an unchecked document (docs/decisions/wp5-nav2-config.md, its five open items still open).

## Options

| | A. No line until Nav2 runs | B. Declared stand-in `nav2_standin` | C. The teacher's own line |
|---|---|---|---|
| What it is | The figure carries four learned/goal arms and no classical reference | The frozen teacher's MPPI chain (`flybrain/teacher/drive.Driver`, label hash b410a5331f6a5881) driven online in the twin batch from the lidar scan, the floor plan and the floor-plan carrot alone, **no people states**: people are scan occupancy, as Nav2's obstacle layer sees them | The privileged teacher (people states, ground truth) as it drove the T1 twin batches, scored on the same rooms |
| What it measures | Nothing | What a lidar-only sampling local planner of Nav2's family (MPPI on a costmap-like field with a global path) achieves on the same rooms, carrot, speed cap, HM-c and command chain as the arms | How the label source the learned arms are trained toward does on the same rooms |
| What it cannot claim | n/a | It is not Nav2: not its critics, costmap inflation, collision monitor, sonar layer, smoother or omnidirectional model, and not its 16 tuning evaluations. It acts in (v_x, omega) under HM-c, not omnidirectionally. It shares the teacher's cost function, so it is not independent of the labels the arms learn from. The rehearsal showed that a person counted as occupancy makes this chain flee into walls (wp2-teacher-clutter.md): expect more people failures than Nav2 with its tuned inflation | It is not a deployable reference (it reads people's ground truth) and not Nav2; the teacher misses its own bar (12 of 24 rehearsal rooms, decision 37), so it is a reference, not a ceiling of the task |
| Cost | None | A small arm class with the controller's step contract wrapping `Driver.step` with an empty people array, a unit test on a synthetic room, one more batch per condition (CPU MPPI, 1,024 samples per environment per step; the CPU rehearsal ran 24 rooms of 90 s in about 4 to 5 min wall on 6 processes, so the twin's render dominates) | None beyond the T1 twin batches, which are teacher-driven anyway; a scorer pass over their episodes (unchecked whether their streams carry every key the scorer reads; u_goal and readout, at least, are an arm's) |
| Paper wording | "Nav2 not run (no ROS 2 in the simulation environment)" | "an MPPI-lidar stand-in for Nav2, built from the frozen teacher without people states; not Nav2" | "the privileged teacher" |

## Recommendation

**B, declared as a stand-in, with C beside it.** B is the closest in-house analogue of Nav2's MPPI with
lidar and gives the figure a non-learned, non-privileged line on the same rooms at the cost of one small
class; its label (`nav2_standin`) and the wording above keep it from being read as Nav2. C costs nothing
once the T1 twin batches exist and tells the reader how far the arms are from the label source. The real
Nav2 line stays owed: on the research computer with ROS 2, after wp5-nav2-config.md's open items (speed-cap
form, fields, distribution, rate limits, the tuned set), before E7-lite, where docs/04 needs it. If the PI
prefers no stand-in at all, A with C is the honest minimum.

The scorer (`scripts/score_closed_loop.py`) already treats `nav2`, `nav2_standin` and `goal` as reference
arms, so either line lands beside the rungs, never inside one.
