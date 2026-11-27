# The pragmatic picture: the full flow in simulation in a realistic setting

Status: 2026-10-13, 09:00. **The orchestrator's answer to the PI's direction of this morning; a proposal for
the PI, not a decision.** Every number quoted is a smoke until the registration note is filed.

## What the PI said

Asked when robot sessions should be planned, the PI answered: *"I would like to see first the full flow on
simulation in a realistic setting. What would be a pragmatic baseline to compare with? Don't we need
navigation as well? [three references] The high level pragmatic picture is not yet clear and should be
[the] aim."* The references:

- **He et al. 2026**, "A comprehensive review of brain-inspired navigation", ACM Computing Surveys 58(8).
  The field's "navigation" is localisation, heading, path integration and map building from grid, place
  and head-direction circuits, evaluated on standard navigation benchmarks against SLAM-type baselines.
- **Antonelo, Schrauwen and Stroobandt 2008**, "Event detection and localization for small mobile robots
  using reservoir computing", Neural Networks 21(6). A reservoir on a small robot's range sensors learns,
  through a trained readout, to detect events and to localise the robot from the sensor history. The
  reservoir's value is memory and temporal integration, shown against the raw sensors.
- **Chahine et al. 2023**, "Robust flight navigation out of distribution with liquid neural networks",
  Science Robotics 8. One legible closed-loop task (fly to a visual target; success within 2 m; 40 runs per
  environment), imitation from expert demonstrations, baselines LSTM, GRU-ODE, ODE-RNN, TCN, NCP and CfC at
  comparable size, then out-of-distribution tests (scenery, noise, occlusion, a moving target).

## Where the twin flow stands today

- The twin renders single rooms from four layouts (boxes of 10 x 6 and 11 x 7 m, a 10 x 4.5 m corridor, a
  10 x 7 m room with a stub; 16 seeds per batch) with 2 to 4 walking people. The route is the scripted
  drive of sim/tasks/commands.py turned into waypoints: out along the lane, a pivot, the start of the way
  back, 6.0 to 8.3 m long with its end 3.3 to 5.1 m from the start; episodes last 30 s; the carrot 2.5 m
  ahead comes from that path, which stands in for the plan's frozen planner. (The first version of this
  note said the goal lies 0.3 m from the start; that is the single-episode runner's waypoint loop in
  sim/scenes/route.py, not the batches' route. Corrected after the Fable check of 09:45.)
- The goal controller alone reaches the goal region in 14 of 16 rooms at about 12 s; two rooms end in a
  people contact at about 5 s in every batch and every arm.
- The readouts are ridge fits from open-loop replay (I below zero out of fold at the old point); the
  closed-loop readout term is noise; camera loss (T4.1) does not hurt.
- So the flow exists end to end (cameras, eye sampler, flyvis, core, DN readout, goal controller, base, in
  lockstep in Isaac Lab, scored by pSPL over K instances per rung), but the task asks nothing of the
  brain: the goal controller solves it, and under decision 21 the reference is about the distance the
  base drives to the goal region, so every arrival scores near 1 and only the two contact rooms separate
  arms.
- The plan's task is different. T1 (docs/04 1.4) is 10 to 25 m from start to goal in office, laboratory,
  corridor and home-like layouts with ten to 30 obstacles and up to six walking people, 90 s, a frozen
  planner on the floor plan giving the carrot, a privileged teacher labelling and DAgger-trained readouts.
  The plan schedules it for WP3 and WP4 (November 2026 to April 2027), with the T1 scene configuration due
  in October 2026. The weekend's smoke exercised the machinery, not the task.

## What the three references say for us

- **The review (He et al.).** Our plan keeps the fly's navigation circuits (the EPG ring, PEN, PFN, FC2)
  undriven: the waypoint and the body twist reach only the shared goal controller (docs/01, the goal and
  twist rule), so that the core is tested as an obstacle-information substrate behind a fixed eye. That is
  the narrow H1. "Navigation inside the brain" is X4 in the plan, exploratory and placed in Paper D.
- **Antonelo et al.** A readout task where memory matters (where am I, which way did I come) is what
  separates a reservoir from its own input. Our H1 target (the obstacle-attributable command at a short
  lag) needs little memory, which is one reason the connectome and N5 do not separate at K = 5. Memory
  capacity is also where Kalajdzic found the male-CNS echo state network 8 to 11 times below a random
  rewiring (docs/03).
- **Chahine et al.** Success rate under distribution shift against small trained recurrent policies is the
  comparison a robotics reader expects. Our pSPL drop under camera loss is the same idea; IL-GRU at matched
  parameters (docs/04 E3) is the plan's version of their LSTM, GRU and CfC baselines, and FLYNN's comparison
  (docs/03) is the connectome precedent for it.

## Pragmatic baselines: what to compare with

| Arm | The question it answers | Today |
|---|---|---|
| Goal controller alone (u_goal) | Does the brain add anything at all? The floor. | exists (the goal arm, decision 6) |
| Front end alone, N6 (flyvis VPN vector, ridge readout, no core) | Does the core add anything beyond the eye? | open-loop smoke only; no closed-loop arm |
| Random core N5, or a tuned echo state network of matched size | Does the wiring matter beyond "a reservoir"? | N5 in the ladder (closed loop at K = 5); ESN open-loop smoke |
| Trained GRU at matched parameters (imitation from the teacher, same inputs, same goal controller) | Is a frozen connectome worth more than a small trained policy? Chahine's and FLYNN's comparison. | not built: needs the teacher and DAgger |
| Nav2 (lidar, MPPI) | The engineering ceiling, with a sensor the brain never gets. | not built in the twin |

Recommendation: the first four as the arms of every closed-loop figure, Nav2 as the reference line. A CfC
(liquid) policy at matched parameters is an optional sixth arm if the PI wants the liquid-network comparison
named; at that size it is a GRU-class baseline and costs one more training run per seed.

## "Don't we need navigation as well?" Three readings

- **A. Navigation as the task, the brain as the obstacle substrate (the plan's T1).** Start to goal over 10
  to 25 m with a planner carrot and walking people; the brain avoids, it does not navigate. Needs: the T1
  scene set (layouts, people, start and goal), a frozen grid planner on the floor plan (what route.py
  already stands in for), the teacher (an MPPI-style sampling controller in PyTorch, docs/04 1.5) and
  DAgger readouts. About three sprints before a campaign; GPU cost per batch as today (12 GB share, 16
  rooms), episodes three times longer.
- **B. Navigation inside the brain (X4).** Drive the central complex with the carrot bearing (FC2, PFN) and
  the twist (PEN) and read heading and goal from the DN pool, so the brain carries the goal. The plan puts
  this in Paper D because it breaks H1's goal and twist rule and multiplies the mapping choices (which
  neurons, which gains). It can be one exploratory arm after A runs; not before.
- **C. A localisation readout (Antonelo's task).** A second open-loop readout on the existing DN states:
  where am I (position along the route, room identity) from the state history. It needs no new twin and
  one sprint on the CPU, and it asks the connectome the memory question directly, against N5 and N6 on the
  same streams. It does not change H1; it is a diagnostic that would show, cheaply, whether the wiring
  holds more of the past than a random core.

## Proposed aim

**"The full T1 flow in the twin with five arms and three numbers."** A realistic indoor scene set (the
plan's T1 distribution), start to goal with a planner carrot, nominal and camera loss, the arms u_goal, N6,
N5, connectome and IL-GRU with Nav2 as the line, and three numbers per arm: success rate, pSPL (decision 21
is then meaningful) and contacts per episode. The registered H1 statistic (open loop, I minus I_ego, the
ladder) stays the paper's test; the T1 flow is the demonstration and the proxy-validity check the plan
already asks for (docs/04 E3). Reading C runs beside it as a cheap diagnostic; reading B waits.

Sequence, if adopted:

1. Sprint 28: the T1 scene set (layouts, people, start and goal 10 to 25 m apart, 90 s), the grid planner
   on the floor plan, the teacher with its quality bar (success at least 95%, no collision, people clearance
   0.5 m). Wednesday's twin batches render these scenes, not more of the loop room; the K = 19 rehearsal
   then runs on T1 streams one sprint later than planned.
2. Sprint 29: DAgger readouts per instance, the IL-GRU and N6 closed-loop arms, Nav2 in the twin (or a
   declared stand-in if the ROS 2 bridge is not ready).
3. Sprint 30: the five-arm batch at K = 5 under decision 21, the first "full flow" figure for the PI; the
   localisation readout on the same states.
4. Then the K = 19 rehearsal and the registration note on the T1 task.

Risks: the teacher's quality bar in rooms with people; Isaac throughput for 90 s episodes at 16 rooms (about
three times today's batch time at the same GPU share); scene assets (parametric rooms as docs/04, or a
scanned environment of the team's building if one exists). The plan's own dates put the T1 scene
configuration in October 2026, so this is on schedule, not early.

## What this changes for the queue

Sprint 27a (running since 08:45) holds only task-independent work: the relaxed point of decision 20 with
the regime check and gates, gate (c) under decision 22, the decision-21 metric, which on the loop route
scores every arrival near 1. The chain rerun, the reference pilot and the seed sweep wait for the aim: on the loop
room they would measure a task the PI has set aside.
