# Nav2 baseline: configuration only

`nav2_params.yaml` is the released-Nav2 configuration of the baseline (docs/06 section 2.1, docs/02
Nav2 row): holonomic MPPI, a lidar layer from the two nanoScan3 scanners at the 0.197 m plane, a range
layer from the eight sonars, a collision monitor, a velocity smoother, and the shared SmacPlanner2D.
There is no code here and no ROS 2 on the workstation: nothing was run. Everything is a smoke
configuration on stand-ins; each parameter's comment gives its source or `[stand-in]` / `[verify]`.
Parameter names are from memory of the Nav2 documentation and must be checked against the chosen release.

## Open before it can run

- The ROS 2 distribution (docs/02: Humble on JetPack 6.2.3, Jazzy, or Lyrical). Humble has MPPI with
  the Omni model and the range layer; the collision monitor's `range` source and `limit` action may
  need Iron or later [verify]. Also `sick_safetyscanners2` (source build) and the sonar ADC path.
- Topic and frame names (`/scan_s01`, `/scan_s02`, `/sonar/<segment>`, `scanner_s01`, `scanner_s02`)
  are placeholders; they follow the base URDF's sensor frames (`sim/assets/base/base.urdf`).

## Launch on the research computer (once decided)

1. Source the chosen distribution and the workspace (`robot/`) with the scanner and sonar drivers.
2. Start the sensor drivers; check `/scan_s01`, `/scan_s02` at 33 Hz and the eight `sensor_msgs/Range`
   topics, all stamped, with the `base_link` transforms from the base URDF.
3. Localisation: ground truth in simulation (a `map -> odom` publisher from the twin); AMCL on a
   prebuilt map on the robot (docs/02). A `map_server` serves the floor plan (walls, doors, fixed
   furniture) to the planner only.
4. `ros2 launch nav2_bringup navigation_launch.py params_file:=baselines/nav2/nav2_params.yaml` (the
   controller, planner and costmap nodes), then the velocity smoother and the collision monitor with
   the same file, under one lifecycle manager. Remap so the chain is controller_server -> `cmd_vel_nav`
   -> smoother -> `cmd_vel_smoothed` -> collision monitor -> `cmd_vel`. `bt_navigator` is not used for
   the trial: the harness sends the shared SmacPlanner2D path (the one every controller follows, docs/05
   5.2) to controller_server's `FollowPath` action and reads `cmd_vel`; planner_server only produces that
   path and does not replan during a trial [design; a thin launch file is the only code to write, in
   `robot/`, not here].
5. In the twin the harness bridges the scan, range, odometry and `cmd_vel` topics through the narrow
   link (docs/06) and applies the 20 ms command delay.

## Choices the plan leaves open (stand-ins)

- **Speed cap.** Nav2 limits axes, not the norm: `vx_max = vy_max = 0.4` allows 0.57 m/s on a
  diagonal. The 0.4 m/s cap (docs/05 6.7) is applied to Nav2's `cmd_vel` by the harness's saturation
  stage (the same one every controller passes), not by Nav2 [verify].
- **Holonomic, no HM-c.** Nav2 drives vy freely, reported as omnidirectional (docs/04 Other references);
  the learned policies under HM-c are not compared to it on action space.
- **a_max, alpha_max, omega_max** are unregistered (the twin applies no rate limit); the smoother and
  MPPI values are stand-ins.
- **Placeholder fields.** The twin's front-only rectangles (protective 3.0 m by 0.832 m, warning 4.0 m
  by 1.432 m) are in the file but `enabled: false`: the protective one is breached on 75% of steps, so as a
  stop it would freeze Nav2. The active monitor is the footprint polygon with `approach`. Whether the
  fields act, as in L0, or only log, as in the twin, is a PI decision; real fields come from the PLC read-out (WP0).
- **Footprint** is the base's outline; sonar beam, range and minimum range are the
  twin's placeholders until the data sheet is read.

## Tuning (one shared budget, docs/04 and docs/06)

16 evaluations over: MPPI `temperature`, `gamma`, `vx_std`, `vy_std`, `wz_std`, `CostCritic.cost_weight`,
`PathAlignCritic.cost_weight`, plus the shared inflation radius. Marked "(tuned)" where it applies. The
configuration is then frozen, hashed, and released with the results (docs/04); the global planner is
never tuned.
