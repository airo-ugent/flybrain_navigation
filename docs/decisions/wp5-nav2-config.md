# WP5 record: Nav2 configuration (document only)

Status: written 2026-10-10 (sprint 12). Authorities: docs/06 section 2.1 (`baselines/nav2/`, one tuning
budget), docs/02 (Nav2, scanner, sonar rows), docs/05 6.7 and 5.2, docs/04 (Nav2 reference, E7-lite).
Nothing ran: no ROS 2 here. Everything below is a smoke configuration on stand-ins (Poisson background 2 Hz,
HM-c kappa_c 0.25 m, command delay 20 ms, placeholder fields, and the rest of the PI stand-in list; none
affect this file except the placeholder fields, the 20 ms delay and the speed cap).

## What exists

- `baselines/nav2/nav2_params.yaml`: controller_server (MPPI, Omni model, 2 s horizon at 20 Hz, 0.4 m/s
  axis caps, the Nav2 example's omni critics), planner_server (SmacPlanner2D, shared), local costmap
  (footprint 0.727 x 0.632 m; obstacle layer from both nanoScan3 at 0.197 m, range 5 m; range layer from
  the eight sonars; inflation), velocity_smoother, collision_monitor. Each parameter is tagged with its
  source or `[stand-in]` / `[verify]`. YAML parses; nothing else was checked.
- `baselines/nav2/README.md`: launch on the research computer, the open items, the tuned parameters.

## Sourced values

0.727 x 0.632 m footprint (docs/02); scanner poses and 0.197 m plane (twin, `sim/sensors/range.py`,
the base URDF); eight sonar headings (docs/02); MPPI Omni and SmacPlanner2D (docs/02, docs/06);
0.4 m/s cap (docs/05 6.7); 5 m perception range and 2 s horizon (docs/04 teacher); 20 Hz sync (docs/05);
placeholder fields (`sim/tasks/safety.py`). Critic weights and most MPPI numbers are Nav2 defaults as
remembered, tagged `[default]`, not checked against a release.

## Marked [verify] or [stand-in]

Every parameter name (against the release); ROS 2 distribution and the collision monitor's `range` source
and `approach`/`limit` actions in it; topic and frame names; MPPI at 20 Hz on the ZED Box; sonar beam,
range and minimum range (twin placeholders 8 deg, 5 m); omega_max, a_max, alpha_max (unregistered);
backward speed; goal tolerance; base command timeout (velocity_timeout 0.1 s).

## Open for the PI

1. The common speed cap is a norm cap; Nav2 only has axis caps. The file assumes the harness saturation
   stage clamps Nav2's `cmd_vel` too. Or lower axis caps (0.283 m/s each, which cripples straight travel).
2. Placeholder fields: shipped `enabled: false` because the protective one is breached on 75% of twin
   steps. Should they stop Nav2 (as L0 would a real run) or only log (as in the twin)?
3. The ROS 2 distribution (docs/02 pending) decides which parameter names and monitor features are valid.
4. Register omega_max, a_max, alpha_max (the smoother, MPPI and the learned policies' rate limit share them).
5. The tuned set (README, 16 evaluations) is mine; register or replace.

No stale directories created; nothing under data/ touched.
