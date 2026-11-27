# WP3 record: the pose-check bound (sprint 17, task 2)

Status: analysis done 2026-10-10 from stored results and CPU tests; one verification batch under the new rule
followed at 21:43 (last section). **A smoke, not a result, and not a gate decision or a registration.** Every
number below comes from runs made under the stand-ins for the PI's open decisions: Poisson 2 Hz at gain
0.06875 mV, band 0.5 to 5 Hz, g_fe 0.05, ties_fixed, no synapse threshold, histamine excitatory, s = 1, units
off, N3c as the type-level rung, the teacher at 1,024 samples with the 0.9 bar, g_hat zeroed, HM-c kappa_c
0.25 m, the linear law with lambda 1e-4, 20 ms delay, all-visible masks, zero arm pose, placeholder fields,
0.8 to 1.5 m/s, 64 spp, the GPU step with rate-level parity, flyvis on cuda, twin batch 20261009T083448Z,
bundle 050635f1c8d62d3b.

## The check

`base_pose_follows_writes` (sim/tasks/closed_loop_batch.py, closed_loop.py, t1_batch.py, t1_episode.py).
The base is kinematic: in every 5 ms physics step the episode writes the root pose and velocity from the
swerve forward kinematics of the measured joint states. Before each control step it reads the root pose
back and compares it with its own float64 pose moved one physics step by the written twist. The value is
the largest |x|, |y| or |yaw| difference over all steps and environments. The bound is 1e-4 m or rad.

## What the residual is

Read from `data/derived/closed_loop_batch/<run>/result.json` and the `steer` stream of every episode's
`streams.npz` (python -I, nothing rewritten).

| Runs | Residual | Steer wraps (reading crosses ±2π) |
|---|---|---|
| 2-environment smokes (092718Z, 130645Z), 2 s | 1.35e-5, 1.51e-5 | none |
| one-environment runs, 8 rooms without a wrap (e00, e01, e02, e04, e07, e08, e09, e12) | 1.25e-5 to 1.40e-5 | none |
| one-environment run, e13 | 1.47e-5 | 2, each with normal motion (≤ 0.51 rad per step) |
| one-environment runs e03, e05, e10, e14 | 6.1e-5 to 7.1e-5 | 1 or 2, with 2.5 to 2.8 rad of motion in the wrap's step |
| one-environment runs e06, e11, e15 | 1.26e-4 to 1.29e-4 | 1 to 3, with 1.4 to 2.8 rad of motion in the wrap's step |
| sprint 13 N = 8 and N = 16 (092823Z, 093609Z) | 1.29e-4, 1.28e-4 | 2 of 8 and 8 of 16 environments |
| the 21 K = 5 batches of 30 s (134325Z to 182402Z) | 1.17e-4 to 1.82e-4 (18 of 21 at 1.28e-4 to 1.31e-4) | 5 to 13 of 16 environments each |

The 22nd K = 5 batch (145054Z, N1-af82dc nominal) has no result.json. Its rerun, 185159Z (exit 1 at 21:03, old
rule), adds one more row: residual 1.28e-4, with 10 of 16 environments wrapping and 9 of them moving more than
1 rad in the wrap's step. The 426 steps counted below come from the other 21 batches. Wraps are counted per
module, events per control step (any module over 1 rad).

- **Not float32 or the origins.** The one-environment runs sit at the world origin and still fail in
  rooms e06, e11 and e15. The float32 spacing of a world coordinate is 4e-6 m at 32 to 64 m (the 16-room
  grid at 15 m spacing), about 25 times under the bound. The runs without a wrap sit at 1.3e-5 at every
  origin.
- **Not growing with time.** Steps with a large steer motion happen between t = 11.6 s and 30.0 s (426 of
  them in the K = 5 batches): a steer angle needs about 10 s of drift to reach ±2π. The 2 s smokes never
  wrap. The residual is a per-event peak, not a drift.
- **Per room, through the room's steering.** e01 and e09 (people contact at about 5 s) never wrap. e06
  and e14 wrap in 18 of 21 K = 5 batches, e13 in 17; the other wrapping rooms range from 8 to 16 of 21;
  e01 and e09 never.
- **The axis is not recorded** (the stored value is the maximum over x, y and yaw). The mechanism below
  acts as a torque on the base, so yaw is the likely axis [verify on a rerun].

**The mechanism.** The steer joints are URDF `continuous` joints. The simulator reports their position wrapped
into [-2π, 2π]: across every stored stream |steer| never exceeds 6.2832, and the 608 module wraps jump by 8.9
to 12.5 rad, which is 4π less the motion in that step. The swerve inverse kinematics (`gpu_base.Base.inverse`,
`swerve.Swerve.inverse`) set the target to the current reading plus a turn of at most π/2. With the module
flip, nothing stops that sum from drifting: the angle walks to ±2π in about a third of the episodes. A target
set just inside ±2π is held for the whole 20 ms command, while the reading crosses the wrap. Equally, a target
set just past ±2π cannot be reached in the reported range. In both cases the position drive (stiffness 100 N
m/rad) sees an error near 4π and spins the module: 79% of the steps with a wrap (426 of 539) carry more than 1
rad of motion, against at most 0.53 rad in steps without a wrap. The spin's reaction torque turns the floating
base during the physics step, away from the written pose. The saturation at about 1.29e-4 matches a capped
spin. Wrap and spin coincide in every case (426 of 426 steps over 1 rad). The cap itself is inferred [verify].

## Decision

**A write-path bug, fixed in code. The bound stays at 1e-4.** The bound is 7 times the residual of an
episode without a wrap (1.3e-5, which is the reaction of ordinary steering) and 25 times the float32
spacing of a world coordinate at 64 m, so it is not below the physics step's resolution.

The fix is one rule, `swerve.steer_rule`, which `swerve.Swerve.inverse` calls with numpy and
`gpu_base.Base.inverse` with torch. A moving module's target is kept within ±3π/2 (`swerve.STEER_EDGE`). When
the nearest target falls outside, the module takes the flipped direction, π closer to zero, with the wheel
reversed: one half-turn, which never reaches the wrap. One shift suffices for any reading in [-2π, 2π]. A
stopped module keeps its angle. From a reading inside the edge, the target moves at most π. From a reading
past the edge, possible only by overshoot, it moves at most 3π/2. The π/2 margin covers the drive's overshoot;
observed motion without a wrap is at most 0.53 rad per 20 ms.

Tests (CPU, no simulator), in `sim/tests/test_twin_scene.py` and `test_twin_batch.py`:

- inverse then forward gives the twist back for readings across [-2π, 2π];
- targets stay within ±3π/2 and within π of the reading;
- a heading command turning through 10 rad keeps the followed angle within ±3π/2 (the old rule walked it
  to 10 rad);
- the batched rule equals the numpy rule, on random readings and on a grid across [-2π, 2π].

`closed_loop_batch.py` now also stores the per-axis maximum, as the metric `pose_err_xy_yaw`.

## What a rerun would show

Not run here (no simulator in this task). With the fix, a rerun of any room that wrapped should show no
steer wrap: |steer| ≤ 3π/2 plus the overshoot in every stream. The residual should return to about
1.3e-5, plus whatever a half-turn at the edge adds. A half-turn's drive error is π, against 4π for the spin.
If the residual still passes 1e-4, look at `pose_err_xy_yaw`: a yaw-only excess points at the steer
reaction, and the next step would be the steer gains [design until system identification], not the bound.

The episodes change from the first edge event on (t > 10 s), so they no longer reproduce the recorded K = 5
episodes. The K = 5 rerun (185159Z, done 21:03) used the old rule, as did the whole chain. Mixing the two
rules in one scoring would need a note, or a full chain rerun under one rule.

## 2026-10-10: the verification batch under the new rule

The board ruled at 21:45 that one 16-room batch (connectome nominal) runs under the new rule; if the
residual returns to about 1.3e-5 with no wraps, the K = 5 chain is rerun under one rule, otherwise the
mixed rules are noted. The batch, `closed_loop_batch/20261010T194326Z` (tmux `k5-verify`, 21:43 to 21:55,
own GPU peak 9,493 MiB), exited 0. Read with python -I from its result.json and streams:

- pose check 4.17e-5, under the bound; the same arm under the old rule (134325Z) gave 1.30e-4. Per axis
  (`pose_err_xy_yaw`): x 4.10e-5, y 4.17e-5, yaw 1.47e-5.
- No steer wrap in any of the 16 streams; |steer| at most 4.53 rad, inside ±3π/2 (4.71).
- 62 steps move a module more than 0.53 rad (13 of 16 environments, from t = 11.68 s), at most 0.93 rad,
  every one toward zero from |steer| of 3.26 rad or more: the edge half-turns.

The residual is 3 times that of an episode without a wrap, not back to it, and the excess is in x and y,
not yaw. Whether the half-turns cause it is not identified [verify]; the old rule's axis stays
unrecorded. The board ruled at 21:54 that the chain is rerun under the new rule once quality pass 17 is
committed, so that all 22 batches import one tree. A smoke under the stand-ins, not a gate decision.
