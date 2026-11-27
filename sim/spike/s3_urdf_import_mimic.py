"""Spike 3: import the twin URDF, rewrite the mimic joints in USD units, check every follower.

Steps: convert sim/assets/base/base.urdf (the base and its sensors, no gear trains, primitive
geometry) with Isaac Lab's UrdfConverter (fixed base, fixed joints kept so the
sensor frames survive, not instanceable) into ~/data/flybrain/sim/twin_usd/; then, unless --no_fix,
sim.twin_import.usd_fix rewrites each mimic coefficient in USD units and zeroes each follower's drive;
then spawn the articulation and, for each mimic leader alone, drive it to mid-range, settle, and
compare every follower with q_f = m q_l + c (docs/06 section 3.2: within 1 mm or 1 mrad). Also
checks that every URDF moving joint is in the articulation and every sensor frame exists at its URDF
pose (1 mm) at the zero pose.

Expected (sim/twin_import/check_twin.py): 68 links, 67 joints, 8 mimic joints led by the 8 bumper
slides; all 8 pairs change coefficient in USD units (revolute followers of prismatic leaders); 31
sensors. On Isaac Sim 6.0.1 the importer wrote SI multipliers that
PhysX read as degrees (platform simulator); run once with --no_fix to record whether 6.1 still does.

Run (licence accepted, GPU approved):
    export OMNI_KIT_ACCEPT_EULA=YES
    scripts/polite_run.sh -g 1 -t spike-s3raw -- ~/data/flybrain/sim/isaaclab-3.0/.venv/bin/python \
        sim/spike/s3_urdf_import_mimic.py --no_fix
    scripts/polite_run.sh -g 1 -t spike-s3 -- ~/data/flybrain/sim/isaaclab-3.0/.venv/bin/python \
        sim/spike/s3_urdf_import_mimic.py

Exit status: 0 pass, 1 a check failed, 2 exception, 3 preflight refused.
Seen on the first runs (2026-10-07): URDF importer 3.0 keeps fixed-joint links as prims with
merge_fixed_joints=False; mimic followers are articulation joints; joint prim names equal URDF joint
names; the importer writes NewtonMimicAPI with the URDF multiplier unchanged (see usd_fix); the
implicit actuator on the leaders only, with follower drives zeroed, lets the mimic constraint move them.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sim.spike._common import SIM_HOME, Spike, preflight, run_guarded, start_app

gpu = preflight()

from isaaclab.app import AppLauncher  # noqa: E402

URDF = Path(__file__).resolve().parents[2] / "sim" / "assets" / "base" / "base.urdf"
STIFFNESS, DAMPING = 1.0e5, 1.0e3  # leader drive [design]

parser = argparse.ArgumentParser(description="Spike 3: URDF import and mimic check")
parser.add_argument("--no_fix", action="store_true", help="skip the USD mimic rewrite (raw importer check)")
parser.add_argument("--settle_steps", type=int, default=240, help="physics steps after each leader move")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

spike = Spike("s3_urdf_import_mimic" + ("_raw" if args.no_fix else ""), vars(args), gpu=gpu)
app = start_app(spike, args)  # held until the hard exit


def body(sp: Spike) -> None:
    import isaaclab.sim as sim_utils
    import numpy as np
    import torch
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

    from sim.twin_import.mimic_units import tolerance
    from sim.twin_import.urdf_model import UrdfModel

    model = UrdfModel.read(URDF)
    unresolved = model.unresolved_meshes()
    sp.check("urdf_meshes_resolve", not unresolved, len(unresolved), 0)
    sp.metric("urdf_counts", model.counts())

    usd_dir = SIM_HOME / "twin_usd" / ("raw" if args.no_fix else "fixed")
    t = time.time()
    conv = UrdfConverter(
        UrdfConverterCfg(
            asset_path=str(URDF),
            usd_dir=str(usd_dir),
            usd_file_name="twin.usd",
            force_usd_conversion=True,
            make_instanceable=False,
            fix_base=True,
            merge_fixed_joints=False,  # keep the sensor frames
            self_collision=False,
            joint_drive=UrdfConverterCfg.JointDriveCfg(
                gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=STIFFNESS, damping=DAMPING),
                target_type="position",
            ),
        )
    )
    usd_path = conv.usd_path
    sp.metric("convert_s", round(time.time() - t, 2))
    sp.metric("usd_path", usd_path)

    if not args.no_fix:
        from sim.twin_import.usd_fix import fix_mimics

        rows = fix_mimics(usd_path, model)
        sp.metric("mimic_fix_rows", rows)
        errors = [r for r in rows if "error" in r]
        sp.check("mimic_fix_applied", not errors, [r["follower"] + ": " + r["error"] for r in errors], [])

    sim = sim_utils.SimulationContext(
        sim_utils.SimulationCfg(device="cuda:0", dt=1 / 240, gravity=(0.0, 0.0, 0.0))
    )
    leaders = model.leaders()
    driven = [j.name for j in model.joints.values() if j.is_moving and not j.is_mimic]
    robot = Articulation(
        ArticulationCfg(
            prim_path="/World/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=usd_path,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=False,
                    solver_position_iteration_count=32,
                    solver_velocity_iteration_count=4,
                ),
            ),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
            actuators={
                "driven": ImplicitActuatorCfg(
                    joint_names_expr=[re.escape(n) for n in driven],
                    stiffness=STIFFNESS,
                    damping=DAMPING,
                )
            },
        )
    )
    sim.reset()
    names = list(robot.joint_names)
    moving = [j.name for j in model.joints.values() if j.is_moving]
    missing = [n for n in moving if n not in names]
    sp.check("all_moving_joints_in_articulation", not missing, missing, [])
    sp.metric("articulation_joints", len(names))

    # sensor frames at the zero pose
    from pxr import Usd, UsdGeom

    stage = sim_utils.get_current_stage()
    xcache = UsdGeom.XformCache(Usd.TimeCode.Default())
    by_name = {p.GetName(): p for p in stage.Traverse() if str(p.GetPath()).startswith("/World/Robot")}
    frame_err, frame_missing = {}, []
    for name, pose in model.sensor_frames().items():
        prim = by_name.get(name)
        if prim is None:
            frame_missing.append(name)
            continue
        m = xcache.GetLocalToWorldTransform(prim)
        frame_err[name] = float(np.linalg.norm(np.array(m.ExtractTranslation()) - pose[:3, 3]))
    sp.check("sensor_frames_present", not frame_missing, frame_missing, [])
    worst = max(frame_err.values(), default=None)
    sp.check("sensor_frames_at_urdf_pose_1mm", worst is not None and worst <= 1e-3, worst, "<= 0.001 m")

    # mimic tracking: each leader alone to mid-range, every follower against q_f = m q_l + c
    dt = sim.get_physics_dt()
    idx = {n: i for i, n in enumerate(names)}
    results = []
    for lead_name in leaders:
        lead = model.joints[lead_name]
        lo, hi = (lead.lower or 0.0), (lead.upper or 0.0)
        target = 0.5 * (lo + hi) if hi != lo else 0.0
        zero = torch.zeros((1, len(names)), device="cuda:0")
        robot.write_joint_position_to_sim_index(position=zero)
        tgt = torch.zeros((1, len(driven)), device="cuda:0")
        tgt[0, driven.index(lead_name)] = target
        robot.actuators.target_command.set_position_index(
            value=tgt, joint_ids=[idx[n] for n in driven], env_ids=None
        )
        for _ in range(args.settle_steps):
            robot.write_data_to_sim()
            sim.step()
            robot.update(dt)
        q = robot.data.joint_pos.torch[0].detach().cpu().numpy()
        q_lead = float(q[idx[lead_name]])
        for f in (j for j in model.mimics() if j.mimic_of == lead_name):
            if f.name not in idx:
                results.append({"leader": lead_name, "follower": f.name, "error": "not in articulation"})
                continue
            exp = f.multiplier * q_lead + f.offset
            err = abs(float(q[idx[f.name]]) - exp)
            results.append(
                {
                    "leader": lead_name,
                    "leader_target": target,
                    "leader_pos": q_lead,
                    "follower": f.name,
                    "expected": exp,
                    "actual": float(q[idx[f.name]]),
                    "abs_err": err,
                    "tol": tolerance(f.type),
                    "pass": err <= tolerance(f.type),
                }
            )
        sp.metric(f"leader_{lead_name}_reached", {"target": target, "pos": q_lead})
    sp.metric("mimic_tracking", results)
    failing = [r["follower"] for r in results if not r.get("pass")]
    sp.check(
        "every_follower_within_1mm_or_1mrad",
        not failing and len(results) == len(model.mimics()),
        failing,
        f"all {len(model.mimics())} followers pass",
    )


run_guarded(spike, body)
