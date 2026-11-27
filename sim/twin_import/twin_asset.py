"""The twin as an Isaac Lab articulation: converted once, mimic fix, kinematic base, bumpers held.

Isaac Lab environment only, after app start. ``convert_twin`` converts sim/assets/base/base.urdf
with the WP0 spike s3 settings (fixed joints kept for the sensor frames) but a floating base, into
~/data/flybrain/sim/twin_usd/scene/ (reused while the URDF and settings are unchanged: no forced
conversion, so no new copy per run) and applies ``usd_fix.fix_mimics`` (idempotent). Caution: when the
settings change, the converter writes a new ``base_<n>/`` beside the old folder but still
reports the old path (seen 2026-10-07); clear USD_DIR after changing any setting here.

``twin_cfg``: a floating base moved kinematically by the episode (pose and velocity written each
physics step from the swerve forward kinematics of the measured wheel states); collisions off, gravity
off. A fixed base cannot be moved: importer 3.0 applies the articulation root API to base_link, so its
``root_joint`` (fix_base=True) is a weld outside the articulation that pulls the base back to the
origin (is_fixed_base reads False, seen 2026-10-07), and ``fix_root_link`` cannot rewrite the root
across the reference (Isaac Lab raises). Actuators: the four steer joints in position, the four drive
joints in velocity, every other non-mimic moving joint (the bumper slides) held at 0; mimic followers
carry no drive.
"""

from __future__ import annotations

import re
from pathlib import Path

from sim.spike._common import SIM_HOME
from sim.twin_import.urdf_model import UrdfModel

REPO = Path(__file__).resolve().parents[2]
URDF = REPO / "sim" / "assets" / "base" / "base.urdf"
USD_DIR = SIM_HOME / "twin_usd" / "scene"
BASE_LINK = "Geometry/base_link"  # under the articulation prim, as URDF importer 3.0 nests links
STEER_GAINS = (100.0, 5.0)  # N m / rad, N m s / rad [design: until system identification]
DRIVE_DAMPING = 5.0  # N m s / rad, velocity drive [design]
HOLD_GAINS = (1.0e5, 1.0e3)  # as the s3 leader drive


def convert_twin() -> tuple[str, list[dict]]:
    """Convert (or reuse) the twin USD and fix its mimic joints; return (usd path, fix rows)."""
    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

    from sim.twin_import.usd_fix import fix_mimics

    conv = UrdfConverter(
        UrdfConverterCfg(
            asset_path=str(URDF),
            usd_dir=str(USD_DIR),
            usd_file_name="twin.usd",
            force_usd_conversion=False,
            make_instanceable=False,
            fix_base=False,  # see the module docstring: fix_base=True welds the base outside the articulation
            merge_fixed_joints=False,
            self_collision=False,
            joint_drive=UrdfConverterCfg.JointDriveCfg(
                gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                    stiffness=HOLD_GAINS[0], damping=HOLD_GAINS[1]
                ),
                target_type="position",
            ),
        )
    )
    return conv.usd_path, fix_mimics(conv.usd_path, UrdfModel.read(URDF))


def twin_cfg(usd_path: str, prim_path: str, model: UrdfModel, steer: list[str], drive: list[str], pos):
    """ArticulationCfg of the twin with the steer, drive and held actuator groups."""
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg

    def names(js):
        return [re.escape(n) for n in js]

    swerve = set(steer + drive)  # held: every moving, non-mimic joint outside the swerve modules
    held = [j.name for j in model.joints.values() if j.is_moving and not j.is_mimic and j.name not in swerve]
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=usd_path,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=32,
                solver_velocity_iteration_count=4,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=tuple(pos), joint_pos={".*": 0.0}),
        actuators={
            "steer": ImplicitActuatorCfg(
                joint_names_expr=names(steer), stiffness=STEER_GAINS[0], damping=STEER_GAINS[1]
            ),
            "drive": ImplicitActuatorCfg(joint_names_expr=names(drive), stiffness=0.0, damping=DRIVE_DAMPING),
            "held": ImplicitActuatorCfg(
                joint_names_expr=names(held), stiffness=HOLD_GAINS[0], damping=HOLD_GAINS[1]
            ),
        },
    )
