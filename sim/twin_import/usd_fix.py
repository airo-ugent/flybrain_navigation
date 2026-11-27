"""Rewrite the imported twin's mimic joints in USD units and turn the followers' drives off.

Runs only in the Isaac Lab environment, after the app has started (it needs ``pxr``). It edits the
converted USD that sim/spike/s3_urdf_import_mimic.py writes under ~/data/flybrain/sim/twin_usd/, never
the URDF.

docs/06 section 3.2: the URDF importer on Isaac Sim 6.0.1 wrote SI multipliers that PhysX read as
degrees, and left drives on the followers. This module reads what the importer authored, corrects only
the unit scale (sim.twin_import.mimic_units.corrected_gearing keeps the importer's sign), zeroes
follower drives, and returns a row per follower for the report. The physics tracking check decides
whether it worked.

Isaac Sim 6.1 (URDF importer 3.0, read from the converted twin on 2026-10-07) writes single-apply
``NewtonMimicAPI`` on the follower joint in ``payloads/Physics/physics.usda``, with
``newton:mimicCoef1`` (multiplier, copied unchanged from the URDF, so rad/m on a revolute follower
of a prismatic leader where USD needs deg/m), ``newton:mimicCoef0`` (offset, already converted to
degrees on a revolute follower; schema default 0) and the relationship ``newton:mimicJoint``. Form
q_f = coef0 + coef1 q_l in USD units. PhysX simulates it through the ``omni.physics.isaacsimready``
compatibility layer; no ``PhysxMimicJointAPI`` is authored. The Newton schema documents mixed
angular/linear pairs as unsupported [verify: the tracking check is the evidence]. The 6.0.1
encoding (``PhysxMimicJointAPI:<axis>``) is not handled; a follower without ``NewtonMimicAPI`` is
reported as an error.

Drives: ``PhysicsDriveAPI:<angular|linear>`` with ``drive:<axis>:physics:stiffness``, ``:damping`` and
``:maxForce``.
"""

from __future__ import annotations

import math
from pathlib import Path

from sim.twin_import.mimic_units import corrected_gearing, to_usd
from sim.twin_import.urdf_model import UrdfModel

NEWTON_MIMIC_SCHEMA = "NewtonMimicAPI"  # Isaac Sim 6.1, URDF importer 3.0
DRIVE_SCHEMA = "PhysicsDriveAPI"


def fix_mimics(usd_path: str | Path, urdf: UrdfModel) -> list[dict]:
    """Correct mimic gearing and offsets in place (root layer overrides); return one row per follower."""
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"cannot open {usd_path}")
    prims = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint):
            prims.setdefault(prim.GetName(), prim)
    rows = []
    for j in urdf.mimics():
        lead = urdf.joints[j.mimic_of]
        m_usd, c_usd = to_usd(j.type, lead.type, j.multiplier, j.offset)
        prim = prims.get(j.name)
        row = {
            "follower": j.name,
            "leader": lead.name,
            "multiplier_si": j.multiplier,
            "multiplier_usd": m_usd,
            "found": prim is not None,
        }
        rows.append(row)
        if prim is None:
            row["error"] = "joint prim not found in the converted USD"
            continue
        schemas = list(prim.GetAppliedSchemas())
        if NEWTON_MIMIC_SCHEMA not in schemas:
            row["error"] = f"expected {NEWTON_MIMIC_SCHEMA} on the follower, found {schemas}"
            continue
        if _fix_newton(prim, row, lead.name, j.multiplier, m_usd, c_usd):
            row["drives_zeroed"] = _zero_drives(prim)
    stage.GetRootLayer().Save()
    return rows


def _fix_newton(prim, row: dict, lead: str, m_si: float, m_usd: float, c_usd: float) -> bool:
    """NewtonMimicAPI: q_f = coef0 + coef1 q_l; rewrite coef1 in USD units and coef0 = c_usd."""
    from pxr import Sdf

    row["mimic_schema"] = NEWTON_MIMIC_SCHEMA
    targets = [str(t) for t in prim.GetRelationship("newton:mimicJoint").GetTargets()]
    row["reference_joint"] = targets
    if not targets or Path(targets[0]).name != lead:
        row["error"] = f"reference joint {targets} is not the URDF leader {lead}"
        return False
    authored_g = _authored(prim, "newton:mimicCoef1", 1.0)  # schema defaults
    authored_o = _authored(prim, "newton:mimicCoef0", 0.0)
    row.update(authored_gearing=authored_g, authored_offset=authored_o, sign_form="q_f = coef0 + coef1 q_l")
    new_g = corrected_gearing(authored_g, m_si, m_usd)
    row.update(written_gearing=new_g if new_g is not None else authored_g, written_offset=c_usd)
    if new_g is not None:
        prim.CreateAttribute("newton:mimicCoef1", Sdf.ValueTypeNames.Float).Set(new_g)
    if not math.isclose(authored_o, c_usd, abs_tol=1e-9):
        prim.CreateAttribute("newton:mimicCoef0", Sdf.ValueTypeNames.Float).Set(c_usd)
    return True


def _authored(prim, name: str, default: float) -> float:
    """The authored value of attribute ``name``, or the schema default when it is missing or unset."""
    attr = prim.GetAttribute(name)
    value = attr.Get() if attr else None
    return default if value is None else float(value)


def _zero_drives(prim) -> list[str]:
    """Set stiffness, damping and max force of every drive on the joint to 0; return what was zeroed."""
    zeroed = []
    for s in prim.GetAppliedSchemas():
        if not s.startswith(DRIVE_SCHEMA + ":"):
            continue
        inst = s.split(":", 1)[1]
        for name in ("stiffness", "damping", "maxForce"):
            attr = prim.GetAttribute(f"drive:{inst}:physics:{name}")
            if attr:
                attr.Set(0.0)
                zeroed.append(f"{inst}:{name}")
    return zeroed
