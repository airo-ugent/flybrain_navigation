"""Mimic coefficients in SI (URDF) and in USD units (PhysX), and the tracking check's tolerances.

URDF: q_follower = multiplier * q_leader + offset, with revolute positions in rad and prismatic in m.
USD and PhysX author angles in degrees and lengths in stage units (m on an Isaac Lab stage). A
coefficient between a revolute and a prismatic joint therefore changes by 180/pi, and an offset on a
revolute follower is in degrees. On Isaac Sim 6.0.1 the URDF importer wrote the SI multiplier
unchanged, which PhysX read in degrees (the platform simulator's record; docs/06 section 3.2).

Isaac Sim 6.1 authors NewtonMimicAPI, q_f = coef0 + coef1 q_l in USD units (sim/twin_import/usd_fix.py);
the 6.0.1 encoding (PhysxMimicJointAPI) is not handled and usd_fix reports such a follower as an error.
usd_fix keeps the sign the importer authored and corrects only the unit scale; the tracking check decides.
"""

from __future__ import annotations

import math

DEG_PER_RAD = 180.0 / math.pi
ANGULAR = ("revolute", "continuous")

# The platform simulator's acceptance (docs/06 section 3.2): every follower within 1 mm or 1 mrad.
TOL_LINEAR_M = 1e-3
TOL_ANGULAR_RAD = 1e-3


def unit_to_usd(joint_type: str) -> float:
    """Factor from the SI joint unit to the USD joint unit (deg per rad, or 1 for m on a metre stage)."""
    if joint_type in ANGULAR:
        return DEG_PER_RAD
    if joint_type == "prismatic":
        return 1.0
    raise ValueError(f"not a moving joint type: {joint_type}")


def to_usd(follower_type: str, leader_type: str, multiplier: float, offset: float) -> tuple[float, float]:
    """Express q_f = m q_l + c in USD units: (m_usd, c_usd) = (m * u_f / u_l, c * u_f)."""
    uf, ul = unit_to_usd(follower_type), unit_to_usd(leader_type)
    return multiplier * uf / ul, offset * uf


def scale_changed(m_si: float, m_usd: float) -> bool:
    return not math.isclose(m_si, m_usd, rel_tol=1e-12)


def tolerance(joint_type: str) -> float:
    return TOL_ANGULAR_RAD if joint_type in ANGULAR else TOL_LINEAR_M


def corrected_gearing(authored: float, m_si: float, m_usd: float) -> float | None:
    """The gearing to write, given the importer's value, or None when the importer already wrote USD units.

    Keeps the importer's sign. Returns None when |authored| already equals |m_usd|; returns
    sign(authored) * |m_usd| when |authored| equals |m_si| (the 6.0.1 failure); raises otherwise, since
    an unknown convention must not be patched blindly.
    """
    a = abs(authored)
    if math.isclose(a, abs(m_usd), rel_tol=1e-6, abs_tol=1e-12):
        return None
    if math.isclose(a, abs(m_si), rel_tol=1e-6, abs_tol=1e-12):
        return math.copysign(abs(m_usd), authored if authored != 0 else 1.0)
    raise ValueError(f"authored gearing {authored} matches neither SI {m_si} nor USD {m_usd}")
