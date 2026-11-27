"""Check the base URDF against the plan, without a simulator; write a JSON report.

Usage (project environment, repository root):
    uv run --frozen python -m sim.twin_import.check_twin [--urdf sim/assets/base/base.urdf]

Reports counts (links, joints, mimic joints), mimic pairs in SI and USD units, unresolved mesh
references, sensor frames at the zero pose, and the four base fisheyes' poses against docs/05 section
2.1. The report goes to out/twin_report.json (gitignored). Exit status: 0 all checks pass, 1 a check
fails, 2 input missing.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from sim.twin_import import reference as ref
from sim.twin_import.frames import BODY_TO_OPTICAL
from sim.twin_import.mimic_units import scale_changed, to_usd
from sim.twin_import.urdf_model import BASE_FISHEYES, UrdfModel

REPO = Path(__file__).resolve().parents[2]
DEFAULT_URDF = REPO / "sim" / "assets" / "base" / "base.urdf"
REPORT = REPO / "out" / "twin_report.json"


def angle_diff(a: float, b: float) -> float:
    return abs((a - b + math.pi) % (2 * math.pi) - math.pi)


def check_fisheyes(model: UrdfModel) -> tuple[list[dict], list[str]]:
    poses = model.link_poses()
    rows, issues, faces = [], [], []
    for cid, name in BASE_FISHEYES.items():
        exp_xyz, exp_yaw = ref.FISHEYE_FRONT_FACES[cid]
        face = poses.get(f"{name}_link")
        optical = poses.get(f"{name}_optical")
        if face is None or optical is None:
            issues.append(f"{cid}: frame {name}_link or {name}_optical missing")
            continue
        faces.append(face[:3, 3])
        d = face[:3, 3] - np.array(exp_xyz)
        yaw = math.atan2(face[1, 0], face[0, 0])
        # image plane: 5.8 mm behind the face along the boresight
        plane_expected = face[:3, 3] - ref.IMAGE_PLANE_BEHIND_FACE_M * face[:3, 0]
        plane_err = float(np.linalg.norm(optical[:3, 3] - plane_expected))
        # optical axes: x right, y down, z along the boresight
        rot_err = float(np.abs(optical[:3, :3] - face[:3, :3] @ BODY_TO_OPTICAL).max())
        level = abs(face[2, 0]) < 1e-9 and abs(face[2, 2] - 1) < 1e-9
        row = {
            "camera": cid,
            "frame": name,
            "front_face_m": [round(float(v), 6) for v in face[:3, 3]],
            "docs05_front_face_m": list(exp_xyz),
            "diff_mm": [round(float(v) * 1000, 3) for v in d],
            "yaw_deg": round(math.degrees(yaw), 6),
            "docs05_yaw_deg": round(math.degrees(exp_yaw), 6),
            "level_roll0": bool(level),
            "image_plane_offset_err_mm": round(plane_err * 1000, 6),
            "optical_axes_err": rot_err,
        }
        rows.append(row)
        if np.abs(d).max() > ref.ROUNDING_TOL_M:
            issues.append(f"{cid}: front face differs from docs/05 by {row['diff_mm']} mm")
        if angle_diff(yaw, exp_yaw) > ref.ANGLE_TOL_RAD:
            issues.append(f"{cid}: yaw {row['yaw_deg']} deg, docs/05 {row['docs05_yaw_deg']} deg")
        if not level:
            issues.append(f"{cid}: not level with roll 0")
        if plane_err > 1e-6 or rot_err > 1e-9:
            issues.append(f"{cid}: optical frame not 5.8 mm behind the face with x right, y down, z forward")
    if len(faces) == 4:
        centroid = np.mean(faces, axis=0)
        d = centroid - np.array(ref.EYE_ORIGIN)
        rows.append({"eye_origin_m": [round(float(v), 6) for v in centroid], "docs05": list(ref.EYE_ORIGIN)})
        if np.abs(d).max() > ref.ROUNDING_TOL_M:
            issues.append(f"eye_origin: centroid {centroid} differs from docs/05 {ref.EYE_ORIGIN}")
    return rows, issues


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    args = ap.parse_args(argv)
    if not args.urdf.is_file():
        print(f"missing URDF {args.urdf}", file=sys.stderr)
        return 2
    model = UrdfModel.read(args.urdf)
    issues: list[str] = []

    counts = model.counts()
    mimic_rows = []
    for j in model.mimics():
        lead = model.joints[j.mimic_of]
        m_usd, c_usd = to_usd(j.type, lead.type, j.multiplier, j.offset)
        mimic_rows.append(
            {
                "follower": j.name,
                "follower_type": j.type,
                "leader": lead.name,
                "leader_type": lead.type,
                "multiplier_si": j.multiplier,
                "multiplier_usd": m_usd,
                "offset_si": j.offset,
                "offset_usd": c_usd,
                "unit_scale_changes": scale_changed(j.multiplier, m_usd),
            }
        )
    issues += model.mimic_problems()
    unresolved = model.unresolved_meshes()
    if unresolved:
        issues.append(f"{len(unresolved)} mesh references do not resolve, e.g. {unresolved[:3]}")
    gear_train = [n for n in model.joints if "gear" in n.lower() or "train" in n.lower()]
    if any(model.joints[n].is_mimic for n in gear_train):
        issues.append(f"gear-train mimic joints present: {gear_train}")

    root = model.root_link()
    sensors = {
        name: {"xyz_m": [round(float(v), 6) for v in pose[:3, 3]], "parent_chain_root": root}
        for name, pose in model.sensor_frames().items()
    }
    fisheyes, fe_issues = check_fisheyes(model)
    issues += fe_issues

    report = {
        "urdf": str(args.urdf),
        "counts": counts,
        "leaders": model.leaders(),
        "mimics": mimic_rows,
        "meshes": {"references": len(model.meshes), "unresolved": unresolved},
        "sensor_frames": sensors,
        "sensors": sorted(name for name in sensors if name.endswith("_link")),
        "fisheyes": fisheyes,
        "issues": issues,
    }
    out = REPORT
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"links {counts['links']}, joints {counts['joints']} ({counts['mimic_joints']} mimic, "
        f"{counts['driven_joints']} driven), meshes {len(model.meshes)} ({len(unresolved)} unresolved)"
    )
    print(f"mimic leaders: {', '.join(model.leaders())}")
    n_scaled = sum(r["unit_scale_changes"] for r in mimic_rows)
    print(f"mimic pairs whose coefficient changes in USD units: {n_scaled}")
    n_sensors = sum(name.endswith("_link") for name in sensors)
    print(f"sensor frames: {len(sensors)} ({n_sensors} sensors; the rest are origin and optical frames)")
    for row in fisheyes:
        if "camera" in row:
            print(
                f"  {row['camera']} {row['frame']}: face {row['front_face_m']} (docs/05 "
                f"{row['docs05_front_face_m']}, diff {row['diff_mm']} mm), yaw {row['yaw_deg']} deg"
            )
    print(f"report: {out}")
    for msg in issues:
        print(f"ISSUE: {msg}")
    return 1 if issues else 0


if __name__ == "__main__":
    sys.exit(main())
