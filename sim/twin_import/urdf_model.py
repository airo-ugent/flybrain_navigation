"""Read the twin URDF without any simulator: counts, mimic table, mesh references, sensor frames.

Stdlib XML and numpy only, so it runs in the project environment and in the Isaac Lab environment.
The URDF is sim/assets/base/base.urdf (docs/06 section 3.2); this module never edits it.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sim.twin_import.frames import transform

# Sensor frames are named for where they sit.
SENSOR_LINK = re.compile(r"(cam|scanner|sonar|bumper_switch|localiser|imu|lidar)", re.IGNORECASE)

# The four base fisheyes, C01 to C04 (docs/05 section 1.1 and 2.1).
BASE_FISHEYES = {
    "C01": "base_cam_front",
    "C02": "base_cam_rear",
    "C03": "base_cam_left",
    "C04": "base_cam_right",
}


@dataclass(frozen=True)
class Joint:
    name: str
    type: str
    parent: str
    child: str
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    axis: tuple[float, float, float]
    lower: float | None
    upper: float | None
    mimic_of: str | None
    multiplier: float
    offset: float

    @property
    def is_mimic(self) -> bool:
        return self.mimic_of is not None

    @property
    def is_moving(self) -> bool:
        return self.type in ("revolute", "continuous", "prismatic")


@dataclass
class UrdfModel:
    path: Path
    links: list[str]
    joints: dict[str, Joint]
    meshes: list[str]

    @classmethod
    def read(cls, path: str | Path) -> UrdfModel:
        path = Path(path)
        root = ET.parse(path).getroot()
        joints: dict[str, Joint] = {}
        for j in root.findall("joint"):
            origin, axis, limit, mimic = (_attrs(j.find(tag)) for tag in ("origin", "axis", "limit", "mimic"))
            joints[j.get("name")] = Joint(
                name=j.get("name"),
                type=j.get("type"),
                parent=j.find("parent").get("link"),
                child=j.find("child").get("link"),
                xyz=_floats(origin.get("xyz")),
                rpy=_floats(origin.get("rpy")),
                axis=_floats(axis.get("xyz"), default=(1.0, 0.0, 0.0)),
                lower=float(limit["lower"]) if limit.get("lower") else None,
                upper=float(limit["upper"]) if limit.get("upper") else None,
                mimic_of=mimic.get("joint"),
                multiplier=float(mimic.get("multiplier", 1.0)),
                offset=float(mimic.get("offset", 0.0)),
            )
        links = [ln.get("name") for ln in root.findall("link")]
        meshes = [m.get("filename") for m in root.iter("mesh")]
        return cls(path=path, links=links, joints=joints, meshes=meshes)

    def counts(self) -> dict[str, int]:
        types = Counter(j.type for j in self.joints.values())
        return {
            "links": len(self.links),
            "joints": len(self.joints),
            "mimic_joints": sum(j.is_mimic for j in self.joints.values()),
            "moving_joints": sum(j.is_moving for j in self.joints.values()),
            "driven_joints": sum(j.is_moving and not j.is_mimic for j in self.joints.values()),
            **{f"type_{k}": v for k, v in sorted(types.items())},
        }

    def mimics(self) -> list[Joint]:
        return [j for j in self.joints.values() if j.is_mimic]

    def leaders(self) -> list[str]:
        return sorted({j.mimic_of for j in self.mimics()})

    def mimic_problems(self) -> list[str]:
        """Mimic followers whose leader is missing, is itself a mimic, or is continuous (PhysX refuses)."""
        out = []
        for j in self.mimics():
            lead = self.joints.get(j.mimic_of)
            if lead is None:
                out.append(f"{j.name}: leader {j.mimic_of} missing")
            elif lead.is_mimic:
                out.append(f"{j.name}: leader {lead.name} is itself a mimic")
            elif lead.type == "continuous":
                out.append(f"{j.name}: leader {lead.name} is continuous")
        return out

    def unresolved_meshes(self) -> list[str]:
        """Mesh references that do not resolve to a file (relative to the URDF, or file:// / absolute)."""
        base = self.path.resolve().parent
        missing = []
        for ref in self.meshes:
            if ref.startswith("package://"):
                missing.append(ref)
                continue
            local = ref.removeprefix("file://")
            p = Path(local) if Path(local).is_absolute() else base / local
            if not p.is_file():
                missing.append(ref)
        return missing

    def root_link(self) -> str:
        children = {j.child for j in self.joints.values()}
        roots = [ln for ln in self.links if ln not in children]
        if len(roots) != 1:
            raise ValueError(f"expected one root link, found {roots}")
        return roots[0]

    def link_poses(self) -> dict[str, np.ndarray]:
        """4 x 4 pose of every link in the root frame with every joint at zero."""
        by_parent: dict[str, list[Joint]] = {}
        for j in self.joints.values():
            by_parent.setdefault(j.parent, []).append(j)
        root = self.root_link()
        poses = {root: np.eye(4)}
        stack = [root]
        while stack:
            parent = stack.pop()
            for j in by_parent.get(parent, []):
                poses[j.child] = poses[parent] @ transform(j.xyz, j.rpy)
                stack.append(j.child)
        return poses

    def sensor_frames(self) -> dict[str, np.ndarray]:
        poses = self.link_poses()
        return {name: poses[name] for name in self.links if SENSOR_LINK.search(name)}


def _attrs(element) -> dict[str, str]:
    return element.attrib if element is not None else {}


def _floats(text: str | None, default=(0.0, 0.0, 0.0)) -> tuple[float, float, float]:
    if not text:
        return tuple(default)
    vals = tuple(float(v) for v in text.split())
    if len(vals) != 3:
        raise ValueError(f"expected three numbers, got {text!r}")
    return vals
