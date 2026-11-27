"""The four base fisheyes as Isaac Lab tiled cameras, from the frozen input map's calibration record.

``eye_cameras`` reads the ``cameras`` component of ``input_map.yaml`` (240 x 150 OpenCV fisheye model,
R_base_optical, enclosure front face) and places each camera's optical frame on the image plane,
5.8 mm behind the front face along the boresight (docs/05 section 1.1); ``scale`` renders at an integer
multiple of the map's resolution (the render parity check, docs/06 3.2), pixel centres as in
``FisheyeModel.downsampled``. ``sees`` tells which points fall inside a camera's image (no occlusion).
``camera_cfg`` (Isaac Lab environment only) renders it with ``OpenCvFisheyeDistortionCfg``, anti-aliasing
and DLSS off (docs/05 section 2.1), the settings the WP0 spike s2 measured (projection within 0.94 px).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sim.twin_import.frames import matrix_to_quat_xyzw

REPO = Path(__file__).resolve().parents[2]
INPUT_MAP = REPO / "data" / "derived" / "input_map" / "68d9cf1e77830221"  # frozen (wp3-input-map-freeze.md)
IMAGE_PLANE_OFFSET_M = 0.0058  # docs/05 section 1.1
# Isaac Lab 3.0 renders in RealTimePathTracing (its determinism setting); samples per pixel per frame
# [design]: at the default a static frame changed by 32 to 39 grey levels per pixel (2026-10-07)
SAMPLES_PER_PIXEL = 64


@dataclass(frozen=True)
class EyeCamera:
    cam_id: str
    width: int
    height: int
    f: float
    cx: float
    cy: float
    k: tuple[float, float, float, float]
    pos: tuple[float, float, float]  # optical-frame origin in base_link (m)
    quat_xyzw: tuple[float, float, float, float]  # base_link to optical frame (x right, y down, z forward)
    front_face: tuple[float, float, float]


def read_map() -> dict:
    """The frozen input map's YAML (id, part hashes, components)."""
    import yaml

    return yaml.safe_load((INPUT_MAP / "input_map.yaml").read_text(encoding="utf-8"))


def eye_cameras(doc: dict, scale: int = 1) -> list[EyeCamera]:
    """C01 to C04 from the map's ``cameras`` record, at ``scale`` times its resolution."""
    out = []
    for c in doc["components"]["cameras"]["record"]["cameras"]:
        r = np.array(c["R_base_optical"], dtype=float)
        face = np.array(c["front_face"], dtype=float)
        pos = face - IMAGE_PLANE_OFFSET_M * r[:, 2]
        m = c["model"]
        out.append(
            EyeCamera(
                cam_id=c["cam_id"],
                width=int(m["width"]) * scale,
                height=int(m["height"]) * scale,
                f=float(m["f"]) * scale,
                cx=(float(m["cx"]) + 0.5) * scale - 0.5,
                cy=(float(m["cy"]) + 0.5) * scale - 0.5,
                k=tuple(float(v) for v in m["k"]),
                pos=tuple(float(v) for v in pos),
                quat_xyzw=matrix_to_quat_xyzw(r),
                front_face=tuple(float(v) for v in face),
            )
        )
    return sorted(out, key=lambda e: e.cam_id)


def sees(cam: EyeCamera, points: np.ndarray) -> np.ndarray:
    """Whether each (..., 3) point in base_link projects into ``cam``'s image (OpenCV fisheye model)."""
    from scipy.spatial.transform import Rotation

    p = (np.asarray(points, dtype=float) - cam.pos) @ Rotation.from_quat(cam.quat_xyzw).as_matrix()
    r = np.hypot(p[..., 0], p[..., 1])
    th = np.arctan2(r, p[..., 2])
    t2 = th * th
    k1, k2, k3, k4 = cam.k
    rd = cam.f * th * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) / np.maximum(r, 1e-12)
    u, v = cam.cx + rd * p[..., 0], cam.cy + rd * p[..., 1]
    return (u >= -0.5) & (u < cam.width - 0.5) & (v >= -0.5) & (v < cam.height - 0.5)


def camera_cfg(cam: EyeCamera, prim_path: str, spp: int = SAMPLES_PER_PIXEL):
    """Isaac Lab CameraCfg of one eye camera, child of the base_link prim (offset in base_link)."""
    import isaaclab.sim as sim_utils
    from isaaclab.sensors.camera import CameraCfg
    from isaaclab_physx.renderers import IsaacRtxRendererCfg
    from isaaclab_physx.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererGlobalSettingsCfg

    distortion = sim_utils.OpenCvFisheyeDistortionCfg(
        fx=cam.f,
        fy=cam.f,
        cx=cam.cx,
        cy=cam.cy,
        image_size=(cam.width, cam.height),
        k1=cam.k[0],
        k2=cam.k[1],
        k3=cam.k[2],
        k4=cam.k[3],
    )
    return CameraCfg(
        prim_path=prim_path,
        width=cam.width,
        height=cam.height,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(clipping_range=(0.01, 100.0), distortion=distortion),
        offset=CameraCfg.OffsetCfg(pos=cam.pos, rot=cam.quat_xyzw, convention="ros"),
        update_latest_camera_pose=True,  # else data.pos_w stays at the pose of initialisation
        renderer_cfg=IsaacRtxRendererCfg(
            global_settings=IsaacRtxRendererGlobalSettingsCfg(
                antialiasing_mode="Off",
                enable_dlssg=False,
                carb_settings={"/rtx/rtpt/spp": spp},
            )
        ),
    )
