"""Spike 2: OpenCV fisheye cameras with the measured intrinsics; rendered field and projection.

Mode ``single`` (default) renders one camera at 1920 x 1200 and one at the sampler size 240 x 150
(docs/05 section 2.3), both with Isaac Lab's ``OpenCvFisheyeDistortionCfg`` set from docs/05
section 2.1 (f = 460 px, principal point (960, 600), k = 0.07, 0.0061, -0.0018, -0.00037; scaled to
the render size), inside a uniform dome light with small emissive markers at known directions.

Measures:
- the rendered field: per azimuth bin where the image circle lies inside the frame, the largest angle
  off the boresight of a rendered (non-black) pixel, through the inverse OpenCV fisheye model; the
  median over bins is the field limit, and the matching radius the image circle;
- the projection: marker centroids against cv2.fisheye.projectPoints (and this repo's model) at
  angles 0 to 88 deg; max and RMS pixel error at full resolution;
- the spread of both over repeated renders of the static stage (denoiser).

Expected (platform simulator, Isaac Sim 6.0.1; docs/02 section 4, docs/06 section 3.2): field limit
90.1 deg, image circle radius 845.7 px at f = 460 px. Pass: field limit >= 88 deg (the sampler's
cut, docs/05 section 2.3), 240 x 150 limit within 1 deg of the full-resolution one, every marker found
and max projection error <= 1.0 px at full resolution [design: provisional threshold].

Mode ``tiled`` renders the four base fisheyes at their docs/05 poses in N environments (default 64)
at the sampler size, as tiles, and measures frame rate and GPU memory against the 24 GB limit.
Estimate in docs/decisions/wp0-simulator-route.md section 1.4: 8 to 16 GB.

Run (licence accepted, GPU approved):
    export OMNI_KIT_ACCEPT_EULA=YES
    scripts/polite_run.sh -g 1 -t spike-s2 -- ~/data/flybrain/sim/isaaclab-3.0/.venv/bin/python \
        sim/spike/s2_fisheye_field.py
    scripts/polite_run.sh -g 1 -t spike-s2t -- ~/data/flybrain/sim/isaaclab-3.0/.venv/bin/python \
        sim/spike/s2_fisheye_field.py --mode tiled --num_envs 64 --width 240 --height 150

Exit status: 0 pass, 1 a check failed, 2 exception, 3 preflight refused.
[verify] items: the dome light is visible to the fisheye in every direction and the renderer leaves
pixels beyond its field black; emissive PreviewSurface markers render without lighting; Camera
'ros' offset convention gives an image with x right and y down; the renderer reads the principal
point in OpenCV pixel-centre coordinates and honours image_size when it equals the render size.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sim.spike._common import Spike, preflight, run_guarded, start_app, to_numpy

gpu = preflight()

from isaaclab.app import AppLauncher  # noqa: E402

DOME_INTENSITY = 1000.0
MARKER_DISTANCE_M, MARKER_RADIUS_M = 4.0, 0.04

parser = argparse.ArgumentParser(description="Spike 2: fisheye field and projection")
parser.add_argument("--mode", choices=("single", "tiled"), default="single")
parser.add_argument("--width", type=int, default=240, help="tiled mode render width")
parser.add_argument("--height", type=int, default=150, help="tiled mode render height")
parser.add_argument("--num_envs", type=int, default=64, help="tiled mode environments")
parser.add_argument("--settle", type=int, default=64, help="frames rendered before reading (denoiser)")
parser.add_argument("--repeats", type=int, default=3)
parser.add_argument("--frames", type=int, default=120, help="tiled mode frames timed")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True

spike = Spike(f"s2_fisheye_{args.mode}", vars(args), gpu=gpu)
app = start_app(spike, args)  # held until the hard exit


def camera_cfg(model, prim_path, pos, quat_xyzw):
    import isaaclab.sim as sim_utils
    from isaaclab.sensors.camera import CameraCfg
    from isaaclab_physx.renderers import IsaacRtxRendererCfg
    from isaaclab_physx.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererGlobalSettingsCfg

    distortion = sim_utils.OpenCvFisheyeDistortionCfg(
        fx=model.fx,
        fy=model.fy,
        cx=model.cx,
        cy=model.cy,
        image_size=(model.width, model.height),
        k1=model.k[0],
        k2=model.k[1],
        k3=model.k[2],
        k4=model.k[3],
    )
    return CameraCfg(
        prim_path=prim_path,
        width=model.width,
        height=model.height,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(clipping_range=(0.01, 100.0), distortion=distortion),
        offset=CameraCfg.OffsetCfg(pos=pos, rot=quat_xyzw, convention="ros"),
        # docs/05 section 2.1: temporal anti-aliasing and DLSS off
        renderer_cfg=IsaacRtxRendererCfg(
            global_settings=IsaacRtxRendererGlobalSettingsCfg(antialiasing_mode="Off", enable_dlssg=False)
        ),
    )


def single(sp: Spike) -> None:
    import isaaclab.sim as sim_utils
    import numpy as np
    from isaaclab.sensors.camera import Camera

    from sim.spike.fisheye_measure import field_limit, marker_directions, match_markers
    from sim.twin_import.camera_model import (
        BASE_FISHEYE,
        PLATFORM_FIELD_LIMIT_DEG,
        PLATFORM_IMAGE_CIRCLE_PX,
        SAMPLER_LIMIT_DEG,
        SAMPLER_SIZE,
    )
    from sim.twin_import.frames import BODY_TO_OPTICAL, matrix_to_quat_xyzw

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device="cuda:0", dt=1 / 60))
    dome = sim_utils.DomeLightCfg(
        intensity=DOME_INTENSITY, color=(0.6, 0.6, 0.6), visible_in_primary_ray=True
    )
    dome.func("/World/dome", dome)
    # camera body frame = world (boresight +x, z up); optical frame from the URDF convention
    q = matrix_to_quat_xyzw(BODY_TO_OPTICAL)
    full = BASE_FISHEYE
    low = BASE_FISHEYE.scaled(*SAMPLER_SIZE)
    cams = {
        "full": Camera(camera_cfg(full, "/World/cam_full", (0.0, 0.0, 0.0), q)),
        "low": Camera(camera_cfg(low, "/World/cam_low", (0.0, 0.0, 0.0), q)),
    }
    markers = marker_directions(full)
    dirs = np.array([d for _, d in markers])
    mat = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 0.0), emissive_color=(0.0, 50.0, 0.0))
    for i, (_, d) in enumerate(markers):
        world = BODY_TO_OPTICAL @ d * MARKER_DISTANCE_M  # optical ray to body (= world) frame
        sph = sim_utils.SphereCfg(radius=MARKER_RADIUS_M, visual_material=mat)
        sph.func(f"/World/markers/m{i:02d}", sph, translation=tuple(float(v) for v in world))
    sp.metric("n_markers", len(markers))
    sim.reset()
    dt = sim.get_physics_dt()

    limits = {"full": [], "low": []}
    radii = {"full": [], "low": []}
    proj_err = []
    for rep in range(args.repeats):
        for _ in range(args.settle):
            sim.step()
            for c in cams.values():
                c.update(dt)
                c.data.output["rgb"]  # renders on read (Isaac Lab 3.0); update alone does not
        for key, model in (("full", full), ("low", low)):
            rgb = to_numpy(cams[key].data.output["rgb"])[0].astype(np.int32)
            if rep == 0:
                np.save(sp.out_dir / f"rgb_{key}.npy", rgb.astype(np.uint8))
                sp.artifacts.append(str(sp.out_dir / f"rgb_{key}.npy"))
            rendered = rgb.sum(axis=-1) > 6
            lim, rad, nb = field_limit(model, rendered)
            limits[key].append(lim)
            radii[key].append(rad * full.fx / model.fx if rad is not None else None)
            if rep == 0:
                # background check: everything within 80 deg must be rendered
                vv, uu = np.mgrid[0 : model.height, 0 : model.width]
                th = np.degrees(model.pixel_theta(uu, vv))
                inner = th < 80
                sp.check(
                    f"{key}_background_rendered_within_80deg",
                    float(rendered[inner].mean()) > 0.99,
                    round(float(rendered[inner].mean()), 4),
                    "> 0.99",
                )
                sp.metric(f"{key}_usable_azimuth_bins", nb)
            if key == "full":
                green = (rgb[..., 1] > rgb[..., 0] + 60) & (rgb[..., 1] > rgb[..., 2] + 60)
                proj_err.append(match_markers(green, model.project(dirs)))

    # cv2 cross-check of the model used for the predictions (opencv is in the Isaac Lab environment)
    import cv2

    pts = dirs.astype(np.float64).reshape(-1, 1, 3)
    img, _ = cv2.fisheye.projectPoints(pts, np.zeros(3), np.zeros(3), full.opencv_K(), full.opencv_D())
    dev = float(np.abs(img.reshape(-1, 2) - full.project(dirs)).max())
    sp.check("model_matches_cv2_fisheye", dev < 1e-6, dev, "< 1e-6 px")

    lim_full = [x for x in limits["full"] if x is not None]
    lim_low = [x for x in limits["low"] if x is not None]
    sp.metric("field_limit_full_deg", lim_full)
    sp.metric("field_limit_low_deg", lim_low)
    sp.metric("image_circle_full_px", radii["full"])
    sp.metric("image_circle_low_px_fullres_equiv", radii["low"])
    sp.metric(
        "platform_simulator_6_0_1",
        {"field_limit_deg": PLATFORM_FIELD_LIMIT_DEG, "image_circle_px": PLATFORM_IMAGE_CIRCLE_PX},
    )
    sp.metric("projection", proj_err)
    edge = math.degrees(float(full.pixel_theta(0.0, full.cy)))
    sp.metric("frame_edge_theta_deg", round(edge, 3))
    if lim_full and max(lim_full) > 95.0:
        sp.metric(
            "field_limit_note", "beyond 95 deg: bins chosen for a 95-deg circle; limit may be frame-bound"
        )
    if lim_full:
        sp.check(
            "field_limit_ge_88deg",
            min(lim_full) >= SAMPLER_LIMIT_DEG,
            round(min(lim_full), 3),
            f">= {SAMPLER_LIMIT_DEG} (6.0.1: {PLATFORM_FIELD_LIMIT_DEG})",
        )
        sp.metric("field_limit_spread_deg", round(max(lim_full) - min(lim_full), 4))
    else:
        sp.check("field_limit_measured", False, None, "a rendered field edge inside the frame")
    if lim_full and lim_low:
        d = abs(float(np.median(lim_low)) - float(np.median(lim_full)))
        sp.check("sampler_size_field_matches_full", d <= 1.0, round(d, 3), "<= 1.0 deg")
    ok_found = all(p["found"] == len(markers) for p in proj_err)
    sp.check("all_markers_found", ok_found, [p["found"] for p in proj_err], len(markers))
    max_err = max((p["max_px"] for p in proj_err if p["max_px"] is not None), default=None)
    sp.check(
        "projection_max_err_le_1px", max_err is not None and max_err <= 1.0, max_err, "<= 1.0 px [design]"
    )


def tiled(sp: Spike) -> None:
    import isaaclab.sim as sim_utils
    import numpy as np
    import torch
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.utils import configclass

    from sim.twin_import import reference as ref
    from sim.twin_import.camera_model import BASE_FISHEYE
    from sim.twin_import.frames import BODY_TO_OPTICAL, matrix_to_quat_xyzw, rpy_to_matrix

    # The environments and cameras go through Isaac Lab's InteractiveScene (clone plan, then one
    # camera prim per environment). Hand-made env_<i> Xforms with a regex camera path left the
    # camera's own replication without a clone plan: 1,984 camera prims against 31,744 "environments".
    model = BASE_FISHEYE.scaled(args.width, args.height)
    rng = np.random.default_rng(0)

    def box(k):
        ang = 2 * math.pi * k / 6
        return AssetBaseCfg(
            prim_path=f"{{ENV_REGEX_NS}}/box_{k}",
            spawn=sim_utils.CuboidCfg(
                size=(0.4, 0.4, 1.0),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=tuple(float(c) for c in rng.uniform(0.1, 0.9, 3))
                ),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(2.0 * math.cos(ang), 2.0 * math.sin(ang), 0.5)),
        )

    def camera(cid, x, y, z, yaw):
        body = rpy_to_matrix(0.0, 0.0, yaw)
        plane = np.array([x, y, z]) - ref.IMAGE_PLANE_BEHIND_FACE_M * body[:, 0]
        q = matrix_to_quat_xyzw(body @ BODY_TO_OPTICAL)
        return camera_cfg(model, f"{{ENV_REGEX_NS}}/{cid}", tuple(float(v) for v in plane), q)

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
        dome = AssetBaseCfg(
            prim_path="/World/dome",
            spawn=sim_utils.DomeLightCfg(intensity=DOME_INTENSITY, color=(0.8, 0.8, 0.8)),
        )
        # boxes box_0 .. box_5 and cameras C01 .. C04 (class-body namespace; configclass annotates them)
        for _k in range(6):
            locals()[f"box_{_k}"] = box(_k)
        for _cid, ((_x, _y, _z), _yaw) in ref.FISHEYE_FRONT_FACES.items():
            locals()[_cid] = camera(_cid, _x, _y, _z, _yaw)
        del _k, _cid, _x, _y, _z, _yaw

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device="cuda:0", dt=1 / 60))
    scene = InteractiveScene(SceneCfg(num_envs=args.num_envs, env_spacing=8.0))
    cams = [scene[cid] for cid in ref.FISHEYE_FRONT_FACES]
    sim.reset()
    dt = sim.get_physics_dt()

    def frame():
        # Camera.update only marks the buffers outdated; the render happens when the data is read.
        sim.step()
        for c in cams:
            c.update(dt)
            c.data.output["rgb"]

    for _ in range(args.settle):
        frame()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(args.frames):
        frame()
    torch.cuda.synchronize()
    elapsed = time.time() - t
    fps = args.frames / elapsed
    sp.metric("frames_per_s", round(fps, 2))
    sp.metric("tiles_per_s", round(fps * 4 * args.num_envs, 1))
    sp.metric("megapixels_per_frame", round(4 * args.num_envs * args.width * args.height / 1e6, 2))
    stds = []
    for c in cams:
        rgb = to_numpy(c.data.output["rgb"]).astype(np.float32)
        sp.check(
            f"{c.cfg.prim_path.split('/')[-1]}_shape",
            rgb.shape[:3] == (args.num_envs, args.height, args.width),
            rgb.shape,
            (args.num_envs, args.height, args.width, 3),
        )
        stds.append(rgb.reshape(rgb.shape[0], -1).std(axis=1))
    stds = np.stack(stds)
    sp.check(
        "every_tile_not_constant", bool((stds > 1.0).all()), int((stds <= 1.0).sum()), "0 constant tiles"
    )
    np.save(
        sp.out_dir / "env0_tiles.npy",
        np.stack([to_numpy(c.data.output["rgb"])[0] for c in cams]).astype(np.uint8),
    )
    sp.artifacts.append(str(sp.out_dir / "env0_tiles.npy"))


run_guarded(spike, single if args.mode == "single" else tiled)
