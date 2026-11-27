"""Spike 1: headless RTX render on one GPU, without a display.

Measures: app start time; that a pinhole RTX camera renders a known scene (a red cube on a grey
ground) headless, with finite, non-constant RGB and depth; render rate; run-to-run spread of one
static stage (the unconverged denoiser of 6.0.1, docs/05 section 2.1); GPU memory growth on the
chosen card and on the others (the renderer must stay on one card).

Expected: renders without a display (DISPLAY unset; Vulkan ICD present); peak growth well under the
24 GB limit (the platform simulator's single-sensor render peaked at 5.9 GB on 6.0.1, docs/02).

Run (after the licence is accepted and GPU use is approved; the first start pulls extensions):
    export OMNI_KIT_ACCEPT_EULA=YES
    scripts/polite_run.sh -g 1 -t spike-s1 -- bash -c 'cd ~/data/flybrain/sim/isaaclab-3.0 && \
      uv run --frozen --extra isaacsim python ~/code/flybrain_navigation/sim/spike/s1_headless_render.py'

Exit status: 0 pass, 1 a check failed, 2 exception, 3 preflight refused (sim/spike/_common.py).
Isaac Lab APIs checked against the v3.0.0-EA source; items marked [verify] were not.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sim.spike._common import Spike, preflight, run_guarded, start_app, to_numpy

gpu = preflight()

from isaaclab.app import AppLauncher  # noqa: E402

WIDTH, HEIGHT = 640, 480

parser = argparse.ArgumentParser(description="Spike 1: headless RTX render")
parser.add_argument("--warmup", type=int, default=30, help="frames before measuring")
parser.add_argument("--frames", type=int, default=120, help="frames timed")
parser.add_argument("--repeats", type=int, default=4, help="static-stage repeats for the spread")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True

spike = Spike("s1_headless_render", vars(args), gpu=gpu)
app = start_app(spike, args)  # held until the hard exit


def body(sp: Spike) -> None:
    import isaaclab.sim as sim_utils
    import numpy as np
    from isaaclab.sensors.camera import Camera, CameraCfg
    from isaaclab_physx.renderers import IsaacRtxRendererCfg

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device="cuda:0", dt=1 / 60))
    ground = sim_utils.GroundPlaneCfg(color=(0.5, 0.5, 0.5))  # default ground USD comes from the asset server
    ground.func("/World/ground", ground)
    light = sim_utils.DistantLightCfg(intensity=3000.0)
    light.func("/World/light", light)
    cube = sim_utils.CuboidCfg(
        size=(0.5, 0.5, 0.5), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.05, 0.05))
    )
    cube.func("/World/cube", cube, translation=(0.0, 0.0, 0.25))
    cam = Camera(
        CameraCfg(
            prim_path="/World/cam",
            width=WIDTH,
            height=HEIGHT,
            data_types=["rgb", "distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0, horizontal_aperture=20.955, clipping_range=(0.05, 100.0)
            ),
            offset=CameraCfg.OffsetCfg(pos=(-2.0, 0.0, 0.5), rot=(0.0, 0.0, 0.0, 1.0), convention="world"),
            renderer_cfg=IsaacRtxRendererCfg(),
        )
    )
    sim.reset()
    dt = sim.get_physics_dt()

    def frame():
        # Camera.update only marks the buffers outdated; Isaac Lab 3.0 renders when the data is read.
        sim.step()
        cam.update(dt)
        cam.data.output["rgb"]

    for _ in range(args.warmup):
        frame()
    t = time.time()
    for _ in range(args.frames):
        frame()
    sp.metric("render_fps", round(args.frames / (time.time() - t), 2))

    rgb = to_numpy(cam.data.output["rgb"])[0].astype(np.float32)
    depth = to_numpy(cam.data.output["distance_to_image_plane"])[0].astype(np.float32)
    np.save(sp.out_dir / "rgb.npy", rgb.astype(np.uint8))
    sp.artifacts.append(str(sp.out_dir / "rgb.npy"))
    sp.check("rgb_shape", rgb.shape[:2] == (HEIGHT, WIDTH), rgb.shape, (HEIGHT, WIDTH, 3))
    finite = bool(np.isfinite(rgb).all())
    sp.check("rgb_finite", finite, finite, True)
    sp.check("rgb_not_constant", float(rgb.std()) > 1.0, round(float(rgb.std()), 3), "> 1.0")
    red = (rgb[..., 0] > rgb[..., 1] + 40) & (rgb[..., 0] > rgb[..., 2] + 40)
    sp.check("red_cube_visible", int(red.sum()) > 100, int(red.sum()), "> 100 px")
    finite_depth = float(np.isfinite(depth).mean())
    sp.check("depth_mostly_finite", finite_depth > 0.3, round(finite_depth, 3), "> 0.3 (ground and cube)")

    # run-to-run spread of a static stage: repeat frames with nothing changing
    frames = []
    for _ in range(args.repeats):
        for _ in range(10):
            frame()
        frames.append(to_numpy(cam.data.output["rgb"])[0].astype(np.float32))
    diffs = [float(np.abs(frames[i] - frames[0]).max()) for i in range(1, len(frames))]
    sp.metric("static_stage_max_abs_diff", diffs)
    sp.metric("static_stage_mean_abs_diff", [float(np.abs(f - frames[0]).mean()) for f in frames[1:]])


run_guarded(spike, body)
