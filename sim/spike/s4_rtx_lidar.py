"""Spike 4: RTX lidar with Isaac Sim's shipped SICK nanoScan3 profile; empty-cloud and second-lidar checks.

Places the nanoScan3 at the front-left scanner pose of the twin (scan plane z = 0.197 m, hanging
optics-down, yaw 45 deg; docs/02 section 1, the base URDF) in a closed 6 x 5 m room, and
with --second also at the rear-right pose (yaw -135 deg). With --stage building the room is surrounded
by 2,000 separate box meshes (the size of a building stage), or --stage_usd loads a real stage. Reads
the generic-model-output annotator each frame.

Measures: points per scan for each lidar; median absolute range error against the room's walls
(room stage only), with the azimuth sign that fits (the optics-down mount mirrors azimuth); time per
frame; GPU memory.

Expected (docs/02 section 4, platform simulator on 6.0.1): 275 deg at 0.1667 deg, 1,651 points per
scan, 40 m far range; a second RTX lidar on a building-sized stage returned zero points without error.
Pass: every lidar returns a non-empty cloud (an empty cloud is a failed run, docs/06 section 5);
points per scan >= 90% of 1,651 in the closed room; median range error <= 0.03 m [design].

Run (licence accepted, GPU approved):
    export OMNI_KIT_ACCEPT_EULA=YES
    PY=~/data/flybrain/sim/isaaclab-3.0/.venv/bin/python
    scripts/polite_run.sh -g 1 -t spike-s4a -- $PY sim/spike/s4_rtx_lidar.py
    scripts/polite_run.sh -g 1 -t spike-s4b -- $PY sim/spike/s4_rtx_lidar.py --second
    scripts/polite_run.sh -g 1 -t spike-s4c -- $PY sim/spike/s4_rtx_lidar.py --second --stage building

Exit status: 0 pass, 1 a check failed, 2 exception, 3 preflight refused.
API source: the Kit extension isaacsim.sensors.experimental.rtx 1.9.0 shipped in the isaacsim 6.1.0
wheel (exts/), enabled through the extension manager after app start (Isaac Lab does not enable it,
so a plain import fails with ModuleNotFoundError 'isaacsim.sensors'); Lidar.create, LidarSensor,
parse_generic_model_output_data; the config alias "SICK_nanoScan3" resolves (first run 2026-10-07).
[verify] items: the asset's origin is its scan plane (the robot
description puts the optical origin 50.5 mm above the mounting base); GMO spherical coordinates are
(azimuth deg, elevation deg, range m) in the sensor frame; one scan per output with accumulateOutputs.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sim.spike._common import Spike, preflight, run_guarded, start_app

gpu = preflight()

from isaaclab.app import AppLauncher  # noqa: E402

LIDAR_CONFIG = "SICK_nanoScan3"
RTX_EXT = "isaacsim.sensors.experimental.rtx"  # Kit extension, enabled after app start
NANOSCAN3_POINTS = 1651
N_CLUTTER = 2000
SCANNERS = {  # the base URDF, sensors S01 and S02: scan-plane pose in base_link
    "fl": ((0.265, 0.2175, 0.197), (math.pi, 0.0, math.pi / 4)),
    "rr": ((-0.265, -0.2175, 0.197), (math.pi, 0.0, -3 * math.pi / 4)),
}
ROOM = (6.0, 5.0, 2.0, 0.1)  # length x, width y, height, wall thickness (m), centred on base_link

parser = argparse.ArgumentParser(description="Spike 4: RTX lidar checks")
parser.add_argument("--second", action="store_true", help="add the rear-right lidar")
parser.add_argument("--stage", choices=("room", "building"), default="room")
parser.add_argument("--stage_usd", type=str, default=None, help="reference a real stage instead of clutter")
parser.add_argument("--frames", type=int, default=90)
parser.add_argument("--warmup", type=int, default=15)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True

spike = Spike(f"s4_rtx_lidar_{args.stage}{'_two' if args.second else ''}", vars(args), gpu=gpu)
app = start_app(spike, args)  # held until the hard exit


def box_mesh(stage, path, centre, size):
    """A closed box mesh of ``size`` centred at ``centre`` (the RTX lidar hits meshes)."""
    from pxr import Gf, UsdGeom

    hx, hy, hz = (s / 2 for s in size)
    # bottom face counter-clockwise, then the top face above it
    pts = [(sx * hx, sy * hy, sz * hz) for sz in (-1, 1) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    faces = [0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in pts])
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr(faces)
    UsdGeom.XformCommonAPI(mesh).SetTranslate(Gf.Vec3d(*centre))


def wall_distance(px, py, phi):
    """Range from (px, py) along world yaw phi to the inner faces of the room walls."""
    lx, ly, _, t = ROOM
    bx, by = lx / 2 - t / 2, ly / 2 - t / 2
    c, s = math.cos(phi), math.sin(phi)
    ds = []
    if abs(c) > 1e-9:
        ds.append(((bx if c > 0 else -bx) - px) / c)
    if abs(s) > 1e-9:
        ds.append(((by if s > 0 else -by) - py) / s)
    return min(d for d in ds if d > 0)


def quat_wxyz(roll, pitch, yaw):
    from sim.twin_import.frames import matrix_to_quat_xyzw, rpy_to_matrix

    x, y, z, w = matrix_to_quat_xyzw(rpy_to_matrix(roll, pitch, yaw))
    return [w, x, y, z]


def body(sp: Spike) -> None:
    import isaaclab.sim as sim_utils
    import numpy as np
    import omni.kit.app

    # The RTX sensor API is a Kit extension (exts/isaacsim.sensors.experimental.rtx in the isaacsim
    # wheel) that Isaac Lab's app files do not enable; its Python package exists only once enabled.
    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(RTX_EXT, True)
    from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor, parse_generic_model_output_data

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device="cuda:0", dt=1 / 60))
    stage = sim_utils.get_current_stage()
    lx, ly, h, t = ROOM
    for i, (c, s) in enumerate(
        [
            ((lx / 2, 0, h / 2), (t, ly + t, h)),
            ((-lx / 2, 0, h / 2), (t, ly + t, h)),
            ((0, ly / 2, h / 2), (lx + t, t, h)),
            ((0, -ly / 2, h / 2), (lx + t, t, h)),
        ]
    ):
        box_mesh(stage, f"/World/room/wall_{i}", c, s)
    if args.stage == "building":
        if args.stage_usd:
            stage.DefinePrim("/World/building").GetReferences().AddReference(args.stage_usd)
        else:
            rng = np.random.default_rng(0)
            n = 0
            while n < N_CLUTTER:
                x, y = rng.uniform(-30, 30, 2)
                if abs(x) < lx / 2 + 1 and abs(y) < ly / 2 + 1:
                    continue
                box_mesh(stage, f"/World/clutter/b{n:04d}", (x, y, 0.5), (0.3, 0.3, 1.0))
                n += 1
        sp.metric("stage_meshes", sum(1 for p in stage.Traverse() if p.GetTypeName() == "Mesh"))

    names = ["fl", "rr"] if args.second else ["fl"]
    sensors = {}
    for name in names:
        (pos, rpy) = SCANNERS[name]
        lidar = Lidar.create(
            path=f"/World/scanner_{name}",
            config=LIDAR_CONFIG,
            positions=[list(pos)],
            orientations=[quat_wxyz(*rpy)],
        )
        sensors[name] = LidarSensor(lidar, annotators=["generic-model-output"])
    sim.reset()

    counts = {n: [] for n in names}
    errs = {n: {"mirrored": [], "direct": []} for n in names}
    t = time.time()
    for frame in range(args.warmup + args.frames):
        sim.step()
        # Isaac Lab's step pumps the Kit loop only for its own cameras or a visualizer; the RTX lidar
        # renders inside app.update(), so headless it needs the explicit pump.
        app.update()
        if frame < args.warmup:
            continue
        for n, sensor in sensors.items():
            data, _ = sensor.get_data("generic-model-output")
            gmo = parse_generic_model_output_data(data) if data is not None and len(data) else None
            k = int(gmo.numElements) if gmo is not None else 0
            counts[n].append(k)
            if k and args.stage == "room":
                x, y, z = (np.asarray(a, dtype=float)[:k] for a in (gmo.x, gmo.y, gmo.z))
                if str(gmo.elementsCoordsType).endswith("SPHERICAL"):
                    az, rng_m = np.radians(x), z
                else:
                    az, rng_m = np.arctan2(y, x), np.sqrt(x * x + y * y + z * z)
                (px, py, _), (_, _, yaw0) = SCANNERS[n]
                for label, sign in (("direct", 1.0), ("mirrored", -1.0)):
                    pred = np.array([wall_distance(px, py, yaw0 + sign * a) for a in az])
                    errs[n][label].append(float(np.median(np.abs(pred - rng_m))))
    sp.metric("frame_s", round((time.time() - t) / (args.warmup + args.frames), 4))
    for n in names:
        c = np.array(counts[n])
        nonzero = c[c > 0]
        sp.metric(
            f"{n}_points_per_output",
            {
                "median": float(np.median(c)) if len(c) else 0,
                "max": int(c.max()) if len(c) else 0,
                "empty_frames": int((c == 0).sum()),
                "frames": len(c),
            },
        )
        sp.check(f"{n}_cloud_not_empty", len(nonzero) > 0, int(c.max()) if len(c) else 0, "> 0 points")
        if args.stage == "room" and len(nonzero):
            full = float(np.max(nonzero))
            sp.check(
                f"{n}_points_per_scan", full >= 0.9 * NANOSCAN3_POINTS, full, f">= 0.9 x {NANOSCAN3_POINTS}"
            )
            best = min(("direct", "mirrored"), key=lambda k: np.median(errs[n][k]) if errs[n][k] else 1e9)
            med = float(np.median(errs[n][best])) if errs[n][best] else None
            sp.metric(f"{n}_azimuth_sign", best)
            sp.check(
                f"{n}_range_median_err_le_3cm", med is not None and med <= 0.03, med, "<= 0.03 m [design]"
            )


run_guarded(spike, body)
