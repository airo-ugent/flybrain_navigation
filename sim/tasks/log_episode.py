"""Log a twin episode to MLflow (experiment WP2-twin) with a run card; draw its figure and movie.

Project environment (imports flybrain, never Isaac Sim):
    uv run --frozen python -m sim.tasks.log_episode data/derived/twin_episodes/<run>

Figure ``episode`` (light and dark): the path in the room over the clutter, the route and the people's
paths; the commanded against the odometry twist; the goal features and L0 (field events, clearance).
Movie ``episode`` (data/animations/WP2-twin/<run>/): the four fisheye views | the lidar scan top-down in
base_link with the bumper outline, the placeholder fields, the people and the carrot | the command
and odometry traces over the L0 flags, in lockstep, every second control step at 25 frames/s (real
time). Needs the streams of the people episode (sim/tasks/t1_episode.py since sprint 6). Exit status
0, or 1 when the episode failed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

from sim.scenes import people as pp
from sim.scenes import room
from sim.sensors import range as rng
from sim.tasks import safety

EXPERIMENT = "WP2-twin"
TWIST = (("v_x", "m/s"), ("v_y", "m/s"), ("omega", "rad/s"))
FLAGS = (("l0_warning", "warning field"), ("l0_protective", "protective field"), ("contact", "contact"))


def odometry_twist(pose: np.ndarray, dt: float) -> np.ndarray:
    """Body-frame twist from successive planar poses (forward difference; last row repeated)."""
    d = np.diff(pose, axis=0)
    yaw = pose[:-1, 2]
    c, s = np.cos(yaw), np.sin(yaw)
    tw = np.stack(
        [c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], np.arctan2(np.sin(d[:, 2]), np.cos(d[:, 2]))],
        1,
    )
    return np.vstack([tw, tw[-1:]]) / dt


def closed(poly: np.ndarray) -> np.ndarray:
    """The polygon with its first vertex repeated."""
    return np.vstack([poly, poly[:1]])


def to_base(xy: np.ndarray, pose) -> np.ndarray:
    """Room-frame points (N x 2) in base_link at planar pose (x, y, yaw)."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    d = np.asarray(xy) - pose[:2]
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], 1)


def draw_room(ax, p) -> None:
    """Room boundary and clutter footprints, top-down."""
    from matplotlib.patches import Circle, Rectangle

    hx, hy = room.ROOM[0] / 2, room.ROOM[1] / 2
    ax.plot([-hx, hx, hx, -hx, -hx], [-hy, -hy, hy, hy, -hy], color=p.ink_secondary, lw=1.5)
    for kind, x, y, size, _, _ in room.CLUTTER:
        if kind == "box":
            ax.add_patch(
                Rectangle((x - size[0] / 2, y - size[1] / 2), size[0], size[1], color=p.muted, alpha=0.6)
            )
        else:
            ax.add_patch(Circle((x, y), size[0], color=p.muted, alpha=0.6))


def twist_traces(ax, z, tw, p) -> None:
    """Commanded twist dashed, odometry twist solid, one colour per component."""
    for i, (name, unit) in enumerate(TWIST):
        ax.plot(z["t"], z["cmd"][:, i], color=p.series[i], lw=1, ls="--")
        ax.plot(z["t"], tw[:, i], color=p.series[i], lw=2, label=f"{name} ({unit})")


def flag_strips(ax, z, p) -> None:
    """The L0 flags as filled strips, one row each."""
    for row, (key, _) in enumerate(FLAGS):
        on = z[key].astype(float)
        ax.fill_between(z["t"], row, row + 0.8 * on, step="post", color=p.series[3 + row], lw=0)
    ax.set_yticks([r + 0.4 for r in range(len(FLAGS))], [n for _, n in FLAGS], fontsize=8)
    ax.set_ylim(0, len(FLAGS))


def episode_figure(z, dt: float, *, theme: str = "light"):
    """Path, route and people in the room; commanded against odometry twist; goal features and L0."""
    from flybrain.viz.figures import new_figure
    from flybrain.viz.style import palette, theme_context

    p = palette(theme)
    tw = odometry_twist(z["odom_pose"], dt)
    with theme_context(theme):
        fig = new_figure(theme, 15.0, 4.8)
        ax = fig.add_subplot(1, 3, 1)
        draw_room(ax, p)
        ax.plot(*z["route"].T, color=p.ink_secondary, lw=1, ls="--", label="route")
        for i, name in enumerate(z["people_names"]):
            ax.plot(*z["people_pose"][:, i, :2].T, color=p.series[4 + i], lw=1, label=f"person {name}")
        ax.plot(z["odom_pose"][:, 0], z["odom_pose"][:, 1], color=p.series[0], lw=2, label="base_link path")
        for k in range(0, len(z["t"]), 250):
            ax.plot(*safety.to_world(closed(safety.OUTLINE), z["odom_pose"][k]).T, color=p.series[1], lw=1)
        ax.set_aspect("equal")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title("Path, footprint every 5 s, route, people", color=p.ink)
        ax.legend(frameon=False, labelcolor=p.ink, fontsize=7, loc="lower right")
        ax2 = fig.add_subplot(1, 3, 2)
        twist_traces(ax2, z, tw, p)
        ax2.set_xlabel("t (s)")
        ax2.set_title("Command (dashed) and odometry twist (solid)", color=p.ink)
        ax2.legend(frameon=False, labelcolor=p.ink, fontsize=8)
        ax3 = fig.add_subplot(1, 3, 3)
        ax3.plot(z["t"], z["goal_phi"], color=p.series[0], lw=1.5, label="carrot bearing phi_c (rad)")
        ax3.plot(z["t"], z["goal_f"][:, 2], color=p.series[1], lw=1.5, label="min(d_c, 2.5 m)")
        ax3.plot(z["t"], z["clearance_people"], color=p.series[2], lw=1.5, label="clearance to people (m)")
        for row, (key, name) in enumerate(FLAGS):
            on = z[key].astype(bool)
            ax3.fill_between(z["t"], -3.6 - 0.4 * row, -3.6 - 0.4 * row + 0.3 * on, step="post",
                             color=p.series[3 + row], lw=0, label=name)  # fmt: skip
        ax3.set_xlabel("t (s)")
        ax3.set_title("Goal features and L0 (strips below)", color=p.ink)
        ax3.legend(frameon=False, labelcolor=p.ink, fontsize=7, loc="upper right")
    return fig


def movie(z, cams: dict, dt: float, path: Path) -> Path:
    """The lockstep movie, every second control step; light theme."""
    from matplotlib.patches import Circle

    from flybrain.viz.animate import AnimationWriter, new_figure, style_axes
    from flybrain.viz.style import LIGHT as p

    tw = odometry_twist(z["odom_pose"], dt)
    labels = list(z["labels"])
    r_scan = pp.scan_radius(rng.LIDARS["S01"][0][2])
    stride = 2
    fig = new_figure((1280, 720), p)
    imgs = []
    for i, cid in enumerate(sorted(cams)):
        ax = fig.add_axes([0.01 + i * 0.2475, 0.6, 0.24, 0.37])
        ax.set_axis_off()
        imgs.append(ax.imshow(cams[cid][0]))
        ax.set_title(cid, color=p.ink, fontsize=9)
    ax_l = fig.add_axes([0.05, 0.06, 0.33, 0.48])
    style_axes(ax_l, p)
    ax_l.plot(*closed(safety.OUTLINE).T, color=p.ink, lw=1.5)
    for row, name in enumerate(("warning", "protective")):
        ax_l.plot(*closed(z[f"field_{name}"]).T, color=p.series[3 + row], lw=1)
    dots = ax_l.scatter([], [], s=2, color=p.series[0])
    people = [
        Circle((0, 0), r_scan, fill=False, color=p.series[4 + i], lw=1.5)
        for i in range(len(z["people_names"]))
    ]
    for c in people:
        ax_l.add_patch(c)
    (carrot_line,) = ax_l.plot([], [], color=p.series[2], lw=1, ls="--")
    (carrot,) = ax_l.plot([], [], marker="*", ms=12, color=p.series[2], ls="none")
    ax_l.set_xlim(-5, 5)
    ax_l.set_ylim(-5, 5)
    ax_l.set_aspect("equal")
    ax_l.set_title("Lidar plane 0.197 m, base_link (m): people, carrot, fields", color=p.ink, fontsize=9)
    ax_c = fig.add_axes([0.47, 0.25, 0.5, 0.29])
    style_axes(ax_c, p)
    twist_traces(ax_c, z, tw, p)
    cursor = ax_c.axvline(0, color=p.ink, lw=1)
    ax_c.legend(frameon=False, labelcolor=p.ink, fontsize=8, loc="upper right")
    title = ax_c.set_title("", color=p.ink, fontsize=9)
    ax_f = fig.add_axes([0.47, 0.06, 0.5, 0.13], sharex=ax_c)
    style_axes(ax_f, p)
    flag_strips(ax_f, z, p)
    cursor_f = ax_f.axvline(0, color=p.ink, lw=1)
    ax_f.set_xlabel("t (s)")
    with AnimationWriter(path, fps=1 / (dt * stride), size=(1280, 720)) as w:
        for k in range(0, len(z["t"]), stride):
            pose = z["odom_pose"][k]
            for i, cid in enumerate(sorted(cams)):
                imgs[i].set_data(cams[cid][k])
            dots.set_offsets(rng.hits(z["scan"][k]))
            for circle, xy in zip(people, to_base(z["people_pose"][k, :, :2], pose), strict=True):
                circle.center = xy
            c = to_base(z["carrot"][k][None], pose)[0]
            carrot_line.set_data([0, c[0]], [0, c[1]])
            carrot.set_data([c[0]], [c[1]])
            cursor.set_xdata([z["t"][k]])
            cursor_f.set_xdata([z["t"][k]])
            title.set_text(
                f"t = {z['t'][k]:5.2f} s, {labels[int(z['label'][k])]}: command dashed, odometry solid; "
                f"carrot {z['goal_d'][k]:.2f} m at {math.degrees(z['goal_phi'][k]):+.0f} deg"
            )
            w.add_frame(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("episode", type=Path)
    args = ap.parse_args(argv)
    d = args.episode
    result = json.loads((d / "result.json").read_text(encoding="utf-8"))
    manifest = yaml.safe_load((d / "manifest.yaml").read_text(encoding="utf-8"))
    run = result["run_id"]
    dt = manifest["parameters"]["control_period_s"]
    z = dict(np.load(d / "streams.npz", allow_pickle=False))
    cams = {
        f.stem.removeprefix("cam_"): np.load(f, allow_pickle=False)["images"]
        for f in sorted(d.glob("cam_*.npz"))
    }

    from flybrain.provenance.run_card import log_run_card, plain_run_card
    from flybrain.viz.animate import animation_path
    from flybrain.viz.figures import log_figures, save_themed
    from sim.spike.log_result import flat_metrics

    config = {
        "run_id": f"twin-episode-{run}",
        "paper": "A",
        "experiment": EXPERIMENT,
        "episode_dir": str(d),
        "sources": manifest["sources"],
        "parameters": manifest["parameters"],
        "files": manifest["files"],
        "versions": result.get("versions", {}),
    }
    card = plain_run_card(
        config, engine=f"isaacsim-{result['versions'].get('isaacsim', '?')}", task="T1", dt=dt * 1000
    )
    card.provenance.robot_model = manifest["sources"]["urdf"]
    card.provenance.robot_model_sha256 = manifest["sources"]["urdf_sha256"]
    card.provenance.hardware = f"GPU {result['gpu']}, driver {result['versions'].get('nvidia_driver', '?')}"
    run_id = log_run_card(card, experiment_name=EXPERIMENT)

    import mlflow

    from flybrain.provenance.run_card import default_tracking_uri

    client = mlflow.MlflowClient(tracking_uri=default_tracking_uri())
    metrics: dict[str, float] = {}
    flat_metrics("m", result["metrics"], metrics)
    for c in result["checks"]:
        metrics[f"check.{c['name']}"] = 1.0 if c["passed"] else 0.0
    for k, v in metrics.items():
        client.log_metric(run_id, k, v)
    client.log_param(run_id, "exit_status", str(result["status"]))
    client.log_artifact(run_id, str(d / "result.json"))
    client.log_artifact(run_id, str(d / "manifest.yaml"))

    paths = save_themed(episode_figure, z, dt, experiment="wp2-twin", run=run, name="episode")
    log_figures(paths, run_id)
    out = movie(z, cams, dt, animation_path(EXPERIMENT, run, "episode"))
    log_figures([out], run_id, artifact_path="animations")
    print(f"logged {run} as MLflow run {run_id}: {len(metrics)} metrics, {len(paths)} figures, movie {out}")
    return 0 if result["status"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
