"""Log a twin batch to MLflow (experiment WP2-twin) with a run card; draw its rooms figure and tile movie.

Project environment (imports flybrain, never Isaac Sim):
    uv run --frozen python -m sim.tasks.log_batch data/derived/twin_batches/<run> [--movie]

Figure ``rooms`` (light and dark): every environment top-down, its walls (and partitions), clutter (none
after an ego-motion re-render), people's paths and the base path; a T1 room (sim/scenes/t1.py, batches
from sim/tasks/t1_batch.py) adds its start, goal and planner route and is titled by family and shape.
Movie ``tiles`` (--movie, data/animations/WP2-twin/<run>/tiles.mp4): the four fisheyes (columns) of the
first four environments (rows), every second control step at 25 frames/s (real time), to the longest
episode. Exit status 0, or 1
when the batch failed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

from sim.tasks import safety
from sim.tasks.log_episode import EXPERIMENT, closed

CAMS = ("C01", "C02", "C03", "C04")


def load(episode: Path) -> tuple[dict, dict]:
    """An environment-episode's manifest and streams."""
    manifest = yaml.safe_load((episode / "manifest.yaml").read_text(encoding="utf-8"))
    with np.load(episode / "streams.npz", allow_pickle=False) as z:
        return manifest, dict(z)


def rooms_figure(episodes: list, *, theme: str = "light"):
    """Small multiples: each environment's room, people paths and base path, top-down; T1 rooms also
    their start, goal and planner route."""
    from matplotlib.patches import Circle, Rectangle

    from flybrain.viz.figures import new_figure
    from flybrain.viz.style import palette, theme_context

    p = palette(theme)
    cols = min(4, len(episodes))
    rows = -(-len(episodes) // cols)
    with theme_context(theme):
        fig = new_figure(theme, max(4.0 * cols, 8.0), 2.9 * rows)  # room for the title
        for i, (m, z) in enumerate(episodes):
            v = m["environment"]["variant"]
            ax = fig.add_subplot(rows, cols, i + 1)
            for (cx, cy, _), (sx, sy, _) in v["walls"]:
                ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color=p.ink_secondary))
            for kind, x, y, size, _, _ in [] if "ego_motion" in m else v["clutter"]:
                shape = (
                    Rectangle((x - size[0] / 2, y - size[1] / 2), *size)
                    if kind == "box"
                    else Circle((x, y), size[0])
                )
                shape.set(color=p.muted, alpha=0.7)
                ax.add_patch(shape)
            for j in range(z["people_pose"].shape[1] if "people_pose" in z else 0):
                ax.plot(*z["people_pose"][:, j, :2].T, color=p.series[4 + j % 4], lw=1)
            t1 = "family" in v
            if t1:
                ax.plot(*z["route"].T, color=p.ink, lw=0.8, ls="--")
                ax.plot(*v["start"][:2], "o", color=p.series[0], ms=5)
                ax.plot(*v["goal"][:2], "*", color=p.series[3], ms=9)
            ax.plot(*z["odom_pose"][:, :2].T, color=p.series[0], lw=2)
            ax.plot(*safety.to_world(closed(safety.OUTLINE), z["odom_pose"][-1]).T, color=p.series[1], lw=1)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            title = f"env {m['environment']['env_id']}: " + (
                f"{v['family']}, {v['shape']}, {m['environment']['condition']}"
                if t1
                else f"{v['layout']}, {m['environment']['condition']}, jitter {v['jitter']:.2f}"
            )
            ax.set_title(title, color=p.ink, fontsize=7)
        route = ",\nstart (circle), goal (star), planner route (dashed)" if t1 else ""
        title = "Rooms (grey walls, clutter), people paths (colour), base path (blue), end footprint"
        fig.suptitle(title + route, color=p.ink, fontsize=9)
    return fig


def tiles_movie(batch: Path, names: list[str], dt: float, path: Path) -> Path:
    """The four eyes of up to four environments, in lockstep, every second control step, to the longest
    episode (one that ended earlier holds its last frame); light theme."""
    from flybrain.viz.animate import AnimationWriter, new_figure
    from flybrain.viz.style import LIGHT as p

    cams = [[np.load(batch / n / f"cam_{c}.npz")["images"] for c in CAMS] for n in names[:4]]
    stride, n = 2, max(len(c[0]) for c in cams)
    fig = new_figure((1280, 720), p)
    imgs = []
    for r, row in enumerate(cams):
        for c, im in enumerate(row):
            ax = fig.add_axes([0.02 + c * 0.245, 0.72 - r * 0.235, 0.24, 0.22])
            ax.set_axis_off()
            imgs.append((ax.imshow(im[0]), im))
            ax.set_title(f"{names[r]}  {CAMS[c]}", color=p.ink, fontsize=7)
    title = fig.suptitle("", color=p.ink, fontsize=10)
    with AnimationWriter(path, fps=1 / (dt * stride), size=(1280, 720)) as w:
        for k in range(0, n, stride):
            for artist, im in imgs:
                artist.set_data(im[min(k, len(im) - 1)])
            title.set_text(f"t = {k * dt:5.2f} s (stand-ins: placeholder field set, all-visible body masks)")
            w.add_frame(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("batch", type=Path)
    ap.add_argument("--movie", action="store_true", help="also draw the tile movie")
    args = ap.parse_args(argv)
    d = args.batch
    result = json.loads((d / "result.json").read_text(encoding="utf-8"))
    batch = yaml.safe_load((d / "batch.yaml").read_text(encoding="utf-8"))
    run, dt = batch["run"], batch["parameters"]["control_period_s"]
    episodes = [load(d / name) for name in batch["episodes"]]

    from flybrain.provenance.run_card import default_tracking_uri, log_run_card, plain_run_card
    from flybrain.viz.animate import animation_path
    from flybrain.viz.figures import log_figures, save_themed
    from sim.spike.log_result import flat_metrics

    config = {
        "run_id": f"twin-batch-{run}", "paper": "A", "experiment": EXPERIMENT, "batch_dir": str(d),
        "mode": batch["mode"], "condition": batch["condition"],
        **{k: batch[k] for k in ("seed", "split", "first") if k in batch},  # T1 batches: split and first
        "sources": batch["sources"], "parameters": batch["parameters"], "episodes": batch["episodes"],
        "ego_sources": batch["ego_sources"], "versions": result.get("versions", {}),
        "stand_ins": "placeholder field set, all-visible body masks, zero arm pose, HM-c coupling-preserving "
        "saturation, kappa_c 0.25 m, " + ("T1 scene set [design] (experiments/E3_closedloop/t1_scenes.yaml)"
        if "split" in batch else "walking speeds 0.8 to 1.5 m/s, rooms and conditions [design]"),
    }  # fmt: skip
    card = plain_run_card(
        config, engine=f"isaacsim-{result['versions'].get('isaacsim', '?')}", task="T1", dt=dt * 1000
    )
    card.provenance.robot_model = batch["sources"]["urdf"]
    card.provenance.robot_model_sha256 = batch["sources"]["urdf_sha256"]
    card.provenance.hardware = f"GPU {result['gpu']}, driver {result['versions'].get('nvidia_driver', '?')}"
    run_id = log_run_card(card, experiment_name=EXPERIMENT)

    import mlflow

    client = mlflow.MlflowClient(tracking_uri=default_tracking_uri())
    metrics: dict[str, float] = {}
    flat_metrics("m", result["metrics"], metrics)
    for c in result["checks"]:
        metrics[f"check.{c['name']}"] = 1.0 if c["passed"] else 0.0
    for k, v in metrics.items():
        client.log_metric(run_id, k, v)
    client.log_param(run_id, "exit_status", str(result["status"]))
    for f in ("result.json", "batch.yaml"):
        client.log_artifact(run_id, str(d / f))
    paths = (
        save_themed(rooms_figure, episodes, experiment="wp2-twin", run=run, name="rooms") if episodes else []
    )
    log_figures(paths, run_id)
    if args.movie:
        out = tiles_movie(d, batch["episodes"], dt, animation_path(EXPERIMENT, run, "tiles"))
        log_figures([out], run_id, artifact_path="animations")
        print(f"movie {out}")
    print(f"logged {run} as MLflow run {run_id}: {len(metrics)} metrics, {len(paths)} figures")
    return 0 if result["status"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
