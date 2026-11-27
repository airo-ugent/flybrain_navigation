"""Log a closed-loop run to MLflow (experiment E3-closedloop) with a run card; its figure and movies.

Project environment (imports flybrain, never Isaac Sim):
    uv run --frozen python -m sim.tasks.log_closed_loop data/derived/closed_loop/<run>

Figure ``closed_loop`` (light and dark): the paths of every arm in the room per condition, with the route
and the people's tracks; the loop's wall time per control step by stage against ledger A1 plus A2. Movie per
arm (nominal condition): the four eyes | the scan in base_link with people, carrot and fields | the commands
(u_goal, the readout's W'x + b and the saturated sum) | the DN pool's filtered rates. A smoke, not a result.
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
from sim.sensors import range as rng
from sim.tasks.controller import A1_A2_GPU_S, FRAME_S, STAGES
from sim.tasks.log_episode import closed, to_base

EXPERIMENT = "E3-closedloop"
SMOKE = "smoke, not a result"
OUTPUTS = (("v_x", "m/s"), ("omega", "rad/s"))


def episodes(d: Path) -> dict[str, tuple[dict, dict]]:
    """Episode name -> (manifest, streams) of a run directory."""
    out = {}
    for m in sorted(d.glob("*/manifest.yaml")):
        out[m.parent.name] = (yaml.safe_load(m.read_text()), dict(np.load(m.parent / "streams.npz")))
    return out


def figure(eps: dict, *, theme: str = "light"):
    """Paths per condition; stage seconds per control step."""
    from flybrain.viz.figures import draw_room, new_figure, ref_line
    from flybrain.viz.style import palette, theme_context

    p = palette(theme)
    conds = sorted({m["condition"] for m, _ in eps.values()}, key=lambda c: c != "nominal")
    arms = list(dict.fromkeys(m["arm"] for m, _ in eps.values()))
    with theme_context(theme):
        fig = new_figure(theme, 16.0, 5.0)
        for j, cond in enumerate(conds):
            ax = fig.add_subplot(1, len(conds) + 1, j + 1)
            z0 = next(z for m, z in eps.values() if m["condition"] == cond)
            draw_room(ax, z0, p)
            ax.plot(*z0["route"].T, color=p.ink_secondary, lw=1, ls="--", label="route")
            for i in range(z0["people_pose"].shape[1]):
                ax.plot(*z0["people_pose"][:, i, :2].T, color=p.muted, lw=0.8, alpha=0.6)
            for m, z in eps.values():
                if m["condition"] == cond:
                    k = arms.index(m["arm"])
                    end = (
                        "contact" if m["metrics"]["contact"] else f"{m['metrics']['route_progress_m']:.1f} m"
                    )
                    ax.plot(*z["odom_pose"][:, :2].T, color=p.series[k], lw=2, label=f"{m['arm']} ({end})")
            ax.set_aspect("equal")
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")
            ax.set_title(f"{cond}: paths (route progress), {SMOKE}", color=p.ink, fontsize=9)
            ax.legend(frameon=False, labelcolor=p.ink, fontsize=7, loc="lower right")
        ax = fig.add_subplot(1, len(conds) + 1, len(conds) + 1)
        names = list(eps)
        left = np.zeros(len(names))
        for s, stage in enumerate(STAGES):
            v = np.array([eps[n][0]["metrics"]["stage_s_per_step"][stage] / FRAME_S for n in names])
            ax.barh(range(len(names)), v, left=left, color=p.series[s % len(p.series)], label=stage)
            left += v
        ref_line(ax, A1_A2_GPU_S, p, f"A1 + A2 ({A1_A2_GPU_S:g})", "x")
        ax.set_yticks(range(len(names)), [n.split("-", 1)[1] for n in names], fontsize=7)
        ax.set_xlabel("wall s per robot s (one environment, shared card)")
        ax.set_title("Loop wall time by stage", color=p.ink, fontsize=9)
        ax.legend(frameon=False, labelcolor=p.ink, fontsize=7, loc="lower right")
    return fig


def movie(m: dict, z: dict, cams: dict, path: Path) -> Path:
    """Four eyes | scan with people, carrot and fields | commands | DN rates; every second step, real time."""
    from matplotlib.patches import Circle

    from flybrain.viz.animate import AnimationWriter, new_figure, style_axes
    from flybrain.viz.style import LIGHT as p

    t, stride = z["t"], 2
    fig = new_figure((1280, 760), p)
    imgs = []
    for i, cid in enumerate(sorted(cams)):
        ax = fig.add_axes([0.01 + i * 0.2475, 0.64, 0.24, 0.33])
        ax.set_axis_off()
        imgs.append(ax.imshow(cams[cid][0]))
        ax.set_title(cid, color=p.ink, fontsize=9)
    ax_l = fig.add_axes([0.04, 0.06, 0.3, 0.5])
    style_axes(ax_l, p)
    ax_l.plot(*closed(z["outline"]).T, color=p.ink, lw=1.5)
    for row, name in enumerate(("warning", "protective")):
        ax_l.plot(*closed(z[f"field_{name}"]).T, color=p.series[3 + row], lw=1)
    dots = ax_l.scatter([], [], s=2, color=p.series[0])
    r_scan = pp.scan_radius(rng.LIDARS["S01"][0][2])
    people = [Circle((0, 0), r_scan, fill=False, color=p.series[4], lw=1.5) for _ in z["people_names"]]
    for c in people:
        ax_l.add_patch(c)
    (carrot,) = ax_l.plot([], [], marker="*", ms=12, color=p.series[2], ls="none")
    ax_l.set(xlim=(-5, 5), ylim=(-5, 5), aspect="equal")
    ax_l.set_title("Lidar plane, base_link (m): people, carrot, fields", color=p.ink, fontsize=9)
    cursors = []
    for j, (name, unit) in enumerate(OUTPUTS):
        ax = fig.add_axes([0.42, 0.44 - j * 0.19, 0.25, 0.15])
        style_axes(ax, p)
        ax.plot(t, z["u_goal"][:, j], color=p.series[0], lw=1, label="u_goal")
        ax.plot(t, z["readout"][:, j], color=p.series[1], lw=1, label="W'x + b")
        ax.plot(t, z["cmd_sat"][:, j], color=p.ink, lw=1.2, label="saturated sum")
        ax.set_ylabel(f"{name} ({unit})", fontsize=8)
        cursors.append(ax.axvline(0, color=p.ink, lw=1))
        if j == 0:
            ax.legend(frameon=False, labelcolor=p.ink, fontsize=7, loc="lower left", ncol=3)
    ax.set_xlabel("t (s)")
    ax_d = fig.add_axes([0.72, 0.06, 0.26, 0.5])
    style_axes(ax_d, p)
    order = np.argsort(z["dn_hz"].mean(0))[::-1]
    hi = max(float(np.percentile(z["dn_hz"], 95)), 1.0)
    ax_d.imshow(z["dn_hz"][:, order].T, aspect="auto", cmap="Greys", vmin=0, vmax=hi,
                extent=(t[0], t[-1] + FRAME_S, len(order), 0))  # fmt: skip
    cursors.append(ax_d.axvline(0, color=p.series[1], lw=1))
    ax_d.set(xlabel="t (s)", ylabel="DN (by mean rate)")
    ax_d.set_title(f"DN pool filtered rates (0 to {hi:.0f} Hz)", color=p.ink, fontsize=9)
    head = fig.text(0.01, 0.605, "", color=p.ink, fontsize=9)
    fig.text(0.99, 0.605, SMOKE, color=p.ink_secondary, fontsize=9, ha="right")
    share = np.round(m["metrics"]["readout_share"], 2).tolist()
    with AnimationWriter(path, fps=1 / (FRAME_S * stride), size=(1280, 760)) as w:
        for k in range(0, len(t), stride):
            pose = z["odom_pose"][k]
            for i, cid in enumerate(sorted(cams)):
                imgs[i].set_data(cams[cid][k])
            dots.set_offsets(rng.hits(z["scan"][k]))
            for circle, xy in zip(people, to_base(z["people_pose"][k, :, :2], pose), strict=True):
                circle.center = xy
            c = to_base(z["carrot"][k][None], pose)[0]
            carrot.set_data([c[0]], [c[1]])
            for cur in cursors:
                cur.set_xdata([t[k]])
            phi = math.degrees(z["goal_phi"][k])
            where = f"progress {z['progress'][k]:.2f} m, carrot {z['goal_d'][k]:.2f} m at {phi:+.0f} deg"
            head.set_text(f"{m['arm']}, {m['condition']}, t = {t[k]:5.2f} s, {where}; readout share {share}")
            w.add_frame(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path)
    args = ap.parse_args(argv)
    d = args.run
    result = json.loads((d / "result.json").read_text())
    run = result["run_id"]
    eps = episodes(d)
    m0 = next(iter(eps.values()))[0]

    import mlflow

    from flybrain.provenance.run_card import default_tracking_uri, log_run_card, plain_run_card
    from flybrain.viz.animate import animation_path
    from flybrain.viz.figures import log_figures, save_themed
    from sim.spike.log_result import flat_metrics

    config = {"run_id": f"e3-closedloop-{run}", "paper": "A", "experiment": "E3", "run_dir": str(d),
              "room": m0["room"], "sources": m0["sources"], "parameters": m0["parameters"], "status": SMOKE,
              "episodes": {n: m["files"] for n, (m, _) in eps.items()}}  # fmt: skip
    card = plain_run_card(config, engine="torch_csr_syncfree in isaacsim", task="T1", dt=1.0)
    card.provenance.hardware = f"GPU {result['gpu']}, driver {result['versions'].get('nvidia_driver', '?')}"
    run_id = log_run_card(card, experiment_name=EXPERIMENT)
    client = mlflow.MlflowClient(tracking_uri=default_tracking_uri())
    metrics: dict[str, float] = {}
    for n, (m, _) in eps.items():  # per-output lists as v_x and omega
        named = {k: dict(zip(("v_x", "omega"), v, strict=True)) if isinstance(v, list) else v
                 for k, v in m["metrics"].items()}  # fmt: skip
        flat_metrics(n, named, metrics)
    for k, v in metrics.items():
        client.log_metric(run_id, k, v)
    client.log_param(run_id, "exit_status", str(result["status"]))
    client.set_tag(run_id, "smoke", "true")
    client.log_artifact(run_id, str(d / "result.json"))
    paths = save_themed(figure, eps, experiment="E3_closedloop", run=run, name="closed_loop")
    log_figures(paths, run_id, client=client)
    for n, (m, z) in eps.items():
        if m["condition"] != "nominal":
            continue
        cams = {f.stem.removeprefix("cam_"): np.load(f)["images"] for f in sorted((d / n).glob("cam_*.npz"))}
        out = movie(m, z, cams, animation_path(EXPERIMENT, run, n))
        log_figures([out], run_id, artifact_path="animations", client=client)
    print(f"logged {run} as MLflow run {run_id}")
    return 0 if result["status"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
