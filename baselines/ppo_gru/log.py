"""Log a PPO-GRU training run to MLflow (experiment E7-rl) with a run card; its figure and rollout movie.

Project environment:
    uv run --frozen --extra frontend python -m baselines.ppo_gru.log data/derived/ppo_gru/<run>

Figure ``ppo_smoke`` (light and dark): reward per step and its terms against environment steps; route progress
per step; each room's progress in the evaluation, the policy against u_goal alone. Movie ``rollout``: the four
eyes | the room top-down with the route, the path so far, the people and the carrot | v_x and omega: u_goal,
the residual and the saturated command. A smoke, not a result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

EXPERIMENT = "E7-rl"
SMOKE = "smoke, not a result"
TERMS = ("progress", "clearance", "protective", "contact", "smoothness")


def figure(curve: list, evals: dict, *, theme: str = "light"):
    from flybrain.viz.figures import new_figure
    from flybrain.viz.style import palette, theme_context

    p = palette(theme)
    x = np.array([r["env_steps"] for r in curve]) / 1e3
    with theme_context(theme):
        fig = new_figure(theme, 15.0, 4.2)
        ax = fig.add_subplot(1, 3, 1)
        ax.plot(x, [r["reward_per_step"] for r in curve], color=p.ink, lw=2, marker="o", ms=3, label="total")
        for k, t in enumerate(TERMS):
            ax.plot(x, [r[f"r_{t}"] for r in curve], color=p.series[k], lw=1.2, marker="o", ms=2.5, label=t)
        ax.set(xlabel="environment steps (thousands)", ylabel="reward per step")
        ax.set_title(f"Reward per update, {SMOKE}", color=p.ink, fontsize=9)
        ax.legend(frameon=False, labelcolor=p.ink, fontsize=7)
        ax = fig.add_subplot(1, 3, 2)
        ax.plot(x, [100 * r["progress_m_per_step"] for r in curve], color=p.series[0], lw=2, marker="o", ms=3)
        ax.set(xlabel="environment steps (thousands)", ylabel="route progress per step (cm)")
        ax.set_title("Progress per update (16 rooms)", color=p.ink, fontsize=9)
        ax = fig.add_subplot(1, 3, 3)
        for k, name in enumerate(("goal", "policy")):
            prog = [e["progress_m"] for e in evals[name]]
            hit = [e["contact"] for e in evals[name]]
            ax.scatter(
                np.arange(len(prog)) + 0.15 * (k - 0.5),
                prog,
                s=36,
                color=p.series[k],
                label="u_goal alone" if name == "goal" else "PPO-GRU (mean action)",
            )
            for i in np.flatnonzero(hit):
                ax.annotate("x", (i + 0.15 * (k - 0.5), prog[i]), color=p.ink, fontsize=8, ha="center")
        ax.set(xlabel="room", ylabel="progress in the first episode (m)")
        ax.set_title("Evaluation per room (x: contact)", color=p.ink, fontsize=9)
        ax.legend(frameon=False, labelcolor=p.ink, fontsize=7)
    return fig


def movie(z: dict, cams: dict, path: Path) -> Path:
    """Four eyes | room top-down | commands; every second step, real time."""
    from matplotlib.patches import Circle

    from flybrain.viz.animate import AnimationWriter, new_figure, style_axes
    from flybrain.viz.figures import draw_room
    from flybrain.viz.style import LIGHT as p
    from sim.scenes import people as pp
    from sim.tasks.log_episode import closed
    from sim.tasks.safety import to_world

    t, stride = z["t"], 2
    fig = new_figure((1280, 760), p)
    imgs = []
    for i, cid in enumerate(sorted(cams)):
        ax = fig.add_axes([0.01 + i * 0.2475, 0.64, 0.24, 0.33])
        ax.set_axis_off()
        imgs.append(ax.imshow(cams[cid][0]))
        ax.set_title(cid, color=p.ink, fontsize=9)
    ax_r = fig.add_axes([0.04, 0.06, 0.4, 0.5])
    style_axes(ax_r, p)
    draw_room(ax_r, z, p)
    ax_r.plot(*z["route"].T, color=p.ink_secondary, lw=1, ls="--")
    (path_line,) = ax_r.plot([], [], color=p.series[1], lw=2)
    (body,) = ax_r.plot([], [], color=p.ink, lw=1.5)
    (carrot,) = ax_r.plot([], [], marker="*", ms=12, color=p.series[2], ls="none")
    people = [Circle((0, 0), pp.PED_R, color=p.series[4], alpha=0.7) for _ in range(int(z["n_people"]))]
    for c in people:
        ax_r.add_patch(c)
    ax_r.set_aspect("equal")
    ax_r.autoscale_view()
    ax_r.set_title("Room (m): route, path, people, carrot", color=p.ink, fontsize=9)
    cursors = []
    for j, name in enumerate(("v_x (m/s)", "omega (rad/s)")):
        ax = fig.add_axes([0.52, 0.36 - j * 0.28, 0.45, 0.22])
        style_axes(ax, p)
        ax.plot(t, z["u_goal"][:, j], color=p.series[0], lw=1, label="u_goal")
        ax.plot(t, z["residual"][:, j], color=p.series[1], lw=1, label="residual")
        ax.plot(t, z["sat"][:, j], color=p.ink, lw=1.2, label="saturated sum")
        ax.set_ylabel(name, fontsize=8)
        cursors.append(ax.axvline(0, color=p.ink, lw=1))
        if j == 0:
            ax.legend(frameon=False, labelcolor=p.ink, fontsize=7, loc="lower left", ncol=3)
    ax.set_xlabel("t (s)")
    head = fig.text(0.01, 0.605, "", color=p.ink, fontsize=9)
    fig.text(0.99, 0.605, SMOKE, color=p.ink_secondary, fontsize=9, ha="right")
    with AnimationWriter(path, fps=1 / (0.02 * stride), size=(1280, 760)) as w:
        for k in range(0, len(t), stride):
            for i, cid in enumerate(sorted(cams)):
                imgs[i].set_data(cams[cid][k])
            path_line.set_data(*z["pose"][: k + 1, :2].T)
            body.set_data(*closed(to_world(z["outline"], z["pose"][k])).T)
            carrot.set_data([z["carrot"][k][0]], [z["carrot"][k][1]])
            for c, xyh in zip(people, z["people"][k], strict=False):
                c.center = xyh[:2]
            for cur in cursors:
                cur.set_xdata([t[k]])
            head.set_text(
                f"PPO-GRU room 0, t = {t[k]:5.2f} s, progress {z['progress'][k]:.2f} m, "
                f"clearance {z['clearance'][k].min():.2f} m"
            )
            w.add_frame(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path)
    d = ap.parse_args(argv).run
    result = json.loads((d / "result.json").read_text())
    run, info = result["run_id"], yaml.safe_load((d / "run.yaml").read_text())
    curve, evals = json.loads((d / "curve.json").read_text()), json.loads((d / "eval.json").read_text())

    import mlflow

    from flybrain.provenance.run_card import default_tracking_uri, log_run_card, plain_run_card
    from flybrain.viz.animate import animation_path
    from flybrain.viz.figures import log_figures, save_themed
    from sim.spike.log_result import flat_metrics

    config = {"run_id": f"e7-rl-ppo-{run}", "paper": "B", "experiment": "E7", "run_dir": str(d), **info}
    card = plain_run_card(config, engine="ppo_gru in isaacsim", task="T1", seed=info["config"]["seed"])
    card.provenance.hardware = f"GPU {result['gpu']}, driver {result['versions'].get('nvidia_driver', '?')}"
    run_id = log_run_card(card, experiment_name=EXPERIMENT)
    client = mlflow.MlflowClient(tracking_uri=default_tracking_uri())
    for r in curve:
        for k, v in r.items():
            if k not in ("update", "env_steps"):
                client.log_metric(run_id, f"curve_{k}", float(v), step=r["env_steps"])
    metrics: dict[str, float] = {}
    flat_metrics("run", {k: v for k, v in result["metrics"].items() if k != "gpu_memory"}, metrics)
    for k, v in metrics.items():
        client.log_metric(run_id, k, v)
    client.log_param(run_id, "exit_status", str(result["status"]))
    client.set_tag(run_id, "smoke", "true")
    for f in ("result.json", "curve.json", "eval.json", "run.yaml"):
        client.log_artifact(run_id, str(d / f))
    log_figures(
        save_themed(figure, curve, evals, experiment="E7_rl", run=run, name="ppo_smoke"),
        run_id,
        client=client,
    )
    z = dict(np.load(d / "rollout" / "streams.npz"))
    cams = {
        f.stem.removeprefix("cam_"): np.load(f)["images"] for f in sorted((d / "rollout").glob("cam_*.npz"))
    }
    out = movie(z, cams, animation_path(EXPERIMENT, run, "rollout"))
    log_figures([out], run_id, artifact_path="animations", client=client)
    print(f"logged {run} as MLflow run {run_id}; movie {out}")
    return 0 if result["status"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
