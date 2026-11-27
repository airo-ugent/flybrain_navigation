"""Label a recorded twin episode with the teacher and report the e statistics (MLflow WP3-teacher).

    uv run --frozen --extra frontend python -m flybrain.teacher.run_labels data/derived/twin_episodes/<run>

Floor plan, scanner origins and goal (the route's last point) come from the episode's streams
(flybrain.teacher.labels.scene). Labels go to data/derived/teacher_labels/<hash>/ for seeds 0 and 1, once:
``stored`` reuses a directory with the same streams, seed and teacher parameters; ``stored_all`` does the
same for many (episode, seed) pairs, labelling the missing ones in a process pool. The second seed gives the
noise ceiling, checked against labels.NOISE_CEILING. Smoke statistics only: one
episode is one scene block, so the g_hat fit uses five contiguous time blocks.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from matplotlib.patches import Rectangle

from flybrain.connectome.sources import sha256_file
from flybrain.provenance.run_card import REPO_ROOT, default_tracking_uri, log, log_run_card, plain_run_card
from flybrain.readout.goal import e_perp, fit_g_hat
from flybrain.readout.ridge import r2
from flybrain.teacher import grid as G
from flybrain.teacher.labels import NOISE_CEILING, PARAMS, noise_ceiling, scene, write
from flybrain.viz.figures import log_figures, new_figure, save_themed
from flybrain.viz.style import palette, theme_context

OUT = REPO_ROOT / "data" / "derived" / "teacher_labels"
EXPERIMENT = "WP3-teacher"
OUTPUTS = ("v_x", "omega")
NEAR = 1.5  # m: steps this close to a clutter hit (docs/04 E3 target-variance rule)


def find(episode: Path, seed: int) -> Path | None:
    """The label directory under OUT with the same streams, seed and teacher parameters, if one exists."""
    want = {"episode": episode.name, "streams_sha256": sha256_file(episode / "streams.npz"), "seed": seed,
            "teacher": PARAMS}  # fmt: skip
    for m in sorted(OUT.glob("*/manifest.yaml")):
        doc = yaml.safe_load(m.read_text())
        if {k: doc.get(k) for k in want} == want:
            return m.parent
    return None


def stored(episode: Path, seed: int) -> Path:
    """The label directory of ``episode`` at ``seed`` under OUT (``find``), else labelled now."""
    return find(episode, seed) or write(episode, OUT, seed)


def stored_all(jobs: list[tuple[Path, int]], workers: int | None = None) -> list[Path]:
    """``stored`` for every (episode, seed) in ``jobs``, in their order: the ones not yet under OUT are
    labelled by a pool of ``workers`` processes (spawn start; default the polite_run core cap,
    OMP_NUM_THREADS, else 1), each writing its own directory; the labels are the serial path's bit for bit
    (labels.label is a function of the streams and the seed alone)."""
    jobs = [(Path(d).resolve(), s) for d, s in jobs]  # one spelling per episode: no two workers on one dir
    found = [find(d, s) for d, s in jobs]
    todo = list(dict.fromkeys(j for j, f in zip(jobs, found, strict=True) if f is None))
    workers = workers or int(os.environ.get("OMP_NUM_THREADS", "1"))
    if workers > 1 and len(todo) > 1:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(min(workers, len(todo)), mp_context=ctx) as pool:
            made = list(pool.map(write, [d for d, _ in todo], [OUT] * len(todo), [s for _, s in todo]))
    else:
        made = [write(d, OUT, s) for d, s in todo]
    new = dict(zip(todo, made, strict=True))
    return [f or new[j] for j, f in zip(jobs, found, strict=True)]


def pilot(pilot_dir: Path) -> tuple[list[Path], list[dict], dict]:
    """An open-loop pilot's nominal episodes, their seed-0 teacher labels and its results.yaml."""
    res = yaml.safe_load((pilot_dir / "results.yaml").read_text())
    if any(res["teacher"]["g_hat_used"]):
        raise SystemExit("the pilot used g_hat; the bundle supports only the zeroed rule")
    pcfg = yaml.safe_load((pilot_dir / "run_card.yaml").read_text())["config"]
    eps = [REPO_ROOT / p for p in pcfg["episodes"]]
    return eps, [read(d) for d in stored_all([(d, pcfg["teacher_seeds"][0]) for d in eps])], res


def read(d: Path) -> dict[str, np.ndarray]:
    """labels.npz of a label directory, its hash checked against the manifest."""
    pinned = yaml.safe_load((d / "manifest.yaml").read_text())["files"]["labels.npz"]
    if sha256_file(d / "labels.npz") != pinned:
        raise ValueError(f"{d}/labels.npz: SHA-256 differs from its manifest")
    return dict(np.load(d / "labels.npz"))


def clutter_distance(z) -> np.ndarray:
    """Per step, base_link distance (m) to the nearest scan hit that is not on the floor plan."""
    floor, origins, _ = scene(z)
    fc = G.clearance(floor)
    out = np.full(len(z["t"]), np.inf)
    for k, p in enumerate(z["odom_pose"]):
        pts = G.scan_points(z["scan"][k], z["lidar_azimuth"], origins)
        pts = pts[G.off_plan(floor, fc, G.to_map(pts, p))]
        if len(pts):
            out[k] = np.hypot(*pts.T).min()
    return out


def stats(lab, lab1, near) -> dict[str, float]:
    e, y = lab["e"], lab["y"]
    oof, _ = fit_g_hat(lab["f_c"], e, np.arange(len(e)) * 5 // len(e))
    nc = noise_ceiling(e, lab1["e"])
    m = {
        "steps": len(e),
        "steps_near_clutter": int(near.sum()),
        "noise_ceiling_passes": bool(nc.min() >= NOISE_CEILING),
    }
    for i, n in enumerate(OUTPUTS):
        m |= {
            f"e_mean_{n}": e[:, i].mean(), f"e_sd_{n}": e[:, i].std(), f"e_maxabs_{n}": np.abs(e[:, i]).max(),
            f"share_e_nonzero_{n}": (np.abs(e[:, i]) > 1e-9).mean(),
            f"var_e_over_var_y_{n}": e[:, i].var() / y[:, i].var(),
            f"var_e_over_var_y_near_{n}": e[near, i].var() / y[near, i].var(),
            f"noise_ceiling_r2_{n}": nc[i],
            f"y_free_seed_r2_{n}": r2(lab["y_free"][:, i], lab1["y_free"][:, i])[0],
            f"r2_e_on_f_timeblocks_{n}": r2(e[:, i], oof[:, i])[0],
            f"e_perp_sd_{n}": e_perp(y, lab["y_free"], oof)[:, i].std(),
        }  # fmt: skip
    return {k: float(v) for k, v in m.items()}


def figure(z, lab, *, theme: str):
    """Path, clutter hits and carrots in the room; y and y_free per output; e."""
    p = palette(theme)
    t = lab["t"]
    with theme_context(theme):
        fig = new_figure(theme, 11.0, 7.0)
        ax = fig.add_subplot(2, 2, 1)
        for cx, cy, sx, sy in z["floor_rects"]:
            ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color=p.ink_secondary, lw=0))
        pose = z["odom_pose"]
        pts = G.to_map(G.scan_points(z["scan"][0], z["lidar_azimuth"], z["lidar_origin"]), pose[0])
        ax.scatter(*pts.T, s=1, color=p.muted, label="scan hits at t = 0")
        ax.plot(*pose[:, :2].T, color=p.series[0], lw=2, label="base_link path")
        ax.scatter(*lab["carrot"][::50].T, s=12, color=p.series[1], marker="s", label="carrot (every 1 s)")
        ax.set_aspect("equal")
        ax.set_title("Logged path and the carrot", color=p.ink)
        ax.legend(
            frameon=False, labelcolor=p.ink, fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.1), ncol=3
        )
        for j, (n, unit) in enumerate(zip(OUTPUTS, ("m/s", "rad/s"), strict=True)):
            a = fig.add_subplot(2, 2, 2 + j)
            a.plot(t, lab["y"][:, j], color=p.series[0], lw=2, label="y")
            a.plot(t, lab["y_free"][:, j], color=p.series[1], lw=1.2, ls="--", label="y_free")
            a.set_title(f"Teacher {n} ({unit})", color=p.ink)
            a.set_xlabel("t (s)")
            a.legend(frameon=False, labelcolor=p.ink, fontsize=8)
        a = fig.add_subplot(2, 2, 4)
        for j, n in enumerate(OUTPUTS):
            a.plot(t, lab["e"][:, j], color=p.series[j], lw=1.5, label=f"e {n}")
        a.set_title("e = y - y_free", color=p.ink)
        a.set_xlabel("t (s)")
        a.legend(frameon=False, labelcolor=p.ink, fontsize=8)
    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("episode", type=Path)
    episode = ap.parse_args().episode.resolve()
    with np.load(episode / "streams.npz") as f:
        z = dict(f)
    outs = stored_all([(episode, 0), (episode, 1)])
    for seed, o in enumerate(outs):
        log(f"labels {episode.name} seed {seed}: {o}")
    lab, lab1 = (read(o) for o in outs)
    near = clutter_distance(z) <= NEAR
    m = stats(lab, lab1, near)
    for k, v in m.items():
        log(f"{k} = {v:.6g}")
    run = f"labels-{episode.name}-{outs[0].name}"
    cfg = {
        "run_id": run, "paper": "A", "experiment": EXPERIMENT, "episode": episode.name,
        "goal": z["route"][-1].tolist(), "labels": [o.name for o in outs], "teacher": PARAMS,
    }  # fmt: skip
    card = plain_run_card(cfg, engine="numpy (MPPI teacher)", task="T1 offline labels", dt=20.0)
    paths = save_themed(figure, z, lab, experiment=EXPERIMENT, run=run, name="labels")
    run_id = log_run_card(card, experiment_name=EXPERIMENT)
    import mlflow

    client = mlflow.MlflowClient(tracking_uri=default_tracking_uri())
    for k, v in m.items():
        client.log_metric(run_id, k, v)
    log_figures(paths, run_id, client=client)
    for o in outs:
        client.log_artifact(run_id, str(o / "manifest.yaml"), artifact_path=f"labels/{o.name}")
    log(f"MLflow run {run_id}; figures {paths[0].parent}")


if __name__ == "__main__":
    main()
