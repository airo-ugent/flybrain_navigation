"""IL-GRU smoke (MLflow E7-il): round 0 on the stored teacher labels, round 1 after one DAgger round.

    uv run --frozen --extra frontend python -m baselines.il_gru.run experiments/E7_il/il_gru.yaml \
        [--dagger data/derived/closed_loop_batch/<run> ...]

Round 0: the pilot's 16 nominal episodes (cached columns, flyvis activity and VPN currents; the episodes'
measured twist; seed-0 teacher labels and their f_c), target e = y - u_goal with u_goal the bundle's linear
law. Six policies: the docs/05 6.6 GRU arm (``lum``), its front-end variant (``fv``) and the VPN-currents
control (``vpn``), each at matched and standard size, tuned on the 16-evaluation grid by inner scene-block
folds and trained on all 16 blocks. Validation: the chosen configuration retrained on the readout's five
outer scene-block folds (chosen on all blocks, so optimistic). Round 1, the driver policy only (the one that
drove the DAgger episodes, the batched runs' IL-GRU arm, sim/tasks/dagger.py; the others have no DAgger round
of their own): the episodes labelled offline by the teacher (seed 0), aggregated with the nominal blocks, the
driver refitted at its round-0 configuration; validation on the same fold rule over all blocks, split into
nominal and DAgger blocks, beside the round-0 policy on the DAgger states. Loss: mean over samples of the
squared error summed over (v_x, omega), each in units of e's SD over the 16 nominal blocks. Outputs under
data/derived/il_gru/<hash>/ (policy_<name>.npz, results.yaml, sources.yaml, run_card.yaml). A smoke.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from baselines import il_gru as g
from baselines.common import STAND_INS, observation, sectors, sensor
from flybrain.config import canonical_json
from flybrain.connectome.sources import sha256_file
from flybrain.provenance.run_card import REPO_ROOT, default_tracking_uri, log, log_run_card, plain_run_card
from flybrain.readout.goal import law_of, linear_law
from flybrain.readout.ridge import OUTER, block_folds, r2

OUT = REPO_ROOT / "data" / "derived" / "il_gru"
EXPERIMENT = "E7-il"
POLICIES = {  # name: (sensor, matched)
    "lum-matched": ("lum", True),
    "lum-standard": ("lum", False),
    "fv-matched": ("fv", True),
    "fv-standard": ("fv", False),
    "vpn-matched": ("vpn", True),
    "vpn-standard": ("vpn", False),
}
OBSERVATION = (
    "baselines.common.observation: sensor (lum, fv or vpn), f_c, twist measured as the frame is read"
)


def measured(twist_fk: np.ndarray) -> np.ndarray:
    """The twist the controller has when frame k is read: the previous period's (zero at k = 0)."""
    return np.r_[np.zeros((1, 3)), twist_fk[:-1]]


def inputs(frames: list[dict], f_c: list, twist: list, sec: np.ndarray) -> dict[str, np.ndarray]:
    """Observation rows of every policy over the episodes; one array per distinct input."""
    out, made = {}, {}
    for name, (kind, matched) in POLICIES.items():
        size = "matched" if matched else "standard"
        key = (kind, size if kind == "lum" else "")
        if key not in made:
            made[key] = np.concatenate([observation(sensor(kind, size, fr, sec), f, w)
                                        for fr, f, w in zip(frames, f_c, twist, strict=True)])  # fmt: skip
        out[name] = made[key]
    return out


def nominal(cfg: dict) -> SimpleNamespace:
    """Inputs per policy, e = y - u_goal, blocks, the law and the hashed sources of the 16 nominal blocks."""
    from flybrain.interfaces import input_map as im
    from flybrain.openloop import cache
    from flybrain.openloop.conditions import CACHE_ROOT
    from flybrain.teacher import run_labels

    law, law_sha = law_of(REPO_ROOT / cfg["bundle"])
    eps, labs, _ = run_labels.pilot(REPO_ROOT / cfg["pilot"])
    m = im.load(
        REPO_ROOT / cfg["input_map"],
        expect_anatomy=cfg["input_map_anatomy"],
        expect_calibration=cfg["input_map_calibration"],
    )
    d = m.directions()
    sec = sectors(d.azimuth_elevation_deg()[0], d.valid)
    frames, twist, caches = [], [], {}
    for ep in eps:
        path = CACHE_ROOT / m.map_id / ep.name / "nominal"
        frames.append(cache.read(path, mmap=True)[0])
        caches[ep.name] = sha256_file(path / "manifest.yaml")
        with np.load(ep / "streams.npz") as z:
            twist.append(measured(z["twist_fk"]))
    f_c, y = ([lb[k] for lb in labs] for k in ("f_c", "y"))
    sources = {
        "caches": caches,
        "episodes_streams": {ep.name: sha256_file(ep / "streams.npz") for ep in eps},
        "labels": [run_labels.stored(ep, 0).name for ep in eps],
        "law_sha256": law_sha,
        "input_map": m.hashes(),
        "sectors_sha256": hashlib.sha256(sec.tobytes()).hexdigest(),
        "observation": OBSERVATION,
        "policies": {k: list(v) for k, v in POLICIES.items()},
    }
    return SimpleNamespace(
        x=inputs(frames, f_c, twist, sec),
        e=np.concatenate(y) - linear_law(law, np.concatenate(f_c)),
        blocks=np.repeat(np.arange(len(eps)), [len(lb["t"]) for lb in labs]),
        law=law,
        sources=sources,
    )


def oof(x, e, blocks, inp, matched, config, device) -> np.ndarray:
    """Pooled outer-fold predictions at a fixed configuration."""
    folds, pred = block_folds(blocks, OUTER), np.empty_like(e)
    for f in range(OUTER):
        tr = folds != f
        m = g.fit(x[tr], e[tr], blocks[tr], matched, inp, device, config)
        pred[~tr] = g.predict(m, x[~tr], blocks[~tr], device)
    return pred


def scores(e, pred, sd) -> dict:
    """Loss (squared error summed over outputs in units of ``sd``, mean over samples) and R² per output."""
    r = r2(e, pred)
    return {
        "loss": float((((e - pred) / sd) ** 2).sum(1).mean()),
        "r2_vx": float(r[0]),
        "r2_omega": float(r[1]),
        "n": len(e),
    }


def out_dir(spec: dict) -> Path:
    """The output directory, named by the spec's hash."""
    return OUT / hashlib.sha256(canonical_json(spec).encode()).hexdigest()[:16]


def write(out: Path, spec: dict, models: dict, results: dict, run_id: str, task: str) -> None:
    """Policies, sources, results and run card, written to ``out`` through a .partial directory."""
    tmp = out.with_name(out.name + ".partial")
    tmp.mkdir(parents=True, exist_ok=False)
    for name, m in models.items():
        g.save(m, tmp / f"policy_{name}.npz")
    files = {p.name: sha256_file(p) for p in sorted(tmp.glob("*.npz"))}
    (tmp / "sources.yaml").write_text(
        yaml.safe_dump({**spec, "files": files}, sort_keys=False), encoding="utf-8"
    )
    (tmp / "results.yaml").write_text(yaml.safe_dump(results, sort_keys=False), encoding="utf-8")
    card = plain_run_card(
        spec | {"run_id": run_id, "paper": "B", "experiment": "E7"}, engine="torch GRU", task=task
    )
    card.write(tmp / "run_card.yaml")
    tmp.rename(out)


def round0(cfg: dict, n, device) -> tuple[Path, dict]:
    """Every policy fitted on the nominal blocks and validated on the outer folds; reused when written."""
    spec = {"round": 0, "config": cfg, "sources": n.sources}
    out = out_dir(spec)
    if (out / "results.yaml").exists():
        return out, yaml.safe_load((out / "results.yaml").read_text())
    sd = n.e.std(0)
    models, res = {}, {"status": "smoke, not a result", "e_sd_nominal": sd.tolist(), "policies": {}}
    for name, (inp, matched) in POLICIES.items():
        x = n.x[name]
        m = models[name] = g.fit(x, n.e, n.blocks, matched, inp, device)
        pred = oof(x, n.e, n.blocks, inp, matched, m["config"], device)
        res["policies"][name] = {
            "input": inp,
            "input_width": x.shape[1],
            "n_in": m["n_in"],
            "hidden": m["hidden"],
            "trainable_parameters": g.trainable(m),
            "config": list(m["config"]),
            "tuning_loss": m["tune"],
            "val_nominal": scores(n.e, pred, sd),
        }
        log(f"round 0 {name}: {res['policies'][name]}")
    write(out, spec, models, res, "il-gru-r0", "IL-GRU round 0")
    return out, res


def dagger_data(runs: list[Path], law, driver_sha: str) -> SimpleNamespace:
    """The driver's DAgger episodes (sim/tasks/dagger.driven): the observation rows it read, teacher labels
    (offline, seed 0), e."""
    from flybrain.teacher import run_labels
    from sim.tasks.dagger import driven

    eps = driven(runs, driver_sha)
    x, e, lengths, check, labels = [], [], [], [], []
    for ep in eps:
        lab = run_labels.read(lab_dir := run_labels.stored(ep, 0))
        labels.append(lab_dir.name)
        with np.load(ep / "streams.npz") as z:
            x.append(z["obs"])
            check.append(float(np.abs(z["u_goal"] - linear_law(law, lab["f_c"])).max()))
        e.append(lab["y"] - linear_law(law, lab["f_c"]))
        lengths.append(len(lab["t"]))
        log(f"labelled {ep.name}: {lab_dir.name}")
    return SimpleNamespace(
        x=np.concatenate(x),
        e=np.concatenate(e),
        eps=eps,
        blocks=np.repeat(np.arange(len(eps)), lengths),
        labels=labels,
        u_goal_max_diff=max(check),
    )


def episode_metrics(runs: list[Path]) -> dict:
    """Navigation metrics of every episode of the DAgger runs."""
    return {
        f"{Path(r).name}/{m.parent.name}": yaml.safe_load(m.read_text())["metrics"]
        for r in runs
        for m in sorted(Path(r).glob("*/manifest.yaml"))
    }


def round1(cfg: dict, n, r0: Path, res0: dict, runs: list[Path], device) -> tuple[Path, dict]:
    """The driver (the only policy with a DAgger round of its own) refitted at its round-0 configuration on
    the nominal and DAgger blocks; validation before and after."""
    name = cfg["driver"]
    driver = r0 / f"policy_{name}.npz"
    dg = dagger_data(runs, n.law, sha256_file(driver))
    spec = {
        "round": 1,
        "config": cfg,
        "sources": n.sources,
        "round0": r0.name,
        "dagger": {"runs": [Path(r).name for r in runs], "labels": dg.labels},
    }
    out = out_dir(spec)
    sd = np.asarray(res0["e_sd_nominal"])
    blocks = np.concatenate([n.blocks, dg.blocks + n.blocks.max() + 1])
    nom = np.arange(len(blocks)) < len(n.blocks)
    e = np.concatenate([n.e, dg.e])
    inp, matched = POLICIES[name]
    x = np.concatenate([n.x[name], dg.x])
    config = res0["policies"][name]["config"]
    pred = oof(x, e, blocks, inp, matched, config, device)
    model = g.fit(x, e, blocks, matched, inp, device, config)
    res = {
        "status": "smoke, not a result",
        "dagger_episodes": [f"{d.parent.name}/{d.name}" for d in dg.eps],
        "dagger_samples": len(dg.e),
        "u_goal_max_abs_diff": dg.u_goal_max_diff,
        "closed_loop": episode_metrics(runs),
        "policies": {
            name: {
                "config": config,
                "trainable_parameters": g.trainable(model),
                "before": {
                    "val_nominal": res0["policies"][name]["val_nominal"],
                    "dagger_states": scores(dg.e, g.predict(g.load(driver), dg.x, dg.blocks, device), sd),
                },
                "after": {
                    "val_nominal": scores(n.e, pred[nom], sd),
                    "val_dagger": scores(dg.e, pred[~nom], sd),
                },
            }
        },
    }
    log(f"round 1 {name}: {res['policies'][name]}")
    write(out, spec, {name: model}, res, "il-gru-r1", "IL-GRU round 1 (one DAgger round, the driver)")
    return out, res


def figure(res: dict, runs: list[Path], *, theme: str = "light"):
    """Validation loss before and after the DAgger round of each policy that drove one; the DAgger
    episodes' paths."""
    from flybrain.viz.figures import draw_room, new_figure
    from flybrain.viz.style import palette, theme_context

    p = palette(theme)
    where = {Path(r).name: Path(r) for r in runs}
    eps = [where[r] / e for r, e in (d.split("/") for d in res["dagger_episodes"])]
    with theme_context(theme):
        fig = new_figure(theme, 4.0 * (1 + len(eps)), 4.2)
        ax = fig.add_subplot(1, 1 + len(eps), 1)
        names = list(res["policies"])
        bars = (
            ("before", "val_nominal", "nominal, round 0"),
            ("after", "val_nominal", "nominal, round 1"),
            ("before", "dagger_states", "DAgger states, round 0"),
            ("after", "val_dagger", "DAgger, round 1"),
        )
        for j, (when, key, label) in enumerate(bars):
            v = [res["policies"][k][when][key]["loss"] for k in names]
            ax.bar(np.arange(len(names)) + 0.2 * (j - 1.5), v, 0.2, color=p.series[j], label=label)
        ax.set_xticks(range(len(names)), names, fontsize=7)
        ax.set_ylabel("held-out loss (e SD units, summed outputs)")
        ax.set_title("IL-GRU validation loss (smoke)", color=p.ink, fontsize=9)
        ax.legend(frameon=False, labelcolor=p.ink, fontsize=7)
        for i, ep in enumerate(eps):
            ax = fig.add_subplot(1, 1 + len(eps), 2 + i)
            z = dict(np.load(ep / "streams.npz"))
            draw_room(ax, z, p)
            ax.plot(*z["route"].T, color=p.ink_secondary, lw=1, ls="--", label="route")
            ax.plot(*z["odom_pose"][:, :2].T, color=p.series[0], lw=2, label="u_goal + IL-GRU")
            ax.set_aspect("equal")
            ax.set_title(f"{ep.parent.name} {ep.name.split('-')[0]}", color=p.ink, fontsize=8)
            ax.legend(frameon=False, labelcolor=p.ink, fontsize=7, loc="lower right")
    return fig


def mlflow_log(cfg: dict, out: Path, res: dict, rnd: int, runs: list[Path]) -> str:
    """Run card, metrics, results and (round 1) the figure in MLflow E7-il; returns the run id."""
    import mlflow

    from flybrain.provenance.run_card import flat_metrics
    from flybrain.viz.figures import log_figures, save_themed

    card = plain_run_card(
        {
            **cfg,
            "run_id": f"il-gru-r{rnd}-{out.name}",
            "round": rnd,
            "output": out.name,
            "dagger_runs": [Path(r).name for r in runs],
            "stand_ins": [*STAND_INS, "IL-GRU sensors, sizes, sectors and grid [design/stand-in]"],
        },
        engine="torch GRU",
        task=f"IL-GRU round {rnd}",
    )
    run_id = log_run_card(card, experiment_name=EXPERIMENT)
    client = mlflow.MlflowClient(tracking_uri=default_tracking_uri())
    flat = {}
    flat_metrics("r", res["policies"], flat)
    for k, v in flat.items():
        client.log_metric(run_id, k, v)
    client.set_tag(run_id, "smoke", "true")
    for f in ("results.yaml", "sources.yaml"):
        client.log_artifact(run_id, str(out / f))
    if rnd == 1:
        paths = save_themed(figure, res, runs, experiment="E7_il", run=out.name, name="il_gru")
        log_figures(paths, run_id, client=client)
    return run_id


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", type=Path)
    ap.add_argument("--dagger", type=Path, nargs="*", default=[])
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n = nominal(cfg)
    r0, res0 = round0(cfg, n, device)
    log(f"round 0: {r0}")
    out, res, rnd = (r0, res0, 0) if not a.dagger else (*round1(cfg, n, r0, res0, a.dagger, device), 1)
    log(f"round {rnd}: {out}; MLflow {mlflow_log(cfg, out, res, rnd, a.dagger)}")
    if device == "cuda":
        log(f"torch peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
