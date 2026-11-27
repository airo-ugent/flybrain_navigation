"""E3 open-loop pilot over scene blocks of a twin episode batch: a smoke of the E3 shape, not a result.

    export PATH=$HOME/.local/bin:$PATH
    scripts/polite_run.sh -c 4 -m 16G -g 0 -t openloop-gpu -- uv run --frozen --extra frontend python -I \\
        scripts/run_openloop_pilot.py --config experiments/E3_openloop/blocks.yaml

Stages (docs/06 section 3.1 mode 1; docs/04 E3 and section 1): teacher labels of every nominal episode,
stored once under data/derived/teacher_labels/ and read back (flybrain.teacher.run_labels.stored_all); the
front-end cache per episode and condition (flybrain/openloop/conditions.build, cache.py): the configured
lost-camera conditions (one or several cameras) on the nominal episodes and their ego-motion-only
re-renders, the shifted condition on its own renders; g_fe with central-to-VPN edges cut; DN-pool states
of every instance, one engine batch per scene block (its streams share initial state and background
events, seed + block index); RO-lin on e_perp = e - g_hat(f_c) with nested CV over scene blocks (one
episode each, docs/04 1.4); N6 and the baselines; the rank test per rung (descriptive). The shifted
condition is scored with the nominal streams on the same blocks; I_ego comes from the re-renders and
I - I_ego (docs/04 1.9 item 7c) is scored over the same episode blocks. With
``device: cuda`` the core steps on the GPU (flybrain/openloop/states.py) and the first instance's first
block is also collected on the CPU for the docs/04 rate parity of the DN pool. ``subject`` names the
instance that plays the connectome (default the identity; docs/06 principle 6): it is ranked under the
name "connectome", and an identity instance that is not the subject joins the subject's rung as a null.
The teacher must pass its noise ceiling on the pooled episodes or the run stops after the labels. g_hat
rule [design]: g_hat = 0 for an output where its out-of-fold R^2 on e is <= 0. ``replay_s`` (PI decision 5,
not yet registered) sets the replay per held-out condition by rung: each instance runs the first scene blocks
of ``episodes`` that hold its rung's replay, the connectome role the most of any rung, and is paired with each
rung on that rung's blocks (docs/decisions/wp3-replay-per-rung.md). Provenance: the manifest
hashes config, inputs and outputs and records the run card's git SHA and dirty flag. Outputs:
data/derived/openloop_pilot/<hash>/, data/figures/<experiment>_pilot/<run>/ and MLflow experiment
"<experiment>-pilot" (E3, or D2 for the sensitivity run).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
import yaml
from pydantic import Field, field_validator

from analysis.rank_test import effect, rank_p
from flybrain.config import RunConfig, canonical_json
from flybrain.connectome.malecns import load_malecns
from flybrain.connectome.sources import sha256_file
from flybrain.core.operating_point import core_neurons, driven_engine, instance_weights
from flybrain.core.parity import rate_parity
from flybrain.interfaces import input_map as im
from flybrain.interfaces.degradations import REGISTRY
from flybrain.ladder import n6
from flybrain.openloop import cache, figures, states
from flybrain.openloop import conditions as oc
from flybrain.openloop.blocks import episode_blocks, partner
from flybrain.provenance.run_card import REPO_ROOT, build_run_card, log, mlflow_run
from flybrain.readout.features import lag_pairs, n6_vector
from flybrain.readout.goal import fit_g_hat
from flybrain.readout.ridge import nested_cv, r2
from flybrain.teacher import run_labels
from flybrain.teacher.labels import NOISE_CEILING, PARAMS, noise_ceiling
from flybrain.viz.figures import log_figures, save_themed

DERIVED = REPO_ROOT / "data" / "derived" / "openloop_pilot"
SMOKE = "pilot smoke over scene blocks, not a result"
NEAR_M, R_PERSON = 1.5, 0.25  # docs/04 E3 target-variance rule; person capsule radius
A1_GPU_S, A2_GPU_S = 0.1, 0.025  # docs/04 3.1: GPU-s per model second (A1), per robot second (A2)
STAND_INS = [
    "Poisson background 2 Hz at gain 0.06875 mV (regime drive and band open)", "g_fe target 30 Hz",
    "s = 1", "tie rule ties_fixed", "no synapse threshold", "histamine excitatory", "units off",
    "N3c as the type-level rung (change share 0.82)", "teacher K = 1,024 with the 0.9 noise-ceiling bar",
    "g_hat = 0 where its out-of-fold R² <= 0", "label lag 0", "HM-c coupling-preserving saturation",
    "all-visible body masks", "zero arm pose", "placeholder field set", "walking speeds 0.8 to 1.5 m/s",
    "luminance Rec. 709 on sRGB-decoded frames", "g_fe calibrated on the first episode",
    "core on the GPU step when device is cuda: compiled unless the config sets step: deterministic "
    "(PI decision 3, not yet registered)",
]  # fmt: skip
REGISTRATION = "every number a smoke until the registration note is filed"


def stand_ins(cfg) -> list[str]:
    """STAND_INS with the drive and g_fe entries read from the config (equal to STAND_INS at 2 Hz and a
    g_fe calibrated to 30 Hz); a one-point g_fe grid is named as fixed, not calibrated."""
    fixed = len(cfg.g_fe_grid) == 1
    fe = (
        f"g_fe {cfg.g_fe_grid[0]:g} fixed by the config"
        if fixed
        else f"g_fe target {cfg.g_fe_target_hz:g} Hz"
    )
    drive = f"Poisson background {cfg.drive_hz:g} Hz at gain {cfg.gain_mv:g} mV (regime drive and band open)"
    if cfg.kick_frac is not None:
        drive += f", kicks of {cfg.kick_frac:g} of rest to threshold (sub-threshold, PI decision 58)"
    rest = [x for x in STAND_INS[2:] if not (fixed and x == "g_fe calibrated on the first episode")]
    return [drive, fe, *rest]


class PilotConfig(RunConfig):
    """experiments/E3_openloop/blocks.yaml."""

    episodes: list[str]
    shifted: list[str]
    ego: list[str]
    device: Literal["cpu", "cuda"] = "cpu"
    input_map: str
    input_map_anatomy: str
    input_map_calibration: str
    # condition -> its lost cameras (docs/04 1.7; docs/05 2.8): null, one camera id, or a list of several
    conditions: dict[str, str | list[str] | None]
    weights_variant: str
    instances: list[str]
    subject: str | None = None  # the instance that plays the connectome; None: the identity
    gain_mv: float
    drive_hz: float
    # Poisson kick as a fraction of the 7 mV from rest to threshold (PI decision 58, a sub-threshold
    # background; operating_point.kick_params); None: Shiu's kick, w_syn x f_poi
    kick_frac: float | None = Field(default=None, gt=0)
    warmup_ms: float
    s: float
    g_fe_target_hz: float
    g_fe_grid: list[float]
    teacher_seeds: list[int]
    label_lag_steps: int
    baselines: list[str]
    # Replay per held-out condition in s by rung ("N5", "N1", ...) or "default" (PI decision 5, not yet
    # registered): distinct scene blocks taken in list order from ``episodes`` (which may span several twin
    # batches), never repeats; None runs every listed block for every instance, as the earlier pilots did.
    replay_s: dict[str, float] | None = None

    @field_validator("conditions")
    @classmethod
    def _lost_cameras(cls, v):
        """Nominal and the lost-camera conditions only, each with the camera set the registry gives it, in
        the manifests' form (a one-item list reads as its camera id, so the stored configs keep their hash).
        A column, current, scan or render condition would be cached here as nominal columns under its name."""
        out = {}
        for c, lost in v.items():
            d = REGISTRY.get(c)
            if d is None or d.stages not in ([], ["sampler"]):
                raise ValueError(
                    f"{c}: the pilot caches nominal and lost-camera conditions only; a column, current, scan "
                    "or render condition is not applied here (a render goes under shifted)"
                )
            out[c] = oc.lost_camera(d.lost)
            given = [lost] if isinstance(lost, str) else lost or []
            if sorted(given) != sorted(d.lost):
                raise ValueError(f"{c} loses {out[c]}, not {lost}")
        return out

    @field_validator("replay_s")
    @classmethod
    def _positive(cls, v):
        if v is not None and (not v or min(v.values()) <= 0):
            raise ValueError("replay_s needs at least one entry, each above 0 s")
        return v


# -- stages -------------------------------------------------------------------------------------------------


def streams(d: Path) -> dict:
    with np.load(d / "streams.npz") as f:
        return {k: f[k] for k in f.files}


def near_mask(z: dict) -> np.ndarray:
    """Steps within 1.5 m of a clutter hit or a person's surface (base_link distance)."""
    clutter = run_labels.clutter_distance(z)
    people = np.hypot(*(z["people_pose"][..., :2] - z["odom_pose"][:, None, :2]).transpose(2, 0, 1))
    return (clutter <= NEAR_M) | (np.nanmin(people, 1, initial=np.inf) - R_PERSON <= NEAR_M)


def plan(cfg: PilotConfig, eps: list[Path], zs: list[dict]) -> list[list[tuple]]:
    """Streams per scene block as (key, episode dir, condition): the conditions on the nominal episode, the
    shifted condition on its render, ``ego/<condition>`` on the ego-motion-only render. One stream per key
    and block: a second render paired with a block (a lit ego render listed under ego) is refused, as
    readouts would keep only the last."""
    rows = [[(c, d, c) for c in cfg.conditions] for d in eps]

    def add(d: Path, z: dict, new: list[tuple]) -> None:
        row = rows[partner(z, zs)]
        have = {k: e for k, e, _ in row}
        clash = [k for k, *_ in new if k in have]
        if clash:
            raise SystemExit(f"{d.name}: {clash} of block {row[0][1].name} already come from "
                             f"{have[clash[0]].name}; one render per block and key")  # fmt: skip
        row += new

    for d in (REPO_ROOT / p for p in cfg.shifted):
        z = streams(d)
        add(d, z, [(str(z["condition"]), d, str(z["condition"]))])
    for d in (REPO_ROOT / p for p in cfg.ego):
        add(d, streams(d), [(f"ego/{c}", d, c) for c in cfg.conditions])
    return rows


def replay_blocks(replay_s: dict | None, roles: list[str], block_s: list[float]) -> dict[str, int]:
    """Scene blocks per role (PI decision 5): the shortest prefix of the listed blocks (durations block_s)
    holding the role's rung replay (its rung's entry, else "default"); the connectome role takes the most of
    any rung, as it is paired with every rung on that rung's blocks. None: every block for every role. Replay
    is distinct scene blocks (docs/04 1.4: a scene block is one episode; folds resample whole blocks), so a
    replay longer than the listed blocks is refused, never filled with repeats."""
    if replay_s is None:
        return {r: len(block_s) for r in roles}
    rungs = {r: r.split("-")[0] for r in roles if r != "connectome"}
    unknown = sorted(set(replay_s) - {"default", *rungs.values()})
    if unknown:
        raise SystemExit(f"replay_s names {unknown}, not a rung of the instances nor default")
    ends = np.cumsum(block_s)

    def blocks(rung: str) -> int:
        want = replay_s.get(rung, replay_s.get("default"))
        if want is None:
            raise SystemExit(f"replay_s has no entry for rung {rung} and no default")
        k = int(np.searchsorted(ends, want - states.FRAME_MS / 2000)) + 1  # within half a frame
        if k > len(ends):
            raise SystemExit(
                f"rung {rung}: {want:g} s of replay needs more distinct scene blocks than the {len(ends)} "
                f"listed ({ends[-1]:g} s); list another twin batch's episodes"
            )
        return k

    out = {role: blocks(rung) for role, rung in rungs.items()}
    out["connectome"] = max(out.values()) if out else blocks("default")
    return {r: out[r] for r in roles}


def engine(w, batch: int, n_frames: int, cfg: PilotConfig, seed: int, device: str, cap: int = 1):
    """Poisson-driven engine for the warmup and ``n_frames`` frames on ``device``, every batch row from the
    same state; returns it with the warmup steps. The kicks and the initial state are
    drawn on the host, so they are the same on both devices."""
    warm = round(cfg.warmup_ms / cfg.dt)
    n_steps = warm + n_frames * round(states.FRAME_MS / cfg.dt)
    kw = {}
    if device == "cuda":
        import torch._inductor.config

        torch._dynamo.reset()  # a fresh compile per engine; the recompile limit would fall back to eager
        torch._inductor.config.compile_threads = 1  # no compile worker pool: host memory stays in its cap
        kw = states.gpu_step(batch, cfg.dt, cap, cfg.step)
    eng = driven_engine(
        w, cfg.gain_mv, "poisson", cfg.drive_hz, np.ones(w.shape[0], bool),
        dt_ms=cfg.dt, n_steps=n_steps, seed=seed, batch=batch, kick_frac=cfg.kick_frac, **kw,
    )  # fmt: skip
    eng.v[1:] = eng.v[0]
    return eng, warm


def calibrate_g_fe(w_vpn, cur: np.ndarray, cfg: PilotConfig) -> dict:
    """Mean VPN rate per g_fe on the grid, VPNs alone (VPN-to-VPN weights w_vpn), nominal currents."""
    vpn_idx = np.arange(w_vpn.shape[0])
    n_g = len(cfg.g_fe_grid)
    cur_b = np.broadcast_to(cur, (n_g, *cur.shape))
    _, counts = run(w_vpn, cur_b, vpn_idx, np.empty(0, int), cfg.g_fe_grid, cfg, cfg.seed, cfg.device)
    rates = counts.sum(1) / len(vpn_idx) / (len(cur) * states.FRAME_MS / 1000)
    i = int(np.argmin(np.abs(np.log(np.maximum(rates, 1e-9) / cfg.g_fe_target_hz))))
    return {"grid": cfg.g_fe_grid, "vpn_rate_hz": rates.tolist(), "g_fe": cfg.g_fe_grid[i],
            "vpn_rate_at_g_fe_hz": float(rates[i]), "target_hz": cfg.g_fe_target_hz}  # fmt: skip


def run(w, cur: np.ndarray, vpn_idx, dn_idx, g_fe, cfg: PilotConfig, seed: int, device: str):
    """states.run_frames on a fresh engine; on cuda the capacities double until no step overflows."""
    for cap in (1, 2, 4, 8, 16):
        eng, warm = engine(w, len(cur), cur.shape[1], cfg, seed, device, cap)
        try:
            return states.run_frames(eng, cur, vpn_idx, dn_idx, g_fe, warm, cfg.s)
        except RuntimeError as err:
            if device == "cpu" or "capacity" not in str(err):
                raise
            log(f"capacity x{cap} exceeded; doubling")
        del eng  # the overflowed engine's device memory goes before the larger one is built (on a shared
        if device == "cuda":  # card the two together did not fit: 2026-10-20, the sub-threshold K = 5 pilot)
            import torch

            torch.cuda.empty_cache()
    raise RuntimeError("capacity x16 exceeded")


def collect(
    path: Path, w, cur: np.ndarray, vpn_idx, dn_idx, g_fe: float, cfg: PilotConfig, seed: int, device: str
) -> dict:
    """DN features (rows, T, n_dn) of one instance on one scene block's streams, saved to ``path`` (reused
    if present)."""
    if path.exists():
        with np.load(path) as f:
            return {k: f[k] for k in f.files}
    t0 = time.perf_counter()
    feats, counts = run(w, cur, vpn_idx, dn_idx, g_fe, cfg, seed, device)
    sec = cur.shape[1] * states.FRAME_MS / 1000
    n_steps = round(cfg.warmup_ms / cfg.dt) + cur.shape[1] * round(states.FRAME_MS / cfg.dt)
    rec = {
        "features": feats,
        "dn_neuron_hz": (counts[:, dn_idx] / sec).astype(np.float32),
        "core_rate_hz": counts.mean(1) / sec,
        "vpn_rate_hz": counts[:, vpn_idx].mean(1) / sec,
        "dn_rate_hz": counts[:, dn_idx].mean(1) / sec,
        "frac_above_100hz": (counts / sec > 100).mean(1),
        "dn_share_above_1hz": (counts[:, dn_idx] / sec >= 1).mean(1),
        "wall_s": np.float64(time.perf_counter() - t0),
        "model_s": np.float64(n_steps * cfg.dt / 1000),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **rec)
    return rec


def readout(x: np.ndarray, target: np.ndarray, blocks: np.ndarray, lag: int, model=None) -> dict:
    """Nested scene-blocked CV of ``target`` from ``x`` at label lag ``lag``; RO-lin or a baselines module."""
    xs, ys, bs = lag_pairs(x, target, blocks, lag)
    if model is None:
        return nested_cv(xs, ys, bs)
    from baselines.common import nested_cv as ref_cv

    return ref_cv(model, xs, ys, bs)


# -- run ----------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "experiments/E3_openloop/blocks.yaml")
    args = ap.parse_args(argv)
    cfg = PilotConfig.from_yaml(args.config)
    log(f"torch threads {torch.get_num_threads()}")
    m = im.load(
        REPO_ROOT / cfg.input_map,
        expect_anatomy=cfg.input_map_anatomy,
        expect_calibration=cfg.input_map_calibration,
    )
    docs = {p: yaml.safe_load((REPO_ROOT / p / "manifest.yaml").read_text()) for p in cfg.instances}
    names = roles(docs, cfg.subject)
    sources = {
        "episodes": {Path(p).name: cache.episode_files(REPO_ROOT / p)
                     for p in (*cfg.episodes, *cfg.shifted, *cfg.ego)},
        "input_map": {"path": cfg.input_map, **m.hashes()},
        "instances": {
            p: {"edges_content_sha256": d["edges_content_sha256"], "tie_rule": d["sources"]["tie_rule"]}
            for p, d in docs.items()
        },
        "teacher": PARAMS,
    }  # fmt: skip
    card = build_run_card(cfg)
    git = {"git_sha": card.provenance.git_sha, "git_dirty": card.provenance.git_dirty}
    h = hashlib.sha256(canonical_json({"config": cfg.model_dump(mode="json"), "sources": sources}).encode())
    h = h.hexdigest()[:16]
    run, out = f"{cfg.run_id}-{h}", DERIVED / h
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"config": str(args.config), "config_hash": card.provenance.config_hash, "git": git,
                "sources": sources}  # fmt: skip
    (out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    card.write(out / "run_card.yaml")
    tags = {**card.tags(), "smoke": "true", "device": cfg.device}
    client, run_id = mlflow_run(f"{cfg.experiment}-pilot", run, tags)
    for f in (out / "run_card.yaml", args.config):
        client.log_artifact(run_id, str(f))
    log(f"run {run}: {out}; MLflow run {run_id}")
    timing: dict[str, float] = {}
    try:
        results, labels = pilot(cfg, m, names, git, out, run, client, run_id, timing)
    except BaseException:
        client.set_terminated(run_id, status="FAILED")
        raise
    results |= {"run": run, "mlflow_run_id": run_id, "status": SMOKE, "stage_wall_s": timing}
    (out / "results.yaml").write_text(yaml.safe_dump(results, sort_keys=False), encoding="utf-8")
    outputs = sorted(p for p in out.rglob("*") if p.is_file() and p.name not in ("manifest.yaml",))
    manifest |= {"labels": labels, "outputs": {str(p.relative_to(out)): sha256_file(p) for p in outputs}}
    (out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    for f in ("manifest.yaml", "results.yaml"):
        client.log_artifact(run_id, str(out / f))
    client.set_terminated(run_id, status="FINISHED")
    log(f"done: {out / 'results.yaml'}")
    return 0


def roles(docs: dict, subject: str | None) -> dict:
    """Substrate name per instance: the subject (default the identity) is "connectome", the others
    ``<rung>-<id>``; an identity instance that is not the subject takes the subject's rung."""
    rung = {p: d["rung"] for p, d in docs.items()}
    subject = subject or next(p for p, r in rung.items() if r == "identity")
    if subject not in rung:
        raise SystemExit(f"subject {subject} is not among the instances")
    rung = {p: rung[subject] if r == "identity" else r for p, r in rung.items()}
    return {p: "connectome" if p == subject else f"{r}-{docs[p]['id'][:6]}" for p, r in rung.items()}


def teacher_labels(eps: list[Path], zs: list[dict], cfg: PilotConfig, timing: dict):
    """Seed-0 labels per episode (stored once, read back), the label directories, the steps near clutter or
    people and the noise ceiling (pooled, per episode); stops the run when the pooled ceiling fails."""
    t0 = time.perf_counter()
    flat = run_labels.stored_all([(d, s) for d in eps for s in cfg.teacher_seeds])
    n_s = len(cfg.teacher_seeds)
    dirs = [flat[i : i + n_s] for i in range(0, len(flat), n_s)]
    labs = [[run_labels.read(d) for d in ds] for ds in dirs]
    near = [near_mask(z) for z in zs]
    timing["labels"] = time.perf_counter() - t0
    ceiling = noise_ceiling(*(np.concatenate([lb[j]["e"] for lb in labs]) for j in (0, 1)))
    per_ep = [noise_ceiling(lb[0]["e"], lb[1]["e"]).tolist() for lb in labs]
    log(f"labels: {timing['labels']:.0f} s; noise ceiling R² of e pooled {ceiling.round(3).tolist()}, "
        f"lowest episode {np.nanmin(per_ep, 0).round(3).tolist()}")  # fmt: skip
    if not ceiling.min() >= NOISE_CEILING:
        raise SystemExit(f"teacher fails its noise ceiling ({ceiling.tolist()} < {NOISE_CEILING})")
    dir_names = {
        d.name: {s: ds[j].name for j, s in enumerate(cfg.teacher_seeds)}
        for d, ds in zip(eps, dirs, strict=True)
    }
    return [lb[0] for lb in labs], dir_names, near, ceiling, per_ep


def front_end(m, rows: list[list[tuple]], git: dict, seed: int, timing: dict):
    """Front-end cache of every stream through conditions.build (a lost-camera condition reads the W without
    its cameras, the same directories as t4_run); returns the held currents per block (rows, T, n_vpn), the
    VPN current operator and the summed cache build time."""
    from flybrain.frontend.flyvis_wrapper.model import FlyvisFrontEnd

    t0 = time.perf_counter()
    fe = FlyvisFrontEnd.load()
    op = im.VpnCurrentOperator.from_map(m, fe.cell_types)
    cur, build_s = [], 0.0
    for r in rows:
        held = []
        for _, d, cond in r:
            c, doc = cache.read(oc.build(d, m, fe, op, cond, git, seed), mmap=True)
            held.append(states.held(c["currents"], c["grey_current"]))
            build_s += doc["build_wall_s"]
        cur.append(np.stack(held))
        log(f"cache {r[0][1].name}: {[k for k, *_ in r]}")
    timing["cache"] = time.perf_counter() - t0
    return cur, op, build_s


def core_states(cfg: PilotConfig, m, op, cur: list, eps: list[Path], names: dict, n_blocks: dict, out: Path,
                timing: dict):  # fmt: skip
    """g_fe calibration on the first block's nominal currents, then the DN-pool states of every instance on
    its first n_blocks[role] blocks; returns the state records (role -> per block), the calibration and the
    DN-pool size."""
    t0 = time.perf_counter()
    graph = load_malecns(variant=cfg.weights_variant)
    core = core_neurons(graph)
    del graph
    ids = pd.Index(core["neuron_id"])
    vpn_idx, dn_idx = ids.get_indexer(op.vpn_ids), ids.get_indexer(m.table("dn_pool")["neuron_id"])
    if (vpn_idx < 0).any() or (dn_idx < 0).any():
        raise SystemExit("VPNs or DN-pool neurons outside the core")
    timing["core_load"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    w_vpn = instance_weights(REPO_ROOT / cfg.instances[0], core)[0][vpn_idx][:, vpn_idx]
    cal = calibrate_g_fe(w_vpn, cur[0][0], cfg)
    timing["g_fe"] = time.perf_counter() - t0
    log(f"g_fe {cal['g_fe']:g}: VPN rate {cal['vpn_rate_at_g_fe_hz']:.1f} Hz ({timing['g_fe']:.0f} s)")

    recs, parity = {}, None
    for p in cfg.instances:
        t0 = time.perf_counter()
        w, _ = instance_weights(REPO_ROOT / p, core)
        if (w[vpn_idx][:, vpn_idx] != w_vpn).nnz:  # edges onto VPNs are fixed interface
            raise SystemExit(f"{p}: VPN-to-VPN weights differ from {cfg.instances[0]}")
        n = names[p]
        recs[n] = [
            collect(out / "states" / n / f"{d.name}.npz", w, c, vpn_idx, dn_idx, cal["g_fe"], cfg,
                    cfg.seed + i, cfg.device)
            for i, (d, c) in enumerate(zip(eps[: n_blocks[n]], cur[: n_blocks[n]], strict=True))
        ]  # fmt: skip
        timing[f"states_{n}"] = time.perf_counter() - t0
        r, wall = recs[n][0], timing[f"states_{n}"]
        log(f"{n}: block 0 core {r['core_rate_hz']} Hz, DN {r['dn_rate_hz']} Hz; {wall:.0f} s")
        if cfg.device == "cuda" and parity is None:
            t0 = time.perf_counter()
            cpu = collect(out / "states_cpu" / n / f"{eps[0].name}.npz", w, cur[0], vpn_idx, dn_idx,
                          cal["g_fe"], cfg, cfg.seed, "cpu")  # fmt: skip
            timing["states_cpu_block0"] = time.perf_counter() - t0
            parity = device_parity(cpu, r, n, eps[0].name)
            log(f"device parity: {parity['pooled']}")
    return recs, cal, len(dn_idx), parity


def device_parity(cpu: dict, gpu: dict, instance: str, block: str) -> dict:
    """docs/04 rate parity of the DN pool, GPU against CPU, per stream and over all streams' neurons."""

    def row(p):
        return {k: float(v) for k, v in vars(p).items()} | {"passed": p.passed}

    a, b = cpu["dn_neuron_hz"], gpu["dn_neuron_hz"]
    return {"instance": instance, "block": block,
            "per_stream": [row(rate_parity(x, y)) for x, y in zip(a, b, strict=True)],
            "pooled": row(rate_parity(a.ravel(), b.ravel())),
            "wall_s": {"cpu": float(cpu["wall_s"]), "cuda": float(gpu["wall_s"])},
            "comparison": "rate level: same kicks and initial state on both devices; the spike trains "
            "diverge with the float summation order"}  # fmt: skip


def perpendicular_error(labs: list[dict], near: np.ndarray, blocks: np.ndarray):
    """e_perp = e - g_hat(f_c) under the g_hat rule, over the pooled episodes with episode folds; returns
    e_perp, the g_hat used, its out-of-fold R² on e and the teacher summary."""
    e, y, f_c = (np.concatenate([lb[k] for lb in labs]) for k in ("e", "y", "f_c"))
    g_oof, _ = fit_g_hat(f_c, e, blocks)
    r2_g = r2(e, g_oof)
    g_used = np.where(r2_g > 0, g_oof, 0.0)  # the g_hat rule: no out-of-fold skill, no g_hat
    ep = e - g_used
    teacher = {"var_e_over_var_y": (e.var(0) / y.var(0)).tolist(),
               "var_eperp_over_var_y_near": (ep[near].var(0) / y[near].var(0)).tolist(),
               "share_e_nonzero": (np.abs(e) > 1e-9).mean(0).tolist(),
               "r2_e_on_f_c": r2_g.tolist(),
               "g_hat_used": (r2_g > 0).tolist(),
               "steps_near": int(near.sum()), "steps": len(e)}  # fmt: skip
    return ep, g_used, r2_g, teacher


def designs(rows: list[list[tuple]], n_t: list[int], cfg: PilotConfig) -> dict:
    """Scored sets as label -> (stream key, blocks used, block id per step): the conditions over every
    block; ``lit/nominal`` and ``lit/<shifted>`` on the blocks with the shifted render; ``ego-src/<c>`` and
    ``ego/<c>`` on the blocks with an ego render."""
    every = list(range(len(rows)))
    out = {c: (c, every, episode_blocks(n_t)) for c in cfg.conditions}
    shifted = sorted({k for r in rows for k, *_ in r if k not in cfg.conditions and not k.startswith("ego/")})
    if len(shifted) > 1:
        raise SystemExit(f"one shifted condition per run, got {shifted}")
    for k in shifted:
        idx = [i for i, r in enumerate(rows) if any(q == k for q, *_ in r)]
        bl = episode_blocks([n_t[i] for i in idx])
        out |= {"lit/nominal": ("nominal", idx, bl), f"lit/{k}": (k, idx, bl)}
    idx = [i for i, r in enumerate(rows) if any(q.startswith("ego/") for q, *_ in r)]
    if idx:
        bl = episode_blocks([n_t[i] for i in idx])
        for c in cfg.conditions:
            out |= {f"ego-src/{c}": (c, idx, bl), f"ego/{c}": (f"ego/{c}", idx, bl)}
    return out


def readouts(recs, cur, rows, ep_by, by_k: dict, n_dn: int, cfg: PilotConfig, timing: dict):
    """I per substrate and scored set: RO-lin on every instance's DN pool over its own blocks and on N6 (every
    set, every block), the baselines on the full filtered currents (the conditions over every block); the
    connectome role also on each rung's blocks where they are fewer than its own. by_k holds the scored sets
    (designs) per block count. Returns I, the connectome's I by rung (rung -> label -> I, only the rungs with
    fewer blocks) and its outer-fold predictions on the first condition (the figure's trace)."""
    pos = [{k: j for j, (k, *_) in enumerate(r)} for r in rows]
    proj = n6.projection(cur[0].shape[2], n_dn)
    every = by_k[len(rows)]

    def score(get, design, labels=None, model=None):
        res = {}
        for lbl in labels or design:
            key, idx, bl = design[lbl]
            x = np.concatenate([get(i, pos[i][key]) for i in idx]).astype(np.float64)
            res[lbl] = readout(x, np.concatenate([ep_by[i] for i in idx]), bl, cfg.label_lag_steps, model)
        return res

    t0 = time.perf_counter()
    info, by_rung, pred = {}, {}, None
    for n, r in recs.items():
        res = score(lambda i, j, r=r: r[i]["features"][j], by_k[len(r)])
        info[n] = {lbl: v["I"] for lbl, v in res.items()}
        if n == "connectome":
            pred = res[next(iter(cfg.conditions))]["pred"]
        log(f"{n}: I {info[n]}")
    conn = recs["connectome"]
    for rung, k in sorted({n.split("-")[0]: len(r) for n, r in recs.items() if n != "connectome"}.items()):
        if k < len(conn):
            res = score(lambda i, j: conn[i]["features"][j], by_k[k])
            by_rung[rung] = {lbl: v["I"] for lbl, v in res.items()}
            log(f"connectome on the {k} blocks of {rung}: I {by_rung[rung]}")
    timing["readout_core"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    info["N6"] = {lbl: v["I"] for lbl, v in score(lambda i, j: n6_vector(cur[i][j]) @ proj, every).items()}
    timing["readout_N6"] = time.perf_counter() - t0
    log(f"N6: {info['N6']}")
    for b in cfg.baselines:
        t0, n = time.perf_counter(), b.upper().replace("NGRC", "NG-RC")
        model = importlib.import_module(f"baselines.{b}")
        res = score(lambda i, j: n6_vector(cur[i][j]), every, cfg.conditions, model)
        info[n] = {lbl: v["I"] for lbl, v in res.items()}
        timing[f"readout_{n}"] = time.perf_counter() - t0
        log(f"{n}: {info[n]} ({timing[f'readout_{n}']:.0f} s)")
    return info, by_rung, pred


def rank_tests(table: dict, instances: list[str], labels: list[str], by_rung: dict | None = None) -> dict:
    """Descriptive rank test of the connectome against each rung with two or more instances, per label; the
    connectome's value on that rung's blocks where by_rung holds one."""
    ranks = {}
    for rung in ("N5", "N1", "N3c"):
        members = [n for n in instances if n.startswith(f"{rung}-")]
        if len(members) < 2:
            continue
        s0 = (by_rung or {}).get(rung, table["connectome"])
        for c in labels:
            null = np.array([table[n][c] for n in members])
            ranks[f"{rung}/{c}"] = {"K": len(null), "p": rank_p(s0[c], null), **effect(s0[c], null)}
    return ranks


def cost_ledger(
    cfg: PilotConfig, rows: list[list[tuple]], n_t: list[int], recs: dict, build_s: float, timing: dict
) -> dict:
    """Wall time per unit of model, stream and robot time against the docs/04 3.1 assumptions A1 and A2."""
    stream_s = sum(len(r) * n for r, n in zip(rows, n_t, strict=True)) * states.FRAME_MS / 1000
    robot_s = sum(n_t) * states.FRAME_MS / 1000
    twin = {}
    for b in sorted({d.parent for r in rows for _, d, _ in r}):
        met = json.loads((b / "result.json").read_text())["metrics"]
        rate = met["env_steps_per_s"]
        twin[b.name] = {"env_steps_per_s": rate, "gpu_s_per_robot_s": 1 / (rate * states.FRAME_MS / 1000)}
    return {
        "A1_assumed_gpu_s_per_model_s": A1_GPU_S,
        "core_device": cfg.device,
        "core_wall_s_per_block": {n: [float(x["wall_s"]) for x in r] for n, r in recs.items()},
        "core_wall_s_per_model_s_per_stream": {
            n: sum(float(x["wall_s"]) for x in r)
            / sum(float(x["model_s"]) * len(x["features"]) for x in r)
            for n, r in recs.items()
        },
        "A2_assumed_gpu_s_per_robot_s": A2_GPU_S,
        "twin_gpu_s_per_robot_s": twin,
        "frontend_cpu_s_per_robot_s": build_s / stream_s,
        "labels_cpu_s_per_robot_s_per_seed": timing["labels"] / (robot_s * len(cfg.teacher_seeds)),
        "robot_s": robot_s, "stream_s": stream_s,
        "gpu_peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9 if cfg.device == "cuda" else None,
        "gpu_step": cfg.step if cfg.device == "cuda" else None,
        "note": f"core on {cfg.device} (on cuda the wall includes each engine's compile and capture), front "
        "end on CPU, batch = the streams of one scene block; A1 and A2 are GPU assumptions; the twin rows "
        "are the batches' own GPU throughput (renderer-bound); the front end "
        "time is the cache build (reading, sampler, flyvis, currents); labels and states reused from an "
        "earlier attempt count as their reading time",
    }  # fmt: skip


def log_metrics(client, run_id: str, info, ego, ranks, timing, cal, r2_g, ceiling) -> None:
    """I, I - I_ego, rank p, stage walls, g_fe, g_hat R² and the noise ceiling as MLflow metrics."""
    for n, d in info.items():
        for lbl, v in d.items():
            client.log_metric(run_id, f"I.{n}.{lbl}", float(v))
    for n, d in ego.items():
        for c, v in d.items():
            client.log_metric(run_id, f"I_minus_I_ego.{n}.{c}", float(v))
    for k, v in ranks.items():
        client.log_metric(run_id, f"rank_p.{k}", v["p"])
    for k, v in timing.items():
        client.log_metric(run_id, f"wall_s.{k}", float(v))
    client.log_metric(run_id, "g_fe", cal["g_fe"])
    for n, v, c in zip(run_labels.OUTPUTS, r2_g, ceiling, strict=True):
        client.log_metric(run_id, f"g_hat_r2.{n}", float(v))
        client.log_metric(run_id, f"noise_ceiling.{n}", float(c))


def pilot(cfg, m, names, git, out, run, client, run_id, timing) -> tuple[dict, dict]:
    """Labels, cache, core states, readouts, rank tests, figures; returns the results and the label dirs."""
    eps = [REPO_ROOT / p for p in cfg.episodes]
    zs = [streams(d) for d in eps]
    rows = plan(cfg, eps, zs)
    n_t = [len(z["t"]) for z in zs]
    n_blocks = replay_blocks(cfg.replay_s, list(names.values()), [n * states.FRAME_MS / 1000 for n in n_t])
    k_max = max(n_blocks.values())  # the blocks past every role's replay are not used
    eps, zs, rows, n_t = eps[:k_max], zs[:k_max], rows[:k_max], n_t[:k_max]
    rung_blocks = {n.split("-")[0]: b for n, b in n_blocks.items()}
    log(f"scene blocks per role: {n_blocks}")
    labs, label_dirs, near, ceiling, ceiling_ep = teacher_labels(eps, zs, cfg, timing)
    cur, op, build_s = front_end(m, rows, git, cfg.seed, timing)
    recs, cal, n_dn, parity = core_states(cfg, m, op, cur, eps, names, n_blocks, out, timing)
    for d, c in zip(eps, cur, strict=True):  # N6's states for the closed-loop bundle (controller.NoCore)
        f = out / "states_n6" / "N6-s0" / f"{d.name}.npz"
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez(f, features=n6.features(c, n_dn, 0).astype(np.float32), seed=0)

    blocks = episode_blocks(n_t)
    ep, g_used, r2_g, teacher = perpendicular_error(labs, np.concatenate(near), blocks)
    teacher |= {"noise_ceiling_r2_e": ceiling.tolist(), "noise_ceiling_r2_e_per_episode": ceiling_ep}
    log(f"teacher: {teacher}")
    ep_by = np.split(ep, np.cumsum(n_t)[:-1])
    by_k = {k: designs(rows[:k], n_t[:k], cfg) for k in sorted(set(n_blocks.values()))}
    design = by_k[k_max]
    conds = list(cfg.conditions)
    info, by_rung, pred = readouts(recs, cur, rows, ep_by, by_k, n_dn, cfg, timing)

    def minus_ego(table: dict) -> dict:
        return {n: {c: d[f"ego-src/{c}"] - d[f"ego/{c}"] for c in conds} for n, d in table.items()
                if f"ego/{conds[0]}" in d}  # fmt: skip

    ego, ego_by_rung = minus_ego(info), minus_ego(by_rung)
    lit = [lbl for lbl in design if lbl.startswith("lit/")]
    ranks = rank_tests(info, list(recs), [*conds, *lit], by_rung)
    ranks |= (
        {f"I_minus_I_ego/{k}": v for k, v in rank_tests(ego, list(recs), conds, ego_by_rung).items()}
        if ego else {}
    )  # fmt: skip

    def figure(builder, *a, name):
        log_figures(
            save_themed(builder, *a, experiment=f"{cfg.experiment}_pilot", run=run, name=name),
            run_id,
            client=client,
        )

    ghat = ", ".join(f"{n} {v:.2f}" for n, v in zip(run_labels.OUTPUTS, r2_g, strict=True))
    rungs = [Path(q).parent.name for q in cfg.instances if Path(q).parent.name != "identity"]
    k = "/".join(str(n) for n in sorted({rungs.count(r) for r in rungs}))
    base = f"{SMOKE}; {REGISTRATION}; stand-in operating point and g_fe; K = {k} per rung"
    if cfg.replay_s is not None:
        per = ", ".join(f"{r} {b}" for r, b in rung_blocks.items())
        base += f"\nscene blocks per rung (PI decision 5, not yet registered): {per}"
    over = f"{len(eps)} scene blocks" if cfg.replay_s is None else "each substrate's scene blocks"

    def pick(labels):
        return {n: {lbl: d[lbl] for lbl in labels} for n, d in info.items() if labels[0] in d}

    figure(figures.information, pick(conds), conds,
           f"{base}\nnested CV over {over} (episodes); no ego-motion correction\n"
           f"g_hat out-of-fold R² on e: {ghat} (g_hat = 0 where <= 0)",
           name="information_retained")  # fmt: skip
    if lit:
        figure(figures.information, pick(lit), lit,
               f"{base}\nthe {len(design[lit[0]][1])} blocks with the shifted render, nominal against it",
               name="information_lighting")  # fmt: skip
    if ego:
        figure(figures.information, ego, conds,
               f"{base}\nthe {len(design[f'ego/{conds[0]}'][1])} episodes with an ego-motion-only render "
               "as blocks", "I − I_ego (docs/04 1.9 item 7c)",
               name="ego_corrected")  # fmt: skip
    u_goal = labs[0]["y_free"] + g_used[: n_t[0]]
    pc = pred[: n_t[0]]
    figure(figures.prediction, labs[0]["t"], labs[0]["y"], u_goal, u_goal + pc, ep_by[0], pc,
           f"RO-lin readout of the connectome's DN pool, nominal, block {eps[0].name}, "
           f"I (all blocks) = {info['connectome'][conds[0]]:.3f}\n{base}", name="prediction")  # fmt: skip
    log_metrics(client, run_id, info, ego, ranks, timing, cal, r2_g, ceiling)
    stats = ("core_rate_hz", "vpn_rate_hz", "dn_rate_hz", "frac_above_100hz", "dn_share_above_1hz")
    core = {n: {k: float(np.mean([x[k][0] for x in r])) for k in stats} for n, r in recs.items()}
    results = {
        "blocks": [d.name for d in eps],
        "streams": {d.name: [k for k, *_ in r] for d, r in zip(eps, rows, strict=True)},
        "scored_sets": {lbl: {"key": k, "blocks": [eps[i].name for i in idx], "n_folds_blocks": len(set(bl))}
                        for lbl, (k, idx, bl) in design.items()},
        "frontend_cache": str(oc.CACHE_ROOT / m.map_id),
        "g_fe": cal,
        "teacher": teacher,
        "information_retained": info,
        "I_minus_I_ego": ego,
        **({"connectome_on_rung_blocks": {
            r: {"blocks": rung_blocks[r], "information_retained": v, "I_minus_I_ego": ego_by_rung.get(r)}
            for r, v in by_rung.items()}} if by_rung else {}),
        "rank_test_descriptive": ranks,
        "device_parity": parity,
        "core_nominal_mean_over_blocks": core,
        "replay": {"configured_s": cfg.replay_s, "blocks_per_role": n_blocks,
                   "replay_s_per_role": {n: float(sum(n_t[:b]) * states.FRAME_MS / 1000)
                                         for n, b in n_blocks.items()},
                   "rule": "distinct scene blocks in list order, the shortest prefix holding each rung's "
                   "replay; the connectome the most of any rung, paired with each rung on its blocks (PI "
                   "decision 5, not yet registered)"},
        "ledger": cost_ledger(cfg, rows, n_t, recs, build_s, timing),
        "stand_ins": stand_ins(cfg),
    }  # fmt: skip
    return results, label_dirs


if __name__ == "__main__":
    sys.exit(main())
