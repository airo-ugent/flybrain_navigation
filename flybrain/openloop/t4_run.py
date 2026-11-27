"""Build the T4 conditions of a twin batch in the front-end cache and record the table (docs/04 1.7).

    export PATH=$HOME/.local/bin:$PATH
    scripts/polite_run.sh -c 6 -m 48G -t t4-cache -- uv run --frozen --extra frontend python -I \\
        -m flybrain.openloop.t4_run --config experiments/E3_openloop/conditions.yaml

Every set's episodes must pair with the first set's by their seeds (flybrain/openloop/blocks.py).
Per stream: the cache directory (flybrain/openloop/conditions.py), covered columns and the relative change of
the VPN currents against the nominal stream of the same render (same seeds, ego or not). Read-time
conditions (latency, scan loss, lidar off) are applied to every episode of the first set and summarised.
Figures, one per condition class with the nominal beside the degraded: camera loss, column conditions,
latency, range, lighting and textures. Outputs data/derived/t4_conditions/<hash>/ (table, streams, results,
manifest with source hashes and the run card's git state), data/figures/E3_pilot/<run>/, MLflow E3-pilot
and, for the render conditions, WP2-twin.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import time
from pathlib import Path

import numpy as np
import yaml

from flybrain.config import RunConfig, canonical_json
from flybrain.connectome.sources import sha256_file
from flybrain.interfaces import degradations as dg
from flybrain.interfaces import injection as inj
from flybrain.interfaces import input_map as im
from flybrain.openloop import cache, figures
from flybrain.openloop import conditions as oc
from flybrain.openloop.blocks import partner, seeds
from flybrain.provenance.run_card import REPO_ROOT, build_run_card, log, mlflow_run
from flybrain.viz.figures import log_figures, save_themed

DERIVED = REPO_ROOT / "data" / "derived" / "t4_conditions"
STAND_INS = [
    "every T4 parameter (frame-loss rate 0.1 Hz, flicker 5% at a 0 to 1 Hz beat, latency bounds, the T4.7 "
    "and T4.8 render ranges)", "all-visible body masks", "zero arm pose", "placeholder field set",
    "walking speeds 0.8 to 1.5 m/s", "64 samples per pixel at 16 environments per batch",
    "luminance Rec. 709 on sRGB-decoded frames", "s = 1",
]  # fmt: skip
CLASSES = {
    "camera_loss": ["T4.S-lost-C02", "T4.S-lost-C03", "T4.S-lost-C04", "T4.1", "T4.2", "T4.3", "T4.4"],
    "columns": ["T4.S-frames", "T4.S-flicker"],
    "currents": ["T4.S-latency"],
    "range": ["T4.S-scans", "T4.5", "T4.6"],
    "lighting": ["T4.7-dim-warm", "T4.7-bright-cool"],
    "textures": ["T4.8-heldout-textures"],
}


class T4Config(RunConfig):
    """experiments/E3_openloop/conditions.yaml."""

    input_map: str
    input_map_anatomy: str
    input_map_calibration: str
    sets: dict[str, list[str]]  # batch directory -> conditions cached on each of its episodes
    read_time: list[str]
    figure_episode: int
    figure_step: int


def episodes(batch: Path) -> list[Path]:
    return sorted(d for d in batch.iterdir() if (d / "streams.npz").is_file())


def key(d: Path, z: dict) -> tuple:
    """Streams compared with each other: same seeds, same render kind (scene or ego-motion only)."""
    return *seeds(z), "-ego" in d.name


def horizon_uncovered_deg(dirs: np.ndarray, valid: np.ndarray, covered: np.ndarray) -> float:
    """Degrees of horizon azimuth, probed every 0.5 deg, whose nearest column (either eye, within 5 deg) is
    grey."""
    step = 0.5
    az = np.radians(np.arange(-180.0, 180.0, step))
    probes = np.stack([np.cos(az), np.sin(az), np.zeros_like(az)], axis=1)
    d, cov = dirs[valid], covered[valid]
    cos = probes @ d.T
    near = cos.argmax(axis=1)
    ok = cov[near] & (cos.max(axis=1) >= np.cos(np.radians(5.0)))
    return float((~ok).sum() * step)


def rel_change(x: np.ndarray, ref: np.ndarray, grey: np.ndarray) -> float:
    """||x - ref|| / ||ref - grey|| over frames and VPNs."""
    x, ref = np.asarray(x, np.float64), np.asarray(ref, np.float64)
    return float(np.linalg.norm(x - ref) / np.linalg.norm(ref - grey))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "experiments/E3_openloop/conditions.yaml")
    args = ap.parse_args(argv)
    cfg = T4Config.from_yaml(args.config)
    m = im.load(REPO_ROOT / cfg.input_map, cfg.input_map_anatomy, cfg.input_map_calibration)
    sets = {b: episodes(REPO_ROOT / b) for b in cfg.sets}
    zs = {d: oc.streams(d) for eps in sets.values() for d in eps}
    nominal = [zs[d] for d in next(iter(sets.values()))]
    pairs = {d.name: partner(z, nominal) for d, z in zs.items()}  # raises on a broken pairing
    sources = {
        "episodes": {d.name: cache.episode_files(d) for d in zs},
        "input_map": {"path": cfg.input_map, **m.hashes()},
        "registry": dg.table(),
        # W outside the frozen map (docs/05 1.4): recorded here until the map carries them
        "lost_camera_W_sha256": {
            d.id: dg.lost_sampler(m, d.lost).sha256() for d in dg.REGISTRY.values() if d.lost
        },
    }
    card = build_run_card(cfg)
    git = {"git_sha": card.provenance.git_sha, "git_dirty": card.provenance.git_dirty}
    h = hashlib.sha256(canonical_json({"config": cfg.model_dump(mode="json"), "sources": sources}).encode())
    h = h.hexdigest()[:16]
    run, out = f"{cfg.run_id}-{h}", DERIVED / h
    out.mkdir(parents=True, exist_ok=True)
    card.write(out / "run_card.yaml")
    w_tags = {f"W_sha256.{k}": v for k, v in sources["lost_camera_W_sha256"].items()}
    client, run_id = mlflow_run("E3-pilot", run, {**card.tags(), "smoke": "true", **w_tags})
    log(f"run {run}: {out}; MLflow E3-pilot {run_id}")
    try:
        results = record(cfg, m, sets, zs, pairs, git, out, run, client, run_id)
    except BaseException:
        client.set_terminated(run_id, status="FAILED")
        raise
    manifest = {"config": str(args.config), "config_hash": card.provenance.config_hash, "git": git,
                "sources": sources, "stand_ins": STAND_INS}  # fmt: skip
    (out / "results.yaml").write_text(yaml.safe_dump(results, sort_keys=False), encoding="utf-8")
    files = sorted(p for p in out.iterdir() if p.name != "manifest.yaml")
    manifest["outputs"] = {p.name: sha256_file(p) for p in files}
    (out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    for f in (*files, out / "manifest.yaml", args.config):
        client.log_artifact(run_id, str(f))
    client.set_terminated(run_id, status="FINISHED")
    log(f"done: {out}")
    return 0


def record(cfg: T4Config, m, sets, zs, pairs, git, out: Path, run: str, client, run_id: str) -> dict:
    """Caches, per-stream and read-time summaries, the table and the figures; returns the results."""
    from flybrain.frontend.flyvis_wrapper.model import FlyvisFrontEnd

    t0 = time.perf_counter()
    fe = FlyvisFrontEnd.load()
    op = im.VpnCurrentOperator.from_map(m, fe.cell_types)
    paths = {}
    for b, conds in cfg.sets.items():
        for d in sets[b]:
            for c in conds:
                paths[d, c] = oc.build(d, m, fe, op, c, git, cfg.seed)
            log(f"cache {d.name}: {conds}")
    build_s = time.perf_counter() - t0

    @functools.cache
    def cur(p: Path) -> tuple[np.ndarray, np.ndarray]:
        a, _ = cache.read(p, mmap=True)
        return a["currents"], a["grey_current"]

    refs = {key(d, zs[d]): p for (d, c), p in paths.items() if c == str(zs[d]["condition"]) == "nominal"}
    covered = {c: dg.lost_sampler(m, dg.REGISTRY[c].lost).covered for c in dg.REGISTRY}
    rows = []
    for (d, c), p in paths.items():
        ref = refs.get(key(d, zs[d]))
        x, grey = cur(p)
        rows.append({
            "episode": d.name, "condition": c, "stream": p.name, "paired_with": int(pairs[d.name]),
            "cache": str(p.relative_to(oc.CACHE_ROOT)), "manifest_sha256": sha256_file(p / "manifest.yaml"),
            "covered_columns": covered[oc.stream_of(c, zs[d])].sum(1).tolist(),
            "current_change": None if ref in (None, p) else rel_change(x, cur(ref)[0], grey),
        })  # fmt: skip
    (out / "streams.yaml").write_text(yaml.safe_dump(rows, sort_keys=False), encoding="utf-8")

    first = sets[next(iter(sets))]
    reads = []
    for c in cfg.read_time:
        for d in first:
            z, ref = zs[d], refs[key(d, zs[d])]
            row = {"episode": d.name, "condition": c, "stream": oc.stream_of(c, z)}
            if dg.REGISTRY[c].currents:
                x0, grey = cur(ref)
                row["current_change"] = rel_change(oc.currents(ref, c, z, cfg.seed), x0, grey)
            if dg.REGISTRY[c].scans:
                sc = oc.scans(c, z, cfg.seed)
                row["finite_returns"] = float(np.isfinite(sc).mean())
                row["steps_changed"] = float((sc != z["scan"]).any(axis=(1, 2)).mean())
            reads.append(row)
    (out / "read_time.yaml").write_text(yaml.safe_dump(reads, sort_keys=False), encoding="utf-8")

    dirs = m.directions()
    wedge = {c: horizon_uncovered_deg(dirs.dirs, dirs.valid, covered[c])
             for c in ["nominal", *CLASSES["camera_loss"]]}  # fmt: skip
    table = []
    for r in dg.table():
        cached = [x for x in rows if x["condition"] == r["id"]]
        read = [x for x in reads if x["condition"] == r["id"]]
        changes = [x["current_change"] for x in cached + read if x.get("current_change") is not None]
        table.append({**r, "where": "cache" if cached else "read time" if read else "none",
                      "streams": len(cached + read), "covered_columns": covered[r["id"]].sum(1).tolist(),
                      "horizon_uncovered_deg": wedge.get(r["id"]),
                      "current_change_median": float(np.median(changes)) if changes else None})  # fmt: skip
    (out / "table.yaml").write_text(yaml.safe_dump(table, sort_keys=False), encoding="utf-8")

    figs = draw(cfg, m, sets, zs, paths, covered, run)
    log_figures(figs["all"], run_id, client=client)
    client.log_metric(run_id, "streams", len(rows))
    client.log_metric(run_id, "cache_wall_s", build_s)
    for r in table:
        for k in ("current_change_median", "horizon_uncovered_deg"):
            if r[k] is not None:
                client.log_metric(run_id, f"{r['id']}.{k}", r[k])
    twin_client, twin_id = mlflow_run("WP2-twin", f"t4-renders-{run}", {"e3_run": run, "smoke": "true"})
    log_figures(figs["render"], twin_id, client=twin_client)
    twin_client.log_artifact(twin_id, str(out / "table.yaml"))
    twin_client.set_terminated(twin_id, status="FINISHED")
    return {"run": run, "mlflow": {"E3-pilot": run_id, "WP2-twin": twin_id}, "streams": len(rows),
            "read_time_rows": len(reads), "cache_wall_s": build_s, "horizon_uncovered_deg": wedge,
            "status": "conditions built on the pilot batch; no result", "stand_ins": STAND_INS}  # fmt: skip


def draw(cfg: T4Config, m, sets, zs, paths, covered, run: str) -> dict:
    """One figure per condition class, nominal beside degraded, on the figure episode of the first set."""
    d0 = sets[next(iter(sets))][cfg.figure_episode]
    z0, k = zs[d0], cfg.figure_step
    t = z0["t"] - z0["t"][0]
    note = f"{d0.name}, nominal beside degraded; every T4 parameter is a stand-in"

    def arrays(c: str) -> dict:
        return cache.read(paths[d0, c], mmap=True)[0]

    def save(builder, *a, name: str) -> list:
        return save_themed(builder, *a, note, experiment="E3_pilot", run=run, name=name)

    dirs = m.directions().dirs
    az = np.degrees(np.arctan2(dirs[..., 1], dirs[..., 0]))
    el = np.degrees(np.arcsin(np.clip(dirs[..., 2], -1, 1)))
    loss = ["nominal", *CLASSES["camera_loss"]]
    panels = [(c, np.asarray(arrays(c)["columns"][k], float), covered[c]) for c in loss]
    out = save(figures.column_maps, az, el, panels, name="camera_loss")

    nom = np.asarray(arrays("nominal")["columns"], float)
    cov = covered["nominal"]
    eye, col = np.unravel_index(np.where(cov, nom.std(0), -1).argmax(), cov.shape)
    lost = inj.frame_loss(oc.episode_rng("T4.S-frames", cfg.seed, z0), len(t), float(t[1]))
    rows = []
    for c in CLASSES["columns"]:
        x = np.asarray(arrays(c)["columns"], float)
        rows.append((f"{c}: eye {'RL'[eye]} column {col} (most varying)", "adapted luminance",
                     [("nominal", nom[:, eye, col]), (c, x[:, eye, col])],
                     lost if c == "T4.S-frames" else None))  # fmt: skip
    out += save(figures.traces, t, rows, name="column_conditions")

    ref = paths[d0, "nominal"]
    x0 = np.asarray(arrays("nominal")["currents"], float)
    j = int(x0.std(0).argmax())
    lat = oc.currents(ref, "T4.S-latency", z0, cfg.seed)
    w = t < 3.0
    out += save(figures.traces, t[w], [("T4.S-latency: the most varying VPN current", "I_k / g_fe",
                [("nominal", x0[w, j]), ("T4.S-latency", np.asarray(lat, float)[w, j])], None)],
                name="latency")  # fmt: skip

    def nearest(sc):
        return np.where(np.isfinite(sc), sc, np.nan).reshape(len(sc), -1).min(axis=1)

    held = oc.scans("T4.S-scans", z0, cfg.seed)
    off = oc.scans("T4.5", z0, cfg.seed)
    rows = [("T4.S-scans: nearest return in the scan plane", "m",
             [("nominal", nearest(z0["scan"])), ("T4.S-scans", nearest(held))],
             (held != z0["scan"]).any(axis=(1, 2))),
            ("T4.5 and T4.6: finite returns per step (both scanners)", "returns",
             [("nominal", np.isfinite(z0["scan"]).reshape(len(t), -1).sum(1)),
              ("T4.5, T4.6", np.isfinite(off).reshape(len(t), -1).sum(1))], None)]  # fmt: skip
    out += save(figures.traces, t, rows, name="range")

    render = []
    for name, cam in (("lighting", "C01"), ("textures", "C03")):
        conds = CLASSES[name]
        panels = [("nominal", image(d0, cam, k))]
        for c in conds:
            ds = [d for d in zs if str(zs[d]["condition"]) == c and key(d, zs[d]) == key(d0, z0)]
            panels += [(c, image(ds[0], cam, k))] if ds else []
        render += save(figures.frames, [(f"{c} {cam}, mean {im_.mean():.0f}", im_) for c, im_ in panels],
                       name=name)  # fmt: skip
    return {"all": out + render, "render": render}


def image(d: Path, cam: str, k: int) -> np.ndarray:
    with np.load(d / f"cam_{cam}.npz", allow_pickle=False) as z:
        return z["images"][k]


if __name__ == "__main__":
    raise SystemExit(main())
