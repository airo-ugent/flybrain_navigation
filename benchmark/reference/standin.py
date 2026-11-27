"""Build the stand-in benchmark directory from the 16-room twin batch and the E3 pilot (docs/06 section 4.4).

    scripts/polite_run.sh -c 6 -m 48G -- uv run --frozen --extra frontend python -I \\
        -m benchmark.reference.standin

Simulated stand-in data, not the benchmark: twin episodes take the place of the phase 1 recordings (they
hold walking people, which phase 1 excludes). Per scene block (one nominal episode) five streams: nominal,
T4.1 (front camera lost in the sampler), the shifted-lighting render (T4.7), and the clutter-free
(ego-motion-only) re-render under nominal and T4.1. All share the nominal episode's labels, pose and twist;
range sectors come from each render's own scans, columns from the pilot's front-end cache, labels from its
stored teacher labels; every STRIDE-th frame is kept. The null scores shipped are the scorer's statistics
of the pilot's DN-pool states (connectome and two instances each of N5, N1 and N3c, K = 2: descriptive).
Output: data/derived/benchmark_standin/<hash>/ with a manifest of source hashes and the run card; MLflow
experiment C3-benchmark.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import yaml

from benchmark import loaders, scorer
from benchmark.schema import N_SECTORS
from benchmark.splits import make_split
from flybrain.config import canonical_json
from flybrain.connectome.sources import sha256_file
from flybrain.openloop.blocks import partner
from flybrain.openloop.conditions import root_for
from flybrain.provenance.run_card import REPO_ROOT, log, mlflow_run, plain_run_card
from flybrain.readout.goal import fit_g_hat
from flybrain.readout.ridge import r2
from flybrain.teacher import run_labels

DERIVED = REPO_ROOT / "data" / "derived"
PILOT = DERIVED / "openloop_pilot" / "5a875502d72c72ad"  # sprint 8, GPU engine step, 16 blocks
OUT = DERIVED / "benchmark_standin"
EXPERIMENT = "C3-benchmark"
STRIDE = 5  # 10 Hz of the twin's 50 Hz [stand-in: DINOv2 on CPU sets it]
SPLIT = {"name": "main", "seed": 0, "n_pilot": 4, "held_out_zone": None, "seen": ["T4.S"],
         "held_out": ["T4.1", "T4.2", "T4.3", "T4.7", "T4.8"]}  # fmt: skip
STAND_INS = [
    "simulated stand-in data: twin batch 20261009T083448Z (16 rooms x 30 s, walking people) for phase 1",
    "Poisson background 2 Hz at gain 0.06875 mV, band 0.5 to 5 Hz", "g_fe target 30 Hz", "ties_fixed",
    "no synapse threshold", "histamine excitatory", "s = 1", "units off",
    "N3c as the type-level rung (change share 0.82)", "teacher at 1,024 samples with the 0.9 bar",
    "g_hat zeroed where its out-of-fold R² <= 0", "HM-c coupling-preserving saturation",
    "all-visible body masks", "zero arm pose", "placeholder field set", "walking speeds 0.8 to 1.5 m/s",
    "64 samples per pixel at 16 environments per batch", "GPU engine step with rate-level parity",
    "label lag 0", f"every {STRIDE}th frame (10 Hz)", "one zone, no held-out zone (no T4.8)",
    "4 pilot blocks drawn with seed 0", "null scores K = 2 per rung (descriptive)",
]  # fmt: skip


def cache_dir(episode: Path, map_id: str, condition: str) -> Path:
    """The pilot's front-end cache of an episode under one condition."""
    return root_for(episode) / map_id / episode.name / condition


def cached(path: Path, name: str) -> np.ndarray:
    """One array of a cache directory, its hash checked against the cache manifest."""
    pinned = yaml.safe_load((path / "manifest.yaml").read_text())["files"][f"{name}.npy"]
    if sha256_file(path / f"{name}.npy") != pinned:
        raise ValueError(f"{path / name}.npy: SHA-256 differs from the cache manifest")
    return np.load(path / f"{name}.npy")


def range_sectors(z: dict) -> np.ndarray:
    """(T, 8) nearest scan return per 45 deg sector centred on phi = 0, 45, ... deg (base_link; inf: none)."""
    d = np.stack([np.cos(z["lidar_azimuth"]), np.sin(z["lidar_azimuth"])], -1)
    p = z["lidar_origin"][None, :, None] + z["scan"][..., None] * d[None]
    r, phi = np.hypot(p[..., 0], p[..., 1]), np.arctan2(p[..., 1], p[..., 0])
    sector = np.floor((phi + np.pi / N_SECTORS) / (2 * np.pi / N_SECTORS)).astype(int) % N_SECTORS
    r = np.where(np.isfinite(r), r, np.inf)
    return np.stack([np.where(sector == k, r, np.inf).min((1, 2)) for k in range(N_SECTORS)], 1)


def streams(d: Path) -> dict:
    with np.load(d / "streams.npz") as f:
        return {k: f[k] for k in f.files}


def plan(cfg: dict) -> list[list[dict]]:
    """Per block (nominal episode) its streams as Stream fields plus the episode dir and cache condition."""
    eps = [REPO_ROOT / p for p in cfg["episodes"]]
    zs = [streams(d) for d in eps]
    rows = [[] for _ in eps]

    def add(i, d, cond, lost, free):
        rows[i].append({"id": f"{d.name}.{cond}", "recording": d.name, "block": eps[i].name, "zone": "twin",
                        "condition": cond, "lost_cameras": [lost] if lost else [], "clutter_free": free,
                        "step_s": 0.02 * STRIDE, "dir": d})  # fmt: skip

    for i, d in enumerate(eps):
        for cond, lost in cfg["conditions"].items():
            add(i, d, cond, lost, False)
    for d in (REPO_ROOT / p for p in cfg["shifted"]):
        z = streams(d)
        add(partner(z, zs), d, str(z["condition"]), None, False)
    for d in (REPO_ROOT / p for p in cfg["ego"]):
        for cond, lost in cfg["conditions"].items():
            add(partner(streams(d), zs), d, cond, lost, True)
    return rows


def labels(blocks: list[str]) -> tuple[list[dict], dict]:
    """Seed-0 teacher labels per block at the stride, with g_hat cross-fitted over the blocks under the
    rule (zero where its out-of-fold R² on e is <= 0); returns them and the label summary."""
    dirs = yaml.safe_load((PILOT / "manifest.yaml").read_text())["labels"]
    labs = [run_labels.read(DERIVED / "teacher_labels" / dirs[b][0]) for b in blocks]
    labs = [{k: v[::STRIDE] for k, v in lb.items()} for lb in labs]
    e, f_c = (np.concatenate([lb[k] for lb in labs]) for k in ("e", "f_c"))
    ids = np.repeat(np.arange(len(labs)), [len(lb["e"]) for lb in labs])
    g_oof, _ = fit_g_hat(f_c, e, ids)
    r2_g = r2(e, g_oof)
    g = np.split(np.where(r2_g > 0, g_oof, 0.0), np.cumsum([len(lb["e"]) for lb in labs])[:-1])
    for lb, gi in zip(labs, g, strict=True):
        lb |= {"g_hat": gi, "e_perp": lb["e"] - gi}
    return labs, {"label_dirs": {b: dirs[b][0] for b in blocks}, "g_hat_oof_r2": r2_g.tolist(),
                  "g_hat_used": (r2_g > 0).tolist()}  # fmt: skip


def null_scores(root: Path, rows: list[list[dict]], index: list, split) -> dict:
    """The scorer's statistics of every pilot instance's DN-pool states."""
    keys = yaml.safe_load((PILOT / "results.yaml").read_text())["streams"]
    targets = {s.id: loaders.arrays(root, s)["e_perp"] for s in index if s.block in split.main}
    scored = [s for s in index if s.id in targets]
    out = {}
    for inst in sorted(p.name for p in (PILOT / "states").iterdir()):
        feats = {}
        for r in rows:
            block = r[0]["block"]
            with np.load(PILOT / "states" / inst / f"{block}.npz") as f:
                x = f["features"]
            for s in r:
                key = ("ego/" if s["clutter_free"] else "") + s["condition"]
                feats[s["id"]] = x[keys[block].index(key)][::STRIDE]
        info = scorer.information(scored, split, feats, targets)
        out[inst] = {"rung": inst.split("-")[0], "scores": scorer.statistics(info, split)}
        log(f"{inst}: {out[inst]['scores']}")
    return out


def main() -> int:
    card_pilot = yaml.safe_load((PILOT / "run_card.yaml").read_text())
    cfg = card_pilot["config"]
    map_id = Path(cfg["input_map"]).name
    rows = plan(cfg)
    blocks = [r[0]["block"] for r in rows]
    config = {"run_id": "c3-benchmark-standin", "paper": "A", "experiment": "E4", "pilot": PILOT.name,
              "stride": STRIDE, "split": SPLIT, "stand_ins": STAND_INS}  # fmt: skip
    sources = {
        "pilot": {"dir": PILOT.name, "config_hash": card_pilot["provenance"]["config_hash"],
                  "git_sha": card_pilot["provenance"]["git_sha"]},
        "episodes": {s["dir"].name: yaml.safe_load((s["dir"] / "manifest.yaml").read_text())["files"]
                     for r in rows for s in r},
        "columns": {s["id"]: yaml.safe_load((cache_dir(s["dir"], map_id, s["condition"]) / "manifest.yaml")
                                            .read_text())["files"]["columns.npy"] for r in rows for s in r},
    }  # fmt: skip
    h = hashlib.sha256(canonical_json({"config": config, "sources": sources}).encode()).hexdigest()[:16]
    card = plain_run_card(config, engine="numpy", task="T1")
    final = OUT / h
    if final.exists():
        raise SystemExit(f"{final} exists; not rewritten")
    root = OUT / f"{h}.partial-{card.created_utc.replace(':', '')}"  # renamed to <hash> when complete
    client, run_id = mlflow_run(EXPERIMENT, f"standin-{h}", {**card.tags(), "stand_in": "true"})
    try:
        labs, label_doc = labels(blocks)
        index = []
        for r, lb in zip(rows, labs, strict=True):
            nom = streams(r[0]["dir"])  # pose, twist and labels of the block's nominal episode
            for s in r:
                d = s.pop("dir")
                z = streams(d)
                idx = np.arange(0, len(nom["t"]), STRIDE)
                cols = cached(cache_dir(d, map_id, s["condition"]), "columns")[idx]
                arrays = {"t": nom["t"][idx], "frame_idx": idx, "columns": cols,
                          "range_sectors": range_sectors(z)[idx].astype(np.float32),
                          "odom_pose": nom["odom_pose"][idx], "twist": nom["twist_fk"][idx],
                          **{k: lb[k] for k in ("y", "y_free", "e", "g_hat", "e_perp", "f_c")}}  # fmt: skip
                index.append(loaders.write_stream(root, arrays, **s))
                rec = root / "recordings" / d.name
                if not rec.exists():
                    rec.parent.mkdir(parents=True, exist_ok=True)
                    rec.symlink_to(d.resolve())
            log(f"block {r[0]['block']}: {len(r)} streams")
        doc = {"benchmark": "C3 stand-in", "stand_ins": STAND_INS}
        loaders.write_yaml(root / "index.yaml", doc | {"streams": [s.model_dump(mode="json") for s in index]})
        split = make_split(**{**SPLIT, "zones": {b: "twin" for b in blocks}})
        loaders.write_yaml(root / "splits" / "main.yaml", split.model_dump(mode="json"))
        loaders.load_split(root, "main", index)
        nulls = null_scores(root, rows, index, split)
        loaders.write_yaml(root / "nulls.yaml", {"split": "main", "source": f"openloop_pilot/{PILOT.name}",
                                                 "stand_in": True, "instances": nulls})  # fmt: skip
        card.write(root / "run_card.yaml")
        outputs = {str(p.relative_to(root)): sha256_file(p) for p in sorted(root.rglob("*"))
                   if p.is_file() and "recordings" not in p.parts}  # fmt: skip
        manifest = {"config": config, "sources": sources, "labels": label_doc,
                    "git": {"git_sha": card.provenance.git_sha, "git_dirty": card.provenance.git_dirty},
                    "outputs": outputs}  # fmt: skip
        loaders.write_yaml(root / "manifest.yaml", manifest)
        for f in ("manifest.yaml", "run_card.yaml", "nulls.yaml", "splits/main.yaml"):
            client.log_artifact(run_id, str(root / f))
        for inst, v in nulls.items():
            for k, x in v["scores"].items():
                client.log_metric(run_id, f"{k.replace('/', '.')}.{inst}", float(x))
    except BaseException:
        client.set_terminated(run_id, status="FAILED")
        raise
    root.rename(final)
    client.set_terminated(run_id, status="FINISHED")
    log(f"done: {final}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
