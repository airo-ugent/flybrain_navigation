"""Reference results on simulated stand-in data: N6 and the DINOv2 baseline scored on the stand-in benchmark
and ranked against its shipped null scores (docs/06 section 4.4; docs/04 sections 1.6 and E4).

    scripts/polite_run.sh -c 6 -m 48G -t c3-reference -- uv run --frozen --extra frontend python -I \\
        -m benchmark.reference.run data/derived/benchmark_standin/<hash>

N6: every VPN current of the pilot's front-end cache (held as the core sees them), filtered with tau_r and
projected to N_DN by the seeded N6 matrix (flybrain/ladder/n6.py), at the stream's frames. DINOv2
(baselines/dinov2_features): the sampler frames of each camera through the frozen ViT-S/14 once per
recording, sampled with each stream's W (the lost camera's W under T4.1) and projected to N_DN; features
are kept per stream under the output directory and reused. Only main-part streams are featurised. Output:
data/derived/benchmark_reference/<hash>/ (results.yaml, run card, manifest), a copy of the results in
benchmark/reference/results.yaml, the scores per substrate (pilot instances and the references) under
data/figures/C3_benchmark/, MLflow experiment C3-benchmark.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import scipy.signal
import yaml

from baselines.common import N_DN
from baselines.dinov2_features import pixel_features, project, vit
from baselines.dinov2_features.vit import DIM
from benchmark import loaders, scorer
from benchmark.reference import standin
from flybrain.config import canonical_json
from flybrain.connectome.sources import sha256_file
from flybrain.interfaces import input_map as im
from flybrain.ladder.n6 import projection
from flybrain.openloop import figures
from flybrain.openloop.states import FRAME_MS, held
from flybrain.provenance.run_card import REPO_ROOT, log, mlflow_run, plain_run_card
from flybrain.readout.features import TAU_R
from flybrain.viz.figures import log_figures, save_themed

OUT = REPO_ROOT / "data" / "derived" / "benchmark_reference"
FIGURES = "C3_benchmark"
CHUNK = 25  # frames per backbone call (1.4 GB of pixel features per camera)
NOTE = "reference results on simulated stand-in data"
SHOWN = ("I/nominal", "I/T4.1", "I/T4.7-dim-warm", "I-I_ego/nominal", "I-I_ego/T4.1")


def n6(cache: Path, idx: np.ndarray, proj: np.ndarray) -> np.ndarray:
    """N6 features at frames ``idx``: held currents filtered with tau_r (unit gain, one step per frame)."""
    cur = held(standin.cached(cache, "currents"), standin.cached(cache, "grey_current"))
    a = np.exp(-FRAME_MS / 1000 / TAU_R)
    return scipy.signal.lfilter([1 - a], [1, -a], cur.astype(np.float64), axis=0)[idx] @ proj


def dino(model, samplers: list, frames: np.ndarray) -> list[np.ndarray]:
    """baselines.dinov2_features.column_features for several samplers on one backbone pass per camera."""
    n, s0 = len(frames), samplers[0]
    out = [np.zeros((n, s0.n_eyes * s0.n_columns, DIM), np.float32) for _ in samplers]
    for j, k in enumerate(s0.cam_ids):
        use = [(s, o) for s, o in zip(samplers, out, strict=True) if s.W[k].nnz]
        if not use:
            continue
        for c in range(0, n, CHUNK):
            x = frames[c : c + CHUNK, j].transpose(0, 3, 1, 2).astype(np.float32) / 255.0
            f = pixel_features(model, x).reshape(len(x), DIM, -1)
            for s, o in use:
                o[c : c + CHUNK] += np.stack([s.W[k] @ fi.T for fi in f])
    for s, o in zip(samplers, out, strict=True):
        o[:, ~s.covered.ravel()] = 0.0
    return out


def dino_features(root: Path, streams: list, m, out: Path) -> dict[str, np.ndarray]:
    """Projected DINOv2 features per stream, one backbone pass per recording; saved and reused."""
    model, feats = vit.load().eval(), {}
    for rec in sorted({s.recording for s in streams}):
        group = [s for s in streams if s.recording == rec]
        paths = {s.id: out / "dinov2" / f"{s.id}.npy" for s in group}
        todo = [s for s in group if not paths[s.id].exists()]
        if todo:
            idx = loaders.arrays(root, todo[0])["frame_idx"]
            fr = loaders.frames(root, todo[0], idx)
            cols = dino(model, [m.sampler(s.lost_cameras[0] if s.lost_cameras else None) for s in todo], fr)
            for s, c in zip(todo, cols, strict=True):
                paths[s.id].parent.mkdir(parents=True, exist_ok=True)
                np.save(paths[s.id], project(c).astype(np.float32), allow_pickle=False)
            log(f"DINOv2 {rec}: {[s.condition for s in todo]}")
        feats |= {i: np.load(p) for i, p in paths.items()}
    return feats


def main(argv: list[str] | None = None) -> int:
    root = REPO_ROOT / (argv or sys.argv[1:])[0]
    bench = yaml.safe_load((root / "manifest.yaml").read_text())
    pilot = yaml.safe_load((standin.PILOT / "run_card.yaml").read_text())["config"]
    m = im.load(REPO_ROOT / pilot["input_map"], expect_anatomy=pilot["input_map_anatomy"],
                expect_calibration=pilot["input_map_calibration"])  # fmt: skip
    streams = loaders.load_index(root)
    split = loaders.load_split(root, "main", streams)
    streams = [s for s in streams if s.block in split.main]
    config = {"run_id": "c3-benchmark-reference", "paper": "A", "experiment": "E4", "benchmark": root.name,
              "substrates": ["N6", "DINOv2"], "split": "main"}  # fmt: skip
    sources = {"benchmark_manifest": sha256_file(root / "manifest.yaml"), "input_map": m.hashes(),
               "dinov2_manifest": sha256_file(vit.MANIFEST)}  # fmt: skip
    h = hashlib.sha256(canonical_json({"config": config, "sources": sources}).encode()).hexdigest()[:16]
    out = OUT / h
    if (out / "results.yaml").exists():
        raise SystemExit(f"{out} is complete; not rewritten")
    out.mkdir(parents=True, exist_ok=True)  # DINOv2 features of an interrupted run are reused
    card = plain_run_card(config, engine="numpy", task="T1")
    card.write(out / "run_card.yaml")
    client, run_id = mlflow_run(standin.EXPERIMENT, f"reference-{h}", {**card.tags(), "stand_in": "true"})
    try:
        res = {}
        recs = {s.recording: (root / "recordings" / s.recording).resolve() for s in streams}
        idx = {s.id: loaders.arrays(root, s)["frame_idx"] for s in streams}
        caches = {s.id: standin.cache_dir(recs[s.recording], m.map_id, s.condition) for s in streams}
        n_vpn = np.load(caches[streams[0].id] / "grey_current.npy").shape[-1]
        proj = projection(n_vpn, N_DN)
        feats = {s.id: n6(caches[s.id], idx[s.id], proj) for s in streams}
        res["N6"] = scorer.score(root, "main", feats)
        log(f"N6: {res['N6']['statistics']}")
        res["DINOv2"] = scorer.score(root, "main", dino_features(root, streams, m, out))
        log(f"DINOv2: {res['DINOv2']['statistics']}")
        nulls = loaders.load_nulls(root)
        results = {"status": NOTE, "benchmark": root.name, "stand_ins": bench["config"]["stand_ins"],
                   "substrates": res, "nulls": nulls}  # fmt: skip
        loaders.write_yaml(out / "results.yaml", results)
        loaders.write_yaml(Path(__file__).with_name("results.yaml"), results)
        outputs = {str(p.relative_to(out)): sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file()}
        git = {"git_sha": card.provenance.git_sha, "git_dirty": card.provenance.git_dirty}
        loaders.write_yaml(
            out / "manifest.yaml", {"config": config, "sources": sources, "outputs": outputs, "git": git}
        )
        note = (
            f"{len(split.main)} main blocks of the 16-room twin batch, every {standin.STRIDE}th frame; K = 2"
        )
        scores = {n: v["scores"] for n, v in nulls.items()} | {n: d["statistics"] for n, d in res.items()}
        paths = save_themed(
            figures.information, {n: {k: v[k] for k in SHOWN} for n, v in scores.items()}, list(SHOWN), note,
            "information retained (unclipped R² on e⊥, mean of v_x and ω)", f"C3 benchmark scorer: {NOTE}",
            "statistic", experiment=FIGURES, run=f"reference-{h}", name="scores",
        )  # fmt: skip
        log_figures(paths, run_id, client=client)
        for f in ("results.yaml", "manifest.yaml", "run_card.yaml"):
            client.log_artifact(run_id, str(out / f))
        for name, d in res.items():
            for k, v in d["statistics"].items():
                client.log_metric(run_id, f"{name}.{k.replace('/', '.')}", float(v))
            for k, v in d["rank"].items():
                client.log_metric(run_id, f"rank_p.{name}.{k.replace('/', '.')}", v["p"])
    except BaseException:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id, status="FINISHED")
    log(f"done: {out / 'results.yaml'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
