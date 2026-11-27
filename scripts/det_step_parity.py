"""Deterministic GPU step parity and timing (PI decision 3, docs/decisions/wp1-deterministic-step.md).

The connectome on two pilot blocks through the pilot's own engine path (scripts/run_openloop_pilot.py run,
cfg.step), at batch 1 and batch 4, twice each with the deterministic step; the compiled step at the same
shapes, twice each, for the spread and the time; the CPU step at batch 1 for rate parity. Read-only on its
inputs; writes results.yaml and a manifest that hashes the inputs. A smoke under PI decision 3 of
2026-10-12, not yet the OSF registration.

    scripts/polite_run.sh -c 6 -m 48G -g 0 -t det-step-parity -- \
        uv run --frozen --extra frontend python -I scripts/det_step_parity.py

Outputs: data/derived/det_step_parity/<key>/ (results.yaml, manifest.yaml); the key hashes the arms, the
blocks, g_fe and the input files (pilot config, input map, instance manifest, episode manifests). An existing
output directory is refused, never overwritten.

--adopt RESULTS stores a results.yaml written earlier by this same code (the sprint 23 run of 2026-10-12,
11:05 to 11:13, made from the session scratchpad) under its key with the manifest, without a rerun; the
manifest records that it was adopted and from which git state the run came.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from flybrain.config import canonical_json  # noqa: E402
from flybrain.connectome.sources import sha256_file  # noqa: E402
from flybrain.provenance.run_card import log  # noqa: E402

CONFIG = REPO / "experiments/E3_openloop/blocks.yaml"
INSTANCE = "data/derived/ladder/identity/abdbef8fd7035e0b"  # the connectome
G_FE = 0.05  # the three pilots' calibrated g_fe (wp1-gpu-step-spread.md)
STATUS = "smoke under PI decision 3 of 2026-10-12, not yet the OSF registration"

BLOCKS = [0, 1]
SHAPES = {"b1": ["nominal"], "b4": ["nominal", "T4.1", "ego/nominal", "ego/T4.1"]}
ARMS = [  # (name, device, step, shape)
    ("det-b1-r0", "cuda", "deterministic", "b1"), ("det-b1-r1", "cuda", "deterministic", "b1"),
    ("det-b4-r0", "cuda", "deterministic", "b4"), ("det-b4-r1", "cuda", "deterministic", "b4"),
    ("cmp-b1-r0", "cuda", "compiled", "b1"), ("cmp-b1-r1", "cuda", "compiled", "b1"),
    ("cmp-b4-r0", "cuda", "compiled", "b4"), ("cmp-b4-r1", "cuda", "compiled", "b4"),
    ("cpu-b1", "cpu", "compiled", "b1"),
]  # fmt: skip


def sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def first_diff(a: np.ndarray, b: np.ndarray) -> int | None:
    d = np.flatnonzero((a != b).any(axis=1))
    return int(d[0]) if len(d) else None


def measure() -> dict:
    """Run the arms (GPU 0 and CPU) and compare them; returns the results document."""
    import pandas as pd
    import torch

    from flybrain.connectome.malecns import load_malecns
    from flybrain.core.operating_point import core_neurons, instance_weights
    from flybrain.core.parity import rate_parity
    from flybrain.interfaces import input_map as im
    from flybrain.provenance.run_card import build_run_card
    from scripts import run_openloop_pilot as pilot

    base = pilot.PilotConfig.from_yaml(CONFIG)
    m = im.load(REPO / base.input_map, expect_anatomy=base.input_map_anatomy,
                expect_calibration=base.input_map_calibration)  # fmt: skip
    card = build_run_card(base)
    git = {"git_sha": card.provenance.git_sha, "git_dirty": card.provenance.git_dirty}
    eps = [REPO / p for p in base.episodes]
    rows = pilot.plan(base, eps, [pilot.streams(d) for d in eps])
    rows = [rows[i] for i in BLOCKS]
    keys = [k for k, *_ in rows[0]]
    cur, op, _ = pilot.front_end(m, rows, git, base.seed, {})
    core = core_neurons(load_malecns(variant=base.weights_variant))
    ids = pd.Index(core["neuron_id"])
    vpn_idx, dn_idx = ids.get_indexer(op.vpn_ids), ids.get_indexer(m.table("dn_pool")["neuron_id"])
    w = instance_weights(REPO / INSTANCE, core)[0]
    res: dict = {"arms": {}, "blocks": [eps[i].name for i in BLOCKS], "g_fe": G_FE, "git": git}
    states: dict = {}
    for name, device, step, shape in ARMS:
        cfg = base.model_copy(update={"step": step, "device": device})
        res["arms"][name] = {"device": device, "step": step, "shape": shape, "blocks": {}}
        sel = [keys.index(k) for k in SHAPES[shape]]
        for j, i in enumerate(BLOCKS):
            sec = cur[j].shape[1] * pilot.states.FRAME_MS / 1000
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            f, c = pilot.run(w, cur[j][sel], vpn_idx, dn_idx, G_FE, cfg, base.seed + i, device)
            if device == "cuda":
                torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            hz = (c[:, dn_idx] / sec).astype(np.float64)
            states[name, i] = (f, hz)
            res["arms"][name]["blocks"][eps[i].name] = {
                "wall_s": wall, "rows": len(sel), "features_sha": [sha(x) for x in f],
                "dn_rate_hz": hz.mean(1).tolist(),
            }  # fmt: skip
            log(f"{name} {eps[i].name}: {wall:.1f} s, DN pool {hz.mean(1).round(2).tolist()} Hz")
    pairs = {
        "det b1 r0 vs r1": ("det-b1-r0", "det-b1-r1"), "det b4 r0 vs r1": ("det-b4-r0", "det-b4-r1"),
        "det b1 vs b4 (r0)": ("det-b1-r0", "det-b4-r0"), "det b1 vs b4 (r1)": ("det-b1-r1", "det-b4-r1"),
        "cmp b1 r0 vs r1": ("cmp-b1-r0", "cmp-b1-r1"), "cmp b4 r0 vs r1": ("cmp-b4-r0", "cmp-b4-r1"),
        "cmp b1 vs b4 (r0)": ("cmp-b1-r0", "cmp-b4-r0"),
        "det b1 vs CPU": ("cpu-b1", "det-b1-r0"), "det b4 vs CPU": ("cpu-b1", "det-b4-r0"),
        "cmp b1 vs CPU": ("cpu-b1", "cmp-b1-r0"), "cmp b4 vs CPU": ("cpu-b1", "cmp-b4-r0"),
    }  # fmt: skip
    res["pairs"] = {}
    for label, (a, b) in pairs.items():
        fa = [states[a, i][0][0] for i in BLOCKS]  # the nominal row
        fb = [states[b, i][0][0] for i in BLOCKS]
        ha = np.stack([states[a, i][1][0] for i in BLOCKS])
        hb = np.stack([states[b, i][1][0] for i in BLOCKS])
        p = rate_parity(ha, hb)
        b4det = a.startswith("det-b4") and b.startswith("det-b4")
        res["pairs"][label] = {
            "blocks_identical": int(sum(np.array_equal(x, y) for x, y in zip(fa, fb, strict=True))),
            "b4_all_rows_identical": (
                bool(all(np.array_equal(states[a, i][0], states[b, i][0]) for i in BLOCKS)) if b4det else None
            ),
            "first_diff_frame": [first_diff(x, y) for x, y in zip(fa, fb, strict=True)],
            "feature_r": float(np.corrcoef(np.concatenate(fa).ravel(), np.concatenate(fb).ravel())[0, 1]),
            "parity_r_active": p.r_active, "parity_frac_within": p.frac_within,
            "mean_ref_hz": p.mean_ref_hz, "mean_test_hz": p.mean_test_hz,
        }  # fmt: skip
        log(f"{label}: {res['pairs'][label]}")
    res["gpu_peak_allocated_gb"] = torch.cuda.max_memory_allocated() / 1e9
    res["gpu"] = torch.cuda.get_device_name(0)
    res["torch"] = str(torch.__version__)
    res["status"] = STATUS
    return res


def sources(base) -> dict:
    """SHA-256 of the inputs: the pilot config, the input map, the instance, the blocks' episodes."""
    eps = [REPO / base.episodes[i] for i in BLOCKS]
    imap = f"{base.input_map}/input_map.yaml"
    return {"config": {str(CONFIG.relative_to(REPO)): sha256_file(CONFIG)},
            "input_map": {imap: sha256_file(REPO / imap)},
            "instance": {f"{INSTANCE}/manifest.yaml": sha256_file(REPO / INSTANCE / "manifest.yaml")},
            "episodes": {str(d.relative_to(REPO)) + "/manifest.yaml": sha256_file(d / "manifest.yaml")
                         for d in eps}}  # fmt: skip


def run_key(src: dict) -> str:
    doc = {"arms": ARMS, "shapes": SHAPES, "blocks": BLOCKS, "g_fe": G_FE, "sources": src}
    return hashlib.sha256(canonical_json(doc).encode()).hexdigest()[:16]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=REPO / "data", help="derived/ goes under it")
    ap.add_argument("--adopt", type=Path, help="a results.yaml written earlier by this code; no rerun")
    args = ap.parse_args(argv)
    from scripts import run_openloop_pilot as pilot

    base = pilot.PilotConfig.from_yaml(CONFIG)
    src = sources(base)
    out = args.root / "derived" / "det_step_parity" / run_key(src)
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    if args.adopt:
        res = yaml.safe_load(args.adopt.read_text(encoding="utf-8"))
        want = [Path(base.episodes[i]).name for i in BLOCKS]
        if (
            res.get("blocks") != want
            or set(res.get("arms", {})) != {a[0] for a in ARMS}
            or res.get("g_fe") != G_FE
        ):
            raise SystemExit(f"{args.adopt}: not a results.yaml of this code (blocks, arms or g_fe differ)")
        origin = {
            "adopted_from": "the sprint 23 run of the scratchpad copy of this code, "
            "2026-10-12 11:05 to 11:13",
            "adopted_sha256": sha256_file(args.adopt),
            "run_git": res.get("git"),
        }
    else:
        res = measure()
        origin = {"run_git": res["git"]}
    out.mkdir(parents=True)
    if args.adopt:
        shutil.copyfile(args.adopt, out / "results.yaml")
    else:
        (out / "results.yaml").write_text(yaml.safe_dump(res, sort_keys=False), encoding="utf-8")
    manifest = {"script": "scripts/det_step_parity.py", "status": STATUS, "sources": src, **origin,
                "outputs": {"results.yaml": sha256_file(out / "results.yaml")}}  # fmt: skip
    (out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    log(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
