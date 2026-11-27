"""The GPU step's batch-shape spread in the pilot statistic: a smoke under the stand-ins, not a result.

    export PATH=$HOME/.local/bin:$PATH
    scripts/polite_run.sh -c 6 -m 48G -g 0 -t gpu-spread -- uv run --frozen --extra frontend python -I \\
        scripts/gpu_step_shape_spread.py states --device cuda
    scripts/polite_run.sh -c 6 -m 32G -g none -t spread-cpu -- uv run --frozen --extra frontend python -I \\
        scripts/gpu_step_shape_spread.py states --device cpu
    scripts/polite_run.sh -c 6 -m 32G -g none -- uv run --frozen --extra frontend python -I \\
        scripts/gpu_step_shape_spread.py report

``states`` collects the connectome's DN states per scene block for every arm of the config on one device
(experiments/E1_engine_gate/gpu_step_spread.yaml): a batch shape of the pilots' streams, run on the CPU step
(the reference) or the compiled, graph-captured GPU step (flybrain/openloop/states.py), with the pilot's own
engine, seeds, currents and g_fe (scripts/run_openloop_pilot.py ``run``); only the scored rows (nominal,
T4.1) are kept. A state file already in the output directory is reused. ``report`` refits I per arm as the
pilot does (RO-lin with nested CV over the 16 scene blocks on e_perp; the leak check (b) goal R²), compares
the DN states pairwise (docs/04 rate parity, feature correlation, bit-identical blocks, first frame that
differs), adds the three pilots' stored states as arms, and writes the spreads of I across repeats, shapes
and Poisson realizations against Delta, a figure (light and dark) and a manifest that hashes the inputs.
An arm may name a further network of the config (``networks``; the connectome otherwise), and where a network
holds two or more Poisson seed offsets at one shape the report adds the seed spread per network and the
correlation across seeds between networks, with a second figure (sprint 22,
experiments/E1_engine_gate/gpu_step_seed_spread.yaml, which also stores the ego rows and the features in
float16; ``--config`` picks the config). With ``ego/<c>`` scored, I - I_ego per arm is I(c) - I(ego/c).

Outputs: data/derived/gpu_step_spread/<hash>/ (states/<arm>/<block>.npz and arm.json, a ledger
states_<device>_<time>.yaml per states run, results.yaml, manifest.yaml, run_card.yaml) and
data/figures/E1_engine_gate/gpu-step-spread-<hash>/; --root (default data/) moves both, so a report can be
rerun into scratch on the stored states. No MLflow run. The key leaves the arms out, so a later states run
adds arms to the same directory.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from flybrain.config import RunConfig, canonical_json  # noqa: E402
from flybrain.connectome.sources import sha256_file  # noqa: E402
from flybrain.core.parity import rate_parity  # noqa: E402

FIG_EXPERIMENT = "E1_engine_gate"
SMOKE = "smoke under the stand-ins, not a gate decision or a registration"
REGISTRATION = "every number a smoke until the registration note is filed"
STAND_INS = [
    "ties_fixed", "no synapse threshold", "histamine excitatory", "N3c as the type-level rung",
    "Poisson background 2 Hz at gain 0.06875 mV", "band 0.5 to 5 Hz", "g_fe 0.05", "s = 1", "units off",
    "teacher at 1,024 samples with the 0.9 bar", "GPU step with rate-level parity",
    "g_hat zeroed where its out-of-fold R² <= 0", "label lag 0",
]  # fmt: skip


def stand_ins(pcfg, g_fe: float) -> list[str]:
    """STAND_INS with the drive from the material config and g_fe from the reference pilot (equal to
    STAND_INS at 2 Hz and g_fe 0.05)."""
    out = list(STAND_INS)
    out[4] = f"Poisson background {pcfg.drive_hz:g} Hz at gain {pcfg.gain_mv:g} mV"
    out[6] = f"g_fe {g_fe:g}"
    return out


# kick_frac is in a run card's config only when set (absent means Shiu's kick), hence the .get below.
OP_POINT = ("seed", "dt", "gain_mv", "drive_hz", "warmup_ms", "s", "weights_variant", "input_map",
            "kick_frac")  # fmt: skip
# Fields added in sprint 22 (the seed design), left out of every dump while at these defaults, so a sprint 21
# config keeps its output key, its config hash and its arms' arm.json.
LATER = {"network": "connectome", "networks": {}, "features_dtype": "float32", "step": "compiled"}


def drop_later_defaults(d: dict) -> dict:
    return {k: v for k, v in d.items() if k not in LATER or v != LATER[k]}


class Arm(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    shape: str
    device: Literal["cpu", "cuda"]
    repeat: int = 0
    seed_offset: int = 0
    deterministic: bool = False
    batch_invariant: bool = False  # inductor's batch-invariant mode (implies its deterministic mode)
    compile: bool = True  # False: the graph-captured step without torch.compile (eager kernels)
    blocks: list[int] | None = None
    pilot: bool = False  # an earlier pilot's stored states (report only)
    network: str = "connectome"  # the connectome (``instance``) or a key of ``networks``

    @model_serializer(mode="wrap")
    def _dump(self, handler):
        return drop_later_defaults(handler(self))

    @property
    def probe(self) -> bool:
        """A variant of the step (not the pilots' form): parity only, no I."""
        return self.deterministic or self.batch_invariant or not self.compile


class SpreadConfig(RunConfig):
    """experiments/E1_engine_gate/gpu_step_spread.yaml."""

    material: str
    pilots: dict[str, str]
    reference_pilot: str
    instance: str
    scored: list[str]
    shapes: dict[str, list[list[str]]]
    arms: dict[str, Arm]
    delta: float
    pilot_gap: float
    networks: dict[str, str] = Field(default_factory=dict)  # further networks: name -> instance directory
    features_dtype: Literal["float32", "float16"] = "float32"  # of the stored frame features

    @model_serializer(mode="wrap")
    def _dump(self, handler):
        return drop_later_defaults(handler(self))

    @model_validator(mode="after")
    def _known_networks(self):
        bad = sorted({a.network for a in self.arms.values()} - {"connectome", *self.networks})
        if bad:
            raise ValueError(f"arms name unknown networks {bad}")
        return self

    def instance_of(self, network: str) -> str:
        return self.instance if network == "connectome" else self.networks[network]


# -- CPU-testable pieces -------------------------------------------------------------------------------------


def engines(shape: list[list[str]], keys: list[str], scored: list[str]) -> list[tuple[list[int], list[int]]]:
    """Per engine of a batch shape: the stream indices into ``keys`` it batches, and the rows of it that are
    scored; every scored stream must sit in exactly one engine."""
    seen = [k for group in shape for k in group if k in scored]
    if sorted(seen) != sorted(scored):
        raise ValueError(f"shape {shape} must hold each of {scored} once")
    missing = [k for group in shape for k in group if k not in keys]
    if missing:
        raise ValueError(f"streams {missing} are not in the material")
    return [([keys.index(k) for k in g], [j for j, k in enumerate(g) if k in scored]) for g in shape]


def scored_order(shape: list[list[str]], scored: list[str]) -> list[int]:
    """Permutation from the engines' scored rows (in engine order) to ``scored`` order."""
    flat = [k for group in shape for k in group if k in scored]
    return [flat.index(k) for k in scored]


def first_divergence(a: np.ndarray, b: np.ndarray) -> int | None:
    """First frame (axis 0) where two feature arrays differ anywhere; None when identical."""
    d = np.flatnonzero((a != b).reshape(len(a), -1).any(1))
    return int(d[0]) if d.size else None


def pair_stats(a: list[dict], b: list[dict], row: int) -> dict:
    """DN-state agreement of two arms on one scored row over the blocks both hold: docs/04 rate parity of the
    per-neuron rates (blocks concatenated) with each arm's mean rate, Pearson r of the frame features, blocks
    bit-identical, and the median first frame that differs (20 ms frames) over the blocks that differ."""
    ra = np.concatenate([x["dn_neuron_hz"][row] for x in a])
    rb = np.concatenate([x["dn_neuron_hz"][row] for x in b])
    p = rate_parity(ra, rb)
    fa = np.concatenate([x["features"][row].ravel() for x in a]).astype(np.float64)
    fb = np.concatenate([x["features"][row].ravel() for x in b]).astype(np.float64)
    div = [first_divergence(x["features"][row], y["features"][row]) for x, y in zip(a, b, strict=True)]
    differ = [d for d in div if d is not None]
    return {"r_active": p.r_active, "frac_within": p.frac_within, "parity_passed": p.passed,
            "mean_ref_hz": float(ra.mean()), "mean_test_hz": float(rb.mean()),
            "feature_r": float(np.corrcoef(fa, fb)[0, 1]), "feature_max_abs": float(np.abs(fa - fb).max()),
            "blocks": len(div), "blocks_identical": len(div) - len(differ),
            "first_divergence_frame_median": float(np.median(differ)) if differ else None}  # fmt: skip


def summary(name: str, v: np.ndarray) -> dict:
    """Count, mean, SD and range of a set of I values, keyed ``<name>_n`` and so on (NaN where undefined)."""
    nan = float("nan")
    return {f"{name}_n": len(v), f"{name}_mean": float(v.mean()) if len(v) else nan,
            f"{name}_sd": float(v.std(ddof=1)) if len(v) > 1 else nan,
            f"{name}_range": float(np.ptp(v)) if len(v) else nan}  # fmt: skip


def spread(i_by_arm: dict[str, float], arms: dict[str, Arm]) -> dict:
    """Spread of one I across the GPU arms: per shape the two repeats (r0, r1), the repeat SD
    sqrt(mean(d²) / 2), the shape means and their SD, a one-way F of shape against repeat variance, the SD and
    range over every GPU realization (shapes, repeats, other Poisson seeds, the pilots' stored states), the
    same over the realizations of the pilots' Poisson seed (seed0) with the other seeds against their mean,
    the same again over the fresh runs alone (seed0 without the pilots' stored states) with each pilot's
    place against their range, and the CPU value against seed0."""
    from scipy.stats import f as f_dist

    gpu = {n: a for n, a in arms.items() if a.device == "cuda" and not a.probe and n in i_by_arm}
    by_shape: dict[str, list[float]] = {}
    for n, a in gpu.items():
        if a.seed_offset == 0 and not a.pilot:
            by_shape.setdefault(a.shape, []).append(i_by_arm[n])
    pairs = {s: v for s, v in by_shape.items() if len(v) == 2}
    d = np.array([v[1] - v[0] for v in pairs.values()])
    sd_rep = float(np.sqrt(np.mean(d**2) / 2)) if d.size else float("nan")
    means = np.array([np.mean(v) for v in pairs.values()])
    k = len(means)
    f_val = float(np.var(means, ddof=1) / (sd_rep**2 / 2)) if k > 1 and sd_rep > 0 else float("nan")
    allv = np.array([i_by_arm[n] for n in gpu])
    same = np.array([i_by_arm[n] for n, a in gpu.items() if a.seed_offset == 0])  # one Poisson realization
    fresh = np.array([i_by_arm[n] for n, a in gpu.items() if a.seed_offset == 0 and not a.pilot])
    pilots = {n: i_by_arm[n] for n, a in gpu.items() if a.pilot}
    seeds = {a.seed_offset: i_by_arm[n] for n, a in gpu.items() if a.seed_offset != 0}
    cpu = [i_by_arm[n] for n, a in arms.items() if a.device == "cpu" and n in i_by_arm]
    out = {
        "repeat_diff": {s: float(x) for s, x in zip(pairs, d, strict=True)},
        "repeat_sd": sd_rep,
        "shape_means": {s: float(m) for s, m in zip(pairs, means, strict=True)},
        "shape_mean_sd": float(np.std(means, ddof=1)) if k > 1 else float("nan"),
        "shape_F": f_val,
        "shape_F_p": float(f_dist.sf(f_val, k - 1, k)) if np.isfinite(f_val) else float("nan"),
        **summary("gpu", allv),
        **summary("seed0", same),
        **summary("fresh", fresh),
        "pilots_outside_fresh_range": sorted(
            n for n, v in pilots.items() if len(fresh) and not fresh.min() <= v <= fresh.max()
        ),
        "other_seeds": {k: float(v) for k, v in seeds.items()},
        "other_seeds_minus_seed0_mean": {k: float(v - same.mean()) for k, v in seeds.items()},
    }
    if cpu:
        out |= {"cpu": cpu[0], "cpu_minus_seed0_mean": cpu[0] - out["seed0_mean"],
                "cpu_z_seed0": (cpu[0] - out["seed0_mean"]) / out["seed0_sd"]}  # fmt: skip
    return out


def seed_spread(info: dict[str, dict], arms: dict[str, Arm], reads: list[str]) -> dict:
    """The Poisson seed as a factor: per network and batch shape with two or more seed offsets among the fresh
    GPU runs of the pilots' step (first repeat; no probe, no stored pilot), each readout by offset with the
    count, mean, SD and range over the offsets; and, per pair of networks at one shape sharing three or more
    offsets, the Pearson r of each readout across those offsets with its two-sided p."""
    from scipy.stats import pearsonr

    groups: dict[str, dict[int, str]] = {}
    for n, a in arms.items():
        if a.device == "cuda" and not (a.probe or a.pilot or a.repeat) and n in info:
            groups.setdefault(f"{a.network}@{a.shape}", {})[a.seed_offset] = n
    groups = {g: dict(sorted(v.items())) for g, v in groups.items() if len(v) > 1}
    out: dict = {"groups": {}, "correlation": {}}
    for g, by in groups.items():
        v = {r: np.array([info[n][r] for n in by.values()]) for r in reads}
        out["groups"][g] = {r: {"by_offset": dict(zip(by, x.tolist(), strict=True)), **summary("seed", x)}
                            for r, x in v.items()}  # fmt: skip
    for g, h in combinations(groups, 2):
        common = sorted(set(groups[g]) & set(groups[h]))
        if g.split("@")[1] == h.split("@")[1] and len(common) > 2:
            cor = {}
            for r in reads:
                x, y = ([info[grp[k]][r] for k in common] for grp in (groups[g], groups[h]))
                res = pearsonr(x, y)
                cor[r] = {"n": len(common), "r": float(res.statistic), "p": float(res.pvalue)}
            out["correlation"][f"{g} | {h}"] = cor
    return out


@contextlib.contextmanager
def step_variant(a: Arm, states_mod):
    """The arm's form of the GPU step for the block: torch.use_deterministic_algorithms (the CUDA scatter-add
    without atomics), inductor's batch-invariant mode, or the step without torch.compile
    (``states_mod.gpu_step`` patched); everything restored after."""
    import torch
    import torch._inductor.config as ind

    saved = (ind.batch_invariant, ind.deterministic, states_mod.gpu_step)
    det = torch.are_deterministic_algorithms_enabled()
    ind.batch_invariant = ind.batch_invariant or a.batch_invariant
    ind.deterministic = ind.deterministic or a.batch_invariant
    if not a.compile:
        states_mod.gpu_step = lambda *x, **k: saved[2](*x, **k) | {"compile_step": False}
    try:
        torch.use_deterministic_algorithms(det or a.deterministic or a.batch_invariant)
        yield
    finally:
        torch.use_deterministic_algorithms(det)
        ind.batch_invariant, ind.deterministic, states_mod.gpu_step = saved


def run_key(cfg: SpreadConfig) -> str:
    """Output key: the config without its arms and the hashes of its inputs (the pilots' manifests, the
    material config). Arms are added to a run under their name; each arm directory holds its definition
    (arm.json) and a changed definition under the same name is refused."""
    sources = {"pilots": {k: sha256_file(REPO / p / "manifest.yaml") for k, p in cfg.pilots.items()},
               "material": sha256_file(REPO / cfg.material)}  # fmt: skip
    doc = {"config": cfg.model_dump(mode="json", exclude={"arms"}), "sources": sources}
    return hashlib.sha256(canonical_json(doc).encode()).hexdigest()[:16]


# -- states (CPU or GPU) -------------------------------------------------------------------------------------


def ref_g_fe(cfg: SpreadConfig) -> float:
    """The g_fe of the reference pilot's results (the arms run at it)."""
    doc = yaml.safe_load((REPO / cfg.pilots[cfg.reference_pilot] / "results.yaml").read_text())
    return doc["g_fe"]["g_fe"]


def check_operating_point(cfg: SpreadConfig, pcfg) -> None:
    """The material's operating point must equal every pilot's (their run cards)."""
    for k, p in cfg.pilots.items():
        other = yaml.safe_load((REPO / p / "run_card.yaml").read_text())["config"]
        bad = [f for f in OP_POINT if other.get(f) != getattr(pcfg, f)]
        if bad or {cfg.instance, *cfg.networks.values()} - set(other["instances"]):
            raise SystemExit(f"pilot {k} differs from the material in {bad or 'its instances'}")


def collect_states(cfg: SpreadConfig, device: str, out: Path, only: list[str] | None) -> dict:
    """Every arm of ``device`` (or ``only``) on its blocks; returns the wall per arm and the GPU peak."""
    import pandas as pd
    import torch

    from flybrain.connectome.malecns import load_malecns
    from flybrain.core.operating_point import core_neurons, instance_weights
    from flybrain.interfaces import input_map as im
    from flybrain.provenance.run_card import build_run_card, log
    from scripts import run_openloop_pilot as pilot

    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("no CUDA device (run through polite_run -g 0)")
    pcfg = pilot.PilotConfig.from_yaml(REPO / cfg.material)
    check_operating_point(cfg, pcfg)
    g_fe = ref_g_fe(cfg)
    m = im.load(REPO / pcfg.input_map, expect_anatomy=pcfg.input_map_anatomy,
                expect_calibration=pcfg.input_map_calibration)  # fmt: skip
    card = build_run_card(cfg)
    git = {"git_sha": card.provenance.git_sha, "git_dirty": card.provenance.git_dirty}
    eps = [REPO / p for p in pcfg.episodes]
    rows = pilot.plan(pcfg, eps, [pilot.streams(d) for d in eps])
    keys = [k for k, *_ in rows[0]]
    if any([k for k, *_ in r] != keys for r in rows):
        raise SystemExit("blocks differ in their streams")
    todo = {n: a for n, a in cfg.arms.items() if a.device == device and (not only or n in only)}
    plans = {n: engines(cfg.shapes[a.shape], keys, cfg.scored) for n, a in todo.items()}
    timing: dict = {}
    cur, op, _ = pilot.front_end(m, rows, git, pcfg.seed, timing)
    core = core_neurons(load_malecns(variant=pcfg.weights_variant))
    ids = pd.Index(core["neuron_id"])
    vpn_idx, dn_idx = ids.get_indexer(op.vpn_ids), ids.get_indexer(m.table("dn_pool")["neuron_id"])
    ws = {k: instance_weights(REPO / cfg.instance_of(k), core)[0] for k in {a.network for a in todo.values()}}
    walls, failed = {}, {}
    order = sorted(todo, key=lambda n: not todo[n].probe)  # the probes first
    for n in order:
        a, t_arm = todo[n], time.perf_counter()
        spec = out / "states" / n / "arm.json"
        spec.parent.mkdir(parents=True, exist_ok=True)
        if spec.exists() and spec.read_text() != a.model_dump_json():
            raise SystemExit(f"arm {n} exists in {out} with another definition")
        spec.write_text(a.model_dump_json())
        perm = scored_order(cfg.shapes[a.shape], cfg.scored)
        for i in a.blocks if a.blocks is not None else range(len(eps)):
            path = out / "states" / n / f"{eps[i].name}.npz"
            if path.exists():
                continue
            t0, feats, hz = time.perf_counter(), [], []
            sec = cur[i].shape[1] * pilot.states.FRAME_MS / 1000
            for idx, keep in plans[n]:
                try:
                    with step_variant(a, pilot.states):
                        f, c = pilot.run(ws[a.network], cur[i][idx], vpn_idx, dn_idx, g_fe, pcfg,
                                         pcfg.seed + i + a.seed_offset, device)  # fmt: skip
                except RuntimeError as err:  # a probe the step does not support is a finding
                    if not a.probe:
                        raise
                    failed[n] = str(err)[:500]
                    log(f"{n}: {failed[n]}")
                    break
                feats += [f[j] for j in keep]
                hz += [(c[j, dn_idx] / sec).astype(np.float32) for j in keep]
            if n in failed:
                break
            feats = np.stack(feats)[perm].astype(cfg.features_dtype)
            np.savez(path, features=feats, dn_neuron_hz=np.stack(hz)[perm],
                     wall_s=np.float64(time.perf_counter() - t0))  # fmt: skip
            log(f"{n} {eps[i].name}: {time.perf_counter() - t0:.1f} s")
        walls[n] = time.perf_counter() - t_arm
    peak = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else None
    info = {"device": device, "arm_wall_s": walls, "failed": failed, "gpu_peak_allocated_gb": peak,
            "g_fe": g_fe, "torch": str(torch.__version__), "stage_wall_s": timing,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "threads": torch.get_num_threads(), "git": git}  # fmt: skip
    stamp = time.strftime("%Y%m%dT%H%M%S")
    (out / f"states_{device}_{stamp}.yaml").write_text(
        yaml.safe_dump(info, sort_keys=False), encoding="utf-8"
    )
    card.write(out / "run_card.yaml")
    return info


# -- report (CPU) --------------------------------------------------------------------------------------------


def pilot_states(pdir: Path, blocks: list[str], scored: list[str]) -> list[dict]:
    """A pilot's stored connectome states, checked against its manifest, scored rows in ``scored`` order."""
    man = yaml.safe_load((pdir / "manifest.yaml").read_text())
    res = yaml.safe_load((pdir / "results.yaml").read_text())
    out = []
    for b in blocks:
        rel = f"states/connectome/{b}.npz"
        if sha256_file(pdir / rel) != man["outputs"][rel]:
            raise SystemExit(f"{pdir.name}/{rel}: SHA-256 differs from the pilot manifest")
        pos = [res["streams"][b].index(k) for k in scored]
        with np.load(pdir / rel) as f:
            out.append({"features": f["features"][pos], "dn_neuron_hz": f["dn_neuron_hz"][pos]})
    return out


def pilot_spread(cfg: SpreadConfig) -> dict:
    """The pilots' own I (and I - I_ego) per instance common to them, as stored in their results, with the
    largest pairwise difference: the pilot-level consequence over every shared instance."""
    res = {k: yaml.safe_load((REPO / p / "results.yaml").read_text()) for k, p in cfg.pilots.items()}
    out = {}
    for stat, key in (("I", "information_retained"), ("I_minus_I_ego", "I_minus_I_ego")):
        have = {k: r[key] for k, r in res.items() if r.get(key)}
        common = sorted(set.intersection(*(set(v) - {"N6"} for v in have.values())))
        rows = {}
        for n in common:
            cs = [c for c in cfg.scored if all(c in v[n] for v in have.values())]  # I_ego has no ego/<c>
            vals = {c: {k: float(v[n][c]) for k, v in have.items()} for c in cs}
            rows[n] = {
                "values": vals,
                "max_abs_diff": {c: float(np.ptp(list(v.values()))) for c, v in vals.items()},
            }
        out[stat] = {"pilots": list(have), "instances": rows}
    return out


def report(cfg: SpreadConfig, out: Path, key: str, figures: Path, config: Path) -> None:
    """I per arm, the pairwise DN-state parity and the spreads into ``out``; the figure under ``figures``."""
    from analysis import leak_checks as lc
    from flybrain.openloop.blocks import episode_blocks
    from flybrain.provenance.run_card import build_run_card, log
    from flybrain.readout.ridge import information_retained
    from flybrain.viz.figures import save_themed
    from scripts import run_openloop_pilot as pilot

    t_start = time.perf_counter()
    pcfg = pilot.PilotConfig.from_yaml(REPO / cfg.material)
    check_operating_point(cfg, pcfg)
    eps = [REPO / p for p in pcfg.episodes]
    zs = [pilot.streams(d) for d in eps]
    labs, label_dirs, near, *_ = pilot.teacher_labels(eps, zs, pcfg, {})
    n_t = [len(z["t"]) for z in zs]
    blocks = episode_blocks(n_t)
    ep, *_ = pilot.perpendicular_error(labs, np.concatenate(near), blocks)
    phi, d = (np.concatenate([lb[k] for lb in labs]) for k in ("phi_c", "d_c"))
    names = [e.name for e in eps]

    recs: dict[str, list[dict]] = {}
    for n, a in cfg.arms.items():
        idx = a.blocks if a.blocks is not None else range(len(eps))
        paths = [out / "states" / n / f"{names[i]}.npz" for i in idx]
        if all(p.exists() for p in paths):
            recs[n] = [dict(np.load(p)) for p in paths]
        else:
            log(f"{n}: states missing, left out")
    for k, p in cfg.pilots.items():
        recs[f"pilot-{k}"] = pilot_states(REPO / p, names, cfg.scored)
    full = [n for n in recs if len(recs[n]) == len(eps)]

    info = {}
    for n in full:
        x = {c: np.concatenate([r["features"][j] for r in recs[n]]).astype(np.float64)
             for j, c in enumerate(cfg.scored)}  # fmt: skip
        info[n] = {c: information_retained(x[c], ep, blocks) for c in cfg.scored}
        info[n]["goal_r2"] = lc.goal_r2(x[cfg.scored[0]], phi, d, blocks, extended=False)
        info[n] |= {f"I_minus_I_ego/{c}": info[n][c] - info[n][f"ego/{c}"]
                    for c in cfg.scored if f"ego/{c}" in cfg.scored}  # fmt: skip
        log(f"{n}: {info[n]}")
    arms = dict(cfg.arms) | {
        f"pilot-{k}": Arm(shape=k.split("-")[1], device="cuda", pilot=True) for k in cfg.pilots
    }
    reads = list(next(iter(info.values())))
    con = {n: a for n, a in arms.items() if a.network == "connectome"}
    spreads = {s: spread({n: v[s] for n, v in info.items()}, con) for s in reads}
    seeds = seed_spread(info, arms, reads)

    # DN-state agreement on the nominal row: every pair of full arms; each partial (deterministic) arm
    # against the arms that hold its blocks
    parity = {f"{x} | {y}": pair_stats(recs[x], recs[y], 0) for x, y in combinations(full, 2)
              if arms[x].network == arms[y].network}  # fmt: skip
    for n in (n for n, a in cfg.arms.items() if n in recs and a.blocks is not None):
        sel = cfg.arms[n].blocks
        for m_ in recs:
            if m_ in full:
                parity[f"{n} | {m_}"] = pair_stats(recs[n], [recs[m_][i] for i in sel], 0)
            elif arms[m_].blocks == sel and m_ > n:
                parity[f"{n} | {m_}"] = pair_stats(recs[n], recs[m_], 0)
    ledgers = {f.stem: yaml.safe_load(f.read_text()) for f in sorted(out.glob("states_*.yaml"))}
    walls = {n: [float(r["wall_s"]) for r in recs[n]] for n in cfg.arms if n in recs}
    results = {
        "status": SMOKE, "stand_ins": stand_ins(pcfg, ref_g_fe(cfg)), "run": f"{cfg.run_id}-{key}",
        "blocks": names, "scored": cfg.scored, "delta": cfg.delta, "pilot_gap": cfg.pilot_gap,
        "information_retained": info, "spread": spreads, "seed_spread": seeds,
        "dn_state_parity_nominal": parity,
        "pilot_level": pilot_spread(cfg), "device_ledgers": ledgers,
        "wall_s_per_block": {n: {"median": float(np.median(v)), "sum": float(np.sum(v))}
                             for n, v in walls.items()},
        "report_wall_s": time.perf_counter() - t_start,
    }  # fmt: skip
    run = f"gpu-step-spread-{key}"
    kw = {"experiment": FIG_EXPERIMENT, "run": run, "root": figures}
    save_themed(figure, {n: v for n, v in info.items() if n in con}, arms, cfg, name="i_spread", **kw)
    if seeds["groups"]:
        save_themed(seed_figure, seeds, cfg, name="seed_spread", **kw)
    (out / "results.yaml").write_text(yaml.safe_dump(results, sort_keys=False), encoding="utf-8")
    card = build_run_card(cfg)
    inputs = {k: {"manifest_sha256": sha256_file(REPO / p / "manifest.yaml"), "states_read": "connectome"}
              for k, p in cfg.pilots.items()}  # fmt: skip
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "manifest.yaml")
    manifest = {"config": str(config.resolve().relative_to(REPO)),
                "config_hash": card.provenance.config_hash,
                "git": {"git_sha": card.provenance.git_sha, "git_dirty": card.provenance.git_dirty},
                "sources": {"material_sha256": sha256_file(REPO / cfg.material), "pilots": inputs,
                            "labels": label_dirs,
                            "instances": {k: sha256_file(REPO / cfg.instance_of(k) / "manifest.yaml")
                                          for k in ("connectome", *cfg.networks)}},
                "outputs": {str(p.relative_to(out)): sha256_file(p) for p in files}}  # fmt: skip
    (out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    log(f"done: {out / 'results.yaml'}")


def pair_group(a: Arm, b: Arm) -> str:
    """What differs between two arms: the Poisson realization, else the device, else the batch shape (two
    runs of one shape, the pilots' stored states included, are "same shape")."""
    if a.seed_offset != b.seed_offset:
        return "other Poisson seed"
    if "cpu" in (a.device, b.device):
        return "GPU against CPU"
    return "same shape" if a.shape == b.shape else "different shapes"


def figure(info: dict, arms: dict[str, Arm], cfg: SpreadConfig, *, theme: str):
    """Left: I per arm (nominal, T4.1). Right: |I difference| per pair of arms on nominal, grouped by what
    differs, against Delta and the pilot-to-pilot gap."""
    from flybrain.viz.figures import new_figure
    from flybrain.viz.style import MARKERS, theme_context

    with theme_context(theme) as p:
        fig = new_figure(theme, 12.0, 5.2)
        ax, bx = fig.subplots(1, 2, width_ratios=[1.35, 1])
        names = list(info)
        for j, c in enumerate(cfg.scored):
            xs = np.arange(len(names)) + (j - 0.5) * 0.25
            y = [info[n][c] for n in names]
            ax.plot(xs, y, ls="none", marker=MARKERS[j], ms=6, color=p.series[j], label=c)
        cpu = [info[n][cfg.scored[0]] for n in names if arms[n].device == "cpu"]
        if cpu:
            ax.axhspan(cpu[0] - cfg.delta / 2, cpu[0] + cfg.delta / 2, color=p.surface_alt, zorder=0)
            ax.text(0.01, 0.02, f"band: width Delta {cfg.delta}, centred on the CPU step's I (nominal)",
                    transform=ax.transAxes, fontsize=7, color=p.ink_secondary)  # fmt: skip
        ax.set_xticks(range(len(names)), names, rotation=40, ha="right", fontsize=7)
        ax.set_ylabel("I (R² on e⊥, out of fold)")
        ax.legend(frameon=False, fontsize=8, title="stream", title_fontsize=8)
        ax.set_title("I of the connectome per arm", fontsize=9, color=p.ink)

        c0 = cfg.scored[0]
        labels = ["same shape", "different shapes", "other Poisson seed", "GPU against CPU"]  # pair_group
        diffs: dict[str, list[float]] = {lb: [] for lb in labels}
        for x, y in combinations(names, 2):
            diffs[pair_group(arms[x], arms[y])].append(abs(info[x][c0] - info[y][c0]))
        rng = np.random.default_rng(0)
        for k, lb in enumerate(labels):
            v = np.array(diffs[lb])
            bx.plot(k + rng.uniform(-0.15, 0.15, v.size), v, ls="none", marker="o", ms=5, color=p.series[0])
        lines = ((cfg.delta, f"Delta {cfg.delta}", "--"), (cfg.pilot_gap, f"pilot gap {cfg.pilot_gap}", ":"))
        for y, lb, ls in lines:
            bx.axhline(y, color=p.ink_secondary, lw=0.8, ls=ls)
            bx.text(len(labels) - 0.5, y, lb, ha="right", va="bottom", fontsize=7, color=p.ink_secondary)
        bx.set_xticks(range(len(labels)), [f"{lb}\n(n={len(diffs[lb])})" for lb in labels], fontsize=7)
        bx.set_ylabel("|I difference|, nominal")
        bx.set_xlim(-0.5, len(labels) - 0.5)
        bx.set_title("Pairs of arms by what differs", fontsize=9, color=p.ink)
        fig.suptitle(f"GPU step spread of the pilot I, connectome, 16 scene blocks: {SMOKE}"
                     f"\n{REGISTRATION}", fontsize=9,
                     color=p.ink)  # fmt: skip
    return fig


def seed_figure(seeds: dict, cfg: SpreadConfig, *, theme: str):
    """Left and middle: the first two readouts by Poisson seed offset, one series per network (and shape),
    dashed at its seed mean. Right (when two networks share offsets): each network's deviation from its own
    seed mean against the other's, per readout, with r and p."""
    from matplotlib.ticker import MaxNLocator

    from flybrain.viz.figures import new_figure
    from flybrain.viz.style import MARKERS, theme_context

    groups, reads = seeds["groups"], cfg.scored[:2]
    with theme_context(theme) as p:
        fig = new_figure(theme, 13.0, 4.8)
        axes = fig.subplots(1, 3)
        for ax, r in zip(axes, reads, strict=False):
            for j, (g, v) in enumerate(groups.items()):
                off = np.array(list(v[r]["by_offset"]), float) / 1000
                ax.plot(off, list(v[r]["by_offset"].values()), ls="none", marker=MARKERS[j], ms=6,
                        color=p.series[j], label=f"{g}: SD {v[r]['seed_sd']:.4f}")  # fmt: skip
                ax.axhline(v[r]["seed_mean"], color=p.series[j], lw=0.6, ls="--")
            ax.set_xlabel("Poisson seed offset (thousands)")
            ax.set_ylabel(f"I {r} (R² on e⊥, out of fold)")
            ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2)
            ax.set_title(f"I on {r} by seed", fontsize=9, color=p.ink)
        cx = axes[2]
        cx.set_visible(bool(seeds["correlation"]))
        for pair in list(seeds["correlation"])[:1]:
            g, h = pair.split(" | ")
            for j, r in enumerate(reads):
                x, y = (np.array(list(groups[k][r]["by_offset"].values())) for k in (g, h))
                c = seeds["correlation"][pair][r]
                k = len(groups) + j  # slots after the networks': colour here codes the readout
                cx.plot(x - x.mean(), y - y.mean(), ls="none", marker=MARKERS[k], ms=6, color=p.series[k],
                        label=f"{r}: r {c['r']:.2f}, p {c['p']:.2f} (n {c['n']})")  # fmt: skip
            cx.axhline(0, color=p.ink_secondary, lw=0.6)
            cx.axvline(0, color=p.ink_secondary, lw=0.6)
            cx.set_xlabel(f"{g}: I - its seed mean")
            cx.set_ylabel(f"{h}: I - its seed mean")
            cx.legend(frameon=False, fontsize=7, loc="best")
            cx.xaxis.set_major_locator(MaxNLocator(5))
            cx.set_title("Do the seeds move both networks together?", fontsize=9, color=p.ink)
        fig.suptitle(f"Poisson seed spread of I, 16 scene blocks, Delta {cfg.delta}: {SMOKE}"
                     f"\n{REGISTRATION}", fontsize=9,
                     color=p.ink)  # fmt: skip
    return fig


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=("states", "report"))
    ap.add_argument("--config", type=Path, default=REPO / "experiments/E1_engine_gate/gpu_step_spread.yaml")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    ap.add_argument("--arms", nargs="*", help="states: only these arms")
    ap.add_argument("--root", type=Path, default=REPO / "data", help="derived/ and figures/ go under it")
    args = ap.parse_args(argv)
    cfg = SpreadConfig.from_yaml(args.config)
    key = run_key(cfg)
    out = args.root / "derived" / "gpu_step_spread" / key
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "states":
        print(yaml.safe_dump(collect_states(cfg, args.device, out, args.arms), sort_keys=False))
    else:
        report(cfg, out, key, args.root / "figures", args.config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
