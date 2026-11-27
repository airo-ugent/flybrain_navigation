"""Pilot ladder instances and the floor report (docs/04 E2; records docs/decisions/wp1-ladder-pilot.md and
docs/decisions/wp3-ladder-rungs.md).

Per tie rule of the pilot: the connectome as the identity rewire, then each rung at each seed, every
instance generated, validated, written to data/derived/ladder/<rung>/<id>/ and scored for the floor
against the identity's effective VPN-to-DN weight. Seed 0 of the listed rungs is regenerated once more
and must reproduce its frozen edge table. ``wp1``: identity, N5, N1, N3s, both tie rules, 5 seeds.
``rungs``: identity, N3c, N4, N4s, N2, N9, N9c under ties_fixed, 3 seeds; it also regenerates seed 0 of
N5, N1 and N3s (ladder/0.3, frozen) and reports the N8 lesion draws and the N6 matrix hash. ``n9-n3t``:
identity, N9 (ladder/0.4, rescaled per neuron) and N3t under ties_fixed, 3 seeds. ``regime-19``: identity,
N5, N1 and N3c under ties_fixed, seeds 0 to 18 (the docs/04 E1 item 4 pilot count; existing instances
regenerate into their own directories and must match them). ``flywire`` and ``flywire-19``: the same
rungs on FlyWire v783, seeds 0 to 2 and 0 to 18. ``e2-99``: identity, N5, N1 and N3c under ties_fixed at
docs/04 E2's registered 99 seeds (0 to 98), regenerating seed 0 of N5 against its frozen instance.
``--rungs`` and ``--seeds`` run a subset (the identity always runs, as the floor's reference) into its own
floor table, and ``--merge`` joins floor tables of one source into one (the 19-seed table gives seeds 0 to
18 of ``e2-99``, so they are not regenerated). Writes the floor table to data/derived/ladder_floor/<id>/,
figures to data/figures/WP1_ladder/<run>/ and an MLflow run in experiment "WP1-ladder". Run with::

    scripts/polite_run.sh -c 8 -m 48G -t ladder-rungs -- \\
        uv run --frozen python -I -m flybrain.ladder.run rungs
    uv run --frozen python -I -m flybrain.ladder.run e2-99 --rungs N5,N1 --seeds 19-98
    uv run --frozen python -I -m flybrain.ladder.run e2-99 --merge bdb15ae76df1d48e <id> <id>
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import os
import stat
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from flybrain.config import canonical_json, sha256_hex
from flybrain.connectome.sources import DATA_ROOT, sha256_file
from flybrain.provenance.run_card import (
    REPO_ROOT,
    RunCard,
    default_tracking_uri,
    hardware,
    log,
    log_run_card,
    plain_run_card,
)
from flybrain.viz.figures import log_figures, save_themed

from . import figure, instance, lesion, n6
from .floor import FLOOR, changed_share, effective_weight
from .flywire import load_flywire_source
from .rewire import GENERATOR_VERSION, RUNG_VERSIONS, SEEDLESS, generate
from .source import TIE_RULES, load_source
from .validate import check_role, validate

EXPERIMENT_DIR = "WP1_ladder"
MLFLOW_EXPERIMENT = "WP1-ladder"
FLOOR_ROOT = DATA_ROOT / "derived" / "ladder_floor"
E1_RUNGS = ("identity", "N5", "N1", "N3c")  # the docs/04 E1 rungs of the 19-seed and FlyWire pilots
# name: (tie rules, rungs, seeds, rungs whose seed 0 is regenerated against its frozen instance)
PILOTS = {
    "wp1": (TIE_RULES, ("identity", "N5", "N1", "N3s"), [0, 1, 2, 3, 4], ("N5", "N1", "N3s")),
    "rungs": (
        ("ties_fixed",),
        ("identity", "N3c", "N4", "N4s", "N2", "N9", "N9c"),
        [0, 1, 2],
        ("N5", "N1", "N3s", "N3c", "N4", "N4s", "N2", "N9", "N9c"),
    ),
    "n9-n3t": (("ties_fixed",), ("identity", "N9", "N3t"), [0, 1, 2], ("N9", "N3t")),
    "regime-19": (("ties_fixed",), E1_RUNGS, list(range(19)), ()),
    "flywire": (("ties_fixed",), E1_RUNGS, [0, 1, 2], ()),
    "flywire-19": (("ties_fixed",), E1_RUNGS, list(range(19)), ()),
    "e2-99": (("ties_fixed",), E1_RUNGS, list(range(99)), ("N5",)),
}
# pilots on another reconstruction; default male-cns
SOURCES = {"flywire": load_flywire_source, "flywire-19": load_flywire_source}
FLYWIRE_STAND_INS = (
    "PI decisions open, stand-ins: ties_fixed, no synapse threshold, histamine excitatory, N3c as the "
    "type-level rung with its change share beside it; signs by the docs/05 1.4 rule (PI ruling)"
)
WP1_PILOTS = ("wp1", "regime-19", "flywire", "flywire-19")
LOOM_SET = ["LPLC1", "LC16", "LPLC2", "LC4"]  # docs/01 section 5.10
LESION_DRAWS = 99
TIMING = ("generate_s", "validate_write_s", "floor_s")  # per-instance walls, not written to the floor table


def pilot(ties, rungs, seeds: list[int], regen, load) -> tuple[pd.DataFrame, dict, dict, dict]:
    """Generate, validate, write and score every instance of the source ``load(tie)``; return (floor table,
    sources, check arrays, extras: N8 and N6 for the rung pilot)."""
    rows, sources, checks, extras = [], {}, {}, {}
    for tie in ties:
        src = load(tie)
        sources[tie] = {
            "source_sha256": src.sha256(),
            **src.hashes,
            "rewirable_edges": int(src.rewirable.sum()),
        }
        log(f"{tie}: source {src.sha256()[:16]}, {src.rewirable.sum():,} rewirable of {len(src.pre):,} edges")
        ref = None
        for rung in rungs:
            run_seeds = [0] if rung in SEEDLESS else seeds
            for seed in run_seeds:
                t0 = time.time()
                inst = generate(src, rung, seed)
                t1 = time.time()
                rep = validate(src, inst)
                out = instance.write(src, inst, rep)
                t2 = time.time()
                eff = effective_weight(src, inst)
                ref = eff if rung == "identity" else ref
                share = changed_share(ref, eff)
                t3 = time.time()
                cc = rep.get("change_check", {})
                rows.append(
                    {
                        "tie_rule": tie,
                        "rung": rung,
                        "seed": seed,
                        "instance": out.name,
                        "edges_changed": rep.get("edges_changed", np.nan),
                        "synapses_changed": rep.get("synapses_changed", np.nan),
                        "vpn_output_edges_changed": rep.get("vpn_output_edges_changed", np.nan),
                        "vpn_output_synapses_changed": rep.get("vpn_output_synapses_changed", np.nan),
                        "effective_total": float(eff.sum()),
                        "changed_share": share,
                        "change_check_passed": cc.get("passed"),
                        "change_check_share": cc.get("changed", rep.get("edges_changed", np.nan)),
                        "max_changed_share": cc.get("max_changed_share", np.nan),
                        "chance_changed_share": cc.get("chance_changed_share", np.nan),
                        "change_check_role": check_role(rung),
                        "change_check_relative": cc.get("relative", np.nan),
                        "passes": inst.info.get("passes", 0),
                        "accepted_swaps_per_swappable_edge": inst.info.get(
                            "accepted_swaps_per_swappable_edge", 0.0
                        ),
                        "generate_s": t1 - t0,
                        "validate_write_s": t2 - t1,
                        "floor_s": t3 - t2,
                    }
                )
                log(
                    f"{tie} {rung} seed {seed}: {out.name}, edges changed {rows[-1]['edges_changed']:.3f}, "
                    f"changed share {share:.3f}, change check {cc} ({t3 - t0:.0f} s)"
                )
                if tie == ties[-1] and seed == run_seeds[0] and inst.groups is None:
                    checks[rung] = degree_and_weight_arrays(src, inst)
                if rung == "identity" and "N9c" in rungs:
                    extras = lesions_and_n6(src, inst)
        if tie == ties[-1]:
            for rung in regen:
                t0 = time.time()
                if not instance.directory(src, rung, 0).exists():
                    raise FileNotFoundError(f"{rung} seed 0: no frozen instance to regenerate against")
                instance.write(src, generate(src, rung, 0), {})  # refuses unless bit-identical
                log(f"{rung} seed 0 regenerated bit-identically ({time.time() - t0:.0f} s)")
    return pd.DataFrame(rows), sources, checks, extras


def lesions_and_n6(src, identity) -> dict:
    """N8: VPN type table and LESION_DRAWS matched draws for the loom set and an illustrative LPTC set;
    N6: the projection's shape and hash."""
    table = lesion.vpn_types(src, identity)
    lptc = [t for t in table["type"] if t.startswith(("HS", "VS", "H2", "LPT"))]
    out: dict = {"vpn_types": len(table), "count_tol": lesion.COUNT_TOL, "out_tol": lesion.OUT_TOL}
    for name, targets, other in (("loom", LOOM_SET, lptc), ("lptc", lptc, LOOM_SET)):
        rng = np.random.default_rng(0)
        draws, tries, failed = [], [], 0
        for _ in range(LESION_DRAWS):
            try:
                picks, k = lesion.sample(table, targets, rng, exclude=other)
            except ValueError:
                failed += 1
                continue
            draws.append(picks)
            tries.append(k)
        t = table.set_index("type")
        out[name] = {
            "targets": targets,
            "target_neurons": int(t.loc[targets, "neurons"].sum()),
            "target_out_strength": float(t.loc[targets, "out_strength"].sum()),
            "target_distance_classes": sorted({int(x) for x in t.loc[targets, "dn_distance_class"]}),
            "draws": len(draws),
            "failed": failed,
            "tries_median": float(np.median(tries)) if tries else None,
            "types_per_draw_median": float(np.median([len(d) for d in draws])) if draws else None,
            "distinct_types_drawn": len({x for d in draws for x in d}),
        }
        log(f"N8 {name}: {out[name]}")
    vpn_order = src.neurons["neuron_id"].to_numpy()[src.neurons["vpn"].to_numpy()]
    m = n6.projection(len(vpn_order), int(src.neurons["dn"].sum()), seed=0)
    out["n6"] = {"shape": list(m.shape), "seed": 0, "sha256": hashlib.sha256(m.tobytes()).hexdigest()}
    log(f"N6 projection {out['n6']}")
    return out


def degree_and_weight_arrays(src, inst) -> dict[str, np.ndarray]:
    """Core in- and out-degrees, synapse counts and in-strength factors of one instance, for the figures."""
    core = src.neurons["core"].to_numpy()
    sign = src.neurons["sign"].to_numpy()
    return {
        "in": np.bincount(inst.post, minlength=src.n)[core],
        "out": np.bincount(inst.pre, minlength=src.n)[core],
        "count": inst.count,
        "factor": inst.weight / (sign[inst.pre] * inst.count),
    }


def summary(floor: pd.DataFrame) -> list[dict]:
    """Per tie rule and rung: changed share and edges changed, whether the median clears the floor, and the
    edges-changed check with its role (a gate, or reported, not a gate: PI decision 14 of 2026-10-12)."""
    out = []
    for (tie, rung), d in floor.groupby(["tie_rule", "rung"], sort=False):
        med = float(d["changed_share"].median())
        role = check_role(rung)
        if role is not None and "change_check_passed" in d:
            passed = int(d["change_check_passed"].fillna(False).astype(bool).sum())
            role = f"{role}: passes {passed} of {len(d)}"
        out.append(
            {
                "tie_rule": tie,
                "rung": rung,
                "instances": len(d),
                "changed_share_median": med,
                "changed_share_min": float(d["changed_share"].min()),
                "changed_share_max": float(d["changed_share"].max()),
                "edges_changed_median": float(d["edges_changed"].median()),
                "synapses_changed_median": float(d["synapses_changed"].median()),
                "vpn_output_edges_changed_median": float(d["vpn_output_edges_changed"].median()),
                "floor": None
                if rung == "identity"
                else ("clears" if med >= FLOOR else "too close to the connectome to test"),
                "edges_changed_check": role,
            }
        )
    return out


def versions(rungs) -> dict:
    """{"rung_versions": ...} for rungs whose generator version differs from GENERATOR_VERSION, else {}
    (keeps the ids of earlier floor tables)."""
    v = {r: RUNG_VERSIONS[r] for r in sorted(set(rungs) & set(RUNG_VERSIONS))}
    return {"rung_versions": v} if v else {}


def subset(name: str, rungs: str | None, seeds: str | None) -> tuple[tuple, list[int]]:
    """The pilot's (rungs, seeds) narrowed by ``--rungs A,B`` and ``--seeds FIRST-LAST`` (inclusive); the
    identity stays in as the floor's reference."""
    _, all_rungs, all_seeds, _ = PILOTS[name]
    out = all_rungs
    if rungs:
        pick = set(rungs.split(","))
        if not pick <= set(all_rungs):
            raise ValueError(f"{name}: rungs {sorted(pick - set(all_rungs))} are not in the pilot")
        out = tuple(r for r in all_rungs if r == "identity" or r in pick)
    picked = all_seeds
    if seeds:
        first, last = (int(x) for x in seeds.split("-"))
        picked = [s for s in all_seeds if first <= s <= last]
        if picked != list(range(first, last + 1)):
            raise ValueError(f"{name}: seeds {seeds} are not all in the pilot")
    return out, picked


def merge(dirs: list[Path], rungs) -> tuple[pd.DataFrame, dict]:
    """One floor table from several of one source (rows ordered by ``rungs``, then seed); an instance in
    more than one must agree on every column; returns (floor table, sources)."""
    tables, sources, rung_versions = [], None, versions(rungs).get("rung_versions")
    for d in dirs:
        doc = yaml.safe_load((d / "manifest.yaml").read_text(encoding="utf-8"))
        if doc["generator"] != GENERATOR_VERSION or doc.get("rung_versions") != rung_versions:
            raise ValueError(
                f"{d.name}: generator {doc['generator']} with rung versions {doc.get('rung_versions')}"
                " is not this pilot's"
            )
        if sources is not None and doc["sources"] != sources:
            raise ValueError(f"{d.name}: another source than {dirs[0].name}")
        sources = doc["sources"]
        tables.append(pq.read_table(d / "floor.parquet").to_pandas())
    floor = pd.concat(tables, ignore_index=True)
    floor = floor[floor["rung"].isin(rungs)]
    if len(floor.drop_duplicates(subset="instance")) != len(floor.astype(str).drop_duplicates()):
        raise ValueError("an instance has differing rows in the floor tables")
    floor = floor.drop_duplicates(subset="instance")
    order = floor["rung"].map({r: i for i, r in enumerate(rungs)})
    floor = floor.assign(_o=order).sort_values(["_o", "tie_rule", "seed"]).drop(columns="_o")
    return floor.reset_index(drop=True), sources


def write_floor(floor: pd.DataFrame, sources: dict, summ: list[dict], extras: dict) -> Path:
    """Write the floor table and its manifest to FLOOR_ROOT/<id>, the id hashed from generator, sources and
    instances (so a merge of one table reproduces its id); return the directory."""
    doc = {
        "schema": "ladder-floor/0.1",
        "generator": GENERATOR_VERSION,
        **versions(floor["rung"]),
        "sources": sources,
        "instances": sorted(floor["instance"]),
    }
    out = FLOOR_ROOT / sha256_hex(canonical_json(doc))[:16]
    out.mkdir(parents=True, exist_ok=True)
    table = floor.drop(columns=list(TIMING), errors="ignore")  # a merged table has none
    path = out / "floor.parquet"
    if path.exists():
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    pq.write_table(pa.Table.from_pandas(table, preserve_index=False), path, compression="zstd")
    manifest = {
        **doc,
        "floor": FLOOR,
        "summary": summ,
        **({"n8_n6": extras} if extras else {}),
        "built_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "files": {"floor.parquet": sha256_file(path)},
    }
    (out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    return out


def run_card(run: str, name: str, sources: dict, floor_dir: Path, rungs, seeds, extra: dict) -> RunCard:
    """The run card of pilot ``name`` for the rungs and seeds run; ``extra`` adds keys (a merge's)."""
    ties, _, _, regen = PILOTS[name]
    cfg = {
        "run_id": run,
        "paper": "A",
        "experiment": "E2",
        "work_package": "WP1" if name in WP1_PILOTS else "WP3",
        "step": f"pilot ladder instances ({', '.join(rungs)}) and the interpretability floor (docs/04 E2)",
        "pilot": name,
        "generator": GENERATOR_VERSION,
        **versions(rungs),
        "rungs": list(rungs),
        "seeds": seeds,
        "regenerated": list(regen),
        "tie_rules": list(ties),
        "floor": FLOOR,
        "sources": sources,
        "floor_dir": floor_dir.name,
        **({"dataset": "flywire v783", "stand_ins": FLYWIRE_STAND_INS} if name in SOURCES else {}),
        **extra,
    }
    card = plain_run_card(
        cfg, engine="none (graph only)", task="WP1 ladder pilot and floor report (graph only)"
    )
    # the CPUs visible and the thread cap (polite_run sets it)
    cpus, threads = len(os.sched_getaffinity(0)), os.environ.get("OMP_NUM_THREADS")
    card.provenance.hardware = hardware(f"{cpus} CPUs visible, OMP_NUM_THREADS {threads}")
    return card


KEEPS = {
    "identity": "the connectome",
    "N2": "every edge",
    "N5": "each sign's receivers",
    "N9": "block edge counts",
}
COUNTS = {"identity": "the source's", "N2": "permuted", "N5": "permuted", "N9": "block means"}


def caption(rungs, phrase: dict, default: str) -> str:
    """'A, B: phrase; C: other' for the rungs in order, grouped by their phrase."""
    groups: dict[str, list[str]] = {}
    for r in rungs:
        groups.setdefault(phrase.get(r, default), []).append(r)
    return "; ".join(f"{', '.join(rs)}: {ph}" for ph, rs in groups.items())


def figures(floor: pd.DataFrame, checks: dict, run: str, tie: str, seed: int) -> list[Path]:
    """The changed-share figure, and the degree and weight checks of ``seed`` when ``checks`` has them."""
    kw = {"experiment": EXPERIMENT_DIR, "run": run}
    paths = save_themed(figure.changed_share, floor, name="changed_share", **kw)
    if not checks:
        return paths
    deg = [(f"{k}-degree, rewirable core edges", {r: a[k] for r, a in checks.items()}) for k in ("in", "out")]
    keeps = caption(checks, KEEPS, "every degree per sign")
    paths += save_themed(
        figure.ccdf_panels,
        deg,
        name="degrees",
        title=f"Degree check, seed {seed} ({tie}), kept: {keeps}",
        **kw,
    )
    wt = [
        ("synapse count per rewired edge", {r: a["count"] for r, a in checks.items()}),
        ("in-strength factor per edge (weight / sign x count)", {r: a["factor"] for r, a in checks.items()}),
    ]
    counts = caption(checks, COUNTS, "travel with their edges")
    one = {r: "1" for r, a in checks.items() if np.allclose(a["factor"], 1)}
    factor = caption(checks, one, "restores in-strength per sign")
    paths += save_themed(
        figure.ccdf_panels,
        wt,
        name="weights",
        title=f"Weight check, seed {seed} ({tie}). Counts: {counts}. Factor: {factor}",
        **kw,
    )
    return paths


def log_mlflow(
    card: RunCard, floor: pd.DataFrame, summ: list[dict], floor_dir: Path, paths: list[Path]
) -> str:
    """Log the run card, the summary metrics, the figures and the floor table to MLflow; return the run id."""
    import mlflow

    run_id = log_run_card(card, experiment_name=MLFLOW_EXPERIMENT)
    client = mlflow.MlflowClient(tracking_uri=default_tracking_uri())
    for s in summ:
        for k in ("changed_share_median", "edges_changed_median", "synapses_changed_median"):
            client.log_metric(run_id, f"{s['rung']}.{s['tie_rule']}.{k}", s[k])
    if "generate_s" in floor:  # a merged table has none
        client.log_metric(run_id, "wall_s", float(floor[list(TIMING)].sum().sum()))
    client.set_tag(run_id, "floor_dir", floor_dir.name)
    log_figures(paths, run_id, client=client)
    for name in ("floor.parquet", "manifest.yaml"):
        client.log_artifact(run_id, str(floor_dir / name), artifact_path="floor")
    return run_id


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pilot", nargs="?", choices=sorted(PILOTS), default="wp1")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--rungs", help="comma-separated subset of the pilot's rungs (the identity always runs)")
    ap.add_argument("--seeds", help="FIRST-LAST, an inclusive subset of the pilot's seeds")
    ap.add_argument("--merge", nargs="+", metavar="FLOOR_ID", help="join these floor tables, run nothing")
    args = ap.parse_args(argv)
    t0 = time.time()
    wp = "wp1" if args.pilot in WP1_PILOTS else "wp3"
    name = "wp1-ladder" if args.pilot == "wp1" else f"{wp}-ladder-{args.pilot}"
    ties, rungs, seeds, regen = PILOTS[args.pilot]
    if args.merge:
        name += "-merged"
        floor, sources = merge([FLOOR_ROOT / d for d in args.merge], rungs)
        checks, extras, seeds = {}, {}, sorted({int(s) for s in floor["seed"]})
        extra = {"merged_from": list(args.merge), "regenerated": []}
    else:
        rungs, seeds = subset(args.pilot, args.rungs, args.seeds)
        name += "".join(f"-{r}" for r in rungs[1:]) if args.rungs else ""
        name += f"-s{args.seeds}" if args.seeds else ""
        floor, sources, checks, extras = pilot(
            ties, rungs, seeds, regen, SOURCES.get(args.pilot, load_source)
        )
        extra = {}
    run = f"{name}-{_dt.datetime.now():%Y%m%d-%H%M}"
    summ = summary(floor)
    floor_dir = write_floor(floor, sources, summ, extras)
    card = run_card(run, args.pilot, sources, floor_dir, rungs, seeds, extra)
    card.write(REPO_ROOT / "data" / "figures" / EXPERIMENT_DIR / run / "run_card.yaml")
    paths = figures(floor, checks, run, ties[-1], seeds[0])
    print(yaml.safe_dump(summ, sort_keys=False))
    log(f"floor table {floor_dir}; {len(paths)} figure files; wall {time.time() - t0:.0f} s")
    if not args.no_mlflow:
        log(f"MLflow experiment {MLFLOW_EXPERIMENT}, run {log_mlflow(card, floor, summ, floor_dir, paths)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
