"""Per-instance scale factors on the D1 loom pathway, fitted on D1 stimuli only: a smoke, not the registration
(PI decision 27; docs/01 5.9, docs/04 1.3; record docs/decisions/wp1-d1-scale-factors.md).

    export PATH=$HOME/.local/bin:$PATH
    scripts/polite_run.sh -c 6 -m 48G -g 0 -t d1-scale-fit -- uv run --frozen --extra frontend python -I \\
        scripts/fit_d1_scale_factors.py --config experiments/D1_gates/scale_factors_fit.yaml

The procedure ([design], proposed to the PI; registered only with the note). Every instance, the connectome
included, gets the same procedure and budget. One factor per named cell type multiplies every synaptic input
onto that type's core neurons (scripts/run_d1_gates.py ``type_gain``: incoming core weights and, for VPNs,
the front-end current). The factors are set one type at a time in the config's order (upstream first), each
over the coarse ``grid`` with the others held (types already set at their value, the rest at 1). The
objective is the type's own gate criterion, as a slack that is >= 0 exactly when the criterion is met, on
the loom set (loom, recede, translate, dim) of the fitting half: trials 0 to ``trials`` - 1, whose initial
states are those of the gate run's first trials. The largest slack wins; ties go to the factor nearest 1 on
a log scale, then to the lower one. A one-point grid [1] is the identity. The gate rerun
(scripts/run_d1_gates.py with ``scale_factors``) scores its other trials as the verdict half, so the fit
never scores itself. No task data, no twin streams, no panoramas: gate (d) is not in the objective, and the
rerun reports it. Model time throughout (s = 1).

Outputs: data/derived/D1_scale_factors/<hash>/ (factors.yaml, fit.yaml, manifest.yaml, run_card.yaml) and
MLflow experiment "D1-gates".
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import Field, model_validator

from flybrain.config import RunConfig, canonical_json
from flybrain.connectome.malecns import load_malecns
from flybrain.core.operating_point import core_neurons
from flybrain.frontend.eye_sampler import base_cameras, eye_tangent_frame, render
from flybrain.frontend.flyvis_wrapper.lattice import LATTICE
from flybrain.frontend.flyvis_wrapper.stimuli import GREY
from flybrain.frontend.stimuli import D1StimulusConfig, build_set
from flybrain.interfaces import input_map as im
from flybrain.provenance.run_card import REPO_ROOT, build_run_card, log, mlflow_run

_spec = importlib.util.spec_from_file_location("run_d1_gates", Path(__file__).with_name("run_d1_gates.py"))
d1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d1)

DERIVED = REPO_ROOT / "data" / "derived" / "D1_scale_factors"
SMOKE = "smoke, not the registration: PI decision 27 of 2026-10-13; procedure and grid a [design] proposal"
#: Each type's gate readout (docs/04 E1 rows (b) and (c)), the type's objective.
READOUT = {"LPLC2": "LPLC2_R", "LC4": "LC4_R", "DNp01": "DNp01_R", "MDN": "MDN"}


class FitConfig(RunConfig):
    """experiments/D1_gates/scale_factors_fit.yaml."""

    trials: int = Field(ge=2)  # the fitting half: trials 0 to trials - 1 of the gate run
    stimuli_config: str
    supersample: int = Field(ge=1)
    input_map: str
    input_map_anatomy: str = Field(pattern=r"^[0-9a-f]{64}$")
    input_map_calibration: str = Field(pattern=r"^[0-9a-f]{64}$")
    weights_variant: str
    instances: list[str] = Field(min_length=1)
    device: Literal["cpu", "cuda"] = "cpu"
    max_rows: int = Field(default=120, ge=1)
    gain_mv: float = Field(gt=0)
    drive: Literal["constant", "poisson"] = "constant"
    drive_mv: float = 0.0
    drive_hz: float = Field(default=0.0, ge=0)
    kick_frac: float | None = Field(default=None, gt=0)  # as GatesConfig (PI decision 58)
    warmup_ms: float = Field(ge=0)
    baseline_ms: float = Field(gt=0)
    g_fe: float = Field(gt=0)
    types: list[str] = Field(min_length=1)  # fitting order
    grid: list[float] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self):
        if len(set(self.types)) < len(self.types) or not set(self.types) <= set(READOUT):
            raise ValueError(f"types must be distinct, among {list(READOUT)}")
        if 1.0 not in self.grid or min(self.grid) <= 0 or sorted(set(self.grid)) != self.grid:
            raise ValueError("grid must be ascending, distinct, positive and hold 1")
        return self


def slack(bc: dict[str, Any], readout: str) -> float:
    """The gate criterion's slack for one readout of ``gate_b_c``: >= 0 exactly when it is met. Gate (b):
    share of trials above every control minus 0.8. Gate (c): the smaller of the loom's raised share minus
    0.8 and 0.1 minus the largest control's raised share."""
    if readout in ("LPLC2_R", "LC4_R"):
        return bc[readout]["all"] - d1.GATE_B_MIN
    f = bc[readout]["baseline"]["raised_fraction"]
    loom = next(v for n, v in f.items() if "_loom_" in n)
    ctrl = max(v for n, v in f.items() if "_loom_" not in n)
    return min(loom - d1.GATE_C_LOOM_MIN, d1.GATE_C_CTRL_MAX - ctrl)


def scores(bc: dict[str, Any], types: list[str]) -> dict[str, Any]:
    """The fitting-half record of one evaluation: each type's slack and its readout's gate statistic."""
    stat = {}
    for t in types:
        e = bc[READOUT[t]]
        b = e.get("baseline")
        stat[READOUT[t]] = (
            {"above_every_control": e["all"], "above_each": e["each"]} if b is None
            else {"raised_fraction": b["raised_fraction"], "margin_hz": b["margin_hz"]}
        )  # fmt: skip
    return {"slack": {t: slack(bc, READOUT[t]) for t in types}, "gate": stat}


def fit(
    types: list[str], grid: list[float], evaluate: Callable[[dict[str, float]], dict[str, Any]]
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """One pass over ``types`` in order, each over ``grid`` with the others held; ``evaluate(factors)`` is
    ``gate_b_c`` on the fitting half. Returns the factors and one row per distinct evaluation."""
    factors = dict.fromkeys(types, 1.0)
    seen: dict[tuple[float, ...], dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for t in types:
        rank = {}
        for v in grid:
            fs = {**factors, t: v}
            key = tuple(fs.values())
            if key not in seen:
                seen[key] = evaluate(fs)
                rows.append({"stage": t, "factors": fs, **scores(seen[key], types)})
            rank[v] = (slack(seen[key], READOUT[t]), -abs(math.log(v)), -v)
        factors[t] = max(rank, key=rank.get)
    return factors, rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "experiments/D1_gates/scale_factors_fit.yaml")
    args = ap.parse_args(argv)
    cfg = FitConfig.from_yaml(args.config)
    scfg = D1StimulusConfig.from_yaml(REPO_ROOT / cfg.stimuli_config)

    m = im.load(
        REPO_ROOT / cfg.input_map,
        expect_anatomy=cfg.input_map_anatomy,
        expect_calibration=cfg.input_map_calibration,
    )
    cams = base_cameras()
    if canonical_json([c.calibration_dict() for c in cams]) != canonical_json(
        m.components["cameras"].record["cameras"]
    ):
        raise SystemExit("the base cameras differ from the input map's calibration")
    stims = {n: s for n, s in build_set(scfg).items() if s.params["gate"] == "b"}  # the loom set

    from flybrain.frontend.flyvis_wrapper.model import FlyvisFrontEnd

    fe = FlyvisFrontEnd.load(cfg.device)
    op = im.VpnCurrentOperator.from_map(m, fe.cell_types)
    act0 = fe.run(np.full((2, 1, LATTICE.n_columns), GREY, dtype=np.float32)).data[:, 0]
    grey = d1.grey_current(op, None, act0)
    centre = m.directions().dirs[0, LATTICE.central_index]
    sm = m.sampler()
    cols, _ = d1.world_columns(
        stims, eye_tangent_frame(centre, "R"), lambda sc: sm.sample(render(sc, cams, cfg.supersample))
    )
    cur = {n: d1.held(d1.front_end(fe, op, {}, cols[n], act0)[0]["no-units"], grey) for n in stims}

    graph = load_malecns(variant=cfg.weights_variant)
    core = core_neurons(graph)
    sources: dict[str, Any] = {"male-cns": dict(graph.sources)}
    del graph
    core_ids = pd.Index(core["neuron_id"])
    vpn_idx = core_ids.get_indexer(op.vpn_ids)
    groups = d1.group_index(m, core_ids)
    sources |= {
        "input_map": {"path": cfg.input_map, **m.hashes()},
        "flyvis": im.flyvis_identity(),
        "stimuli_config_sha256": scfg.config_hash(),
        "instances": {
            p: {k: d[k] for k in ("rung", "seed", "generator", "source_sha256", "edges_content_sha256")}
            for p in cfg.instances
            for d in [yaml.safe_load((REPO_ROOT / p / "manifest.yaml").read_text())]
        },
    }
    card = build_run_card(cfg)
    key = canonical_json(
        {"config": cfg.model_dump(mode="json"), "sources": sources,
         "git": [card.provenance.git_sha, card.provenance.git_dirty]}
    )  # fmt: skip
    h = hashlib.sha256(key.encode()).hexdigest()[:16]
    run = f"{cfg.run_id}-{h}"
    out = DERIVED / h
    out.mkdir(parents=True, exist_ok=False)
    manifest = {"config": str(args.config), "config_hash": card.provenance.config_hash, "sources": sources}
    (out / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    card.write(out / "run_card.yaml")
    client, run_id = mlflow_run(d1.MLFLOW_EXPERIMENT, run, {**card.tags(), "smoke": "true"})
    log(f"run {run}: {out}; MLflow run {run_id}")

    loom_names = {k: next(n for n in stims if n.startswith(f"bc_{k}_")) for k in d1.LOOM_SET}
    onset = stims[loom_names["loom"]].onset_frame
    base = round(cfg.baseline_ms / d1.FRAME_MS)
    factors: dict[str, dict[str, float]] = {}
    evaluations: dict[str, list[dict[str, Any]]] = {}
    try:
        for path in cfg.instances:
            inst, wi = d1.instance_label(path, core)
            t0 = time.perf_counter()

            def evaluate(fs: dict[str, float], inst=inst, wi=wi) -> dict[str, Any]:
                gain = d1.type_gain(core["type"], fs)
                g = gain[vpn_idx].astype(np.float32)
                r, _, secs = d1.run_set(
                    d1.scaled_weights(wi, gain), {n: x * g for n, x in cur.items()},
                    list(loom_names.values()), cfg.g_fe, groups, vpn_idx, cfg, f"{inst} {fs}",
                )  # fmt: skip
                bc = d1.gate_b_c(r, loom_names, onset, base)
                sl = {t: round(slack(bc, READOUT[t]), 3) for t in cfg.types}
                log(f"{inst} {fs}: slack {sl}, {secs:.0f} s")
                return bc

            factors[path], evaluations[path] = fit(cfg.types, cfg.grid, evaluate)
            log(f"{inst}: factors {factors[path]} in {time.perf_counter() - t0:.0f} s")
            for t, f in factors[path].items():
                client.log_metric(run_id, f"{inst}.{t}", f)
            del wi
    except BaseException:
        client.set_terminated(run_id, status="FAILED")
        raise

    doc = {
        "status": SMOKE,
        "run": run,
        "mlflow_run_id": run_id,
        "point": {k: getattr(cfg, k) for k in d1.POINT_FIELDS} | {"g_fe_grid": [cfg.g_fe]},
        "fit_trials": cfg.trials,
        "types": cfg.types,
        "grid": cfg.grid,
        "factors": factors,
    }
    (out / "factors.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    (out / "fit.yaml").write_text(
        yaml.safe_dump({"status": SMOKE, "fitting_half": evaluations}, sort_keys=False), encoding="utf-8"
    )
    for f in ("factors.yaml", "fit.yaml", "manifest.yaml", "run_card.yaml"):
        client.log_artifact(run_id, str(out / f))
    client.set_terminated(run_id, status="FINISHED")
    log(f"done: {out / 'factors.yaml'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
