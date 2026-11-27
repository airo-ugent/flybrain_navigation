"""Pydantic schemas for experiment YAML (docs/06 sections 2.1 and 6).

Configs are YAML validated here; each resolved config is hashed as SHA-256 of its canonical JSON
(docs/06 section 6).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

Engine = Literal["torch_csr", "genn", "brian2_reference"]
# The GPU step of torch_csr (docs/decisions/wp1-deterministic-step.md): "compiled" (torch.compile, a run to
# run spread from the atomic scatter-add) or "deterministic" (not compiled, deterministic algorithms on:
# bit-identical across repeats and batch shapes; PI decision 3 of 2026-10-12). The CPU step is one for both.
Step = Literal["compiled", "deterministic"]


def canonical_json(data: Any) -> str:
    """Canonical JSON: sorted keys, no whitespace, UTF-8 kept, NaN and infinity refused."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _check_set_names(owner: str, names: list[str], uses: dict[str, list[str]], sets) -> None:
    """Unique ``names`` (of ``owner`` entries) and every set each one uses (``uses``) among ``sets``."""
    if len(set(names)) != len(names):
        raise ValueError(f"{owner} names must be unique")
    for name, keys in uses.items():
        unknown = [k for k in keys if k not in sets]
        if unknown:
            raise ValueError(f"{owner} {name}: unknown neuron sets {unknown}")


# fields added after configs were stored, left out of a dump at these values (RunConfig._dump)
_LATER_DEFAULTS = {
    "step": "compiled", "scale_factors": None, "replay_s": None, "kick_frac": None, "kick_fracs": None
}  # fmt: skip


class RunConfig(_Strict):
    """Minimal run config: identity, seed and engine timing."""

    run_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9._-]+$")
    paper: Literal["A", "B", "C", "D"]
    experiment: str = Field(min_length=1, description="docs/04 experiment id, e.g. E1")
    seed: int = Field(ge=0)
    engine: Engine
    dt: float = Field(gt=0, description="integration step in ms")
    step: Step = Field(default="compiled", description="the GPU step of the engine (cuda only)")

    @model_serializer(mode="wrap")
    def _dump(self, handler):
        """Fields added later are left out of the dump at their default, so configs that predate them keep
        their hash and keys: the compiled step, and a subclass's unset ``scale_factors`` (GatesConfig),
        ``replay_s`` (PilotConfig) and sub-threshold kick (``kick_frac`` or ``kick_fracs``; None: Shiu's). A
        subclass with its own model serializer replaces this one and must drop them too."""
        data = handler(self)
        if isinstance(data, dict):
            for k, default in _LATER_DEFAULTS.items():
                if k in data and data[k] == default:
                    del data[k]
        return data

    def canonical_json(self) -> str:
        return canonical_json(self.model_dump(mode="json"))

    def config_hash(self) -> str:
        """SHA-256 of the canonical JSON of the resolved config."""
        return sha256_hex(self.canonical_json())

    @classmethod
    def from_yaml(cls, path: str | Path) -> RunConfig:
        with open(path, encoding="utf-8") as fh:
            return cls.model_validate(yaml.safe_load(fh))


# E1 Shiu replication (docs/04 E1 item 1) ------------------------------------------------------------


class E1Condition(_Strict):
    """One registered stimulation condition of the Shiu et al. 2024 replication.

    ``stimulate`` maps a neuron-set name (keys of ``E1ShiuConfig.neuron_sets``) to a Poisson rate in Hz;
    every neuron in those sets gets an independent Poisson drive (Shiu ``poi``, refractory-free targets).
    ``readout`` names neuron sets whose rates are reported. ``reference`` is an optional published Shiu
    output (a spike parquet under the pinned Shiu commit) for a descriptive comparison.
    """

    name: str = Field(min_length=1, pattern=r"^[A-Za-z0-9._-]+$")
    stimulate: dict[str, float] = Field(min_length=1)
    readout: list[str] = Field(min_length=1)
    sign_source: Literal["loader", "shiu_table"] = "loader"
    reference: str | None = Field(default=None, description="path relative to the Shiu commit directory")
    reference_rate_hz: float | None = Field(default=None, ge=0, description="stimulus rate of the reference")


class E1ShiuConfig(RunConfig):
    """E1 Shiu replication on FlyWire v783 with one engine (docs/04 E1 item 1, docs/06 section 8)."""

    dataset: Literal["flywire_v783"] = "flywire_v783"
    shiu_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    t_run_ms: float = Field(gt=0, description="trial length in model ms (Shiu: 1000)")
    n_trials: int = Field(ge=1, description="trials per condition for a smoke run")
    n_trials_full: int = Field(ge=1, description="trials per condition for the registered run (docs/04: 30)")
    full_trials: bool = False
    workers: int = Field(ge=1, description="trials run in parallel, one process each")
    codegen_target: Literal["numpy", "cython"] = "numpy"
    progress_chunk_ms: float = Field(gt=0, description="model time per progress line")
    active_hz: float = Field(gt=0, description="rate at or above which a neuron counts as active")
    neuron_sets: dict[str, list[int]] = Field(min_length=1)
    conditions: list[E1Condition] = Field(min_length=1)

    @property
    def trials(self) -> int:
        return self.n_trials_full if self.full_trials else self.n_trials

    @model_validator(mode="after")
    def _check_conditions(self) -> E1ShiuConfig:
        uses = {c.name: [*c.stimulate, *c.readout] for c in self.conditions}
        _check_set_names("condition", [c.name for c in self.conditions], uses, self.neuron_sets)
        for c in self.conditions:
            if any(r < 0 for r in c.stimulate.values()):
                raise ValueError(f"condition {c.name}: negative rate")
        if any(len(v) == 0 for v in self.neuron_sets.values()):
            raise ValueError("neuron sets must not be empty")
        return self


# E1 Shiu predictions (docs/04 E1 "fraction reproduced on v783") ---------------------------------------

Call = Literal["up", "down", "none"]


class PredictionScoring(_Strict):
    test: str
    alpha: float


class IdMapping(_Strict):
    """A v630 id replaced by its v783 id (connectivity fingerprint, accepted at cosine >= 0.95)."""

    v783: int
    cosine: float
    second_cosine: float


class RejectedMapping(_Strict):
    """A v630 id whose best v783 candidate was not accepted; recorded, not used."""

    best: int
    cos: float
    second_cos: float
    partners_v630: int


class SourcedNeuronSet(_Strict):
    source: str
    ids: list[int]


class PredictionCondition(_Strict):
    """Poisson drive (set name -> Hz; empty: rest) with the outgoing synapses of ``silence`` zeroed."""

    name: str = Field(min_length=1)
    stimulate: dict[str, float]
    silence: list[str] = []


class ShiuModelCall(_Strict):
    call: Call
    correct: bool
    value: str | None = None


class Prediction(_Strict):
    """One tested prediction: ``readout`` in ``condition`` against ``base_readout`` in ``baseline``."""

    id: str
    location: str
    claim: str
    condition: str
    readout: str
    baseline: str
    baseline_readout: str | None = None
    expect: Call
    experiment: str
    shiu_v630: ShiuModelCall
    verify: list[str] = []
    up_hz: float = 0.0
    down_ratio: float | None = None
    down_hz: float | None = None

    @property
    def base_readout(self) -> str:
        return self.baseline_readout or self.readout


class ShiuPredictions(_Strict):
    """Shiu's 164 tested predictions and their conditions, as in experiments/E1_engine_gate."""

    scoring: PredictionScoring
    id_map_v630_to_v783: dict[int, IdMapping]
    id_map_rejected: dict[int, RejectedMapping]
    neuron_sets: dict[str, SourcedNeuronSet]
    conditions: list[PredictionCondition]
    predictions: list[Prediction] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_names(self) -> ShiuPredictions:
        sets, conds = self.neuron_sets, {c.name for c in self.conditions}
        uses = {c.name: [*c.stimulate, *c.silence] for c in self.conditions}
        _check_set_names("condition", [c.name for c in self.conditions], uses, sets)
        for q in self.predictions:
            if q.condition not in conds or q.baseline not in conds:
                raise ValueError(f"{q.id}: unknown condition")
            if q.readout not in sets or q.base_readout not in sets:
                raise ValueError(f"{q.id}: unknown readout set")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> ShiuPredictions:
        with open(path, encoding="utf-8") as fh:
            return cls.model_validate(yaml.safe_load(fh))

    def select(self, first: int | None = None) -> tuple[list[Prediction], list[PredictionCondition]]:
        """The first ``first`` predictions (all when None) and the conditions they use, in file order."""
        preds = self.predictions[:first] if first else self.predictions
        used = {n for q in preds for n in (q.condition, q.baseline)}
        return preds, [c for c in self.conditions if c.name in used]

    def v783_neuron_sets(self) -> dict[str, list[int]]:
        """Neuron sets with Shiu's v630 ids replaced by their mapped v783 ids where the id changed."""
        m = self.id_map_v630_to_v783
        return {k: [m[i].v783 if i in m else i for i in s.ids] for k, s in self.neuron_sets.items()}
