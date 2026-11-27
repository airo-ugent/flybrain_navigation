"""The frozen, hashed input map: build, split, freeze, load (docs/05 section 1.4; docs/06 principle 5).

The input map holds every point where the core meets the outside, hashed (SHA-256) in two parts:

- **anatomy**, shared by every rung, lesion and control, derived once from the male-cns v1.0 anatomy: the
  flyvis member, column directions, sampling kernel, the frozen VPN interface, the column-to-VPN map
  behind the VPN currents (docs/05 2.5), the added-unit neurons, the DN pool and a named placeholder for
  every item not built yet (its reason, needs and stand-in; never a silent fill);
- **calibration**, private (docs/06 section 2.2): cameras, body masks, W and one W per lost camera
  (docs/05 2.8). Only its hash is published.

:func:`build` assembles the components, :func:`split` partitions them by :data:`COMPONENT_PARTS`,
:func:`freeze` writes ``data/derived/input_map/<id>/`` with ``input_map.yaml`` and :func:`load`
recomputes every hash and refuses any mismatch. Tables hash by content (independent of Parquet), arrays
as little-endian bytes with names, dtypes and shapes, W by :meth:`SamplerMatrix.sha256`; a component as
the canonical JSON of (name, part, kind, record, content hash), a part as that of its components'
hashes. Build times and paths are not hashed. Record: docs/decisions/wp3-input-map-freeze.md.

:class:`FrontEndChain` runs four fisheye images -> eye sampler -> flyvis -> VPN currents I_k / g_fe;
``python -m flybrain.interfaces.input_map`` freezes the real map, runs and times the chain on a
synthetic rotating panorama, writes figures and logs an MLflow run.

The eye-map directions and the W built from them derive from the GPL-3.0 eye map: they live only under
``data/derived/input_map/`` and are regenerated at run time, never committed (docs/06 principle 3).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import itertools
import json
import os
import shutil
import stat
import time
import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sp
import yaml

from flybrain.config import canonical_json, sha256_hex
from flybrain.connectome import malecns
from flybrain.connectome.sources import DATA_ROOT, record_sources, sha256_file
from flybrain.frontend.eye_sampler.camera import CAMERA_IDS, FisheyeCamera, base_cameras, eye_origin
from flybrain.frontend.eye_sampler.directions import EYES, EyeDirections, default_directions
from flybrain.frontend.eye_sampler.sampler import SAMPLER_VERSION, SamplerMatrix, SamplerParams, build_sampler
from flybrain.frontend.flyvis_wrapper import pin as flyvis_pin
from flybrain.frontend.flyvis_wrapper.lattice import LATTICE
from flybrain.frontend.vpn_interface import rf_bins
from flybrain.frontend.vpn_interface.build import DERIVED_ROOT as VPN_ROOT
from flybrain.frontend.vpn_interface.build import content_hash
from flybrain.frontend.vpn_interface.build import verify as verify_interface
from flybrain.frontend.vpn_interface.types import (
    ADDED_UNIT_FAMILIES,
    DN_SUPERCLASSES,
    EXTRA_TARGETS,
    H3_TARGETS,
    malecns_flyvis_map,
    type_family,
)

INPUT_MAP_SCHEMA = "input-map/0.1"
DERIVED_ROOT = DATA_ROOT / "derived" / "input_map"
DEG_PER_FRAME = 1.0  # panorama rotation per frame of the chain demo
FRAMES = 50  # frames of the chain demo
POOLED = -1  # column index meaning "mean over the flyvis type's columns in that eye" (placeholder rule)

Part = Literal["anatomy", "calibration"]
Kind = Literal["record", "table", "arrays", "sampler", "placeholder"]


class InputMapMismatch(ValueError):
    """A frozen input map does not match its recorded or expected hashes; the run must not start."""


# -- the split rule ---------------------------------------------------------------------------------------

# docs/05 1.4 and docs/06 section 2.2: which part every component belongs to. Unknown names are refused.
COMPONENT_PARTS: dict[str, Part] = {
    # anatomy: shared by every rung, derived once from the original anatomy
    "anatomy_sources": "anatomy",
    "flyvis_member": "anatomy",
    "column_directions": "anatomy",
    "sampling_kernel": "anatomy",
    "vpn_interface": "anatomy",
    "vpn_neurons": "anatomy",
    "column_to_vpn": "anatomy",
    "added_unit_neurons": "anatomy",
    "dn_pool": "anatomy",
    "release_nonlinearity": "anatomy",
    # anatomy placeholders (docs/05 items that need data or decisions this sprint lacks)
    "receptive_field_bins": "anatomy",
    "added_unit_parameters": "anatomy",
    "column_assignment": "anatomy",
    "g_fe": "anatomy",
    "encoder_targets": "anatomy",
    "x3_x4_targets": "anatomy",
    "ro_bio_types": "anatomy",
    "core_neuron_classes": "anatomy",
    "lesion_exclusion_set": "anatomy",
    "task_subgraph": "anatomy",
    "timing_constants": "anatomy",
    # calibration: private, discloses the sensor layout
    "calibration_sources": "calibration",
    "cameras": "calibration",
    "body_masks": "calibration",
    "sampler_W": "calibration",
    **{f"sampler_W_lost_{k}": "calibration" for k in CAMERA_IDS},
}


# -- hashing ----------------------------------------------------------------------------------------------


def _jsonable(record: dict[str, Any]) -> dict[str, Any]:
    """The record as plain JSON types (tuples to lists); refuses NaN and non-JSON values."""
    return json.loads(canonical_json(record))


def arrays_sha256(arrays: dict[str, np.ndarray]) -> str:
    """SHA-256 over named arrays: name, dtype, shape and little-endian bytes, names sorted."""
    h = hashlib.sha256()
    for name in sorted(arrays):
        a = np.asarray(arrays[name])
        if a.dtype == bool:
            a = a.astype(np.uint8)
        a = np.ascontiguousarray(a.astype(a.dtype.newbyteorder("<")))
        h.update(f"{name}:{a.dtype.str}:{list(a.shape)}\n".encode())
        h.update(a.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class Component:
    """One item of the input map: a hashed record plus an optional payload (table, arrays or W)."""

    name: str
    part: Part
    kind: Kind
    record: dict[str, Any]
    payload: pd.DataFrame | dict[str, np.ndarray] | SamplerMatrix | None = field(default=None, compare=False)

    def content_sha256(self) -> str | None:
        if self.kind == "table":
            return content_hash(self.payload, tuple(self.payload.columns))
        if self.kind == "arrays":
            return arrays_sha256(self.payload)
        if self.kind == "sampler":
            return self.payload.sha256()
        return None

    def sha256(self) -> str:
        doc = {
            "name": self.name,
            "part": self.part,
            "kind": self.kind,
            "record": self.record,
            "content": self.content_sha256(),
        }
        return sha256_hex(canonical_json(doc))


def _normalise_strings(df: pd.DataFrame) -> pd.DataFrame:
    """String columns as object arrays with None for missing (pandas' string dtype reads NaN back)."""
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object or isinstance(out[c].dtype, pd.StringDtype):
            v = out[c].astype(object)
            out[c] = pd.Series(np.where(v.isna(), None, v), index=out.index, dtype=object)
    return out


def component(name: str, kind: Kind, record: dict[str, Any], payload: Any = None) -> Component:
    if name not in COMPONENT_PARTS:
        raise KeyError(f"{name!r} is not a registered input-map component (COMPONENT_PARTS)")
    if kind == "table":
        payload = _normalise_strings(payload.reset_index(drop=True))
    return Component(name, COMPONENT_PARTS[name], kind, _jsonable(record), payload)


def placeholder(name: str, *, docs: str, reason: str, needs: str, stand_in: str) -> Component:
    """A named, hashed stand-in for an item that is not built yet (never a silent fill)."""
    rec = {"status": "placeholder", "docs": docs, "reason": reason, "needs": needs, "stand_in": stand_in}
    return component(name, "placeholder", rec)


def part_sha256(part: Part, components: dict[str, Component]) -> str:
    doc = {
        "schema": INPUT_MAP_SCHEMA,
        "part": part,
        "components": {n: c.sha256() for n, c in sorted(components.items())},
    }
    return sha256_hex(canonical_json(doc))


@dataclass
class InputMap:
    """All components plus unhashed information (summary counts, file locations)."""

    components: dict[str, Component]
    info: dict[str, Any] = field(default_factory=dict)

    def part_hashes(self) -> tuple[str, str]:
        """(anatomy, calibration) SHA-256."""
        a, c = split(self)
        return part_sha256("anatomy", a), part_sha256("calibration", c)

    @property
    def anatomy_sha256(self) -> str:
        return self.part_hashes()[0]

    @property
    def calibration_sha256(self) -> str:
        return self.part_hashes()[1]

    @property
    def map_id(self) -> str:
        return sha256_hex("\n".join(self.part_hashes()))[:16]

    def table(self, name: str) -> pd.DataFrame:
        c = self.components[name]
        if c.kind != "table":
            raise TypeError(f"{name} is a {c.kind}, not a table")
        return c.payload

    def sampler(self, lost: str | None = None) -> SamplerMatrix:
        return self.components["sampler_W" if lost is None else f"sampler_W_lost_{lost}"].payload

    def directions(self) -> EyeDirections:
        c = self.components["column_directions"]
        return EyeDirections(
            np.asarray(c.payload["dirs"]), np.asarray(c.payload["valid"], dtype=bool), c.record["source"]
        )

    def placeholders(self) -> dict[str, dict[str, Any]]:
        return {n: c.record for n, c in self.components.items() if c.kind == "placeholder"}

    def hashes(self) -> dict[str, str]:
        """The hashes a run card and the OSF registration carry (docs/06 section 6)."""
        a, c = self.part_hashes()
        out = {"input_map_anatomy_sha256": a, "input_map_calibration_sha256": c}
        for name in ("vpn_interface", "column_to_vpn", "dn_pool", "receptive_field_bins", "sampler_W"):
            out[f"{name}_sha256"] = self.components[name].sha256()
        return out


def split(m: InputMap) -> tuple[dict[str, Component], dict[str, Component]]:
    """(anatomy, calibration) components by the registry; refuses unregistered or misplaced names."""
    parts: dict[str, dict[str, Component]] = {"anatomy": {}, "calibration": {}}
    for name, c in m.components.items():
        want = COMPONENT_PARTS.get(name)
        if want is None:
            raise KeyError(f"{name!r} is not a registered input-map component")
        if c.part != want:
            raise ValueError(f"{name!r} is in part {c.part!r}, the registry says {want!r}")
        parts[want][name] = c
    return parts["anatomy"], parts["calibration"]


# -- inputs -----------------------------------------------------------------------------------------------


@dataclass
class AnatomyInputs:
    """Everything the anatomical part is derived from (in memory; :func:`anatomy_inputs_from_data` reads it).

    ``neurons``: neuron_id, type, superclass, side, sign (the core's transmitter sign, docs/01).
    ``vpn``: neuron_id, type, side. ``interface``: the frozen interface edges with at least pre, post,
    count, pre_class and part. ``interface_record``: the interface's identity (directory hash, content
    hashes). ``directions``: column directions per eye. ``flyvis``: the pinned member's identity.
    ``sources``: SHA-256 of every source file.
    """

    neurons: pd.DataFrame
    vpn: pd.DataFrame
    interface: pd.DataFrame
    interface_record: dict[str, Any]
    directions: EyeDirections
    flyvis: dict[str, Any]
    sources: dict[str, Any]


@dataclass
class CalibrationInputs:
    cameras: tuple[FisheyeCamera, ...]
    sources: dict[str, Any]


def flyvis_identity() -> dict[str, Any]:
    """The pinned member, from the pin constants (no flyvis or torch import)."""
    return {
        "flyvis_version": flyvis_pin.FLYVIS_VERSION,
        "flyvis_commit": flyvis_pin.FLYVIS_COMMIT,
        "ensemble_sha256": flyvis_pin.ENSEMBLE_SHA256,
        "member": f"{flyvis_pin.ENSEMBLE_NAME}/{flyvis_pin.MEMBER_ID}",
        "member_checkpoint_sha256": flyvis_pin.MEMBER_CHECKPOINT_SHA256,
        "member_meta_sha256": flyvis_pin.MEMBER_META_SHA256,
        "native_dt_s": flyvis_pin.NATIVE_DT_S,
        "n_columns": flyvis_pin.N_COLUMNS,
        "copies": list(EYES),
    }


# -- anatomy tables ---------------------------------------------------------------------------------------


def column_to_vpn_table(
    interface: pd.DataFrame, neurons: pd.DataFrame, vpn: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, int]]:
    """The map n -> phi(n) behind I_k (docs/05 2.5), one row per (flyvis-type edge onto a VPN, flyvis type).

    Columns: post (VPN), pre (male-cns neuron of a flyvis type), count (c_nk), sign (sgn_n), eye (R or L:
    the side of n, else the VPN's side), malecns_type, flyvis_type, weight (1 / number of flyvis types the
    male-cns type maps to: R1-R6 spreads over R1..R6, CT1 over its two compartments), column (POOLED until
    the male-cns column assignment exists; see the ``column_assignment`` placeholder).
    """
    e = interface.loc[
        (interface["part"] == "onto_vpn") & (interface["pre_class"] == "flyvis"), ["pre", "post", "count"]
    ]
    by_id = neurons.set_index("neuron_id")
    missing = ~e["pre"].isin(by_id.index)
    if missing.any():
        raise ValueError(f"{int(missing.sum())} interface edges start at neurons outside the neuron table")
    pre_type = by_id["type"].reindex(e["pre"]).to_numpy()
    pre_side = by_id["side"].reindex(e["pre"]).to_numpy()
    sign = by_id["sign"].reindex(e["pre"]).to_numpy().astype(np.int8)
    vpn_side = vpn.set_index("neuron_id")["side"].reindex(e["post"]).to_numpy()
    eye = np.where(np.isin(pre_side, EYES), pre_side, np.where(np.isin(vpn_side, EYES), vpn_side, None))
    t = pd.DataFrame(
        {
            "post": e["post"].to_numpy(np.int64),
            "pre": e["pre"].to_numpy(np.int64),
            "count": e["count"].to_numpy(np.int64),
            "sign": sign,
            "eye": eye.astype(object),
            "malecns_type": pre_type.astype(object),
        }
    )
    no_eye = t["eye"].isna().to_numpy()
    stats = {
        "edges": len(t),
        "synapses": int(t["count"].sum()),
        "edges_eye_from_pre_side": int(np.isin(pre_side, EYES).sum()),
        "edges_eye_from_vpn_side": int((~np.isin(pre_side, EYES) & np.isin(vpn_side, EYES)).sum()),
        "edges_dropped_no_side": int(no_eye.sum()),
        "synapses_dropped_no_side": int(t.loc[no_eye, "count"].sum()),
    }
    t = t[~no_eye]
    fmap = malecns_flyvis_map(sorted(set(t["malecns_type"].dropna())))
    unmapped = sorted(set(t["malecns_type"].dropna()) - set(fmap)) + (
        ["<untyped>"] if t["malecns_type"].isna().any() else []
    )
    if unmapped:
        raise ValueError(f"flyvis-class neurons whose type maps to no flyvis type: {unmapped[:10]}")
    targets = t["malecns_type"].map(fmap)
    t = t.assign(flyvis_type=targets, weight=1.0 / targets.map(len)).explode("flyvis_type")
    t["flyvis_type"] = t["flyvis_type"].astype(object)
    t["weight"] = t["weight"].astype(np.float64)
    t["column"] = np.int64(POOLED)
    t = t.sort_values(["post", "pre", "flyvis_type"], kind="stable").reset_index(drop=True)
    stats["rows"] = len(t)
    stats["vpn_neurons_with_flyvis_input"] = int(t["post"].nunique())
    stats["flyvis_types_used"] = int(t["flyvis_type"].nunique())
    return t[
        ["post", "pre", "count", "sign", "eye", "malecns_type", "flyvis_type", "weight", "column"]
    ], stats


def added_unit_table(interface: pd.DataFrame, neurons: pd.DataFrame) -> pd.DataFrame:
    """LPi and Li neurons (docs/05 2.5 added units) with their synapses onto VPNs; one unit per neuron."""
    e = interface.loc[
        (interface["part"] == "onto_vpn") & (interface["pre_class"] == "missing_ol"), ["pre", "post", "count"]
    ]
    by_id = neurons.set_index("neuron_id")
    fam = pd.Series([type_family(x) for x in by_id["type"].reindex(e["pre"])], index=e.index)
    e = e[fam.isin(ADDED_UNIT_FAMILIES).to_numpy()]
    g = e.groupby("pre").agg(syn_onto_vpn=("count", "sum"), n_vpn_targets=("post", "nunique"))
    ids = g.index.to_numpy(np.int64)
    types = by_id["type"].reindex(ids)
    out = pd.DataFrame(
        {
            "neuron_id": ids,
            "type": types.astype(object).to_numpy(),
            "family": [type_family(x) for x in types],
            "side": by_id["side"].reindex(ids).astype(object).to_numpy(),
            "sign": by_id["sign"].reindex(ids).to_numpy().astype(np.int8),
            "syn_onto_vpn": g["syn_onto_vpn"].to_numpy(np.int64),
            "n_vpn_targets": g["n_vpn_targets"].to_numpy(np.int64),
        }
    )
    return out.sort_values("neuron_id", kind="stable").reset_index(drop=True)


def dn_pool_table(neurons: pd.DataFrame) -> pd.DataFrame:
    """The DN pool: every male-cns neuron of a descending superclass (docs/05 6.1), with type and side."""
    d = neurons[neurons["superclass"].isin(DN_SUPERCLASSES)]
    out = pd.DataFrame(
        {
            "neuron_id": d["neuron_id"].to_numpy(np.int64),
            "type": d["type"].astype(object).to_numpy(),
            "superclass": d["superclass"].astype(object).to_numpy(),
            "side": d["side"].astype(object).to_numpy(),
        }
    )
    return out.sort_values("neuron_id", kind="stable").reset_index(drop=True)


def vpn_input_shares(interface: pd.DataFrame, added: pd.DataFrame) -> dict[str, int]:
    """Synapses onto VPNs by source and whether the chain drives them now."""
    e = interface[interface["part"] == "onto_vpn"]
    by = e.groupby("pre_class")["count"].sum()
    added_syn = int(added["syn_onto_vpn"].sum())
    return {
        "onto_vpn_total": int(e["count"].sum()),
        "from_flyvis_types": int(by.get("flyvis", 0)),
        "from_added_units_lpi_li": added_syn,
        "from_other_missing_ol": int(by.get("missing_ol", 0)) - added_syn,
        "from_core": int(by.get("core", 0)),
        "from_vpn": int(by.get("vpn", 0)),
    }


# -- placeholders -----------------------------------------------------------------------------------------


def anatomy_placeholders(added_syn: int, onto_vpn_syn: int) -> list[Component]:
    share = f"{added_syn:,} of {onto_vpn_syn:,} synapses onto VPNs ({added_syn / max(onto_vpn_syn, 1):.1%})"
    return [
        placeholder(
            "receptive_field_bins",
            docs="docs/05 2.5 (N3s); docs/06 principle 5",
            reason=rf_bins.MISSING,
            needs="per-synapse columns for multi-columnar inputs and the run-time column-direction map",
            stand_in="none: receptive_field_bins() raises ReceptiveFieldBinsNotBuilt, so N3s cannot run",
        ),
        placeholder(
            "added_unit_parameters",
            docs="docs/05 2.5 (added optic-lobe units); docs/04 E1 gate (b)",
            reason="the LPi and Li graded units (time constant, resting potential, input edges, the scale "
            "from flyvis' median fitted scale, gate (b) choosing 1, 0.5 or 2) are not built (ol_units)",
            needs="flybrain/frontend/ol_units and the D1 gate (b) run",
            stand_in=f"the units output 0 in the chain: {share} are not driven; the units are listed in "
            "added_unit_neurons",
        ),
        placeholder(
            "column_assignment",
            docs="docs/05 2.2 and 2.5 (phi(n): the flyvis cell of n's type in the column assigned to n)",
            reason="male-cns column directions are not mapped onto the eye map yet, and T4, T5, Tm3 and TmY "
            "carry no assignedOlHex column (per-synapse positions needed)",
            needs="male-cns hex columns -> eye-map directions -> nearest flyvis column; per-synapse "
            "columns for neurons without a hex annotation",
            stand_in="column = -1 (POOLED) for every row of column_to_vpn: n is represented by the mean of "
            "f(V) over its flyvis type's columns in its eye, so currents carry no retinotopy",
        ),
        placeholder(
            "g_fe",
            docs="docs/05 2.5 (one gain, set at D1 with every central-to-VPN edge cut)",
            reason="g_fe is registered at D1",
            needs="the D1 run with VPN target rates",
            stand_in="1: the chain reports I_k / g_fe",
        ),
        placeholder(
            "encoder_targets",
            docs="docs/05 1.4 and section 3 (RE1, RE2, REr target sets)",
            reason="range encoders are WP2 and WP3 work not started",
            needs="flybrain/interfaces range encoders",
            stand_in="none",
        ),
        placeholder(
            "x3_x4_targets",
            docs="docs/05 1.4, 4.3 and 5.3 (P1, PEN, PFN and FC2 targets, X3 and X4 only)",
            reason="not built",
            needs="the X3 and X4 entry definitions",
            stand_in="none",
        ),
        placeholder(
            "ro_bio_types",
            docs="docs/05 6.2 (DNa01, DNa02, P9, BPN, oDN1; DNg13 for X3)",
            reason="the male-cns names of BPN and oDN1 are open [verify] in docs/05 section 7",
            needs="annotation listing for the RO-bio types",
            stand_in="none",
        ),
        placeholder(
            "core_neuron_classes",
            docs="docs/05 1.4 (side, column or glomerulus, hemilineage or neuropil class: N3c, N3t, N3s, "
            "N4s, N9)",
            reason="the ladder's class tables are WP3 issue 24",
            needs="flybrain/ladder",
            stand_in="none",
        ),
        placeholder(
            "lesion_exclusion_set",
            docs="docs/05 1.4",
            reason="not built",
            needs="the lesion protocol (docs/04)",
            stand_in="none",
        ),
        placeholder(
            "task_subgraph",
            docs="docs/05 4.2",
            reason="not built",
            needs="the onboard subgraph rule",
            stand_in="none",
        ),
        placeholder(
            "timing_constants",
            docs="docs/05 1.2 (Delta t_fe, s), 6.4 (label lag) and all defaults",
            reason="s is fixed by WP1 in October 2026, Delta t_fe and the label lag at D1",
            needs="the WP1 s note and D1",
            stand_in="the chain runs at the flyvis native step (20 ms) with s unset",
        ),
    ]


# -- build ------------------------------------------------------------------------------------------------


def build(
    anatomy: AnatomyInputs,
    calibration: CalibrationInputs,
    params: SamplerParams | None = None,
    lost_cameras: tuple[str, ...] = CAMERA_IDS,
    log: Callable[[str], None] = lambda _m: None,
) -> InputMap:
    """Assemble every component from the inputs (deterministic; no file is written)."""
    prm = params if params is not None else SamplerParams()
    if prm.dropped:
        raise ValueError("params.dropped must be empty; lost-camera variants come from lost_cameras")
    comps: list[Component] = []

    # anatomy
    comps.append(component("anatomy_sources", "record", {"schema": INPUT_MAP_SCHEMA, **anatomy.sources}))
    comps.append(component("flyvis_member", "record", anatomy.flyvis))
    d = anatomy.directions
    comps.append(
        component(
            "column_directions",
            "arrays",
            {
                "source": d.source,
                "eyes": list(EYES),
                "eye_directions_sha256": d.sha256(),
                "lattice": "flyvis/15",
            },
            {"dirs": np.asarray(d.dirs, dtype=np.float64), "valid": np.asarray(d.valid, dtype=bool)},
        )
    )
    kernel = {k: v for k, v in prm.as_dict().items() if k != "dropped"}
    comps.append(component("sampling_kernel", "record", kernel))
    comps.append(component("vpn_interface", "record", anatomy.interface_record))
    vpn = anatomy.vpn[["neuron_id", "type", "side"]].sort_values("neuron_id", kind="stable")
    vpn = vpn.astype({"neuron_id": np.int64, "type": object, "side": object})
    comps.append(component("vpn_neurons", "table", {"rows": len(vpn)}, vpn))
    c2v, c2v_stats = column_to_vpn_table(anatomy.interface, anatomy.neurons, anatomy.vpn)
    comps.append(
        component(
            "column_to_vpn",
            "table",
            {
                "formula": "I_k = g_fe sum_n sgn_n c_nk f(V_phi(n)); rows (n, k, flyvis type) with weight",
                "sign_rule": "male-cns consensusNt, else celltypePredictedNt if GABA or glutamate (docs/01)",
                "pooled_column": POOLED,
                **c2v_stats,
            },
            c2v,
        )
    )
    log(f"column_to_vpn: {c2v_stats}")
    added = added_unit_table(anatomy.interface, anatomy.neurons)
    comps.append(
        component(
            "added_unit_neurons",
            "table",
            {
                "families": list(ADDED_UNIT_FAMILIES),
                "units": len(added),
                "types": int(added["type"].nunique()),
            },
            added,
        )
    )
    dn = dn_pool_table(anatomy.neurons)
    comps.append(
        component(
            "dn_pool",
            "table",
            {
                "superclasses": list(DN_SUPERCLASSES),
                "neurons": len(dn),
                "by_superclass": {k: int(v) for k, v in dn["superclass"].value_counts().sort_index().items()},
                "by_side": {
                    str(k): int(v) for k, v in dn["side"].fillna("none").value_counts().sort_index().items()
                },
            },
            dn,
        )
    )
    comps.append(
        component(
            "release_nonlinearity",
            "record",
            {"f": "relu", "source": "flyvis member config network.dynamics.activation (PPNeuronIGRSynapses)"},
        )
    )
    shares = vpn_input_shares(anatomy.interface, added)
    comps += anatomy_placeholders(shares["from_added_units_lpi_li"], shares["onto_vpn_total"])

    # calibration
    cams = calibration.cameras
    comps.append(component("calibration_sources", "record", calibration.sources))
    comps.append(
        component(
            "cameras",
            "record",
            {
                "cameras": [c.calibration_dict() for c in cams],
                "eye_origin_base_link_m": np.round(eye_origin(cams), 9).tolist(),
            },
        )
    )
    masks = {c.cam_id: c.mask() for c in cams}
    any_mask = any(m.any() for m in masks.values())
    comps.append(
        component(
            "body_masks",
            "arrays",
            {
                "status": "measured" if any_mask else "placeholder: all visible until the WP0 images exist",
                "masked_pixels": {k: int(m.sum()) for k, m in masks.items()},
            },
            masks,
        )
    )
    sm = build_sampler(cams, d, prm)
    comps.append(
        component(
            "sampler_W", "sampler", {"cams": list(sm.cam_ids), "covered": sm.covered.sum(1).tolist()}, sm
        )
    )
    for k in lost_cameras:
        smk = build_sampler(cams, d, SamplerParams(**{**asdict(prm), "dropped": (k,)}))
        comps.append(
            component(
                f"sampler_W_lost_{k}",
                "sampler",
                {"lost": k, "covered": smk.covered.sum(1).tolist()},
                smk,
            )
        )
    info = {
        "vpn_input_synapses": shares,
        "column_to_vpn": c2v_stats,
        "dn_pool": len(dn),
        "added_units": len(added),
        "covered_columns": sm.covered.sum(1).tolist(),
    }
    return InputMap({c.name: c for c in comps}, info)


# -- real inputs ------------------------------------------------------------------------------------------


def anatomy_inputs_from_data() -> AnatomyInputs:
    """male-cns v1.0 neurons with signs, the frozen VPN interface, eye-map directions, the flyvis pin."""
    dirs = sorted(p for p in VPN_ROOT.glob("*") if (p / "manifest.yaml").is_file())
    if len(dirs) != 1:
        raise FileNotFoundError(f"expected exactly one frozen VPN interface under {VPN_ROOT}, found {dirs}")
    vpn_dir = dirs[0]
    manifest = verify_interface(vpn_dir)
    root = malecns.DEFAULT_ROOT
    neurons = malecns.load_neurons(root, nt_present=True)
    srcs = record_sources(
        root, [malecns.ANNOTATIONS, malecns.NEUROTRANSMITTERS], malecns.DEFAULT_MANIFEST, verify=True
    )
    iface = pq.read_table(
        vpn_dir / "interface_edges.parquet", columns=["pre", "post", "count", "pre_class", "part"]
    )
    vpn = pq.read_table(vpn_dir / "vpn_neurons.parquet").to_pandas()
    d = default_directions()
    record = {
        "schema": manifest["schema"],
        "directory_hash": manifest["hash"],
        "interface_content_sha256": manifest["interface_content_sha256"],
        "interface_hash_columns": manifest["interface_hash_columns"],
        "table_content_sha256": {k: v["content_sha256"] for k, v in manifest["files"].items()},
        "params": manifest["params"],
        "counts": {
            k: manifest["counts"][k]
            for k in (
                "vpn_neurons",
                "vpn_types",
                "vpn_types_dn_projecting",
                "interface_edges",
                "interface_synapses",
            )
        },
    }
    sources = {
        "male-cns": {"version": malecns.VERSION, **srcs},
        "malecns_neuropil_counts": manifest["sources"],
        "vpn_interface": {
            "directory_hash": manifest["hash"],
            "content_sha256": manifest["interface_content_sha256"],
        },
        "column_directions": {"source": d.source, "sha256": d.sha256()},
        "flyvis_ensemble_sha256": flyvis_pin.ENSEMBLE_SHA256,
    }
    return AnatomyInputs(neurons, vpn, iface.to_pandas(), record, d, flyvis_identity(), sources)


# The calibration record the registered map (68d9cf1e77830221) was frozen with. It is part of the
# calibration hash, so it is kept verbatim; the camera content it describes is base_cameras().
REGISTERED_CALIBRATION_SOURCES = {
    "intrinsics": "seed: the OpenCV fisheye model of docs/05 2.1 until the on-robot calibration",
    "poses": "robot description g0 rev 0.4 (constants in eye_sampler.camera, checked by a unit test)",
    "robot_description_commit": "73dbcf5199d2759915e1f77e381f2c21aaf533c6",
}


def calibration_inputs_from_data() -> CalibrationInputs:
    """The seed calibration (docs/05 2.1 intrinsics, base URDF poses) until the on-robot calibration."""
    sources = {**REGISTERED_CALIBRATION_SOURCES, "sampler_version": SAMPLER_VERSION}
    return CalibrationInputs(base_cameras(), sources)


def build_from_data() -> InputMap:
    return build(anatomy_inputs_from_data(), calibration_inputs_from_data(), log=print)


# -- freeze and load --------------------------------------------------------------------------------------


def _read_only(path: Path) -> None:
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def _write_component(c: Component, base: Path) -> dict[str, str]:
    """Write a component's payload under base/<part>/; return {relative path: file SHA-256}."""
    d = base / c.part
    d.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    if c.kind == "table":
        p = d / f"{c.name}.parquet"
        pq.write_table(pa.Table.from_pandas(c.payload, preserve_index=False), p, compression="zstd")
        files.append(p)
    elif c.kind == "arrays":
        p = d / f"{c.name}.npz"
        np.savez(p, **c.payload)
        files.append(p)
    elif c.kind == "sampler":
        sd = c.payload.save(d / c.name)
        files += [sd / "W.npz", sd / "W.json"]
    out = {}
    for p in files:
        _read_only(p)
        out[str(p.relative_to(base))] = sha256_file(p)
    return out


def freeze(m: InputMap, root: Path = DERIVED_ROOT, log: Callable[[str], None] = lambda _m: None) -> Path:
    """Write both parts to ``root/<id>/`` (id from both part hashes) with input_map.yaml; return the path.

    An existing directory with the same id is loaded and checked, never rewritten; files are read-only.
    """
    a, c = m.part_hashes()
    out = Path(root) / m.map_id
    if (out / "input_map.yaml").is_file():
        load(out, expect_anatomy=a, expect_calibration=c)
        log(f"{out} already frozen with the same hashes")
        return out
    tmp = out.with_name(f".{out.name}.partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    comps = {}
    for name, comp in sorted(m.components.items()):
        comps[name] = {
            "part": comp.part,
            "kind": comp.kind,
            "sha256": comp.sha256(),
            "content_sha256": comp.content_sha256(),
            "record": comp.record,
            "files": _write_component(comp, tmp),
        }
    doc = {
        "schema": INPUT_MAP_SCHEMA,
        "id": out.name,
        "anatomy_sha256": a,
        "calibration_sha256": c,
        "built_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "built_by": "flybrain/interfaces/input_map.py",
        "sources": {
            "anatomy": comps["anatomy_sources"]["record"],
            "calibration": comps["calibration_sources"]["record"],
        },
        "info": _jsonable(m.info),
        "components": comps,
    }
    (tmp / "input_map.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    _read_only(tmp / "input_map.yaml")
    tmp.rename(out)
    log(f"froze {out}: anatomy {a}, calibration {c}")
    return out


def load(
    path: Path,
    expect_anatomy: str | None = None,
    expect_calibration: str | None = None,
    check_sources: bool = False,
) -> InputMap:
    """Load a frozen map; every file hash, component hash and part hash is recomputed and must match.

    ``expect_*`` are the hashes a run was registered with; a mismatch raises :class:`InputMapMismatch`
    (a mismatching run does not start, docs/05 1.4). ``check_sources`` also re-verifies the VPN interface
    directory the map was built from.
    """
    path = Path(path)
    doc = yaml.safe_load((path / "input_map.yaml").read_text(encoding="utf-8"))
    if doc.get("schema") != INPUT_MAP_SCHEMA:
        raise InputMapMismatch(f"{path}: schema {doc.get('schema')!r}, this code reads {INPUT_MAP_SCHEMA!r}")
    comps: dict[str, Component] = {}
    for name, meta in doc["components"].items():
        for rel, sha in meta["files"].items():
            got = sha256_file(path / rel)
            if got != sha:
                raise InputMapMismatch(f"{path / rel}: SHA-256 {got} != recorded {sha}")
        kind = meta["kind"]
        payload: Any = None
        part_dir = path / meta["part"]
        if kind == "table":
            payload = pq.read_table(part_dir / f"{name}.parquet").to_pandas()
        elif kind == "arrays":
            with np.load(part_dir / f"{name}.npz", allow_pickle=False) as z:
                payload = {k: z[k] for k in z.files}
        elif kind == "sampler":
            try:
                payload = SamplerMatrix.load(part_dir / name)
            except ValueError as err:
                raise InputMapMismatch(str(err)) from None
        try:
            comp = component(name, kind, meta["record"], payload)
        except KeyError as err:
            raise InputMapMismatch(f"{path}: {err}") from None
        if comp.part != meta["part"]:
            raise InputMapMismatch(f"{path}: {name} stored in part {meta['part']}, registry says {comp.part}")
        if comp.content_sha256() != meta["content_sha256"] or comp.sha256() != meta["sha256"]:
            raise InputMapMismatch(f"{path}: component {name} does not match its recorded hash")
        comps[name] = comp
    m = InputMap(comps, doc["info"])
    a, c = m.part_hashes()
    for label, got, rec, want in (
        ("anatomy", a, doc["anatomy_sha256"], expect_anatomy),
        ("calibration", c, doc["calibration_sha256"], expect_calibration),
    ):
        if got != rec:
            raise InputMapMismatch(f"{path}: {label} hash {got} != recorded {rec}")
        if want is not None and got != want:
            raise InputMapMismatch(f"{path}: {label} hash {got} != expected {want}; the run must not start")
    if check_sources:
        rec = comps["vpn_interface"].record
        man = verify_interface(VPN_ROOT / rec["directory_hash"])
        if man["interface_content_sha256"] != rec["interface_content_sha256"]:
            raise InputMapMismatch(f"{path}: VPN interface changed since the map was frozen")
    m.info["path"] = str(path)
    return m


# -- the end-to-end chain ---------------------------------------------------------------------------------


class PooledColumnWarning(UserWarning):
    """column_to_vpn carries no retinotopy: every row is POOLED (the column_assignment placeholder)."""


@dataclass
class VpnCurrentOperator:
    """I_k / g_fe = A [f(V) per (eye, type, column) ; pooled f(V) per (eye, type)] (docs/05 2.5).

    ``cell_types`` (in :meth:`from_map`) is the flyvis order of the activity array (2, n_types, 721).
    Rows of column_to_vpn with column = POOLED read the type's mean over its columns in that eye.
    """

    A: sp.csr_matrix
    vpn_ids: np.ndarray
    n_columns: int

    @classmethod
    def from_map(cls, m: InputMap, cell_types: tuple[str, ...]) -> VpnCurrentOperator:
        n_columns = LATTICE.n_columns
        t = m.table("column_to_vpn")
        vpn_ids = np.sort(m.table("vpn_neurons")["neuron_id"].to_numpy(np.int64))
        slot = {c: i for i, c in enumerate(cell_types)}
        missing = sorted(set(t["flyvis_type"]) - set(slot))
        if missing:
            raise ValueError(f"column_to_vpn names flyvis types the member lacks: {missing}")
        n_t = len(cell_types)
        eye = np.where(t["eye"].to_numpy() == "R", 0, 1)
        s = t["flyvis_type"].map(slot).to_numpy(np.int64)
        col = t["column"].to_numpy(np.int64)
        if len(col) and (col == POOLED).all():
            # the frozen record does not mark the column as a placeholder (adding it would change the
            # anatomy hash); say it here so a consumer of the operator is not misled into retinotopy
            warnings.warn(
                "column_to_vpn: every row has column = POOLED (-1), the placeholder rule: each VPN reads "
                "the type mean per eye, not a retinotopic column (see the column_assignment placeholder)",
                PooledColumnWarning,
                stacklevel=2,
            )
        per_col = 2 * n_t * n_columns
        src = np.where(col >= 0, (eye * n_t + s) * n_columns + col, per_col + eye * n_t + s)
        post = t["post"].to_numpy(np.int64)
        if not np.isin(post, vpn_ids).all():
            raise ValueError("column_to_vpn has a post neuron outside vpn_neurons")
        val = (
            t["sign"].to_numpy(np.float64)
            * t["count"].to_numpy(np.float64)
            * t["weight"].to_numpy(np.float64)
        )
        row = np.searchsorted(vpn_ids, post)
        A = sp.csr_matrix((val, (row, src)), shape=(len(vpn_ids), per_col + 2 * n_t))
        A.sum_duplicates()
        return cls(A, vpn_ids, n_columns)

    def sources(self, activity: np.ndarray) -> np.ndarray:
        """(..., n_eyes, n_types, 721) voltages -> (..., n_sources) f(V) per column, then pooled means."""
        f = np.maximum(np.asarray(activity, dtype=np.float64), 0.0)  # NaN (no node) stays NaN
        lead = f.shape[:-3]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices: types absent from the member
            pooled = np.nanmean(f, axis=-1)
        per_col = np.nan_to_num(f, nan=0.0).reshape(*lead, -1)
        return np.concatenate([per_col, np.nan_to_num(pooled, nan=0.0).reshape(*lead, -1)], axis=-1)

    def __call__(self, activity: np.ndarray, g_fe: float = 1.0) -> np.ndarray:
        x = self.sources(activity)
        flat = x.reshape(-1, x.shape[-1])
        out = (self.A @ flat.T).T * g_fe
        return out.reshape(*x.shape[:-1], len(self.vpn_ids))


class FrontEndChain:
    """Four fisheye images -> eye sampler -> flyvis (one member, both eyes, CPU) -> VPN currents I_k / g_fe.

    ``step`` processes one frame set with the network state carried over (online use); ``run`` integrates
    a whole sequence in one flyvis call. Images are linear luminance in [0, 1] (docs/05 2.4's adaptation
    stage is not part of this chain yet).
    """

    def __init__(self, m: InputMap, fe: Any, g_fe: float = 1.0, lost: str | None = None) -> None:
        import torch

        self.torch = torch
        self.fe = fe
        self.g_fe = g_fe
        self.sampler = m.sampler(lost)
        self.op = VpnCurrentOperator.from_map(m, fe.cell_types)
        c = fe.network.connectome
        types = np.asarray(c.nodes.type[:]).astype(str)
        slot = {t: i for i, t in enumerate(fe.cell_types)}
        self._slot = np.asarray([slot[t] for t in types], dtype=np.int64)
        self._col = fe.lattice.index_of(np.asarray(c.nodes.u[:]), np.asarray(c.nodes.v[:]))
        self.state = None

    def _activity(self, nodes: np.ndarray) -> np.ndarray:
        """(batch, n_nodes) -> (batch, n_types, 721) with NaN where a type has no node."""
        out = np.full((nodes.shape[0], len(self.fe.cell_types), self.op.n_columns), np.nan)
        out[:, self._slot, self._col] = nodes
        return out

    def reset(self) -> None:
        """Steady state after 1 s of uniform grey 0.5."""
        with self.torch.no_grad(), self.torch.device("cpu"):
            self.state = self.fe.network.steady_state(1.0, self.fe.dt, len(EYES), value=0.5)

    def step(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """One frame set (4, h, w) -> (columns (2, 721), currents (n_vpn,), stage times in s)."""
        if self.state is None:
            self.reset()
        t0 = time.perf_counter()
        cols = self.sampler.sample(images)
        t1 = time.perf_counter()
        x = self.torch.from_numpy(cols.astype(np.float32))[:, None, None, :]
        with self.torch.no_grad(), self.torch.device("cpu"):
            states = self.fe.network.simulate(x, self.fe.dt, initial_state=self.state, as_states=True)
        self.state = states[-1]
        nodes = self.state.nodes.activity.detach().cpu().numpy()
        t2 = time.perf_counter()
        cur = self.op(self._activity(nodes), self.g_fe)
        t3 = time.perf_counter()
        return cols, cur, {"sampler": t1 - t0, "flyvis": t2 - t1, "currents": t3 - t2}

    def run(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(T, 4, h, w) -> (columns (T, 2, 721), currents (T, n_vpn)), one flyvis call for the sequence."""
        cols = self.sampler.sample(images)
        r = self.fe.run(np.transpose(cols, (1, 0, 2)))  # batch = eyes
        act = np.transpose(r.data, (1, 0, 2, 3))  # (T, eyes, types, 721)
        return cols, self.op(act, self.g_fe)


def synthetic_panorama() -> np.ndarray:
    """180 x 360 (1 deg) equirectangular random texture, blurred at 4 deg, mean 0.5, contrast 0.15."""
    from scipy.ndimage import gaussian_filter

    x = gaussian_filter(np.random.default_rng(7).standard_normal((180, 360)), 4.0, mode=("nearest", "wrap"))
    x = 0.5 + 0.15 * (x - x.mean()) / x.std()
    return np.clip(x, 0.0, 1.0)


def render_rotating(pano: np.ndarray, n_frames: int, deg_per_frame: float) -> np.ndarray:
    """(n_frames, 4, h, w) camera images of the panorama turning about z (the robot yawing)."""
    from flybrain.frontend.eye_sampler.render import panorama_scene, render, rotated, rotation_z

    scene = panorama_scene(pano)
    return np.stack(
        [
            render(rotated(scene, rotation_z(np.radians(i * deg_per_frame))), supersample=2)
            for i in range(n_frames)
        ]
    )


def sign_disagreements(m: InputMap, fe: Any) -> pd.DataFrame:
    """Per flyvis type: the male-cns sign of its neurons onto VPNs against flyvis' edge sign (docs/05 2.5)."""
    c = fe.network.connectome
    st = np.asarray(c.edges.source_type[:]).astype(str)
    sg = np.asarray(c.edges.sign[:]).astype(np.float64)
    ns = np.asarray(c.edges.n_syn[:]).astype(np.float64)
    fv = pd.DataFrame({"t": st, "w": sg * ns, "n": ns}).groupby("t").agg(w=("w", "sum"), n=("n", "sum"))
    mixed = pd.DataFrame({"t": st, "s": sg}).groupby("t")["s"].nunique() > 1
    t = m.table("column_to_vpn").drop_duplicates(["pre", "flyvis_type"])
    mc = t.groupby("flyvis_type").agg(
        neurons=("pre", "nunique"), inhibitory_share=("sign", lambda s: float((s < 0).mean()))
    )
    out = mc.join(fv, how="left")
    out["flyvis_sign"] = np.sign(out["w"].fillna(0.0)).astype(np.int64)  # 0: type without edges
    out["flyvis_mixed"] = mixed.reindex(out.index).fillna(False).to_numpy(bool)
    out["malecns_sign"] = np.where(out["inhibitory_share"] > 0.5, -1, 1)
    out["disagree"] = (out["flyvis_sign"] != 0) & (out["flyvis_sign"] != out["malecns_sign"])
    return out.drop(columns=["w", "n"]).rename_axis("flyvis_type").reset_index()


# -- command line -----------------------------------------------------------------------------------------


def _spread(y: list[float], gap: float) -> list[float]:
    """Label positions at least ``gap`` apart, kept in the order of ``y`` (direct labels without overlap)."""
    order = np.argsort(y)
    out = np.asarray(y, dtype=np.float64).copy()
    for a, b in itertools.pairwise(order):
        out[b] = max(out[b], out[a] + gap)
    return out.tolist()


def chain_figure(data: dict[str, Any], *, theme: str = "light") -> Any:
    from matplotlib.collections import RegularPolyCollection

    from flybrain.viz.figures import new_figure
    from flybrain.viz.style import theme_context

    with theme_context(theme) as p:
        fig = new_figure(theme, 12.0, 8.0)
        gs = fig.add_gridspec(3, 4, height_ratios=[1.0, 1.4, 1.5])
        for j, cid in enumerate(CAMERA_IDS):
            ax = fig.add_subplot(gs[0, j])
            ax.imshow(data["images"][j], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(f"{cid}, 240 x 150 (frame 0)", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
        xy = LATTICE.xy_deg
        for e, name in enumerate(("eye R", "eye L")):
            ax = fig.add_subplot(gs[1, 2 * e : 2 * e + 2])
            off = xy * (1 if e == 0 else np.array([-1, 1]))
            coll = RegularPolyCollection(
                6,
                sizes=(22,),
                offsets=off,
                offset_transform=ax.transData,
                array=data["columns"][e],
                cmap="gray",
                edgecolors="none",
            )
            coll.set_clim(0, 1)
            ax.add_collection(coll)
            ax.set_xlim(off[:, 0].min() - 6, off[:, 0].max() + 6)
            ax.set_ylim(off[:, 1].min() - 6, off[:, 1].max() + 6)
            ax.set_aspect("equal")
            ax.set_title(f"{name}: sampler output, 721 columns ({data['covered'][e]} covered)", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        ax = fig.add_subplot(gs[2, 0:3])
        t_ms = np.arange(data["traces"].shape[1]) * data["dt_ms"]
        ends = _spread([float(tr[-1]) for tr in data["traces"]], np.ptp(data["traces"]) * 0.06)
        for i, name in enumerate(data["trace_types"]):
            ax.plot(t_ms, data["traces"][i], color=p.series[i], lw=1.4)
            ax.annotate(
                name,
                (t_ms[-1], ends[i]),
                xytext=(4, 0),
                textcoords="offset points",
                fontsize=7,
                color=p.ink,
                va="center",
            )
        ax.axhline(0, color=p.baseline, lw=0.8)
        ax.set_xlabel("model time (ms), flyvis native step 20 ms")
        ax.set_ylabel("mean I_k / g_fe per neuron")
        ax.set_title(
            "VPN currents from the front end, mean over each type's neurons "
            "(pooled-column placeholder: no retinotopy)",
            fontsize=8,
        )
        ax.grid(color=p.grid, lw=0.6)
        ax = fig.add_subplot(gs[2, 3])
        names = list(data["timing_ms"])
        vals = [data["timing_ms"][k] for k in names]
        ax.barh(range(len(names)), vals, color=p.series[0])
        for i, v in enumerate(vals):
            ax.annotate(
                f"{v:.1f}",
                (v, i),
                xytext=(3, 0),
                textcoords="offset points",
                fontsize=7,
                color=p.ink,
                va="center",
            )
        ax.set_yticks(range(len(names)), names, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlim(0, max(vals) * 1.3)
        ax.set_xlabel("median wall time per frame (ms)")
        ax.set_title("CPU, one flyvis member, both eyes", fontsize=8)
        fig.suptitle(
            f"Input map {data['map_id']}: rotating synthetic panorama "
            f"({data['deg_per_frame']} deg per frame) "
            "through sampler, flyvis and the column-to-VPN map",
            fontsize=9,
            color=p.ink,
        )
    return fig


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default=_dt.datetime.now().strftime("input-map-%Y%m%dT%H%M%S"))
    ap.add_argument("--freeze-only", action="store_true")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    m = build_from_data()
    t_build = time.perf_counter() - t0
    out = freeze(m, log=print)
    m = load(
        out, expect_anatomy=m.anatomy_sha256, expect_calibration=m.calibration_sha256, check_sources=True
    )
    hashes = m.hashes()
    report: dict[str, Any] = {
        "run": args.run,
        "path": str(out),
        "build_s": round(t_build, 1),
        "hashes": hashes,
        "info": m.info,
    }
    print(json.dumps(report, indent=1, default=str))
    if args.freeze_only:
        return

    from flybrain.frontend.flyvis_wrapper.model import FlyvisFrontEnd

    fe = FlyvisFrontEnd.load()
    chain = FrontEndChain(m, fe)
    pano = synthetic_panorama()
    images = render_rotating(pano, FRAMES, DEG_PER_FRAME)
    # online: one frame at a time, state carried over
    chain.reset()
    chain.step(images[0])  # warm-up, not timed
    chain.reset()
    times, cur_stream = [], []
    t_loop = time.perf_counter()
    for i in range(FRAMES):
        _, cur, tm = chain.step(images[i])
        times.append(tm)
        cur_stream.append(cur)
    loop_s = time.perf_counter() - t_loop
    cur_stream = np.stack(cur_stream)
    # sequence: one flyvis call
    t_seq = time.perf_counter()
    cols, cur_seq = chain.run(images)
    seq_s = time.perf_counter() - t_seq
    timing_ms = {k: 1e3 * float(np.median([t[k] for t in times])) for k in ("sampler", "flyvis", "currents")}
    timing_ms["total (loop / frames)"] = 1e3 * loop_s / FRAMES
    stream_vs_seq = float(np.max(np.abs(cur_stream - cur_seq)) / max(np.max(np.abs(cur_seq)), 1e-12))
    vpn = m.table("vpn_neurons").set_index("neuron_id").reindex(chain.op.vpn_ids)
    trace_types = [*H3_TARGETS, *EXTRA_TARGETS]
    traces = np.stack([cur_seq[:, (vpn["type"] == t).to_numpy()].mean(axis=1) for t in trace_types])
    signs = sign_disagreements(m, fe)
    driven = int((np.abs(chain.op.A).sum(axis=1) > 0).sum())
    report["chain"] = {
        "frames": FRAMES,
        "deg_per_frame": DEG_PER_FRAME,
        "dt_s": fe.dt,
        "median_ms_per_frame": timing_ms,
        "sequence_ms_per_frame": 1e3 * seq_s / FRAMES,
        "stream_vs_sequence_max_rel_diff": stream_vs_seq,
        "vpn_neurons": len(chain.op.vpn_ids),
        "vpn_neurons_driven": driven,
        "current_abs_median": float(np.median(np.abs(cur_seq))),
        "threads": os.environ.get("OMP_NUM_THREADS"),
        "sign_disagreements": signs[signs["disagree"]].to_dict(orient="records"),
        "flyvis_mixed_sign_types": signs.loc[signs["flyvis_mixed"], "flyvis_type"].tolist(),
    }
    print(json.dumps(report["chain"], indent=1, default=str))

    from flybrain.viz.figures import log_figures, save_themed

    data = {
        "images": images[0],
        "columns": cols[0],
        "covered": chain.sampler.covered.sum(1).tolist(),
        "traces": traces,
        "trace_types": trace_types,
        "dt_ms": 1e3 * fe.dt,
        "timing_ms": timing_ms,
        "map_id": out.name,
        "deg_per_frame": DEG_PER_FRAME,
    }
    paths = save_themed(
        chain_figure, data, experiment="input_map", run=args.run, name="chain", formats=("png",)
    )
    print("\n".join(str(p) for p in paths))
    if args.no_mlflow:
        return

    import mlflow

    from flybrain.config import RunConfig
    from flybrain.provenance.run_card import build_run_card, default_tracking_uri, log_run_card

    card = build_run_card(
        RunConfig(run_id=args.run, paper="A", experiment="WP3-input-map", seed=7, engine="torch_csr", dt=1.0),
        task="input map freeze and front-end chain",
    )
    run_id = log_run_card(card)
    client = mlflow.MlflowClient(tracking_uri=default_tracking_uri())
    for k, v in hashes.items():
        client.set_tag(run_id, k, v)
    client.set_tag(run_id, "input_map_id", out.name)
    for k, v in timing_ms.items():
        client.log_metric(run_id, "ms_per_frame_" + k.split(" ")[0], v)
    client.log_metric(run_id, "sequence_ms_per_frame", report["chain"]["sequence_ms_per_frame"])
    client.log_dict(run_id, json.loads(json.dumps(report, default=str)), "input_map_report.json")
    log_figures(paths, run_id, client=client)
    print("mlflow run", run_id)


if __name__ == "__main__":
    main()
