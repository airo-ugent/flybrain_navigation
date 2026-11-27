"""Graded optic-lobe units that flyvis lacks (docs/05 2.5 "Added optic-lobe units"; docs/04 E1 item 2).

One unit per male-cns neuron of the listed families (LPi and Li now) that synapses onto a VPN. Each unit
is a flyvis passive point neuron, tau dV/dt = -V + rest + sum_j w_j f(V_j), integrated by explicit Euler
at the flyvis native step with flyvis' max(tau, dt) and its sources at the previous step, where tau and
rest are the medians of the member's 65 per-type values. An edge into a unit has weight

    w = sgn_pre * mean count of its (presynaptic type, unit type, column offset) class * scale * multiple

with scale the median fitted flyvis scale of the edge types leaving the presynaptic flyvis type (from a
unit, or from a flyvis type without outgoing edges: of all flyvis edge types of that sign) and multiple
the D1 gate (b) factor (1, 0.5 or 2). Column offsets are pooled (the input map's ``column_assignment``
placeholder), so a flyvis source is its type's mean f(V) in one eye. The units add
I_k / g_fe = sum_u sgn_u c_uk f(V_u) to the VPN currents, beside ``VpnCurrentOperator``.

``OlUnits`` also takes the variants of the record (sub-stepping, a tau floor, no unit-to-unit edges,
inputs normalised per presynaptic type); they act at run time, so the frozen tables do not change.

The tables and parameters are frozen under ``data/derived/ol_units/<id>/`` with their own hash.
Record: docs/decisions/wp1-ol-units.md.
"""

from __future__ import annotations

import datetime as _dt
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sp
import yaml

from flybrain.config import canonical_json, sha256_hex
from flybrain.connectome.sources import DATA_ROOT, sha256_file
from flybrain.frontend.eye_sampler.directions import EYES
from flybrain.frontend.flyvis_wrapper.pin import NATIVE_DT_S
from flybrain.frontend.vpn_interface.build import content_hash
from flybrain.frontend.vpn_interface.types import malecns_flyvis_map, type_family

SCHEMA = "ol-units/0.1"
FAMILIES: tuple[str, ...] = ("LPi", "Li")  # docs/05 2.5 "at least LPi and Li"; the PI may add others
DERIVED_ROOT = DATA_ROOT / "derived" / "ol_units"
TENSORS = ("nodes_time_const", "nodes_bias", "edges_sign", "edges_syn_strength")


@dataclass(frozen=True)
class FlyvisParams:
    """The member's fitted values: per-type ``tau`` (s) and ``rest``; per edge type ``edges``
    (source_type, target_type, sign, strength)."""

    tau: pd.Series
    rest: pd.Series
    edges: pd.DataFrame


def flyvis_params(network: Any) -> FlyvisParams:
    """Read :data:`TENSORS` from a loaded flyvis network (the checkpoint loaded with weights_only)."""
    s = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in network.state_dict().items()}
    types = list(network.node_params["time_const"].keys)
    if list(network.node_params["bias"].keys) != types:
        raise ValueError("bias and time_const are not indexed by the same cell types")
    keys = list(network.edge_params["syn_strength"].keys)
    if list(network.edge_params["sign"].keys) != keys:
        raise ValueError("sign and syn_strength are not indexed by the same edge types")
    edges = pd.DataFrame(keys, columns=["source_type", "target_type"])
    edges["sign"] = s["edges_sign"]
    edges["strength"] = s["edges_syn_strength"]
    return FlyvisParams(
        pd.Series(s["nodes_time_const"], index=types), pd.Series(s["nodes_bias"], index=types), edges
    )


def select_units(neurons: pd.DataFrame, interface: pd.DataFrame) -> pd.DataFrame:
    """Neurons of :data:`FAMILIES` with a synapse onto a VPN: neuron_id, type, family, side, sign."""
    pre = np.unique(interface.loc[interface["part"] == "onto_vpn", "pre"].to_numpy(np.int64))
    n = neurons[neurons["neuron_id"].isin(pre)]
    fam = np.array([type_family(t) for t in n["type"]], dtype=object)
    keep = np.isin(fam, FAMILIES)
    n = n[keep]
    return (
        pd.DataFrame(
            {
                "neuron_id": n["neuron_id"].to_numpy(np.int64),
                "type": n["type"].astype(object).to_numpy(),
                "family": fam[keep].tolist(),
                "side": n["side"].astype(object).to_numpy(),
                "sign": n["sign"].to_numpy().astype(np.int8),
            }
        )
        .sort_values("neuron_id", kind="stable")
        .reset_index(drop=True)
    )


def build(
    neurons: pd.DataFrame, interface: pd.DataFrame, fv: FlyvisParams
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Tables ``units``, ``inputs`` (edges into units) and ``outputs`` (units onto VPNs), and the record.

    ``neurons``: neuron_id, type, side, sign. ``interface``: the frozen interface edges (pre, post, count,
    pre_class, part).
    """
    units = select_units(neurons, interface)
    ids = units["neuron_id"].to_numpy()
    by_id = neurons.set_index("neuron_id")
    by_unit = units.set_index("neuron_id")
    e = interface.loc[interface["post"].isin(ids), ["pre", "post", "count", "pre_class"]]
    from_unit = e["pre"].isin(ids).to_numpy()
    from_flyvis = (e["pre_class"] == "flyvis").to_numpy() & ~from_unit
    keep = from_unit | from_flyvis
    e = e[keep].assign(source=np.where(from_unit, "unit", "flyvis")[keep])
    e["malecns_type"] = by_id["type"].reindex(e["pre"]).astype(object).to_numpy()
    e["sign"] = by_id["sign"].reindex(e["pre"]).to_numpy().astype(np.int8)
    e["post_type"] = by_unit["type"].reindex(e["post"]).to_numpy()
    # per-offset mean count: offsets are pooled, so the class is (presynaptic type, unit type)
    e["mean_count"] = e.groupby(["malecns_type", "post_type"])["count"].transform("mean").astype(np.float64)
    pre_side = by_id["side"].reindex(e["pre"]).to_numpy()
    unit_side = by_unit["side"].reindex(e["post"]).to_numpy()
    e["eye"] = np.where(
        e["source"] == "flyvis", np.where(np.isin(pre_side, EYES), pre_side, unit_side), None
    ).astype(object)
    # a male-cns type maps to one or more flyvis types (R1-R6, CT1), each with weight 1 / n
    fmap = malecns_flyvis_map(sorted(set(e.loc[e["source"] == "flyvis", "malecns_type"].dropna())))
    pairs = zip(e["malecns_type"], e["source"], strict=True)
    targets = [fmap.get(t, (None,)) if s == "flyvis" else (None,) for t, s in pairs]
    e = e.assign(flyvis_type=targets, weight=[1.0 / len(t) for t in targets]).explode("flyvis_type")
    if (e["source"].eq("flyvis") & e["flyvis_type"].isna()).any():
        raise ValueError("an edge from a flyvis-class neuron has no flyvis type")
    by_type = fv.edges.groupby("source_type")["strength"].median()
    by_sign = fv.edges.groupby("sign")["strength"].median()
    has_type = e["flyvis_type"].isin(by_type.index).to_numpy()
    e["scale"] = np.where(
        has_type, e["flyvis_type"].map(by_type), e["sign"].astype(np.float64).map(by_sign)
    ).astype(np.float64)
    e["scale_rule"] = np.where(has_type, "source_type", "sign").astype(object)
    e["flyvis_type"] = e["flyvis_type"].astype(object)
    inputs = e[
        [
            "post",
            "pre",
            "source",
            "malecns_type",
            "flyvis_type",
            "eye",
            "count",
            "mean_count",
            "sign",
            "scale",
            "scale_rule",
            "weight",
        ]
    ].astype({"post": np.int64, "pre": np.int64, "count": np.int64, "source": object})
    inputs = inputs.sort_values(["post", "pre", "flyvis_type"], kind="stable").reset_index(drop=True)
    onto_vpn = (interface["part"] == "onto_vpn") & interface["pre"].isin(ids)
    o = interface.loc[onto_vpn, ["post", "pre", "count"]]
    outputs = o.assign(sign=by_unit["sign"].reindex(o["pre"]).to_numpy().astype(np.int8))
    outputs = outputs.astype({"post": np.int64, "pre": np.int64, "count": np.int64})
    outputs = outputs.sort_values(["post", "pre"], kind="stable").reset_index(drop=True)
    record = {
        "schema": SCHEMA,
        "families": list(FAMILIES),
        "flyvis_tensors": list(TENSORS),
        "tau_s": float(fv.tau.median()),
        "rest": float(fv.rest.median()),
        "tau_rest_rule": "median over the member's 65 per-type values; Euler uses max(tau, dt) as flyvis",
        "scale_rule": "median edges_syn_strength of the flyvis edge types from the presynaptic flyvis type; "
        "from a unit or a flyvis type without outgoing edges, of all edge types with the presynaptic sign",
        "scale_by_sign": {str(int(k)): float(v) for k, v in by_sign.items()},
        "count_rule": "mean count over the male-cns edges of the (presynaptic type, unit type) class; "
        "column offsets pooled (input-map column_assignment placeholder)",
        "sign_rule": "male-cns sign of the presynaptic neuron (docs/01 rule, as column_to_vpn)",
        "multiple": "not part of the hash: D1 gate (b) picks 1, 0.5 or 2 (else no units)",
    }
    return {"units": units, "inputs": inputs, "outputs": outputs}, record


def input_shares(interface: pd.DataFrame, units: pd.DataFrame) -> dict[str, int]:
    """Synapses into and out of the units by partner class: what is driven and what is left out."""
    ids = units["neuron_id"].to_numpy()
    into = interface[interface["post"].isin(ids)]
    cls = np.where(into["pre"].isin(ids), "unit", into["pre_class"])
    syn_in = into.groupby(cls)["count"].sum()
    out = interface[interface["pre"].isin(ids) & ~interface["post"].isin(ids)]
    syn_out = out.groupby("part")["count"].sum()
    return {
        **{f"in_from_{k}": int(v) for k, v in syn_in.items()},
        **{f"out_{k}_not_unit": int(v) for k, v in syn_out.items()},
    }


# -- hash, freeze, load -----------------------------------------------------------------------------------


def unit_hash(tables: dict[str, pd.DataFrame], record: dict[str, Any]) -> str:
    """SHA-256 over the record and each table's content hash."""
    content = {n: content_hash(t, tuple(t.columns)) for n, t in sorted(tables.items())}
    return sha256_hex(canonical_json({"record": record, "tables": content}))


def freeze(
    tables: dict[str, pd.DataFrame],
    record: dict[str, Any],
    sources: dict[str, Any],
    root: Path = DERIVED_ROOT,
) -> Path:
    """Write ``root/<id>/`` (id: first 16 hex of :func:`unit_hash`), read-only; an existing id is checked."""
    h = unit_hash(tables, record)
    out = Path(root) / h[:16]
    if (out / "manifest.yaml").is_file():
        load(out, expect=h)
        return out
    tmp = out.with_name(f".{out.name}.partial")
    tmp.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, t in tables.items():
        p = tmp / f"{name}.parquet"
        pq.write_table(pa.Table.from_pandas(t, preserve_index=False), p, compression="zstd")
        os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        files[p.name] = {"rows": len(t), "sha256": sha256_file(p)}
    doc = {
        "schema": SCHEMA,
        "sha256": h,
        "built_by": "flybrain/frontend/ol_units/units.py",
        "built_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "sources": sources,
        "record": record,
        "files": files,
    }
    (tmp / "manifest.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    os.chmod(tmp / "manifest.yaml", stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    tmp.rename(out)
    return out


def load(path: Path, expect: str | None = None) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Tables and manifest of a frozen build; every file hash and the unit hash are recomputed."""
    path = Path(path)
    doc = yaml.safe_load((path / "manifest.yaml").read_text(encoding="utf-8"))
    for name, meta in doc["files"].items():
        if sha256_file(path / name) != meta["sha256"]:
            raise ValueError(f"{path / name}: SHA-256 does not match the manifest")
    tables = {n.removesuffix(".parquet"): pq.read_table(path / n).to_pandas() for n in doc["files"]}
    h = unit_hash(tables, doc["record"])
    if h != doc["sha256"] or (expect is not None and h != expect):
        raise ValueError(f"{path}: unit hash {h} != recorded {doc['sha256']} (expected {expect})")
    return tables, doc


# -- the operator -----------------------------------------------------------------------------------------


def pooled_rates(activity: np.ndarray) -> np.ndarray:
    """(..., 2, n_types, 721) flyvis voltages -> (..., 2 * n_types) mean f(V) per eye and type."""
    f = np.maximum(np.asarray(activity, dtype=np.float64), 0.0)
    count = np.isfinite(f).sum(-1)
    mean = np.nansum(f, -1) / np.maximum(count, 1)
    return mean.reshape(*mean.shape[:-2], -1)


class OlUnits:
    """The units as a stepping component: :meth:`reset`, :meth:`step` and :meth:`run` return the VPN
    current term I_k / g_fe of the units, ordered as ``vpn_ids``."""

    def __init__(
        self,
        tables: dict[str, pd.DataFrame],
        record: dict[str, Any],
        cell_types: tuple[str, ...],
        vpn_ids: np.ndarray,
        multiple: float = 1.0,
        *,
        substeps: int = 1,
        tau_min_s: float = 0.0,
        unit_edges: bool = True,
        normalise: bool = False,
    ) -> None:
        """The keywords are the variants of docs/decisions/wp1-ol-units.md ("Variants"); their defaults are
        the rule as written. ``substeps``: Euler steps per frame, flyvis input held; ``tau_min_s``: floor
        on tau; ``unit_edges``: keep unit-to-unit edges; ``normalise``: divide each edge by the number of
        presynaptic neurons of its male-cns type onto the unit (one per-offset term per type, as flyvis)."""
        self.unit_ids = tables["units"]["neuron_id"].to_numpy(np.int64)
        self.vpn_ids = np.asarray(vpn_ids, dtype=np.int64)
        self.rest, self.dt, self.substeps = record["rest"], NATIVE_DT_S, substeps
        h = self.dt / substeps
        self.rate = h / max(record["tau_s"], tau_min_s, h)
        n_u, n_t = len(self.unit_ids), len(cell_types)
        slot = {t: i for i, t in enumerate(cell_types)}
        i = tables["inputs"]
        if not unit_edges:
            i = i[i["source"] == "flyvis"]
        w = multiple * (i["sign"] * i["mean_count"] * i["scale"] * i["weight"]).to_numpy(np.float64)
        if normalise:
            w = w / i.groupby(["post", "malecns_type"])["pre"].transform("nunique").to_numpy(np.float64)
        row = np.searchsorted(self.unit_ids, i["post"].to_numpy())
        fly = (i["source"] == "flyvis").to_numpy()
        eye = (i["eye"][fly] == "L").to_numpy(np.int64)
        src = eye * n_t + i["flyvis_type"][fly].map(slot).to_numpy(np.int64)
        self.B = sp.csr_matrix((w[fly], (row[fly], src)), shape=(n_u, 2 * n_t))
        col = np.searchsorted(self.unit_ids, i["pre"][~fly].to_numpy())
        self.U = sp.csr_matrix((w[~fly], (row[~fly], col)), shape=(n_u, n_u))
        o = tables["outputs"]
        if not np.isin(o["post"], self.vpn_ids).all():
            raise ValueError("a unit output targets a neuron outside vpn_ids")
        val = (o["sign"] * o["count"]).to_numpy(np.float64)
        rc = (
            np.searchsorted(self.vpn_ids, o["post"].to_numpy()),
            np.searchsorted(self.unit_ids, o["pre"].to_numpy()),
        )
        self.O = sp.csr_matrix((val, rc), shape=(len(self.vpn_ids), n_u))
        self.v = self.x = None

    def _update(self, v: np.ndarray, x: np.ndarray) -> np.ndarray:
        bx = self.B @ x
        for _ in range(self.substeps):
            drive = bx + self.U @ np.maximum(v, 0.0)
            v = v + self.rate * (-v + self.rest + drive)
        return v

    def reset(self, activity0: np.ndarray) -> None:
        """Steady state after 1 s of the flyvis activity ``activity0`` (2, n_types, 721), as flyvis' own."""
        self.x = pooled_rates(activity0)
        self.v = np.full(len(self.unit_ids), self.rest)
        for _ in range(round(1.0 / self.dt)):
            self.v = self._update(self.v, self.x)

    def step(self, activity: np.ndarray) -> np.ndarray:
        """One native step: the flyvis activity after this step (2, n_types, 721) -> I_k / g_fe (n_vpn,)."""
        self.v = self._update(self.v, self.x)
        self.x = pooled_rates(activity)
        return self.O @ np.maximum(self.v, 0.0)

    def run(self, activity: np.ndarray, activity0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(T, 2, n_types, 721) -> unit voltages (T, n_units) and currents (T, n_vpn), from :meth:`reset`."""
        self.reset(activity0)
        v, cur = [], []
        for a in activity:
            cur.append(self.step(a))
            v.append(self.v.copy())
        return np.stack(v), np.stack(cur)
