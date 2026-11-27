"""The VPN interface and the mapping table on FlyWire v783 (N7; docs/05 sections 1.4 and 2.5).

The male-cns rules and code of :mod:`.build` (VPN set, DN-projecting flag, interface edges, audit,
freezing) applied to the FlyWire neurons and edges of :mod:`flybrain.connectome.flywire_mapping`. Writes
``data/derived/vpn_interface_flywire/<hash>/`` (frozen): the build's tables, ``dn_pool.parquet`` (every
FlyWire ``descending`` neuron) and the mapping tables ``map_types``, ``map_vpn_families``,
``map_dn_families``, ``map_superclasses``, ``map_flyvis_types`` and ``map_neuropils`` (``.parquet``),
each with its content hash in ``manifest.yaml``. No column fields are read: the front end on FlyWire's
columns (Matsliah et al. 2024 columns, eyemap_T4 directions) is not built here. Run::

    scripts/polite_run.sh -c 8 -m 48G -- uv run --frozen python -I -m flybrain.frontend.vpn_interface.flywire
"""

from __future__ import annotations

import argparse
import datetime as _dt
import sys
from dataclasses import asdict

import numpy as np
import yaml

from flybrain.connectome import flywire_mapping as fm
from flybrain.connectome.sources import DATA_ROOT
from flybrain.provenance.run_card import REPO_ROOT, default_tracking_uri, log, log_run_card, plain_run_card
from flybrain.viz.figures import log_figures, save_themed

from .build import (
    DEFAULT_PARAMS,
    EDGE_HASH_COLUMNS,
    InterfaceBuild,
    audit,
    content_hash,
    directory_hash,
    interface_edges,
    vpn_tables,
    write_outputs,
)
from .figure import audit_stacked_bar, missing_types_bar
from .types import DN_SUPERCLASSES, VPN_SUPERCLASSES, is_flyvis_type

DERIVED_ROOT = DATA_ROOT / "derived" / "vpn_interface_flywire"
EXPERIMENT_DIR = "N7_flywire"
MLFLOW_EXPERIMENT = "WP1-ladder"


def build() -> InterfaceBuild:
    """Build every table on FlyWire, write them frozen under ``DERIVED_ROOT/<hash>/`` and return them."""
    params = DEFAULT_PARAMS
    neurons = fm.load_neurons()
    ids = neurons["neuron_id"].to_numpy()
    vpn_sc = neurons["superclass"].isin(VPN_SUPERCLASSES).to_numpy()
    if not np.array_equal(is_flyvis_type(neurons["type"])[vpn_sc], fm.is_flyvis(neurons["type"])[vpn_sc]):
        raise ValueError("a FlyWire VPN type is a flyvis type under one naming only; vpn_tables would differ")
    rows = fm.connection_rows(ids)
    edges = fm.edge_counts(rows)
    nroi = fm.neuron_neuropil_counts(ids)
    log(f"{len(neurons):,} neurons, {len(rows):,} connection rows, {len(edges):,} edges")
    vpn, types = vpn_tables(neurons, edges, params)
    iface = interface_edges(edges, neurons, vpn["neuron_id"].to_numpy())
    iface_hash = content_hash(iface, EDGE_HASH_COLUMNS)
    by_type, inputs, missing = audit(neurons, edges, nroi, vpn, types)
    dn = neurons.loc[neurons["superclass"].isin(DN_SUPERCLASSES), ["neuron_id", "type", "side"]]
    mc = fm.malecns_neurons()
    tmap = fm.type_table(neurons, mc)
    tables = {
        "vpn_neurons.parquet": vpn,
        "vpn_types.parquet": types,
        "dn_pool.parquet": dn.reset_index(drop=True),
        "interface_edges.parquet": iface,
        "audit_by_type.parquet": by_type,
        "audit_inputs.parquet": inputs,
        "audit_missing_types.parquet": missing,
        "map_types.parquet": tmap,
        "map_vpn_families.parquet": fm.family_table(tmap, "vpn"),
        "map_dn_families.parquet": fm.family_table(tmap, "dn"),
        "map_superclasses.parquet": fm.superclass_table(neurons, mc),
        "map_flyvis_types.parquet": fm.flyvis_table(neurons, mc),
        "map_neuropils.parquet": fm.neuropil_totals(rows),
    }
    sources = {"dataset": "flywire v783", **fm.source_hashes()}
    out = DERIVED_ROOT / directory_hash(sources, params)
    manifest = {
        "schema": "vpn-interface-flywire/0.1",
        "hash": out.name,
        "interface_content_sha256": iface_hash,
        "interface_hash_columns": list(EDGE_HASH_COLUMNS),
        "dataset": "flywire",
        "version": "v783",
        "licence": "CC-BY-4.0 (connectivity); annotation table licence open (no licence declared upstream)",
        "built_by": "flybrain/frontend/vpn_interface/flywire.py",
        "sources": sources,
        "params": asdict(params),
        "edge_neuropil": "connection-table rows (pre, post, neuropil): count_ol sums an edge's rows in "
        + ", ".join(fm.OPTIC_LOBE)
        + " (either side)",
        "counts": counts(neurons, mc, edges, vpn, types, dn, iface, missing, tmap),
    }
    write_outputs(out, tables, manifest)
    log(f"wrote {out} (interface content SHA-256 {iface_hash})")
    return InterfaceBuild(out, manifest, by_type, missing)


def counts(neurons, mc, edges, vpn, types, dn, iface, missing, tmap) -> dict:
    def match(mask) -> dict:
        return {k: int(v) for k, v in tmap.loc[mask, "match"].value_counts().items()}

    mc_vpn = mc[mc["superclass"].isin(VPN_SUPERCLASSES) & ~is_flyvis_type(mc["type"])]
    mc_dn = mc[mc["superclass"].isin(DN_SUPERCLASSES)]

    vpn_fw, vpn_mc = tmap["flywire_vpn"], tmap["malecns_vpn"]
    dn_fw, dn_mc = tmap["flywire_dn"], tmap["malecns_dn"]
    named = tmap["match"] == "both"
    return {
        "neurons": len(neurons),
        "neurons_by_source_class": {k: int(v) for k, v in neurons["source_class"].value_counts().items()},
        "neurons_unannotated": int(neurons["flywire_superclass"].isna().sum()),
        "neurons_untyped": int(neurons["type"].isna().sum()),
        "edges": len(edges),
        "synapses": int(edges["count"].sum()),
        "vpn_neurons": len(vpn),
        "vpn_types": len(types),
        "vpn_types_dn_projecting": int(types["dn_projecting"].sum()),
        "dn_pool": len(dn),
        "dn_types": int(dn["type"].nunique()),
        "interface_edges": len(iface),
        "interface_synapses": int(iface["count"].sum()),
        "interface_edges_by_part": {k: int(v) for k, v in iface["part"].value_counts().items()},
        "missing_ol_types_onto_audited": int((missing["syn_audited"] > 0).sum()),
        "types_by_match": match(slice(None)),
        "vpn_types_by_match": match(vpn_fw | vpn_mc),
        "dn_types_by_match": match(dn_fw | dn_mc),
        "flywire_neurons_in_name_matched_types": float(
            tmap.loc[named, "flywire_n"].sum() / max(tmap["flywire_n"].sum(), 1)
        ),
        "flywire_vpn_neurons_in_name_matched_types": float(
            tmap.loc[named & vpn_fw, "flywire_n"].sum() / max(tmap.loc[vpn_fw, "flywire_n"].sum(), 1)
        ),
        "flywire_dn_neurons_in_name_matched_types": float(
            tmap.loc[named & dn_fw, "flywire_n"].sum() / max(tmap.loc[dn_fw, "flywire_n"].sum(), 1)
        ),
        "malecns_vpn_neurons_with_flywireType_a_flywire_vpn_type": float(
            mc_vpn["flywire_type"].isin(set(vpn["type"])).mean()
        ),
        "malecns_dn_neurons_with_flywireType_a_flywire_dn_type": float(
            mc_dn["flywire_type"].isin(set(dn["type"].dropna())).mean()
        ),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args(argv)
    b = build()
    run = f"wp1-flywire-interface-{_dt.datetime.now():%Y%m%d-%H%M}"
    cfg = {
        "run_id": run,
        "paper": "A",
        "experiment": "E4",
        "work_package": "WP1",
        "step": "FlyWire v783 mapping table and frozen VPN interface for N7 (docs/05 1.4, 2.5)",
        "sources": b.manifest["sources"],
        "params": b.manifest["params"],
        "interface_dir": b.out.name,
        "interface_content_sha256": b.manifest["interface_content_sha256"],
        "stand_ins": "no synapse threshold (PI decision open); DN-projecting rule [design] as on male-cns",
    }
    card = plain_run_card(
        cfg, engine="none (anatomy)", task="N7 FlyWire mapping and interface (anatomy only)"
    )
    card.write(REPO_ROOT / "data" / "figures" / EXPERIMENT_DIR / run / "run_card.yaml")
    by = b.by_type
    kw = {"experiment": EXPERIMENT_DIR, "run": run}
    paths = save_themed(
        audit_stacked_bar, by[by["h3_target"] | by["extra_target"]], title="FlyWire: H3 targets and LC10a",
        source="FlyWire v783, all partners in the per-neuron neuropil tables",
        name="audit_h3_lc10a", **kw,
    )  # fmt: skip
    paths += save_themed(missing_types_bar, b.missing, name="missing_ol_types", **kw)
    print(yaml.safe_dump(b.manifest["counts"], sort_keys=False))
    if not args.no_mlflow:
        import mlflow

        rid = log_run_card(card, experiment_name=MLFLOW_EXPERIMENT)
        client = mlflow.MlflowClient(tracking_uri=default_tracking_uri())
        for k, v in b.manifest["counts"].items():
            if isinstance(v, (int, float)):
                client.log_metric(rid, k, float(v))
        client.set_tag(rid, "interface_dir", b.out.name)
        client.set_tag(rid, "interface_content_sha256", b.manifest["interface_content_sha256"])
        log_figures(paths, rid, client=client)
        client.log_artifact(rid, str(b.out / "manifest.yaml"), artifact_path="tables")
        for name in ("map_types", "map_vpn_families", "map_dn_families", "map_flyvis_types"):
            client.log_artifact(rid, str(b.out / f"{name}.parquet"), artifact_path="tables")
        log(f"MLflow experiment {MLFLOW_EXPERIMENT}, run {rid}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
