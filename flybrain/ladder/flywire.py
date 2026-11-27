"""The rewire source on FlyWire v783 (N7; docs/04 E4, docs/05 1.4), with the rules of :mod:`.source`.

The frozen FlyWire interface (:mod:`flybrain.frontend.vpn_interface.flywire`) is checked against the
loaded graph edge for edge. Signs follow the docs/05 1.4 rule (per-type majority of the per-neuron
predictions; PI ruling of 2026-10-07 in docs/decisions/wp1-e1-replication-signs.md). The core is every
neuron that is neither optic-lobe nor flyvis (``source_class == "core"``, VPNs included; FlyWire is
brain only); the DN pool is every ``descending`` neuron. The N3c class is the annotation table's
``ito_lee_hemilineage`` (``putative_primary``, ``primary``, ``no_lineage`` count as missing), else the
primary neuropil from the per-neuron neuropil tables plus the table's ``super_class``. There is no FlyWire
input map yet, so the source hashes name the interface and the class table instead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from flybrain.config import canonical_json, sha256_hex
from flybrain.connectome import flywire_mapping as fm
from flybrain.connectome.flywire import load_flywire
from flybrain.connectome.sources import DATA_ROOT
from flybrain.frontend.vpn_interface.build import load_interface
from flybrain.frontend.vpn_interface.build import verify as verify_interface

from .source import Source, coarse_class, rewirable_mask

INTERFACE = DATA_ROOT / "derived" / "vpn_interface_flywire" / "33061fdbba8ab921"


def load_flywire_source(tie_rule: str) -> Source:
    """FlyWire v783 with docs/05 signs, the frozen FlyWire interface checked, the rewirable set marked."""
    doc = verify_interface(INTERFACE)
    g = load_flywire()
    nb = fm.load_neurons()
    ids = g.neurons["neuron_id"].to_numpy()
    if not np.array_equal(ids, nb["neuron_id"].to_numpy()):
        raise ValueError("mapping and loader neuron sets differ")
    pre, post = g.edges["pre"].to_numpy(), g.edges["post"].to_numpy()
    count = g.edges["count"].to_numpy()
    e = fm.edge_counts(fm.connection_rows(ids))
    if not (
        np.array_equal(e["pre"].to_numpy(), ids[pre])
        and np.array_equal(e["post"].to_numpy(), ids[post])
        and np.array_equal(e["count"].to_numpy(), count)
    ):
        raise ValueError("neuropil-resolved edges and connectome weights disagree edge for edge")
    count_ol = e["count_ol"].to_numpy()
    vpn = np.isin(ids, pd.read_parquet(INTERFACE / "vpn_neurons.parquet")["neuron_id"].to_numpy())
    dn = np.isin(ids, pd.read_parquet(INTERFACE / "dn_pool.parquet")["neuron_id"].to_numpy())
    core = (nb["source_class"] == "core").to_numpy()
    rew = rewirable_mask(core, vpn, pre, post, count, count_ol, tie_rule)

    iface = load_interface(INTERFACE)
    n = len(ids)
    iface_keys = np.sort(
        np.searchsorted(ids, iface["pre"].to_numpy()).astype(np.int64) * n
        + np.searchsorted(ids, iface["post"].to_numpy())
    )
    keys = pre.astype(np.int64) * n + post
    if not np.array_equal(keys[vpn[post] | (2 * count_ol > count)], iface_keys):
        raise ValueError("the frozen FlyWire interface is not the docs/05 2.5 edge set of this graph")
    neurons = pd.DataFrame(
        {
            "neuron_id": ids,
            "sign": g.neurons["sign"].to_numpy(),
            "type": nb["type"].to_numpy(),
            "side": nb["side"].to_numpy(),
            "core": core,
            "vpn": vpn,
            "dn": dn,
            "superclass": nb["superclass"].to_numpy(),
        }
    )
    neuropil = fm.primary_neuropil(fm.neuron_neuropil_counts(ids)).reindex(ids).reset_index(drop=True)
    neurons["coarse_class"] = coarse_class(
        pd.Series(nb["hemilineage"].to_numpy(), dtype=object),
        neuropil,
        pd.Series(nb["flywire_superclass"].to_numpy()),
    ).to_numpy()
    hashes = {
        "dataset": "flywire v783",
        "connectome": g.content_hash(),
        "vpn_interface": doc["interface_content_sha256"],
        "vpn_interface_dir": doc["hash"],
        "coarse_classes": sha256_hex(canonical_json(neurons["coarse_class"].tolist())),
        "tie_rule": tie_rule,
    }
    return Source(neurons, pre, post, count, rew, hashes)
