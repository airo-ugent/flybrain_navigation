"""Neurotransmitter-to-sign rules (docs/05 section 1.4; docs/01 "Files, weights and signs").

male-cns v1.0: ``consensusNt`` (acetylcholine and monoamines excitatory, GABA and glutamate
inhibitory, as in the Shiu model); where it is unclear, ``celltypePredictedNt`` if it names GABA or
glutamate; every other neuron stays excitatory and is tagged ``default`` so the sensitivity run that
removes their outputs can find it.

FlyWire v783 (docs/05 section 1.4): the per-neuron prediction [Eckstein et al. 2024] from the FlyWire
neuron annotation table (``nt_type``, tagged ``neuron_prediction``), then the per-type majority where
a type is known (``type_majority``). Without that table the loader falls back to a proxy rebuilt from
the per-connection probabilities of ``proofread_connections_783`` (output-synapse-weighted mean, arg
max, tagged ``connection_proxy``); it disagrees with Shiu's signs for about 4% of presynaptic
neurons. For the E1 replication the loader can instead copy Shiu's ``Excitatory`` column
(``shiu_table``). Same GABA and glutamate rule throughout.

Histamine counts as a monoamine, hence excitatory, under the docs/01 wording; it matters only for
photoreceptor outputs, which the core excludes (docs/05 section 4.1).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

INHIBITORY = frozenset({"gaba", "glutamate"})
EXCITATORY = frozenset({"acetylcholine", "dopamine", "octopamine", "serotonin", "histamine"})
KNOWN = INHIBITORY | EXCITATORY

# FlyWire column stems in proofread_connections_783 -> transmitter names used here.
FLYWIRE_NT = {
    "gaba": "gaba",
    "ach": "acetylcholine",
    "glut": "glutamate",
    "oct": "octopamine",
    "ser": "serotonin",
    "da": "dopamine",
}

# sign_source values
CONSENSUS = "consensus"
CELLTYPE_PREDICTED = "celltype_predicted"
NEURON_PREDICTION = "neuron_prediction"  # FlyWire annotation table nt_type (Eckstein et al. 2024)
CONNECTION_PROXY = "connection_proxy"  # FlyWire per-connection probabilities, synapse-weighted
SHIU_TABLE = "shiu_table"  # Excitatory column of Shiu et al.'s Connectivity_783.parquet
TYPE_MAJORITY = "type_majority"
DEFAULT = "default"
SIGN_SOURCES = (
    CONSENSUS,
    CELLTYPE_PREDICTED,
    NEURON_PREDICTION,
    CONNECTION_PROXY,
    SHIU_TABLE,
    TYPE_MAJORITY,
    DEFAULT,
)


def nt_to_sign(nt: pd.Series) -> np.ndarray:
    """-1 for GABA and glutamate, +1 for everything else (int8)."""
    return np.where(nt.str.lower().isin(INHIBITORY).to_numpy(), -1, 1).astype(np.int8)


def malecns_signs(consensus: pd.Series, celltype_predicted: pd.Series) -> pd.DataFrame:
    """Apply the male-cns rule; returns columns nt, sign (int8), sign_source, aligned to the input."""
    cons = consensus.astype("string").str.lower().fillna("unclear")
    ctp = celltype_predicted.astype("string").str.lower().fillna("unclear")
    use_cons = cons.isin(KNOWN)
    use_ctp = ~use_cons & ctp.isin(INHIBITORY)
    nt = cons.where(use_cons, ctp.where(use_ctp, "unclear"))
    source = np.where(use_cons, CONSENSUS, np.where(use_ctp, CELLTYPE_PREDICTED, DEFAULT))
    return pd.DataFrame(
        {"nt": nt.astype(object).to_numpy(), "sign": nt_to_sign(nt), "sign_source": source},
        index=consensus.index,
    )


def type_majority(neuron_nt: pd.Series, types: pd.Series, weight: pd.Series | None = None) -> pd.Series:
    """Per-type majority of per-neuron calls, aligned to the input.

    ``types`` holds a type name or NA; NA keeps the neuron's own call. Ties go to the transmitter with
    the larger summed ``weight`` (for example output synapses), then alphabetically, so the result is
    deterministic. Neurons whose own call is unknown do not vote.
    """
    w = pd.Series(1.0, index=neuron_nt.index) if weight is None else weight.astype(float)
    df = pd.DataFrame({"nt": neuron_nt, "type": types, "w": w})
    voters = df[df["type"].notna() & df["nt"].isin(KNOWN)]
    votes = voters.groupby(["type", "nt"]).agg(n=("w", "size"), w=("w", "sum")).reset_index()
    votes = votes.sort_values(["type", "n", "w", "nt"], ascending=[True, False, False, True])
    winner: Mapping[str, str] = votes.drop_duplicates("type").set_index("type")["nt"].to_dict()
    mapped = df["type"].map(winner)
    return mapped.where(mapped.notna(), df["nt"])
