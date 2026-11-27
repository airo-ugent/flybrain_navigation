"""Connectome loaders on the committed male-cns fixture: schema, sign rule, CSR, determinism."""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest
import yaml

from flybrain.connectome import malecns
from flybrain.connectome.fixture import FIXTURE_DIR, FIXTURE_MANIFEST
from flybrain.connectome.graph import EDGE_COLUMNS, NEURON_COLUMNS, ConnectomeGraph, format_summary
from flybrain.connectome.signs import malecns_signs
from flybrain.connectome.sources import MissingTablesError, manifest_hashes

# Pinned from the fixture build of 2026-10-07 (data/manifests/fixture.yaml); a change here means the
# fixture, the loader or the hash scheme changed.
FIXTURE_NEURONS = 304
FIXTURE_EDGES = 15_538
FIXTURE_SYNAPSES = 244_278
FIXTURE_HASH = "55d95889b8d2ed30a0c1c33c4b58f5bc62ddb898feecd9fda577889a08014d33"


@pytest.fixture(scope="module")
def graph() -> ConnectomeGraph:
    return malecns.load_malecns(FIXTURE_DIR, manifest=FIXTURE_MANIFEST, verify=True)


def test_fixture_size_and_manifest():
    files = sorted(FIXTURE_DIR.iterdir())
    assert [p.name for p in files] == sorted(manifest_hashes(FIXTURE_MANIFEST))
    assert sum(p.stat().st_size for p in files) < 5_000_000
    assert all(p.stat().st_size < 1_000_000 for p in files)


def test_schema(graph):
    assert list(graph.neurons.columns[: len(NEURON_COLUMNS)]) == list(NEURON_COLUMNS)
    assert list(graph.edges.columns) == list(EDGE_COLUMNS)
    assert graph.validate() is graph
    assert (graph.n_neurons, graph.n_edges) == (FIXTURE_NEURONS, FIXTURE_EDGES)
    assert int(graph.edges["count"].sum()) == FIXTURE_SYNAPSES
    assert graph.missing_tables == ()
    assert graph.sources == manifest_hashes(FIXTURE_MANIFEST)


def test_neuron_filter(graph):
    meta = yaml.safe_load(FIXTURE_MANIFEST.read_text(encoding="utf-8"))
    ids = set(graph.neurons["neuron_id"].tolist())
    assert set(meta["dn_bodies"]) <= ids
    assert not ids & set(meta["unclassified_bodies"])
    assert not ids & set(meta["unannotated_bodies"])
    assert graph.neurons["superclass"].notna().all()
    dns = graph.neurons[graph.neurons["type"].isin(["DNa01", "DNa02"])]
    assert len(dns) == 4 and set(dns["side"]) == {"L", "R"}


def test_sign_rule_on_fixture(graph):
    n = graph.neurons
    expect = malecns_signs(n["consensus_nt"], n["celltype_predicted_nt"])
    assert np.array_equal(n["sign"].to_numpy(), expect["sign"].to_numpy())
    inhibitory = n["nt"].isin(["gaba", "glutamate"]).to_numpy()
    assert np.array_equal(n["sign"].to_numpy() == -1, inhibitory)
    e = graph.edges
    assert np.array_equal(e["weight"].to_numpy(), n["sign"].to_numpy()[e["pre"]] * e["count"].to_numpy())
    assert (e["count"] > 0).all()


def test_csr(graph):
    w = graph.to_csr(orientation="post_pre")
    n = graph.n_neurons
    assert w.shape == (n, n) and w.nnz == graph.n_edges
    assert w.sum() == pytest.approx(float(graph.edges["weight"].sum()))
    first = graph.edges.iloc[0]
    assert w[first["post"], first["pre"]] == first["weight"]
    assert (graph.to_csr(orientation="pre_post") != w.T).nnz == 0
    c = graph.to_csr(values="count", dtype=np.int64)
    assert c.data.min() > 0 and c.sum() == FIXTURE_SYNAPSES
    in_strength = np.bincount(graph.edges["post"], weights=graph.edges["weight"], minlength=n)
    assert np.allclose(w @ np.ones(n), in_strength)


def test_csr_default_is_engine_orientation(graph):
    """The default CSR is pre x post, the engines' convention; passing the graph itself is equivalent."""
    from flybrain.core.engine import as_signed_csr

    w = graph.to_csr()
    first = graph.edges.iloc[0]
    assert w[first["pre"], first["post"]] == first["weight"]
    assert (w != graph.to_csr(orientation="pre_post")).nnz == 0
    out_strength = np.bincount(graph.edges["pre"], weights=graph.edges["weight"], minlength=graph.n_neurons)
    assert np.allclose(np.asarray(w.sum(axis=1)).ravel(), out_strength)
    assert (as_signed_csr(graph) != as_signed_csr(w)).nnz == 0


def test_determinism(graph):
    again = malecns.load_malecns(FIXTURE_DIR, manifest=FIXTURE_MANIFEST)
    assert again.content_hash() == graph.content_hash() == FIXTURE_HASH
    pd.testing.assert_frame_equal(again.edges, graph.edges)


def test_hash_sensitive_to_sign(graph):
    neurons = graph.neurons.copy()
    neurons.loc[0, "sign"] = -neurons.loc[0, "sign"]
    neurons.loc[0, "nt"] = "flipped"
    edges = graph.edges.copy()
    out = edges["pre"] == 0
    edges.loc[out, "weight"] = -edges.loc[out, "weight"]
    flipped = ConnectomeGraph(graph.dataset, graph.version, neurons, edges).validate()
    assert flipped.content_hash() != graph.content_hash()


def test_validate_rejects_bad_weight(graph):
    edges = graph.edges.copy()
    edges.loc[0, "weight"] = edges.loc[0, "weight"] + 1
    with pytest.raises(ValueError, match="weight"):
        ConnectomeGraph(graph.dataset, graph.version, graph.neurons, edges).validate()


def test_validate_rejects_unsorted_neurons(graph):
    neurons = graph.neurons.iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError, match="sorted"):
        ConnectomeGraph(graph.dataset, graph.version, neurons, graph.edges).validate()


def test_summary(graph):
    s = graph.summary()
    assert s["neurons"] == FIXTURE_NEURONS and s["edges"] == FIXTURE_EDGES
    assert sum(s["superclass"].values()) == FIXTURE_NEURONS
    assert sum(s["sign_source"].values()) == FIXTURE_NEURONS
    assert s["excitatory_edges"] + s["inhibitory_edges"] == FIXTURE_EDGES
    assert "descending_neuron" in format_summary(s)


def test_missing_neurotransmitter_table(tmp_path):
    for name in (malecns.ANNOTATIONS, malecns.WEIGHTS["all"]):
        shutil.copy(FIXTURE_DIR / name, tmp_path / name)
    g = malecns.load_malecns(tmp_path, manifest=None)
    assert g.missing_tables == (malecns.NEUROTRANSMITTERS,)
    assert (g.neurons["sign"] == 1).all() and (g.neurons["sign_source"] == "default").all()
    assert g.n_edges == FIXTURE_EDGES


def test_missing_weights_table(tmp_path):
    shutil.copy(FIXTURE_DIR / malecns.ANNOTATIONS, tmp_path / malecns.ANNOTATIONS)
    with pytest.raises(MissingTablesError) as err:
        malecns.load_malecns(tmp_path, manifest=None)
    assert malecns.WEIGHTS["all"] in err.value.missing
    assert malecns.NEUROTRANSMITTERS in err.value.missing


def test_verify_detects_tampering(tmp_path):
    for p in FIXTURE_DIR.iterdir():
        shutil.copy(p, tmp_path / p.name)
    bad = tmp_path / "manifest.yaml"
    text = FIXTURE_MANIFEST.read_text().replace(
        manifest_hashes(FIXTURE_MANIFEST)[malecns.ANNOTATIONS], "0" * 64
    )
    bad.write_text(text)
    with pytest.raises(ValueError, match="does not match"):
        malecns.load_malecns(tmp_path, manifest=bad, verify=True)
