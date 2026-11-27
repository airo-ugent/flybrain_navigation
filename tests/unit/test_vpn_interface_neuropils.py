"""Per-neuropil counts from syn-partners tables (flybrain.connectome.neuropils), synthetic files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather
import pyarrow.ipc as ipc
import pytest
import yaml

from flybrain.connectome import neuropils as npl


def _batch(pre, post, rois, dictionary):
    idx = pa.array([dictionary.index(r) if r is not None else None for r in rois], type=pa.int16())
    roi = pa.DictionaryArray.from_arrays(idx, pa.array(dictionary))
    n = len(pre)
    return pa.record_batch(
        {
            "x_pre": pa.array(np.zeros(n, np.int32)),
            "body_pre": pa.array(np.asarray(pre, np.int64)),
            "body_post": pa.array(np.asarray(post, np.int64)),
            "conf_post": pa.array(np.ones(n, np.float32)),
            "primary_post": roi,
        }
    )


def write_syn(path: Path, batches) -> None:
    # An IPC file holds one dictionary per field, so the batches are unified; chunks of 3 rows.
    table = pa.Table.from_batches(batches).unify_dictionaries()
    with ipc.new_file(str(path), table.schema) as w:
        for b in table.to_batches(max_chunksize=3):
            w.write_batch(b)


def test_roi_base_side_and_optic_lobe():
    assert npl.roi_base_side("LOP(R)") == ("LOP", "R")
    assert npl.roi_base_side("EB") == ("EB", None)
    assert npl.roi_base_side("HTct(UTct-T3)(L)") == ("HTct(UTct-T3)", "L")
    assert npl.is_optic_lobe("ME(L)") and npl.is_optic_lobe("AME(R)") and npl.is_optic_lobe("LA(R)")
    assert npl.is_optic_lobe("Optic-unspecified(L)")
    assert not npl.is_optic_lobe("PVLP(R)") and not npl.is_optic_lobe("<unspecified>")
    assert not npl.is_optic_lobe("LAL(R)")  # LAL is not LA


def test_aggregate_counts(tmp_path):
    d1 = ["<unspecified>", "LO(R)", "PVLP(R)"]
    d2 = ["ME(R)", "LO(R)", "PVLP(R)"]
    # neurons 10, 20, 30; body 99 is a fragment
    b1 = _batch([10, 10, 10, 20, 99], [20, 20, 30, 10, 20], ["LO(R)", "LO(R)", "PVLP(R)", None, "LO(R)"], d1)
    b2 = _batch([10, 20, 20, 30], [20, 30, 99, 10], ["PVLP(R)", "ME(R)", "ME(R)", "LO(R)"], d2)
    path = tmp_path / "syn.feather"
    write_syn(path, [b1, b2])
    ids = np.array([10, 20, 30], dtype=np.int64)
    c = npl.aggregate_syn_partners(path, ids, batches_per_chunk=1, consolidate_every=2)
    assert c.rois == sorted(c.rois)
    assert c.stats["rows"] == 9 and c.stats["rows_neuron_pair"] == 7 and c.stats["rows_null_roi"] == 1
    t = c.neuron_table().set_index(["neuron_id", "roi"])
    assert t.loc[(10, "LO(R)"), "pre"] == 2 and t.loc[(10, "PVLP(R)"), "pre"] == 2
    assert t.loc[(20, "LO(R)"), "post"] == 3  # two from 10, one from the fragment
    assert t.loc[(20, "ME(R)"), "pre"] == 2  # partner 99 counts in neuron totals
    assert t.loc[(10, "<unspecified>"), "post"] == 1  # null ROI -> <unspecified>
    e = c.edges.set_index(["pre", "post"])
    assert e.loc[(10, 20), "count"] == 3 and e.loc[(10, 20), "count_ol"] == 2
    assert e.loc[(20, 30), "count_ol"] == 1 and e.loc[(10, 30), "count_ol"] == 0
    assert (99 not in set(c.edges["pre"])) and (99 not in set(c.edges["post"]))
    assert int(c.edges["count"].sum()) == 7
    assert int(c.roi_totals.sum()) == 9
    # per-neuron pre totals equal the rows with that neuron as pre
    tot = c.neuron_table().groupby("neuron_id")["pre"].sum()
    assert tot.loc[10] == 4 and tot.loc[20] == 3 and tot.loc[30] == 1


def test_aggregate_independent_of_chunking(tmp_path):
    rng = np.random.default_rng(0)
    d = ["<unspecified>", "LO(L)", "LOP(L)", "SPS(L)", "GNG"]
    n = 200
    pre = rng.choice([1, 2, 3, 4, 5, 77], n)
    post = rng.choice([1, 2, 3, 4, 5, 88], n)
    rois = list(rng.choice(d, n))
    path = tmp_path / "syn.feather"
    write_syn(path, [_batch(pre, post, rois, d)])
    ids = np.arange(1, 6, dtype=np.int64)
    a = npl.aggregate_syn_partners(path, ids, batches_per_chunk=1, consolidate_every=3)
    b = npl.aggregate_syn_partners(path, ids, batches_per_chunk=100)
    pd.testing.assert_frame_equal(a.edges, b.edges)
    np.testing.assert_array_equal(a.pre, b.pre)
    np.testing.assert_array_equal(a.post, b.post)
    ref = pd.DataFrame({"pre": pre, "post": post, "ol": [npl.is_optic_lobe(r) for r in rois]})
    ref = (
        ref[ref.pre.isin(ids) & ref.post.isin(ids)]
        .groupby(["pre", "post"])
        .agg(count=("ol", "size"), count_ol=("ol", "sum"))
    )
    got = a.edges.set_index(["pre", "post"]).sort_index()
    np.testing.assert_array_equal(got["count"].to_numpy(), ref["count"].to_numpy())
    np.testing.assert_array_equal(got["count_ol"].to_numpy(), ref["count_ol"].to_numpy())


def test_rejects_unsorted_ids(tmp_path):
    path = tmp_path / "syn.feather"
    write_syn(path, [_batch([1], [2], ["GNG"], ["GNG"])])
    with pytest.raises(ValueError, match="sorted"):
        npl.aggregate_syn_partners(path, np.array([2, 1]))


def test_build_writes_hashed_dir(tmp_path):
    root = tmp_path / "raw"
    root.mkdir()
    feather.write_feather(
        pd.DataFrame(
            {"bodyId": [1, 2, 3, 4], "superclass": ["visual_projection", "ol_intrinsic", None, "x"]}
        ),
        root / npl.ANNOTATIONS,
    )
    write_syn(
        root / npl.SYN_PARTNERS["all"],
        [
            _batch(
                [2, 2, 1, 3], [1, 1, 4, 1], ["LO(R)", "PVLP(R)", "GNG", "LO(R)"], ["LO(R)", "PVLP(R)", "GNG"]
            )
        ],
    )
    out = npl.build_neuropil_counts(root, "all", tmp_path / "derived", manifest=None, log=lambda m: None)
    doc = yaml.safe_load((out / "manifest.yaml").read_text())
    assert (
        out.name == doc["hash"] == npl.output_hash({k: v["sha256"] for k, v in doc["sources"].items()}, "all")
    )
    assert doc["n_neurons"] == 3 and doc["stats"]["rows"] == 4
    npl.verify_outputs(out)
    edges = pd.read_parquet(out / "edge_roi_counts.parquet")
    assert edges.to_dict("records") == [
        {"pre": 1, "post": 4, "count": 1, "count_ol": 0},
        {"pre": 2, "post": 1, "count": 2, "count_ol": 1},
    ]
    # rebuild lands in the same directory with the same content hashes
    out2 = npl.build_neuropil_counts(root, "all", tmp_path / "derived", manifest=None, log=lambda m: None)
    assert out2 == out
    doc2 = yaml.safe_load((out2 / "manifest.yaml").read_text())
    assert doc2["files"] == doc["files"]
