"""VPN interface: type vocabularies, VPN set, interface edges, audit, freezing and the RF-bin stub."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from flybrain.frontend.vpn_interface import build as vb
from flybrain.frontend.vpn_interface import figure as vf
from flybrain.frontend.vpn_interface import rf_bins
from flybrain.frontend.vpn_interface import types as vt


def test_flyvis_types_and_mapping():
    assert len(vt.FLYVIS_CELL_TYPES) == 65 == len(set(vt.FLYVIS_CELL_TYPES))
    m = vt.malecns_flyvis_map(["R1-R6", "T4a", "CT1", "TmY9b", "Am1", "LPi12", "TmY14"])
    assert m["R1-R6"] == ("R1", "R2", "R3", "R4", "R5", "R6")
    assert m["CT1"] == ("CT1(Lo1)", "CT1(M10)") and m["TmY9b"] == ("TmY9",) and m["Am1"] == ("Am",)
    assert m["T4a"] == ("T4a",) and m["TmY14"] == ("TmY14",) and "LPi12" not in m
    targets = {f for v in vt.MALECNS_TO_FLYVIS_RENAMED.values() for f in v}
    assert targets <= set(vt.FLYVIS_CELL_TYPES)


@pytest.mark.parametrize(
    ("t", "fam"),
    [("LPi12", "LPi"), ("LPi_unclear", "LPi"), ("Li22", "Li"), ("TmY10", "TmY"), ("Tm37", "Tm"),
     ("MeLo3a", "MeLo"), ("LO_LOP_unclear", "unclear"), ("ME_unclear", "unclear"), (None, "untyped"),
     (vt.UNTYPED_OL, "untyped"), ("Y3", "Y")],
)  # fmt: skip
def test_type_family(t, fam):
    assert vt.type_family(t) == fam


def neurons_fixture() -> pd.DataFrame:
    rows = [
        # id, type, superclass, side, has_hex
        (1, "T4a", "ol_intrinsic", "R", False),
        (2, "Tm1", "ol_intrinsic", "R", True),
        (3, "LPi12", "ol_intrinsic", "R", False),
        (4, "Li22", "ol_intrinsic", "R", False),
        (5, "Tm37", "ol_intrinsic", "R", False),
        (6, None, "ol_intrinsic", "R", False),
        (7, "TmY14", "visual_projection", "R", False),  # flyvis type in the VPN superclass
        (10, "LPLC2", "visual_projection", "R", False),
        (11, "LPLC2", "visual_projection", "L", False),
        (12, "LC4", "visual_projection", "R", False),
        (13, "LPLC1", "visual_projection", "R", False),
        (14, "LC16", "visual_projection", "R", False),
        (15, "LC10a", "visual_projection", "R", False),
        (16, "LT1a", "visual_projection", "R", False),
        (20, "DNp01", "descending_neuron", "R", False),
        (30, "AVLP1", "cb_intrinsic", "R", False),
    ]
    df = pd.DataFrame(rows, columns=["neuron_id", "type", "superclass", "side", "has_hex"])
    df["neuron_id"] = df["neuron_id"].astype(np.int64)
    df["type"] = df["type"].astype(object)
    df["source_class"] = vt.classify_sources(df).to_numpy()
    return df


def edges_fixture() -> pd.DataFrame:
    e = [
        # pre, post, count, count_ol
        (1, 10, 50, 50),
        (2, 10, 20, 20),
        (3, 10, 15, 15),
        (4, 12, 10, 10),
        (5, 12, 8, 8),
        (6, 12, 4, 4),
        (7, 12, 6, 6),  # TmY14 -> LC4: flyvis input
        (30, 10, 5, 0),  # central -> VPN
        (16, 10, 3, 3),  # VPN -> VPN
        (10, 20, 200, 0),  # LPLC2 -> GF
        (11, 20, 4, 0),  # below the edge threshold
        (12, 20, 300, 0),
        (12, 30, 100, 0),
        (13, 30, 50, 0),
        (1, 2, 30, 29),  # front end inside the optic lobe
        (30, 20, 10, 6),  # central edge, mostly in optic-lobe ROIs
        (30, 3, 10, 5),  # exactly half: not a majority
    ]
    return pd.DataFrame(e, columns=["pre", "post", "count", "count_ol"]).astype(np.int64)


def nroi_fixture(edges: pd.DataFrame) -> pd.DataFrame:
    post = edges.groupby("post")["count"].sum()
    extra = pd.Series({10: 7, 12: 2})  # input from fragments (unknown)
    tot = post.add(extra, fill_value=0)
    return pd.DataFrame(
        {"neuron_id": tot.index.astype(np.int64), "roi": "LO(R)", "pre": 0, "post": tot.to_numpy()}
    )


def test_classify_sources():
    n = neurons_fixture().set_index("neuron_id")["source_class"]
    assert n[1] == "flyvis" and n[7] == "flyvis" and n[3] == "missing_ol" and n[6] == "missing_ol"
    assert n[10] == "core" and n[20] == "core" and n[30] == "core"


def test_vpn_tables_dn_rule():
    neurons, edges = neurons_fixture(), edges_fixture()
    vpn, types = vb.vpn_tables(
        neurons, edges, vb.InterfaceParams(min_edge_syn=5, min_dn_syn=100, min_dn_frac=0.01)
    )
    assert 7 not in set(vpn["neuron_id"])  # TmY14 stays in the front end
    assert set(vpn["neuron_id"]) == {10, 11, 12, 13, 14, 15, 16}
    t = types.set_index("type")
    assert t.loc["LPLC2", "dn_syn"] == 204 and t.loc["LPLC2", "dn_syn_strong"] == 200
    assert bool(t.loc["LPLC2", "dn_projecting"]) and bool(t.loc["LC4", "dn_projecting"])
    assert not bool(t.loc["LPLC1", "dn_projecting"]) and bool(t.loc["LPLC1", "audited"])
    assert bool(t.loc["LC10a", "audited"]) and not bool(t.loc["LT1a", "audited"])
    assert t.loc["LPLC2", "n_left"] == 1 and t.loc["LPLC2", "n_right"] == 1
    with pytest.raises(ValueError, match="audit targets"):
        vb.vpn_tables(neurons[neurons["type"] != "LC16"], edges)


def test_interface_edges():
    neurons, edges = neurons_fixture(), edges_fixture()
    vpn, _ = vb.vpn_tables(neurons, edges)
    e = vb.interface_edges(edges, neurons, vpn["neuron_id"].to_numpy()).set_index(["pre", "post"])
    assert set(e.index) == {(1, 10), (2, 10), (3, 10), (4, 12), (5, 12), (6, 12), (7, 12), (30, 10), (16, 10),
                            (1, 2), (30, 20)}  # fmt: skip
    assert e.loc[(1, 10), "part"] == "onto_vpn" and e.loc[(30, 10), "pre_class"] == "core"
    assert e.loc[(16, 10), "pre_class"] == "vpn" and e.loc[(1, 10), "post_class"] == "vpn"
    assert e.loc[(1, 2), "part"] == "frontend" and e.loc[(30, 20), "part"] == "core_ol"
    assert not e.loc[(30, 10), "ol_majority"] and e.loc[(30, 20), "ol_majority"]


def test_audit_split():
    neurons, edges = neurons_fixture(), edges_fixture()
    vpn, types = vb.vpn_tables(neurons, edges)
    by, inputs, missing = vb.audit(neurons, edges, nroi_fixture(edges), vpn, types)
    b = by.set_index("type")
    # LPLC2 (neuron 10): T4a 50 + Tm1 20 flyvis, LPi 15, central 5 + VPN 3 core, 7 unknown
    assert b.loc["LPLC2", "input_syn"] == 100
    assert (b.loc["LPLC2", "flyvis"], b.loc["LPLC2", "missing_LPi"], b.loc["LPLC2", "core"]) == (70, 15, 8)
    assert b.loc["LPLC2", "core_vpn"] == 3 and b.loc["LPLC2", "unknown"] == 7
    assert b.loc["LPLC2", "flyvis_share_from_hex_neurons"] == pytest.approx(20 / 70)
    # LC4 (12): TmY14 6 flyvis; Li 10, Tm37 8, untyped 4 missing; 2 unknown
    assert (b.loc["LC4", "flyvis"], b.loc["LC4", "missing_Li"], b.loc["LC4", "missing_other"]) == (6, 10, 12)
    assert b.loc["LC4", "unknown"] == 2
    parts = ["flyvis", "missing_ol", "core", "unknown"]
    assert (by[parts].sum(axis=1) == by["input_syn"]).all()
    assert np.allclose(by[[f"share_{c}" for c in parts]].sum(axis=1)[by["input_syn"] > 0], 1.0)
    m = missing.set_index("type")
    assert list(missing["type"][:2]) == ["LPi12", "Li22"] and m.loc[vt.UNTYPED_OL, "family"] == "untyped"
    assert m.loc["LPi12", "share_audited_input"] == pytest.approx(15 / 130)
    assert set(inputs["pre_class"]) <= {"flyvis", "missing_ol", "core"}


def test_content_hash_and_freeze(tmp_path):
    neurons, edges = neurons_fixture(), edges_fixture()
    vpn, types = vb.vpn_tables(neurons, edges)
    e = vb.interface_edges(edges, neurons, vpn["neuron_id"].to_numpy())
    h = vb.content_hash(e, vb.EDGE_HASH_COLUMNS)
    assert h == vb.content_hash(e.copy(), vb.EDGE_HASH_COLUMNS)
    e2 = e.copy()
    e2.loc[0, "count"] += 1
    assert vb.content_hash(e2, vb.EDGE_HASH_COLUMNS) != h
    out = tmp_path / "iface"
    man = {"interface_content_sha256": h, "interface_hash_columns": list(vb.EDGE_HASH_COLUMNS)}
    vb.write_outputs(out, {"interface_edges.parquet": e, "vpn_types.parquet": types}, man)
    pd.testing.assert_frame_equal(vb.load_interface(out), e)
    vb.write_outputs(out, {"interface_edges.parquet": e, "vpn_types.parquet": types}, man)  # same: kept
    with pytest.raises(RuntimeError, match="differ from the stored build"):
        vb.write_outputs(out, {"interface_edges.parquet": e, "vpn_types.parquet": types.head(2)}, man)
    with pytest.raises(RuntimeError, match="never rebuilt"):
        vb.write_outputs(out, {"interface_edges.parquet": e2}, {**man, "interface_content_sha256": "x"})
    assert vb.directory_hash({"a": "1"}, vb.InterfaceParams()) != vb.directory_hash(
        {"a": "1"}, vb.InterfaceParams(min_dn_syn=50)
    )


def test_rf_bins_stub_raises():
    with pytest.raises(rf_bins.ReceptiveFieldBinsNotBuilt, match="eye map"):
        rf_bins.receptive_field_bins()


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_figures_build(theme):
    neurons, edges = neurons_fixture(), edges_fixture()
    vpn, types = vb.vpn_tables(neurons, edges)
    by, _, missing = vb.audit(neurons, edges, nroi_fixture(edges), vpn, types)
    fig = vf.audit_stacked_bar(by, theme=theme)
    assert len(fig.axes[0].patches) == 5 * len(by)
    fig2 = vf.missing_types_bar(missing, theme=theme)
    assert fig2.axes
