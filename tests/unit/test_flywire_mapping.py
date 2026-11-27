"""FlyWire mapping (N7): names, optic-lobe neuropils, edge counts, classes and the type table."""

from __future__ import annotations

import numpy as np
import pandas as pd

from flybrain.connectome import flywire_mapping as fm
from flybrain.frontend.vpn_interface import types as vt


def test_flyvis_map():
    m = fm.flyvis_map(["R1-6", "Tm27", "TmY9q__perp", "T4a", "Am", "Am1", "LC4", "TmY14"])
    assert m["R1-6"] == ("R1", "R2", "R3", "R4", "R5", "R6")
    assert m["Tm27"] == ("TmY18",) and m["TmY9q__perp"] == ("TmY9",)
    assert m["T4a"] == ("T4a",) and m["Am"] == ("Am",) and m["TmY14"] == ("TmY14",)
    assert "Am1" not in m and "LC4" not in m
    assert {f for v in fm.FLYWIRE_TO_FLYVIS_RENAMED.values() for f in v} <= set(vt.FLYVIS_CELL_TYPES)


def test_superclasses_use_the_malecns_vocabulary():
    assert fm.SUPERCLASS["visual_projection"] in vt.VPN_SUPERCLASSES
    assert fm.SUPERCLASS["descending"] in vt.DN_SUPERCLASSES
    assert (
        fm.SUPERCLASS["optic"] in vt.OPTIC_LOBE_SUPERCLASSES
        and fm.VISUAL_SENSORY in vt.OPTIC_LOBE_SUPERCLASSES
    )


def test_optic_lobe_neuropils():
    names = pd.Series(["ME_L", "LOP_R", "AME_L", "LA_R", "LO_L", "UNASGD", "OCG", "LH_R", "PLP_L", "MB_ML_L"])
    assert fm.is_optic_lobe(names).tolist() == [True] * 5 + [False] * 5


def test_edge_counts_sum_rows_and_optic_lobe_rows():
    rows = pd.DataFrame(
        {
            "pre": [1, 1, 1, 2, 2],
            "post": [2, 2, 3, 1, 1],
            "neuropil": ["ME_L", "PLP_L", "LO_R", "GNG", "LOP_L"],
            "syn_count": [3, 4, 5, 2, 2],
        }
    )
    e = fm.edge_counts(rows)
    assert e[["pre", "post"]].values.tolist() == [[1, 2], [1, 3], [2, 1]]
    assert e["count"].tolist() == [7, 5, 4] and e["count_ol"].tolist() == [3, 5, 2]
    t = fm.neuropil_totals(rows).set_index("neuropil")
    assert (
        t.loc["PLP_L", "synapses"] == 4 and not t.loc["PLP_L", "optic_lobe"] and t.loc["ME_L", "optic_lobe"]
    )


def test_primary_neuropil_merges_sides_and_skips_unassigned():
    nroi = pd.DataFrame(
        {
            "neuron_id": [1, 1, 1, 2, 2, 3],
            "neuropil": ["LAL_L", "LAL_R", "SPS_L", "UNASGD", "GNG", "AL_L"],
            "pre": [2, 2, 3, 50, 1, 0],
            "post": [0, 0, 0, 50, 0, 0],
        }
    )
    p = fm.primary_neuropil(nroi)
    assert p[1] == "LAL" and p[2] == "GNG" and p[3] == "AL"


def test_load_neurons_and_source_classes(tmp_path):
    ids = np.array([5, 1, 3, 2, 4, 6], dtype=np.int64)
    np.save(tmp_path / fm.ROOT_IDS, ids)
    ann = pd.DataFrame(
        {
            "root_id": [1, 2, 3, 4, 5],
            "super_class": ["optic", "optic", "sensory", "visual_projection", "sensory"],
            "cell_class": ["ME", "ME>LO", "visual", "", "olfactory"],
            "cell_type": ["T4a", "Li12", "R1-6", "LC4", "ORN_DA1"],
            "side": ["left", "right", "na", "center", "left"],
            "ito_lee_hemilineage": ["", "", "", "VPNd1", "putative_primary"],
        }
    )
    ann.to_csv(tmp_path / fm.ANNOTATIONS_FILE, sep="\t", index=False)
    n = fm.load_neurons(tmp_path).set_index("neuron_id")
    assert n.index.tolist() == [1, 2, 3, 4, 5, 6]
    assert n["superclass"].fillna("-").tolist() == [
        "ol_intrinsic", "ol_intrinsic", "ol_sensory", "visual_projection", "cb_sensory", "-",
    ]  # fmt: skip
    assert n["side"].fillna("-").tolist() == ["L", "R", "-", "M", "L", "-"]
    assert n["source_class"].tolist() == ["flyvis", "missing_ol", "flyvis", "core", "core", "core"]
    assert n.loc[4, "hemilineage"] == "VPNd1" and pd.isna(n.loc[1, "hemilineage"])


def test_type_table_matches_names_and_flywire_types():
    fw = pd.DataFrame(
        {
            "type": ["LC4", "LC4", "MTe51", "TmY14", "DNa02", None],
            "superclass": ["visual_projection"] * 3
            + ["visual_projection", "descending_neuron", "cb_intrinsic"],
        }
    )
    mc = pd.DataFrame(
        {
            "type": ["LC4", "MeVP1", "TmY14", "DNa02", "DNb01"],
            "superclass": ["visual_projection"] * 3 + ["descending_neuron"] * 2,
            "flywire_type": ["LC4", "MTe51", "TmY14", "DNa02", None],
        }
    )
    t = fm.type_table(fw, mc).set_index("type")
    assert t.loc["LC4", "match"] == "both" and t.loc["LC4", "flywire_n"] == 2 and t.loc["LC4", "flywire_vpn"]
    assert (
        t.loc["MTe51", "match"] == "flywire_only"
        and t.loc["MTe51", "malecns_types_by_flywireType"] == "MeVP1"
    )
    assert t.loc["MeVP1", "match"] == "malecns_only" and t.loc["DNb01", "malecns_dn"]
    assert not t.loc["TmY14", "flywire_vpn"] and not t.loc["TmY14", "malecns_vpn"]  # flyvis output type
    fam = fm.family_table(t.reset_index(), "vpn").set_index("family")
    assert fam.loc["LC", "types_in_both"] == 1 and fam.loc["MeVP", "flywire_types"] == 0
