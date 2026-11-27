"""scripts/map_shiu_predictions_malecns.py on synthetic tables (no connectome data needed)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from flybrain.config import ShiuPredictions

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "map_shiu_predictions_malecns.py"
PREDICTIONS = REPO / "experiments" / "E1_engine_gate" / "shiu_predictions.yaml"


@pytest.fixture(scope="module")
def m():
    spec = importlib.util.spec_from_file_location("map_shiu_predictions_malecns", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# male-cns: A1 (2 neurons, flywireType "A"), B1/B2 both "B", C1 named "C,D" (one type for two FlyWire
# types), an untyped neuron naming "E", a neuron with no flywireType, and "G" only as a male-cns name.
MC = pd.DataFrame(
    {
        "neuron_id": [1, 2, 3, 4, 5, 6, 7, 8],
        "type": ["A1", "A1", "B1", "B2", "C1", None, "X", "G"],
        "side": ["L", "R", "L", "R", "L", "R", "L", "L"],
        "flywire_type": ["A", "A", "B", "B", "C, D", "E", None, None],
    }
)
# FlyWire: ids 10-19; 19 untyped; G has no flywireType match.
FW_TYPE = pd.Series(
    {10: "A", 11: "A", 12: "B", 13: "C", 14: "D", 15: "E", 16: "G", 17: "A", 19: None}, dtype=object
)
V783 = np.array([10, 11, 12, 13, 14, 15, 16, 17, 19])


def _maps(m, sets):
    neurons = m.set_rows(sets, FW_TYPE, V783)
    counts = FW_TYPE[FW_TYPE.index.isin(V783)].value_counts()
    ex = m.explode_flywire_types(MC)
    types = m.type_map(sorted(set(neurons["flywire_type"].dropna())), counts, MC, ex)
    return neurons, types, m.set_table(neurons, types, ex), ex


def test_explode_splits_comma_lists_and_keeps_untyped(m):
    ex = m.explode_flywire_types(MC)
    assert sorted(ex.loc[ex["neuron_id"] == 5, "fw_type"]) == ["C", "D"]
    assert ex.loc[ex["neuron_id"] == 6, "type"].item() == m.UNTYPED
    assert 7 not in set(ex["neuron_id"])  # no flywireType, no row


def test_type_map_counts_and_ambiguity(m):
    _, types, _, _ = _maps(m, {"s": [10, 12, 13, 14, 15, 16]})
    t = types.set_index("flywire_type")
    assert t.loc["A", "malecns_types"] == "A1" and t.loc["A", "malecns_neurons"] == 2
    assert (
        t.loc["A", "malecns_L"] == 1 and t.loc["A", "malecns_R"] == 1 and t.loc["A", "flywire_neurons"] == 3
    )
    assert t.loc["B", "one_to_many"] and not t.loc["B", "many_to_one"]
    assert t.loc["C", "many_to_one"] and t.loc["C", "malecns_types_share_with"] == "D"
    assert not t.loc["C", "one_to_many"]
    # an untyped male-cns neuron matches but is no second type
    assert (
        t.loc["E", "matched"] and t.loc["E", "malecns_untyped_neurons"] == 1 and not t.loc["E", "one_to_many"]
    )
    assert not t.loc["G", "matched"] and t.loc["G", "same_name_malecns_neurons"] == 1
    assert not t.loc["A", "one_to_many"] and not t.loc["A", "many_to_one"]


def test_set_mapped_needs_typed_present_and_matched_ids(m):
    sets = {
        "ok": [10, 11, 17],
        "sub": [10],
        "cd": [13, 14],
        "untyped": [10, 19],
        "absent": [10, 99],
        "g": [16],
    }
    _, _, s, _ = _maps(m, sets)
    s = s.set_index("set")
    assert s.loc["ok", "mapped"] and not s.loc["ok", "subset_of_types"]  # all 3 FlyWire A neurons
    assert s.loc["sub", "subset_of_types"]
    assert s.loc["cd", "mapped"] and s.loc["cd", "malecns_neurons"] == 1  # C1 counted once
    assert not s.loc["untyped", "mapped"] and s.loc["untyped", "untyped_flywire_neurons"] == 1
    assert not s.loc["absent", "mapped"] and s.loc["absent", "ids_in_v783"] == 1
    assert not s.loc["g", "mapped"] and s.loc["g", "unmatched_types"] == "G"
    assert s.loc["g", "mapped_with_name_fallback"]  # "G" is a male-cns type name: information only
    assert not s.loc["untyped", "mapped_with_name_fallback"]
    assert s.loc["cd", "ambiguous"] and not s.loc["sub", "ambiguous"]


def _doc() -> ShiuPredictions:
    return ShiuPredictions.model_validate(
        {
            "scoring": {"test": "sign", "alpha": 0.05},
            "id_map_v630_to_v783": {},
            "id_map_rejected": {},
            "neuron_sets": {
                "stim": {"source": "t", "ids": [10, 11]},
                "silent": {"source": "t", "ids": [16]},
                "out": {"source": "t", "ids": [12]},
                "out2": {"source": "t", "ids": [13]},
            },
            "conditions": [
                {"name": "rest", "stimulate": {}},
                {"name": "drive", "stimulate": {"stim": 50.0}},
                {"name": "drive_sil", "stimulate": {"stim": 50.0}, "silence": ["silent"]},
            ],
            "predictions": [
                {"id": "P001", "location": "x", "claim": "x", "condition": "drive", "readout": "out",
                 "baseline": "rest", "expect": "up", "experiment": "x",
                 "shiu_v630": {"call": "up", "correct": True}},
                {"id": "P002", "location": "x", "claim": "x", "condition": "drive_sil", "readout": "out",
                 "baseline": "drive", "baseline_readout": "out2", "expect": "down", "experiment": "x",
                 "shiu_v630": {"call": "down", "correct": True}},
            ],
        }
    )  # fmt: skip


def test_roles_cover_condition_and_baseline(m):
    r = m.roles(_doc())
    assert r["P001"] == {"stimulated": ["stim"], "silenced": [], "readout": ["out"]}
    assert r["P002"] == {"stimulated": ["stim"], "silenced": ["silent"], "readout": ["out", "out2"]}


def test_prediction_table_and_summary(m):
    doc = _doc()
    neurons, types, sets, ex = _maps(m, doc.v783_neuron_sets())
    p = m.prediction_table(doc, sets, neurons, ex).set_index("id")
    assert p.loc["P001", "fully_mapped"] and p.loc["P001", "stimulated_flywire_neurons"] == 2
    assert (
        p.loc["P001", "stimulated_malecns_neurons"] == 2 and p.loc["P001", "readout_malecns_types"] == "B1;B2"
    )
    assert not p.loc["P002", "fully_mapped"] and not p.loc["P002", "silenced_mapped"]
    assert p.loc["P002", "silenced_unmatched_types"] == "G" and p.loc["P002", "readout_mapped"]
    assert p.loc["P002", "readout_malecns_neurons"] == 3  # B1, B2 and C1
    assert p.loc["P002", "ambiguous"]  # B is one to many, C shares C1 with D
    res = m.summarise(p.reset_index(), sets, types)
    assert res["fully_mapped"] == 1 and res["share_fully_mapped"] == 0.5 and res["silenced_mapped"] == 1
    assert res["unmatched_flywire_types"] == {"G": {"flywire_neurons": 1, "same_name_malecns_neurons": 1}}
    assert res["not_fully_mapped"] == ["P002"] and res["one_to_many"] == {"B": "B1;B2"}
    assert res["fully_mapped_with_name_fallback_information_only"] == 2


def test_groups_cover_the_164_predictions(m):
    doc = ShiuPredictions.from_yaml(PREDICTIONS)
    assert len(doc.predictions) == 164
    assert sum(1 for q in doc.predictions if m.group_of(q.id)) == 164
    with pytest.raises(ValueError):
        m.group_of("P165")
    r = m.roles(doc)
    assert set(r["P017"]["silenced"]) == {"single_Bract"}  # Bract silencing: both bract neurons


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_coverage_figure_builds(m, theme):
    preds = pd.DataFrame(
        {
            "id": ["P001", "P027", "P164"],
            "fully_mapped": [False, True, False],
            "fully_mapped_with_name_fallback": [True, True, False],
        }
    )
    fig = m.coverage_figure(preds, title="t", note="n", theme=theme)
    assert len(fig.axes) == 1


def test_main_never_overwrites(m, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(m, "sources", lambda *a: {"x": "0"})
    monkeypatch.setattr(m, "build", lambda *a: pytest.fail("build ran on an existing directory"))
    h = __import__("hashlib").sha256(m.canonical_json({"rule": m.RULE, "sources": {"x": "0"}}).encode())
    (tmp_path / h.hexdigest()[:16]).mkdir()
    assert m.main(["--out-root", str(tmp_path), "--figure-root", str(tmp_path / "fig")]) == 0
    assert "nothing written" in capsys.readouterr().out


# -- PI decision 8 (2026-10-12): flywireType, else the identical male-cns type name; the side rule ----------

FW_SIDE = pd.Series(
    {10: "L", 11: "R", 12: "L", 13: "L", 14: "R", 15: "L", 16: "R", 17: "L", 19: "L"}, dtype=object
)


def _fallback(m, sets):
    mc = MC.assign(side_any=MC["side"])
    neurons = m.set_rows(sets, FW_TYPE, V783, FW_SIDE)
    counts = FW_TYPE[FW_TYPE.index.isin(V783)].value_counts()
    fw_types = sorted(set(neurons["flywire_type"].dropna()))
    ex = m.add_name_fallback(m.explode_flywire_types(mc), mc, fw_types)
    types = m.type_map(fw_types, counts, mc, ex)
    sets_t = m.set_table(neurons, types, ex)
    members = m.side_members(neurons, ex, counts)
    return types, m.apply_side_rule(sets_t, members), members


def test_name_fallback_matches_only_types_flywiretype_leaves_unmatched(m):
    types, s, _ = _fallback(m, {"g": [16], "a": [10, 11, 17]})
    t = types.set_index("flywire_type")
    assert (
        t.loc["G", "matched"] and t.loc["G", "matched_via"] == "name" and t.loc["G", "malecns_types"] == "G"
    )
    assert t.loc["A", "matched_via"] == "flywireType"  # A1 neurons are never re-added by name
    assert s.set_index("set").loc["g", "mapped"]


def test_side_rule_keeps_the_sides_of_a_partial_set(m):
    _, s, members = _fallback(m, {"one": [10], "all": [10, 11, 17], "g": [16]})
    by = members.groupby("set")["neuron_id"].agg(sorted)
    assert by["one"] == [1]  # A1 on the left only: FlyWire id 10 is left, A has 3 FlyWire neurons
    assert by["all"] == [1, 2]  # every FlyWire A neuron in the set: both sides
    assert by["g"] == [8]  # G has one FlyWire neuron, all in the set: no side restriction
    s = s.set_index("set")
    assert s.loc["one", "side_restricted"] and not s.loc["all", "side_restricted"]
    assert s.loc["one", "malecns_set_neurons"] == 1 and s.loc["one", "mapped"]


def test_side_rule_unmaps_a_set_with_no_neuron_on_its_side(m):
    # B has FlyWire neuron 12 (left) only, so a set of it is whole; make it partial with a second B id
    fw = FW_TYPE.copy()
    fw[18] = "B"
    mc = MC.assign(side_any=["L", "R", "R", "R", "L", "R", "L", "L"])  # no B neuron on the left
    neurons = m.set_rows({"b": [12]}, fw, np.append(V783, 18), FW_SIDE)
    counts = fw.value_counts()
    ex = m.add_name_fallback(m.explode_flywire_types(mc), mc, ["B"])
    sets_t = m.set_table(neurons, m.type_map(["B"], counts, mc, ex), ex)
    members = m.side_members(neurons, ex, counts)
    out = m.apply_side_rule(sets_t, members).set_index("set")
    assert members.empty and not out.loc["b", "mapped"] and out.loc["b", "side_empty_types"] == "B"


def test_name_fallback_rule_gets_its_own_key(m):
    assert m.RULES["flywireType"] is m.RULE  # the sprint 15 key is unchanged
    assert m.RULES["name-fallback"] != m.RULE and "side" in m.RULES["name-fallback"]
