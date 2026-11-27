"""Sign rules (docs/05 section 1.4) on synthetic inputs covering every branch."""

from __future__ import annotations

import numpy as np
import pandas as pd

from flybrain.connectome.signs import malecns_signs, nt_to_sign, type_majority


def test_malecns_rule_all_branches():
    consensus = pd.Series(
        [
            "acetylcholine",
            "gaba",
            "glutamate",
            "dopamine",
            "histamine",
            "unclear",
            "unclear",
            "unclear",
            None,
            "GABA",
        ]
    )
    celltype = pd.Series(
        ["gaba", "acetylcholine", None, "gaba", "gaba", "gaba", "glutamate", "acetylcholine", None, None]
    )
    out = malecns_signs(consensus, celltype)
    assert out["sign"].tolist() == [1, -1, -1, 1, 1, -1, -1, 1, 1, -1]
    assert out["sign_source"].tolist() == [
        "consensus", "consensus", "consensus", "consensus", "consensus",
        "celltype_predicted", "celltype_predicted", "default", "default", "consensus",
    ]  # fmt: skip
    assert out["nt"].tolist() == [
        "acetylcholine", "gaba", "glutamate", "dopamine", "histamine",
        "gaba", "glutamate", "unclear", "unclear", "gaba",
    ]  # fmt: skip
    assert out["sign"].dtype == np.int8


def test_nt_to_sign():
    s = nt_to_sign(pd.Series(["gaba", "glutamate", "acetylcholine", "octopamine", "unclear"], dtype="string"))
    assert s.tolist() == [-1, -1, 1, 1, 1]


def test_type_majority():
    nt = pd.Series(["gaba", "gaba", "acetylcholine", "glutamate", "acetylcholine", "unclear", "gaba"])
    types = pd.Series(["A", "A", "A", "B", "B", "C", None])
    weight = pd.Series([1, 1, 1, 10, 1, 5, 1])
    out = type_majority(nt, types, weight).tolist()
    # A: 2 gaba vs 1 ach -> gaba; B: tie 1-1, glutamate has more weight; C: no voter keeps "unclear";
    # untyped keeps its own call.
    assert out == ["gaba", "gaba", "gaba", "glutamate", "glutamate", "unclear", "gaba"]


def test_type_majority_tie_alphabetical():
    out = type_majority(pd.Series(["gaba", "acetylcholine"]), pd.Series(["A", "A"])).tolist()
    assert out == ["acetylcholine", "acetylcholine"]
