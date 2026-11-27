"""FlyWire loader on a synthetic v783-shaped directory (no FlyWire data is committed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather
import pyarrow.parquet as pq
import pytest

from flybrain.connectome import flywire
from flybrain.connectome.sources import MissingTablesError

IDS = [720575940000000003, 720575940000000001, 720575940000000002, 720575940000000004]
NT = {"gaba": 0, "ach": 0, "glut": 0, "oct": 0, "ser": 0, "da": 0}


def _row(pre, post, neuropil, n, **probs):
    p = dict(NT, **probs)
    return {"pre_pt_root_id": pre, "post_pt_root_id": post, "neuropil": neuropil, "syn_count": n} | {
        f"{k}_avg": float(v) for k, v in p.items()
    }


@pytest.fixture
def root(tmp_path):
    a, b, c, _ = sorted(IDS)
    rows = [
        _row(a, b, "LAL_L", 5, ach=0.9, gaba=0.1),
        _row(a, b, "GNG", 7, ach=0.8, gaba=0.2),  # same pair, second neuropil: summed to 12
        _row(a, c, "GNG", 3, ach=0.2, gaba=0.8),  # weaker evidence: a stays acetylcholine
        _row(b, c, "LAL_R", 6, glut=0.7, ach=0.3),
        _row(c, a, "GNG", 2, ach=0.6, gaba=0.4),
        _row(c, 999, "GNG", 4, gaba=1.0),  # partner outside the proofread set: dropped
    ]
    feather.write_feather(pa.Table.from_pylist(rows), tmp_path / flywire.CONNECTIONS)
    np.save(tmp_path / flywire.ROOT_IDS, np.array(IDS, dtype=np.uint64), allow_pickle=False)
    return tmp_path


def test_edges_and_per_neuron_signs(root):
    g = flywire.load_flywire(root, manifest=None)
    a, b, c, _ = range(4)
    assert g.neurons["neuron_id"].tolist() == sorted(IDS)
    e = g.edges.set_index(["pre", "post"])
    assert e.loc[(a, b), "count"] == 12 and e.loc[(a, c), "count"] == 3
    assert g.n_edges == 4 and int(g.edges["count"].sum()) == 23
    assert g.neurons["nt"].tolist() == ["acetylcholine", "glutamate", "acetylcholine", "unclear"]
    assert g.neurons["sign"].tolist() == [1, -1, 1, 1]
    assert g.neurons["sign_source"].tolist() == ["connection_proxy"] * 3 + ["default"]
    assert e.loc[(b, c), "weight"] == -6
    assert flywire.ANNOTATIONS in g.missing_tables
    assert any("outside the proofread set" in n for n in g.notes)


def test_type_majority_with_annotations(root):
    a, b, c, _ = sorted(IDS)
    ann = pd.DataFrame({"root_id": [a, b, c], "type": ["T", "T", "T"], "superclass": ["central"] * 3})
    g = flywire.load_flywire(root, annotations=ann, manifest=None)
    # T: two acetylcholine calls against one glutamate -> all three excitatory by majority.
    assert g.neurons["sign"].tolist() == [1, 1, 1, 1]
    assert g.neurons["sign_source"].tolist()[:3] == ["type_majority"] * 3
    assert g.neurons["superclass"].tolist()[:3] == ["central"] * 3
    assert g.missing_tables == (flywire.ANNOTATIONS + " (no nt_type column)",)


def test_annotation_nt_type_is_the_per_neuron_call(root):
    """docs/05 section 1.4: per-neuron nt_type from the annotation table, Schlegel 2024 column names."""
    a, b, c, d = sorted(IDS)
    ann = pd.DataFrame(
        {
            "root_id": [a, b, c, d],
            "cell_type": [None, None, None, None],
            "super_class": ["central", "central", "optic", None],
            "side": ["left", "right", "center", None],
            "top_nt": ["gaba", "acetylcholine", "glutamate", None],
        }
    )
    g = flywire.load_flywire(root, annotations=ann, manifest=None)
    assert g.neurons["nt"].tolist() == ["gaba", "acetylcholine", "glutamate", "unclear"]
    assert g.neurons["sign"].tolist() == [-1, 1, -1, 1]
    assert g.neurons["sign_source"].tolist() == ["neuron_prediction"] * 3 + ["default"]
    assert g.neurons["side"].tolist()[:3] == ["L", "R", "M"] and pd.isna(g.neurons["side"].iloc[3])
    assert g.missing_tables == ()
    e = g.edges.set_index(["pre", "post"])
    assert e.loc[(0, 1), "weight"] == -12


def test_annotation_file_in_root_is_read(root):
    a, b = sorted(IDS)[:2]
    pd.DataFrame({"root_id": [a, b], "top_nt": ["gaba", "gaba"], "cell_type": ["X", "X"]}).to_csv(
        root / flywire.ANNOTATIONS_FILE, sep="\t", index=False
    )
    g = flywire.load_flywire(root, manifest=None)
    assert g.neurons["sign"].tolist()[:2] == [-1, -1]
    assert g.neurons["sign_source"].tolist()[:2] == ["type_majority"] * 2
    assert flywire.ANNOTATIONS_FILE in g.sources


def test_shiu_signs(root, tmp_path_factory):
    """signs='shiu' copies Shiu's Excitatory column; neurons absent there keep the docs05 call."""
    a, b, c = sorted(IDS)[:3]
    shiu = tmp_path_factory.mktemp("shiu")
    table = pa.table(
        {
            "Presynaptic_ID": [a, a, b, c],
            "Postsynaptic_ID": [b, c, c, a],
            "Connectivity": [12, 3, 6, 2],
            "Excitatory": [-1, -1, 1, 1],
        }
    )
    pq.write_table(table, shiu / flywire.SHIU_CONNECTIVITY)
    g = flywire.load_flywire(root, manifest=None, signs="shiu", shiu_root=shiu, shiu_manifest=None)
    assert g.neurons["sign"].tolist() == [-1, 1, 1, 1]
    assert g.neurons["sign_source"].tolist() == ["shiu_table"] * 3 + ["default"]
    assert g.neurons["nt"].tolist()[:3] == ["acetylcholine", "glutamate", "acetylcholine"]
    e = g.edges.set_index(["pre", "post"])
    assert e.loc[(0, 1), "weight"] == -12 and e.loc[(1, 2), "weight"] == 6
    assert "shiu_model/" + flywire.SHIU_CONNECTIVITY in g.sources
    with pytest.raises(MissingTablesError):
        flywire.load_flywire(root, manifest=None, signs="shiu", shiu_root=tmp_path_factory.mktemp("empty"))
    with pytest.raises(ValueError):
        flywire.load_flywire(root, manifest=None, signs="other")


def test_missing_tables(tmp_path):
    with pytest.raises(MissingTablesError) as err:
        flywire.load_flywire(tmp_path, manifest=None)
    assert set(err.value.missing) == {flywire.CONNECTIONS, flywire.ROOT_IDS}
