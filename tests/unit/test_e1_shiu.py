"""E1 Shiu replication: config schemas, prediction scoring and the helpers of scripts/run_e1_shiu.py
(docs/04 E1 item 1)."""

from __future__ import annotations

import importlib.util
import shutil
import sys
import typing
from pathlib import Path

import numpy as np
import pandas as pd
import pydantic
import pytest
import yaml

from flybrain.config import E1Condition, E1ShiuConfig, Prediction, ShiuPredictions
from flybrain.connectome.graph import ConnectomeGraph, build_edges
from flybrain.core.shiu_predictions import call_change, reproduced_by_expect, score_predictions

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "run_e1_shiu.py"
CONFIG = REPO / "experiments" / "E1_engine_gate" / "shiu_v783_brian2.yaml"
PREDICTIONS = REPO / "experiments" / "E1_engine_gate" / "shiu_predictions.yaml"


@pytest.fixture(scope="module")
def e1():
    """The script as a module, registered in sys.modules so its dataclasses resolve."""
    name = "flybrain_scripts_run_e1_shiu"
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def graph() -> ConnectomeGraph:
    """Five neurons 10..50; neuron 30 inhibitory (GABA); a chain 10 -> 20 -> 30 -> 40 and 30 -> 50."""
    ids = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    nt = ["acetylcholine", "acetylcholine", "gaba", "acetylcholine", "unclear"]
    neurons = pd.DataFrame(
        {
            "neuron_id": ids,
            "type": [None] * 5,
            "superclass": [None] * 5,
            "side": [None] * 5,
            "nt": nt,
            "sign": np.array([1, 1, -1, 1, 1], dtype=np.int8),
            "sign_source": ["neuron_prediction"] * 4 + ["default"],
        }
    )
    edges = build_edges([10, 20, 30, 30], [20, 30, 40, 50], [40, 60, 30, 5], neurons)
    return ConnectomeGraph(dataset="flywire", version="v783", neurons=neurons, edges=edges).validate()


def _cfg_dict() -> dict:
    return {
        "run_id": "t",
        "paper": "A",
        "experiment": "E1",
        "seed": 0,
        "engine": "brian2_reference",
        "dt": 0.1,
        "shiu_commit": "0" * 40,
        "t_run_ms": 20.0,
        "n_trials": 2,
        "n_trials_full": 30,
        "workers": 1,
        "codegen_target": "numpy",
        "progress_chunk_ms": 10.0,
        "active_hz": 1.0,
        "neuron_sets": {"stim": [10, 99], "out": [40]},
        "conditions": [{"name": "c1", "stimulate": {"stim": 200.0}, "readout": ["out"]}],
    }


# config ----------------------------------------------------------------------------------------------
def test_registered_config_validates():
    cfg = E1ShiuConfig.from_yaml(CONFIG)
    assert cfg.experiment == "E1" and cfg.engine == "brian2_reference" and cfg.dt == 0.1
    assert cfg.trials == cfg.n_trials == 5 and cfg.n_trials_full == 30
    assert cfg.conditions[0].stimulate == {"sugar_R": 200.0}
    assert len(cfg.neuron_sets["sugar_R"]) == 21
    assert len(cfg.config_hash()) == 64


def test_full_flag_switches_trial_count():
    cfg = E1ShiuConfig.model_validate({**_cfg_dict(), "full_trials": True})
    assert cfg.trials == 30


@pytest.mark.parametrize(
    "change",
    [
        {"conditions": [{"name": "c1", "stimulate": {"nope": 1.0}, "readout": ["out"]}]},
        {"conditions": [{"name": "c1", "stimulate": {"stim": -1.0}, "readout": ["out"]}]},
        {
            "conditions": [
                {"name": "c1", "stimulate": {"stim": 1.0}, "readout": ["out"]},
                {"name": "c1", "stimulate": {"stim": 2.0}, "readout": ["out"]},
            ]
        },
        {"neuron_sets": {"stim": [], "out": [40]}},
        {"shiu_commit": "abc"},
        {"extra_field": 1},
    ],
)
def test_config_rejects(change):
    with pytest.raises(pydantic.ValidationError):
        E1ShiuConfig.model_validate({**_cfg_dict(), **change})


def test_config_hash_tracks_conditions():
    a = E1ShiuConfig.model_validate(_cfg_dict())
    d = _cfg_dict()
    d["conditions"] = [{"name": "c1", "stimulate": {"stim": 150.0}, "readout": ["out"]}]
    assert E1ShiuConfig.model_validate(d).config_hash() != a.config_hash()


# graph and drive -------------------------------------------------------------------------------------
def test_resolve_sets_drops_unknown_ids(e1, graph):
    sets = e1.resolve_sets(graph, {"stim": [10, 99], "out": [40]})
    assert sets["stim"].ids == [10] and sets["stim"].missing == [99]
    assert sets["stim"].index.tolist() == [0] and sets["out"].index.tolist() == [3]


def test_poisson_rates_and_empty_set(e1, graph):
    cfg = E1ShiuConfig.model_validate(_cfg_dict())
    sets = e1.resolve_sets(graph, cfg.neuron_sets)
    rate = e1.poisson_rates(graph.n_neurons, cfg.conditions[0], sets)
    assert rate.tolist() == [200.0, 0, 0, 0, 0]
    sets_gone = e1.resolve_sets(graph, {"stim": [99], "out": [40]})
    with pytest.raises(ValueError, match="no neuron"):
        e1.poisson_rates(graph.n_neurons, cfg.conditions[0], sets_gone)


def test_weight_matrix_is_pre_post_signed_counts(e1, graph):
    w = e1.weight_matrix(graph, graph.neurons["sign"].to_numpy().astype(np.int64)).toarray()
    assert w[0, 1] == 40 and w[1, 2] == 60 and w[2, 3] == -30 and w[2, 4] == -5
    assert np.count_nonzero(w) == 4
    # identical to the loader's own pre x post CSR of signed weights
    assert np.array_equal(w, graph.to_csr("weight", "pre_post", dtype=np.float64).toarray())


def test_sign_rules_cover_the_config_literal(e1):
    allowed = set(typing.get_args(E1Condition.model_fields["sign_source"].annotation))
    assert allowed == set(e1.SIGN_RULES)


def test_condition_graphs_loads_each_rule_once(e1, graph):
    flipped = graph.neurons.copy()
    flipped.loc[1, "sign"] = -1
    shiu = ConnectomeGraph(dataset="flywire", version="v783", neurons=flipped, edges=graph.edges.copy())
    calls = []

    def load(signs):
        calls.append(signs)
        return graph if signs == "docs05" else shiu

    cfg = E1ShiuConfig.model_validate(
        {
            **_cfg_dict(),
            "conditions": [
                {"name": "a", "stimulate": {"stim": 1.0}, "readout": ["out"], "sign_source": "shiu_table"},
                {"name": "b", "stimulate": {"stim": 1.0}, "readout": ["out"], "sign_source": "shiu_table"},
            ],
        }
    )
    base, graphs = e1.condition_graphs(list(cfg.conditions), load)
    assert calls == ["docs05", "shiu"] and base is graph and graphs["shiu"] is shiu
    w = e1.weight_matrix(shiu, shiu.neurons["sign"].to_numpy().astype(np.int64)).toarray()
    assert w[1, 2] == -60  # neuron 20 inhibitory under the second rule


def test_check_same_structure_rejects_other_edges(e1, graph):
    e1.check_same_structure(graph, graph)
    edges = graph.edges.copy()
    edges.loc[0, "count"] = 41
    other = ConnectomeGraph(dataset="flywire", version="v783", neurons=graph.neurons, edges=edges)
    with pytest.raises(ValueError, match="count"):
        e1.check_same_structure(graph, other)


# reference comparison --------------------------------------------------------------------------------
def test_reference_rates_and_comparison(e1, tmp_path):
    spikes = pd.DataFrame(
        {
            "t": [0.1, 0.2, 0.3, 0.5, 0.9, 0.5],
            "trial": [0, 0, 1, 1, 1, 0],
            "flywire_id": [10, 10, 10, 40, 40, 77],
            "exp_name": "x",
        }
    )
    path = tmp_path / "ref.parquet"
    spikes.to_parquet(path)
    ref, n_trials = e1.reference_rates(path)
    assert n_trials == 2
    assert ref.to_dict() == {10: 1.5, 40: 1.0, 77: 0.5}
    ours = pd.Series([2.0, 0.0, 0.0, 1.0, 0.0], index=[10, 20, 30, 40, 50])
    cmp = e1.compare_to_reference(ours, ref, 1.0, {"out": [40, 999]})
    assert cmp["reference_active"] == 2 and cmp["ours_active"] == 2 and cmp["active_both"] == 2
    assert cmp["jaccard_active"] == 1.0
    assert cmp["readout"]["out"]["40"] == {"ours_hz": 1.0, "reference_hz": 1.0}
    assert cmp["readout"]["out"]["999"]["ours_hz"] is None


def test_reference_rejects_long_trials(e1, tmp_path):
    path = tmp_path / "ref.parquet"
    pd.DataFrame({"t": [1.5], "trial": [0], "flywire_id": [1]}).to_parquet(path)
    with pytest.raises(ValueError, match="1 s"):
        e1.reference_rates(path)


# one trial end to end (Brian2, numpy target) ---------------------------------------------------------
def test_run_trial_drives_chain(e1, graph):
    pytest.importorskip("brian2")
    cfg = E1ShiuConfig.model_validate({**_cfg_dict(), "t_run_ms": 100.0, "progress_chunk_ms": 50.0})
    sets = e1.resolve_sets(graph, cfg.neuron_sets)
    sign = graph.neurons["sign"].to_numpy().astype(np.int64)
    e1._SHARED.update(
        cfg=cfg,
        weights={"c1": e1.weight_matrix(graph, sign)},
        rates={"c1": e1.poisson_rates(graph.n_neurons, cfg.conditions[0], sets)},
    )
    try:
        a = e1.run_trial(("c1", 0, 7, 100.0))
        b = e1.run_trial(("c1", 0, 7, 100.0))
    finally:
        e1._SHARED.clear()
    counts = a["counts"]
    assert counts.shape == (5,) and counts.dtype == np.int32
    assert counts[0] > 10  # Poisson target at 200 Hz for 100 ms
    assert counts[1] > 0  # 40 synapses x 0.275 mV from a 200 Hz source drive neuron 20
    assert np.array_equal(counts, b["counts"])  # same seed, same spikes
    summ, mean = e1.summarise_condition(cfg.conditions[0], counts[None, :], 100.0, graph, sets, 1.0)
    assert summ["stimulated_neurons"] == 1 and summ["readout"]["out"]["ids"] == [40]
    assert mean.loc[10] == pytest.approx(counts[0] / 0.1)


# figures and movies ----------------------------------------------------------------------------------
def test_superclass_labels_fall_back_to_unknown(e1, graph):
    assert e1.superclass_labels(graph).tolist() == ["unknown"] * 5
    neurons = graph.neurons.copy()
    neurons["superclass"] = ["central", None, "optic", "", "central"]
    g = ConnectomeGraph(dataset="flywire", version="v783", neurons=neurons, edges=graph.edges)
    assert e1.superclass_labels(g).tolist() == ["central", "unknown", "optic", "unknown", "central"]


def test_group_rates_mean_and_interval(e1):
    labels = np.array(["a", "a", "b"], dtype=object)
    rates = np.array([[2.0, 4.0, 10.0], [4.0, 6.0, 10.0]])
    df = e1.group_rates(rates, labels)
    assert df.loc["a", "mean"] == pytest.approx(4.0) and df.loc["b", "mean"] == 10.0
    assert df.loc["a", "n"] == 2 and df.loc["b", "n"] == 1
    half = 1.96 * np.std([3.0, 5.0], ddof=1) / np.sqrt(2)
    assert df.loc["a", "hi"] == pytest.approx(4.0 + half) and df.loc["b", "lo"] == 10.0
    assert "lo" not in e1.group_rates(rates[:1], labels).columns  # one trial: no interval


def test_readout_trial_rates(e1):
    counts = np.array([[1, 10, 20], [3, 30, 40]])
    assert e1.readout_trial_rates(counts, np.array([1, 2]), 500.0).tolist() == [30.0, 70.0]


def test_movie_order_groups_largest_first(e1):
    labels = np.array(["x", "y", "y", "x", "y", "z"], dtype=object)
    order, groups = e1.movie_order(np.array([4, 0, 2, 4, 5, 1]), labels)
    assert order.tolist() == [1, 2, 4, 0, 5] and groups.tolist() == ["y", "y", "y", "x", "z"]


def test_movie_step_gives_the_slowdown(e1):
    step = e1.movie_step_ms(20.0)
    assert step == 2.0 and 500.0 / step / e1.MOVIE_FPS == 10.0  # 500 ms of model time -> 10 s of movie


def test_visuals_write_figures_and_movie(e1, graph, tmp_path):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    logged = []

    class T(e1.Tracker):
        def artifact(self, path, subdir=None):
            logged.append((Path(path).name, subdir))

    cfg = E1ShiuConfig.model_validate(_cfg_dict())
    sets = e1.resolve_sets(graph, cfg.neuron_sets)
    viz = e1.Visuals("run1", T(), tmp_path)
    labels = np.array(["sensory", "central", "central", "motor", "unknown"], dtype=object)
    counts = np.array([[20, 5, 0, 9, 0], [22, 4, 1, 11, 0]])
    cond = cfg.conditions[0]
    e1.condition_figures(viz, cond, counts, 100.0, labels, final=True)
    refs = {"ref.parquet": pd.Series({40: 93.3})}
    c_ref = cond.model_copy(update={"reference": "ref.parquet"})
    e1.outcome_figures(viz, [c_ref], {"c1": counts}, sets, refs, {}, 100.0, final=False)
    rng = np.random.default_rng(0)
    events = (np.sort(rng.uniform(0, 100, 200)), rng.integers(0, 5, 200))
    movie = viz.movie("activity_c1", events, labels, movie_ms=100.0, slowdown=10.0, title="t")
    viz.close()
    assert viz.errors == []
    d = tmp_path / "figures" / "E1_engine_gate" / "run1"
    names = sorted(p.name for p in d.iterdir())
    assert "rate_histogram_c1.png" in names and "rates_by_superclass_c1.dark.svg" in names
    assert "outcome_out.png" in names and len(names) == 12
    assert not [p for p in (tmp_path / "figures" / ".staging").rglob("*") if p.is_file()]  # moved
    assert movie == tmp_path / "animations" / "E1_engine_gate" / "run1" / "activity_c1.mp4"
    assert movie.stat().st_size
    assert ("activity_c1.mp4", "animations") in logged
    assert sum(1 for _, sub in logged if sub == "figures") == 8  # final condition figures only


def test_visuals_record_failures(e1, tmp_path):
    viz = e1.Visuals("run1", e1.Tracker(), tmp_path)

    def broken(theme="light"):
        raise RuntimeError("boom")

    assert viz.figure(broken, name="x", log=True) == []
    empty = (np.zeros(0), np.zeros(0, np.int64))
    assert viz.movie("m", empty, np.array([]), movie_ms=1.0, slowdown=1.0, title="") is None
    assert len(viz.errors) == 2 and "boom" in viz.errors[0] and "no spikes" in viz.errors[1]


def test_reference_trial_rates_count_silent_trials(e1, tmp_path):
    df = pd.DataFrame({"t": [0.1, 0.2, 0.3, 0.5], "trial": [0, 0, 2, 2], "flywire_id": [7, 7, 7, 8]})
    path = tmp_path / "ref.parquet"
    df.to_parquet(path)
    assert e1.reference_trial_rates(path, [7]).tolist() == [2.0, 0.0, 1.0]
    assert e1.reference_trial_rates(path, [7, 8]).tolist() == [1.0, 0.0, 1.0]


def test_movie_order_puts_driven_neurons_in_their_own_group(e1):
    labels = np.array(["sensory", "sensory", "central", "sensory"], dtype=object)
    driven = np.array([True, False, False, True])
    order, groups = e1.movie_order(np.array([0, 1, 2, 3]), labels, driven)
    assert dict(zip(order.tolist(), groups.tolist(), strict=True)) == {
        0: e1.DRIVEN_GROUP,
        3: e1.DRIVEN_GROUP,
        1: "sensory",
        2: "central",
    }


def test_condition_figures_give_no_regime_verdict(e1, tmp_path):
    seen = {}

    class V:
        def figure(self, builder, *args, name, log, **kwargs):
            seen[name] = builder(*args, theme="light", **kwargs).axes[0].get_title(loc="left")

    cfg = E1ShiuConfig.model_validate(_cfg_dict())
    labels = np.array(["sensory", "central", "central", "motor", "unknown"], dtype=object)
    counts = np.array([[20, 5, 0, 9, 0], [22, 4, 1, 11, 0]])
    driven = np.array([True, False, False, False, False])
    e1.condition_figures(V(), cfg.conditions[0], counts, 100.0, labels, final=True, driven=driven)
    for title in seen.values():
        assert "PASS" not in title and "FAIL" not in title and "reference only" in title
    hist = next(t for n, t in seen.items() if n.startswith("rate_histogram"))
    assert "1 driven left out (1 of them above 100 Hz)" in hist
    band = next(t for n, t in seen.items() if n.startswith("rates_by_superclass"))
    assert "unknown not counted" in band


# predictions mode ------------------------------------------------------------------------------------
def test_registered_prediction_list_is_complete():
    doc = ShiuPredictions.from_yaml(PREDICTIONS)
    preds, conds = doc.select()
    assert len(preds) == 164 and len({q.id for q in preds}) == 164
    # Shiu's own model is right on 150 of 164 (Supplementary Table 10: 0.91)
    assert sum(q.shiu_v630.correct for q in preds) == 150
    assert conds[0].name == "rest" and len(conds) == len(doc.conditions)
    targets = [m.v783 for m in doc.id_map_v630_to_v783.values()]
    assert len(targets) == len(set(targets))


def test_first_predictions_take_only_their_conditions():
    preds, conds = ShiuPredictions.from_yaml(PREDICTIONS).select(first=10)
    assert len(preds) == 10
    assert {c.name for c in conds} == {n for q in preds for n in (q.condition, q.baseline)}


def test_predictions_reject_unknown_names():
    doc = yaml.safe_load(PREDICTIONS.read_text(encoding="utf-8"))
    doc["predictions"][0]["baseline"] = "nope"
    with pytest.raises(pydantic.ValidationError, match="P001: unknown condition"):
        ShiuPredictions.model_validate(doc)
    doc["predictions"][0].update(baseline="rest", expect="more")
    with pytest.raises(pydantic.ValidationError, match="expect"):
        ShiuPredictions.model_validate(doc)


def test_v783_neuron_sets_replace_mapped_ids_only():
    doc = ShiuPredictions.from_yaml(PREDICTIONS)
    v630, v783 = doc.neuron_sets["sugar_grn_L"].ids, doc.v783_neuron_sets()["sugar_grn_L"]
    changed = [(a, b) for a, b in zip(v630, v783, strict=True) if a != b]
    assert changed == [(720575940620900446, 720575940639259967)]  # the one mapped id of this set


def test_silenced_zeroes_outgoing_synapses_only(e1, graph):
    w = e1.weight_matrix(graph, graph.neurons["sign"].to_numpy().astype(np.int64))
    s = e1.silenced(w, graph.index_of(np.array([30])))
    i30 = int(graph.index_of(np.array([30]))[0])
    assert s[i30].nnz == 0 and s[:, i30].nnz == w[:, i30].nnz
    assert w[i30].nnz == 2  # the input matrix is untouched
    assert e1.silenced(w, None) is w


@pytest.mark.parametrize(
    ("test", "base", "kw", "call"),
    [
        ([5.0] * 30, [0.0] * 30, {}, "up"),
        ([1.0] * 30, [0.0] * 30, {"up_hz": 2.0}, "none"),  # increase below the bound
        ([0.0] * 30, [10.0] * 30, {"down_ratio": 0.8}, "down"),
        ([9.0] * 30, [10.0] * 30, {"down_ratio": 0.8}, "none"),  # 10% decrease, bound is 20%
        ([2.0] * 30, [10.0] * 30, {"down_hz": 1.0}, "none"),  # not eliminated
        ([0.0] * 30, [0.0] * 30, {}, "none"),  # all ties
        ([1.0] * 16 + [0.0] * 14, [0.5] * 30, {}, "none"),  # 16 up, 14 down: no direction
    ],
)
def test_call_change(test, base, kw, call):
    assert call_change(np.array(test), np.array(base), 0.05, **kw)["call"] == call


def test_score_predictions_marks_unresolvable_readout():
    q = Prediction(id="P1", location="l", claim="c", condition="a", baseline="rest", readout="r", expect="up",
                   experiment="e", shiu_v630={"call": "up", "correct": True})  # fmt: skip
    (row,) = score_predictions([q], {}, 0.05)  # readout set r has no neuron on v783
    assert row["reproduced"] is False and row["call"] is None and row["agrees_with_shiu_model"] is False
    rates = {("a", "r"): np.full(30, 3.0), ("rest", "r"): np.zeros(30)}
    (row,) = score_predictions([q], rates, 0.05)
    assert row["call"] == "up" and row["reproduced"] and row["agrees_with_shiu_model"]


def test_reproduced_by_expect_shows_a_silent_engine():
    """A silent engine (every call none) reproduces the none rows only: 107 of 164 overall, 0 directional."""
    rows = [{"expect": c, "reproduced": c == "none"} for c in ["up"] * 40 + ["down"] * 17 + ["none"] * 107]
    split = reproduced_by_expect(rows)
    assert split["none"] == {"n": 107, "reproduced": 107, "fraction": 1.0}
    assert split["directional"] == {"n": 57, "reproduced": 0, "fraction": 0.0}


# predictions mode: per-trial persistence, resume and the lost-worker retry --------------------------------
def _fake_trial(job, marks=None, fail=None):
    """A tiny synthetic trial: counts from the seed; ``fail(job, attempt)`` can kill, hang or raise."""
    import os
    import time as _time

    cond, k, seed, _ = job
    if marks is not None:
        attempt = len(list(marks.glob(f"{cond}_{k}_*")))
        (marks / f"{cond}_{k}_{attempt}_{os.getpid()}").touch()
        if fail is not None:
            fail(job, attempt)
    _time.sleep(0.01)
    counts = np.arange(4, dtype=np.int32) + seed
    return {
        "condition": cond,
        "trial": k,
        "seed": seed,
        "counts": counts,
        "build_s": 0.0,
        "run_s": 0.0,
        "qrtf": 1.0,
    }


def _jobs(conds=("c1", "c2"), trials=3):
    return [(c, k, 1000 + k, 50.0) for c in conds for k in range(trials)]


def test_save_and_load_trial_round_trip(e1, tmp_path):
    res = _fake_trial(("c1", 2, 7, 50.0))
    path = e1.trial_file(tmp_path, "c1", 2)
    e1.save_trial(path, res, 50.0)
    assert path == tmp_path / "trials" / "c1__trial002.npz"
    assert [p.name for p in path.parent.iterdir()] == [path.name]  # no partial file left
    back = e1.load_trial(path)
    assert (back["condition"], back["trial"], back["seed"], back["t_run_ms"]) == ("c1", 2, 7, 50.0)
    np.testing.assert_array_equal(back["counts"], res["counts"])


def test_dispatch_persists_each_trial(e1, tmp_path):
    jobs = _jobs()
    got = list(e1.dispatch_trials(_fake_trial, jobs, tmp_path, 3, poll_s=0.05))
    assert sorted((r["condition"], r["trial"]) for r in got) == sorted((j[0], j[1]) for j in jobs)
    assert not any(r["resumed"] for r in got)
    for c, k, seed, _ in jobs:
        np.testing.assert_array_equal(
            e1.load_trial(e1.trial_file(tmp_path, c, k))["counts"], np.arange(4) + seed
        )


def test_resume_reruns_only_missing_trials(e1, tmp_path):
    marks = tmp_path / "marks"
    marks.mkdir()
    jobs = _jobs()
    list(e1.dispatch_trials(_fake_trial, jobs[:4], tmp_path, 2, poll_s=0.05))  # a run that stopped early
    got = list(e1.dispatch_trials(lambda j: _fake_trial(j, marks), jobs, tmp_path, 2, poll_s=0.05))
    assert sum(r["resumed"] for r in got) == 4
    assert sorted(p.name.rsplit("_", 2)[0] for p in marks.iterdir()) == ["c2_1", "c2_2"]
    assert len(got) == len(jobs)


def test_resume_rejects_a_trial_of_another_run(e1, tmp_path):
    e1.save_trial(e1.trial_file(tmp_path, "c1", 0), _fake_trial(("c1", 0, 5, 50.0)), 50.0)
    with pytest.raises(ValueError, match="not the job"):
        list(e1.dispatch_trials(_fake_trial, [("c1", 0, 1000, 50.0)], tmp_path, 1))


def _die_once(job, attempt):
    import os
    import signal

    if job[:2] == ("c1", 1) and attempt == 0:
        os.kill(os.getpid(), signal.SIGKILL)  # a worker lost mid-task, no traceback


def _hang_once(job, attempt):
    import time as _time

    if job[:2] == ("c2", 0) and attempt == 0:
        _time.sleep(3600)


@pytest.mark.parametrize("fail", [_die_once, _hang_once])
def test_lost_trial_is_logged_and_rerun_once(e1, tmp_path, capsys, fail):
    marks = tmp_path / "marks"
    marks.mkdir()
    jobs = _jobs()
    target = lambda j: _fake_trial(j, marks, fail)  # noqa: E731
    got = list(e1.dispatch_trials(target, jobs, tmp_path, 3, timeout_s=2.0, poll_s=0.05))
    assert sorted((r["condition"], r["trial"]) for r in got) == sorted((j[0], j[1]) for j in jobs)
    assert len(list(marks.iterdir())) == len(jobs) + 1  # one rerun
    err = capsys.readouterr().err
    assert err.count("worker death") == 1 and "rerunning it" in err
    assert ("signal 9" if fail is _die_once else "terminated") in err


def test_trial_that_keeps_failing_raises_after_the_rest(e1, tmp_path, capsys):
    def always(job, attempt):
        if job[:2] == ("c1", 0):
            raise RuntimeError("boom")

    marks = tmp_path / "marks"
    marks.mkdir()
    jobs = _jobs()
    seen = []
    with pytest.raises(
        RuntimeError, match=r"1 trial\(s\) failed 2 time\(s\): c1 trial 0; rerun with --resume"
    ):
        for r in e1.dispatch_trials(lambda j: _fake_trial(j, marks, always), jobs, tmp_path, 2, poll_s=0.05):
            seen.append((r["condition"], r["trial"]))
    assert len(seen) == len(jobs) - 1
    assert not e1.trial_file(tmp_path, "c1", 0).exists()
    assert "giving up on it" in capsys.readouterr().err
