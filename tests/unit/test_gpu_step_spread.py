"""scripts/gpu_step_shape_spread.py: the shape plan, the pairwise state statistics, the spread of I, and the
CPU step's independence of the batch shape (the reference the GPU arms are read against)."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from flybrain.core.operating_point import driven_engine
from flybrain.openloop import states

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "gpu_step_shape_spread", ROOT / "scripts" / "gpu_step_shape_spread.py"
)
spread_mod = sys.modules.setdefault(_spec.name, importlib.util.module_from_spec(_spec))
_spec.loader.exec_module(spread_mod)
Arm = spread_mod.Arm

KEYS = ["nominal", "T4.1", "T4.7-dim-warm", "ego/nominal", "ego/T4.1"]
SCORED = ["nominal", "T4.1"]


def test_engines_and_scored_order():
    b1 = [["nominal"], ["T4.1"]]
    assert spread_mod.engines(b1, KEYS, SCORED) == [([0], [0]), ([1], [0])]
    b5 = [["T4.1", "T4.7-dim-warm", "nominal"]]
    assert spread_mod.engines(b5, KEYS, SCORED) == [([1, 2, 0], [0, 2])]
    assert spread_mod.scored_order(b5, SCORED) == [1, 0]  # engine rows (T4.1, nominal) -> (nominal, T4.1)
    with pytest.raises(ValueError, match="once"):
        spread_mod.engines([["nominal", "nominal"], ["T4.1"]], KEYS, SCORED)
    with pytest.raises(ValueError, match="not in the material"):
        spread_mod.engines([["nominal", "T4.1", "T4.4"]], KEYS, SCORED)


def test_first_divergence_and_pair_stats():
    rng = np.random.default_rng(0)
    a = rng.random((2, 30, 8)).astype(np.float32)
    b = a.copy()
    b[0, 12:, 3] += 1e-6
    assert spread_mod.first_divergence(a[0], a[0]) is None
    assert spread_mod.first_divergence(a[0], b[0]) == 12
    hz = rng.uniform(0, 20, (2, 8)).astype(np.float32)
    x = [{"features": a, "dn_neuron_hz": hz}] * 3
    y = [
        {"features": a, "dn_neuron_hz": hz},
        {"features": b, "dn_neuron_hz": hz},
        {"features": b, "dn_neuron_hz": hz},
    ]
    same = spread_mod.pair_stats(x, x, 0)
    assert same["blocks_identical"] == 3 and same["first_divergence_frame_median"] is None
    assert same["feature_r"] == pytest.approx(1.0) and same["parity_passed"]
    assert same["mean_ref_hz"] == same["mean_test_hz"] == pytest.approx(float(hz[0].mean()))
    diff = spread_mod.pair_stats(x, y, 0)
    assert diff["blocks_identical"] == 1 and diff["first_divergence_frame_median"] == 12.0
    assert spread_mod.pair_stats(x, y, 1)["blocks_identical"] == 3  # row 1 untouched


def test_spread_repeats_shapes_and_cpu():
    arms = {
        "cpu": Arm(shape="b2", device="cpu"),
        "b1-r0": Arm(shape="b1", device="cuda"),
        "b1-r1": Arm(shape="b1", device="cuda", repeat=1),
        "b4-r0": Arm(shape="b4", device="cuda"),
        "b4-r1": Arm(shape="b4", device="cuda", repeat=1),
        "seed": Arm(shape="b2", device="cuda", seed_offset=1000),
        "pilot": Arm(shape="b4", device="cuda", pilot=True),
        "det": Arm(shape="b1", device="cuda", deterministic=True, blocks=[0]),
    }
    i = {"cpu": 0.0, "b1-r0": 0.01, "b1-r1": 0.03, "b4-r0": 0.05, "b4-r1": 0.05, "seed": 0.02, "pilot": 0.04}
    s = spread_mod.spread(i, arms)
    assert s["repeat_diff"] == pytest.approx({"b1": 0.02, "b4": 0.0})
    assert s["repeat_sd"] == pytest.approx(np.sqrt((0.02**2 + 0) / 2 / 2))
    assert s["shape_means"] == pytest.approx({"b1": 0.02, "b4": 0.05})
    assert s["shape_F"] == pytest.approx(np.var([0.02, 0.05], ddof=1) / (s["repeat_sd"] ** 2 / 2))
    assert s["gpu_n"] == 6  # the pilot counts as a realization, the deterministic probe (no I) does not
    seed0 = [0.01, 0.03, 0.05, 0.05, 0.04]
    assert s["seed0_n"] == 5 and s["seed0_sd"] == pytest.approx(np.std(seed0, ddof=1))
    fresh = [0.01, 0.03, 0.05, 0.05]  # seed0 without the pilot's stored states
    assert s["fresh_n"] == 4 and s["fresh_sd"] == pytest.approx(np.std(fresh, ddof=1))
    assert s["fresh_range"] == pytest.approx(0.04) and s["pilots_outside_fresh_range"] == []
    i["pilot"] = 0.06
    assert spread_mod.spread(i, arms)["pilots_outside_fresh_range"] == ["pilot"]
    assert s["other_seeds_minus_seed0_mean"] == pytest.approx({1000: 0.02 - np.mean(seed0)})
    assert s["cpu_minus_seed0_mean"] == pytest.approx(-np.mean(seed0))


def test_pair_group():
    cpu, a = Arm(shape="b2", device="cpu"), Arm(shape="b2", device="cuda")
    assert spread_mod.pair_group(cpu, a) == "GPU against CPU"
    assert spread_mod.pair_group(cpu, Arm(shape="b2", device="cuda", seed_offset=1)) == "other Poisson seed"
    assert spread_mod.pair_group(a, Arm(shape="b2", device="cuda", seed_offset=1)) == "other Poisson seed"
    assert spread_mod.pair_group(a, Arm(shape="b2", device="cuda", pilot=True)) == "same shape"
    assert spread_mod.pair_group(a, Arm(shape="b4", device="cuda", repeat=1)) == "different shapes"


def test_later_fields_leave_the_sprint_21_dumps_unchanged():
    """The sprint 22 fields (an arm's network, the config's networks and stored dtype) are left out of every
    dump at their defaults: the sprint 21 config keeps its key, its config hash and its arms' arm.json."""
    old = '{"shape":"b2","device":"cuda","repeat":0,"seed_offset":1000,"deterministic":false,'
    old += '"batch_invariant":false,"compile":true,"blocks":null,"pilot":false}'
    assert Arm(shape="b2", device="cuda", seed_offset=1000).model_dump_json() == old
    assert '"network":"N1"' in Arm(shape="b2", device="cuda", network="N1").model_dump_json()
    base = {"run_id": "x", "paper": "A", "experiment": "E1", "seed": 0, "engine": "torch_csr", "dt": 1.0,
            "material": "m.yaml", "pilots": {}, "reference_pilot": "p", "instance": "i", "scored": SCORED,
            "shapes": {"b2": [SCORED]}, "arms": {"a": {"shape": "b2", "device": "cuda"}},
            "delta": 0.01, "pilot_gap": 0.012}  # fmt: skip
    cfg = spread_mod.SpreadConfig.model_validate(base)
    assert set(cfg.model_dump()) == set(base) and cfg.instance_of("connectome") == "i"
    more = spread_mod.SpreadConfig.model_validate(
        base | {"networks": {"N1": "n1"}, "arms": {"a": {"shape": "b2", "device": "cuda", "network": "N1"}}}
    )
    assert more.model_dump()["networks"] == {"N1": "n1"} and more.instance_of("N1") == "n1"
    with pytest.raises(ValueError, match="unknown networks"):
        spread_mod.SpreadConfig.model_validate(base | {"arms": {"a": {"shape": "b2", "device": "cuda",
                                                                       "network": "N1"}}})  # fmt: skip


def test_seed_spread_groups_and_correlation():
    arms = {f"c{k}": Arm(shape="b4", device="cuda", seed_offset=k) for k in (0, 3, 4, 5)}
    arms |= {f"n{k}": Arm(shape="b4", device="cuda", seed_offset=k, network="N1") for k in (0, 3, 4, 5)}
    arms |= {
        "c-r1": Arm(shape="b4", device="cuda", repeat=1),
        "cpu": Arm(shape="b4", device="cpu"),
        "pilot": Arm(shape="b4", device="cuda", pilot=True),
        "c-b2": Arm(shape="b2", device="cuda"),
    }
    c = {0: 0.0, 3: 0.02, 4: -0.01, 5: 0.03}
    info = {f"c{k}": {"nominal": v} for k, v in c.items()}
    info |= {f"n{k}": {"nominal": 2 * v + 1} for k, v in c.items()}  # moves with the connectome exactly
    info |= {n: {"nominal": 9.0} for n in ("c-r1", "pilot", "cpu", "c-b2")}  # none of them is a seed arm
    s = spread_mod.seed_spread(info, arms, ["nominal"])
    assert set(s["groups"]) == {"connectome@b4", "N1@b4"}  # c-b2 alone at its shape: no group
    g = s["groups"]["connectome@b4"]["nominal"]
    assert g["by_offset"] == c and g["seed_n"] == 4
    assert g["seed_sd"] == pytest.approx(np.std(list(c.values()), ddof=1))
    assert g["seed_range"] == pytest.approx(0.04)
    cor = s["correlation"]["connectome@b4 | N1@b4"]["nominal"]
    assert cor["n"] == 4 and cor["r"] == pytest.approx(1.0) and cor["p"] == pytest.approx(0.0, abs=1e-9)


def test_deterministic_arm_restores_the_mode():
    before = torch.are_deterministic_algorithms_enabled()
    with spread_mod.step_variant(Arm(shape="b1", device="cuda", deterministic=True), states):
        assert torch.are_deterministic_algorithms_enabled()
    assert torch.are_deterministic_algorithms_enabled() == before


def test_step_variant_patches_and_restores():
    import torch._inductor.config as ind

    class Mod:
        gpu_step = staticmethod(states.gpu_step)

    before = (ind.batch_invariant, ind.deterministic)
    with spread_mod.step_variant(Arm(shape="b1", device="cuda", compile=False, batch_invariant=True), Mod):
        assert Mod.gpu_step(2, 1.0)["compile_step"] is False and ind.batch_invariant
        assert torch.are_deterministic_algorithms_enabled()
    assert Mod.gpu_step(2, 1.0)["compile_step"] is True and (ind.batch_invariant, ind.deterministic) == before


def _small():
    """A 60-neuron core and three frames-by-VPN current streams (12 frames, 10 VPNs)."""
    rng = np.random.default_rng(1)
    w = sp.random(60, 60, density=0.1, random_state=2, format="csr")
    w.data = np.round(rng.normal(0, 5, w.nnz))
    return w, rng.normal(0, 50, (3, 12, 10))


def _engine(w, batch, n_steps, **kw):
    """As run_openloop_pilot.engine: host-drawn kicks shared by every row, every row from row 0's state."""
    eng = driven_engine(w, 0.275, "poisson", 20.0, np.ones(w.shape[0], bool), dt_ms=1.0, n_steps=n_steps,
                        seed=3, batch=batch, **kw)  # fmt: skip
    eng.v[1:] = eng.v[0]
    return eng


def test_cpu_step_rows_do_not_depend_on_the_batch():
    """The reference: a stream's DN features on the CPU step are bit-identical whatever else is batched
    with it (the pilots' stored CPU block agrees across batches 2, 4 and 5 for the same reason)."""
    w, cur = _small()
    vpn, dn = np.arange(10), np.arange(20)
    n = 20 + 12 * 20
    one, c1 = states.run_frames(_engine(w, 1, n), cur[:1], vpn, dn, 0.1, 20)
    three, c3 = states.run_frames(_engine(w, 3, n), cur, vpn, dn, 0.1, 20)
    assert c1.sum() > 0 and np.array_equal(one[0], three[0]) and np.array_equal(c1[0], c3[0])
    swapped, _ = states.run_frames(_engine(w, 3, n), cur[[1, 0, 2]], vpn, dn, 0.1, 20)
    assert np.array_equal(swapped[1], three[0])  # the row's position in the batch does not matter either


@pytest.mark.gpu
@pytest.mark.skipif(
    not (os.environ.get("CUDA_VISIBLE_DEVICES") and torch.cuda.is_available()),
    reason="CUDA only, with the GPU named (scripts/polite_run.sh -g 0)",
)
def test_deterministic_uncompiled_gpu_step_ignores_the_batch():
    """The fix the record names: deterministic algorithms and the graph-captured step without torch.compile
    give a stream the same features at batch 1 and batch 3, and on a repeat."""
    w, cur = _small()
    vpn, dn = np.arange(10), np.arange(20)
    n = 20 + 12 * 20
    arm = Arm(shape="b1", device="cuda", deterministic=True, compile=False)

    def run(rows):
        with spread_mod.step_variant(arm, states):
            eng = _engine(w, len(rows), n, **states.gpu_step(len(rows), 1.0))
            return states.run_frames(eng, cur[rows], vpn, dn, 0.1, 20)[0]

    a, b, c = run([0]), run([0]), run([0, 1, 2])
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[0], c[0])


def test_operating_point_match_includes_the_kick(tmp_path):
    """A pilot whose run card has no kick_frac (Shiu's kick) matches an unkicked material only."""
    from types import SimpleNamespace

    import yaml

    card = {f: 1.0 for f in spread_mod.OP_POINT if f != "kick_frac"} | {"instances": ["i"]}
    (tmp_path / "run_card.yaml").write_text(yaml.safe_dump({"config": card}))
    cfg = SimpleNamespace(pilots={"p": str(tmp_path)}, instance="i", networks={})
    spread_mod.check_operating_point(cfg, SimpleNamespace(**dict.fromkeys(card, 1.0), kick_frac=None))
    with pytest.raises(SystemExit, match="kick_frac"):
        spread_mod.check_operating_point(cfg, SimpleNamespace(**dict.fromkeys(card, 1.0), kick_frac=0.25))
