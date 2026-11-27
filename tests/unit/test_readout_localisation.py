"""The localisation readout (flybrain/readout/localisation.py) on synthetic states, and
scripts/run_localisation.py on a synthetic pilot directory."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from flybrain.connectome.sources import sha256_file
from flybrain.readout import localisation as loc
from flybrain.readout.ridge import OUTER, block_folds

ROOT = Path(__file__).resolve().parents[2]
N_EP, N_T = 8, 220


def _script():
    spec = importlib.util.spec_from_file_location(
        "run_localisation", ROOT / "scripts" / "run_localisation.py"
    )
    mod = sys.modules.setdefault(spec.name, importlib.util.module_from_spec(spec))
    spec.loader.exec_module(mod)
    return mod


def _episodes(seed: int = 0):
    """Blocks, route progress s (m) along routes of 5 to 9 m at a varying pace, and three rooms."""
    rng = np.random.default_rng(seed)
    blocks = np.repeat(np.arange(N_EP), N_T)
    s = np.concatenate([np.cumsum(rng.uniform(0, 2, N_T)) / N_T * rng.uniform(2.5, 4.5) for _ in range(N_EP)])
    rooms = np.repeat(np.array(["a", "b", "c"])[np.arange(N_EP) % 3], N_T)
    return blocks, s, rooms, rng


def _t() -> np.ndarray:
    """Elapsed time (s) within each of the N_EP blocks of N_T frames."""
    return np.tile(np.arange(N_T) * 0.02, N_EP)


def test_a_state_that_encodes_position_recovers_it():
    blocks, s, rooms, rng = _episodes()
    room_code = (rooms[:, None] == np.array(["a", "b", "c"])).astype(float)
    x = np.column_stack([40 * s, 30 * room_code, rng.normal(size=(len(s), 6))]) + rng.normal(size=(len(s), 1))
    out = loc.scores(x, s[:, None], {"room": rooms}, blocks, _t())
    for w in ("window", "now"):
        assert out[w]["r2"][0] > 0.95
        assert out[w]["room"]["accuracy"] > 0.95 and out[w]["room"]["classes"] == 3
        assert out[w]["gain_over_clock"][0] > 0.05  # the pace varies, so the clock reads s less well


def test_a_state_of_noise_holds_no_position():
    blocks, s, rooms, rng = _episodes()
    out = loc.scores(rng.normal(size=(len(s), 10)), s[:, None], {"room": rooms}, blocks, _t())
    for w in ("window", "now"):
        assert -0.2 < out[w]["r2"][0] < 0.05
        assert out[w]["room"]["accuracy"] <= out[w]["room"]["chance"] + 0.1


def test_the_window_matters_when_position_is_only_in_the_past_states():
    """x(t) holds the target 25 frames ahead, so only x(t - 25) holds the target at t."""
    blocks, _, rooms, rng = _episodes()
    y = rng.normal(size=len(blocks))
    ahead = np.concatenate([np.r_[yb[25:], np.zeros(25)] for yb in np.split(y, N_EP)])
    x = np.column_stack([ahead, rng.normal(size=(len(y), 3))]) * 20 + rng.normal(size=(len(y), 1)) * 0.5
    out = loc.scores(x, y[:, None], {"room": rooms}, blocks, _t())
    assert out["window"]["r2"][0] > 0.9
    assert out["now"]["r2"][0] < 0.05


def test_the_block_folds_never_leak_an_episode():
    """Windows never reach into another block, every block sits in one outer fold, and a state that only
    names its episode cannot predict an episode-level target held out by block (it could if folds split
    episodes)."""
    blocks, _, rooms, rng = _episodes()
    xw = loc.window(blocks[:, None].astype(float), blocks)
    keep = loc.kept(blocks, max(loc.LAGS))
    assert (xw == blocks[keep, None]).all()
    folds = block_folds(blocks[keep], OUTER)
    assert all(len(np.unique(folds[blocks[keep] == b])) == 1 for b in range(N_EP))
    level = np.repeat(rng.normal(size=N_EP), N_T)
    x = 10 * np.eye(N_EP)[blocks] + rng.normal(size=(len(blocks), N_EP))
    out = loc.scores(x, level[:, None], {"room": rooms}, blocks, _t())
    assert out["now"]["r2"][0] < 0.05 and out["window"]["r2"][0] < 0.05
    with pytest.raises(ValueError, match="not contiguous"):
        loc.kept(np.array([0, 0, 1, 0]), 1)


def test_rooms_held_by_one_block_are_left_out():
    blocks, _, _, rng = _episodes()
    x = rng.normal(size=(len(blocks), 4))
    one_each = np.repeat(np.arange(N_EP).astype(str), N_T)
    assert loc.class_accuracy(x, one_each, blocks) is None
    two = np.repeat(np.array(["a", "a", "b", "b", "c", "d", "e", "f"]), N_T)
    assert loc.class_accuracy(x, two, blocks)["classes"] == 2


def test_a_room_whose_blocks_share_one_outer_fold_is_left_out():
    """Room z at block ranks 0 and OUTER shares outer fold 0, so it is never in training when held out."""
    blocks = np.repeat(np.arange(OUTER + 1), 40)
    rooms = np.repeat(np.array(["z", "a", "a", "b", "b", "z"]), 40)
    x = (rooms[:, None] == np.array(["a", "b", "z"])).astype(float)
    out = loc.class_accuracy(x, rooms, blocks)
    assert (out["classes"], out["blocks"], out["accuracy"]) == (2, 4, 1.0)


def test_scores_are_deterministic():
    blocks, s, rooms, rng = _episodes()
    x = np.column_stack([s, rng.normal(size=(len(s), 5))])
    classes = {"room": rooms, "quintile": loc.quintile(s / s.max())}
    once = [loc.scores(x, s[:, None], classes, blocks, _t()) for _ in range(2)]
    assert once[0] == once[1]


def test_a_quintile_encoding_recovers_the_route_quintile():
    """PI decision 46: the route quintile of s / L as a class; a state holding the quintile one-hot recovers
    it from the window and from the current state, well above the majority share."""
    frac = [-0.01, 0.0, 0.19, 0.2, 0.5, 0.999, 1.0]
    np.testing.assert_array_equal(loc.quintile(frac), [0, 0, 0, 1, 2, 4, 4])
    blocks, s, _, rng = _episodes()
    frac = np.concatenate([b / b[-1] for b in np.split(s, N_EP)])
    q = loc.quintile(frac)
    x = 10 * np.eye(loc.QUINTILES)[q] + rng.normal(size=(len(q), loc.QUINTILES))
    out = loc.scores(x, frac[:, None], {"quintile": q}, blocks, _t())
    n_kept = len(np.unique(q[loc.kept(blocks, max(loc.LAGS))]))  # the first 2 s of each block are dropped
    for w in ("window", "now"):
        acc = out[w]["quintile"]
        assert acc["accuracy"] > 0.95 and acc["chance"] < 0.6 and acc["classes"] == n_kept >= 3


def test_the_gain_over_the_clock_is_zero_for_a_state_that_encodes_only_the_clock():
    """PI decision 46: a state that holds only elapsed time (t, t², t³) scores the clock's R² on the same
    steps and folds, so its gain over the clock is zero (exactly for the current state, the clock's own
    inputs; to 0.02 for the window of its lags); the clock reads s well here but not perfectly."""
    blocks, s, rooms, _ = _episodes()
    t = _t()
    for _ in range(2):
        out = loc.scores(loc.clock(t), s[:, None], {"room": rooms}, blocks, t)
        assert 0.5 < out["clock"]["r2"][0] < 0.99
        assert out["now"]["r2"] == out["clock"]["r2"] and out["now"]["gain_over_clock"] == [0.0]
        assert abs(out["window"]["gain_over_clock"][0]) < 0.02
        assert out["window"]["gain_over_clock"][0] == out["window"]["r2"][0] - out["clock"]["r2"][0]


def _pilot(tmp: Path) -> Path:
    """A pilot directory under the file contract: run_card.yaml (episodes), manifest.yaml (outputs' SHA-256),
    states/<name>/<episode>.npz and states_n6/N6-s0/ (``features`` (rows, T, n_dn) float32, row 0 nominal),
    and the episodes' streams (t, progress, route, floor_rects, floor_bounds)."""
    rng = np.random.default_rng(1)
    eps, outputs = [], {}
    pilot = tmp / "pilot"
    for i in range(6):
        d = tmp / "eps" / f"ep{i:02d}"
        d.mkdir(parents=True)
        route = np.column_stack([np.linspace(0, 4 + i % 3, 20), np.zeros(20)])
        s = np.linspace(0, route[-1, 0], N_T)
        width = 6.0 + i % 2
        plan = {"floor_rects": np.array([[0.0, 0.0, width, 0.1]]), "floor_bounds": np.array([-5, -4, 5, 4.0])}
        np.savez(d / "streams.npz", t=np.arange(N_T) * 0.02, progress=s, route=route, **plan)
        eps.append(str(d))
        for sub, name, gain in (("states", "connectome", 30), ("states", "N5-aaaaaa", 10),
                                ("states", "N5-bbbbbb", 5), ("states_n6", "N6-s0", 1)):  # fmt: skip
            if name == "N5-bbbbbb" and i == 5:
                continue  # a shorter replay: the first five blocks
            f = pilot / sub / name / f"ep{i:02d}.npz"
            f.parent.mkdir(parents=True, exist_ok=True)
            row = np.column_stack([gain * s, gain * width * np.ones(N_T), rng.normal(size=(N_T, 3))])
            np.savez(f, features=np.stack([row, rng.normal(size=row.shape)]).astype(np.float32))
            outputs[str(f.relative_to(pilot))] = sha256_file(f)
    (pilot / "run_card.yaml").write_text(yaml.safe_dump({"config": {"episodes": eps}}))
    (pilot / "manifest.yaml").write_text(yaml.safe_dump({"outputs": outputs}))
    return pilot


def test_script_reads_the_pilot_file_contract(tmp_path, monkeypatch, capsys):
    rl = _script()
    pilot = _pilot(tmp_path)
    xs, src = rl.substrates(pilot, [Path(p) for p in yaml.safe_load((pilot / "run_card.yaml").read_text())
                                    ["config"]["episodes"]])  # fmt: skip
    assert list(xs) == ["N5-aaaaaa", "N5-bbbbbb", "connectome", "N6-s0"]
    assert [len(v) for v in xs.values()] == [6, 5, 6, 6] and len(src) == 23
    with np.load(pilot / "states" / "connectome" / "ep03.npz") as z:
        np.testing.assert_array_equal(xs["connectome"][3], z["features"][0].astype(np.float64))

    monkeypatch.setattr(rl, "DERIVED", tmp_path / "out")
    assert rl.main([str(pilot)]) == 0
    printed = capsys.readouterr().out
    assert "never a gate" in printed and "per-rung median" in printed
    (res,) = (yaml.safe_load(f.read_text()) for f in (tmp_path / "out").glob("*/results.yaml"))
    assert res["per_substrate"]["connectome"]["window"]["r2"][0] > 0.9
    assert res["per_substrate"]["N5-bbbbbb"]["blocks"] == 5
    assert res["per_rung_median"]["N5"]["instances"] == 2
    con = res["per_substrate"]["connectome"]
    assert con["now"]["room"]["classes"] == 2 and con["window"]["quintile"]["classes"] >= 3
    gain = np.subtract(con["now"]["r2"], con["clock"]["r2"]).tolist()
    assert con["now"]["gain_over_clock"] == gain
    assert res["layout"] == rl.LAYOUT and "gain_over_clock" in res["per_rung_median"]["N5"]["window"]
    assert "gain over the clock" in printed and "quintile chance" in printed
    with pytest.raises(SystemExit, match="exists"):
        rl.main([str(pilot)])

    f = pilot / "states" / "connectome" / "ep00.npz"
    np.savez(f, features=np.zeros((2, N_T, 5), np.float32))
    with pytest.raises(ValueError, match="differs from the pilot's manifest"):
        rl.substrates(pilot, [tmp_path / "eps" / "ep00"])
