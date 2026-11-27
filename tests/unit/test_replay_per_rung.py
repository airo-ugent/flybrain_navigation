"""Replay per rung (PI decision 5, not yet registered): the pilot config field, the scene blocks it gives each
role, the pilot's rank test on a rung's blocks, and the statistics on a pilot whose rungs ran different
block counts (docs/decisions/wp3-replay-per-rung.md)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from analysis import reliability as rl
from flybrain.readout.ridge import nested_cv
from scripts import run_d2_pilot_stats as stats
from scripts import run_openloop_pilot as pilot

ROOT = Path(__file__).resolve().parents[2]

ROLES = ["connectome", "N5-a9f549", "N5-695045", "N1-8b236d", "N1-af82dc", "N3c-8a1dad", "N3c-6b2b2c"]


# -- the config field ---------------------------------------------------------------------------------------


def test_unset_replay_keeps_the_k5_ego_pilot_key():
    """replay_s unset is left out of the dump: the sprint 20 pilot config keeps the sha256 it had at e96f82c,
    so its output directory (openloop_pilot/96de8aa9cbfbd787) does not move."""
    cfg = pilot.PilotConfig.from_yaml(ROOT / "experiments" / "E3_openloop" / "pilot_k5_ego.yaml")
    assert cfg.replay_s is None and "replay_s" not in cfg.model_dump(mode="json")
    assert cfg.config_hash() == "54e56990a37b29c0fac7d9c69250473f26f5d04f019b3f59b37e47927c07239d"


def test_set_replay_enters_the_dump_and_the_hash():
    cfg = pilot.PilotConfig.from_yaml(ROOT / "experiments" / "E3_openloop" / "pilot_k5_ego.yaml")
    per = cfg.model_copy(update={"replay_s": {"default": 480.0, "N1": 5400.0}})
    assert per.model_dump(mode="json")["replay_s"] == {"default": 480.0, "N1": 5400.0}
    assert per.config_hash() != cfg.config_hash()
    data = yaml.safe_load((ROOT / "experiments" / "E3_openloop" / "pilot_k5_ego.yaml").read_text())
    for bad in ({}, {"N1": 0.0}, {"default": -30.0}):
        with pytest.raises(ValueError, match="replay_s"):
            pilot.PilotConfig.model_validate(data | {"replay_s": bad})


# -- scene blocks per role ----------------------------------------------------------------------------------


def test_every_block_without_replay():
    assert pilot.replay_blocks(None, ROLES, [30.0] * 16) == dict.fromkeys(ROLES, 16)


def test_blocks_per_rung_and_the_connectome_on_the_most():
    nb = pilot.replay_blocks({"default": 1800, "N1": 5400, "N5": 3543}, ROLES, [30.0] * 200)
    assert nb["N5-a9f549"] == nb["N5-695045"] == 119  # ceil(3543 / 30), the sprint 20 recommendation
    assert nb["N1-8b236d"] == 180 and nb["N3c-8a1dad"] == 60
    assert nb["connectome"] == 180 and list(nb) == ROLES
    # a value within half a frame of a block end does not take one more block
    assert pilot.replay_blocks({"default": 480.005}, ROLES, [30.0] * 20)["N1-8b236d"] == 16


def test_replay_longer_than_the_listed_blocks_is_refused():
    """Replay is distinct scene blocks: no repeats fill a shortfall."""
    with pytest.raises(SystemExit, match="another twin batch"):
        pilot.replay_blocks({"default": 480, "N1": 5400}, ROLES, [30.0] * 16)


def test_unknown_rung_and_missing_default_are_refused():
    with pytest.raises(SystemExit, match="N3s"):
        pilot.replay_blocks({"default": 480, "N3s": 900}, ROLES, [30.0] * 16)
    with pytest.raises(SystemExit, match="no default"):
        pilot.replay_blocks({"N1": 480}, ROLES, [30.0] * 16)
    assert pilot.replay_blocks({"default": 240}, ["connectome"], [30.0] * 16) == {"connectome": 8}


def test_rank_test_uses_the_connectome_on_the_rungs_blocks():
    table = {"connectome": {"T4.1": 0.0}, "N1-a": {"T4.1": 0.1}, "N1-b": {"T4.1": 0.2}}
    assert pilot.rank_tests(table, list(table), ["T4.1"])["N1/T4.1"]["p"] == 1.0
    on_n1 = {"N1": {"T4.1": 0.3}}
    assert pilot.rank_tests(table, list(table), ["T4.1"], on_n1)["N1/T4.1"]["p"] == pytest.approx(1 / 3)


# -- the statistics on a per-rung pilot ---------------------------------------------------------------------

STREAMS = ("nominal", "ego/nominal", "T4.1", "ego/T4.1")
T, N_DN = 12, 5


def _write_pilot(tmp_path: Path, nb_role: dict[str, int], n_blocks: int, replay_s: dict | None):
    """A pilot directory with random DN features per role and block (the 4 streams), e_perp, its results'
    I (on each role's blocks, and the connectome's on each shorter rung's) and run card."""
    rng = np.random.default_rng(0)
    out = tmp_path / "pilot"
    names = [f"b{i:02d}" for i in range(n_blocks)]
    blocks = np.repeat(np.arange(n_blocks), T)
    ep = rng.normal(size=(len(blocks), 2))
    feats = {}
    for role, k in nb_role.items():
        w = rng.normal(size=(N_DN, 2))
        for i, b in enumerate(names[:k]):
            x = np.stack(
                [ep[blocks == i] @ w.T * (0.3 + 0.1 * j) + rng.normal(size=(T, N_DN)) for j in range(4)]
            )
            (out / "states" / role).mkdir(parents=True, exist_ok=True)
            np.savez(out / "states" / role / f"{b}.npz", features=x)
        feats[role] = {
            s: np.concatenate([np.load(out / "states" / role / f"{b}.npz")["features"][j] for b in names[:k]])
            for j, s in enumerate(STREAMS)
        }

    def info(x: dict, k: int) -> dict:
        m = blocks < k
        return {s: nested_cv(v.astype(np.float64), ep[m], blocks[m])["I"] for s, v in x.items()}

    res = {
        "blocks": names,
        "streams": {b: list(STREAMS) for b in names},
        "information_retained": {r: info(x, nb_role[r]) for r, x in feats.items()},
    }
    if replay_s is not None:
        res["replay"] = {"configured_s": replay_s, "blocks_per_role": nb_role}
        rung_k = {r.split("-")[0]: k for r, k in nb_role.items() if r != "connectome"}
        res["connectome_on_rung_blocks"] = {
            r: {
                "blocks": k,
                "information_retained": info({s: v[: k * T] for s, v in feats["connectome"].items()}, k),
            }
            for r, k in rung_k.items()
            if k < nb_role["connectome"]
        }
    (out / "run_card.yaml").write_text(
        yaml.safe_dump({"config": {} if replay_s is None else {"replay_s": replay_s}})
    )
    return out, res, ep, blocks


def _members(names):
    return {r: m for r in stats.RUNGS if (m := [n for n in names if n.split("-")[0] == r])}


def test_replay_plan_without_and_with_per_rung_blocks():
    roles = ["connectome", "N1-a", "N1-b", "N3c-a", "N3c-b"]
    store = {n: n for n in roles}
    res = {"blocks": [f"b{i}" for i in range(16)]}
    nb, conn = stats.replay_plan(res, store, _members(roles))
    assert nb == {**dict.fromkeys(roles, 16)} and conn == {"N1": "connectome", "N3c": "connectome"}
    res["replay"] = {"blocks_per_role": {"connectome": 16, "N1-a": 16, "N1-b": 16, "N3c-a": 8, "N3c-b": 8}}
    nb, conn = stats.replay_plan(res, store, _members(roles))
    assert conn == {"N1": "connectome", "N3c": "connectome@N3c"} and nb["connectome@N3c"] == 8
    # role swap: the subject (an N3c instance, 8 blocks) cannot pair with N1's 16
    swap = {
        "connectome": "N3c-a",
        "N3c-abdbef": "connectome",
        "N1-a": "N1-a",
        "N1-b": "N1-b",
        "N3c-b": "N3c-b",
    }
    with pytest.raises(SystemExit, match="too few"):
        stats.replay_plan(res, swap, _members(list(swap)))
    # a subject with the most blocks: the identity joins N3c cut to the rung's 8 blocks
    res["replay"]["blocks_per_role"] |= {"N1-a": 8, "N1-b": 8, "N3c-a": 16}
    nb, conn = stats.replay_plan(res, swap, _members(list(swap)))
    assert nb["N3c-abdbef"] == nb["N3c-b"] == 8 and conn == {"N1": "connectome@N1", "N3c": "connectome@N3c"}


def test_stats_on_a_per_rung_pilot(tmp_path):
    """Sums on each role's blocks reproduce the pilot's I, the connectome is rescored on the shorter rung's
    blocks, and the rule's recommendation sits beside the configured replay and the measured one."""
    nb_role = {"connectome": 10, "N1-a": 10, "N1-b": 10, "N1-c": 10, "N3c-a": 6, "N3c-b": 6, "N3c-c": 6}
    replay_s = {"default": 300.0, "N3c": 180.0}
    out, res, ep, blocks = _write_pilot(tmp_path, nb_role, 10, replay_s)
    store = {n: n for n in nb_role}
    members = _members(list(store))
    nb, conn = stats.replay_plan(res, store, members)
    assert conn == {"N1": "connectome", "N3c": "connectome@N3c"}
    sums, curves, _, check = stats.instance_sums(out, res, store, ep, blocks, nb, conn, 0.0)
    assert max(check.values()) < 1e-9 and "connectome@N3c" in check
    assert len(sums["connectome@N3c"]["T4.1"]) == 6 and len(sums["N3c-a"]["T4.1"]) == 6
    assert len(curves["N3c-a"]["gaussian"]) == len(stats.LEVELS["gaussian"])
    full = {n: {k: stats.stat(sums[n], np.arange(nb[n]), k) for k in ("deg", "nom")} for n in sums}
    closed = {"reliability": {"noise_sd": 0.05, "episodes_in_estimate": 2}}
    rel = stats.reliability(sums, full, members, 0.01, closed, conn, replay_s)
    n3c = rel["per_rung"]["N3c"]
    assert n3c["configured_replay_s"] == 180.0 and n3c["measured_s"] == 180.0 and n3c["measured_blocks"] == 6
    assert (
        rel["per_rung"]["N1"]["configured_replay_s"] == 300.0 and rel["per_rung"]["N1"]["measured_s"] == 300.0
    )
    want, cap = rl.replay_length(n3c["noise_sd"], 180.0, n3c["null_sd"], 0.01, stats.PLANNED_S)
    assert n3c["replay_s_per_condition"] == want and n3c["at_cap"] == cap
    assert len(n3c["paired_half_a"]) == 3 and rel["measured_s_per_condition"] == 300.0
    goal = {"N1": "pass", "N3c": "pass"}
    cls = stats.pilot_classes(sums, full, members, 0.01, goal, conn)
    assert cls["N3c"]["D"] == pytest.approx(
        full["connectome@N3c"]["deg"] - np.median([full[n]["deg"] for n in members["N3c"]])
    )


def test_stats_without_replay_key_score_every_block(tmp_path):
    nb_role = dict.fromkeys(["connectome", "N1-a", "N1-b", "N3c-a", "N3c-b"], 8)
    out, res, ep, blocks = _write_pilot(tmp_path, nb_role, 8, None)
    store = {n: n for n in nb_role}
    nb, conn = stats.replay_plan(res, store, _members(list(store)))
    sums, _, _, check = stats.instance_sums(out, res, store, ep, blocks, nb, conn, 0.0)
    assert set(check) == set(store) and max(check.values()) < 1e-9
    assert set(sums) == set(store)
