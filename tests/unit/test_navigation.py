"""Navigation metrics on synthetic episodes and the closed-loop criterion machinery (docs/04 1.8, E3, 1.2)."""

import numpy as np
import pytest
import yaml

from analysis import directional as dr
from flybrain.metrics import navigation as nav


def episode(n=101, dt=0.02):
    """A straight 10 m route along x; the base drives 4 m along it at constant speed, 0.3 m off it."""
    t = np.arange(n) * dt
    x = np.linspace(0, 4, n)
    z = {
        "t": t,
        "odom_pose": np.stack([x, np.full(n, 0.3), np.zeros(n)], 1),
        "route": np.stack([np.linspace(0, 10, 501), np.zeros(501)], 1),
        "progress": x.copy(),
        "contact": np.zeros(n, bool),
        "l0_protective": np.zeros(n, bool),
        "l0_warning": np.zeros(n, bool),
        "clearance_static": np.linspace(2, 1, n),
        "clearance_people": np.linspace(1, 0, n),
        "u_goal": np.tile([0.3, 0.1], (n, 1)),
        "readout": np.tile([0.1, 0.0], (n, 1)),
    }
    return z


def test_pspl_known_values():
    assert nav.pspl(5.0, 10.0, 5.0) == pytest.approx(0.5)
    assert nav.pspl(5.0, 10.0, 10.0) == pytest.approx(0.25)  # pi 0.5, l_pi / p 0.5
    assert nav.pspl(12.0, 10.0, 11.0) == pytest.approx(1.0)  # both factors capped at 1
    assert nav.pspl(0.0, 10.0, 0.0) == 0.0


def test_onsets_and_per_km():
    assert nav.onsets(np.array([0, 1, 1, 0, 1, 0, 0, 1], bool)) == 3
    assert nav.onsets(np.array([1, 1, 0], bool)) == 1
    assert nav.onsets(np.zeros(5, bool)) == 0
    assert nav.per_km(2, 500.0) == pytest.approx(4.0)
    assert np.isnan(nav.per_km(1, 0.0))


def test_score_clean_episode():
    s = nav.score(episode())
    assert s["route_m"] == pytest.approx(10.0)
    assert s["path_m"] == pytest.approx(4.0)
    assert s["pspl"] == pytest.approx(0.4)
    assert s["pspl_to_failure"] == pytest.approx(0.4)
    assert s["failure_t"] is None and s["goal_t"] is None and not s["success"]
    assert s["collisions_per_km"] == 0 and s["protective_events"] == 0
    assert s["clearance_static_min_m"] == pytest.approx(1.0)
    assert s["clearance_people_min_m"] == pytest.approx(0.0)
    assert s["people_near_share"] == pytest.approx(50 / 101)
    assert s["readout_share_vx"] == pytest.approx(0.25)
    assert s["readout_share_omega"] == 0.0


def test_events_and_failure_truncation():
    z = episode()
    z["l0_protective"][[50, 51, 80]] = True  # two events
    z["contact"][90:] = True  # one collision
    s = nav.score(z)
    assert s["protective_events"] == 2 and s["collisions"] == 1
    assert s["protective_per_km"] == pytest.approx(2 / 0.004)
    assert s["collisions_per_km"] == pytest.approx(250.0)
    assert s["failure_t"] == pytest.approx(1.0)
    assert s["pspl_to_failure"] == pytest.approx(0.2)  # 2 m of 10 at step 50


def test_goal_counts_only_past_half_the_route():
    n = 201
    z = episode(n)
    # out 5 m and back: the route starts at its goal
    z["route"] = np.concatenate([z["route"][:251], z["route"][250::-1]])
    x = np.concatenate([np.linspace(0, 5, 101), np.linspace(5, 0, 101)[1:]])
    z["odom_pose"] = np.stack([x, np.zeros(n), np.zeros(n)], 1)
    z["progress"] = np.concatenate([np.linspace(0, 5, 101), np.linspace(5, 10, 101)[1:]])
    s = nav.score(z)
    first = np.flatnonzero(x[100:] <= nav.GOAL_M)[0] + 100
    assert s["goal_t"] == pytest.approx(z["t"][first])
    assert s["success"] and s["pspl"] == pytest.approx(1.0)


def test_load_reads_the_episode_directory(tmp_path):
    z = episode()
    np.savez(tmp_path / "streams.npz", **z, dn_hz=np.zeros((101, 3), np.float32))
    (tmp_path / "manifest.yaml").write_text(yaml.safe_dump({"arm": "N1"}))
    m, got = nav.load(tmp_path)
    assert m["arm"] == "N1" and set(got) == set(nav.STREAMS)


def test_statistic_and_criterion():
    s = dr.statistic({"nominal": [0.9], "T4.1": [0.4, 0.6], "T4.2": [0.2]}, ["T4.1", "T4.2"])
    assert s == pytest.approx(0.35)
    out = dr.criterion(38.5, {"N1": np.arange(49.0), "N3c": np.array([40.0])})
    assert out["N1"] == {"K": 49, "p80": pytest.approx(38.4), "above_p80": True, "holds": True,
                         "descriptive": False}  # fmt: skip
    assert out["N3c"] == {"K": 1, "p80": 40.0, "above_p80": False, "holds": None, "descriptive": True}


def test_split_half_noise_and_episode_count():
    rng = np.random.default_rng(0)
    sd_half = 0.04  # each half's paired-difference SD
    a, b = rng.normal(0.1, sd_half, (2, 20000))
    assert dr.split_half_noise_sd(a, b) == pytest.approx(sd_half / np.sqrt(2), rel=0.02)
    with pytest.raises(ValueError):
        dr.split_half_noise_sd(a[:1], b[:3])
    # noise 0.02 from 30 episodes, target 0.25 * 0.04 = 0.01: needs over 120 episodes, capped at 90
    assert dr.episode_count(0.02, 30, null_sd=0.04, delta=0.01) == (90, True)
    # target 0.25 * max(0.01, 0.08) = 0.02: noise 0.02 needs more than 30 episodes, 31
    assert dr.episode_count(0.02, 30, null_sd=0.01, delta=0.08) == (31, False)
    assert dr.episode_count(0.001, 30, null_sd=0.04, delta=0.01) == (30, False)


def test_floor():
    assert dr.beats_goal(np.array([0.5, 0.6, 0.7]), np.array([0.55, 0.5]))
    assert not dr.beats_goal(np.array([0.5]), np.array([0.5, 0.6]))
