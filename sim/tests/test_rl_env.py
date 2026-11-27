"""Simulator-free parts of sim/tasks/rl_env.py: rooms, reward, delay, the hold, the batched front end."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sim.tasks import controller as ctl  # noqa: E402
from sim.tasks import rl_env  # noqa: E402
from sim.tasks.commands import CONTROL_PERIOD_S, PHYSICS_DT_S, CommandDelay  # noqa: E402
from sim.tests.test_closed_loop import sampler  # noqa: E402

BATCH = ctl.REPO / "data" / "derived" / "twin_batches" / "20261009T083448Z"
W = {"progress": 10.0, "clearance": 0.1, "clearance_margin_m": 0.3, "protective": 0.01, "contact": 10.0,
     "smoothness": 1.0}  # fmt: skip


def test_reward_terms():
    t = rl_env.reward(W, np.array([0.01, 0.0]), np.array([0.15, 1.0]), np.array([True, False]),
                      np.array([False, True]), np.array([[0.1, 0.2], [0.0, 0.0]]))  # fmt: skip
    np.testing.assert_allclose(t["progress"], [0.1, 0.0])
    np.testing.assert_allclose(t["clearance"], [-0.05, 0.0])
    np.testing.assert_allclose(t["protective"], [-0.01, 0.0])
    np.testing.assert_allclose(t["contact"], [0.0, -10.0])
    np.testing.assert_allclose(t["smoothness"], [-0.05, 0.0])


def test_privileged_state():
    p = rl_env.privileged(np.ones((2, 2)), [0.2, 9.0], [5.0, 0.1], [0.5, 0.1], [0.2, 0.3], np.zeros((2, 3)))
    assert p.shape == (2, rl_env.N_PRIV) and p.dtype == np.float32
    np.testing.assert_allclose(p[:, 2:4], [[0.2, rl_env.CLEAR_CAP_M], [rl_env.CLEAR_CAP_M, 0.1]], rtol=1e-6)


def test_delay_equals_the_command_delay_hook():
    cmds = np.random.default_rng(0).normal(size=(10, 3))
    d, hook = rl_env.Delay(1, 1), CommandDelay(0.02)
    for k, c in enumerate(cmds):
        got = d(c[None])[0]
        hook.send(k * CONTROL_PERIOD_S, c)
        for i in range(round(CONTROL_PERIOD_S / PHYSICS_DT_S)):
            want = hook.arrived(k * CONTROL_PERIOD_S + i * PHYSICS_DT_S)
            np.testing.assert_array_equal(got, np.zeros(3) if want is None else want)
    d.reset(0)
    np.testing.assert_array_equal(d(cmds[:1]), np.zeros((1, 3)))


def test_hold_returns_the_previous_rows_and_resets_to_zero():
    h = rl_env.Hold(2, 3)
    rows = np.arange(18.0).reshape(3, 2, 3)
    np.testing.assert_array_equal(h(rows[0]), np.zeros((2, 3)))
    np.testing.assert_array_equal(h(rows[1]), rows[0])
    h.reset(np.array([1]), np.full((1, 3), -1.0))
    got = h(rows[2])
    np.testing.assert_array_equal(got[0], rows[1][0])
    np.testing.assert_array_equal(got[1], [-1.0, -1.0, -1.0])


def test_lookup_luminance_matches_the_controller():
    rgb = torch.as_tensor(np.random.default_rng(4).integers(0, 256, (2, 4, 6, 8, 3), dtype=np.uint8))
    torch.testing.assert_close(rl_env.luminance(rgb), ctl.luminance(rgb), rtol=1e-6, atol=1e-7)


def test_batched_sampler_matches_the_controller_sampler():
    s = ctl.Sampler(sampler(), "cpu")
    lum = torch.rand(3, 4, 6, 8)
    got = rl_env.sample(s, lum)
    for e in range(3):
        torch.testing.assert_close(got[e], s(lum[e]))


@pytest.mark.skipif(not BATCH.is_dir(), reason="twin batch not present")
def test_rooms_are_the_batch_rooms():
    rooms, seconds = rl_env.rooms(BATCH, 2)
    assert seconds == 30.0 and [v.env_id for v in rooms] == [0, 1]
    assert len(rl_env.route_of(rooms[0], seconds)) > 100


@pytest.mark.skipif(
    not ctl.REPO.joinpath("data/derived/input_map/68d9cf1e77830221").is_dir(), reason="no map"
)
def test_batched_eyes_match_the_closed_loop_front_end():
    pytest.importorskip("flyvis")
    from baselines.common import observation
    from flybrain.frontend.flyvis_wrapper.model import FlyvisFrontEnd
    from flybrain.interfaces import input_map as im

    m, fe = im.load(ctl.REPO / "data/derived/input_map/68d9cf1e77830221"), FlyvisFrontEnd.load()
    eyes, one = rl_env.Eyes(m, fe, 2, "cpu", "vpn", "standard"), ctl.FrontEnd(m, fe, None, "cpu")
    lum = rl_env.Eyes(m, fe, 2, "cpu", "lum", "matched")
    h, w = one.chain.sampler.image_shape
    rgb = torch.as_tensor(np.random.default_rng(3).integers(0, 256, (3, 2, 4, h, w, 3), dtype=np.uint8))
    got = np.stack([eyes(x) for x in rgb]) + eyes.grey
    got_lum = np.stack([lum(x) for x in rgb]) + lum.grey
    for e in range(2):
        one.reset()
        for k in range(3):
            cols = one.adapt(one.sampler(ctl.luminance(rgb[k, e])).numpy().astype(np.float64))
            np.testing.assert_allclose(got[k, e], one.currents(one.flyvis(cols)), rtol=1e-4, atol=1e-4)
            want = np.concatenate([cols[i] @ lum.sec[i] for i in range(2)])
            np.testing.assert_allclose(got_lum[k, e], want, rtol=1e-4, atol=1e-5)
    eyes.reset(1)
    np.testing.assert_array_equal(eyes.state.nodes.activity[2:4], eyes.grey_nodes)

    # the hold: the actor row at step k carries the frame of step k - 1, as the core's input (zero at k = 0)
    hold, f_c, twist = rl_env.Hold(2, eyes.n_sensor + 6), np.ones((2, 3)), np.zeros((2, 3))
    rows = [hold(observation(got[k] - eyes.grey, f_c, twist)) for k in range(3)]
    np.testing.assert_array_equal(rows[0], 0.0)
    for k in (1, 2):
        np.testing.assert_allclose(rows[k][:, : eyes.n_sensor], got[k - 1] - eyes.grey, rtol=1e-6)


def test_t1_people_are_read_from_their_crowds():
    """PI decision 44: TwinEnv writes a T1 room's people where its crowd (closed_loop_batch.crowds) stands,
    whatever the clock; slots past the room's people stay NaN and 20 m below the floor; without crowds (a
    loop room) the people stand at their scripted poses at t."""
    from types import SimpleNamespace

    from sim.scenes import people as pp
    from sim.scenes import t1
    from sim.tasks import closed_loop_batch as clb

    class Ped:
        def write_root_pose_to_sim_index(self, root_pose):
            self.rows = root_pose

    v = t1.draw(1, t1.seed("train", 1), "nominal")
    env = object.__new__(rl_env.TwinEnv)
    env.v, env.n, env.crowds = [v], 1, clb.crowds([v])
    env.b = SimpleNamespace(peds=[Ped() for _ in range(t1.PEOPLE_SLOTS)], origins_np=np.zeros((1, 3)))
    env._cuda = lambda x, dtype=None: x
    for _ in range(30):  # the robot parked at the start
        env.crowds[0].step(np.array(v.start))
    xyh, n = env._people(np.array([100.0])), len(v.people)  # a T1 room's people ignore the clock t
    np.testing.assert_array_equal(xyh[0, :n], env.crowds[0].pose)
    assert np.isnan(xyh[0, n:]).all() and env.b.peds[n].rows[0, 2] == -20.0
    np.testing.assert_array_equal(env.b.peds[0].rows[0, :2], env.crowds[0].pose[0, :2])
    env.crowds = None  # a loop room's: on their scripted paths at t
    script = [pp.pose(p, 100.0) for p in v.people]
    np.testing.assert_array_equal(env._people(np.array([100.0]))[0, :n], script)
