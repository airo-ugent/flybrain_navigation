"""IL-GRU (baselines/il_gru) and the shared GRU pieces (baselines/common): sizes, sectors, the observation,
the hold rule, a known-answer fit and loop parity."""

import numpy as np
import torch

from baselines import common as c
from baselines import il_gru as g
from baselines.common import N_DN
from flybrain.readout.ridge import r2


def test_matched_size_is_nearest_to_the_readout():
    n_in = c.gru_inputs(8726, "matched")
    h = c.gru_hidden(n_in, "matched")
    count = sum(p.numel() for p in g.Net(n_in, h).parameters() if p.requires_grad)
    assert n_in == 70 and h == 11 and count == c.gru_params(n_in, h) == 2763
    err = [abs(c.gru_params(n_in, k) - 2 * (N_DN + 1)) for k in (h - 1, h, h + 1)]
    assert err[1] < min(err[0], err[2])
    assert c.gru_hidden(n_in, "matched", log_sd=True) == 11 and c.gru_params(n_in, 11, True) == 2765
    assert c.gru_inputs(1442, "standard") == 1448 and c.gru_inputs(40, "matched") == 46
    big = c.gru_params(1448, c.gru_hidden(1448, "standard"))
    assert abs(big / 1e6 - 1) < 0.01


def test_sensor_and_observation():
    rng = np.random.default_rng(1)
    s = c.sectors(rng.uniform(-180, 180, (2, 721)), np.ones((2, 721), bool))
    frame = {"columns": rng.random((5, 2, 721)), "activity": rng.normal(size=(5, 2, 3, 721)),
             "currents": rng.random((5, 40))}  # fmt: skip
    lum = c.sensor("lum", "matched", frame, s)
    want = np.concatenate([frame["columns"][:, e] @ s[e] for e in range(2)], -1)
    np.testing.assert_allclose(lum, want, rtol=1e-5)
    assert c.sensor("lum", "standard", frame, s).shape == (5, 1442)
    assert c.sensor("fv", "matched", frame, s).shape == (5, 2 * 3 * c.PER_EYE)
    np.testing.assert_allclose(c.sensor("vpn", "standard", frame, s), frame["currents"], rtol=1e-6)
    obs = c.observation(lum, np.ones((5, 3)), np.full((5, 3), 2.0))
    assert (
        obs.shape == (5, c.N_SECTORS + c.N_GOAL) and (obs[:, -6:-3] == 1).all() and (obs[:, -3:] == 2).all()
    )


def test_sectors_split_valid_columns_evenly_and_pool_rectified_means():
    rng = np.random.default_rng(0)
    az, valid = rng.uniform(-180, 180, (2, 721)), rng.random((2, 721)) > 0.1
    s = c.sectors(az, valid)
    assert np.allclose(s.sum(1), 1.0)
    counts = (s > 0).sum(1)
    assert (np.ptp(counts, axis=1) <= 1).all() and not s[~valid].any()
    left, right = az[0][(s[0, :, 0] > 0)], az[0][(s[0, :, 1] > 0)]
    assert left.max() <= right.min()  # azimuth order
    act = np.full((3, 2, 4, 721), 2.0)
    act[:, :, 1] = -1.0  # rectified to 0
    act[:, :, 2] = np.nan  # a type the member lacks
    p = c.pool(act, s).reshape(3, 2, 4, c.PER_EYE)
    assert np.allclose(p[:, :, 0], 2.0) and np.allclose(p[:, :, 1:3], 0.0)


def test_held_input_is_the_previous_frame_within_each_block():
    z = np.arange(10.0)[:, None]
    blocks = np.repeat([0, 1], 5)
    a, b = g.held(z, blocks)
    assert a[:, 0].tolist() == [0, 0, 1, 2, 3] and b[:, 0].tolist() == [0, 5, 6, 7, 8]


def _task(n_blocks=12, n=120, d=12):
    """Observation rows (sensor and N_GOAL columns) and a target read from the previous row."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal((n_blocks * n, d)).astype(np.float32)
    blocks = np.repeat(np.arange(n_blocks), n)
    prev = np.concatenate([np.vstack([np.zeros((1, d)), x[blocks == k][:-1]]) for k in range(n_blocks)])
    return x, np.column_stack([prev[:, 0] - prev[:, 1], 0.5 * prev[:, 2]]), blocks


def test_fit_learns_a_one_frame_delayed_map_and_tunes_on_the_grid(monkeypatch):
    monkeypatch.setattr(g, "GRID", ((1e-2, 0.0, 30), (3e-2, 0.0, 30), (3e-2, 0.0, 300)))
    monkeypatch.setattr(g, "gru_size", lambda n_sensor, size: (n_sensor + c.N_GOAL, 16, None))
    x, y, blocks = _task()
    m = g.fit(x[blocks < 10], y[blocks < 10], blocks[blocks < 10], matched=False, tag="t")
    assert m["config"] == (3e-2, 0.0, 300)
    assert r2(y[blocks >= 10], g.predict(m, x[blocks >= 10], blocks[blocks >= 10])).min() > 0.9


def test_stepper_in_the_loop_equals_the_batch_prediction_and_survives_save(tmp_path):
    x, y, blocks = _task(n_blocks=3, n=50, d=200)
    m = g.fit(x, y, blocks, matched=True, tag="t", config=(1e-2, 0.0, 20))
    assert m["P"].shape == (c.N_SECTORS, 194) and m["n_in"] == 70 and g.trainable(m) == 2763
    m = g.load(g.save(m, tmp_path / "p.npz"))
    want = g.predict(m, x[blocks == 1], blocks[blocks == 1])
    st = g.Stepper(m)
    got = [st.step(None)] + [st.step(xk) for xk in x[blocks == 1][:-1]]
    np.testing.assert_allclose(np.array(got), want, atol=1e-5)
    torch.testing.assert_close(torch.as_tensor(m["P"]), torch.as_tensor(c.projection(194, g.SEED, "t")))
    assert (m["kind"], m["size"]) == ("t", "matched")
