"""DN-pool feature filter and standardisation (docs/05 6.1, 6.4; docs/06 section 5 robot time)."""

import numpy as np
import pytest

from flybrain.readout import features as ft


def test_steady_rate_is_spikes_per_model_second():
    dt = 0.001
    spikes = np.zeros((2000, 1))
    spikes[::10] = 1.0  # 100 Hz in model time
    r = ft.filter_rates(spikes, dt, s=1)
    assert r[1000:].mean() == pytest.approx(100.0, rel=0.02)


def test_first_step_follows_the_update_rule():
    r = ft.filter_rates(np.array([[1.0], [0.0]]), 0.001, s=3)
    assert r[0, 0] == pytest.approx(3 / 0.05)
    assert r[1, 0] == pytest.approx(3 / 0.05 * np.exp(-3 * 0.001 / 0.05))


@pytest.mark.parametrize("s", [1, 3, 10])
def test_decay_is_fixed_in_robot_time(s):
    # one model step is s ms of robot time; after 50 ms of robot time the trace is 1/e of its peak
    dt = 0.001
    steps = 200 // s
    spikes = np.zeros((steps, 1))
    spikes[0] = 1.0
    r = ft.filter_rates(spikes, dt, s)[:, 0]
    k = round(50 / s)
    assert r[k] / r[0] == pytest.approx(np.exp(-k * s / 50))
    assert r[0] * 0.05 / s == pytest.approx(1.0)


def test_standardiser_floors_the_scale_at_1_hz():
    x = np.column_stack([np.full(10, 5.0), np.arange(10.0) * 10])
    mu, sd = ft.standardiser(x)
    assert mu[0] == 5.0 and sd[0] == 1.0
    assert sd[1] == pytest.approx(np.std(np.arange(10.0) * 10))


def test_lag_pairs_stay_within_blocks():
    x = np.arange(10.0)[:, None]
    y = np.arange(10.0)[:, None] + 100
    blocks = np.repeat([0, 1], 5)
    xs, ys, bs = ft.lag_pairs(x, y, blocks, 2)
    assert xs[:, 0].tolist() == [2, 3, 4, 7, 8, 9]
    assert ys[:, 0].tolist() == [100, 101, 102, 105, 106, 107]
    assert bs.tolist() == [0, 0, 0, 1, 1, 1]
