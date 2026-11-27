"""Reference substrates on synthetic tasks with known answers (baselines/, docs/04 section 1.6)."""

import zlib
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp

from baselines import common, esn, ngrc
from baselines import dinov2_features as dino
from baselines.dinov2_features import vit


def _blocks(n_blocks, length):
    return np.repeat(np.arange(n_blocks), length)


def _delayed(u, blocks, lag):
    out = np.zeros_like(u)
    for ix in common.block_order(blocks):
        out[ix[lag:]] = u[ix[:-lag]]
    return out


def test_esn_recalls_recent_inputs():
    rng = np.random.default_rng(1)
    blocks = _blocks(40, 100)
    u = rng.uniform(-1, 1, (len(blocks), 1))
    y = np.hstack([_delayed(u, blocks, 1), _delayed(u, blocks, 2)])
    model = SimpleNamespace(fit=lambda x, y, b: esn.fit(x, y, b, n_units=100), predict=esn.predict)
    res = common.nested_cv(model, u, y, blocks)
    assert res["r2"].min() > 0.9
    assert all(f["config"] in esn.GRID for f in res["fits"])


def test_esn_states_restart_per_block_and_ignore_block_order():
    w, _ = esn.weights(3, 20)
    d = np.random.default_rng(0).normal(size=(30, 20))
    blocks = np.repeat([2, 0, 1], 10)
    s = esn.states(d, blocks, w, 0.5, 0.9)
    np.testing.assert_allclose(s[10:20], esn.states(d[10:20], blocks[10:20], w, 0.5, 0.9))
    assert abs(np.abs(np.linalg.eigvals(w)).max() - 1) < 1e-9


def test_ngrc_fits_quadratic_maps_with_a_delay():
    rng = np.random.default_rng(2)
    blocks = _blocks(20, 200)
    x = rng.normal(size=(len(blocks), 5))
    x0_prev = x[:, 0].copy()
    for ix in common.block_order(blocks):
        x0_prev[ix[1:]] = x[ix[:-1], 0]
    y = np.column_stack([x[:, 0] * x[:, 1] - 0.5 * x[:, 2] ** 2 + x[:, 3], x[:, 0] * x0_prev])
    res = common.nested_cv(ngrc, x, y, blocks)
    assert res["r2"].min() > 0.99
    assert all(f["config"] == (2, 1) for f in res["fits"])


def test_ngrc_stays_bounded_on_a_block_with_other_trailing_variance():
    rng = np.random.default_rng(5)
    blocks = _blocks(10, 120)
    latent = rng.normal(size=(len(blocks), 3))
    x = latent @ rng.normal(size=(3, 12)) + 0.01 * rng.normal(size=(len(blocks), 12))
    y = latent[:, :1] + latent[:, 1:2] ** 2
    odd = blocks == 3
    x[odd] += rng.normal(size=(odd.sum(), 12))  # trailing directions 100 training SDs wide
    res = common.nested_cv(ngrc, x, y, blocks)
    assert np.abs(res["pred"][odd]).max() < 100 * np.abs(y).max()
    assert res["r2"].min() > 0.5


def test_ngrc_feature_count():
    z = np.zeros((10, 4))
    assert ngrc.nvar(z, np.zeros(10), 2, 3).shape == (10, 8 + 8 * 9 // 2)


def test_projection_is_one_seeded_gaussian_matrix():
    d, n = dino.CHUNK + 100, 3
    z = np.random.default_rng(3).normal(size=(2, d))
    m = np.random.default_rng([0, zlib.crc32(b"DINOv2")]).standard_normal((d, n)) / np.sqrt(d)
    np.testing.assert_allclose(dino.project(z, n), z @ m)


def test_dinov2_readout_recovers_a_planted_linear_map():
    rng = np.random.default_rng(4)
    blocks = _blocks(20, 50)
    x = rng.normal(size=(len(blocks), 30))
    y = x @ rng.normal(size=(30, 2))
    assert common.nested_cv(dino, x, y, blocks)["I"] > 0.999


def test_loader_rejects_a_file_with_another_hash(tmp_path):
    p = tmp_path / "fake.pth"
    p.write_bytes(b"not the checkpoint")
    with pytest.raises(ValueError, match="pinned"):
        vit.load(p)


@pytest.mark.skipif(not (vit.DATA / vit.CHECKPOINT).exists(), reason="checkpoint not fetched")
def test_pinned_backbone_runs_on_one_frame_and_samples_columns():
    model = vit.load()
    frame = np.random.default_rng(5).uniform(0, 1, (1, 1, 3, 150, 240))
    pix = dino.pixel_features(model, frame[:, 0])
    assert pix.shape == (1, vit.DIM, 150, 240) and np.isfinite(pix).all()
    # one camera; column 0 averages every pixel, column 1 is uncovered
    w = sp.csr_matrix(np.vstack([np.full(150 * 240, 1 / (150 * 240)), np.zeros(150 * 240)]))
    sampler = SimpleNamespace(
        W={"C": w}, cam_ids=("C",), covered=np.array([[True, False]]), n_eyes=1, n_columns=2
    )
    cols = dino.column_features(model, sampler, frame)
    np.testing.assert_allclose(cols[0, 0], pix[0].mean((1, 2)), rtol=1e-4, atol=1e-5)
    assert (cols[0, 1] == 0).all()
