"""The T4 registry and its functions (flybrain/interfaces/degradations.py, openloop/conditions.py)."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
import yaml

from flybrain.connectome.sources import sha256_file
from flybrain.interfaces import degradations as dg
from flybrain.interfaces import injection as inj
from flybrain.openloop import cache
from flybrain.openloop import conditions as oc
from sim.randomisation.conditions import CONDITIONS

PERIOD = 0.02


def test_registry_covers_the_t4_table_and_the_renderer():
    ids = {d.id.split("-")[0] for d in dg.REGISTRY.values()}
    assert {"T4.S", *(f"T4.{i}" for i in range(1, 10))} <= ids
    render = {d.id for d in dg.REGISTRY.values() if d.render}
    assert render == set(CONDITIONS) - {"nominal"}
    for d in dg.REGISTRY.values():
        assert d.stages or d.id == "nominal"
        assert d.seen == (d.id.startswith("T4.S") or d.id == "nominal")
        assert set(d.lost) <= set(dg.CAMERAS)
    assert dg.REGISTRY["T4.3"].lost == ("C01", "C03", "C04") and dg.REGISTRY["T4.6"].lost == dg.CAMERAS
    rows = dg.table()
    assert len(rows) == len(dg.REGISTRY) and yaml.safe_dump(rows)


def test_patterns_pair_by_seeds():
    a = dg.frame_loss(np.arange(3000.0), None, dg.rng("T4.S-frames", 0, 103, 10103), PERIOD)
    b = dg.frame_loss(np.arange(3000.0), None, dg.rng("T4.S-frames", 0, 103, 10103), PERIOD)
    c = dg.frame_loss(np.arange(3000.0), None, dg.rng("T4.S-frames", 0, 104, 10104), PERIOD)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_frame_loss_holds_the_last_frame():
    x = np.arange(6000.0)[:, None, None] * np.ones((1, 2, 3))
    y = dg.frame_loss(x, None, np.random.default_rng(0), PERIOD)
    lost = y[:, 0, 0] != x[:, 0, 0]
    assert lost.any() and y.shape == x.shape
    assert (np.diff(y[:, 0, 0]) >= 0).all()  # held values never run ahead
    runs = np.diff(np.flatnonzero(np.diff(np.r_[0, lost.astype(int), 0])))[::2]
    assert runs.max() <= inj.FRAME_LOSS_MAX_S / PERIOD


def test_flicker_gain_on_covered_columns_only():
    x = np.ones((500, 2, 4), dtype=np.float32)
    covered = np.array([[True, True, False, True], [True, False, True, True]])
    y = dg.flicker(x, covered, np.random.default_rng(1), PERIOD)
    assert y.dtype == x.dtype
    assert np.abs(y - 1).max() <= dg.FLICKER_AMPLITUDE + 1e-6
    assert (y[:, covered] == y[:, :1, :1].reshape(-1, 1)).all()  # one gain per frame
    assert (y[:, ~covered] == 1).all() and (y[:, covered] != 1).any()  # the grey fill does not flicker


def test_latency_and_scans():
    cur = np.arange(10.0)[:, None] * np.ones((1, 3))
    y = dg.latency(cur, np.full(3, -1.0), np.random.default_rng(2), PERIOD)
    n = int((y[:, 0] == -1).sum())
    assert 1 <= n <= 4
    np.testing.assert_array_equal(y[n:, 0], cur[: 10 - n, 0])
    scan = np.random.default_rng(3).random((3000, 2, 5)).astype(np.float32)
    assert np.isinf(dg.lidar_off(scan, None, PERIOD)).all()
    held = dg.scan_loss(scan, np.random.default_rng(4), PERIOD)
    assert held.shape == scan.shape and (held != scan).any()


@dataclass(frozen=True)
class _Params:
    dropped: tuple = ()


@dataclass
class _Sampler:
    W: dict
    covered: np.ndarray
    coverage: np.ndarray
    coverage_unmasked: np.ndarray
    assignment: np.ndarray
    params: _Params


def test_all_cameras_lost_sampler_is_grey():
    ones = np.ones((2, 3))
    s = _Sampler({k: sp.csr_matrix(np.eye(6, 9)) for k in dg.CAMERAS}, ones > 0, ones, ones, ones, _Params())
    m = SimpleNamespace(sampler=lambda lost=None: s if lost is None else ("single", lost))
    assert dg.lost_sampler(m, ()) is s
    assert dg.lost_sampler(m, ("C02",)) == ("single", "C02")
    g = dg.lost_sampler(m, dg.CAMERAS)
    assert not g.covered.any() and all(w.nnz == 0 and w.shape == (6, 9) for w in g.W.values())
    assert g.params.dropped == dg.CAMERAS and s.covered.all()


def test_stream_of():
    nominal = {"condition": np.array("nominal")}
    assert oc.stream_of("T4.5", nominal) == "nominal"
    assert oc.stream_of("T4.S-latency", nominal) == "nominal"
    assert oc.stream_of("T4.6", nominal) == "T4.4"
    assert oc.stream_of("T4.2", nominal) == "T4.2"
    assert oc.stream_of("T4.S-frames", nominal) == "T4.S-frames"
    lit = {"condition": np.array("T4.7-dim-warm")}
    assert oc.stream_of("T4.7-dim-warm", lit) == oc.stream_of("nominal", lit) == "T4.7-dim-warm"
    with pytest.raises(ValueError):
        oc.stream_of("T4.1", lit)
    with pytest.raises(ValueError):
        oc.stream_of("T4.8-heldout-textures", nominal)


def test_adapt_without_covered_columns():
    cols = np.full((4, 2, 3), 0.5)
    np.testing.assert_array_equal(cache.adapt(cols, np.zeros((2, 3), bool), PERIOD), cols)


class _Op:
    vpn_ids = np.arange(2)

    def __call__(self, act):
        return act.reshape(*act.shape[:-3], -1)[..., :2]


def test_cache_build_applies_the_degradation(tmp_path):
    ep = tmp_path / "ep"
    ep.mkdir()
    rgb = np.random.default_rng(5).integers(0, 255, (50, 2, 2, 3), dtype=np.uint8)
    for k in cache.CAMERAS:
        np.savez(ep / f"cam_{k}.npz", images=rgb)
    np.savez(ep / "streams.npz", t=np.arange(50) * PERIOD)
    files = {f.name: sha256_file(f) for f in ep.iterdir()}
    (ep / "manifest.yaml").write_text(yaml.safe_dump({"files": files}))
    sampler = SimpleNamespace(
        cam_ids=cache.CAMERAS, covered=np.ones((2, 3), bool), sha256=lambda: "w",
        sample=lambda f: np.repeat(f.mean(axis=(2, 3))[:, :2, None], 3, axis=2),
    )  # fmt: skip
    m = SimpleNamespace(map_id="map", hashes=lambda: {"h": 1}, sampler=lambda lost=None: sampler)
    fe = SimpleNamespace(
        provenance=lambda: {}, cell_types=("T4a",),
        run=lambda c: SimpleNamespace(data=np.asarray(c)[:, :, None, :]),
    )  # fmt: skip
    op = _Op()
    seen = []

    def degrade(c):
        seen.append(c.shape)
        return np.zeros_like(c) + 0.25

    git = {"git_sha": "x", "git_dirty": True}
    d = cache.build(ep, m, fe, op, "T4.x", None, tmp_path / "c", git, degrade=({"id": "T4.x"}, degrade))
    arrays, doc = cache.read(d)
    assert seen == [(50, 2, 3)] and doc["sources"]["degradation"] == {"id": "T4.x"}
    np.testing.assert_allclose(arrays["columns"].astype(float), 0.5, atol=1e-3)  # adapted to grey


def test_one_camera_left_takes_every_column():
    from flybrain.frontend.eye_sampler.sampler import assignment

    dirs = np.eye(3)
    np.testing.assert_array_equal(assignment(dirs, np.array([[-1.0, 0.0, 0.0]])), np.ones((3, 1)))
