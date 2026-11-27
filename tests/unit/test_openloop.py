"""Open-loop replay: luminance, adaptation, the per-frame DN filter, held currents, cache files, the state
collection on a small core, scene blocks and paired renders (flybrain/openloop), stored teacher labels."""

from __future__ import annotations

import os

import numpy as np
import pytest
import scipy.sparse as sp
import torch
import yaml

from flybrain.core.operating_point import driven_engine
from flybrain.core.torch_csr import SyncFreeCSREngine
from flybrain.openloop import blocks, cache, states
from flybrain.readout.features import filter_rates
from flybrain.teacher import run_labels
from flybrain.teacher.labels import PARAMS


def test_luminance_endpoints_and_weights():
    rgb = np.array([[0, 0, 0], [255, 255, 255], [255, 0, 0], [0, 255, 0], [0, 0, 255]], np.uint8)
    y = cache.luminance(rgb)
    assert y[0] == 0 and y[1] == pytest.approx(1.0, abs=1e-6)
    assert y[2:] == pytest.approx(cache.REC709, abs=1e-6)
    assert cache.luminance(np.array([128, 128, 128], np.uint8)) == pytest.approx(0.2158, abs=1e-3)


def test_adapt_scales_covered_columns_to_grey():
    cols = np.full((200, 2, 5), 0.2)
    cols[:, :, 4] = 0.5
    covered = np.array([[True] * 4 + [False]] * 2)
    out = cache.adapt(cols, covered, 0.02)
    assert out[:, covered] == pytest.approx(0.5)
    assert (out[:, ~covered] == 0.5).all()
    cols[100:, covered] = 0.4  # a step: the low-pass follows with tau_ad
    out = cache.adapt(cols, covered, 0.02)
    assert out[100, 0, 0] > 0.9 and out[-1, 0, 0] < out[100, 0, 0]


def test_frame_filter_equals_filter_rates():
    rng = np.random.default_rng(0)
    spf, n_frames, n, s, dt = 20, 7, 4, 3.0, 1.0
    spikes = rng.random((spf * n_frames, 2, n)) < 0.05
    r = np.zeros((2, n))
    for f in range(n_frames):
        st, tr, ne = np.nonzero(spikes[f * spf : (f + 1) * spf])
        r = states.filter_frame(r, tr, ne, st + f * spf, (f + 1) * spf, spf, dt, s)
        for b in range(2):
            ref = filter_rates(spikes[:, b], dt / 1000, s)[(f + 1) * spf - 1]
            assert r[b] == pytest.approx(ref)


def test_held_shifts_one_frame():
    cur = np.arange(6.0).reshape(3, 2)
    h = states.held(cur, np.array([-1.0, -2.0]))
    assert h.tolist() == [[-1, -2], [0, 1], [2, 3]]


def test_write_read_round_trip_and_tamper(tmp_path):
    arrays = {"currents": np.arange(12, dtype=np.float16).reshape(3, 4)}
    d = cache.write(tmp_path / "nominal", arrays, {"sources": {"x": 1}})
    got, doc = cache.read(d)
    assert (got["currents"] == arrays["currents"]).all() and doc["sources"] == {"x": 1}
    np.save(d / "currents.npy", arrays["currents"] + 1)
    with pytest.raises(ValueError, match="SHA-256"):
        cache.read(d)


def _engine(w, batch, n_steps, **kw):
    eng = driven_engine(w, 0.275, "poisson", 20.0, np.ones(w.shape[0], bool), dt_ms=1.0, n_steps=n_steps,
                        seed=0, batch=batch, **kw)  # fmt: skip
    eng.v[1:] = eng.v[0]
    return eng


def _small():
    """A 60-neuron core and two frames-by-VPN current streams (12 frames, 10 VPNs)."""
    rng = np.random.default_rng(1)
    w = sp.random(60, 60, density=0.1, random_state=2, format="csr")
    w.data = np.round(rng.normal(0, 5, w.nnz))
    return w, np.stack([rng.normal(0, 50, (12, 10)), rng.normal(0, 50, (12, 10))])


def test_conditions_share_state_and_events():
    w, (cur, _) = _small()
    vpn, dn = np.arange(10), np.arange(20)  # DN pool overlapping the inputs, so currents show
    same = np.stack([cur, cur])
    f, c = states.run_frames(_engine(w, 2, 10 + 12 * 20), same, vpn, dn, 0.1, 10)
    assert f.shape == (2, 12, 20) and (f[0] == f[1]).all() and (c[0] == c[1]).all() and c.sum() > 0
    other = np.stack([cur, -cur])
    f2, _ = states.run_frames(_engine(w, 2, 10 + 12 * 20), other, vpn, dn, 0.1, 10)
    assert (f2[0] == f[0]).all() and not (f2[1] == f[1]).all()


@pytest.mark.parametrize("kick_frac", [None, 0.5])
def test_chunked_step_equals_per_step_drive(kick_frac):
    """The sync-free engine (one chunk per frame, current in g_drive) matches the per-step path spike for
    spike in float64 (eager on the CPU; the GPU adds graph capture and compilation), with Shiu's kicks and
    with sub-threshold ones (PI decision 58)."""
    w, cur = _small()
    vpn, dn = np.arange(10), np.arange(20)
    kw = {"dtype": torch.float64, "kick_frac": kick_frac}
    ref = states.run_frames(_engine(w, 2, 20 + 12 * 20, **kw), cur, vpn, dn, 0.1, 20)
    sync = {"cls": SyncFreeCSREngine, "chunk_steps": 20, "max_spikes": 128, "max_edges": 4096, **kw}
    got = states.run_frames(_engine(w, 2, 20 + 12 * 20, **sync), cur, vpn, dn, 0.1, 20)
    assert ref[1].sum() > 0 and (ref[1] == got[1]).all() and np.allclose(ref[0], got[0])


@pytest.mark.gpu
@pytest.mark.skipif(
    not (os.environ.get("CUDA_VISIBLE_DEVICES") and torch.cuda.is_available()),
    reason="CUDA only, with the GPU named (scripts/polite_run.sh -g 0)",
)
def test_gpu_step_keeps_rates():
    w, cur = _small()
    vpn, dn = np.arange(10), np.arange(20)
    _, c = states.run_frames(_engine(w, 2, 20 + 12 * 20), cur, vpn, dn, 0.1, 20)
    _, g = states.run_frames(_engine(w, 2, 20 + 12 * 20, **states.gpu_step(2, 1.0)), cur, vpn, dn, 0.1, 20)
    assert abs(g.sum() / c.sum() - 1) < 0.1


def test_partner_by_seeds_and_pose():
    pose = np.zeros((5, 3))
    nominal = [{"room_seed": 100 + i, "people_seed": 10100 + i, "odom_pose": pose + i} for i in range(3)]
    z = {"room_seed": np.int64(101), "people_seed": np.int64(10101), "odom_pose": pose + 1 + 4e-5}
    assert blocks.partner(z, nominal) == 1
    with pytest.raises(ValueError, match="pose differs"):
        blocks.partner(z | {"odom_pose": pose + 1.01}, nominal)
    with pytest.raises(ValueError, match="match 0"):
        blocks.partner(z | {"people_seed": 7}, nominal)


def test_open_loop_keys_t1_episodes_by_episode_seed(tmp_path):
    """T1 episodes (streams as sim/tasks/t1_batch.py writes them: episode_seed, no room or people seed) pair
    by episode_seed, key the T4 table by it and seed the degradation patterns with it; a loop-room episode
    keeps its two seeds and its patterns (the generator of before the re-key), and never pairs with a T1
    one. Synthetic T1 manifests, no Isaac."""
    import zlib

    from flybrain.interfaces import degradations as dg
    from flybrain.openloop import conditions as oc
    from flybrain.openloop import t4_run
    from sim.scenes import t1

    batch = tmp_path / "20261101T000000Z"
    pose = np.cumsum(np.full((6, 3), 0.01), 0)
    dirs = []
    for e, name in ((0, "e00"), (1, "e01"), (1, "e01-ego-of-e01")):
        v = t1.draw(e, t1.seed("train", e), "nominal")
        d = batch / f"{batch.name}-{name}"
        d.mkdir(parents=True)
        np.savez(d / "streams.npz", t=np.arange(6) * 0.02, scan=np.zeros((6, 2, 4), np.float32),
                 odom_pose=pose + e, condition=np.array("nominal"), env_id=np.int64(v.env_id),
                 episode_seed=np.int64(v.seed))  # fmt: skip
        dirs.append(d)
    zs = [oc.streams(d) for d in dirs]
    assert all("room_seed" not in z for z in zs) and blocks.seeds(zs[1]) == (t1.seed("train", 1),)
    assert [blocks.partner(z, zs[:2]) for z in zs] == [0, 1, 1]
    assert t4_run.key(dirs[2], zs[2]) == (t1.seed("train", 1), True) != t4_run.key(dirs[1], zs[1])
    a, b = (oc.episode_rng("T4.S-frames", 0, z).random(4) for z in zs[1:])
    np.testing.assert_array_equal(a, b)  # a re-render is degraded the same way
    np.testing.assert_array_equal(a, dg.rng("T4.S-frames", 0, t1.seed("train", 1)).random(4))
    assert not np.array_equal(a, oc.episode_rng("T4.S-frames", 0, zs[0]).random(4))
    loop = {"room_seed": np.int64(101), "people_seed": np.int64(10101), "odom_pose": pose}
    old = np.random.default_rng([0, 101, 10101, zlib.crc32(b"T4.S-frames")]).random(4)
    np.testing.assert_array_equal(oc.episode_rng("T4.S-frames", 0, loop).random(4), old)
    with pytest.raises(ValueError, match="match 0"):
        blocks.partner(loop, zs[:2])


def test_blocks_per_episode():
    assert blocks.episode_blocks([2, 3]).tolist() == [0, 0, 1, 1, 1]


def test_labels_stored_once(tmp_path, monkeypatch):
    ep = tmp_path / "ep"
    ep.mkdir()
    np.savez(ep / "streams.npz", t=np.arange(3.0))
    monkeypatch.setattr(run_labels, "OUT", tmp_path / "labels")
    made = []

    def fake_write(episode, root, seed):
        d = root / f"d{seed}"
        d.mkdir(parents=True)
        np.savez(d / "labels.npz", e=np.zeros(3))
        doc = {
            "episode": episode.name,
            "streams_sha256": run_labels.sha256_file(episode / "streams.npz"),
            "seed": seed,
            "teacher": PARAMS,
            "files": {"labels.npz": run_labels.sha256_file(d / "labels.npz")},
        }
        (d / "manifest.yaml").write_text(yaml.safe_dump(doc))
        made.append(seed)
        return d

    monkeypatch.setattr(run_labels, "write", fake_write)
    d0 = run_labels.stored(ep, 0)
    assert run_labels.stored(ep, 0) == d0 and run_labels.stored(ep, 1) != d0 and made == [0, 1]
    assert (run_labels.read(d0)["e"] == 0).all()
    np.savez(d0 / "labels.npz", e=np.ones(3))
    with pytest.raises(ValueError, match="SHA-256"):
        run_labels.read(d0)
