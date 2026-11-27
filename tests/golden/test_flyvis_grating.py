"""flyvis wrapper golden: T4/T5 direction selectivity on lattice gratings (docs/04 E1 D1 (a)).

The fast tests check the lattice and the stimulus hygiene without flyvis. The golden test runs the
pinned member (flow/0000/000, native step) on 8 directions x 3 speeds and compares the central-column
T4/T5 traces and DSI values with tests/golden/goldens/flyvis/grating_t4t5.npz: on the CPU (the pinned
form, the golden's), and on CUDA when a device is visible (skipped otherwise). Regenerate (CPU only) with
FLYBRAIN_REGENERATE_GOLDENS=1 in a reviewed pull request.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from flybrain.frontend.flyvis_wrapper import pin
from flybrain.frontend.flyvis_wrapper.lattice import LATTICE
from flybrain.frontend.flyvis_wrapper.selectivity import (
    KNOWN_PREFERRED_DEG,
    T4_T5,
    angular_distance_deg,
    dsi,
    peak_responses,
)
from flybrain.frontend.flyvis_wrapper.stimuli import GREY, grating_set, looming_disc, sine_grating

GOLDEN = Path(__file__).parent / "goldens" / "flyvis" / "grating_t4t5.npz"
DIRECTIONS = tuple(range(0, 360, 45))
SPEEDS = (15.0, 30.0, 60.0)
GRATING = {"period_deg": 30.0, "contrast": 1.0, "duration_s": 2.0, "pre_s": 0.5}
SAMPLE_FRAMES = (0, 25, 50)  # offsets after onset of the stored stimulus frames


# -- lattice and stimuli (no flyvis) ------------------------------------------------------------------


def test_lattice_has_721_unit_spaced_columns():
    assert LATTICE.n_columns == pin.N_COLUMNS == 721
    xy = LATTICE.xy
    d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    np.fill_diagonal(d, np.inf)
    assert np.allclose(d.min(axis=1), 1.0)
    c = LATTICE.central_index
    assert LATTICE.u[c] == 0 and LATTICE.v[c] == 0 and np.allclose(xy[c], 0)
    assert LATTICE.radius.max() == pin.EXTENT


def test_grating_hygiene():
    s = sine_grating(45.0, 30.0, **GRATING)
    outside = np.hypot(*LATTICE.xy.T) * pin.INTER_COLUMN_DEG > s.params["aperture_deg"]
    assert outside.sum() > 0
    assert np.all(s.frames[:, outside] == GREY)  # fixed grey surround
    assert np.all(s.frames[: s.onset_frame] == GREY)  # grey lead-in
    assert s.frames.shape == (s.onset_frame + s.params["n_stim_frames"], 721)
    # zero-mean around grey: inside-aperture luminance stays at grey to within sampling error
    inside = ~outside
    mean_lum = s.frames[s.onset_frame :, inside].mean(axis=1)
    assert np.all(np.abs(mean_lum - GREY) < 0.03)
    # frame locking: the phase advances by a fixed step; frame k+P equals frame k for P frames per cycle
    assert s.params["phase_step_rad_per_frame"] == pytest.approx(2 * np.pi * 1.0 * pin.NATIVE_DT_S)
    period_frames = round(1 / (s.params["temporal_frequency_hz"] * s.dt))
    k = s.onset_frame
    np.testing.assert_allclose(s.frames[k], s.frames[k + period_frames], atol=1e-5)


def test_grating_refuses_aliasing():
    with pytest.raises(ValueError):
        sine_grating(0.0, 30.0, period_deg=8.0)
    with pytest.raises(ValueError):
        sine_grating(0.0, 30.0 * 30, period_deg=30.0)


def test_looming_disc_and_controls():
    loom = looming_disc("loom")
    rec = looming_disc("recede")
    dim = looming_disc("dim")
    n_exp = loom.params["n_expand_frames"]
    sizes = np.array([s for s in loom.params["size_deg"] if s is not None])
    assert np.all(np.diff(sizes[:n_exp]) >= 0) and sizes[-1] == pytest.approx(loom.params["max_deg"])
    on = loom.onset_frame
    assert np.all(loom.frames[:on] == GREY)
    np.testing.assert_array_equal(rec.frames[on:], loom.frames[on:][::-1])
    # dimming control matches the loom's summed luminance in every frame
    np.testing.assert_allclose(dim.frames.sum(axis=1), loom.frames.sum(axis=1), rtol=0, atol=1e-2)
    outside = np.hypot(*LATTICE.xy.T) * pin.INTER_COLUMN_DEG > loom.params["aperture_deg"]
    assert np.all(loom.frames[:, outside] == GREY) and np.all(dim.frames[:, outside] == GREY)


# -- golden on the pinned member ----------------------------------------------------------------------


def _member_available() -> bool:
    if importlib.util.find_spec("flyvis") is None:
        return False
    return (pin.MEMBER_DIR / pin.MEMBER_CHECKPOINT).exists() or (pin.RAW_DIR / pin.ENSEMBLE_ARCHIVE).exists()


NO_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")


@pytest.fixture(scope="module", params=["cpu", pytest.param("cuda", marks=NO_CUDA)])
def grating_run(request):
    if not _member_available():
        pytest.skip("flyvis extra or pinned ensemble not available (uv sync --extra frontend; data fetch)")
    from flybrain.frontend.flyvis_wrapper.model import FlyvisFrontEnd

    fe = FlyvisFrontEnd.load(request.param)
    batch, _, s0 = grating_set(DIRECTIONS, SPEEDS, **GRATING)
    resp = fe.run(batch)
    traces = np.stack([resp.central(ct) for ct in T4_T5])  # (type, dir*speed, frame)
    traces = traces.reshape(len(T4_T5), len(DIRECTIONS), len(SPEEDS), -1)
    peaks = peak_responses(traces, s0.onset_frame, s0.params["n_stim_frames"], fe.dt)
    d, pd = dsi(np.moveaxis(peaks, 1, -1), DIRECTIONS)  # (type, speed)
    samples = batch[:, [s0.onset_frame + k for k in SAMPLE_FRAMES]]
    return fe, s0, traces.astype(np.float32), d, pd, samples


@pytest.mark.slow
def test_flyvis_grating_golden(grating_run, regenerate_goldens):
    fe, s0, traces, d, pd, samples = grating_run
    if regenerate_goldens and fe.device.type == "cpu":
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            GOLDEN,
            traces=traces,
            dsi=d,
            preferred_deg=pd,
            stim_samples=samples.astype(np.float32),
            cell_types=np.array(T4_T5),
            directions_deg=np.array(DIRECTIONS, dtype=np.float64),
            speeds_deg_s=np.array(SPEEDS),
            period_deg=GRATING["period_deg"],
            dt=fe.dt,
            onset_frame=s0.onset_frame,
            n_stim_frames=s0.params["n_stim_frames"],
            flyvis_version=pin.FLYVIS_VERSION,
            ensemble_sha256=pin.ENSEMBLE_SHA256,
            member=f"{pin.ENSEMBLE_NAME}/{pin.MEMBER_ID}",
            member_checkpoint_sha256=pin.MEMBER_CHECKPOINT_SHA256,
        )
        assert GOLDEN.stat().st_size < 1_000_000
    g = np.load(GOLDEN, allow_pickle=False)
    assert str(g["ensemble_sha256"]) == pin.ENSEMBLE_SHA256
    assert str(g["member_checkpoint_sha256"]) == pin.MEMBER_CHECKPOINT_SHA256
    assert float(g["dt"]) == fe.dt
    np.testing.assert_allclose(samples, g["stim_samples"], atol=1e-6)
    np.testing.assert_allclose(traces, g["traces"], rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(d, g["dsi"], atol=1e-3)


@pytest.mark.slow
def test_t4_t5_tuning_is_plausible(grating_run):
    """Sanity of the reference itself: preferred directions agree with flyvis' ground truth where tuned."""
    _, _, _, d, pd, _ = grating_run
    for i, ct in enumerate(T4_T5):
        tuned = d[i] >= 0.2
        if ct in ("T4a", "T4b", "T4c"):
            assert tuned.all(), f"{ct} DSI {d[i]}"
        err = angular_distance_deg(pd[i][tuned], KNOWN_PREFERRED_DEG[ct[-1]])
        assert np.all(err <= 45), f"{ct} preferred {pd[i]} (DSI {d[i]})"
