"""Animation writer: ffmpeg encoding, atomic publication, partial movies."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from flybrain.core.engine import SpikeEvents
from flybrain.viz import animate
from flybrain.viz.animate import AnimationWriter, activity_movie, animation_path
from flybrain.viz.figures import log_figures

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg and ffprobe"
)


def probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    info = json.loads(out)
    (video,) = [s for s in info["streams"] if s["codec_type"] == "video"]
    return {
        "codec": video["codec_name"],
        "pix_fmt": video["pix_fmt"],
        "width": video["width"],
        "height": video["height"],
        "frames": int(video.get("nb_frames", 0)),
        "duration": float(info["format"]["duration"]),
    }


def synthetic_raster(seconds: float = 2.0, n: int = 60, rate_hz: float = 20.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    k = rng.poisson(rate_hz * seconds * n)
    times = np.sort(rng.uniform(0, seconds * 1000.0, k))
    neurons = rng.integers(0, n, k)
    return times, neurons


def test_activity_movie_2s_at_10fps(tmp_path):
    times, neurons = synthetic_raster()
    groups = np.array(["sensory"] * 20 + ["central"] * 25 + ["descending"] * 15)
    out = animation_path("E1", "test-0001", "activity", root=tmp_path)
    seen = []
    t0 = time.perf_counter()
    activity_movie(
        (times, neurons), out, order=np.arange(60), groups=groups, window_ms=500, step_ms=100, fps=10,
        t_stop_ms=2000, size=(640, 360), title="synthetic", progress=lambda i, n: seen.append((i, n)),
    )  # fmt: skip
    elapsed = time.perf_counter() - t0
    assert elapsed < 10.0, f"took {elapsed:.1f} s"
    assert out == tmp_path / "E1" / "test-0001" / "activity.mp4"
    info = probe(out)
    assert info["codec"] == "h264"
    assert info["pix_fmt"] == "yuv420p"
    assert (info["width"], info["height"]) == (640, 360)
    assert info["frames"] == 20
    assert info["duration"] == pytest.approx(2.0, abs=0.05)
    assert seen[-1] == (20, 20) and len(seen) == 20
    assert sorted(p.name for p in out.parent.iterdir()) == ["activity.mp4"]  # no temporary files left


def test_spike_events(tmp_path):
    ev = SpikeEvents(
        trial=np.array([0, 0, 1, 0]), neuron=np.array([3, 5, 3, 9]), step=np.array([10, 2000, 50, 4000])
    )
    out = activity_movie(ev, tmp_path / "ev.mp4", dt_ms=0.1, step_ms=50, fps=10, size=(321, 201))
    info = probe(out)
    assert (info["width"], info["height"]) == (322, 202)  # padded to even
    assert info["frames"] == 8  # 400 ms / 50 ms


def test_partial_movies_are_complete(tmp_path):
    times, neurons = synthetic_raster(seconds=1.0, n=20)
    out = tmp_path / "partial.mp4"
    sizes = []

    def on_progress(i, n):
        if i == 7:  # after the first flush at frame 5
            sizes.append(probe(out)["frames"])

    activity_movie((times, neurons), out, step_ms=100, fps=10, t_stop_ms=1000, size=(320, 180),
                   partial_every=5, progress=on_progress)  # fmt: skip
    assert sizes == [5]
    info = probe(out)
    assert info["frames"] == 10
    assert info["duration"] == pytest.approx(1.0, abs=0.05)
    assert [p.name for p in tmp_path.iterdir()] == ["partial.mp4"]


def test_writer_figure_frames_and_abort(tmp_path):
    fig = animate.new_figure((200, 100))
    ax = fig.add_subplot()
    out = tmp_path / "w.mp4"
    with AnimationWriter(out, fps=5) as w:
        for k in range(5):
            ax.cla()
            ax.plot([0, k])
            w.add_frame(fig)
        w.add_frame(np.zeros((50, 50, 3), dtype=np.uint8))  # padded
        w.add_frame(np.ones((100, 200)))  # float grey
    assert probe(out)["frames"] == 7
    bad = tmp_path / "bad.mp4"
    with pytest.raises(RuntimeError, match="boom"), AnimationWriter(bad, fps=5) as w:
        w.add_frame(np.zeros((20, 20, 3), dtype=np.uint8))
        raise RuntimeError("boom")
    assert not bad.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["w.mp4"]
    with pytest.raises(ValueError, match="no frames"), AnimationWriter(tmp_path / "empty.mp4"):
        pass
    with pytest.raises(ValueError, match=r"\.mp4"):
        AnimationWriter(tmp_path / "x.avi")


def test_animation_path_rejects_traversal(tmp_path):
    with pytest.raises(ValueError):
        animation_path("E1", "..", "x", root=tmp_path)


def test_log_movie_with_log_figures(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    out = tmp_path / "m.mp4"
    with AnimationWriter(out, fps=5, size=(32, 32)) as w:
        w.add_frame(np.zeros((32, 32, 3), dtype=np.uint8))
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    client = mlflow.MlflowClient(tracking_uri=uri)
    exp = client.create_experiment("anim-test", artifact_location=(tmp_path / "artifacts").as_uri())
    run = client.create_run(exp)
    assert log_figures([out], run.info.run_id, tracking_uri=uri, artifact_path="animations") == 1
    names = [a.path for a in client.list_artifacts(run.info.run_id, "animations")]
    assert names == ["animations/m.mp4"]


def test_activity_movie_dark_theme_with_group_totals(tmp_path):
    times, neurons = synthetic_raster(seconds=0.4, n=30)
    groups = np.array(["driven"] * 10 + ["central"] * 20)
    out = activity_movie(
        (times, neurons), tmp_path / "dark.mp4", order=np.arange(30), groups=groups, step_ms=100, fps=10,
        t_stop_ms=400, size=(320, 180), theme="dark", group_totals={"driven": 10, "central": 1000},
        rate_label="rate per spiking neuron (Hz)",
    )  # fmt: skip
    info = probe(out)
    assert info["frames"] == 4
    frame = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", str(out), "-frames:v", "1", "-f", "rawvideo",
         "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    corner = np.frombuffer(frame, dtype=np.uint8)[:3]
    assert corner.max() < 60  # dark surface, not the light one
