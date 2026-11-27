"""Animation writer: matplotlib (Agg) frames streamed to ffmpeg (H.264 MP4).

Movies go to ``data/animations/<experiment>/<run>/<name>.mp4`` (see :func:`animation_path`); the status
page serves every ``*.mp4`` and ``*.webm`` under ``data/animations`` live, so a movie is encoded to a
hidden ``.<name>.part`` file and renamed into place only when complete (``os.replace`` is atomic on one
filesystem). Frames stream to ffmpeg one at a time and are never held in memory together.

Long runs can publish partial movies: :meth:`AnimationWriter.flush_partial` closes the current encoder
segment, concatenates the segments so far (stream copy, no re-encode) into the output path, and carries
on with a new segment. :func:`activity_movie` does this every ``partial_every`` frames.

Uses ``matplotlib.figure.Figure`` with an Agg canvas directly (no pyplot, no global backend state).
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from flybrain.viz.style import LIGHT, Palette, Theme, palette

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
ANIMATIONS_ROOT = REPO_ROOT / "data" / "animations"

FONT_SIZE = 10
DPI = 100
THREADS = 2  # ffmpeg encoder threads (shared workstation)


# --------------------------------------------------------------------------------------------- ffmpeg


def ffmpeg_bin() -> str:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise RuntimeError("ffmpeg not found on PATH")
    return exe


@functools.cache
def has_encoder(name: str) -> bool:
    """True if this ffmpeg build lists encoder ``name`` (for example libx264, libvpx-vp9)."""
    try:
        out = subprocess.run(
            [ffmpeg_bin(), "-hide_banner", "-encoders"], capture_output=True, text=True, check=True
        ).stdout
    except (RuntimeError, OSError, subprocess.CalledProcessError):
        return False
    return any(line.split()[1:2] == [name] for line in out.splitlines() if line.strip())


def _run_ffmpeg(args: list[str]) -> None:
    proc = subprocess.run(
        [ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-y", *args], capture_output=True
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed ({proc.returncode}): {proc.stderr.decode(errors='replace')[-2000:]}"
        )


# ------------------------------------------------------------------------------------------- frames


def _as_rgb(frame: Any) -> np.ndarray:
    """A frame as an (H, W, 3) uint8 array; a Figure is rendered with Agg."""
    if isinstance(frame, Figure):
        canvas = frame.canvas if isinstance(frame.canvas, FigureCanvasAgg) else FigureCanvasAgg(frame)
        canvas.draw()
        return np.asarray(canvas.buffer_rgba())[..., :3].copy()
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"frame must be a Figure, (H, W), (H, W, 3) or (H, W, 4) array; got {arr.shape}")
    arr = arr[..., :3]
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            arr = np.clip(np.nan_to_num(arr) * 255.0 + 0.5, 0, 255)
        arr = arr.astype(np.uint8)
    return arr


def _fit(arr: np.ndarray, width: int, height: int) -> np.ndarray:
    """Crop or pad (bottom and right, white) to exactly height x width."""
    h, w = arr.shape[:2]
    if (h, w) == (height, width):
        return np.ascontiguousarray(arr)
    out = np.full((height, width, 3), 255, dtype=np.uint8)
    hh, ww = min(h, height), min(w, width)
    out[:hh, :ww] = arr[:hh, :ww]
    return out


def _even(n: int) -> int:
    return n + (n % 2)


# ------------------------------------------------------------------------------------------- writer


class AnimationWriter:
    """Stream frames to an H.264 MP4 (yuv420p, even dimensions, faststart).

    ``size`` is (width, height) in pixels, rounded up to even; None takes the first frame's size.
    Frames of another size are cropped or padded (bottom and right, white). Use as a context manager;
    on an exception inside the block nothing is published and temporary files are removed.
    ffmpeg runs with ``THREADS`` encoder threads, preset medium, CRF 20.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        fps: float = 10.0,
        size: tuple[int, int] | None = None,
    ) -> None:
        self.path = Path(path)
        if self.path.suffix.lower() != ".mp4":
            raise ValueError(f"output must end in .mp4, got {self.path.name}")
        if fps <= 0:
            raise ValueError("fps must be positive")
        self.fps = float(fps)
        self.size = None if size is None else (_even(int(size[0])), _even(int(size[1])))
        self.n_frames = 0
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr: Any = None
        self._segdir: Path | None = None
        self._segments: list[Path] = []
        self._closed = False

    def __enter__(self) -> AnimationWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is None:
            self.close()
        else:
            self.abort()

    def _part(self) -> Path:
        return self.path.parent / f".{self.path.stem}.mp4.part"

    def _start_segment(self) -> None:
        if not has_encoder("libx264"):
            raise RuntimeError("this ffmpeg has no libx264 encoder")
        if self._segdir is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._segdir = Path(tempfile.mkdtemp(prefix=f".{self.path.stem}.seg-", dir=self.path.parent))
        seg = self._segdir / f"seg{len(self._segments):04d}.mp4"
        w, h = self.size  # type: ignore[misc]
        cmd = [
            ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{self.fps:g}", "-i", "-",
            "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-pix_fmt", "yuv420p", "-threads", str(THREADS),
            "-movflags", "+faststart", "-f", "mp4", str(seg),
        ]  # fmt: skip
        self._stderr = tempfile.TemporaryFile()  # noqa: SIM115 - closed in _finish_segment or abort
        self._proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._stderr
        )
        self._segments.append(seg)

    def _stop_encoder(self) -> tuple[int, str]:
        """Close the encoder's input, wait for it; return its exit code and the tail of its stderr."""
        proc, self._proc = self._proc, None
        assert proc is not None and proc.stdin is not None
        with contextlib.suppress(BrokenPipeError):
            proc.stdin.close()
        code = proc.wait()
        self._stderr.seek(0)
        err = self._stderr.read().decode(errors="replace")[-2000:]
        self._stderr.close()
        return code, err

    def _finish_segment(self) -> None:
        if self._proc is None:
            return
        code, err = self._stop_encoder()
        if code != 0:
            raise RuntimeError(f"ffmpeg encoder failed ({code}): {err}")

    def add_frame(self, frame: Figure | np.ndarray) -> None:
        """Append one frame: a matplotlib Figure (rendered with Agg) or an RGB(A)/grey array."""
        if self._closed:
            raise RuntimeError("writer is closed")
        arr = _as_rgb(frame)
        if self.size is None:
            self.size = (_even(arr.shape[1]), _even(arr.shape[0]))
        if self._proc is None:
            self._start_segment()
        assert self._proc is not None and self._proc.stdin is not None
        try:
            self._proc.stdin.write(_fit(arr, *self.size).tobytes())
        except BrokenPipeError:
            code, err = self._stop_encoder()
            self.abort()
            raise RuntimeError(f"ffmpeg exited early ({code}): {err}") from None
        self.n_frames += 1

    def _publish(self, final: bool) -> None:
        """Assemble the segments so far into a temporary file, then rename it onto ``path``."""
        part = self._part()
        if len(self._segments) == 1:
            # a final single segment is moved; a partial one is copied, as later concats still need it
            (os.replace if final else shutil.copyfile)(self._segments[0], part)
        else:
            assert self._segdir is not None
            listing = self._segdir / "concat.txt"
            listing.write_text("".join(f"file '{s.name}'\n" for s in self._segments))
            _run_ffmpeg(
                ["-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy",
                 "-movflags", "+faststart", "-f", "mp4", str(part)]
            )  # fmt: skip
        os.replace(part, self.path)

    def flush_partial(self) -> Path | None:
        """Publish the movie so far (complete, playable) at ``path`` and keep writing. None if no frames."""
        if self._proc is None:
            return None
        self._finish_segment()
        self._publish(final=False)
        log.info("partial movie %s: %d frames (%.1f s)", self.path, self.n_frames, self.n_frames / self.fps)
        return self.path

    def close(self) -> Path:
        """Finish encoding and atomically publish ``path``. Returns ``path``."""
        if self._closed:
            return self.path
        try:
            if self.n_frames == 0:
                raise ValueError("no frames were added")
            self._finish_segment()
            self._closed = True
            self._publish(final=True)
        except BaseException:
            self.abort()
            raise
        finally:
            self._cleanup()
        return self.path

    def abort(self) -> None:
        """Stop the encoder and remove temporary files; a previously published partial movie stays."""
        self._closed = True
        if self._proc is not None:
            self._proc.kill()
            self._proc.wait()
            self._proc = None
        if self._stderr is not None and not self._stderr.closed:
            self._stderr.close()
        self._cleanup()

    def _cleanup(self) -> None:
        self._part().unlink(missing_ok=True)
        if self._segdir is not None:
            shutil.rmtree(self._segdir, ignore_errors=True)
            self._segdir = None
        self._segments = []


# ---------------------------------------------------------------------------------------- locations


def animation_path(experiment: str, run: str, name: str, root: str | os.PathLike[str] | None = None) -> Path:
    """``<root>/<experiment>/<run>/<name>.mp4``, root defaulting to ``data/animations``; creates the dir."""
    for part in (experiment, run, name):
        if not part or "/" in part or part in (".", ".."):
            raise ValueError(f"bad path component {part!r}")
    d = Path(root) if root is not None else ANIMATIONS_ROOT
    d = d / experiment / run
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{name}.mp4"


# ---------------------------------------------------------------------------------------- figures


def new_figure(size: tuple[int, int], p: Palette = LIGHT) -> Figure:
    """An Agg figure of ``size`` pixels on the palette's surface, for movie frames."""
    fig = Figure(figsize=(size[0] / DPI, size[1] / DPI), dpi=DPI, facecolor=p.surface)
    FigureCanvasAgg(fig)
    return fig


def style_axes(ax: Any, p: Palette) -> None:
    """Movie axes in the palette: surface face, left and bottom spines only, muted ticks, ink title."""
    ax.set_facecolor(p.surface)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(p.baseline)
    ax.tick_params(colors=p.muted, labelcolor=p.ink_secondary, labelsize=FONT_SIZE - 1, length=3)
    ax.xaxis.label.set_color(p.ink_secondary)
    ax.yaxis.label.set_color(p.ink_secondary)
    ax.title.set_color(p.ink)


def _frame_times(t1: float, step_ms: float) -> np.ndarray:
    """Cursor times step_ms, 2 step_ms, ... up to t1 (model ms from 0)."""
    if step_ms <= 0:
        raise ValueError("step_ms must be positive")
    n = int(np.floor(t1 / step_ms + 1e-9))
    if n < 1:
        raise ValueError("time range shorter than one step")
    return step_ms * np.arange(1, n + 1)


def activity_movie(
    data: Any,
    out: str | os.PathLike[str],
    *,
    dt_ms: float | None = None,
    order: Sequence[int] | np.ndarray | None = None,
    groups: Sequence[str] | np.ndarray | None = None,
    window_ms: float = 500.0,
    step_ms: float = 100.0,
    fps: float = 10.0,
    t_stop_ms: float | None = None,
    rate_bin_ms: float = 25.0,
    title: str | None = None,
    size: tuple[int, int] = (1280, 720),
    progress: Callable[[int, int], None] | None = None,
    partial_every: int | None = None,
    theme: Theme = "light",
    rate_label: str = "rate per shown neuron (Hz)",
    group_totals: Mapping[str, int] | None = None,
) -> Path:
    """Scrolling raster (left) and per-group population rate (right) with a time cursor.

    ``data`` is one of:

    - spike events: an object with ``neuron`` and ``step`` arrays (and optionally ``trial``), such as
      flybrain.core.engine.SpikeEvents, with ``dt_ms``; only trial 0 is shown;
    - a pair ``(times_ms, neuron_ids)`` of equal-length arrays.

    ``order`` lists neuron ids top to bottom; neurons not in it are not shown. Default: every neuron id
    that spikes, ascending.
    ``groups`` gives one label per entry of ``order``; rows are colored by group (first eight groups in the
    fixed categorical order, the rest folded into "other"), and the right panel shows each group's mean
    rate per shown neuron in Hz (``rate_label`` names it on the axis; say "per spiking neuron" when
    ``order`` holds only neurons that spike). ``group_totals`` maps a group to its size in the whole
    network, so the legend reads "<group> (<shown> of <total>)"; each trace also carries a direct label at
    its end. Colours come from flybrain.viz.style for ``theme``.

    Each frame advances the cursor by ``step_ms`` of model time; the view spans
    ``window_ms`` with the cursor at 80 % of its width, nothing drawn ahead of the cursor. Movie seconds
    per model second = 1000 / (step_ms * fps).

    ``progress(frames_done, frames_total)`` is called after every frame; with ``partial_every = N`` the
    movie so far is published at ``out`` every N frames (always a complete file, by atomic rename).
    """
    out = Path(out)
    if isinstance(data, tuple) and len(data) == 2:
        times = np.asarray(data[0], dtype=np.float64)
        neurons = np.asarray(data[1], dtype=np.int64)
    elif hasattr(data, "neuron") and hasattr(data, "step"):
        if dt_ms is None or dt_ms <= 0:
            raise ValueError("spike events need dt_ms > 0")
        neurons = np.asarray(data.neuron, dtype=np.int64)
        times = np.asarray(data.step, dtype=np.float64) * dt_ms
        tr = getattr(data, "trial", None)
        if tr is not None:
            keep = np.asarray(tr) == 0
            times, neurons = times[keep], neurons[keep]
    else:
        raise TypeError("data must be spike events or (times_ms, neuron_ids)")
    if times.shape != neurons.shape:
        raise ValueError("times and neuron ids differ in length")
    t_end = float(times.max()) if times.size else 0.0
    order_arr = np.unique(neurons) if order is None else np.asarray(order, dtype=np.int64)
    t1 = float(t_stop_ms) if t_stop_ms is not None else t_end
    frame_t = _frame_times(t1, step_ms)
    n_rows = order_arr.size
    if n_rows == 0:
        raise ValueError("no neurons to show")

    # groups: row -> group index; groups past the eighth fold into "other"
    labels = np.asarray(groups if groups is not None else ["all"] * n_rows).astype(str)
    if labels.shape != (n_rows,):
        raise ValueError("groups must have one label per entry of order")
    names, gidx = np.unique(labels, return_inverse=True)
    first_seen = np.argsort([np.flatnonzero(gidx == g)[0] for g in range(names.size)])
    names = names[first_seen]
    gidx = np.argsort(first_seen)[gidx]
    pal = palette(theme)
    if names.size > len(pal.series):
        keep = len(pal.series) - 1
        gidx = np.where(gidx >= keep, keep, gidx)
        names = np.append(names[:keep], "other")
    n_groups = names.size
    colors = [pal.series[g] if names[g] != "other" else pal.muted for g in range(n_groups)]
    group_size = np.bincount(gidx, minlength=n_groups).astype(np.float64)

    # per-group rate traces at rate_bin_ms (Hz per neuron)
    rb = float(rate_bin_ms)
    n_rb = max(1, int(np.ceil(max(t1, t_end) / rb)))
    lut = np.full(int(max(order_arr.max(), neurons.max(initial=0))) + 1, -1, dtype=np.int64)
    lut[order_arr] = np.arange(n_rows)
    in_lut = neurons < lut.size
    rows = np.full(neurons.shape, -1, dtype=np.int64)
    rows[in_lut] = lut[neurons[in_lut]]
    keep = (rows >= 0) & (times >= 0)
    times, rows = times[keep], rows[keep]
    row_g = gidx[rows]
    b = np.minimum((times // rb).astype(np.int64), n_rb - 1)
    counts = np.zeros((n_groups, n_rb))
    np.add.at(counts, (row_g, b), 1.0)
    group_rate = counts / (group_size[:, None] * rb / 1000.0)
    srt = np.argsort(times, kind="stable")
    per_group = []
    for g in range(n_groups):
        sel = srt[row_g[srt] == g]
        per_group.append((times[sel], rows[sel]))
    rate_t = (np.arange(group_rate.shape[1]) + 0.5) * rb

    # figure
    fig = new_figure(size, pal)
    gs = fig.add_gridspec(
        1,
        2,
        width_ratios=(3, 2),
        left=0.07,
        right=0.90,
        top=0.88,
        bottom=0.22,
        wspace=0.18,
    )
    ax_r, ax_p = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    for ax in (ax_r, ax_p):
        style_axes(ax, pal)
    ax_r.set_ylim(n_rows - 0.5, -0.5)
    ax_r.set_ylabel(f"neuron (n = {n_rows})")
    ax_r.set_xlabel("time (ms)")
    ax_r.set_title("spikes", fontsize=FONT_SIZE + 1, loc="left")
    ax_p.set_xlabel("time (ms)")
    ax_p.set_ylabel(rate_label)
    ax_p.set_title(f"group rate ({rb:g} ms bins)", fontsize=FONT_SIZE + 1, loc="left")
    ax_p.grid(axis="y", color=pal.grid, linewidth=0.8)
    ymax = float(np.nanmax(group_rate)) if group_rate.size else 1.0
    ax_p.set_ylim(0, max(ymax * 1.1, 1.0))
    if title:
        fig.suptitle(title, x=0.07, ha="left", fontsize=FONT_SIZE + 3, color=pal.ink)
    clock = fig.text(0.97, 0.94, "", ha="right", va="bottom", fontsize=FONT_SIZE + 1, color=pal.ink_secondary)

    marker_h = max(0.5, min(6.0, 0.8 * (size[1] * 0.77) / n_rows * 72 / DPI))
    raster_lines = []
    for g in range(n_groups):
        (ln,) = ax_r.plot([], [], ls="none", marker="|", ms=marker_h, mew=0.8, color=colors[g])
        raster_lines.append(ln)
    trace_lines, end_labels = [], []
    for g in range(n_groups):
        shown = int(group_size[g])
        total_n = (group_totals or {}).get(str(names[g]))
        count = f"{shown:,} of {int(total_n):,}" if total_n is not None else f"n = {shown:,}"
        (ln,) = ax_p.plot([], [], color=colors[g], lw=2, label=f"{names[g]} ({count})")
        trace_lines.append(ln)
        end_labels.append(
            ax_p.annotate(
                str(names[g]), xy=(0, 0), xytext=(4, 0), textcoords="offset points", va="center",
                fontsize=FONT_SIZE - 2, color=pal.ink_secondary, annotation_clip=False, visible=False,
            )
        )  # fmt: skip
    if n_groups >= 2:
        fig.legend(
            handles=trace_lines, loc="lower left", bbox_to_anchor=(0.07, 0.015), ncols=min(n_groups, 4),
            fontsize=FONT_SIZE - 1, frameon=False, labelcolor=pal.ink_secondary, handlelength=1.5,
        )  # fmt: skip
    cursors = [ax.axvline(0, color=pal.ink, lw=1, zorder=4) for ax in (ax_r, ax_p)]

    lead = 0.2 * window_ms
    total = frame_t.size
    with AnimationWriter(out, fps=fps, size=size) as writer:
        for i, t in enumerate(frame_t):
            lo, hi = t - (window_ms - lead), t + lead
            for ax in (ax_r, ax_p):
                ax.set_xlim(lo, hi)
            for c in cursors:
                c.set_xdata([t, t])
            for g, ln in enumerate(raster_lines):
                gt, gr = per_group[g]
                a, z = np.searchsorted(gt, [lo, t], side="right")
                ln.set_data(gt[a:z], gr[a:z])
            m = (rate_t >= lo) & (rate_t <= t)
            for g, ln in enumerate(trace_lines):
                ln.set_data(rate_t[m], group_rate[g, m])
                if n_groups >= 2 and m.any():
                    last = int(np.flatnonzero(m)[-1])
                    end_labels[g].xy = (rate_t[last], group_rate[g, last])
                    end_labels[g].set_visible(True)
            clock.set_text(f"t = {t / 1000.0:.2f} s")
            writer.add_frame(fig)
            if progress is not None:
                progress(i + 1, total)
            if partial_every and (i + 1) % partial_every == 0 and i + 1 < total:
                writer.flush_partial()
    return out
