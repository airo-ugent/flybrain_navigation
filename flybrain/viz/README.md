# flybrain/viz

Figures (`figures.py`, palette in `style.py`) and animations (`animate.py`) for the status page and
MLflow, in one visual system with light and dark variants.

## Figures (`flybrain/viz/figures.py`)

Six builders (`raster`, `rates_by_group`, `parity_scatter`, `qrtf_vs_size`, `condition_outcome`,
`rate_histogram`) return a matplotlib Figure with the docs/04 E1 thresholds drawn and the verdict in the
title; `criterion=False` on `rate_histogram` and `rates_by_group` draws the lines as reference only.
`save_themed(builder, *args, experiment=, run=, name=, **kwargs)` writes `<name>.png/.svg` and
`<name>.dark.png/.svg` into `data/figures/<experiment>/<run>/`; `log_figures(paths, run_id)` logs files
to MLflow (artifact path `figures` by default).

## Animations (`flybrain/viz/animate.py`)

Matplotlib (Agg, no pyplot) renders each frame; frames stream to ffmpeg one at a time (H.264 via
libx264, yuv420p, even dimensions, `+faststart`), so memory does not grow with movie length.

**Where movies go.** `data/animations/<experiment>/<run>/<name>.mp4`, for example
`data/animations/E1/e1-shiu-0003/activity.mp4`. `animation_path(experiment, run, name)` builds and
creates that path. The status page serves every `*.mp4` and `*.webm` under `data/animations/` live,
so a movie is encoded to a hidden `.<name>.mp4.part` file and renamed into place only when complete:
the page never serves a half-written file. Log the same file to MLflow as an artifact.

```python
from flybrain.viz.animate import activity_movie, animation_path
from flybrain.viz.figures import log_figures

out = animation_path("E1", run_id, "activity")
activity_movie(
    engine.spike_events(),
    out,
    dt_ms=0.1,  # or a pair (times_ms, neuron_ids) without dt_ms
    order=neuron_ids,
    groups=superclass_labels,  # one label per entry of order; <= 8 groups, rest "other"
    window_ms=500,
    step_ms=100,
    fps=10,  # 1 s model time = 1 s movie here
    progress=lambda i, n: print(i, n),
    partial_every=600,  # publish the movie so far every 600 frames
)
log_figures([out], mlflow_run_id, artifact_path="animations")
```

Lower level: `with AnimationWriter(path, fps=10, size=(1280, 720)) as w: w.add_frame(fig_or_rgb)`.
`w.flush_partial()` publishes a complete movie of the frames so far and continues; an exception in
the block publishes nothing new and removes temporary files. ffmpeg runs with preset medium, CRF 20
and `THREADS = 2` encoder threads (shared workstation); long movies go through `scripts/polite_run.sh`.
