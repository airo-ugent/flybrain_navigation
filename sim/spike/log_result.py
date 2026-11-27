"""Log a spike result (result.json from a spike script) to MLflow with a run card; draw its figure.

Runs in the project environment (it imports flybrain, never Isaac Sim):
    uv run --frozen python -m sim.spike.log_result ~/data/flybrain/sim/spike_results/<spike>/<run>/result.json

Run card: paper A, experiment WP0-sim-spike, engine "isaacsim-<version>", the base URDF and
its SHA-256; checks are logged as metrics check.<name> (1 pass, 0 fail) and the exit status as a param.
For s2 single mode it draws the full-resolution fisheye frame with the 88 deg cut, the measured field
limit and the platform simulator's 90.1 deg, in light and dark, to data/figures/wp0-sim-spike/<run>/.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import platform
import socket
import sys
from pathlib import Path
from typing import Any

import numpy as np

from flybrain.config import sha256_hex
from flybrain.connectome.sources import sha256_file
from flybrain.provenance.run_card import (
    Identity,
    Provenance,
    RunCard,
    default_tracking_uri,
    flat_metrics,
    git_state,
)
from sim.twin_import.twin_asset import URDF

EXPERIMENT = "WP0-sim-spike"


def build_card(result: dict[str, Any]) -> RunCard:
    """The run card of one spike result; the config hash covers spike name, arguments and versions."""
    sha, dirty = git_state()
    versions = result.get("versions", {})
    config = {"spike": result["spike"], "args": result["args"], "versions": versions}
    return RunCard(
        created_utc=_dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        identity=Identity(run_id=f"{result['spike']}-{result['run_id']}", paper="A", experiment=EXPERIMENT),
        provenance=Provenance(
            config_hash=sha256_hex(json.dumps(config, sort_keys=True, separators=(",", ":"))),
            git_sha=sha,
            git_dirty=dirty,
            hostname=socket.gethostname(),
            platform=platform.platform(),
            python=versions.get("python", platform.python_version()),
            robot_model=str(URDF.relative_to(URDF.parents[3])),
            robot_model_sha256=sha256_file(URDF),
            hardware=f"GPU {result.get('gpu')}, driver {versions.get('nvidia_driver', '?')}",
        ),
        config=config,
        seed=0,
        engine=f"isaacsim-{versions.get('isaacsim', 'unknown')}",
        dt=1000.0 / 60.0,
    )


def fisheye_figure(rgb: np.ndarray, limit_deg: float | None, *, theme: str = "light"):
    """The rendered frame with the sampler cut, the platform simulator's limit and the measured one."""
    from flybrain.viz.figures import new_figure
    from flybrain.viz.style import palette, theme_context
    from sim.twin_import.camera_model import BASE_FISHEYE, PLATFORM_FIELD_LIMIT_DEG, SAMPLER_LIMIT_DEG

    p = palette(theme)
    with theme_context(theme):
        fig = new_figure(theme, 7.5, 5.2)
        ax = fig.add_subplot(1, 1, 1)
        ax.imshow(rgb)
        circles = [
            (SAMPLER_LIMIT_DEG, p.series[0], "88 deg sampler cut"),
            (PLATFORM_FIELD_LIMIT_DEG, p.series[1], "90.1 deg on 6.0.1"),
        ]
        if limit_deg is not None:
            circles.append((limit_deg, p.series[2], f"measured {limit_deg:.2f} deg"))
        t = np.linspace(0, 2 * np.pi, 720)
        for deg, color, label in circles:
            r = float(BASE_FISHEYE.radius_px(math.radians(deg)))
            ax.plot(
                BASE_FISHEYE.cx + r * np.cos(t),
                BASE_FISHEYE.cy + r * np.sin(t),
                color=color,
                lw=1.5,
                label=label,
            )
        ax.set_xlim(0, rgb.shape[1])
        ax.set_ylim(rgb.shape[0], 0)
        ax.set_axis_off()
        ax.legend(loc="lower right", frameon=False, labelcolor=p.ink)
        ax.set_title("Rendered fisheye field, 1920 x 1200, OpenCV fisheye model", color=p.ink)
    return fig


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("result", type=Path)
    ap.add_argument("--tracking-uri", default=None)
    args = ap.parse_args(argv)
    result = json.loads(args.result.read_text(encoding="utf-8"))
    card = build_card(result)

    import mlflow

    from flybrain.provenance.run_card import log_run_card

    uri = args.tracking_uri or default_tracking_uri()
    run_id = log_run_card(card, tracking_uri=uri, experiment_name=EXPERIMENT)
    client = mlflow.MlflowClient(tracking_uri=uri)
    metrics: dict[str, float] = {}
    flat_metrics("m", result.get("metrics", {}), metrics)
    for c in result.get("checks", []):
        metrics[f"check.{c['name']}"] = 1.0 if c["passed"] else 0.0
    for k, v in metrics.items():
        client.log_metric(run_id, k, v)
    client.log_param(run_id, "exit_status", str(result["status"]))
    client.log_artifact(run_id, str(args.result))

    rgb_path = args.result.parent / "rgb_full.npy"
    if rgb_path.is_file():
        from flybrain.viz import log_figures, save_themed

        rgb = np.load(rgb_path, allow_pickle=False)
        lims = result.get("metrics", {}).get("field_limit_full_deg") or []
        lim = float(np.median(lims)) if lims else None
        paths = save_themed(
            fisheye_figure, rgb, lim, experiment="wp0-sim-spike", run=result["run_id"], name="fisheye_field"
        )
        log_figures(paths, run_id, tracking_uri=uri)
    print(f"logged {result['spike']} {result['run_id']} as MLflow run {run_id} ({len(metrics)} metrics)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
