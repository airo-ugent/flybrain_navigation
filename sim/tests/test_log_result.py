"""The spike logger writes a run card, metrics and the fisheye figure (temporary MLflow store)."""

from __future__ import annotations

import json

import numpy as np

from sim.spike import log_result


def test_log_result_to_temporary_store(tmp_path, monkeypatch):
    run_dir = tmp_path / "s2_fisheye_single" / "20261007T000000Z"
    run_dir.mkdir(parents=True)
    np.save(run_dir / "rgb_full.npy", np.full((1200, 1920, 3), 90, np.uint8))
    result = {
        "spike": "s2_fisheye_single",
        "run_id": "20261007T000000Z",
        "status": 0,
        "args": {"mode": "single"},
        "gpu": 1,
        "checks": [{"name": "field_limit_ge_88deg", "passed": True}],
        "metrics": {
            "field_limit_full_deg": [90.1, 90.2],
            "app_start_s": 12.5,
            "gpu_memory": {"peak_mib": {"1": 9}},
        },
        "versions": {"isaacsim": "6.1.0.0", "python": "3.12.15"},
    }
    path = run_dir / "result.json"
    path.write_text(json.dumps(result))
    figs = tmp_path / "figures"
    monkeypatch.setattr("flybrain.viz.figures.FIGURE_ROOT", figs)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    assert log_result.main([str(path), "--tracking-uri", uri]) == 0
    assert (figs / "wp0-sim-spike" / "20261007T000000Z" / "fisheye_field.png").is_file()
    assert (figs / "wp0-sim-spike" / "20261007T000000Z" / "fisheye_field.dark.png").is_file()
