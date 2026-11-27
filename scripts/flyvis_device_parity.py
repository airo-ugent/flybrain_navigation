"""flyvis on CPU and on CUDA: the D1 gate (a) gratings and the registered loom through the pinned member on
both devices (docs/06 3.1 mode 2; docs/04 E1 D1 (a)). A smoke, not a result.

Reports the largest absolute and relative difference of the responses (every cell type and column), the
T4/T5 DSI table on both devices, the CPU traces against the stored golden (bit for bit or not), the time of
one native step at batch 2 (the closed loop's use) and the GPU peak. Writes
data/derived/flyvis_device_parity/<hash>/ (results.yaml with the source hashes, dsi.npz) and logs to MLflow
(E3-closedloop) with a run card.

    scripts/polite_run.sh -c 4 -m 16G -g 0 -- \
        uv run --frozen --extra frontend python scripts/flyvis_device_parity.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from flybrain.config import canonical_json, sha256_hex  # noqa: E402
from flybrain.connectome.sources import sha256_file  # noqa: E402
from flybrain.frontend.flyvis_wrapper import pin  # noqa: E402
from flybrain.frontend.flyvis_wrapper.model import FlyvisFrontEnd  # noqa: E402
from flybrain.frontend.flyvis_wrapper.selectivity import T4_T5, dsi, peak_responses  # noqa: E402
from flybrain.frontend.flyvis_wrapper.stimuli import grating_set, looming_disc  # noqa: E402

GOLDEN = REPO / "tests" / "golden" / "goldens" / "flyvis" / "grating_t4t5.npz"
DIRECTIONS, SPEEDS = tuple(range(0, 360, 45)), (15.0, 30.0, 60.0)
GRATING = {"period_deg": 30.0, "contrast": 1.0, "duration_s": 2.0, "pre_s": 0.5}  # the golden's
REL_FLOOR = 1e-3  # relative differences over entries with |cpu| at or above this
LOGGED = ("responses", "dsi_max_abs_diff", "step_s_batch2", "gpu_peak_allocated_mib", "t4t5_central_traces")
SMOKE = "smoke, not a result; stand-ins for the PI's open decisions"


def responses(fe: FlyvisFrontEnd) -> dict[str, np.ndarray]:
    """All cell types at all columns for the grating set and the loom."""
    batch, _, _ = grating_set(DIRECTIONS, SPEEDS, **GRATING)
    return {"gratings": fe.run(batch).data, "loom": fe.run(looming_disc("loom").frames).data}


def dsi_table(fe: FlyvisFrontEnd, data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Central-column T4/T5 traces (type, dir, speed, frame), DSI and preferred direction (type, speed)."""
    _, _, s0 = grating_set(DIRECTIONS, SPEEDS, **GRATING)
    c = fe.lattice.central_index
    tr = np.stack([data[:, :, fe.cell_types.index(t), c] for t in T4_T5])
    tr = tr.reshape(len(T4_T5), len(DIRECTIONS), len(SPEEDS), -1)
    peaks = peak_responses(tr, s0.onset_frame, s0.params["n_stim_frames"], fe.dt)
    d, pd = dsi(np.moveaxis(peaks, 1, -1), DIRECTIONS)
    return tr, d, pd


def differences(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    ok = np.isfinite(a)
    a, b = a[ok].astype(np.float64), b[ok].astype(np.float64)
    big = np.abs(a) >= REL_FLOOR
    diff = np.abs(a - b)
    return {
        "max_abs": float(diff.max()),
        "max_rel": float((diff[big] / np.abs(a[big])).max()),
        "max_abs_over_max_cpu": float(diff.max() / np.abs(a).max()),
        "n_values": int(ok.sum()),
    }


def step_seconds(fe: FlyvisFrontEnd, n: int = 200) -> float:
    """Mean wall seconds of one native step at batch 2 (both eyes), state carried (20 warm-up steps)."""
    x = torch.full((2, 1, 1, pin.N_COLUMNS), 0.5, device=fe.device)
    with torch.no_grad(), torch.device(fe.device):
        st = fe.network.steady_state(1.0, fe.dt, 2, value=0.5)
        for k in range(n + 20):
            if k == 20:
                if fe.device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
            st = fe.network.simulate(x, fe.dt, initial_state=st, as_states=True)[-1]
        if fe.device.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n


def main() -> int:
    from flybrain.provenance.run_card import default_tracking_uri, log_run_card, plain_run_card

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device (run through polite_run -g 0)")
    fes = {d: FlyvisFrontEnd.load(d) for d in ("cpu", "cuda")}
    torch.cuda.reset_peak_memory_stats()
    out = {d: responses(fe) for d, fe in fes.items()}
    tabs = {d: dsi_table(fes[d], out[d]["gratings"]) for d in fes}
    g = np.load(GOLDEN, allow_pickle=False)
    gold = tabs["cpu"][0].astype(np.float32)
    timing = {d: step_seconds(fe) for d, fe in fes.items()}
    res = {
        "status": SMOKE,
        "responses": {k: differences(out["cpu"][k], out["cuda"][k]) for k in out["cpu"]},
        "dsi": {
            d: {
                t: dict(zip(map(str, SPEEDS), np.round(tabs[d][1][i], 6).tolist(), strict=True))
                for i, t in enumerate(T4_T5)
            }
            for d in fes
        },
        "dsi_max_abs_diff": float(np.abs(tabs["cpu"][1] - tabs["cuda"][1]).max()),
        "preferred_max_abs_diff_deg": float(np.abs(tabs["cpu"][2] - tabs["cuda"][2]).max()),
        "t4t5_central_traces": {
            "cpu_equals_golden_bitwise": bool(np.array_equal(gold, g["traces"])),
            "cpu_max_abs_vs_golden": float(np.abs(gold - g["traces"]).max()),
            "cuda_max_abs_vs_golden": float(np.abs(tabs["cuda"][0].astype(np.float32) - g["traces"]).max()),
            "cuda_dsi_max_abs_vs_golden": float(np.abs(tabs["cuda"][1] - g["dsi"]).max()),
        },
        "step_s_batch2": timing,
        "gpu_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "gpu": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "stimuli": {
            "gratings": {"directions_deg": list(DIRECTIONS), "speeds_deg_s": list(SPEEDS), **GRATING},
            "loom": looming_disc("loom").params | {"size_deg": None},
        },
        "sources": {
            "member_checkpoint_sha256": pin.MEMBER_CHECKPOINT_SHA256,
            "ensemble_sha256": pin.ENSEMBLE_SHA256,
            "golden_sha256": sha256_file(GOLDEN),
        },
    }
    res = json.loads(json.dumps(res, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)))
    key = {k: res[k] for k in ("stimuli", "sources", "torch", "gpu")}
    h = sha256_hex(canonical_json(key))[:16]
    d = REPO / "data" / "derived" / "flyvis_device_parity" / h
    d.mkdir(parents=True, exist_ok=False)
    config = {"run_id": f"flyvis-device-parity-{h}", "paper": "A", "experiment": "E3", "out": str(d), **key}
    card = plain_run_card(config, engine="flyvis", task="flyvis device parity", dt=pin.NATIVE_DT_S * 1e3)
    res["git"] = {"git_sha": card.provenance.git_sha, "git_dirty": card.provenance.git_dirty}
    (d / "results.yaml").write_text(yaml.safe_dump(res, sort_keys=False), encoding="utf-8")
    np.savez(
        d / "dsi.npz",
        **{f"{k}_{dv}": v for dv, t in tabs.items() for k, v in zip(("dsi", "pref"), t[1:], strict=True)},
    )
    card.write(d / "run_card.yaml")
    import mlflow

    from sim.spike.log_result import flat_metrics

    run_id = log_run_card(card, experiment_name="E3-closedloop")
    client = mlflow.MlflowClient(tracking_uri=default_tracking_uri())
    metrics: dict[str, float] = {}
    flat_metrics("parity", {k: res[k] for k in LOGGED}, metrics)
    for k, v in metrics.items():
        client.log_metric(run_id, k, v)
    client.set_tag(run_id, "smoke", "true")
    client.log_artifact(run_id, str(d / "results.yaml"))
    print(yaml.safe_dump(res, sort_keys=False))
    print(f"{d}\nMLflow run {run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
