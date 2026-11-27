"""Shared plumbing for the spike scripts: preflight, explicit exit status, GPU memory, result file.

Imports nothing from Isaac Sim, so it is safe at module top. Each spike script:

1. calls ``preflight()`` before creating the app: it refuses to start (exit 3) unless the Omniverse
   licence has been accepted (``OMNI_KIT_ACCEPT_EULA=YES``, set by the operator after the PI's
   acceptance, never by these scripts) and exactly one GPU is visible;
2. starts the app with ``start_app()`` and runs its checks inside ``Spike``, which records every
   check, the GPU memory peak and the timings;
3. leaves through ``run_guarded()``, which writes the result JSON and calls ``os._exit(status)``,
   because Kit catches Python exceptions and still exits 0 (docs/06 section 5).

Exit status: 0 every check passed; 1 a check failed; 2 an exception or a timeout; 3 preflight refused.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import json
import os
import platform
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

SIM_HOME = Path(os.environ.get("FLYBRAIN_SIM", Path.home() / "data" / "flybrain" / "sim"))
RESULTS = SIM_HOME / "spike_results"
GPU_LIMIT_MIB = 24 * 1024  # docs/decisions/wp0-workstation-record.md, wp0-simulator-pair.md
OTHER_GPU_TOLERANCE_MIB = 512  # [design] this process's growth on any other card counts as a renderer leak
EXIT_PASS, EXIT_FAIL, EXIT_ERROR, EXIT_PREFLIGHT = 0, 1, 2, 3


def preflight() -> int:
    """Return the physical GPU index, or exit 3 with a reason."""
    if os.environ.get("OMNI_KIT_ACCEPT_EULA", "").upper() not in ("YES", "Y"):
        print(
            "preflight: OMNI_KIT_ACCEPT_EULA is not set. The NVIDIA Omniverse licence must be accepted "
            "for UGent by the PI first (docs/decisions/wp0-simulator-pair.md); this script never sets it.",
            file=sys.stderr,
        )
        os._exit(EXIT_PREFLIGHT)
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not cvd.strip().isdigit():
        print(
            f"preflight: CUDA_VISIBLE_DEVICES={cvd!r}; run through scripts/polite_run.sh -g <one GPU index>",
            file=sys.stderr,
        )
        os._exit(EXIT_PREFLIGHT)
    return int(cvd)


def start_app(spike: Spike, args) -> Any:
    """Start the Isaac Lab app on the one visible CUDA device; record the start time."""
    from isaaclab.app import AppLauncher

    # Kit settings that keep the RTX renderer on the one visible CUDA device [verify on 6.1]
    single_gpu = "--/renderer/multiGpu/enabled=false --/renderer/multiGpu/activeCudaGpus=0,"
    args.kit_args = f"{args.kit_args} {single_gpu}".strip()
    args.device = "cuda:0"
    t0 = time.time()
    app = AppLauncher(args).app
    spike.metric("app_start_s", round(time.time() - t0, 2))
    return app


def to_numpy(x):
    """A camera output (isaaclab ProxyArray or torch tensor) as a numpy array."""
    if hasattr(x, "torch"):
        x = x.torch
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return x


def smi(query: str) -> str:
    """One nvidia-smi CSV query (no header, no units)."""
    return subprocess.run(
        ["nvidia-smi", query, "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    ).stdout


def parse_smi(cards: str, apps: str, pid: int) -> tuple[dict[int, int], dict[int, int]]:
    """Whole-card used MiB per card index, and ``pid``'s used MiB per card index (0 where it holds none), from
    ``--query-gpu=index,uuid,memory.used`` and ``--query-compute-apps=gpu_uuid,pid,used_memory``."""
    index, card = {}, {}
    for line in cards.strip().splitlines():
        i, uuid, used = (s.strip() for s in line.split(","))
        index[uuid], card[int(i)] = int(i), int(used)
    own = dict.fromkeys(card, 0)
    for line in apps.strip().splitlines():
        uuid, p, used = (s.strip() for s in line.split(","))
        if int(p) == pid:
            own[index[uuid]] += int(used)
    return card, own


def summarise(samples: list[tuple[dict[int, int], dict[int, int]]]) -> dict[str, Any]:
    """Baseline (first sample), peak and growth per card: this process's (baseline_mib, peak_mib, growth_mib)
    and the whole card's (card_*), from samples (card totals, this process's memory)."""
    if not samples or not samples[0][0]:
        return {"available": False}
    out: dict[str, Any] = {"available": True}
    for prefix, k in (("", 1), ("card_", 0)):
        base = samples[0][k]
        peak = {i: max(s[k].get(i, 0) for s in samples) for i in base}
        out |= {
            f"{prefix}baseline_mib": base,
            f"{prefix}peak_mib": peak,
            f"{prefix}growth_mib": {i: peak[i] - base[i] for i in base},
        }
    out["n_samples"] = len(samples)
    out["note"] = (
        "baseline, peak and growth are this process's memory per card (nvidia-smi --query-compute-apps, this "
        "PID; PI decision 56); card_* are whole-card totals, other users' processes included"
    )
    return out


class GpuMonitor:
    """Polls nvidia-smi every 0.5 s for this process's memory and each card's total; reports baseline, peak
    and growth per card (summarise)."""

    def __init__(self):
        self.samples: list[tuple[dict[int, int], dict[int, int]]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    @staticmethod
    def read() -> tuple[dict[int, int], dict[int, int]]:
        """Card totals and this process's memory per card; both empty when nvidia-smi fails."""
        try:
            cards = smi("--query-gpu=index,uuid,memory.used")
            apps = smi("--query-compute-apps=gpu_uuid,pid,used_memory")
            return parse_smi(cards, apps, os.getpid())
        except (OSError, subprocess.SubprocessError, ValueError, KeyError):
            return {}, {}

    def start(self) -> GpuMonitor:
        self.samples.append(self.read())
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(0.5):
            self.samples.append(self.read())

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=5)
        return summarise(self.samples)


@dataclass
class Check:
    name: str
    passed: bool
    value: Any = None
    expected: Any = None
    note: str = ""


@dataclass
class Spike:
    name: str
    args: dict[str, Any]
    gpu: int
    checks: list[Check] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    started: float = field(default_factory=time.time)
    error: str | None = None
    run_id: str = field(default_factory=lambda: _dt.datetime.now(_dt.UTC).strftime("%Y%m%dT%H%M%SZ"))

    def __post_init__(self) -> None:
        self.out_dir = RESULTS / self.name / self.run_id
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.monitor = GpuMonitor().start()

    def check(self, name: str, passed: bool, value: Any = None, expected: Any = None, note: str = "") -> bool:
        self.checks.append(Check(name, bool(passed), _plain(value), _plain(expected), note))
        flag = "PASS" if passed else "FAIL"
        print(f"[{self.name}] {flag} {name}: {value} (expected {expected}) {note}", flush=True)
        return bool(passed)

    def metric(self, name: str, value: Any) -> None:
        self.metrics[name] = _plain(value)
        print(f"[{self.name}] {name} = {self.metrics[name]}", flush=True)

    def fail_on_exception(self, exc: BaseException) -> None:
        self.error = "".join(traceback.format_exception(exc))
        print(self.error, file=sys.stderr, flush=True)

    def status(self) -> int:
        if self.error is not None or not self.checks:
            return EXIT_ERROR
        return EXIT_PASS if all(c.passed for c in self.checks) else EXIT_FAIL

    def gpu_checks(self) -> None:
        """Stop the GPU monitor; check this process's peak on its card against 24 GB and its growth on the
        other cards for leaks (per-process memory, PI decision 56; whole-card totals beside as card_*)."""
        mem = self.monitor.stop()
        self.metrics["gpu_memory"] = mem
        if not mem.get("available"):
            self.check("gpu_memory_measured", False, None, "nvidia-smi readable")
            return
        own = mem["peak_mib"].get(self.gpu)
        self.check(
            "gpu_memory_under_24GB",
            own is not None and 0 < own <= GPU_LIMIT_MIB,
            own,
            f"<= {GPU_LIMIT_MIB} MiB",
            note="this process's peak; 0 means nvidia-smi never listed it",
        )
        others = {i: g for i, g in mem["growth_mib"].items() if i != self.gpu}
        self.check(
            "renderer_stays_on_one_gpu",
            all(g <= OTHER_GPU_TOLERANCE_MIB for g in others.values()),
            others,
            f"<= {OTHER_GPU_TOLERANCE_MIB} MiB growth on other cards",
            note="this process's memory on the other cards",
        )

    def write(self) -> None:
        result = {
            "spike": self.name,
            "run_id": self.run_id,
            "status": self.status(),
            "args": _plain(self.args),
            "gpu": self.gpu,
            "checks": [c.__dict__ for c in self.checks],
            "metrics": self.metrics,
            "artifacts": self.artifacts,
            "error": self.error,
            "wall_s": round(time.time() - self.started, 3),
            "versions": versions(),
            "host": platform.node(),
            "created_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        }
        path = self.out_dir / "result.json"
        path.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
        print(f"[{self.name}] result: {path}", flush=True)

    def finish(self) -> None:
        """Write the result, close the app, exit with the explicit status. Never returns."""
        try:
            self.gpu_checks()
        except Exception as exc:
            self.fail_on_exception(exc)
        code = self.status()
        try:
            self.write()
        finally:
            print(f"[{self.name}] exit status {code}", flush=True)
            sys.stdout.flush()
            sys.stderr.flush()
            # No app.close(): Kit's shutdown may end the process with status 0 itself [verify on 6.1],
            # which would hide a failure. The result file is written; leave hard with the real status.
            os._exit(code)


def versions() -> dict[str, str]:
    """Python, package, Isaac Lab source and NVIDIA driver versions, for the result file."""
    out: dict[str, str] = {"python": platform.python_version()}
    for pkg in (
        "isaacsim",
        "isaacsim-kernel",
        "isaaclab",
        "isaaclab-physx",
        "torch",
        "warp-lang",
        "numpy",
        "opencv-python-headless-noffmpeg",
    ):
        with contextlib.suppress(PackageNotFoundError):
            out[pkg] = version(pkg)
    try:
        isaac_version = SIM_HOME / "isaaclab-3.0" / "VERSION"
        out["isaaclab_source_version"] = isaac_version.read_text().strip()
        out["isaaclab_commit"] = subprocess.run(
            ["git", "-C", str(SIM_HOME / "isaaclab-3.0"), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        driver = smi("--query-gpu=driver_version").split()
        out["nvidia_driver"] = driver[0] if driver else ""
    except (OSError, subprocess.SubprocessError):
        pass
    return out


def _plain(x: Any) -> Any:
    """JSON-friendly copy (numpy and torch scalars and arrays to Python)."""
    if hasattr(x, "tolist"):
        return x.tolist()
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_plain(v) for v in x]
    return x


def run_guarded(spike: Spike, body) -> None:
    """Run ``body(spike)`` and leave through spike.finish with the right status."""
    try:
        body(spike)
    except BaseException as exc:
        spike.fail_on_exception(exc)
    spike.finish()
