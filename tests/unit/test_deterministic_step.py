"""The GPU step as an engine option (PI decision 3, docs/decisions/wp1-deterministic-step.md): the config's
``step``, its plumbing into ``states.gpu_step`` and the pilot's engine, the deterministic mode of the
sync-free step (scoped to the step, the CPU step unchanged) and, on CUDA, its bit-identity across repeats
and shapes."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pydantic
import pytest
import scipy.sparse as sp
import torch

from flybrain.config import RunConfig
from flybrain.core.operating_point import driven_engine
from flybrain.core.torch_csr import SyncFreeCSREngine
from flybrain.openloop import states

ROOT = Path(__file__).resolve().parents[2]
BASE = {"run_id": "x", "paper": "A", "experiment": "E1", "seed": 0, "engine": "torch_csr", "dt": 1.0}


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = sys.modules.setdefault(name, importlib.util.module_from_spec(spec))
    spec.loader.exec_module(mod)
    return mod


def test_step_option_in_the_config():
    compiled = RunConfig(**BASE)
    assert compiled.step == "compiled" and "step" not in compiled.model_dump(mode="json")
    # the default is left out of the dump, so configs written before the option keep their hash and keys
    assert compiled.config_hash() == RunConfig(**BASE, step="compiled").config_hash()
    det = RunConfig(**BASE, step="deterministic")
    assert det.model_dump(mode="json")["step"] == "deterministic"
    assert det.config_hash() != compiled.config_hash()
    with pytest.raises(pydantic.ValidationError):
        RunConfig(**BASE, step="eager")


def test_gpu_step_keywords():
    compiled, det = states.gpu_step(4, 1.0), states.gpu_step(4, 1.0, 2, "deterministic")
    assert (compiled["compile_step"], compiled["deterministic"]) == (True, False)
    assert (det["compile_step"], det["deterministic"]) == (False, True)
    assert det["cuda_graph"] and det["max_spikes"] == 1024 * 4 * 2
    assert {k: v for k, v in det.items() if k not in ("compile_step", "deterministic")} == {
        k: v for k, v in states.gpu_step(4, 1.0, 2).items() if k not in ("compile_step", "deterministic")
    }
    with pytest.raises(ValueError, match="unknown GPU step"):
        states.gpu_step(4, 1.0, 1, "eager")


def test_compiled_and_deterministic_together_refused():
    w = sp.random(20, 20, density=0.2, random_state=0, format="csr")
    with pytest.raises(ValueError, match="deterministic"):
        SyncFreeCSREngine(w, None, dt_ms=1.0, compile_step=True, deterministic=True)


def _small():
    rng = np.random.default_rng(1)
    w = sp.random(60, 60, density=0.1, random_state=2, format="csr")
    w.data = np.round(rng.normal(0, 5, w.nnz))
    return w, rng.normal(0, 50, (3, 12, 10))


def _features(w, cur, **kw):
    n_steps = 20 + cur.shape[1] * 20
    eng = driven_engine(w, 0.275, "poisson", 20.0, np.ones(w.shape[0], bool), dt_ms=1.0, n_steps=n_steps,
                        seed=3, batch=len(cur), **kw)  # fmt: skip
    eng.v[1:] = eng.v[0]
    return eng, states.run_frames(eng, cur, np.arange(10), np.arange(20), 0.1, 20)[0]


def test_deterministic_mode_is_scoped_to_the_step(monkeypatch):
    """On the CPU the deterministic sync-free step equals the plain one bit for bit; the mode is on while it
    steps and restored after."""
    w, cur = _small()
    kw = {"cls": SyncFreeCSREngine, "chunk_steps": 20, "max_spikes": 256 * 3, "max_edges": 8192 * 3}
    seen = []
    advance = SyncFreeCSREngine._advance_steps

    def spy(self, n):
        seen.append(torch.are_deterministic_algorithms_enabled())
        return advance(self, n)

    monkeypatch.setattr(SyncFreeCSREngine, "_advance_steps", spy)
    before = torch.are_deterministic_algorithms_enabled()
    _, plain = _features(w, cur, **kw)
    assert seen and all(x == before for x in seen)
    seen.clear()
    eng, det = _features(w, cur, deterministic=True, **kw)
    assert eng.deterministic and seen and all(seen)
    assert torch.are_deterministic_algorithms_enabled() == before
    assert np.array_equal(plain, det)


def test_pilot_engine_passes_the_configured_step(monkeypatch):
    """run_openloop_pilot.engine hands the config's step to states.gpu_step (answered with CPU keywords)."""
    pilot = _load("run_openloop_pilot")
    asked = []

    def cpu_step(batch, dt_ms, cap=1, step="compiled"):
        asked.append(step)
        return {"device": "cpu", "cls": SyncFreeCSREngine, "chunk_steps": 20,
                "deterministic": step == "deterministic",
                "max_spikes": 256 * batch * cap, "max_edges": 8192 * batch * cap}  # fmt: skip

    monkeypatch.setattr(states, "gpu_step", cpu_step)
    w, _ = _small()
    for step in ("compiled", "deterministic"):
        cfg = pilot.PilotConfig.model_construct(
            dt=1.0, warmup_ms=20.0, gain_mv=0.275, drive_hz=20.0, step=step
        )
        eng, warm = pilot.engine(w, 2, 3, cfg, 0, "cuda")
        assert warm == 20 and eng.deterministic is (step == "deterministic")
    assert asked == ["compiled", "deterministic"]


def test_regime_paths_that_ignore_the_step_refuse_it():
    """The regime grids, qRTF and throughput build their engine without states.gpu_step: they refuse
    step: deterministic rather than write it into the run card and ignore it."""
    import yaml

    rc = _load("run_regime_check")
    for cls, name in [(rc.RegimeCheckConfig, "regime_check"), (rc.QrtfConfig, "regime_check_qrtf"),
                      (rc.ThroughputConfig, "engine_throughput")]:  # fmt: skip
        doc = yaml.safe_load((ROOT / "experiments/E1_engine_gate" / f"{name}.yaml").read_text())
        assert cls.model_validate(doc).step == "compiled"
        with pytest.raises(pydantic.ValidationError, match="does not honour step: deterministic"):
            cls.model_validate(doc | {"step": "deterministic"})


@pytest.mark.gpu
@pytest.mark.skipif(
    not (os.environ.get("CUDA_VISIBLE_DEVICES") and torch.cuda.is_available()),
    reason="CUDA only, with the GPU named (scripts/polite_run.sh -g 0)",
)
def test_deterministic_gpu_step_is_bit_identical_across_repeats_and_shapes():
    w, cur = _small()

    def run(rows):
        return _features(w, cur[rows], **states.gpu_step(len(rows), 1.0, 1, "deterministic"))[1]

    a, b, c = run([0]), run([0]), run([0, 1, 2])
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[0], c[0])
