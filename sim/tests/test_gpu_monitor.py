"""The spike GPU checks read this process's memory (PI decision 56): nvidia-smi parsing, the baseline, peak
and growth arithmetic beside the whole-card totals, and the checks on a fake sampler (no GPU, no driver)."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from sim.spike import _common as C

CARDS = "0, GPU-aaa, 74557\n1, GPU-bbb, 79498\n"
APPS = "GPU-aaa, 111, 70000\nGPU-bbb, 222, 79000\nGPU-aaa, 4242, 9000\n"


def test_parse_smi_keeps_this_pid_per_card():
    card, own = C.parse_smi(CARDS, APPS, 4242)
    assert card == {0: 74557, 1: 79498}
    assert own == {0: 9000, 1: 0}
    assert C.parse_smi(CARDS, "", 4242)[1] == {0: 0, 1: 0}


def test_read_mocks_the_driver_and_fails_empty(monkeypatch):
    out = {"--query-gpu=index,uuid,memory.used": CARDS, "--query-compute-apps=gpu_uuid,pid,used_memory": APPS}
    monkeypatch.setattr(C.os, "getpid", lambda: 4242)
    monkeypatch.setattr(C.subprocess, "run", lambda cmd, **kw: SimpleNamespace(stdout=out[cmd[1]]))
    assert C.GpuMonitor.read() == ({0: 74557, 1: 79498}, {0: 9000, 1: 0})

    def fails(cmd, **kw):
        raise subprocess.CalledProcessError(9, cmd)

    monkeypatch.setattr(C.subprocess, "run", fails)
    assert C.GpuMonitor.read() == ({}, {})


def samples(own_peak: dict[int, int]) -> list:
    """The timing batch's whole-card totals (baseline then peak) with this process's memory beside them."""
    return [
        ({0: 74557, 1: 79498}, {0: 0, 1: 0}),
        ({0: 88700, 1: 81000}, own_peak),
        ({}, {}),  # a failed sample counts as nothing
        ({0: 80000, 1: 84416}, {i: v // 2 for i, v in own_peak.items()}),
    ]


def test_summarise_per_process_beside_the_card_totals():
    s = C.summarise(samples({0: 9000, 1: 0}))
    assert s["available"] and s["n_samples"] == 4
    assert s["baseline_mib"] == {0: 0, 1: 0}
    assert s["peak_mib"] == {0: 9000, 1: 0}
    assert s["growth_mib"] == {0: 9000, 1: 0}
    assert s["card_baseline_mib"] == {0: 74557, 1: 79498}
    assert s["card_peak_mib"] == {0: 88700, 1: 84416}
    assert s["card_growth_mib"] == {0: 14143, 1: 4918}  # the timing batch's failing figures
    assert C.summarise([]) == {"available": False}
    assert C.summarise([({}, {})]) == {"available": False}


class FakeMonitor:
    def __init__(self, own_peak):
        self.own_peak = own_peak

    def stop(self):
        return C.summarise(samples(self.own_peak))


@pytest.mark.parametrize(
    "own_peak, passed",
    [
        ({0: 9000, 1: 0}, {"gpu_memory_under_24GB": True, "renderer_stays_on_one_gpu": True}),
        ({0: 9000, 1: 512}, {"gpu_memory_under_24GB": True, "renderer_stays_on_one_gpu": True}),
        ({0: 9000, 1: 513}, {"gpu_memory_under_24GB": True, "renderer_stays_on_one_gpu": False}),
        ({0: 24577, 1: 0}, {"gpu_memory_under_24GB": False, "renderer_stays_on_one_gpu": True}),
        ({0: 0, 1: 0}, {"gpu_memory_under_24GB": False, "renderer_stays_on_one_gpu": True}),
    ],
)
def test_checks_read_this_process(own_peak, passed, monkeypatch, tmp_path):
    monkeypatch.setattr(C, "RESULTS", tmp_path)
    monkeypatch.setattr(C, "GpuMonitor", lambda: SimpleNamespace(start=lambda: FakeMonitor(own_peak)))
    sp = C.Spike("fake", {}, gpu=0)
    sp.gpu_checks()
    assert {c.name: c.passed for c in sp.checks} == passed
    by = {c.name: c.value for c in sp.checks}
    assert by["gpu_memory_under_24GB"] == own_peak[0]
    assert by["renderer_stays_on_one_gpu"] == {"1": own_peak[1]}  # result.json keys
    assert sp.metrics["gpu_memory"]["card_growth_mib"] == {0: 14143, 1: 4918}  # beside, not checked
    assert (
        sp.metrics["gpu_memory"]["growth_mib"][0] == own_peak[0]
    )  # t1_batch's gpu_growth_under_12GB reads it


def test_unreadable_driver_fails_the_measured_check(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "RESULTS", tmp_path)
    stub = SimpleNamespace(stop=lambda: C.summarise([({}, {})]))
    monkeypatch.setattr(C, "GpuMonitor", lambda: SimpleNamespace(start=lambda: stub))
    sp = C.Spike("fake", {}, gpu=0)
    sp.gpu_checks()
    assert [(c.name, c.passed) for c in sp.checks] == [("gpu_memory_measured", False)]


def test_versions_reads_the_driver_through_smi(monkeypatch):
    monkeypatch.setattr(C, "smi", lambda q: "580.65.06\n" if q == "--query-gpu=driver_version" else "")
    assert C.versions()["nvidia_driver"] == "580.65.06"

    def fails(query):
        raise subprocess.CalledProcessError(9, query)

    monkeypatch.setattr(C, "smi", fails)
    assert "nvidia_driver" not in C.versions()
