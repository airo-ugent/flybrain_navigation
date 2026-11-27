"""The D2 sensitivity run: the subject plays the connectome by configuration only (docs/06 principle 6)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "experiments" / "E3_openloop"
SCRIPT = ROOT / "scripts" / "run_openloop_pilot.py"
# Registered in sys.modules so pydantic resolves PilotConfig's postponed annotations.
spec = importlib.util.spec_from_file_location(SCRIPT.stem, SCRIPT)
pilot = sys.modules.setdefault(spec.name, importlib.util.module_from_spec(spec))
spec.loader.exec_module(pilot)

DOCS = {
    "id": {"rung": "identity", "id": "abdbef00"},
    "a": {"rung": "N5", "id": "a9f54900"},
    "b": {"rung": "N5", "id": "69504500"},
    "c": {"rung": "N1", "id": "8b236d00"},
    "d": {"rung": "N1", "id": "af82dc00"},
}


def test_default_subject_is_the_identity():
    assert pilot.roles(DOCS, None) == {
        "id": "connectome", "a": "N5-a9f549", "b": "N5-695045", "c": "N1-8b236d", "d": "N1-af82dc"
    }  # fmt: skip


def test_subject_swaps_with_the_identity():
    assert pilot.roles(DOCS, "b") == {
        "id": "N5-abdbef", "a": "N5-a9f549", "b": "connectome", "c": "N1-8b236d", "d": "N1-af82dc"
    }  # fmt: skip
    with pytest.raises(SystemExit):
        pilot.roles(DOCS, "x")


def test_rank_test_sees_the_identity_as_a_null():
    names = pilot.roles(DOCS, "b")
    table = {names[k]: {"nominal": v} for k, v in zip(DOCS, (0.5, 0.1, 0.9, 0.2, 0.3), strict=True)}
    ranks = pilot.rank_tests(table, list(table), ["nominal"])
    assert set(ranks) == {"N5/nominal", "N1/nominal"}
    assert ranks["N5/nominal"]["K"] == 2 and ranks["N5/nominal"]["p"] == pytest.approx(1 / 3)


def test_sensitivity_config_differs_from_blocks_only_in_role_and_bookkeeping():
    a, b = (pilot.PilotConfig.from_yaml(CFG / f) for f in ("blocks.yaml", "sensitivity.yaml"))
    assert a.subject is None and b.subject in b.instances
    diff = {k for k, v in a.model_dump().items() if b.model_dump()[k] != v}
    assert diff == {"run_id", "experiment", "subject"}
