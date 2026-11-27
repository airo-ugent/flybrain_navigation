"""The open-loop pilot's sibling scripts still match scripts/run_openloop_pilot.py: every ``pilot.<name>``
they reference exists there, and every call ``pilot.f(...)`` binds to f's current signature (front_end's
arity among them). Sprint 30d's review found two siblings broken by a pilot refactor without a test
failing."""

from __future__ import annotations

import ast
import importlib
import inspect
from pathlib import Path

import pytest

from scripts import run_openloop_pilot as pilot

ROOT = Path(__file__).resolve().parents[2]
SIBLINGS = ["run_leak_checks", "det_step_parity", "gpu_step_shape_spread", "run_d2_pilot_stats"]
# the siblings that import the pilot (run_d2_pilot_stats imports nothing from it)
IMPORTERS = {"run_leak_checks", "det_step_parity", "gpu_step_shape_spread"}


def pilot_aliases(tree: ast.AST) -> set[str]:
    """The names ``from scripts import run_openloop_pilot [as x]`` binds; the only import form recognised."""
    return {
        a.asname or a.name
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom) and n.module == "scripts"
        for a in n.names
        if a.name == "run_openloop_pilot"
    }


def mismatches(source: str, module) -> list[str]:
    """Each reference to ``module`` (imported from scripts as run_openloop_pilot) in ``source`` that does not
    resolve, or a call to it that does not bind to the callee's signature."""
    tree = ast.parse(source)
    aliases = pilot_aliases(tree)
    bad = []
    for n in ast.walk(tree):
        named = isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in aliases
        if named and not hasattr(module, n.attr):
            bad.append(f"line {n.lineno}: pilot.{n.attr} does not exist")
        if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)):
            continue
        f = n.func
        if not (isinstance(f.value, ast.Name) and f.value.id in aliases and hasattr(module, f.attr)):
            continue
        if any(isinstance(a, ast.Starred) for a in n.args) or any(k.arg is None for k in n.keywords):
            continue
        try:
            inspect.signature(getattr(module, f.attr)).bind(*n.args, **{k.arg: k for k in n.keywords})
        except TypeError as exc:
            bad.append(f"line {n.lineno}: pilot.{f.attr}: {exc}")
    return bad


@pytest.mark.parametrize("name", SIBLINGS)
def test_sibling_imports_and_matches_the_pilot(name):
    importlib.import_module(f"scripts.{name}")  # each guards its main behind __name__
    source = (ROOT / "scripts" / f"{name}.py").read_text(encoding="utf-8")
    # a sibling that changes its import form would otherwise drop out of coverage silently
    assert bool(pilot_aliases(ast.parse(source))) == (name in IMPORTERS)
    assert mismatches(source, pilot) == []


def test_a_removed_name_and_a_wrong_arity_are_caught():
    source = (
        "from scripts import run_openloop_pilot as pilot\n"
        "pilot.no_such_name\n"
        "pilot.front_end(1, 2, 3, 4)\n"
        "pilot.front_end(1, 2, 3, 4, 5)\n"
    )
    bad = mismatches(source, pilot)
    assert len(bad) == 2
    assert bad[0].startswith("line 2: pilot.no_such_name")
    assert bad[1].startswith("line 3: pilot.front_end")
    assert mismatches(source, pilot) == bad
