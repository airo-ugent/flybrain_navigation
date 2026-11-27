"""Every spike script refuses to start (exit 3) while the Omniverse licence is not accepted.

The scripts are run with this environment's Python and without OMNI_KIT_ACCEPT_EULA, so preflight
must stop them before any Isaac Lab or Isaac Sim import (which would fail here with exit 1).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

SPIKE = Path(__file__).resolve().parents[1] / "spike"
SCRIPTS = sorted(SPIKE.glob("s[0-9]_*.py"))


def test_five_spike_scripts():
    assert len(SCRIPTS) == 5


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_refuses_without_licence(script):
    env = {k: v for k, v in os.environ.items() if k != "OMNI_KIT_ACCEPT_EULA"}
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 3, proc.stderr[-2000:]
    assert "licence" in proc.stderr
