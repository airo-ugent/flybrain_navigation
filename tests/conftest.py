"""Shared fixtures for all test tiers (docs/06 section 5)."""

from __future__ import annotations

import pytest

from flybrain.config import RunConfig


@pytest.fixture
def run_config() -> RunConfig:
    return RunConfig(run_id="test-0001", paper="A", experiment="E1", seed=7, engine="torch_csr", dt=0.1)
