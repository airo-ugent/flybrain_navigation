"""GPU tier: self-hosted runner, nightly (docs/06 section 5). Skipped unless FLYBRAIN_GPU_TESTS=1."""

from __future__ import annotations

import os

import pytest


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.environ.get("FLYBRAIN_GPU_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="GPU tier; set FLYBRAIN_GPU_TESTS=1 on the self-hosted runner")
    for item in items:
        if "tests/gpu" in str(item.fspath):
            item.add_marker(skip)
