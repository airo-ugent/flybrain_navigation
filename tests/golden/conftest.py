"""Golden tier: eye sampler, flyvis wrapper, optic-lobe units, stimuli (docs/06 section 5).

Goldens change only through a regeneration flag in a reviewed pull request.
"""

from __future__ import annotations

import os

import pytest


@pytest.fixture
def regenerate_goldens() -> bool:
    return os.environ.get("FLYBRAIN_REGENERATE_GOLDENS") == "1"
