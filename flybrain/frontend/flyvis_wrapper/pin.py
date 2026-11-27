"""Pinned flyvis release, ensemble and member (docs/06 section 2.1, docs/decisions/wp1-flyvis-pin.md).

A mismatching checksum stops the load (docs/04 section 1: the front end is frozen and hashed).
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = REPO_ROOT / "data"

FLYVIS_VERSION = "1.2.0"
FLYVIS_RELEASE = "v1.2.0"
FLYVIS_COMMIT = "92b3845cc426dd309a1a0e1b3890156c42e14021"

# SHA-256 of results_pretrained_models.zip, from data/manifests/flyvis.yaml (matches the upstream hash).
ENSEMBLE_ARCHIVE = "results_pretrained_models.zip"
ENSEMBLE_SHA256 = "71c78d4070556a536b13b23ee3139cd2788aa2a9d07d430a223b4edead281db1"

# Member used: flow/0000/000, the model upstream's own examples load (NetworkView("flow/0000/000")).
ENSEMBLE_NAME = "flow/0000"
MEMBER_ID = "000"
MEMBER_CHECKPOINT = "best_chkpt"
MEMBER_CHECKPOINT_SHA256 = "d8a57a022aa18ca338599be713af9db29b89cde4b00098ffe42b78f0d583e46a"
MEMBER_META_SHA256 = "2aa8a9505324c82bbb4011ee2f7c375b5f8b1bddde1a5281e038baecf91fc5dd"

# Native step: the integration step the ensemble was trained at (task.dataset.dt in the member's
# _meta.yaml; flyvis warns above 1/50 s). Checked against the meta file at load.
NATIVE_DT_S = 0.02

# Lattice: hexagonal, extent 15, 721 columns (docs/06), 5.8 deg between neighbouring columns
# (flyvis omm_width, as used by its moving-edge stimuli).
EXTENT = 15
N_COLUMNS = 3 * EXTENT * (EXTENT + 1) + 1
INTER_COLUMN_DEG = 5.8

RAW_DIR = DATA_ROOT / "raw" / "flyvis" / FLYVIS_RELEASE
DERIVED_DIR = DATA_ROOT / "derived" / "flyvis" / FLYVIS_RELEASE
CACHE_DIR = DATA_ROOT / "frontend_cache" / "flyvis" / FLYVIS_RELEASE
MEMBER_DIR = DERIVED_DIR / "results" / ENSEMBLE_NAME / MEMBER_ID
