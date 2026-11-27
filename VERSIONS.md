# VERSIONS

Pinned stack (docs/06 principle 2). Once this file exists it replaces docs/02 as the source of truth
for versions. Python packages are pinned by `uv.lock`; images are referenced by digest.

Workstation facts are from `docs/decisions/wp0-workstation-record.md` (recorded 2026-10-07).

| Item | Version | Status | Source or note |
|---|---|---|---|
| Host OS | Ubuntu 24.04.4 LTS, kernel 7.0.0-31 | pinned (observed) | workstation `mammoet` |
| NVIDIA driver | 580.159.04 | pinned (observed) | |
| CUDA (driver) | 13.0 | pinned (observed) | as reported by the driver |
| CUDA SDK | 13.1.1 (`/usr/local/cuda`) | pinned (observed) | |
| Python | 3.12.3 | pinned (observed) | system interpreter; the project environment is built by uv |
| uv | 0.12.23 | pinned (observed) | user install |
| GeNN | 5.4.0 | planned, not yet pinned | supports compute capability 12.0 and CUDA 13 (docs/02 section 4) |
| flyvis release | not yet pinned | not yet pinned | fixed in WP3 together with the ensemble members |
| flyvis ensemble checksum | not yet pinned | not yet pinned | SHA-256 recorded with the input map (docs/05) |
| Simulator (Isaac Sim and Isaac Lab pair) | not yet pinned | not yet pinned | settled by the WP0 spike (docs/02 section 4, simulator chain) |
| JetPack | not yet pinned | not yet pinned | research-computer chain (docs/02 section 4) |
| ROS 2 | not yet pinned | not yet pinned | follows JetPack and the simulator bridge |
