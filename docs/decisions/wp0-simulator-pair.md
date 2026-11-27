# WP0 decision: simulator pair

Decided by the PI on 2026-10-07 on the basis of docs/decisions/wp0-simulator-route.md.

**Pair.** Isaac Sim 6.1.0 with Isaac Lab 3.0 (the v3.0.0-EA tag now, re-pinned to the GA tag when it
lands, expected end of October 2026). Installed with uv on the host under `~/data/flybrain/sim/`, no
container, no Docker group. Python 3.12.

**Amendment.** This replaces the docs/06 section 3.2 preference for Isaac Sim 6.0.1 and the docs/02
section 4 software rows (dated amendment; the plan documents themselves are revised by the PI). Reason:
Isaac Lab 3.0 on 6.0.1 exists only as a frozen beta without the OpenCV fisheye camera setting; every
later 3.0 build targets 6.1. Isaac Sim 5.1 with Isaac Lab 2.3.x stays the fallback on paper. The platform
simulator's 6.0.1 findings (fisheye field limit, one RTX lidar per large stage, render nondeterminism,
mimic joints) are re-checked on 6.1 in the spike, as docs/06 section 8 requires.

**Licence.** The PI confirmed on 2026-10-07 that the NVIDIA Omniverse licence is acceptable for this
research use, so `OMNI_KIT_ACCEPT_EULA=YES` may be set for the spike and later runs (docs/06 section 8
checklist item closed). GPU use for the spike is up to 24 GB on one card, and the spike starts only when
that much is free (both cards were at about 7 GB free when the decision was taken).
