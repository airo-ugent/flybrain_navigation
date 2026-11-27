# sim/: simulator side

The twin import and the WP0 simulator spike (docs/06 sections 2.1, 3.2 and 8). Nothing here is imported
by `flybrain/`. The plan for the spike, with what each script measures and the numbers it is compared
against, is [docs/decisions/wp0-simulator-spike-plan.md](../docs/decisions/wp0-simulator-spike-plan.md).

**Licence.** The PI accepted the NVIDIA Omniverse licence for this research use on 2026-10-07
(docs/decisions/wp0-simulator-pair.md). The operator sets `OMNI_KIT_ACCEPT_EULA=YES` when launching the
spike (`scripts/run_spike.sh` does); every spike script still refuses to start without the variable
(exit status 3), and none of them sets it.

## Layout

| Path | Runs in | What |
|---|---|---|
| `twin_import/check_twin.py` | project env | counts links, joints and mimic joints, converts the mimic table to USD units, resolves mesh references, lists sensor frames, checks the four base fisheyes against docs/05 section 2.1; report to `out/twin_report.json` |
| `twin_import/urdf_model.py`, `frames.py`, `mimic_units.py`, `camera_model.py`, `reference.py` | both | URDF reading and zero-pose kinematics, mimic unit conversion, the OpenCV fisheye model, the docs/05 reference values (numpy and stdlib only) |
| `twin_import/usd_fix.py` | Isaac Lab env | rewrites the converted USD's mimic gearing in USD units and zeroes follower drives (needs `pxr`, after app start) |
| `spike/s1_headless_render.py` ... `s5_raycast_64env.py` | Isaac Lab env | the five spike checks, each leaving with an explicit exit status |
| `spike/_common.py` | both | preflight (licence, one GPU), app start on the one GPU, GPU memory monitor, result file, hard exit with the real status |
| `spike/fisheye_measure.py` | both | field-limit and marker measurements, unit-tested on synthetic renders |
| `spike/log_result.py` | project env | logs a spike's `result.json` to MLflow with a run card; draws the fisheye figure (light and dark) |
| `tests/` | project env | `uv run --frozen python -m pytest sim/tests` |

## Simulator environment (installed 2026-10-07)

Outside git, under `~/data/flybrain/sim/` (1.2 TB free on the NVMe after the install):

| Item | Value |
|---|---|
| Isaac Lab source | `~/data/flybrain/sim/isaaclab-3.0`, tag `v3.0.0-EA`, commit `ae37b028ea415c91ea2bc32609efcd759ed2b974` (2026-09-16), `VERSION` 3.0.0 |
| Install command | `uv sync --frozen --python 3.12 --extra isaacsim` in the clone (Isaac Lab's own `uv.lock`, sha256 `98570361a2f86abc...`), through `scripts/polite_run.sh -c 8 -m 32G -t isaac-install`, log `~/data/flybrain/logs/isaac-install.log`; 278 packages prepared in 2 min 26 s, exit 0 |
| Environment | `~/data/flybrain/sim/isaaclab-3.0/.venv`, 29 GB, 280 packages; uv cache `~/data/flybrain/cache/uv` (hard-linked into the venv) |
| Python | 3.12.15 (uv-managed) |
| Isaac Sim | `isaacsim[all,extscache]==6.1.0.0`: 25 `isaacsim*` wheels at 6.1.0.0 from https://pypi.nvidia.com; the wheel's `VERSION` file reads `6.1.0-rc.26+release.49347.2d230af4.gl` |
| Kit, USD | Kit 110.3.0 (`110.3.0+feature.371399.00c488ae.gl`), USD 25.11 (from `kit/kernel/config/kit-core.json`) |
| Isaac Lab packages | isaaclab 17.0.2, isaaclab-physx 6.0.0, isaaclab-newton 5.4.1, isaaclab-tasks 18.0.1, isaaclab-rl 0.16.3, isaaclab-assets 0.7.1, isaaclab-ov 2.2.0, isaaclab-visualizers 1.8.0, isaaclab-contrib 2.0.1, isaaclab-experimental 0.2.1, isaaclab-ppisp 0.3.1, isaaclab-tasks-experimental 0.0.1 (editable from the clone) |
| torch | 2.11.0+cu128, torchvision 0.26.0+cu128, torchaudio 2.11.0+cu128 (Isaac Lab's lock takes the CUDA 12.8 build on x86_64; this repo's own env has torch 2.14.1) |
| Others | warp-lang 1.16.0, newton 1.5.2, numpy 2.5.1, scipy 1.17.0, usd-exchange 2.3.0, opencv-python-headless-noffmpeg 4.14.0.94rc1, nvidia-cuda-runtime-cu12 12.8.90, omniverseclient 2.72.3, gymnasium 1.3.0, rsl-rl-lib 5.4.1 |
| Driver | 580.159.04 on 2 x RTX PRO 6000 Blackwell (97.9 GB each); not in any blocked range of Kit's `driver-requirements.json` (read from the file, not run) |

The install was verified only by listing packages and reading files; nothing from it was imported or
run. The full list is reproducible with
`uv pip list --python ~/data/flybrain/sim/isaaclab-3.0/.venv/bin/python`.

## Twin URDF

`sim/assets/base/base.urdf` is the navigating base with its sensors: the four swerve modules, the
bumpers, the four base fisheyes, the two safety scanners, the sonar ring, the bumper switches and the
floor localiser. Collision geometry is primitive; there are no visual meshes. It has 68 links and 67
joints (39 fixed, 8 revolute, 12 prismatic, 8 continuous), 8 mimic joints led by the 8 bumper slides,
20 driven joints and 31 sensors (39 frames with the camera origin and optical frames).

```bash
uv run --frozen python -m sim.twin_import.check_twin   # checks it against docs/05; report in out/
```

## Running the spike (after the licence and a GPU window)

```bash
export OMNI_KIT_ACCEPT_EULA=YES            # only after the PI has accepted the licence for UGent
PY=~/data/flybrain/sim/isaaclab-3.0/.venv/bin/python
cd ~/code/flybrain_navigation
scripts/polite_run.sh -g 1 -t spike-s1 -- $PY sim/spike/s1_headless_render.py
# then s2 (single, tiled), s3 (--no_fix, then fixed), s4 (room, --second, --second --stage building), s5
uv run --frozen python -m sim.spike.log_result ~/data/flybrain/sim/spike_results/<spike>/<run>/result.json
```

Results go to `~/data/flybrain/sim/spike_results/<spike>/<run>/result.json` with any saved frames;
`log_result` logs them to MLflow (experiment `WP0-sim-spike`) and writes figures to
`data/figures/wp0-sim-spike/<run>/`. Exit status: 0 pass, 1 a check failed, 2 an exception,
3 preflight refused.

First runs (2026-10-07, GPU 0): every spike passes after four script fixes; the numbers, the fixes
and what stays [verify] are in section 6 of the plan record. Two Isaac Lab 3.0 behaviours the scripts
rely on: a camera renders only when its data is read (`Camera.update` alone does not), and the RTX
lidar needs the Kit extension `isaacsim.sensors.experimental.rtx` enabled and `app.update()` pumped
each frame headless. URDF importer 3.0 writes mimic joints as `NewtonMimicAPI` with the SI multiplier
unchanged; `twin_import/usd_fix.py` rewrites it in USD units.
