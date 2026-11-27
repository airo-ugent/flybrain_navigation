# WP0 record: simulator route for the spike (Isaac Sim and Isaac Lab)

Status: desk research, 2026-10-07 (docs/06 section 8, simulator spike; docs/06 section 3.2 and
docs/02 section 4 table). Nothing installed, nothing run on a GPU. This record proposes a route; the
pair is pinned only after the spike (docs/06 section 9, item 3). Items not checked on this machine or
in a primary source are marked [verify].

## 1. What the sources say today

### 1.1 Releases and pairing

| Item | Fact | Source |
|---|---|---|
| Isaac Sim 6.0.1 | GA, tagged 2026-06-22 | GitHub API, `isaac-sim/IsaacSim` releases |
| Isaac Sim 6.1.0 | GA, tagged 2026-09-10 (7.0.0a1 pre-release since 2026-09-18) | same |
| Isaac Lab v3.0.0-beta2 | 2026-06-17, "compatible with the latest release of Isaac Sim 6.0"; Docker image pinned to 6.0.0 | release notes, `isaac-sim/IsaacLab` |
| Isaac Lab v3.0.0-beta2.patch1 | 2026-07-02, "an update to support Isaac Sim 6.0.1"; its `isaacsim` extra pins `isaacsim[all,extscache]==6.0.1.0`, torch 2.10.0 | release notes; `source/isaaclab/setup.py` at the tag |
| Isaac Lab v3.0.0-EA | 2026-09-16, "built for **Isaac Sim 6.1**, Python 3.12, PyTorch 2.11, NVIDIA Warp 1.16, and Newton 1.5.2"; "Full Isaac Sim workflows require Isaac Sim 6.1"; pins `isaacsim[all,extscache]==6.1.0.0` | release notes; root `pyproject.toml` at the tag |
| Isaac Lab 3.0 GA | not released on 2026-10-07. EA notes: "From Early Access to General Availability, the `release/3.0.0` branch will focus only on bug fixes, stability, compatibility, and documentation improvements. General Availability is targeted toward the end of October 2026." | v3.0.0-EA release notes |
| Isaac Lab wheels on pypi.nvidia.com | `isaaclab` 2.3.0 to 2.3.2.post1 (cp311), 3.0.0b2, 3.0.0b2.post1, 3.0.0rc1 (py3-none-any). No 3.0.0 final yet | https://pypi.nvidia.com/isaaclab/ |
| Isaac Lab 2.3.x | 2.3.0 (2025-10-28) to 2.3.2 (2026-02-02), on Isaac Sim 5.1; the 2.3 wheels are cp311 | releases; pip index |

Consequence for the plan's rule (docs/06 section 3.2): "Isaac Lab 3.0 on Isaac Sim 6.0.1" exists only as
the beta (v3.0.0-beta2.patch1, wheel 3.0.0b2.post1). Every later 3.0 build (EA, rc1, the coming GA)
targets 6.1, and the 3.0 docs state "Isaac Sim 5.1 and older are not supported. Use Isaac Sim 6.1 with
Python 3.12." Fixes after July 2026 land only on the 6.1 line.

### 1.2 Pip install, Python, index, EULA, disk, headless

- Both 6.0.1 and 6.1.0 install from pip, Python 3.12 only, from `https://pypi.nvidia.com` as an extra
  index: `pip install isaacsim[all,extscache]==6.0.1.0 --extra-index-url https://pypi.nvidia.com` (and
  `==6.1.0.0`). Linux needs GLIBC 2.35+ (wheels are `manylinux_2_35_x86_64`); mammoet has GLIBC 2.39,
  Ubuntu 24.04, x86_64. All `isaacsim*` wheels exist on the index for both versions (checked).
- Torch: Isaac Sim docs give torch 2.11.0 from `download.pytorch.org/whl/cu128` or `cu130` for both
  6.0.1 and 6.1; the Isaac Lab beta2.patch1 docs pin torch 2.10.0 cu128 on x86_64; Isaac Lab EA pins
  torch 2.11.0 (CUDA 13.0 build needs driver 580.65.06 or newer; mammoet has 580.159.04).
- EULA: the variable is `OMNI_KIT_ACCEPT_EULA=YES` (first import otherwise prompts). Isaac Lab's Docker
  files set `ACCEPT_EULA=Y` by default in `docker/.env.base` (both tags), so the container route also
  accepts silently. docs/06 section 7 requires the PI to read and accept the Omniverse licence for UGent
  before any headless run.
- Disk: the sum of the Content-Length of all 27 `isaacsim*` x86_64 wheels is 8.42 GB for 6.0.1.0 and
  8.48 GB for 6.1.0.0 (download size, measured with HEAD requests). Installed size, torch (a few GB),
  the uv cache and Kit's shader and extension caches come on top: plan about 40 GB of NVMe per pair
  [verify: installed size]. The Isaac Sim minimum is "50GB SSD". The first run of each experience file
  pulls extensions and "can take upwards of 10 minutes"; assets are fetched online ("An Internet
  connection is required to access Isaac Sim assets online").
- Headless without a display: Isaac Lab 3.0 removed `--headless`; a run is fully headless when no
  visualizer is configured ("omit visualizers for fully headless runs", beta2 notes); the Isaac Sim pip
  docs give `isaacsim isaacsim.exp.full.streaming --no-window` for a windowless app. Rendering uses
  Vulkan, not X: mammoet has `/usr/share/vulkan/icd.d/nvidia_icd.json`, `libnvidia-gl-580`
  580.159.04 and the GLVND EGL vendor file, and `DISPLAY` is unset in SSH sessions. Headless RTX
  rendering on this machine is [verify: first spike step].
- Driver: Isaac Sim 6.0.1 and 6.1.0 list 595.58.03 as the tested Linux driver ("Isaac Sim was tested on
  these driver versions"); Isaac Lab 3.0 recommends 580.95.05 or later. mammoet runs 580.159.04, which
  meets Isaac Lab's line but is below Isaac Sim's tested driver [verify: compatibility checker on
  580.159.04]. Upgrading the driver needs an admin and restarts the other user's vLLM server, so it is
  not proposed.

### 1.3 Fisheye in tiled cameras

- The RTX renderer supports OpenCV pinhole and OpenCV fisheye lens distortion natively through the
  `OmniLensDistortionOpenCvFisheyeAPI` USD schema since Isaac Sim 5.0; the older
  `fisheyePolynomial`-approximation APIs are deprecated (Isaac Sim 6.0 and 6.1 camera sensor docs,
  standalone example `camera_opencv_fisheye.py`). A 5.0 forum report found renders not matching
  `cv2.projectPoints` because `imageSize` was not authored; NVIDIA confirmed and fixed it in 5.1.
- Isaac Lab v3.0.0-EA (and `release/3.0.0`) adds `OpenCvFisheyeDistortionCfg` (`fx, fy, cx, cy,
  image_size, k1..k4`) on `PinholeCameraCfg.distortion`; it authors the schema above "which the
  renderer honors natively. The Newton renderer does not yet apply this model." `TiledCamera` has been
  folded into `Camera`, which renders clones as tiles (beta2 notes; `concepts/sensors/camera.rst`).
- Isaac Lab v3.0.0-beta2.patch1 (Isaac Sim 6.0.1) and v2.3.2 (5.1) have no OpenCV distortion config:
  only `FisheyeCameraCfg` with the USD projection types `fisheyePolynomial`, `fisheyeSpherical`,
  `fisheyeKannalaBrandtK3`, `fisheyeRadTanThinPrism`. On those releases the OpenCV fisheye model needs
  the schema applied to the spawned camera prims by our own spawner code [verify: tiled render products
  honour the lens-distortion schema on 6.0.1].
- The 90.1 deg field limit seen by the platform simulator on 6.0.1 (docs/06 section 3.2) is not
  documented by NVIDIA for either release [verify: measure on the pinned release].
- Known issue in 3.0 (`refs/issues.rst`): RTX camera data are "not refreshed" immediately after a
  reset; no workaround. The sampler must drop the first frame after a reset [verify].

### 1.4 GPU memory, four tiled cameras and 64 environments

No NVIDIA figure exists for this configuration. Sources: Isaac Lab requires 16 GB VRAM "(additional
VRAM may be required for rendering workflows)"; Isaac Sim lists 16 GB minimum and 48 GB ideal and warns
that under 16 GB "may be insufficient to run a complex scene rendering more than 16MP per frame";
Isaac Lab's camera page (2.3.x) recommends "512 cameras in the scene on RTX 4090 GPUs or similar"
(24 GB); the platform simulator's single sensor render peaked at 5.9 GB on 6.0.1 (docs/02).

Estimate [verify: measure]: 4 cameras x 64 environments = 256 tiles in four render products. At the
240 x 150 sampler size that is 9.2 MP per frame; at 480 x 300, 36.9 MP. Kit and the RTX renderer take
roughly 4 to 6 GB at start, PhysX GPU buffers about 1 to 2 GB, RGB and depth buffers under 0.5 GB,
render targets a few GB at the larger size. Expected total 8 to 16 GB, inside the 24 GB working limit
of docs/decisions/wp0-workstation-record.md and the about 31 GB free per card measured today
(nvidia-smi: 31,021 and 30,894 MiB free). Mitigations if it does not fit: render at 240 x 150, RGB
only, fewer environments, or the RTX Minimal / `simple_shading_*` presets (3.0 only).

GPU pinning: `CUDA_VISIBLE_DEVICES` masks CUDA, but Kit's Vulkan renderer may use every GPU unless
told otherwise. Isaac Lab EA's launcher sets `--/renderer/multiGpu/activeCudaGpus=<id>,` only when
`multi_gpu` is False; pass it explicitly, plus `--/renderer/multiGpu/enabled=false` [verify: both keys
on the pinned release; check with nvidia-smi that only one card gains memory].

## 2. Recommendation for the WP0 spike

Route: **pip (uv) on the host, no container, Isaac Sim 6.1.0 with Isaac Lab 3.0 (EA tag now, the GA
tag when it lands, expected end of October 2026)**, CUDA 13.0 torch build, one GPU. A one-day side
check of Isaac Sim 6.0.1 with Isaac Lab 3.0.0-beta2.patch1 only if the PI wants parity with the
platform simulator. Fallback 5.1 with Isaac Lab 2.3.2 stays on paper.

Reasons: (a) the plan's literal rule picks 6.0.1, but on 6.0.1 "Isaac Lab 3.0" is a frozen beta with
no further fixes, while 3.0 GA will be 6.1 only; (b) the OpenCV fisheye config the eyes need exists in
Isaac Lab only on the 6.1 line; (c) Isaac Sim 6.1.0 is GA; (d) pip avoids the docker group, and Isaac
Lab 3.0 is built around `uv`, which is the project's tool; (e) the 6.0.1 ZED extension is outside the
pipeline (docs/06 table). The 6.0.1 problems the plan lists (fisheye field, one RTX lidar per stage,
mimic joints) are re-checked on 6.1 in the spike (docs/06 section 9, item 3).

### 2.1 Commands (after the PI's EULA decision; GPU steps after GPU use is approved)

Environment and source live outside the repository, under `~/data/flybrain/` (not in git).

```bash
export PATH=$HOME/.local/bin:$PATH
export UV_CACHE_DIR=$HOME/data/flybrain/cache/uv            # keep the ~9 GB download cache in one place
mkdir -p ~/data/flybrain/sim && cd ~/data/flybrain/sim

# Isaac Lab 3.0 source at the EA tag (replace with the GA tag when released)
git clone --branch v3.0.0-EA https://github.com/isaac-sim/IsaacLab.git isaaclab-3.0

# Install, detached (download and resolve exceed 10 min); uv sync builds .venv in the clone.
# The extra "isaacsim" pins isaacsim[all,extscache]==6.1.0.0 (EA pyproject.toml).
cd ~/code/flybrain_navigation
scripts/polite_run.sh -t isaac-install -- bash -c \
  'cd ~/data/flybrain/sim/isaaclab-3.0 && uv sync --extra isaacsim'
```

Alternative to the clone (wheel only), into a dedicated venv:

```bash
uv venv --python 3.12 ~/data/flybrain/sim/env-is61
. ~/data/flybrain/sim/env-is61/bin/activate
uv pip install "isaaclab[isaacsim]==3.0.0rc1" \
  --overrides "https://raw.githubusercontent.com/isaac-sim/IsaacLab/v3.0.0-EA/tools/wheel_builder/uv-overrides.txt" \
  --extra-index-url https://pypi.nvidia.com
```

First checks, in order (GPU 0 or 1, whichever has more free memory; each under 24 GB):

```bash
export OMNI_KIT_ACCEPT_EULA=YES          # only after the PI has accepted the licence for UGent
cd ~/code/flybrain_navigation
# 1. empty stage, headless, one GPU (first run pulls extensions: launch detached)
scripts/polite_run.sh -g 1 -t isaac-smoke -- bash -c 'cd ~/data/flybrain/sim/isaaclab-3.0 && \
  uv run --extra isaacsim python scripts/tutorials/00_sim/create_empty.py \
  --kit_args "--/renderer/multiGpu/enabled=false --/renderer/multiGpu/activeCudaGpus=0,"'
# 2. stock camera task, then throughput benchmark
scripts/polite_run.sh -g 1 -t isaac-cam -- bash -c 'cd ~/data/flybrain/sim/isaaclab-3.0 && \
  uv run --extra isaacsim isaaclab benchmark runtime --task Isaac-Cartpole-RGB-Camera-Direct-v0 --num_envs 64'
#    [verify: task name and flags in the EA CLI]
```

Then, in `sim/` code (later task): one `Camera` with `OpenCvFisheyeDistortionCfg` set from docs/02
(f = 460 px, principal point (960, 600), k = 0.07, 0.0061, -0.0018, -0.00037, scaled to the render
size), rendered headless; measure the field limit off the boresight; then four cameras x 64
environments, logging peak memory with `nvidia-smi --query-gpu=memory.used -l 1`.

### 2.2 What the PI must do first

1. Read and accept the NVIDIA Omniverse licence (Isaac Sim additional software and materials terms)
   for UGent, and record the date here. Until then no `OMNI_KIT_ACCEPT_EULA=YES`, no Isaac Sim import.
2. Approve GPU use for the spike (this sprint is CPU only) and confirm with the vLLM user that a few
   runs of up to 24 GB on one card are acceptable.
3. Decide 6.1 versus the plan's literal 6.0.1 preference (open decision 1 below).
4. Docker group: not needed for this route. Only if the container route is wanted (images by digest,
   docs/06 section 3.2): an admin runs `sudo usermod -aG docker fwyffels`; note that docker group
   membership is root-equivalent on a shared machine, and the Isaac Lab container sets
   `ACCEPT_EULA=Y` by default.

## 3. Risks

| Risk | Effect | Handling |
|---|---|---|
| Isaac Lab 3.0 GA slips past end of October | spike runs on EA or rc1, pin changes later | pin EA by commit for the spike; re-pin on GA; the EA branch takes only fixes |
| Driver 580.159.04 below Isaac Sim's tested 595.58.03 | start-up failure or render faults | compatibility checker first; driver change needs admin and the other user's consent |
| Renderer spreads over both GPUs | memory on the vLLM card | explicit multiGpu settings; watch nvidia-smi on both cards |
| Free GPU memory changes (vLLM is resident) | out-of-memory mid-run | polite_run prints free memory; stop if under about 26 GB free |
| OpenCV fisheye field or model mismatch on 6.1 | eye sampler error | project a checkerboard and compare with `cv2.fisheye.projectPoints`; measure the field limit |
| Stale camera frame after reset (3.0 known issue) | wrong first observation per episode | drop or re-render the first frame after a reset |
| pip install not a pinned image | weaker reproducibility than "image by digest" (docs/06) | `uv.lock` plus the wheel hashes; container later if the docker group is granted |
| First run downloads extensions and assets online | slow first start, network dependence | detached first run; caches on NVMe |
| Isaac Sim 6.0.1 parity with the platform simulator lost | ZED extension and platform scenes not reusable directly | neither is in the pipeline (docs/06 table) |

## 4. Open decisions for the PI

1. Simulator pair: 6.1.0 with Isaac Lab 3.0 (recommended) or the plan's literal 6.0.1 with Isaac Lab
   3.0.0-beta2.patch1. This changes the docs/06 section 3.2 table and the docs/02 software rows by a
   dated amendment.
2. Install route: pip with uv on the host (recommended, no admin) or container by digest (needs the
   docker group).
3. Licence acceptance for UGent (who signs, date).
4. GPU use for the spike and the agreement with the vLLM user.

## Sources

- Isaac Lab releases: https://github.com/isaac-sim/IsaacLab/releases (and the GitHub API
  `repos/isaac-sim/IsaacLab/releases`, read 2026-10-07)
- Isaac Sim releases: GitHub API `repos/isaac-sim/IsaacSim/releases`, read 2026-10-07
- Isaac Lab 3.0 installation: https://isaac-sim.github.io/IsaacLab/release/3.0.0/source/setup/installation/index.html
- Isaac Lab beta2.patch1 pip installation: https://github.com/isaac-sim/IsaacLab/blob/v3.0.0-beta2.patch1/docs/source/setup/installation/pip_installation.rst
- Isaac Lab EA pins: https://github.com/isaac-sim/IsaacLab/blob/v3.0.0-EA/pyproject.toml,
  https://github.com/isaac-sim/IsaacLab/blob/v3.0.0-EA/tools/wheel_builder/uv-overrides.txt,
  https://github.com/isaac-sim/IsaacLab/blob/v3.0.0-EA/docker/.env.base
- Isaac Lab EA camera config: https://github.com/isaac-sim/IsaacLab/blob/v3.0.0-EA/source/isaaclab/isaaclab/sim/spawners/sensors/sensors_cfg.py
- Isaac Lab EA launcher GPU selection: https://github.com/isaac-sim/IsaacLab/blob/v3.0.0-EA/source/isaaclab/isaaclab/app/app_launcher.py
- Isaac Lab 3.0 known issues: https://github.com/isaac-sim/IsaacLab/blob/release/3.0.0/docs/source/refs/issues.rst
- Isaac Lab camera guidance (2.3.2): https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/docs/source/overview/core-concepts/sensors/camera.rst
- Isaac Sim pip install 6.0.1: https://docs.isaacsim.omniverse.nvidia.com/6.0.1/installation/install_python.html
- Isaac Sim pip install 6.1.0: https://docs.isaacsim.omniverse.nvidia.com/6.1.0/installation/install_python.html
- Isaac Sim requirements: https://docs.isaacsim.omniverse.nvidia.com/6.0.1/installation/requirements.html,
  https://docs.isaacsim.omniverse.nvidia.com/6.1.0/installation/requirements.html
- Isaac Sim camera sensors (lens distortion): https://docs.isaacsim.omniverse.nvidia.com/6.0.0/sensors/isaacsim_sensors_camera.html,
  https://docs.isaacsim.omniverse.nvidia.com/6.1.0/sensors/isaacsim_sensors_camera.html
- OpenCV fisheye mismatch report: https://forums.developer.nvidia.com/t/isaac-sim-opencv-fisheye-lens-distortion-model-is-not-consistent-with-opencvs-projectpoints/340384
- NVIDIA pip index: https://pypi.nvidia.com/isaacsim/ , https://pypi.nvidia.com/isaaclab/
