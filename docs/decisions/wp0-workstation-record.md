# WP0 record: the simulation workstation (mammoet)

Status: recorded 2026-10-07 (docs/06 section 8, third checklist item). Facts, not decisions; the
simulator pair and the storage location are separate records.

## Machine

| Item | Value | Note |
|---|---|---|
| Host | `mammoet`, Ubuntu 24.04.4 LTS, kernel 7.0.0-31 | shared workstation, about 20 user sessions |
| CPU | AMD Ryzen Threadripper 9970X, 32 cores, 64 threads | docs/02 [verify: model 9970X] is confirmed |
| RAM | 251 GB (173 GB available at recording; 77 GB used by other users) | |
| GPUs | 2 x NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 96 GB each | the plan assumed one card |
| Driver, CUDA | 580.159.04, CUDA 13.0 (driver), CUDA SDK 13.1.1 under `/usr/local/cuda` | GeNN 5.4.0 supports compute capability 12.0 and CUDA 13 |
| Disk, fast | NVMe root volume, 3.7 TB, 1.3 TB free (shared) | active working set only |
| Disk, bulk | WD Ultrastar 16 TB HDD (`/dev/sda`, 14.6 TiB), GPT with only a Windows reserved partition, no filesystem, not mounted | needs root once: partition, ext4, mount at `/data`; see below |
| Other | a second 3.7 TB NVMe holds a Windows installation (NTFS), not used | |
| Docker | installed, but `fwyffels` is not in the `docker` group | an admin adds the group, or `sudo usermod -aG docker fwyffels` with the PI's password |
| Tools | uv 0.12.23 (user install), git-lfs, tmux, htop, nvtop, btop, Python 3.12.3 | no system torch |

## Load from other users at recording time

A vLLM inference server (another user's) holds about 66 GB on each GPU, with 0% utilisation while idle
and about 100% CPU on a few threads. About 31 GB of GPU memory is free per card. Load average was
about 2 on 64 threads. This can change at any time, so every run of ours is capped (below).

## Sharing rules for this project (design)

- Runs go through `scripts/polite_run.sh`: a per-user cgroup scope (works without sudo, verified)
  with a CPU quota of 16 cores and a memory cap of 64 GB by default, `nice 10`, and one GPU chosen
  by `CUDA_VISIBLE_DEVICES`. GPU work keeps under about 24 GB per card while the other user's server
  is resident; GPU memory is not reservable, so a run checks free memory first.
- CPU-first: E1's Brian2 reference, the ladder generators, graph reports, ridge fits and the CPU
  tests never touch a GPU. GPU goes to GeNN and torch_csr qRTF measurements, flyvis and the simulator.
- Exclusive GPU windows for the Paper A main runs (docs/04 section 3.2) must be agreed with the other
  users; the plan's 1,860 GPU-hours on one card around the clock cannot be assumed on this machine.
- Storage: `~/data/flybrain/` on the root NVMe for WP0 and WP1 (connectome data, flyvis, graphs,
  well under 1 TB). The docs/04 section 3.5 figure of 20 TB is not taken (PI, 2026-10-07); the lean
  budget below applies. The bulk HDD covers it once mounted: recordings, caches and states go to
  `/data/flybrain/` on the HDD (sequential I/O, fine for streams and caches); the NVMe keeps only
  the connectome tables, graphs and the run currently executing. No disk purchase is needed.
- Long runs are launched with `scripts/polite_run.sh -t NAME`, which puts them in a detached tmux
  session with a log under `~/data/flybrain/logs/`, so an SSH drop does not kill them. Claude Code
  sessions on this machine also run inside tmux (session `flybrain`).
- Dashboards bind to 127.0.0.1 and are reached through an SSH tunnel (`scripts/dashboard.sh`).

## Lean storage budget (replaces the 20 TB figure for planning)

| Item | docs/04 | Lean | How |
|---|---|---|---|
| Connectome data, flyvis, eye map | 0.1 TB | 0.1 TB | as is |
| Graphs (ladder instances) | 0.28 TB | 0.05 TB | regenerate from seed; keep only the instances in use |
| Front-end cache | 1.2 TB | 0.6 TB | fp16, keep only the streams and conditions of the current experiment; regenerable |
| DN-pool states | 4.7 TB | 0.2 TB | stream sufficient statistics (already the docs/04 rule); keep raw states for the few named instances |
| RO-all states | 0.8 TB | 0.2 TB | named instances only |
| Simulated streams, labels | 0.3 TB | 0.3 TB | as is |
| Real recordings, Paper A | part of 7.5 TB | 0.4 TB | about 6 h (H1, H2, pilot, re-drives) at about 62 GB/h |
| Real recordings, Papers B and C | part of 7.5 TB | 2 TB | full-rate fisheyes only for the sessions the detector study needs; otherwise 30 fps or the 240 x 150 eye frames plus one full-rate camera |
| Benchmark candidate, tracker, software, logs | 2.3 TB | 0.8 TB | tracker kept at 20 GB/h for about 20 h |
| **Total** | **17.2 TB** | **about 2.5 TB for Paper A, about 4.5 TB by Paper C** | fits the 16 TB HDD with room for other users; recordings copied off the robot to it |

docs/04 section 3.5 and docs/02 section 3.2 are revised by the PI to this budget.

## Research computer (PI decision, 2026-10-07)

The research computer is the Orin platform already on the robot, the Stereolabs ZED Box (Orin NX)
in the base; no Jetson AGX Orin developer kit is bought and the quote is dropped. Consequences for the
plan: docs/01 section 4 ("a dedicated Jetson AGX Orin 64 GB"), docs/02 rows "Platform computers" and
"Research computer", and docs/06 principle 8 ("the platform computers are never touched") need
revision to "the research stack runs on the ZED Box beside the base stack, in containers, under the
platform owner's agreement, with nothing reflashed". The camera capture question closes (the ZED Box
already holds the four GMSL2 cameras). Open: the ZED Box's exact module and memory (Orin NX 8 or 16
GB), its JetPack, free CPU, GPU and disk beside the base stack, and whether the 166,700-neuron core
fits it (E1 measures qRTF there; the task subgraph, N9 or the tethered workstation remain the D3
fallbacks as planned).

## Open

- Docker group membership (needed for the Isaac Sim container route; the pip-installed Isaac Sim is the
  alternative that needs no Docker).
- Mounting the bulk HDD is not needed before early 2027 (PI, 2026-10-07): WP0, WP1 and D1 need under
  100 GB, the D2 pilot a few hundred GB, all on the NVMe under a rule that our use stays below 500 GB
  and caches are deleted after their readout fits. The HDD is set up before the phase-1 recordings and
  the main front-end cache (January to March 2027). When that time comes (root, once): confirm with the admin that `/dev/sda` is unused (it carries
  no data partition), then `parted /dev/sda mklabel gpt mkpart data ext4 0% 100%`,
  `mkfs.ext4 -L data /dev/sda1`, mount at `/data` with an fstab entry by UUID, and
  `mkdir /data/flybrain && chown fwyffels /data/flybrain`. Then `~/data/flybrain` moves there and the
  `data/` symlinks in the clone are repointed. A backup target for recordings is still open.
- Whether the second card changes the compute ledger: only if the other users agree to windows.
