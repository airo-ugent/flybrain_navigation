# WP3 record: flyvis on the GPU in the closed-loop controller (sprint 13)

Status: done 2026-10-10. **A smoke, not a result**: one room, 10 s, nominal only, one episode per arm and
device, the stand-in operating point. Authorities: docs/06 3.1 mode 2 (the front end on the GPU), docs/04
3.1 (A1, A2), docs/04 E1 D1 (a). Follows wp3-closed-loop-first.md (flyvis on the CPU was two thirds of the
controller's 0.48 s per robot second) and wp1-flyvis-pin.md (the pinned member).

## What changed

| Path | Change |
|---|---|
| `flybrain/frontend/flyvis_wrapper/model.py` | `FlyvisFrontEnd.load(device="cpu")`. On CUDA the network is built on the device: flyvis makes its index tensors (edge indices, parameter readers) on torch's default device and draws initial parameters (overwritten by the checkpoint) with a generator on `flyvis.network.initialization.device`; both point at the device for the build only. `run` and every caller run under `torch.device(fe.device)`, so the stimulus buffer and the state live there. CPU is unchanged and remains the pinned form. Building on the CPU and calling `.to("cuda")` does not work: plain tensor attributes stay on the CPU. |
| `sim/tasks/controller.py` | `FrontEnd` keeps the flyvis state on the member's device (its own grey steady state, as `FrontEndChain.reset`); `nodes(cols)` returns the device tensor; `flyvis(cols)` (host copy) is kept for `dagger.py` and the tests. `currents` takes an array or a tensor and runs the VPN operator on the device as two sparse float64 products, `A @ (M @ relu(nodes))`, with `M = node_sources(...)` the node-to-source map (columns per eye, pooled type means per eye). The currents stay on the device and the core reads them there (`Core.drive` already accepted any tensor). The stage split synchronises the device after flyvis and after currents. Shared `csr` and `sync` helpers. |
| `flybrain/interfaces/input_map.py` | **Unchanged.** `VpnCurrentOperator` (numpy, `A` scipy) is reused as is; the device form is built in the controller from `op.A`, `chain._slot` and `chain._col`. |
| `sim/tasks/closed_loop.py` (outside the listed area, three lines) | `--flyvis-device` (default `cpu`, the pinned form and sprint 10's; `cuda:0` puts flyvis on the GPU); the manifest records `flyvis_device`. The default was `cuda:0` for the runs below and was set back to `cpu` after the review, so the open question below is not pre-empted; rerun the cuda form with `--flyvis-device cuda:0`. |
| `scripts/flyvis_device_parity.py` (new) | the parity measurement below; MLflow E3-closedloop. |
| `tests/golden/test_flyvis_grating.py` | the fixture runs on `cpu` and on `cuda` (skipped without CUDA); goldens are regenerated on the CPU only. |
| `sim/tests/test_closed_loop.py` | `test_node_sources_give_the_vpn_operator`: `A @ (M @ relu(nodes))` equals `op(_activity(nodes))` to 1e-12, including a type that has no node and one with 123 columns; refuses two nodes at one type and column. |

Composing `A @ M` into one matrix was tried first and dropped. With the placeholder map (every row POOLED),
each pooled row expands to all 721 nodes of its type, giving 72.0 M entries against 100,003 in A. On the
CPU this took 2.0 s per robot second for currents, and on the GPU it added about 1.1 GB. The two-factor
form takes 0.26 ms per call on the CPU (the numpy operator takes 0.60 ms) and agrees with it to 5e-12
absolute, where the largest current is 1.4e4.

## Parity (gate (a) gratings and the registered loom; GPU 0, project env, torch 2.14.1+cu130)

`data/derived/flyvis_device_parity/3ecbdeb7ba0c55c0/` (results.yaml, dsi.npz, run_card.yaml); MLflow
E3-closedloop run 336d506834794dea8cc6c798b444832a. Stimuli: the golden's 8 directions x 3 speeds (30 deg
period, contrast 1, 2 s, 0.5 s grey lead-in) and the lattice loom at the registered l/v 40 ms (5 to 60
deg, 43 expansion frames, 10 hold frames). Every cell type and column was compared.

| Quantity | Gratings | Loom |
|---|---|---|
| values compared | 137,007,000 | 3,562,182 |
| max abs difference, cuda vs cpu | 3.1e-6 | 2.1e-6 |
| max relative difference (entries with abs(cpu) at or above 1e-3) | 1.30e-3 | 1.34e-3 |
| max abs difference over max abs(cpu) | 5.6e-7 | 5.9e-7 |

The largest relative differences sit at entries close to the 1e-3 floor; the absolute difference is
float32 rounding in a 50-step integration.

DSI (central column, peak rectified response): identical to 6 decimals on both devices. The largest DSI
difference is 2.4e-7 and the largest difference in preferred direction is 2.6e-4 deg.

| Type | 15 deg/s | 30 | 60 |
|---|---|---|---|
| T4a | 0.258 | 0.371 | 0.445 |
| T4b | 0.389 | 0.503 | 0.532 |
| T4c | 0.273 | 0.359 | 0.407 |
| T4d | 0.090 | 0.049 | 0.032 |
| T5a | 0.169 | 0.249 | 0.350 |
| T5b | 0.020 | 0.018 | 0.064 |
| T5c | 0.247 | 0.326 | 0.391 |
| T5d | 0.094 | 0.155 | 0.253 |

Golden: the CPU traces equal the stored golden **bit for bit** (max abs 0.0) with the device option in
place. The CUDA traces differ from the golden by at most 1.43e-6 and the CUDA DSI by 2.4e-7, so CUDA passes
at the golden's own tolerance (rtol 1e-3, atol 1e-4 on traces, 1e-3 on DSI); 2e-6 absolute would be
enough. `pytest tests/golden/test_flyvis_grating.py` passes 8 of 8 through `polite_run -g 0` and 6 of 8
with 2 skipped without CUDA.

One native step at batch 2 (the controller's use), isolated: CPU 11.0 ms (4 cores), CUDA 0.31 ms. The
parity process's peak allocation was 2,745 MiB, from the batch-8 grating chunks and the 1 s steady state,
which keeps all 50 states.

## Closed-loop smoke (people room, 10 s = 500 steps, nominal, arms connectome, N1, goal; bundle 12939da8)

Runs (GPU 0, `polite_run -c 6 -m 48G -g 0`, Isaac venv with the overlay; both exit 0, every check passes):

| Run | flyvis | MLflow (E3-closedloop) | own GPU peak | torch peak allocated |
|---|---|---|---|---|
| `data/derived/closed_loop/20261010T090207Z/` (322 MB) | cuda:0 | d27cd5d86c944b17af754ecf7b1dc94f | 7,367 MiB | 1.23 GB |
| `data/derived/closed_loop/20261010T090602Z/` (322 MB) | cpu | ed40cafd869a4f508997a89e0a1c715e | 7,193 MiB | 0.59 GB |

Figures `data/figures/E3_closedloop/<run>/closed_loop{,.dark}.{png,svg}`; movies
`data/animations/E3-closedloop/<run>/people-<arm>-nominal.mp4`. Logs `~/data/flybrain/logs/cl-flyvis-{cuda,cpu}-2.log`.
GPU memory is nvidia-smi per-process, sampled every 250 steps: flyvis on the device adds about 170 MiB
at the samples and 0.64 GB of allocator peak, from the transient 1 s steady state at each reset.

**Stale, left in place:** `20261010T085129Z` (cuda) and `20261010T085540Z` (cpu), 322 MB each. This pair
used the composed `A @ M` operator. The cuda run exited 1: its own peak was 8,465 MiB, over the task's
8 GB check but under the 10 GB rule. In the cpu run the currents stage took 2.0 s per robot second. Their
DN comparison agrees with the table below.

### Stage times (wall s per robot s, mean of the 3 episodes; one environment, shared card)

| Stage | flyvis cuda | flyvis cpu (this sprint) | sprint 10 (people / batch, 6 episodes) |
|---|---|---|---|
| render | 3.54 (3.51 to 3.57) | 3.59 | 3.64 / 3.42 |
| sampler | 0.022 | 0.023 | 0.025 |
| flyvis | **0.040** (0.040 to 0.041) | 0.320 (0.313 to 0.324) | 0.338 / 0.343 |
| currents | **0.005** | 0.017 | 0.054 / 0.055 |
| core | 0.057 | 0.058 | 0.063 / 0.064 |
| readout | 0.003 | 0.003 | 0.003 |
| base | 2.57 | 2.64 | 2.74 / 2.77 |
| other | 0.19 | 0.20 | 0.22 / 0.23 |
| **loop** | **6.42** | 6.85 | 7.09 / 6.91 |
| controller (sampler to readout) | **0.127** | 0.421 | 0.48 |

On the GPU, flyvis takes 8 times less wall time and the controller 3.3 times less, to 0.127 s per robot
second. That is about A1 + A2 (0.125 GPU-s per robot second; these are wall seconds on a shared card,
with a device synchronisation at each stage boundary). The loop gains only 0.43 s per robot second (6
percent): render (3.5) and base (2.6) set the rate. Render and base sit inside the sprint 10 spread.
flyvis on the CPU (0.31 to 0.32) also matches it. Setup did not change: app start 4.5 and 4.3 s,
controller load 7.8 and 7.9 s.

### DN rates, flyvis cuda against cpu (same seed, same Poisson events; rate-level comparison)

| Arm | Pool mean (Hz) cpu / cuda | First step a DN rate differs | Per-DN mean rate: r, mean abs diff, max abs diff | Per-step pool-mean max abs diff | Saturated command max abs diff (v_x, omega) | Route progress cpu / cuda (m) |
|---|---|---|---|---|---|---|
| connectome | 9.733 / 9.734 | 259 | 0.99998, 0.059 Hz, 2.0 Hz | 0.42 Hz | 0.039 m/s, 0.48 rad/s | 3.116 / 3.116 |
| N1 | 8.828 / 8.814 | 5 | 0.99987, 0.114 Hz, 3.0 Hz | 0.42 Hz | 0.047 m/s, 0.39 rad/s | 3.196 / 3.176 |
| goal | 9.696 / 9.709 | 8 | 0.99994, 0.094 Hz, 4.0 Hz | 0.51 Hz | 1e-7, 8e-6 (law only) | 3.535 / 3.535 |

About 1,300 of 1,316 DNs have a mean rate above 0.5 Hz on either device. Float32 differences of 1e-6 in
flyvis reach the currents, move a spike within a few steps, and the spike trains then diverge, as with the
GPU engine step (rate-level parity, the stand-in). Pooled and per-neuron mean rates agree to 0.1 Hz on
average. In the readout arms, the omega part of W'x + b, which is mostly noise (I < 0 out of fold),
follows the per-step DN differences: the commands differ by up to 0.48 rad/s at single steps, while
paths, progress and clearances agree to centimetres. The goal arm, which does not read the DNs, drives
the same path on both devices (final pose within 1.4e-6). Run-to-run repeatability on one device was not
measured: the stale pair and the reruns differ in the operator form, so they say nothing about it.

## Choices made here (for review)

1. `closed_loop.py` defaults to flyvis on the CPU, like the wrapper, `dagger.py`, `rl_env.py` and every D1
   script; the GPU form is `--flyvis-device cuda:0` (the batched loop sets it in
   `experiments/E3_closedloop/batch.yaml`, a stand-in there).
2. Adaptation stays on the host (2 x 721 values, recorded anyway); the columns go to the device for flyvis.
3. The operator is kept as two factors; `input_map.py` is not touched.
4. No change to the 8 GB check in `closed_loop.py`.

## Stand-ins in force (open PI decisions, not pre-empted)

Poisson background 2 Hz at gain 0.06875 mV, band 0.5 to 5 Hz, g_fe 0.05 (30 Hz target), ties_fixed, no
synapse threshold, histamine excitatory, s = 1, units off, N3c as the type-level rung, teacher at 1,024
samples with the 0.9 bar, g_hat zeroed where its out-of-fold R² is at or below zero, HM-c kappa_c 0.25 m,
the linear law as u_goal (lambda 1e-4), 20 ms delay, all-visible body masks, zero arm pose, the
placeholder field set, walking speeds 0.8 to 1.5 m/s, 64 spp, the GPU engine step with rate-level parity,
the batch 20261009T083448Z, the bundle 12939da8702f1ac1, and the sprint 10 closed-loop runs as references.

## Open for the PI

- Whether flyvis on the GPU becomes the closed-loop default. `closed_loop.py` keeps the CPU default until
  then; the parity is at float32 rounding. If yes, decide whether D1 and the open-loop
  pilot stay on the CPU; the golden is CPU.
- Whether the 8 GB per-process check in `closed_loop.py` should be raised, given the 10 GB rule. This run
  is at 7.4 GB.
- Throughput: the controller is now at the A1 + A2 ledger and the loop is 51 times over it. Render and the
  PhysX steps are what is left, as in wp3-closed-loop-first.md.
- Whether the stale pair `20261010T085129Z` and `20261010T085540Z` may be removed.
