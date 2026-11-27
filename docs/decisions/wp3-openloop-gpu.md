# WP3 record: the scene-block pilot on the GPU engine step (sprint 8, task 2)

Status: run done 2026-10-09, exit 0 at 20:16. **A smoke of the E3 shape, not a result**: 16 rooms of 30 s,
two pilot instances per rung, a scripted route, stand-in operating point. Follows
docs/decisions/wp3-openloop-blocks.md (sprint 7, CPU) and docs/decisions/wp1-engine-throughput.md (the
step). Authorities: docs/04 E3, 1.4, 1.9 item 7c, 3.1 (A1); docs/05 2.5, 2.8; docs/06 2.1, 3.1 mode 1.

## What changed

| Path | Change |
|---|---|
| `flybrain/openloop/states.py` | `gpu_step(batch, dt, cap)`: `driven_engine` keywords for the compiled, CUDA-graph-captured `SyncFreeCSREngine` (inductor, `cuda_graph`, one 20-step chunk per 20 ms frame, spike and edge capacities 1,024 and 262,144 per row times `cap`; after review it no longer touches global torch state: the
`torch._dynamo.reset()` and `compile_threads = 1` moved to the pilot's `engine()`); `run_frames` writes the frame's current to `g_drive` and steps one chunk on that engine, the per-step path otherwise |
| `scripts/run_openloop_pilot.py` | config `device: cpu | cuda` (default cpu); `run` doubles capacities on overflow (x1 to x16); on cuda the first instance's first block is also collected on the CPU and compared (`device_parity`); per-neuron DN rates kept in the state files; ledger per block and device, `gpu_peak_allocated_gb`; I - I_ego over whole episode blocks (`ego_segments` removed); ESN dropped from the run |
| `experiments/E3_openloop/blocks.yaml` | `device: cuda`; T4.7-dim-warm 20261009T125456Z e00 to e15 and the ego renders 20261009T131417Z e00 to e15 (texture-matched, docs/decisions/wp2-render-parity.md); `baselines: []` |
| `tests/unit/test_openloop.py` | 2 new: the chunked sync-free path equals the per-step path spike for spike (float64, CPU); the GPU step keeps the rates within 10% (marked `gpu`; runs only with CUDA_VISIBLE_DEVICES set, i.e. under `polite_run -g 0`, skipped under plain pytest and `polite_run` without `-g`) |

## Run

`polite_run -c 4 -m 16G -g 0 -n 10`, 19:43 to 20:16 (33 min). Run `e3-openloop-blocks-5a875502d72c72ad`,
`data/derived/openloop_pilot/5a875502d72c72ad/` (results.yaml, manifest.yaml with 115 hashed outputs,
run_card.yaml; git 19ae599, dirty), MLflow "E3-pilot" run `f5a0450545a0434280d68a3c7841d515` (FINISHED,
117 metrics, run card, config, results, manifest and figures logged by the run itself); figures
`data/figures/E3_pilot/e3-openloop-blocks-5a875502d72c72ad/` (information_retained, information_lighting,
ego_corrected, prediction; light and dark; ego_corrected redrawn after review from results.yaml with
its own y-range, -0.05 to 0.19, same MLflow run). Log `$FLYBRAIN_DATA/logs/openloop-gpu.log`. 80 streams of
1,500 frames: per block nominal, T4.1, T4.7-dim-warm, ego/nominal, ego/T4.1.

Earlier attempts, left on disk: `data/derived/openloop_pilot/a1a1aa2675862a68/` (config with ESN; states
and the CPU block, no results). Both attempts were OOM-killed at the 16 GB cap (exit 137): at 19:28 during
the last instance's states, and at 19:42 in the ESN fit after N6 (journal: "killed by the OOM killer",
16.0 G peak). MLflow runs `c5f4c207…` and `508560e7…` are FAILED with no metrics. The sprint 7 CPU run
`361533f973205254` finished at 15:09 (exit 0); no tmux openloop-blocks session remains.

## Device and step

Core on GPU 0 (RTX PRO 6000, shared; 21.0 GB free at start), `SyncFreeCSREngine` compiled and graph-captured,
dt 1 ms, float32, one chunk of 20 steps per frame, spikes read back once per frame; a fresh engine and
compile per block (`torch._dynamo.reset`), one compile thread. Front end, labels and readouts on the CPU.
Capacity x1 sufficed (no doubling in the log). Peak torch allocation 6.0 GB (process footprint with the
CUDA context not measured; under the 12 GB ceiling by the allocator figure).

## CPU against GPU, one block

Connectome, block e00, 5 streams, same Poisson kicks and initial state (drawn on the host for both
devices); the spike trains diverge with float summation order, so the comparison is **rate level**
(`flybrain.core.parity.rate_parity`, docs/04 criterion r >= 0.95 and >= 90% of active neurons within
max(2 Hz, 0.2 x rate)) on the 1,292 DN-pool neurons per stream:

| | r (active) | within tolerance | mean CPU / GPU (Hz) |
|---|---|---|---|
| pooled, 6,458 active | 0.999987 | 6,458 of 6,458 (100%) | 9.536 / 9.539 |
| per stream (5) | 0.999983 to 0.999991 | 100% each | 9.50 to 9.56 / 9.51 to 9.57 |

Passes. The GPU is not bit-reproducible run to run: the same block in attempt a1a1 gave GPU mean 9.5371 Hz
(r 0.999985) against 9.5388 here; the CPU reference was identical both times (9.5359).

## Wall time

| | GPU (this run) | CPU (sprint 7, run 361533, 8 threads) |
|---|---|---|
| per block of 5 streams x 30 s | 9.7 to 12.7 s (median about 10.3) | 121 to 226 s (e00, e01); CPU parity block here at 4 threads 240 s |
| per instance, 16 blocks | 163 to 171 s (80 streams) | 1,317 to 1,922 s (40 streams) |
| s per model s per stream | 0.067 to 0.070 | 0.97 to 1.47 |

Ledger assumption A1 is 0.1 GPU-s per model second per stream with no gain from batching. The GPU figure
is under it, but it is per stream inside a 5-row batch (0.34 s per model s for the batch) and includes
each block's compile and capture; a single-stream qRTF was not measured here. Other stages: labels 5 s
(reused), cache 70 s, g_fe 22 s, readouts 379 s (core) and 70 s (N6). Front end 0.39 CPU-s per robot s.

## Pilot numbers (smoke, not a result)

Teacher (unchanged labels): noise ceiling R² of e pooled 0.983 (v_x) and 0.978 (omega), passes 0.9; lowest
episode -2.00 (v_x, e01) and 0.77. g_hat out-of-fold R² -0.119 (v_x) and -0.118 (omega): zeroed for both
(stand-in rule). Var(e)/Var(y) 0.33 and 0.82. g_fe 0.05 (VPN rate 24.3 Hz against the 30 Hz target).

Information retained I (unclipped R² on e⊥, mean of v_x and omega; nested CV over the 16 episode blocks;
all scored sets now span the same 16 blocks, so lit/nominal and ego-src equal nominal):

| substrate | nominal | T4.1 | T4.7-dim-warm | ego/nominal | ego/T4.1 | I - I_ego nominal | I - I_ego T4.1 |
|---|---|---|---|---|---|---|---|
| connectome | -0.068 | -0.072 | -0.077 | -0.127 | -0.119 | 0.059 | 0.047 |
| N5-a9f549 | -0.060 | -0.062 | -0.056 | -0.119 | -0.122 | 0.060 | 0.060 |
| N5-695045 | -0.070 | -0.063 | -0.065 | -0.117 | -0.121 | 0.047 | 0.058 |
| N1-8b236d | -0.061 | -0.053 | -0.055 | -0.121 | -0.120 | 0.060 | 0.067 |
| N1-af82dc | -0.066 | -0.056 | -0.051 | -0.114 | -0.121 | 0.048 | 0.065 |
| N3c-8a1dad | -0.063 | -0.067 | -0.085 | -0.132 | -0.127 | 0.069 | 0.060 |
| N3c-6b2b2c | -0.058 | -0.064 | -0.060 | -0.116 | -0.118 | 0.059 | 0.054 |
| N6 | 0.120 | 0.140 | 0.102 | -0.018 | -0.006 | 0.138 | 0.146 |

Every core readout is below zero out of fold, so I - I_ego for the core is a difference of two negative
R² values and carries no information; only N6 retains any. Same pattern as the CPU run on the shared
blocks (connectome nominal -0.072 there; N6 0.120 and 0.140 identical, as it does not use the core).
ESN not run (OOM beside the states at 16 GB); its CPU-run values were 0.110 and 0.130.

Descriptive rank test (connectome against each rung, K = 2, smallest possible p 1/3): p 0.67 or 1.0 on
every label; the connectome sits below both instances (percentile 0) except at percentile 0.5 on N5
nominal, N3c T4.7-dim-warm and I - I_ego nominal for N5 and N1; D from -0.024 to +0.005. With K = 2 and I < 0 this says nothing.

## Choices made here (design, for review)

1. Parity on one block of the first instance only, at rate level; the CPU block is collected in the same
   run.
2. A fresh compile per block (costs part of the 10 s; keeps the dynamo recompile limit from falling back to
   eager).
3. ESN dropped to fit 16 GB; the CPU run's ESN values stand for it.

## Stand-ins in force (open PI decisions, not pre-empted)

Poisson background 2 Hz at gain 0.06875 mV, band 0.5 to 5 Hz, g_fe target 30 Hz, ties_fixed, no synapse
threshold, histamine excitatory, s = 1, units off, N3c as the type-level rung (change share 0.82 beside
it), teacher at 1,024 samples with the 0.9 bar, g_hat zeroed where its out-of-fold R² <= 0, label lag 0,
HM-c coupling-preserving saturation, all-visible body masks, zero arm pose, the placeholder field set,
walking speeds 0.8 to 1.5 m/s, 64 spp, Rec. 709 luminance, g_fe on the first episode, the core on the GPU
step (the D1 engine row is open).

## Open for the PI

- The engine row for D1: the GPU step passes rate parity on this block but is not bit-reproducible; is
  rate-level parity the registered criterion for campaign states?
- A1: measured 0.07 per stream in a 5-row batch; a single-stream figure under the registered "no gain from
  batching" reading is still to be measured.
- The core readouts stay below zero on the scripted route; teacher-driven episodes and the regime decision
  are needed before I means anything.
- Whether `a1a1aa2675862a68` (4.2 GB, partial) may be deleted for the storage budget.
