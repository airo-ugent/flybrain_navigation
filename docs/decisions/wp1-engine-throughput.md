# WP1 record: engine throughput options for the full core (qRTF, parity)

Status: measured 2026-10-08, sprint 6, for the PI to choose (docs/04 E1 item 5 and the E1 table rows
"dt parity" and "Workstation qRTF"; follows docs/decisions/wp1-regime-fallback.md, where the default
torch CSR step failed 0.1 by 3.5 to 4x at dt 1 ms, s = 1). **Nothing here changes the default engine**
(`TorchCSREngine`, used by every caller as before). Runs from a dirty tree on 04e3009 (sprint 6 work of
several areas uncommitted). Facts first, then choices, then open items.

## Sources and outputs

| Item | Value |
|---|---|
| Code | `flybrain/core/torch_csr.py` (`SyncFreeCSREngine`, a subclass; the default class unchanged), `flybrain/core/rate_shadow.py` (new), `flybrain/core/operating_point.py` (`core_engine`/`driven_engine` take the engine class and its keywords; default unchanged), `scripts/run_regime_check.py` (`qrtf` mode reads a `ThroughputConfig` when the config has `options`); tests `tests/unit/test_core_throughput.py` (14, 2 of them CUDA-only) |
| Config | `experiments/E1_engine_gate/engine_throughput.yaml` (new); `regime_check_qrtf.yaml` unchanged (config hash still `c7506bd0…`) |
| Network | male-cns v1.0 core, 70,722 neurons, 13.8 M edges (as in the fallback record) |
| Run | `data/derived/E1_regime_check/d05d62d8a156d09e/` (results.yaml holds every row, the three timed windows of each, capacities, GPU load before each row); MLflow "E1-regime", run `7a676b8abf6748bf929052fefb024b5d`; figures `data/figures/E1_regime/e1-engine-throughput-qrtf-d05d62d8a156d09e/` (qRTF per option; full-core parity scatter of the shadow; light and dark); log `$FLYBRAIN_DATA/logs/engine-throughput.log` |
| Hardware | RTX PRO 6000 Blackwell (GPU 0), CUDA 13.0, torch 2.14.1; `polite_run -c 4 -m 16G -g 0`; 21 GB free at the first trials, 14.5 GB at the run; 40 min |

**The GPU was heavily shared during the run**: nvidia-smi showed 80 to 100% utilisation by the other
user's server before almost every row. When another context is busy the GPU time-slices, and every
host synchronisation waits for a slice (measured: about 3 ms per `cudaStreamSynchronize`). This hits
the default engine, which synchronises several times per step: its dt 1 ms windows ranged 0.41 to 1.02
(Poisson point) and 1.6 to 13 (34 Hz point), against 0.35 to 0.40 on a quiet card yesterday. The
graph-captured paths synchronise once per chunk and their three windows agree within a few percent.
Each row reports the median of three consecutive 1 s windows after a 100 ms warm-up.

## The options

1. **torch_csr**: the current step (per step: a spike count to the host, `nonzero`, a copy of the
   spikes to the host).
2. **syncfree**: `SyncFreeCSREngine`, the same model and Brian2 slot order with static shapes: each
   step's spikes are listed by `nonzero_static` into a fixed number of slots (all trials together),
   their out-edges into fixed edge slots (`searchsorted` over the cumulative out-degree), the delay ring
   holds the spike lists and is indexed by a counter on the device, refractoriness is a countdown,
   scheduled kicks come from a dense per-chunk buffer, spike lists are read back once per 100 steps.
   A step that fills a capacity sets a flag; the read-back raises and the harness doubles the capacity
   and reruns (capacities used are in results.yaml). Spike for spike identical to torch_csr in float64
   (unit test, dt 0.1 and 1 ms, read-backs inside chunks).
3. **syncfree_graph**: the same, a 100-step chunk captured once in a CUDA graph and replayed.
4. **syncfree_compile_graph**: the step's elementwise work fused by `torch.compile` (inductor), then
   captured. Not in the brief; added because without it the graph replay still runs about 40 small
   kernels per step. Graph and compiled graph match the eager sync-free engine spike for spike in
   float64 on the synthetic graph (CUDA unit tests).
5. **bf16 / f16_compile_graph**: option 4 with the weights stored in bfloat16 or float16; v and g stay
   float32.
6. **shadow_20ms / shadow_1ms**: the rate shadow (below) at its 20 ms step (the docs/04 fallback) and,
   for comparison, at 1 ms.

The front-end "filter" rows add a held random VPN current through the 5 ms filter each step as in the
fallback record; the sync-free engine takes it through `g_drive`, updated per 20 ms frame, so its chunk
is 20 steps at dt 1 ms (one read-back per frame) and stays 100 at dt 0.1 ms.

## qRTF (core only unless "filter"; median of three windows; s = 1, s = 3 is the s = 1 value / 3)

Poisson stand-in (0.06875 mV, 2 Hz kicks into every core neuron; about 3.4 Hz mean), batch 1:

| Option | dt 1 ms | per step | dt 0.1 ms | per step | dt 1, filter | dt 0.1, filter | GPU peak |
|---|---|---|---|---|---|---|---|
| torch_csr | 0.433 (0.41 to 1.02) | 0.43 ms | 11.5 (4.2 to 17.9) | 1.15 ms | 0.447 | 15.0 | 1.0 GB |
| syncfree | 0.380 | 0.38 ms | 4.47 | 0.45 ms | 0.386 | 4.44 | 0.2 GB |
| syncfree_graph | 0.189 | 0.19 ms | 1.77 | 0.18 ms | 0.278 | 1.80 | 0.2 GB |
| syncfree_compile_graph | **0.043** | 0.043 ms | 0.357 | 0.036 ms | 0.175 | 0.468 | 0.4 to 1.5 GB |
| bf16_compile_graph | **0.042** | 0.042 ms | 0.328 | 0.033 ms | 0.179 | 0.483 | 0.5 to 3.7 GB |
| f16_compile_graph | **0.042** | 0.042 ms | 0.372 | 0.037 ms | 0.235 | 0.467 | 1.5 to 2.6 GB |
| shadow_20ms | **0.054** (step 20 ms) | 1.07 ms | | | | | 1.9 GB |
| shadow_1ms | 1.07 (step 1 ms) | 1.07 ms | | | | | 2.1 GB |

Constant 0.275 mV, 7.7 mV (the costly CPU bench point, about 35 Hz), batch 1:

| Option | dt 1 ms | dt 0.1 ms | dt 1, filter | dt 0.1, filter |
|---|---|---|---|---|
| torch_csr | 12.2 (contended; 0.35 yesterday) | 56.3 | 10.2 | 74.7 |
| syncfree | 0.517 | 3.96 | 0.659 | 3.67 |
| syncfree_graph | 0.287 | 1.95 | 0.425 | 2.03 |
| syncfree_compile_graph | **0.083** | 0.391 | 0.213 | 0.471 |
| bf16_compile_graph | 0.087 | 0.570 | 0.217 | 0.655 |
| f16_compile_graph | 0.094 | 0.369 | 0.214 | 0.463 |
| shadow_20ms | 0.054 | | | |

Batch 8 (8 trials per engine): compiled graph 0.098 (Poisson, dt 1), 0.143 with filter, 0.555
(35 Hz, dt 1; capacity grew to 4096 spikes and 1 M edge slots, so the fixed edge work dominates);
the shadow at batch 8 costs 12x batch 1 (0.64), a dense-operand layout issue in its sparse product
(`rates.T` is not contiguous), not fixed in this run.

Against 0.1 (docs/04 E1; the threshold is for the full core with front end and I/O, which none of
these rows include):

| Option (batch 1) | s = 1, dt 1 | s = 3, dt 1 | s = 1, dt 0.1 | s = 3, dt 0.1 |
|---|---|---|---|---|
| torch_csr | fail (0.43; 0.35 to 0.40 quiet) | fail (0.14; 0.12 quiet) | fail | fail |
| syncfree | fail (0.38) | fail (0.13) | fail | fail |
| syncfree_graph | fail (0.19) | pass core only (0.063), fail with filter at 35 Hz (0.14) | fail | fail |
| syncfree_compile_graph | pass core only (0.043 to 0.083); fail with the per-frame read-back (0.175 to 0.213) | pass (0.014 to 0.028; filter 0.058 to 0.071) | fail (0.36 to 0.47) | fail narrowly (0.12 to 0.16) |
| bf16 / f16 compiled | as the line above (same within noise) | as above | fail | fail narrowly |
| shadow_20ms | pass (0.054) | pass (0.018) | n/a | n/a |

What the numbers say:

1. **Removing the host synchronisations alone gains little** (0.43 to 0.38 at dt 1 ms): the step is
   still about 40 kernel launches. The CUDA graph halves it (0.19). **Fusion is what brings the step
   under 0.1**: compiled and captured, the full core costs 36 to 43 µs per step at the low-rate point
   (GPU busy time about 28 µs per step in a profile) and 83 µs at 35 Hz.
2. **Half-precision weights give nothing measurable** here (0.042 against 0.043): at this size the
   step is bound by launch and gather latency, not by the weight bytes. They do pass parity (below).
3. **The per-frame read-back costs as much as the core** on this shared card: with the front-end
   current updated every 20 ms frame, the chunk is 20 steps and its one synchronisation per frame
   waits for a time slice of the other user's context; the compiled path goes from 0.043 to 0.175.
   A closed loop needs one exchange with the host per 20 ms sync period anyway (DN readout to the
   robot), so on a shared card this is the realistic number, and on a dedicated card it should
   fall towards the core-only one (not measured here: the card was never idle).
4. dt 0.1 ms is out of reach of 0.1 at s = 1 for every spiking option (best 0.33); at s = 3 the compiled
   path is at 0.11 to 0.16.
5. The rate shadow at its 20 ms step is 0.054 at batch 1 (1.07 ms per step: two sparse products and
   the Siegert function on 70,722 neurons). Its 1 ms variant is 20 times dearer and has no use.

## Parity

Male-cns fixture (committed subgraph, 304 neurons, heterogeneous constant current U(4, 12) mV, 10
trials, 1 s), every option on GPU 0 against Brian2 at 0.1 ms, docs/04 E1 table (r >= 0.95 and at
least 90% of active neurons within max(2 Hz, 0.2 r)):

| Option | dt 1 ms | dt 0.1 ms |
|---|---|---|
| torch_csr, syncfree, syncfree_graph | r 0.9979, 98.6% within, PASS | r 0.9994, 100%, PASS |
| syncfree_compile_graph | r 0.9979, 98.6%, PASS | r 0.9992, 99.3%, PASS |
| bf16_compile_graph | r 0.9979, 99.0%, PASS | r 0.9991, 99.3%, PASS |
| f16_compile_graph | r 0.9981, 99.3%, PASS | r 0.9991, 99.3%, PASS |
| rate shadow (20 ms) | **r 0.9386, 65.1% within, FAIL** (mean 27.2 against 24.6 Hz) | |

Full core at the Poisson stand-in (4 trials, 4 s after 100 ms warm-up), each option against torch_csr
at dt 0.1 ms: every spiking option passes, r 0.9925 to 0.9946 with 96.3 to 96.5% within at dt 1 ms
(bf16 0.9925, f16 0.9930) and r 1.0000 at dt 0.1 ms (the shared Poisson events dominate at this point).
**Rate shadow: r 0.9948, 97.9% within, mean 3.28 against 3.24 Hz (PASS)**, but read this with point 1 of
the fallback record: most neurons fire at the injected 2 Hz, which the shadow reproduces by
construction. Per superclass (r over the superclass's neurons; spiking mean against shadow mean):

| Superclass | Neurons | Spiking Hz | Shadow Hz | r |
|---|---|---|---|---|
| cb_intrinsic | 32,164 | 4.59 | 4.68 | 0.996 |
| cb_sensory | 4,868 | 2.32 | 2.31 | 0.978 |
| visual_centrifugal | 563 | 2.33 | 2.29 | 0.967 |
| descending_neuron | 1,314 | 3.00 | 2.94 | 0.958 |
| cb_motor | 107 | 2.94 | 2.95 | 0.945 |
| vnc_motor | 708 | 2.28 | 2.32 | 0.850 |
| vnc_intrinsic | 13,161 | 2.05 | 2.06 | 0.791 |
| ascending_neuron | 1,846 | 2.23 | 2.13 | 0.784 |
| vnc_efferent | 94 | 2.05 | 2.07 | 0.629 |
| cb_endocrine | 72 | 2.10 | 1.99 | 0.248 |
| visual_projection | 8,724 | 1.99 | 1.99 | 0.231 |
| sensory_ascending | 537 | 1.99 | 1.99 | 0.031 |
| vnc_sensory | 6,370 | 1.99 | 1.99 | -0.012 |

The low r rows are the superclasses that fire only at the kick rate: the shadow gives them 1.99 Hz
each, and the spread of the spiking rates is the Poisson count noise of 16 s per neuron, so there is
nothing to correlate. The remaining 12 superclasses (2 to 50 neurons each) are listed in results.yaml;
their means are within 0.5 Hz except `efferent_ascending` (8 neurons, 3.9 against 2.0 Hz).

## The rate shadow (docs/06 core/, docs/04 E1 fallback)

`RateShadow`: each neuron relaxes (time constant t_m = 20 ms [design]) toward the stationary LIF rate of
its mean input `mu = v_0 + I + tau_s sum w r` and noise `sigma^2 = tau_s^2 / t_m sum w^2 r`, by the
Siegert formula with the Fourcaud-Brunel shift for the 5 ms synapse, both input terms scaled by the
share a neuron keeps at its own rate, `(1 - r t_ref) / (1 + r tau_s)` [design] (input in the refractory
period is dropped and a spike resets g in Brian2 and the engines); suprathreshold kicks add their rate
less the refractory loss. Same weights `w_syn x sign x count`, same graph, float32, sparse CSR on the
device. Each design term was checked on the fixture: without the filter shift r was 0.87 (mean 39 Hz);
without the kept share 0.90 (34 Hz). On the synthetic test graph under constant current it reaches r 0.990,
93.6% within (mean 35.1 against 40.5 Hz). It overestimates the fixture's rates by 1 to 4 Hz at every
rate (the diffusion approximation with large unitary PSPs is the likely cause; not pursued).

## Choices made here (design, for review)

1. The sync-free engine is a subclass with fixed capacities and an overflow error, not a variable-size
   path; capacities start at 512 spikes and 131,072 edge slots per trial at dt 1 ms (scaled by dt and
   batch) and double on overflow. The edge work is proportional to the capacity, not the load, so a
   high-rate point pays for its peak.
2. It supports scheduled input and constant current, not `poisson_rate_hz` (the Poisson stand-in uses
   scheduled kicks already), and only the Brian2 slot order.
3. `torch.compile` with `fullgraph=True`, `dynamic=False`, reset before each compiled engine; first
   compile takes seconds per engine (cached by inductor afterwards).
4. Front-end current through `g_drive` (added to g every step), updated between chunks.
5. Shadow: relaxation constant t_m, 20 ms step, 64-point Gauss-Legendre for the Siegert integral, a
   direct `exp(z^2) erfc(z)` with an asymptotic tail (`torch.special.erfcx` is 40 times slower on GPU).

## Open decisions for the PI

1. **Which step for the D1 engine row**: the compiled, graph-captured sync-free step meets 0.1 at s = 1
   and dt 1 ms for the core alone (0.04 to 0.08) and passes parity; with one host exchange per 20 ms
   frame on this shared card it is 0.18 to 0.21 at s = 1 and 0.06 to 0.07 at s = 3. If adopted, it
   would become an engine choice beside `torch_csr` (`flybrain/config.py` `Engine` lists three engines;
   not changed here) and the D1 chain would step it in chunks.
2. **s** (s = 1 used throughout, s = 3 shown as the s = 1 value / 3; neither registered).
3. **Rate shadow as the core**: not needed for qRTF if option 1 is taken; as built it fails the fixture
   parity (r 0.94) though it tracks the full core at the stand-in point (r 0.995, driven by the kicks).
   Its role for R2, R3 and the descriptors does not depend on this choice.
4. **Half-precision weights**: pass parity, gain nothing at this size; no reason to adopt now.
5. **A quiet-card measurement**: every number above was taken with the card 80 to 100% busy with
   another user's server. A rerun when the card is idle would give the dedicated-card figures (in
   particular the per-frame read-back cost). Not pre-empted: the regime drive (Poisson stand-in
   used), the band, the tie rule, histamine, the synapse threshold (none), units off.

## Review fixes (sprint 6 quality pass)

- `results.yaml` of run d05d62d8a156d09e carries a `capacity` on the `torch_csr` rows (e.g. dt 1 ms
  [512, 131072]); that engine ignores it. The runner now writes `capacity: null` for every engine but
  the sync-free one; the recorded results file is left as written.
- `qrtf-options` redrawn from the saved results.yaml (light and dark, same directory, re-logged to MLflow
  run 7a676b8abf6748bf929052fefb024b5d) with the two reference-line labels in the top margin; the "0.1 at
  s = 3" label sat on the torch_csr dt 1 ms marker.
- `shadow_1ms` dropped from `engine_throughput.yaml` (a comparison row with no use; its 1.07 above stays
  as measured). The recorded run's config hash refers to the config with it.

## Reproduce

```bash
export PATH=$HOME/.local/bin:$PATH
scripts/polite_run.sh -c 4 -m 16G -g 0 -t engine-throughput -- uv run --frozen python -I \
    scripts/run_regime_check.py qrtf --config experiments/E1_engine_gate/engine_throughput.yaml
scripts/polite_run.sh -c 4 -m 16G -g 0 -- uv run --frozen pytest -q tests/unit/test_core_throughput.py
```
