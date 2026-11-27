# WP1 record: the male-cns core on CPU and the regime check over the gain-drive grid

Status: recorded 2026-10-07, sprint 4 (docs/04 E1 items 4 and 5, docs/04 section 1.3; docs/05 section
4.1; docs/06 section 2.1 `core/operating_point`, `core/regime_check`). Facts first, then the choices made
here, then the open items for the PI. Runs from a dirty tree on ff75ca2 (sprint 4 work uncommitted).

## Sources and outputs

| Item | Value |
|---|---|
| Connectome | male-cns v1.0, `connectome-weights-male-cns-v1.0-minconf-0.5.feather` (variant "all", SHA-256 `e35da783…6afc1`), annotations `2177e246…a9a3b2`, transmitters `95c92892…879621` |
| Input map | `data/derived/input_map/68d9cf1e77830221`, anatomy `33fd758b…41f6d0` (loaded with checks; supplies the DN pool of 1,316) |
| Code | `flybrain/core/operating_point.py`, `flybrain/core/regime_check.py`, `scripts/run_regime_check.py`; tests `tests/unit/test_regime_check.py` (9) |
| Config | `experiments/E1_engine_gate/regime_check.yaml` (config hash `c5df0a31…07936`) |
| Benchmark run | `data/derived/E1_regime_check/06f67cee4858a001/`; MLflow "E1-regime", run `5277c610e38144f2bab8b52555da527f`; figures `data/figures/E1_regime/e1-regime-check-bench-06f67cee4858a001/` |
| Grid run | `data/derived/E1_regime_check/f226dce771b0434b/`; MLflow "E1-regime", run `8a0e7f69c39441189d9e7daf702d9aa7`; figures `data/figures/E1_regime/e1-regime-check-grid-f226dce771b0434b/` |

Each output directory holds `manifest.yaml` (source hashes, code hashes, git state), `run_card.yaml` and
`results.yaml`; the grid run adds the per-neuron rates of every grid point (`rates_connectome.npz`,
float32, 4 x 4 x 70,722) and the echo-state trace. The directory id hashes mode, config, sources, code and
git state. Earlier runs of the same day (MLflow tag `superseded`) gave the same numbers before two code
edits and were deleted from disk.

## The core

Every male-cns neuron of the loader's set whose VPN-interface source class is "core": not
`ol_intrinsic`, not `ol_sensory` (the photoreceptors and HBeyelet) and not a flyvis type (TmY14 stays in
the front end, as in wp1-vpn-input-audit.md). The same rule as `flybrain/ladder/source.py`.

| Quantity | Value |
|---|---|
| Neurons | 70,722 (VPNs 8,724 + 2 `_tbc`, DNs 1,314 + 2 `_tbc`, 25 superclasses) |
| Edges (every core-to-core pair, no synapse threshold) | 13,762,528 |
| Synapses | 76,661,952 |
| Inhibitory neurons (GABA, glutamate) | 21,547 |
| Histamine neurons in the core (counted excitatory) | 8 |

LIF units with the Shiu parameters (`flybrain.core.params.LIFParams`), delay and refractory period of 2
steps at dt 1 ms and 18 and 22 steps at 0.1 ms; weights g x sign x count with g the per-synapse gain
(Shiu 0.275 mV); the docs/05 background drive is one constant current into every core neuron (mV of
steady depolarisation; the threshold sits 7 mV above rest). Every run starts with v uniform in
[v_reset, v_th) per neuron (seeded), so the uniform drive does not fire every neuron in one step.

## Benchmark (docs/04 E1 item 5, first CPU numbers)

`polite_run -c 16 -m 64G`, torch 16 threads, shared workstation (load average about 9 on 64 cores).
200 ms of model time from the random start, gain 0.275 mV, drive 7.7 mV (1.1 x 7 mV).

| Quantity | dt 1 ms | dt 0.1 ms |
|---|---|---|
| qRTF (wall over model time, core only, no front end or I/O) | **3.9** (3.6 to 4.1 over three runs) | **9.8** (9.5 to 9.8) |
| Against the docs/04 threshold 0.1 | FAIL, 39 times too slow | FAIL |
| Mean rate | 34.5 Hz | 32.2 Hz |
| Neurons above 100 Hz | 11.5% | 10.7% |
| Superclasses in the 0.5 to 5 Hz band | 2 of 25 | 2 of 25 |

| Build step | Value |
|---|---|
| Load male-cns (loader, all neurons) | 6 s with a warm page cache, 17 s cold |
| Core selection and CSR | 0.2 s |
| Engine CSR tensors (float32 values, int64 indices) | 0.17 GB |
| Peak RSS of the process | 8.5 GB (set by the loader; the engine adds nothing visible) |

What the numbers say: at dt 0.1 ms the cost is about 1 ms per step for 70,722 neurons, which is the
per-step floor of this Python-stepped torch engine on CPU; at dt 1 ms it is about 4 ms per step, most of it
spike propagation at these high rates (about 2,400 spikes per step at 34 Hz, mean out-degree 195). Even at
in-band rates the per-step floor alone keeps CPU qRTF at dt 1 ms near 1, so **the CPU fails the 0.1
threshold by an order of magnitude or more, as expected**. The docs/04 criterion counts the front end and
I/O as well. The GPU number waits for the GPU gate; the same script runs there unchanged once a device
option is added (not added now, nothing uses it). Rates at dt 0.1 and 1 ms differ by about 7% here (not a
parity test: different steps give different trajectories in this regime).

## Regime check on the connectome (docs/04 E1 item 4)

Grid [design, chosen here]: gain 0.06875, 0.1375, 0.275, 0.55 mV (Shiu times 0.25, 0.5, 1, 2) by drive
7.14, 7.7, 8.75, 10.5 mV (1.02, 1.1, 1.25, 1.5 times the 7 mV gap; an isolated neuron fires 12, 20, 29 and
42 Hz). 200 ms warm-up, 500 ms recorded, dt 1 ms, seed 0. A drive at or below 7 mV leaves the core
silent (no other input, no noise; checked in the unit tests), so the grid starts just above threshold.
Band 0.5 to 5 Hz per superclass mean, **a placeholder** (docs/04 1.3 "design"; the PI sets it).

Superclasses in band (of 25) / share of neurons above 100 Hz:

| gain \ drive | 7.14 | 7.7 | 8.75 | 10.5 |
|---|---|---|---|---|
| 0.06875 | 1 / 0.87% | 0 / 1.05% | 0 / 1.41% | 0 / 2.49% |
| 0.1375 | 3 / 6.88% | 1 / 7.00% | 0 / 8.46% | 0 / 9.88% |
| 0.275 | 3 / 11.9% | 2 / 12.2% | 1 / 13.2% | 0 / 15.2% |
| 0.55 | 0 / 19.0% | 1 / 19.1% | 2 / 20.4% | 1 / 22.5% |

**Verdict: FAIL on the connectome** (no point near 80% in band; the best reaches 3 of 25, 12%). With the
`_tbc` superclasses folded into their parents (20 groups) the best is 10%; the reading does not matter.

What the grid shows: under a suprathreshold constant current the core splits into a silent part (29 to
50% of neurons, inhibited) and a part firing tonically at 10 to 60 Hz superclass means; the mean rate
stays at or above about 16 Hz. Raising the gain silences more neurons but drives the rest faster (the share
above 100 Hz rises from about 1% to 20%); raising the drive raises everything. Only the lowest gain with
the lowest drive meets the 100 Hz criterion (0.87%), and there only 1 superclass (sensory_descending,
12 neurons) is in band. A deterministic constant current cannot place a neuron in 0.5 to 5 Hz on its own
(that needs a drive within about 0.0004 mV of threshold), so low rates would have to come from recurrent
inhibition, and they do not. This is the docs/04 E1 item 4 failure branch: Poisson background, or
afferent-only drive as in the Shiu model, replaces the constant current and the check reruns. Pilot
instances: none were on disk at the time of the run (the ladder agent runs in parallel); the verdict file
says so (`verdict.note`).

**Spectral radius** (descriptor only, power iteration on count x sign, 400 iterations, growth rate over
the second half): 4,089 synapses, i.e. 281, 562, 1,124 and 2,249 mV at the four gains. Not a stability
indicator for this spiking network (docs/04 1.3).

**Echo state** (docs/04 1.9 item 4, simplest form) at the best point (0.06875 mV, 7.14 mV): two runs from
different random initial states, same drive, 2 s; DN rates filtered with tau_r = 50 ms, z-scored per DN
over both runs (SD floored at 1 Hz). The RMS difference stays near 1.1 SD (final 1.07; median over the
second second 1.11) against the 5% criterion: **FAIL**, the DN rates do not forget the initial state
within 1 s (the 1 s window assumes s = 1 until s is fixed). Mean DN rate 11.3 Hz.

## Choices made here (design, for review)

1. **Grid values** above (gain 0.25 to 2 times Shiu, drive 1.02 to 1.5 times threshold). docs/04 1.3 fixes
   a 4 x 4 grid and the gain-grid centre at E1 but not the values.
2. **Random initial v** per neuron and trial, uniform between reset and threshold, seeded.
3. **Short runs**: 200 ms warm-up and 500 ms recorded per grid point (2 Hz rate resolution per neuron;
   superclass means are finer).
4. **"Best point"** for the echo-state check and the figures: most superclasses in band among points under
   1% above 100 Hz (all points if none is), ties to the lower gain then the lower drive (docs/04 1.3).
5. **All core-to-core edges**, including the fixed interface edges inside the core (VPN to VPN, edges with
   most synapses in optic-lobe ROIs); the interface tie rule does not touch the connectome run. For an
   instance, `instance_weights` adds the source's fixed core edges under the instance's own tie rule
   (read from its manifest) to its rewired edges, so both readings run as generated.
6. **Superclasses as annotated** (25, `_tbc` separate) for the criterion, the folded reading reported
   beside it.
7. **Afferents and the 100 Hz share**: every core neuron receives the constant drive, so none is left out
   of the share above 100 Hz (the sprint 2 question about Poisson-driven afferents arises only under the
   fallback drive).

## Open decisions for the PI

1. **Regime band** (0.5 to 5 Hz placeholder). It does not change the verdict here: the superclass means lie
   between 1.8 and 31 Hz at the best point.
2. **The fallback drive**: Poisson background into every core neuron, or afferent-only drive as in the
   Shiu model (and which superclasses count as afferent). The constant current fails the check; the
   fallback grid needs its own design values (rate and weight of the Poisson input against gain).
3. **Grid values** for the registered check (choice 1).
4. **Synapse threshold of 5**: not applied (all 13.8 M core edges, any count).
5. **Histamine sign**: 8 core neurons are histamine (counted excitatory); negligible here.
6. **qRTF scope**: the 0.1 criterion is for the full core with front end and I/O on the workstation GPU;
   the CPU number is reported as context only.
7. **DN-projecting rule** and the **interface tie rule** are not used by this check; nothing here
   pre-empts them.

## Reproduce

```bash
export PATH=$HOME/.local/bin:$PATH
scripts/polite_run.sh -c 16 -m 64G -- uv run --frozen python -I scripts/run_regime_check.py bench
scripts/polite_run.sh -c 16 -m 64G -t regime-grid -- \
    uv run --frozen python -I scripts/run_regime_check.py grid \
    --instances data/derived/ladder/identity/<id> data/derived/ladder/N1/* ...
```

Amendment (2026-10-07, after review): `grid` now takes the connectome only as the ladder's identity
instance (required among `--instances`, named `identity-<id>`), so no code path or name singles it out;
the connectome passes when every identity instance passes. Run f226dce771b0434b used the direct path
under the name `connectome`; the identity instances give the same core matrix bit for bit (13,762,528
entries, 0 differing; guarded by `tests/invariance/test_ladder.py`). The DN-pool rows of the echo-state
check are now looked up with a checked index. The rung label selects only the pass rule (docs/04 E1 item 4:
every `identity/` instance must pass, at least 90% of any other rung's); the simulation path is the same for every
instance (docs/06 principle 6).

The bench takes about 30 s and the grid about 70 s per network on 16 capped cores (16 points of 700 ms
at qRTF 2.5 to 8, the spectral radius, a 2 s echo-state run with two trials).
