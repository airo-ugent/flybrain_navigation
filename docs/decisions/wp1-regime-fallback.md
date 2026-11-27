# WP1 record: the regime check under the two fallback drives, and the GPU qRTF of the core

Status: recorded 2026-10-07, sprint 5 (docs/04 E1 items 4 and 5, section 1.3; docs/05 section 4.1;
follows docs/decisions/wp1-core-cpu-benchmark.md, whose constant-current grid failed). Facts first, then
the choices made here, then the open items for the PI. Runs from a dirty tree on 2942e60 (sprint 5 work
uncommitted).

## Sources and outputs

| Item | Value |
|---|---|
| Code | `flybrain/core/operating_point.py` (`drive_targets`, `poisson_events`, `driven_engine`; `core_engine` takes `device`), `flybrain/core/regime_check.py` (`echo_state` takes the drive), `flybrain/core/torch_csr.py` (scheduled kicks grouped by sort, same result), `scripts/run_regime_check.py` (modes `bench`, `grid`, `qrtf`); tests `tests/unit/test_regime_check.py` (13) |
| Configs | `experiments/E1_engine_gate/regime_check_fallback.yaml` (hash `ec9346bc…`), `regime_check_qrtf.yaml` (`c7506bd0…`); `regime_check.yaml` unchanged, its config hash still `c5df0a31…07936` |
| Networks | male-cns v1.0 core (70,722 neurons) as the ladder identity instances under both tie rules (`identity/abdbef8fd7035e0b` ties_fixed, `identity/b1e470177c01d74f` ties_rewired) and every ladder/0.3 pilot instance of N5 and N1 (seeds 0 to 4 per tie rule: 10 per rung); the ladder/0.2 instances on disk are not used |
| Grid run | `data/derived/E1_regime_check/b306caf9c2f03271/`; MLflow "E1-regime", run `0f0889151f0f4b25a29be9525ca74fe3`; figures `data/figures/E1_regime/e1-regime-fallback-grid-b306caf9c2f03271/` (light and dark, 3 per network and drive); log `$FLYBRAIN_DATA/logs/regime-fallback.log` |
| GPU run | `data/derived/E1_regime_check/e5990b582558f17d/`; MLflow "E1-regime", run `00361f31e5534119928f022e5a874398`; log `$FLYBRAIN_DATA/logs/qrtf-gpu.log` |

A first grid attempt (run `bce1332faeeca490`, MLflow `805e4dc4…`, tagged `superseded`, FAILED) gave the
same numbers but crashed writing `results.yaml` (a numpy scalar in the echo-state settle time, now a float
and guarded by a test); its directory was deleted. The GPU run predates that one-line fix, which is not on
its code path. Grid: `polite_run -c 8 -m 48G`, 23 min for 22 networks and both drives at dt 1 ms on CPU
(the full set, no reduction needed). GPU: `polite_run -c 4 -m 16G -g 0` with 21.3 GB free on GPU 0, peak
0.47 GB allocated by the run, 1.5 min.

## The two drives

Same machinery as the constant current: the registered gain axis (0.06875, 0.1375, 0.275, 0.55 mV),
a 4-value drive axis, 200 ms warm-up, 500 ms recorded, seed 0, random initial v, the same pass rule
(at least 80% of the 25 superclasses with their mean in band and under 1% of neurons above 100 Hz) and
the same best-point rule and echo-state check. The band is the **0.5 to 5 Hz placeholder**.

- **poisson**: independent Poisson background into every core neuron, at 0.25, 0.5, 1 and 2 Hz.
- **afferent**: Poisson input onto the sensory afferents only (`cb_sensory`, `vnc_sensory`,
  `sensory_ascending`, `sensory_descending`, `_tbc` read as the parent: 11,839 neurons), at 1, 3, 10 and
  30 Hz; every other core neuron receives only recurrent input (as in the Shiu model, which is silent
  except through its stimulated afferents; here the front end is absent too, so the VPNs are silent
  except through the core).

Each event is Shiu's kick of w_syn x f_poi on v (17 to 138 mV over the gains, above the 7 mV gap), so it
fires its target unless that neuron is refractory.

## Results (dt 1 ms, CPU)

Per drive, the best grid point; ranges over the 10 instances of a rung (5 per tie rule). The two identity
instances (one per tie rule) give the same numbers to the last digit, and every rung's pass count is the
same under both tie rules:

| Drive | Network | Best point | Superclasses in band | Above 100 Hz | Mean rate | Echo state | Passing |
|---|---|---|---|---|---|---|---|
| poisson | connectome | 0.06875 mV, 2 Hz | 24 / 25 (96%; folded 100%) | 0.40% | 3.40 Hz | FAIL (RMS 0.18 SD, no settling) | pass |
| poisson | N5 | 0.06875 mV, 2 Hz (all 10) | 24 / 25 (all 10) | 0.00% | 2.13 to 2.14 Hz | PASS, all 10 (settle 106 to 214 ms) | 10 / 10 |
| poisson | N1 | 0.06875 mV, 2 Hz (all 10) | 24 / 25 (all 10) | 0.00 to 0.01% | 2.14 to 2.19 Hz | FAIL, all 10 (RMS 0.12 to 0.17 SD) | 10 / 10 |
| afferent | connectome | 0.1375 mV, 1 Hz | 13 / 25 (52%) | 0.63% | 4.75 Hz | FAIL (RMS 0.39 SD) | fail |
| afferent | N5 | 0.275 mV, 3 Hz | 15 to 18 / 25 (60 to 72%) | 0.00 to 0.01% | 1.4 to 1.6 Hz | FAIL, all 10 (RMS 0.47 to 0.51) | 0 / 10 |
| afferent | N1 | 0.1375 mV, 3 Hz | 8 to 17 / 25 (32 to 68%) | 0.00 to 0.28% | 0.65 to 2.7 Hz | FAIL, all 10 (RMS 0.31 to 0.58) | 0 / 10 |

**Verdict under the placeholder band: the Poisson background passes** (connectome and 10 of 10 pilot
instances of N5 and of N1 under each tie rule, so at least 90% of each rung); **the afferent-only drive
fails** everywhere (no grid point passes on any network). The echo-state check fails on the connectome
under both drives.

Connectome grid (superclasses in band of 25 / share above 100 Hz; rows gain, columns drive):

| poisson: gain \ Hz | 0.25 | 0.5 | 1 | 2 |
|---|---|---|---|---|
| 0.06875 | 1 / 0.00% | 16 / 0.36% | **23 / 0.40%** | **24 / 0.40%** |
| 0.1375 | 7 / 1.21% | 14 / 1.27% | 18 / 1.24% | 17 / 1.34% |
| 0.275 | 6 / 8.89% | 9 / 8.92% | 12 / 8.85% | 12 / 8.94% |
| 0.55 | 2 / 13.7% | 5 / 14.0% | 8 / 14.0% | 9 / 13.9% |

| afferent: gain \ Hz | 1 | 3 | 10 | 30 |
|---|---|---|---|---|
| 0.06875 | 7 / 0.00% | 8 / 0.05% | 3 / 0.41% | 6 / 0.62% |
| 0.1375 | 13 / 0.63% | 14 / 1.18% | 7 / 1.27% | 4 / 1.72% |
| 0.275 | 11 / 8.84% | 10 / 8.90% | 4 / 9.09% | 3 / 9.78% |
| 0.55 | 6 / 13.7% | 6 / 13.7% | 1 / 14.0% | 1 / 15.4% |

What the numbers say (read these before registering the Poisson drive):

1. **The Poisson pass is close to set by the drive itself.** At the passing points the gain is the
   lowest of the grid and recurrence adds little: the median neuron fires 2.0 Hz, exactly the injected
   rate, 36% of neurons are silent over the 500 ms window (e^-1 = 37% of neurons get no kick at 2 Hz),
   and on N5 and N1 the mean rate is the injected 2 Hz less the refractory loss. Only 54% of neurons lie in
   0.5 to 5 Hz; the superclass means pass because each neuron fires about the kick rate. The connectome
   differs from its nulls by a recurrent tail (mean 3.40 Hz, 0.40% above 100 Hz, against 0.00% to 0.01%).
   The best point sits in the grid's corner (lowest gain, highest rate), so the registered optimum depends
   on the grid's extent. From gain 0.1375 up the connectome has more than 1% above 100 Hz at every rate.
2. **The superclass that fails** at the Poisson best point is `descending_neuron_tbc` (2 neurons, both
   without a kick in the window). With the `_tbc` groups folded into their parents all superclasses pass.
3. **Afferent-only** leaves 76 to 86% of the core silent at its best points. On the connectome
   (0.1375 mV, 1 Hz) 12 superclasses miss the band: 8 are silent (`ENS`, `cb_efferent`, `cb_endocrine`,
   `efferent_descending`, `vnc_endocrine`, `vnc_tbc`, `visual_projection_tbc`, `descending_neuron_tbc`),
   `visual_projection` 0.08 Hz, `vnc_efferent` 0.3 Hz, `vnc_intrinsic` 0.36 Hz and `cb_intrinsic` 9.5 Hz.
   Above 5 Hz the seven afferent superclasses (with `_tbc`) themselves leave the band (they fire at the
   drive rate), which caps the in-band share at 18 of 25 = 72% for any drive of 10 Hz or more.
4. **Echo state** (two initial states, the same Poisson events, DN rates filtered at 50 ms, 5% of the SD
   within 1 s): N5 converges exactly (RMS 0 after 106 to 214 ms); the connectome (RMS 0.18 SD) and N1
   (0.12 to 0.17 SD) do not, under the Poisson drive; under afferent drive nothing converges (0.31 to
   0.58 SD). The connectome's DN trajectories keep a memory of the initial state at the operating point
   that passes the rate criterion. docs/04 1.9 item 4 uses the echo-state check per instance; how a
   failure counts (exclusion, a secondary analysis, or a different operating point) is not settled here.
5. Rates are 2 Hz-quantised per neuron (500 ms window); superclass means are finer.

## GPU qRTF (docs/04 E1 item 5, the D1 engine row)

Full core (70,722 neurons, 13.8 M edges, CSR tensors 0.17 GB), torch CSR on GPU 0 (RTX PRO 6000 Blackwell
Workstation Edition, CUDA 13.0, torch 2.14.1; run-card hardware field filled), shared with another
user's server. 100 ms untimed warm-up, then 1 s of model time timed (s = 1). "Filter": a held random VPN
current (SD 1 mV, a new 20 ms frame copied from the host each frame) enters g of the 8,726 VPNs through
the 5 ms synaptic filter every step, as in the D1 chain; without it, the core steps alone. qRTF is wall
time over model time for the whole batch. Threshold 0.1 (docs/04 E1, full core with front end and I/O);
neither the front end's own compute nor the simulator I/O is included here.

| Point (mean rate) | dt | batch 1, no filter | batch 1, filter | batch 8, no filter | batch 8, filter |
|---|---|---|---|---|---|
| constant 0.275 mV, 7.7 mV (33 to 35 Hz) | 0.1 ms | 4.02 | 3.85 | 3.76 | 3.82 |
| | 1 ms | 0.353 | 0.372 | 0.737 | 0.762 |
| constant 0.06875 mV, 7.14 mV (15 to 16 Hz) | 0.1 ms | 3.53 | 3.82 | 3.57 | 3.67 |
| | 1 ms | 0.348 | 0.375 | 0.475 | 0.509 |
| poisson 0.06875 mV, 1 Hz (2.1 to 2.4 Hz) | 0.1 ms | 3.88 | 4.06 | 4.42 | 4.30 |
| | 1 ms | 0.381 | 0.403 | 0.388 | 0.399 |

Per-step cost: 0.35 to 0.41 ms at batch 1 for every point and both dts (so qRTF scales with the number of
steps, about 10 times worse at dt 0.1 ms), 0.36 to 0.76 ms at batch 8 (8 trials per step; only the 34 Hz
point at dt 1 ms shows its propagation). The front-end filter adds 0 to 0.03 ms per step (at the level of
run-to-run noise). GPU memory peak 0.17 to 0.47 GB.

**Verdict: FAIL** against 0.1 at both dts: 3.5 to 4 times too slow at dt 1 ms, 35 to 44 times at dt 0.1 ms
(model time, s = 1). With s = 3 (recommended, unregistered) the core runs 333 steps per robot second and
dt 1 ms gives about 0.12 robot-time qRTF, still above 0.1 before the front end and I/O. The cost per step
is flat in the firing rate and the batch, so it is the per-step fixed cost of a Python-stepped engine
(kernel launches and the host synchronisations in each step: the spike count `int(lens.sum())`, the
`nonzero` and the copy of each step's spikes to the host), not the synaptic work. Removing those
synchronisations or capturing the step in a CUDA graph is the obvious next measurement; not tried here.
Batching is cheap: 8 trials cost 0.94 to 2.1 times one trial.

## Choices made here (design, for review)

1. **Drive grids**: Poisson background 0.25 to 2 Hz (spanning the band from below), afferent 1 to 30 Hz in
   half-decades (all under 100 Hz, so the open question whether Poisson-driven afferents count in the
   100 Hz share does not arise). The gain axis is the registered one.
2. **Kick weight** w_syn x f_poi, Shiu's (suprathreshold at every gain); a subthreshold kick at higher
   rates is the other reading of "Poisson background" and would test recurrence more than the injected rate.
3. **Shared events**: Poisson events are drawn once per run (seed 0) and given to every trial alike
   (common random numbers, docs/04 1.4), so the echo-state check compares trials that differ only in their
   initial state. They go through the engine's scheduled-input path, so **the targets keep their 2 ms
   refractory period**; Shiu's Poisson targets have none (the E1 replication keeps Shiu's form).
4. **Afferents** = the four sensory superclasses of the core (with `_tbc`), not the RE2 afferent list.
5. **Both tie rules** run (open decision); they give identical results here.
6. **qRTF operating points**: the CPU bench point, the constant grid's best point and a low-rate Poisson
   point (chosen before the grid finished; the Poisson best point at 2 Hz lies between the last two in
   rate, and the cost is flat in rate).

## Open decisions for the PI

1. **Fallback drive**: register the Poisson background (passes under the placeholder band) or not; the
   afferent-only drive fails. If registered: kick weight (Shiu's suprathreshold kick or a subthreshold
   one), the rate grid (the best point lies on its edge), and whether Poisson targets keep the refractory
   period. To do when it is registered (review 2026-10-08): extend the rate axis past 2 Hz or confirm
   the corner; run N3s or the named type-level rung beside the connectome and the 19 pilot instances
   each of N5, N1 and N3s that docs/04 E1 item 4 names (here 5 per rung and tie rule, so the 90% rule
   meant all 5, and no N3s); and, for a subthreshold kick, decouple the kick from the gain (a fixed kick
   in mV in the config), since w_syn x f_poi now moves the kick with the weights (harmless while every
   kick, 17 to 138 mV, is suprathreshold).
2. **Regime band** (0.5 to 5 Hz placeholder): the Poisson verdict depends on it directly, since the
   superclass means sit near the injected rate.
3. **Echo state** at the operating point: the connectome and N1 fail, N5 passes. Decide how the check
   enters (per instance, exclusion or secondary analysis), and its form (same input events, as here).
4. **qRTF**: the GPU engine fails 0.1 at dt 1 ms by a factor 3.5 at s = 1 (about 1.2 at s = 3); docs/04
   names the rate shadow as the fallback core. Whether to try a graph-captured or synchronisation-free
   step before invoking that fallback.
5. Unchanged and not pre-empted: the interface tie rule (no effect here), the DN-projecting rule,
   histamine (8 core neurons), the synapse threshold (none applied), s, the g_fe target.

## Reproduce

```bash
export PATH=$HOME/.local/bin:$PATH
L=data/derived/ladder
inst="$L/identity/abdbef8fd7035e0b $L/identity/b1e470177c01d74f"
for d in $L/N5/* $L/N1/*; do grep -q "generator: ladder/0.3" $d/manifest.yaml && inst="$inst $d"; done
scripts/polite_run.sh -c 8 -m 48G -t regime-fallback -- uv run --frozen python -I scripts/run_regime_check.py \
    grid --config experiments/E1_engine_gate/regime_check_fallback.yaml --instances $inst
scripts/polite_run.sh -c 4 -m 16G -g 0 -t qrtf-gpu -- uv run --frozen python -I scripts/run_regime_check.py qrtf
```
