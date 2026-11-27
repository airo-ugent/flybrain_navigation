# WP3 record: task-independent descriptors (docs/04 E2; docs/01 "Echo state and descriptors")

Status: recorded 2026-10-08, sprint 6 task 5. Authorities: docs/04 E2 ("Descriptors"), docs/01 section 5
("Echo state and descriptors"; the plan's section 5.9 is the D1 gate, so the set is taken from that
paragraph), docs/06 sections 2.1 (`descriptors/`) and 4.2 (`descriptors/<hash>/`). Code:
`flybrain/descriptors/` (`capacity`, `states`, `graph`, `drive`, `figure`), `scripts/run_descriptors.py`,
config `experiments/E2_ladder/descriptors.yaml`; tests `tests/unit/test_descriptors.py` (12, synthetic,
known answers). No function receives an argument that identifies the connectome: every instance
directory, the identity instance included, takes the same path; only the figure draws rung `identity`
as the reference line.

## The set and how each is computed

| Descriptor | Reference | Computed on | Function |
|---|---|---|---|
| Memory capacity | @dambre2012information | DN states of the 20 s run, held-out | `capacity.capacity_cv`, degree-1 targets u(t - k), k = 0..50 frames |
| IPC, degrees 1 to 3 (per instance) | @dambre2012information | as above | Legendre-product targets, degree 2 and 3 with delays up to 5 frames |
| Full IPC (subset) | @dambre2012information | one 1,000 s run, training-set estimator with the finite-sample threshold | `capacity.ipc` |
| Kernel and generalisation rank | @legenstein2007edge | the rank run (below) | `states.ranks` |
| Participation ratio | | z-scored DN states, i.i.d. part of the 20 s run | `states.participation_ratio` |
| Echo state | @manjunath2013echo, docs/04 1.9 item 4 | trials 0 and 1 of the 20 s run | `states.echo_state` (the regime-check rule: tolerance 0.05 SD, SD floor 1 Hz, 1 s window) |
| Conditional Lyapunov exponent | [verify: Verstraeten and Schrauwen 2009, not in references.bib; docs/03 notes it] | trials 0 and 2 of the 20 s run | `states.lyapunov_exponent` |
| Raw spectral radius | @rajan2006eigenvalue; @churchland2026determinants | count x sign core matrix | `flybrain.core.regime_check.spectral_radius` (reused) |
| Path-length profile | | fewest synapses from the VPN set to each DN-pool neuron | `graph.path_length_profile` |
| Laplacian spectral gap | @pex2026stability | normalised Laplacian of abs(W) + abs(W)', largest component | `graph.spectral_gap` |

Comparison with @kalajdzic2026flybrainreservoir (an ESN with its own input and units) is left to the
paper text: our memory capacity is of a spiking core read from 1,316 DN filtered rates, not comparable in
absolute value.

## Drive and input (choices made here, [design])

- **Operating point**: the regime-check stand-in, Poisson background 2 Hz into every core neuron at gain
  0.06875 mV (docs/decisions/wp1-regime-fallback.md), Shiu kicks shared by all trials of a run (common
  random numbers), drawn per 10 s chunk (`drive.chunk_seed` in the frozen run; now derived inline from
  SeedSequence((seed, 20, chunk)) in `drive.run_states`, same seed). s = 1. Instances: ladder/0.3 under
  ties_fixed (the tie rule is open). LPi and Li units off (they are not core neurons). No synapse
  threshold.
- **Input**: scalar u i.i.d. uniform on [-1, 1], held for one 20 ms frame (the flyvis step), into every
  VPN of the frozen input map (8,726) as amp x sign_i x u, sign_i = +1 or -1 at random (seeded), through
  the core's 5 ms synaptic filter (added to g each step, as the D1 chain adds front-end currents). The
  scalar input and the sign split are this record's; a front-end-shaped input would change every number.
- **Amplitude**: the grid value (2 to 200 mV) whose mean VPN rate on the VPNs alone (VPN-to-VPN edges,
  central input cut) is nearest 30 Hz on the first 2 s of input: the g_fe stand-in rule of the D1 gates,
  not registered. It is computed per instance on its own weights; edges onto VPNs are fixed interface, so
  it is identical across instances (`amplitude_identical` in results.yaml checks it). Smoke: 50 mV
  (30.4 Hz; 20 mV gave 12 Hz, 100 mV 48 Hz).
- **Rank threshold, chosen on connectome data**: both ranks count singular values above 10% of the kernel
  matrix's largest (`rank_tol: 0.1`). The value was set after seeing the smoke connectome's spectra
  (estimators item 3): a connectome-dependent design choice, declared here as docs/06 principle 6 and
  the D2 rule require. The threshold-free `spectrum_contrast` (estimators item 3) sits beside the ranks.
- **State**: DN filtered rates (tau_r = 50 ms, s = 1, `flybrain.readout.features` constants) at the end of
  each frame; z-scored with the i.i.d. part's mean and max(SD, 1 Hz) where a scale matters.
- **20 s run, 3 trials** (1,000 frames): frames 0 to 49 wash-out, 50 to 999 i.i.d. for the capacities
  (the last 10 left for the future-input targets). Trial 1 starts from other random v (echo state);
  trial 2 starts from trial 0's v and gets one extra kick in one seeded VPN at frame 50. The two
  trajectories are identical before the kick (distance exactly 0, checked per instance).
- **Rank run**: 2 x 25 trials from one initial state with the same Poisson kicks and the same 50
  wash-out frames, then 25 frames (500 ms) of i.i.d. input per trial (kernel) or of one template plus
  Gaussian noise SD 0.1, clipped (generalisation). Ranks of the z-scored DN states at the last frame,
  centred over trials (so at most 24).

## Estimators (choices made here)

1. **Held-out capacities for the 20 s run.** 940 samples against 1,316 DN columns: Dambre's training-set
   estimator would give capacity 1 for everything. Capacity = max(0, R²) of nested-CV ridge predictions
   (RO-lin's lambda grid and folds, 1 s blocks, lambda per target by the inner folds). Clipping at 0 adds
   a small positive bias; ten future-input targets u(t + k), whose true capacity is 0 by causality, are
   computed beside them and their sum reported as `null_capacity` (smoke: 0.0004 to 0.0009 over 10
   targets, so the bias is negligible).
2. **Full IPC** follows Dambre: training-set capacity of each Legendre-product target by projection on an
   orthonormal basis of the standardised states (rank r by SVD), and capacities below the threshold set
   to zero. The threshold is the (1 - p) quantile of the null distribution of that estimator,
   Beta(r/2, (T - r)/2) for a target independent of the states (p = 1e-6) [verify: Dambre's exact
   threshold rule; this is the same chi-square argument in exact form]. Search: degree d from 1, the
   largest delay from 0 up to `full_max_delays[d - 1]` (200, 60, 30, 15, 10, 8, 6 frames), stopping a
   degree after 3 delays in a row add nothing and the degrees at the first one without capacity, or at
   the end of the list (seven degrees). Each degree's last row says whether it stopped on patience or on
   the delay cap; since the review the result also says `stopped: empty_degree` or `degree_cap`. With
   `degree_cap` the total is **a lower bound**, not Dambre's stopped sum (the figure marks it "≥"). T = 50,000 frames (1,000 s) after
   a 200-frame wash-out, so T / r is about 38 and the threshold about 0.03: capacities below that are lost.
3. **Ranks.** Both ranks count singular values above one threshold, 10% of the kernel matrix's largest.
   A threshold relative to each matrix's own largest value saturated both ranks in the smoke (49 of 49
   at 1% with 50 trials per kind, connectome and N5), because any input difference changes spikes; with
   the kernel matrix as the reference the smoke connectome gave 30 (kernel) and 18 (generalisation) at
   10%, 48 and 44 at 5%. **The 10% value was chosen after seeing these connectome spectra** (smoke, not
   kept); both spectra are saved per instance (`kernel_singular`, `generalisation_singular`) so any
   threshold can be applied later. **In the run (25 trials per kind) both ranks saturate again on the
   connectome (24 and 24 at 10%)**: the value chosen on 50-trial spectra does not carry over. The
   connectome's spectra (kernel 43, 30, 14, 12.5, ... 5.1; generalisation 18, 14, 12, 11, ... 5.0) differ
   only in their top one or two values. The tails are flat and nearly equal, the spread a small input
   difference reaches through the core (compare the positive Lyapunov exponent). At 20%, 30% and 50% the
   pairs are 12/10, 3/2 and 2/0. As implemented, the rank pair does not separate kernel from
   generalisation quality here. It was not re-tuned again on connectome data; see the open decisions.
   Since the review, `states.spectrum_contrast` reports a threshold-free comparison beside the ranks:
   sum over the ordered singular values of (s_kernel - s_generalisation) / sum s_kernel (0 when the
   template noise spreads the states as far as distinct inputs, 1 when it does not spread them).
4. **Lyapunov exponent**: least-squares slope of ln d over the 500 ms from the first sample where the
   perturbed copy differs, d the RMS over DNs of the z-scored difference; the final distance is reported
   beside it (a positive early slope with a final distance of 0 means the perturbation grew and died, as
   N5 in the smoke).
5. **Path-length profile**: unweighted fewest-synapse distance from any VPN to each DN-pool neuron (BFS on
   core edges of either sign). **Spectral gap**: lambda_2 of the normalised Laplacian of the symmetrised
   synapse-count matrix on its largest connected component (206 components in the core; 70,515 neurons in
   the largest on the connectome).

## Cost (measured)

CPU, 8 cores (polite_run -c 8): loading an instance 14 s, spectral radius about 15 s, spectral gap 4 s,
calibration a few seconds, 20 s run with 3 trials about 60 to 70 s (1.2 s wall per model second at
batch 1 without input, slower with the VPNs at 30 Hz), rank run with 100 trials of 1.5 s 260 to 360 s in
the smoke (now 50 trials, 2 x 25: about half), capacities about 10 s. The long run for the full IPC: 1.75 to
1.9 s wall per model second, so about 30 min per instance for 1,000 s; the IPC projection itself takes
seconds to minutes.

## Run

`data/derived/descriptors/d09dac4d87533e66/` (run `e2-descriptors-d09dac4d87533e66`, MLflow experiment
"E2-descriptors", run `5a7f55519fa34420bcfe193e1e9d3ce0`; log `$FLYBRAIN_DATA/logs/descriptors.log`),
started 2026-10-08 18:07 from a dirty tree on 04e3009. Instances (ladder/0.3, ties_fixed): identity
`abdbef8fd7035e0b`; N5 `a9f549648f7e40d5`, `695045d3bf22fafb`, `1c555d1d29e6fced` (seeds 0 to 2); N1
`8b236d4a81471fd0`, `af82dc0027836858`, `c11471884d0c87ec`; N3c `8a1dad6be2ceefc7`, `6b2b2ce3aa42bd2b`,
`f8fe9ca7a9475f22` (N3c the type-level stand-in, change share 0.82 beside it, failing its own 90% change
check). Full IPC: identity, N1 seed 0, N5 seed 0. Outputs: results.yaml, descriptors.csv, one
states_<instance>.npz per instance (20 s states of the 3 trials, rank-run spectra, capacities), figures in
`data/figures/E2_descriptors/e2-descriptors-d09dac4d87533e66/`. The long-run states are not stored (they
regenerate from the seeds). The run started before the review fixes, so its results.yaml has no
`spectrum_contrast` and no `stopped` key (computed below from the saved spectra and the by-degree sums).

### Results (run finished 20:09, exit 0)

Echo state (docs/04 1.9 item 4: trials 0 and 1 from different initial states under the same input must
come within 0.05 SD within 1 s and stay there): **every instance fails at the stand-in operating point.**

| Instance | settles (ms) | distance at 20 s | median, last half | Lyapunov (1/s), final distance | spectrum contrast | kernel / generalisation rank |
|---|---|---|---|---|---|---|
| connectome | never | 0.44 | 0.25 | 2.03, 0.21 | 0.23 | 24 / 24 |
| N5 a9f549 | 2,660 | 0 | 0 | 7.28, 0.10 | 0.44 | 23 / 15 |
| N5 695045 | never | 0.10 | 0.12 | nan, 0 | 0.44 | 23 / 14 |
| N5 1c555d | 2,940 | 0 | 0 | -21.0, 0 | 0.43 | 23 / 15 |
| N1 8b236d | never | 0.22 | 0.29 | 2.76, 0.23 | 0.25 | 24 / 24 |
| N1 af82dc | never | 0.24 | 0.27 | 3.84, 0.24 | 0.26 | 24 / 24 |
| N1 c11471 | never | 0.22 | 0.27 | 5.83, 0.22 | 0.33 | 24 / 24 |
| N3c 8a1dad | never | 0.24 | 0.26 | 5.81, 0.27 | 0.33 | 24 / 23 |
| N3c 6b2b2c | never | 0.20 | 0.26 | 8.04, 0.20 | 0.33 | 24 / 24 |
| N3c f8fe9c | never | 0.23 | 0.27 | 1.79, 0.21 | 0.25 | 24 / 24 |

Two N5 instances converge, but after 2.7 and 2.9 s, outside the 1 s window; N5 695045 and every
connectome, N1 and N3c instance keep a distance of 0.1 to 0.3 SD to the end, beside positive conditional
Lyapunov exponents. Under docs/04 1.9 item 4 that flags the condition degenerate for every instance at
this drive: it bears on the regime-drive decision (open decisions 5). The spectrum contrast (computed
after the run from the saved `kernel_singular` and `generalisation_singular`) separates the rungs where
the ranks do not: N5 0.43 to 0.44, N1 0.25 to 0.33, N3c 0.25 to 0.33, connectome 0.23.

Full IPC (rank 1,316, threshold 0.0315, every degree stopped on patience, so every search ended at the
seven-degree cap and every total is **a lower bound**):

| Instance | total | degrees 1 to 7 | 1,000 s run |
|---|---|---|---|
| connectome | >= 12.13 | 1.44, 2.91, 1.58, 2.35, 1.19, 1.73, 0.92 | 2,113 s |
| N1 8b236d | >= 11.06 | 1.58, 2.31, 1.60, 2.04, 1.26, 1.39, 0.88 | 1,478 s |
| N5 a9f549 | >= 12.06 | 1.72, 2.35, 1.80, 1.98, 1.47, 1.53, 1.21 | 1,340 s |

The `ipc_full` figure was redrawn from results.yaml after the review (light and dark, same directory,
re-logged to MLflow run 5a7f55519fa34420bcfe193e1e9d3ce0): totals marked "≥", the rank (1,316) moved
from a dashed tick, which flattened the bars to the floor of a 0 to 1,300 axis, to the tick labels.

## Smoke (scratch, not kept; connectome and N5 seed 0, rank run with 50 trials per kind)

| | connectome | N5 a9f549 |
|---|---|---|
| Memory capacity (held-out) | 1.04 | 1.25 |
| Capacity degrees 1 to 3 | 2.64 | 2.73 |
| Participation ratio | 132 | 51 |
| Lyapunov (1/s), final distance | 2.0, 0.21 | 7.3, 0.00 |
| Echo state (input-driven) | FAIL (no settling, 0.25 SD) | settles at 2.66 s (FAIL at the 1 s window) |
| Raw spectral radius | 4,089 | 461 |
| Spectral gap | 0.037 | 0.184 |
| Mean synapses VPN to DN | 1.46 | 1.01 |

Capacity peaks at one frame (20 ms) and is gone by about 150 ms in both; degree-2 capacity is as large as
the memory capacity, from the sign split (the DN pool reads |u| through the ON and OFF VPN halves).

## Open decisions for the PI

1. The input itself (scalar, sign split, 20 ms frames, amplitude by the 30 Hz g_fe stand-in): a
   descriptor input is not in the plan; the alternative is front-end-shaped input from the replay.
2. The ranks: both saturate at the registered threshold (10% of the kernel matrix's largest singular
   value, chosen after the smoke). Options: a threshold registered from a null (e.g. the
   generalisation tail), more trials, a smaller input noise, or report the leading singular values (or
   the kernel-minus-generalisation spectrum, now `spectrum_contrast`) in place of a rank. Also the rank-run size (25 trials per
   kind, 500 ms segment, noise SD 0.1).
3. The full-IPC length (1,000 s: threshold about 0.03) and p; Dambre's own threshold rule [verify]; and
   the degree cap (seven degrees; the connectome's degree 7 still holds 0.92, so its total is a lower
   bound): extend the degree list (degrees 8 and 9 with small delay caps are cheap once the 1,000 s run
   exists) or keep the cap and report "at least".
4. Held-out (20 s) against training-set (full) capacities: two estimators, so the per-instance memory
   capacity and the full IPC's degree-1 sum are not the same number.
5. **The regime drive and band, given the echo-state outcome**: at the Poisson stand-in every instance
   fails the input-dependent echo-state check (results above), the connectome included, with positive
   conditional Lyapunov exponents on all but two N5 instances. Unchanged and not pre-empted: the regime
   drive (Poisson stand-in), the band, g_fe (30 Hz stand-in),
   the tie rule (ties_fixed), s (1), the type-level rung (N3c as stand-in), units off, no synapse
   threshold, histamine, the DN-projecting rule.

## Reproduce

```bash
export PATH=$HOME/.local/bin:$PATH
L=data/derived/ladder
scripts/polite_run.sh -c 8 -m 48G -t descriptors -- uv run --frozen --extra frontend python -I \
    scripts/run_descriptors.py --instances $L/identity/abdbef8fd7035e0b $L/N5/a9f549648f7e40d5 \
    $L/N5/695045d3bf22fafb $L/N5/1c555d1d29e6fced $L/N1/8b236d4a81471fd0 $L/N1/af82dc0027836858 \
    $L/N1/c11471884d0c87ec $L/N3c/8a1dad6be2ceefc7 $L/N3c/6b2b2ce3aa42bd2b $L/N3c/f8fe9ca7a9475f22 \
    --full-ipc $L/identity/abdbef8fd7035e0b $L/N1/8b236d4a81471fd0 $L/N5/a9f549648f7e40d5
```
