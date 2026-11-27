# E1 record: L_fe and L_core measured, and the latency ceiling rerun on them

Status: a smoke under the stand-ins, 2026-10-10 (sprint 15, task 3), **not a gate decision and not a
registration**. Every number below holds only at the stand-in operating point: Poisson background 2 Hz
into every core neuron at gain 0.06875 mV, g_fe 0.05 (from the unregistered 30 Hz target), ties_fixed, no
synapse threshold, histamine excitatory, s = 1 (model time throughout), units off, N3c as the type-level
rung, the CPU torch CSR step (dt 1 ms), flyvis member 000 on the CPU at its 20 ms step. It answers the
D1 note's section 4 row "L_fe and L_core, then compute_s.py" and the "[verify: not timed]" there. The
s record itself is docs/decisions/wp1-time-scaling.md (unchanged); its numbers for the declared bounds
stand.

**Rerun 2026-10-10 (sprint 16, task 2): the final window.** `half_rise` took the final change over
`t >= t[-1] - final_ms`, one sample more than "the last final_ms" (6 front-end samples for 100 ms instead
of 5, 301 core bins for 300 ms instead of 300). The window now matches the docstring and this record:
`t > t[-1] - final_ms`, i.e. exactly final_ms / dt samples (the last sample alone when final_ms is 0, the
half-of-peak use). This choice rather than rewording the docstring because "the last 100 ms" is what the
method says, and because the front end's final current fed to the core (`target`, the mean of the last 5
frames) already used 5 samples, so L_fe's final level and the core's step target now come from the same
window. The step run and the ceiling were repeated with the record's reproduce command; the numbers below
are the rerun's. **Every value moved by less than the bin width** (1 ms core bins, 20 ms front-end
samples): L_fe by under 0.001 ms, each L_core by at most 0.007 ms, the medians' sum 54.541 to 54.543 ms,
the largest values' sum 61.697 to 61.700 ms; every ceiling verdict is unchanged, and the margin of s = 3
in the strictest row goes from 0.126 to 0.123 ms (quoted 0.13, now 0.12). The first run is superseded
(below).

Code: `scripts/run_time_scaling_steps.py` (the step responses; `--scratch DIR` is a probe mode that writes
under DIR with no MLflow; the `--replot DIR` redraw mode that drew the superseded `-r2` figure below was
removed in the quality pass after sprint 16, last present at git 5ad485b),
`scripts/compute_s.py --steps` (its own `compute`, `inputs` and `write_results` with the measured L_fe and
L_core; the runs below were made by a separate `scripts/compute_s_measured.py`, folded into compute_s.py in
the quality pass after sprint 15 with byte-identical results.yaml and ceiling_measured.yaml),
`tests/unit/test_time_scaling_measured.py` (14 tests: the latency arithmetic and its final window, the
paired control, row layout, binning, and that the ceiling with 40 + 20 ms reproduces the wp1-time-scaling.md row 204 / 54.7 /
2.4).

Runs:

- Step responses (sprint 16 rerun, exclusive final window): `e1-time-scaling-steps-320118e10d20e892`,
  `data/derived/E1_time_scaling/320118e10d20e892/` (results.yaml, curves.npz, run_card.yaml; git
  6bf15eb, `git_dirty: true`: the window fix uncommitted), MLflow experiment `E1-time-scaling`, run
  `f542ad757b114d08946f6e4a9572a034`. Figure (light and dark):
  `data/figures/E1_time_scaling/e1-time-scaling-steps-320118e10d20e892/step_responses{,.dark}.{png,svg}`.
  Log `~/data/flybrain/logs/ts-steps-window.log`.
- Ceiling: `time-scaling-measured-20261010T191455`, MLflow run `5b03047bdc7d48ad9c7c3ed8f0ef33ed`;
  results `data/derived/time_scaling/06730666e10c4836/results.yaml` (median) and
  `data/derived/time_scaling/7d1dc9d15e3f9f9d/results.yaml` (upper), summary and figure in
  `data/figures/E1_time_scaling/time-scaling-measured-20261010T191455/` (ceiling_measured.yaml,
  latency_ceiling{,.dark}.{png,svg}, run_card.yaml).
- Superseded (sprint 15, inclusive final window): step run `65908204c8bfaf82` (MLflow
  `f6049ca790d04a0dbc41d9b3afcf7b74`) and ceiling `time-scaling-measured-20261010T173607` (MLflow
  `f5e1697c49824babb50a1f64dcc311cd`, dirs `time_scaling/456a2b52cd1c858b` and `518197fcb09d67f4`); see
  the last section.

Reproduce (CPU only):

    export PATH=$HOME/.local/bin:$PATH
    CUDA_VISIBLE_DEVICES= scripts/polite_run.sh -c 6 -m 32G -g none -t ts-steps -- env CUDA_VISIBLE_DEVICES= \
        uv run --frozen --extra frontend python -I scripts/run_time_scaling_steps.py --trials 24
    uv run --frozen python -I scripts/compute_s.py \
        --steps data/derived/E1_time_scaling/<hash>/results.yaml

## Method

**Networks.** The male-cns connectome and seed 0 of N5, N1 and N3c of the 19-per-rung male-cns ladder
(ladder_floor `bdb15ae76df1d48e`, ladder/0.3, ties_fixed): identity `abdbef8fd7035e0b`, N5
`a9f549648f7e40d5`, N1 `8b236d4a81471fd0`, N3c `8a1dad6be2ceefc7`. docs/05 1.3 asks for medians over the
connectome and the D1 regime-check instances; one instance per rung is a smoke-sized stand-in for that.

**L_fe** (front end, step in the eye image to the VPN current). A full-field luminance step from grey 0.5
to 1.0 (bright) and to 0.0 (dark) [design: full contrast, full field] is rendered through the four fisheye
models, sampled with the frozen input map's W (`68d9cf1e77830221`), run through flyvis at the registered
20 ms step and mapped to VPN currents I_k / g_fe by column_to_vpn (POOLED placeholder rows, units off).
10 grey frames, then 50 step frames. Pooled response: mean over the 8,726 VPNs of |I_k(t) - I_k(onset)|.
Output frame k is the state after integrating input frame k and is placed at the end of that frame; the
step starts at the beginning of its first frame.

**L_core** (core, step in the VPN current to the DN pool). The core (70,722 neurons) runs 300 ms of
warm-up and 300 ms of baseline at the grey current, then the VPN current steps, at a frame boundary and
with no one-frame hold, to the front end's final current of that step (mean of its last 100 ms), through
the core's 5 ms synaptic filter at g_fe 0.05 (the D1 chain's `run_core`). 700 ms after the step. Each
network runs 120 rows: a grey control, the two stepped currents and two "chain" rows (below), 24 trials
each; a trial's five rows start from the same initial state and every row gets the same Poisson events.
Pooled response: the trial mean of the whole DN pool's rate (1,316 DNs, signed mean) **minus the same
trial's control row**, 1 ms bins, centred 9 ms boxcar. The pairing makes the difference exactly zero
before the step and cancels the network's own fluctuations; without it the half-rise latency is
dominated by them (unpaired values in results.yaml range 4.2 to 25.6 ms for the same rows).

**Latency** [design]: the time from the step to the first point at which the pooled response's change
from its pre-step baseline reaches half of its final change (mean over the last 100 ms for the front end,
300 ms for the core: the last 5 front-end samples and the last 300 core bins, `t > t[-1] - final_ms`)
and stays there 10 ms (core; the front end has 20 ms samples), interpolated linearly
between samples. Each core latency has the 5th to 95th percentile over 200 resamples of the 24 trials;
these intervals hold the Poisson events and the initial-state seed fixed and so understate the spread.

**Cross-check ("chain" rows).** The same core rows driven by the front end's own current time course,
held one 20 ms frame as in the D1 chain, so they measure about L_fe + L_hold + L_core in one go.

## Numbers (model ms)

Front end (network-independent):

| Step | L_fe (half of final) | Half of peak | Peak at | Peak / final |
|---|---|---|---|---|
| bright | 42.9 | 52.6 | 80 | 3.23 |
| dark | 52.9 | 63.5 | 100 | 1.67 |
| **median** | **47.9** | | | |

The pooled VPN current overshoots (3.2x its final level on the bright step), so half of the final change
comes about 10 ms before half of the peak. With 20 ms samples both crossings are interpolated between the
40 and 60 ms samples (the 40 ms sample is at 0.16 and 0.10 of the final change).

Core, DN pool (paired), with the 5th to 95th bootstrap percentiles and the final change of the pooled
rate:

| Network | Bright step | Dark step | Final change (Hz), bright / dark | Core mean rate (Hz) |
|---|---|---|---|---|
| connectome | 7.3 (7.0 to 8.9) | 4.9 (4.6 to 5.1) | +1.32 / -0.79 | 7.13 |
| N5 seed 0 | 5.2 (5.1 to 5.4) | 6.7 (6.5 to 6.8) | +2.08 / -2.14 | 5.60 |
| N1 seed 0 | 7.9 (7.6 to 8.3) | 8.8 (8.5 to 9.2) | +1.83 / -2.24 | 6.34 |
| N3c seed 0 | 5.5 (5.2 to 6.0) | 6.6 (6.2 to 7.2) | +1.32 / -1.43 | 7.20 |
| median | 6.4 | 6.6 | | |

**L_core = 6.64 ms** (median over the four networks and both steps). The DN pool signal is small
(final change over the standard deviation in the final window: 2.7 to 8.8). The VPN pool itself rises to
half within 0.8 to 1.7 ms of the current step (the 5 ms synaptic filter acting through threshold).

Chain cross-check, DN pool: median 62.8 ms (bright) and 68.4 ms (dark) over the networks, range 62.5 to
83.5 (N5 dark). Minus the 20 ms hold that is 43 to 48 ms at the medians, below L_fe + L_core = 54.5:
the overshooting front-end current drives the DN pool to half its final change sooner than a clean step
would, so the sum of the two step latencies is the larger (more conservative) number here, except for N5
on the dark step (63.5 ms after the hold).

**Measured L_fe + L_core: 54.5 ms (medians); 61.7 ms (largest values, 52.9 + 8.8), against the 60 ms
declared in wp1-time-scaling.md.**

## The ceiling with the measured values (compute_s.py's bounds and sweeps unchanged)

The rule does not depend on the latencies: it still gives s = 10.

| Row (deceleration, link, hold) | Budget s = 1 / 3 / 10 | Median 54.5: admissible, registered | Upper 61.7: admissible, registered |
|---|---|---|---|
| 0.5 m/s², 20 or 0 ms, 20 or 10 ms (4 rows) | 604 to 634 / 188 to 204.7 / 42.4 to 54.4 | 1, 3; **3** | 1, 3; **3** |
| **1.0 m/s², 20 ms, 20 ms (declared)** | **204 / 54.7 / 2.4** | **1, 3; 3** (by 0.12 ms) | **1; 1** |
| 1.0 m/s², 20 ms, 10 ms | 214 / 64.7 / 12.4 | 1, 3; 3 | 1, 3; 3 |
| 1.0 m/s², 0 ms, 20 ms | 224 / 61.3 / 4.4 | 1, 3; 3 | 1; 1 |
| 1.0 m/s², 0 ms, 10 ms | 234 / 71.3 / 14.4 | 1, 3; 3 | 1, 3; 3 |
| 2.0 m/s² (4 rows) | 4 to 34 / -12 to 4.7 / -17.6 to -5.6 | none | none |

Largest braking deceleration (tethered, 20 ms hold) at which each s stays admissible: s = 1 up to
1.597 m/s² (upper 1.552), s = 3 up to 1.001 (0.950), s = 10 up to 0.434 (0.403).

So, under these stand-ins:

- **s = 1** stays admissible in every row up to 1.0 m/s² and fails, as before, at 2.0 m/s².
- **s = 3** becomes admissible in the declared strictest row with the median values, but by 0.12 ms
  (budget 164/3 = 54.67 ms against 54.54; 0.13 ms in the superseded run): a tie within the
  measurement's resolution (20 ms front-end samples, the smallest SNR 2.7). With the largest measured values it fails there and in the link-free
  20 ms-hold row; with a 10 ms hold or at 0.5 m/s² it passes in every variant.
- **s = 10** stays inadmissible everywhere (it needs at most 2.4 to 54.4 ms; s L_hold alone is 200 ms of
  robot time).

The wp1-time-scaling.md recommendation (s = 3 provided one bound is relaxed; fallback 1) is unchanged in
substance: the measurement moves s = 3 from "fails by 5.3 ms" to "passes by 0.12 ms" in the strictest
row, which does not make it robust there.

## Cost (measured wall time, this workstation, 6 CPU threads under polite_run)

Engine and whole-run times: the sprint 15 run, then the sprint 16 rerun in brackets (the rerun shared the
CPU with another sprint 16 job, so its larger engine times are load, not the window fix).

| Piece | Wall time |
|---|---|
| Front end: render and sample of the three uniform scenes | 0.21 s |
| Front end: flyvis, two 60-frame sequences, both eyes | 0.87 s |
| Front end: VPN currents | 0.09 s |
| male-cns load and core table | 7 s |
| Core weights: connectome (first source load) / each instance | 15 s / 1 s |
| Core engine, 120 rows x 1.3 s model time: connectome / N5 / N1 / N3c | 502 / 298 / 383 / 457 s [514 / 389 / 537 / 604 s] |
| per row and model second: connectome / N5 / N1 / N3c | 3.2 / 1.9 / 2.5 / 2.9 s [3.3 / 2.5 / 3.4 / 3.9 s] |
| Whole step run (front end, four networks, bootstrap, figure) | 28 min [35 min] |
| compute_s.py --steps (both variants, figure, MLflow) | about 2 s |

The D1 note's "under 1 h" holds for this form: 28 min on 6 CPU threads (35 min under shared load). At the docs/05 1.3 form (the
connectome plus the regime-check instances, 19 per rung) the engine time scales with the instance count:
about 58 networks x 7 min, roughly 7 h on 6 CPU threads [extrapolated, not run]; on the GPU step it would
be much less [not timed].

## What a registration would change

- **Operating point** (drive, gain, g_fe target, synapse threshold, histamine sign): L_core is measured
  at the stand-in point; a registered point means a rerun (28 min). The DN pool's response is small at
  this point, which is what limits L_core's precision.
- **Units on** (LPi and Li, gate order 1, 0.5, 2): the units' dynamics enter L_fe; rerun with units.
- **Delta t_fe = 10 ms**: flyvis was trained at 20 ms, and L_fe at a 10 ms step is a different
  measurement (finer sampling, possibly different dynamics); the 10 ms hold rows above keep the 20 ms L_fe.
- **The latency definition** [design here]: half of the final change. Half of the peak would add about
  10 ms to L_fe (52.6 and 63.5 ms) and make s = 3 fail the strictest row; a 10 to 90% or onset criterion
  would give other numbers. The PI should register one.
- **The step** [design]: full field, full contrast; a local or looming step drives other VPNs (LPLC2,
  LC4) and could have another latency. The pooling (all VPNs, all DNs, signed DN mean) is also [design].
- **Instances**: one per rung here; docs/05 1.3 asks for the regime-check set.
- **Engine**: the CPU step; the GPU step has rate-level parity only.
- The ceiling's other bounds (braking limit, link, L_cap, L_ros, L_steer) still dominate: at 2 m/s²
  nothing is admissible whatever L_fe and L_core are.

## Stale or superseded outputs (left in place; nothing deleted)

- **Superseded by the sprint 16 rerun (inclusive final window):** `data/derived/E1_time_scaling/65908204c8bfaf82/`
  and MLflow run `f6049ca790d04a0dbc41d9b3afcf7b74`; its figures
  `data/figures/E1_time_scaling/e1-time-scaling-steps-65908204c8bfaf82{,-r2}/`; the ceiling
  `data/derived/time_scaling/456a2b52cd1c858b/`, `data/derived/time_scaling/518197fcb09d67f4/`,
  `data/figures/E1_time_scaling/time-scaling-measured-20261010T173607/` and MLflow run
  `f5e1697c49824babb50a1f64dcc311cd`. Same numbers to the quoted precision except the s = 3 margin (0.13
  then, 0.12 now) and one bootstrap bound (connectome bright 6.9 then, 7.0 now). Not tagged in MLflow
  (the MLflow store is not this task's to edit); the orchestrator may tag them `superseded_by`.
- `data/derived/E1_time_scaling/192149481a0ab6bb/`: run_card.yaml only, from a first 30-trial run without
  the paired control, stopped after the connectome (its unpaired DN latencies were dominated by the
  network's own fluctuations, which is why the control row was added).
- `data/figures/E1_time_scaling/e1-time-scaling-steps-65908204c8bfaf82/`: first draw of the step figure,
  stand-ins line cut at the right edge; superseded by the `-r2` directory (same data; drawn by the
  `--replot` mode of git 5ad485b and earlier).
- `data/figures/E1_time_scaling/time-scaling-measured-20261010T173505/` and MLflow run
  `84ce3ad750e94051b82dc28983807dbc`: first ceiling figure (overlapping labels); same numbers; tagged
  `superseded_by` f5e1697c....
- `data/derived/E1_time_scaling/65908204c8bfaf82/results.yaml` carries an empty `cur: {}` key under
  `front_end` (fixed in the script afterwards; no numbers affected).
- docs/decisions/d1-note-draft.md, section 2 row "L_fe and L_core ... not measured" and section 4 row
  "[verify: not timed]": were stale against this record; refreshed in the sprint 15 review fix pass.
- docs/decisions/wp1-time-scaling.md recommendation item 3 ("once E1 measures L_fe and L_core, rerun"):
  done here as a smoke; its declared-bound numbers stay valid.

## Follow-ups (no frozen module needed one)

- Once the operating point, units and latency definition are registered: rerun both scripts over the
  regime-check instances (or the GPU step when GPU 0 is free) and put the medians in the D1 note.
