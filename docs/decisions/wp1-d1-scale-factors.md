# WP1 record: per-instance scale factors on the D1 loom pathway (sprint 29a, PI decision 27)

Status: 2026-10-13. **Implements PI decision 27 of 2026-10-13 (docs/decisions/pi-decisions-2026-10-12.md):
fit the per-instance scale factors on D1 stimuli (docs/01 5.9), never on task data, on the connectome and
one instance per rung, then rerun gates (b) to (d) under decision 22.** This is a decision, not yet the OSF
registration. Every number the fit and the rerun give is a smoke until the registration note is filed. The
type set, the form of a factor, the grid and the procedure below are a **[design] proposal for the PI**.
The code and the configs were built and checked on the CPU; the fit and the gate rerun ran on GPU 0 in
sprint 29a (sections at the end). **On the held-out half (trials 15 to 29), gates (b) and (c) still fail on
every instance under the fitted factors; gate (d) is met on the connectome at all three speeds, as without
factors, and on N3c-8a1dad at 60 deg/s only (smoke).**

## What the plan says

- **docs/01 5.9:** "If (b) to (d) fail, scale factors are fitted on D1 stimuli, never on task data, under
  the exchangeability rule." Section 10's D1 decision point: go if "gates (b) to (d) pass, after scale
  factors if needed"; if gate (b) fails in both front-end versions at every grid scale, H3 is dropped.
- **docs/04 1.3 (exchangeability table):** "Scale factors, only if gates (b) to (d) fail | Per instance |
  Gate responses as a priori targets, same budget, connectome included; H1 with and without". docs/04 E1
  rows (b) and (c): "If it fails: scale factors"; row (d): "Scale factors, declared".
- **docs/01 5.8 (exchangeability):** scale factors "per instance or once on pooled N1 and N3s pilot
  instances". Decision 27 takes the per-instance branch on the connectome, N1-8b236d and N3c-8a1dad (N3c is
  the type-level rung, decision 2).
- **The granularity the plan names is per superclass:** docs/05 1.4 ("per-superclass scale factors, if D1
  gates (b) to (d) need them, make the core partly tuned, and H1 is reported with and without them"),
  docs/01 2.3 and docs/03 (the Churchland and Guragain entry). No plan document names the superclasses or
  the types. Biswas et al.'s "four cell-type scale factors" (docs/05 5.3, docs/04 E1 row (e)) are the
  X4 compass factors, not the gate (b) to (d) factors.
- **docs/05 4.1 and docs/01 5.8, R0:** the core's weights are count x sign x one global gain, and "R0 trains
  one global gain and the RO-bio scales". The global gain is the operating point (decision 20) and stays.
  The RO-bio scales (docs/05 6.2: v_back,max, r_on, d_0 and d_1, the omega gain) turn DN rates into
  commands. They act after the DNs, so no gate readout sees them, and they are not in the set.

## The proposal ([design], for the PI)

**Type set: LPLC2, LC4, the giant fibre DNp01 and MDN.** These are the gate (b) and (c) readouts and where
their failures sit at the decision 20 point (docs/decisions/wp1-relaxed-point.md):

| Type | Core neurons (male-cns, both sides) | Superclass | Failure at g_fe 0.05 |
|---|---|---|---|
| LPLC2 | 185 (94 L, 91 R) | visual_projection | above every control in 7 to 20% of trials, losing to the matched recede |
| LC4 | 126 (71 L, 55 R) | visual_projection | 0%: suppressed by every disc |
| DNp01 | 2 | descending_neuron | tonic near 197 Hz (connectome, N3c), raised in 0 to 3% of loom trials |
| MDN | 4 | descending_neuron | 10 to 30% of loom trials raised, against controls up to 27% |

**This departs from the plan's "per-superclass" and needs the PI's call.** The reason: the two
superclasses the failures point at would be the wrong knobs.
- A `visual_projection` factor multiplies the input of every VPN. That is g_fe again, which is shared and
  set by its own D1 rule (VPN rates at a preset target, docs/04 1.3), and it moves the VPNs that drive
  DNa01 and DNa02 in gate (d).
- A `descending_neuron` factor moves every DN at once, including DNa01 and DNa02 (gate (d), met on the
  connectome at all three speeds) and the whole DN pool that H1 reads.

The per-type form touches only the gate's own readouts. The alternative, if the PI holds to the plan's
wording, is the same code with two superclass factors (`visual_projection`, `descending_neuron`).

**Form of a factor.** A factor f_t multiplies every synaptic input onto the core neurons of type t:
- their incoming core weights (column t of the pre x post matrix);
- for VPNs, their front-end current I_k.

For LPLC2 and LC4 this is mainly the front-end current. Their central inputs are scaled too, so one rule
covers every type. For DNp01 and MDN it is their input scale. The Poisson background kicks are the
operating point's drive and are not scaled. g_fe stays 0.05, set on the unscaled currents. Code:
`type_gain` and `scaled_weights` in `scripts/run_d1_gates.py`.

**Procedure (the same for every instance, the connectome included; same budget).**
1. **Fitting half.** Trials 0 to 14 of the 30-trial gate run. Trials differ only in the core's initial
   state, and the fit's trial i starts from the gate run's trial i state (same seed, same draw order;
   tested). The verdict half is trials 15 to 29, scored by the gate rerun. So the fit never scores itself.
   The fit's rows share the gate run's first 15 states and Poisson kicks, but the fit's 60-row engine and
   the gate run's 90-row engine are not bit-identical (batch-size-dependent reductions in the GPU step):
   at most one trial per statistic differs. At all factors 1 the connectome's LPLC2 R above dim is 7/15 in
   the fit and 6/15 in the reference, and N1's LPLC2 R above recede 2 vs 3 and above dim 13 vs 12. At its
   chosen point N3c's LPLC2 R above recede is 12 vs 13 in the scaled run's trials 0 to 14, MDN raised on
   recede 2 vs 3, and the MDN margin 1.651 vs 1.767 Hz; the connectome and N1 at their chosen points match
   exactly. So the fitting-half scores are the fit's own evaluations, not a rescoring of the gate run.
2. **Stimuli.** The D1 loom set only: loom, energy-matched recede, translate and dim (decision 7). No
   panoramas, no task data, no twin streams. Gate (d) is not in the objective; the rerun reports it under
   the factors.
3. **Objective.** Each type's own gate criterion, written as a slack that is >= 0 exactly when the
   criterion is met:
   - (b), LPLC2 R or LC4 R: share of trials above every control minus 0.8;
   - (c), DNp01 R or MDN: the smaller of (loom raised share minus 0.8) and (0.1 minus the largest control's
     raised share), under decision 22's scorer (2 SD of the lead-in, 300 ms, no floor).
4. **Search.** One coordinate pass, upstream first: LPLC2, LC4, DNp01, then MDN. Each type runs over the
   grid with the others held (types already set at their chosen value, the rest at 1). The largest slack
   wins. Ties go to the factor nearest 1 on a log scale, then to the lower one. A held point already
   scored is not rerun. A one-point grid [1] is the identity (tested).
5. **Verdict.** `scripts/run_d1_gates.py` with `scale_factors` applies the instance's factors and scores
   gates (b) to (d) on all 30 trials, as docs/04 E1 registers them. It also scores the verdict half
   (trials 15 to 29) under `gates_verdict_half`. The run refuses factors fitted at another point (seed,
   step, device, stimuli, input map, weights, gain, drive, windows, g_fe) or without a verdict half, and it
   refuses `PENDING`.

**Grid: 0.125, 0.25, 0.5, 1, 2, 4, 8** (powers of 2, [design]). This covers a GF cut of up to 8 times
from its tonic 197 Hz and an LPLC2 or LC4 gain of up to 8 times. It is coarse: one point per octave.

## What a factor can and cannot do (before the fit)

A gain on a type's input scales its response to the loom and to the controls alike, to first order. It
cannot create selectivity that the type's inputs do not carry. LPLC2 R's mean response to the matched
recede is already above its loom response (+4.0 against +3.8 Hz on the connectome), and LC4 R falls under
every disc. So gate (b) may well fail at every grid point. Gate (c)'s giant fibre is different: it is
saturated near 197 Hz, and a lower input gain may give the loom room to raise it. These are expectations,
not results. Nothing here moves the point (principle 6). If (b) and (c) still fail after the fit, decision
27 sends the other branch (another readout) back to the PI as a plan change.

## Cost

Per instance and grid point: one loom-set run of the fitting half, 4 stimuli x 15 trials = 60 rows, one
engine at `max_rows` 90. The 30-trial gate run took 44 s for 90 rows and 13 s for 30 rows of the same loom
set (D1_gates_bcd/76fdfe33ce4ae89c log, GPU 0 shared, deterministic step), so a point costs about 30 s.
Points: 1 + 4 types x 6 = 25 per instance, 75 in all. That is **about 40 min of GPU 0**, plus about 2 min
of render, flyvis and graph loading. On a busier card it stays under about 1 GPU-hour. The 5-point grid
(0.25 to 4) would take 17 points per instance, about 26 min. The gate rerun is the 17-minute run of
decision 20. Disk: a few kB of YAML. GPU memory at most as in the gate run (1.09 GB per instance run of 90 rows).

## What changed where

| Path | Change | Lines before, after |
|---|---|---|
| `scripts/run_d1_gates.py` | Optional `scale_factors` in `GatesConfig`; it is left out of the dump when unset, so the registered config keeps its hash `f14cdee2…` (checked). New `PENDING`, `POINT_FIELDS`, `type_gain`, `scaled_weights`, `load_factors` and `trials_from`. `main` loads and checks the factors first and hashes them into the run's sources; `chain` scales each instance's weights and currents and scores the verdict half. Results gain `scale_factors` and `gates_verdict_half` | 1,204, 1,297 |
| `scripts/fit_d1_scale_factors.py` | New: `FitConfig`, `slack`, `scores`, `fit` (the coordinate pass) and `main`. Writes `data/derived/D1_scale_factors/<hash>/`: `factors.yaml` (the factors per instance, point, grid, fitting trials), `fit.yaml` (every fitting-half evaluation: factors, slack per type, gate statistic), manifest and run card; MLflow "D1-gates" | new, 259 (257 after the quality pass after sprint 29a) |
| `experiments/D1_gates/scale_factors_fit.yaml` | New: the fit at decision 20's point; fitting half 15 trials; types and grid as above | new, 51 |
| `experiments/D1_gates/gates_abcd_30_scaled.yaml` | New: `gates_abcd_30_registered.yaml` with its own run_id and header; it shipped with `scale_factors: PENDING` and now holds the sprint 29a fit path `data/derived/D1_scale_factors/feacfbdb4cdbf1d4` (the run refuses `PENDING`) | new, 66 |
| `tests/unit/test_d1_scale_factors.py` | New, 8 tests (below) | new, 163 |

## Checks

- Unit tests on synthetic engines and scores (`tests/unit/test_d1_scale_factors.py`, 8 passed):
  - the factors reach their types and nothing else (weights; the front-end current in a two-neuron engine
    settles at twice the drive);
  - a one-point grid [1] is the identity (one evaluation; weights bit-identical);
  - the coordinate pass keeps its order, evaluates each held point once and breaks ties toward 1;
  - the slack is >= 0 exactly when the gate criterion is met;
  - the fitting and verdict halves are disjoint: the fit's trial i has the gate run's trial i state, and
    the verdict trials' states are not among the fit's;
  - the shipped fit and gates configs share the point and leave a verdict half;
  - `load_factors` refuses `PENDING`, another point, another g_fe, no verdict half and a missing instance.
- `tests/unit/test_d1_gates.py` and `tests/unit/test_registered_point_configs.py` pass unchanged.
- A CPU dry run of `fit_d1_scale_factors.main` ran the whole path in 1 min 43 s (scratchpad config: the
  connectome, 2 trials, DNp01 over [1, 2], device cpu; outputs and MLflow redirected to the scratchpad). It
  wrote factors.yaml and fit.yaml as specified, and nothing under data/. Its numbers (2 trials) mean
  nothing. The recede start (41.25 deg, energy ratio 1.000) and the connectome's rates (core 6.1 Hz, VPN
  18.3 Hz, 1.6% above 100 Hz) match the decision 20 gate run. `run_d1_gates.main` with factors was not dry
  run: its new path is `load_factors` (tested), the scaling (tested) and the verdict-half scoring.
- Full suite on the CPU (`polite_run -c 6 -m 32G -g none`): **855 passed, 7 skipped** (CUDA only) in 4 min
  50 s. ruff check and ruff format clean on the touched files. The sprint's commit, with the other area's
  tests, and the quality pass after it give 862 passed, 7 skipped.

## The fit (sprint 29a, GPU 0)

**Smoke, not yet the OSF registration: every number in this section is a smoke until the registration
note is filed.**

- **Run:** `d1-scale-factors-fit-smoke-feacfbdb4cdbf1d4`, output
  `data/derived/D1_scale_factors/feacfbdb4cdbf1d4/` (factors.yaml, fit.yaml, manifest, run card), MLflow
  run 5db806efee3f4479ba27e4603c9378bf, log `~/data/flybrain/logs/d1-scale-fit.log`. Config
  `experiments/D1_gates/scale_factors_fit.yaml` as shipped; it ran first time, exit 0.
- **Evaluations:** 25 per instance, 75 in all, as planned.

**The factors** (one pass, upstream first; ties to 1):

| Instance | LPLC2 | LC4 | DNp01 | MDN |
|---|---|---|---|---|
| connectome | 1 | 1 | 8 | 1 |
| N1-8b236d | 8 | 1 | 1 | 1 |
| N3c-8a1dad | 8 | 1 | 0.5 | 1 |

**Fitting-half scores (trials 0 to 14).** The slack is >= 0 exactly when the criterion is met. Columns:
the slack at all factors 1, then the best slack at any of the instance's 25 points, then the gate
statistic at the chosen factors.

| Instance | Type | Slack, all 1 | Best slack, any point | At the chosen factors |
|---|---|---|---|---|
| connectome | LPLC2 R | -0.60 | -0.47 | above every control 7% |
| connectome | LC4 R | -0.80 | -0.80 | 0% |
| connectome | DNp01 R | -0.80 | -0.47 | raised: loom 13%, controls <= 13% |
| connectome | MDN | -0.77 | -0.60 | raised: loom 80%, controls 80% (every stimulus) |
| N1-8b236d | LPLC2 R | -0.67 | -0.27 | 53% |
| N1-8b236d | LC4 R | -0.80 | -0.80 | 0% |
| N1-8b236d | DNp01 R | -0.80 | -0.60 | loom 7%, controls <= 13% |
| N1-8b236d | MDN | -0.53 | -0.53 | loom 7%, controls <= 7% |
| N3c-8a1dad | LPLC2 R | -0.67 | -0.13 | 27% |
| N3c-8a1dad | LC4 R | -0.80 | -0.80 | 0% |
| N3c-8a1dad | DNp01 R | -0.80 | -0.73 | loom 7%, controls <= 7% |
| N3c-8a1dad | MDN | -0.73 | -0.60 | loom 7%, controls <= 13% |

What the fit shows (smoke):
- **No evaluation of the 75 met any type's criterion.** The largest slack anywhere was -0.13 (N3c LPLC2,
  at MDN 0.125 or 0.25, a stage where LPLC2 was not being chosen).
- **LC4 R is at 0% at every point on every instance:** a flat objective; the tie rule kept 1.
- **The objective is noisy at 15 trials.** A type's slack moves by up to about 0.3 when only a downstream
  type's factor changes (for example connectome LPLC2: -0.80 to -0.47 as LC4 goes from 4 to 8; N3c LPLC2
  -0.60 to -0.13 with LPLC2 fixed at 8). With 15 trials a slack step is 0.067, so the argmax partly picks
  trial noise. N1's LPLC2 at 8 scored 53% on the fitting half and 13% on the held-out half (below).
- **The connectome's GF factor 8 makes MDN tonic:** MDN is raised in 80% of trials of every stimulus, loom
  and controls alike. It met the loom half of (c) for MDN but fails the control half.
- The expectation above held: a gain moves loom and controls together and makes no selectivity.

## The gate rerun under the factors (sprint 29a, GPU 0)

**Smoke, not a gate decision and not yet the OSF registration: every number in this section is a smoke
until the registration note is filed.**

- **Run:** `d1-gates-bcd-30-scaled-smoke-6aa9e69e1c0dfb5a`, output `data/derived/D1_gates_bcd/6aa9e69e1c0dfb5a/`
  (results.yaml with `scale_factors` and `gates_verdict_half`), MLflow run 0fb0593918474bb68165286356cd786e,
  log `~/data/flybrain/logs/d1-gates-scaled.log`. Config `experiments/D1_gates/gates_abcd_30_scaled.yaml`
  with `scale_factors: data/derived/D1_scale_factors/feacfbdb4cdbf1d4`. Exit 0. g_fe 0.05, mean VPN rate
  23.9 Hz, recede energy ratio 1.000, as decision 20's run.
- **Unscaled reference:** run 76fdfe33ce4ae89c (decision 20's point). Its held-out-half column was scored
  here from its stored rates.npz with the same scorers (`trials_from`, `gate_b_c`, `gate_d`; scratchpad
  script). The method reproduces its stored 30-trial gates, and for the scaled run it reproduces the run's
  own `gates_verdict_half`.

**Held-out half, trials 15 to 29 (the verdict).** Unscaled -> scaled. (b): share of trials above recede,
translate and dim (>= 80%). (c): raised share over the 2 SD lead-in band, loom / largest control (loom >=
80%, controls <= 10%). (d): share of trials meeting, >= 90%.

| Gate | Readout | connectome | N1-8b236d | N3c-8a1dad |
|---|---|---|---|---|
| (b) | LPLC2 R | 20% -> 7% | 7% -> 13% | 0% -> 20% |
| (b) | LC4 R | 0% -> 0% | 0% -> 0% | 0% -> 0% |
| (c) | GF DNp01 R | 0/0% -> 7/7% | 7/7% -> 7/7% | 7/7% -> 7/7% |
| (c) | MDN | 13/33% -> 87/87% | 7/13% -> 13/13% | 7/13% -> 0/7% |
| (d) | DNa01/02, 15 deg/s | 100% -> 100%, meets | 10% -> 13% | 57% -> 67% |
| (d) | DNa01/02, 30 deg/s | 100% -> 100%, meets | 7% -> 20% | 67% -> 73% |
| (d) | DNa01/02, 60 deg/s | 100% -> 100%, meets | 17% -> 23% | 83% -> 97%, meets |

**All 30 trials (as docs/04 E1 registers them; the first half is the fit's own).** Unscaled -> scaled.

| Gate | Readout | connectome | N1-8b236d | N3c-8a1dad |
|---|---|---|---|---|
| (b) | LPLC2 R | 20% -> 7% | 13% -> 33% | 7% -> 23% |
| (b) | LC4 R | 0% -> 0% | 0% -> 0% | 0% -> 0% |
| (c) | GF DNp01 R | 0/3% -> 10/7% | 3/3% -> 7/10% | 3/7% -> 3/3% |
| (c) | MDN | 30/27% -> 83/83% | 17/23% -> 7/13% | 10/10% -> 0/7% |
| (d) | DNa01/02, 15 deg/s | 100% -> 100%, meets | 15% -> 12% | 60% -> 63% |
| (d) | DNa01/02, 30 deg/s | 100% -> 100%, meets | 12% -> 17% | 72% -> 83% |
| (d) | DNa01/02, 60 deg/s | 100% -> 100%, meets | 22% -> 18% | 83% -> 98%, meets |

The giant fibre still spikes in 100% of trials of every stimulus on every instance (reported row).

**Verdicts (smoke).**
- (b) fails on every instance, on both halves: the best is N3c LPLC2 at 20% of 80%. LC4 stays at 0%.
- (c) fails on every instance: no factor gives a loom-specific GF or MDN rise. The connectome's GF x8
  raises MDN on every stimulus (87% each).
- (d): the connectome meets it at all three speeds, scaled or not (the factors did not break it). N3c
  reaches 97% at 60 deg/s on the held-out half (83% unscaled) and fails 15 and 30 deg/s. N1 fails
  throughout. Gate (d) is not in the objective; N3c's move comes through its LPLC2 x8 and DNp01 x0.5.
- **In one line: gates (b) to (d) do not pass on the held-out half under the fitted factors;** only the
  connectome's (d) and N3c's (d) at 60 deg/s are met.
- Decision 27 then sends the other branch (another readout) back to the PI as a plan change. docs/01
  section 10 drops H3 only if gate (b) fails in both front-end versions; this run used one. That call is
  the PI's; nothing here moves the point.

## Cost (sprint 29a, GPU 0 shared with the other user's ~75 GiB)

| Run | Wall | GPU peak | Host memory peak | Disk |
|---|---|---|---|---|
| Fit | 23 min 19 s (19:22:14 to 19:45:33); 16 s per point, 20 to 31 s for seven points under contention; about 1 min setup | 0.80 GB allocated per point | not captured | 92 kB (D1_scale_factors/feacfbdb4cdbf1d4) |
| Gate rerun | 10 min 15 s (19:46:07 to 19:56:22): render 64 s, per instance 30 s loom set + 116 s panoramas | 3.57 GB allocated, the same as the unscaled run 76fdfe33ce4ae89c (3.57 GB); the scaled weight copy did not raise the peak | 10.97 GB (scope memory.peak) | 1.2 MB results + 16 MB figures + 2.8 MB movies |

The fit came in at about half the estimate above (16 s, not 30 s, per point). The fit's host peak was not
recorded (the scope had closed before it was read); the cgroup cap was 48G and it was not hit.

## Open for the PI

1. **Per cell type or per superclass.** The plan names per-superclass factors (docs/05 1.4, docs/01 2.3,
   docs/03). This record proposes four per-type factors for the reasons above. Accept the departure, or
   run the two-superclass form.
2. **The budget.** "Same budget" (docs/04 1.3) holds across instances: 25 evaluations each. The global
   gain's procedure uses 16. Should the factors match 16 (the 5-point grid gives 17)?
3. **Gate (d) outside the objective.** The rerun reports (d) under the factors. If the factors break (d) on
   the connectome, which met it, is that a fail of the fit or a reason to add the panoramas to the
   objective (about 4 times the cost)? (Sprint 29a: they did not break it; the connectome meets (d) at
   100% at all three speeds under its factors.)
4. **One pass or more.** The pass is coordinate-wise and single. Later types can change earlier types'
   readouts through the core (any path from the DNs back to the VPNs). A second pass would double the cost.
5. **Reporting.** H1 "with and without" the factors (docs/04 1.3) needs the factors carried into the
   pilot and the closed-loop configs. No config outside D1 reads them yet.
6. **What next for (b) and (c).** The factors do not make the loom pathway selective on any instance
   (fitting half: no point of 75 met a criterion; held-out half: (b) and (c) fail everywhere). The plan's
   route is the other branch of decision 27 (another readout); docs/01 section 10's H3 drop needs (b) to
   fail in both front-end versions.
   Keep, drop or redo the factors (and with them H1's "with and without")?
7. **Noise in the objective.** At 15 fitting trials a slack step is 0.067, and the slack of an upstream
   type moves by up to 0.3 when only a downstream factor changes. If factors are kept, should the fit use
   more trials (for example 30 fitting trials and a new 30-trial verdict set) before any factor is used?
   Related: the deterministic GPU step is reproducible per batch layout, not across batch sizes (the 60-row
   fit and the 90-row gate run differ in at most one trial per statistic; procedure step 1).
