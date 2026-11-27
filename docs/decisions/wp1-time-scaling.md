# WP1 record: the time-scaling factor s

Status: computed 2026-10-07, for the PI to register (docs/05 sections 1.2 and 1.3; docs/04 E1 "Time
scaling" and section 1.3; docs/06 section 2.1 `interfaces/time_scaling`). Code:
`flybrain/interfaces/time_scaling.py` (the rule and the ceiling), `scripts/compute_s.py` (design
distributions, optima, bounds; every number below), `tests/unit/test_time_scaling.py`. Run:
`time-scaling-20261007T160749`, MLflow experiment `WP1-time-scaling`, run
`4d941ad744aa40928edd62b8d4072523` (run card, results table, figures; two earlier runs of the same day, 90f8b208... and c9fca092..., are tagged superseded). Results:
`data/derived/time_scaling/79f5b4c430da0007/results.yaml` (inputs, source SHA-256, results; the id
hashes the inputs). Figures (light and dark): `data/figures/WP1_time_scaling/time-scaling-20261007T160749/`.
The run card says `git_dirty: true` (uncommitted files of this sprint, other areas included).

Reproduce (CPU, seconds): `uv run --frozen python -I scripts/compute_s.py`; a second run reproduced results.yaml byte for byte.

## The computation

One model millisecond stands for s ms of robot time: the core sees angular speeds times s and l/|v|
divided by s. For each term q the factor that maps the design value exactly onto the published optimum is

- s_q = optimum / design for the T4/T5 angular speed,
- s_q = design / optimum for LPLC2 and giant-fibre l/|v|,

and since ln(s rho_q) = ln s - ln s_q, the docs/05 rule sum_q |ln(s rho_q)| picks the candidate in
{1, 3, 10} with the least summed log distance to the three s_q (ties to the lower s). The design value of
each term is the median of its pooled design distribution [design: median, not mean or mode].

A candidate is admissible if s (L_fe + L_core) <= t_stop - L_rest(s), with L_rest(s) = L_cap + L_link +
L_sync + s L_hold + tau_r + L_cmd + L_ros + L_steer. Equivalently, the largest L_fe + L_core allowed at s
is (t_stop - unscaled terms - s L_hold) / s, compared with the declared bound. If the rule's s is not
admissible, the next lower admissible candidate is registered (docs/05 1.2).

## Design distributions (a proposal: the T1 and T3 distributions are not registered yet)

docs/04 section 1.4 says the T1 and T3 design distributions are registered in the scene configuration in
October 2026; no scene configuration exists yet, so `compute_s.py` declares them. Every entry is [design].
Uniform ranges; speed fractions multiply the speed cap of 0.4 m/s (the design maximum; the trial cap lies
at or below it); 100,000 samples per class, seed 0, the four classes pooled with equal weight.

| Class | Object distance (m, uniform in area) | Robot speed (x cap) | Object speed (m/s, heading uniform) | Half-size l (m) |
|---|---|---|---|---|
| T1 static surroundings (clutter, floor-plan surfaces) | 0.5 to 5 | 0.5 to 1 | 0 | 0.1 to 0.5 |
| T1 walking people | 0.5 to 5 | 0.5 to 1 | 0.5 to 1.4 | 0.25 |
| T3 human actors | 0.5 to 5 | 0 to 1 | 0.5 to 1.4 | 0.25 |
| T3 pet proxy | 0.5 to 5 | 0 to 1 | 0.3 to 1.0 | 0.1 to 0.25 |

Angular speed: |r x v_rel| / |r|^2 for each object at r with velocity v_rel relative to the eye (a point at
1 m abeam at 0.4 m/s gives 0.4 rad/s, 22.9 deg/s, as docs/05 says; unit test). Approaches: l/|v| with
closing speed = robot speed + object speed x U(0, 1) (the share of the object's speed aimed at the eye).
5 m is the teacher's horizon. Robot yaw is not included (the rule lists speed cap, clearances, sizes and
speeds); turning adds |omega| to every direction's flow and would lower the T4/T5 s_q.

| Class | Angular speed, deg/s: median (25th, 75th pct) | l/\|v\|, ms: median (25th, 75th pct) |
|---|---|---|
| T1 static surroundings | 3.27 (1.86, 4.87) | 1,000 (669, 1,344) |
| T1 walking people | 10.15 (5.28, 16.33) | 339 (253, 482) |
| T3 human actors | 10.07 (5.33, 16.12) | 389 (278, 595) |
| T3 pet proxy | 6.85 (3.48, 11.36) | 346 (240, 524) |
| **Pooled** | **6.68** (3.18, 12.6); 10th and 90th pct 1.37, 20.33 | **437.5** (286.5, 760.8); 10th and 90th pct 213, 1,268 |

## Published optima and what was verified

Verified means read in the primary paper's full text (Europe PMC) during this task; [verify] marks every
number not seen there.

| Term | Value used | Source and status |
|---|---|---|
| T4/T5 angular speed | 28 deg/s | Gruntman, Romani and Reiser 2019 (eLife 8:e50706): "The bars moved at the speed (28°/s) that produced the largest directionally selective responses in T4 neurons (Gruntman et al., 2018)"; T5 recorded at the same speed. Verified as quoted. Gruntman et al. 2018 (Nat Neurosci, doi 10.1038/s41593-017-0046-4) tested four bar speeds with stronger directional selectivity at the two slower ones; 14 and 28 deg/s appear in its text, the full speed set and the curve are in figures only [verify]. |
| T4/T5, grating form | about 1 Hz at a 24 to 30 deg period (24 to 30 deg/s) [verify] | Haag et al. 2016 (eLife 5:e17421) measured T4/T5 temporal-frequency tuning with 24 deg square-wave gratings (Fig. 6a); the peak is in the figure only [verify]. Maisak et al. 2013 (Nature 500:212) and Arenz et al. 2017 (Curr Biol 27:929; octopamine agonist shifts tuning to higher frequencies, abstract verified) were not readable here (paywall) [verify: peak frequencies]. T4/T5 are temporal-frequency tuned, so a speed optimum holds only for the scene's spatial wavelength. |
| LPLC2 l/\|v\| | 40 ms [verify: optimum] | Klapoetke et al. 2017 (Nature 551:237) [@klapoetke2017ultraselective]: r/v = 40 ms (5 to 60 deg) is the reference loom (normalisation, optogenetics), behaviour at r/v 40 or 80 ms; verified. Its loom-speed tuning (Fig. 1e, Extended Data Fig. 3d, constant-edge-velocity looms) is in figures only, so no optimum was read [verify]. |
| Giant-fibre l/\|v\| | 40 ms [verify: optimum] | Jang et al. 2023 (J Exp Biol 226:jeb244790): GF whole-cell recordings with r/v = 40 ms looms, stimulus set r/v 10, 20, 40, 80 ms; verified. von Reyn et al. 2017 (Neuron, doi 10.1016/j.neuron.2017.05.036) abstract (verified): linear integration in the GF "biases motor selection to rapid, GF-mediated escapes during fast looms". Ache et al. 2019 (Curr Biol 29:1073) [@ache2019neural] abstract (verified): GF = linear angular velocity (LC4) plus a Gaussian of angular size (LPLC2). von Reyn et al. 2014 (Nat Neurosci 17:962) full text not read [verify]. No published interior optimum in l/\|v\| was found; 40 ms is the reference loom of these recordings. |

l in docs/05 is the half-size, the r of Klapoetke's r/v. None of these four papers is in references.bib
except Klapoetke 2017 and Ache 2019 [verify: add Gruntman 2018, 2019, Haag 2016, Jang 2023, von Reyn
2014, 2017, Maisak 2013, Arenz 2017].

flyvis member 000 (the pinned front end) is not part of the rule but agrees in direction: its T4/T5 DSI
rises from 15 to 60 deg/s on 30 deg gratings (docs/decisions/wp1-flyvis-pin.md).

## The rule

| Term | Design (median) | Optimum | s_q | s_q over the IQR |
|---|---|---|---|---|
| T4/T5 angular speed | 6.68 deg/s | 28 deg/s | 4.19 | 2.22 to 8.81 |
| LPLC2 l/\|v\| | 437.5 ms | 40 ms | 10.94 | 7.16 to 19.02 |
| Giant-fibre l/\|v\| | 437.5 ms | 40 ms | 10.94 | 7.16 to 19.02 |

| s | sum_q \|ln(s rho_q)\| |
|---|---|
| 1 | 6.218 |
| 3 | 2.922 |
| **10** | **1.049** |

**The rule gives s = 10.** At the 25th-percentile corner of every term it gives 3, at the 75th 10. With
LPLC2 and the giant fibre at the same optimum, loom counts twice; at s = 10 the core sees median angular
speeds of 66.8 deg/s and median l/|v| of 43.8 ms, at s = 3 20.0 deg/s and 145.8 ms (model time).

## The latency ceiling

Declared bounds (ms, robot time unless noted), every one replaceable by a measurement:

| Term | Bound | Basis |
|---|---|---|
| L_cap | 35 | 10 ms exposure, one 60 fps frame, ISP and SDK [design; measure] |
| L_link | 20 (tethered); 0 onboard and in simulation | [design; measure] |
| L_sync | 21 | docs/05 1.3 |
| L_hold | Delta t_fe = 20 model ms (pinned flyvis step), times s; 10 as variant | docs/05 1.2 and 1.3 |
| tau_r | 50 | docs/05 1.3 |
| L_cmd | 40 | docs/05 1.3 |
| L_ros | 10 | [design; measure] |
| L_steer | 0: a stop brakes along the current module headings | [design; verify: slew rate] |
| L_fe + L_core | 40 + 20 = 60 model ms | [design]; E1 measures both (medians over the connectome and the regime-check instances) |
| t_stop | 0.4 m/s / deceleration; 1.0 m/s^2 declared, 0.5 and 2.0 as sweep | [verify: braking limit, field set, mass 125 or 150 kg] |

Largest L_fe + L_core (model ms) the ceiling allows, and the registered value (rule's 10, else the next
lower admissible) against the declared 60 ms:

| Deceleration | Link | Hold | t_stop | s = 1 | s = 3 | s = 10 | Registered |
|---|---|---|---|---|---|---|---|
| 0.5 m/s^2 | 20 | 20 | 800 | 604 | 188 | 42.4 | 3 |
| 0.5 m/s^2 | 0 | 20 | 800 | 624 | 194.7 | 44.4 | 3 |
| **1.0 m/s^2** | **20** | **20** | **400** | **204** | **54.7** | **2.4** | **1** |
| 1.0 m/s^2 | 20 | 10 | 400 | 214 | 64.7 | 12.4 | 3 |
| 1.0 m/s^2 | 0 | 20 | 400 | 224 | 61.3 | 4.4 | 3 |
| 1.0 m/s^2 | 0 | 10 | 400 | 234 | 71.3 | 14.4 | 3 |
| 2.0 m/s^2 | 20 | 20 | 200 | 4 | -12 | -17.6 | none |
| 2.0 m/s^2 | 0 | 10 | 200 | 34 | 4.7 | -5.6 | none |

(The full 12-row sweep is in results.yaml.) s = 10 is inadmissible in every row: it needs L_fe + L_core
of at most 2.4 to 54.4 model ms, and s L_hold alone is 100 to 200 ms of robot time. s = 3 sits on the edge of
the declared bounds: it fails only in the strictest row (tethered link, 20 ms hold, 1 m/s^2), by 5.3 ms.
At 2 m/s^2 nothing is admissible, s = 1 included, because the unscaled terms (156 to 176 ms) nearly fill
the 200 ms stopping time.

## Measured compute (context; not a term of the ceiling)

qRTF against robot time is the model-time qRTF divided by s.

| Measurement | Model time | s = 1 | s = 3 | s = 10 |
|---|---|---|---|---|
| E1 Brian2 reference, FlyWire v783, dt 0.1 ms, CPU (median of 60 trials, results.yaml of e1-shiu-v783-brian2-full_20261007T124140) | 11.64 | 11.64 | 3.88 | 1.16 |
| Front-end chain, 7.45 ms wall per 20 ms step on 8 CPU threads (wp3-input-map-freeze.md) | 0.372 | 0.372 | 0.124 | 0.037 |

Brian2 is the reference engine, not the production one; the production core's qRTF (torch_csr or GeNN on
a GPU) is not measured yet. The docs/05 formula has no compute term: on the robot, compute that falls
behind adds latency beyond the formula (the backlog rule of docs/05 1.2 stops the run instead).

## Recommendation

1. Register the design distributions above (or the PI's own) as the T1 and T3 design distributions, and
   the optima with the [verify] items resolved: the LPLC2 and giant-fibre values are reference looms, not
   demonstrated optima.
2. The rule gives s = 10; the ceiling excludes 10 under every bound considered. Register **s = 3**, with
   the D2 pilot on 3 and 1 and 10 as a sensitivity run, provided the PI declares one of: Delta t_fe =
   10 ms (the docs/05 default), the ceiling evaluated without the wireless link (simulation and onboard),
   L_fe + L_core <= 54.7 model ms, or a braking limit of at most 0.962 m/s^2 at the 0.4 m/s cap (tethered, 20 ms hold, 60 ms declared; s = 1 is admissible up to 1.562 m/s^2, s = 10 up to 0.41). Under the
   strictest declared row the rule's fallback is s = 1, which leaves looms about 11 times slower than the
   reference loom and flow about 4 times slower than the T4/T5 optimum.
3. Once E1 measures L_fe and L_core, rerun `compute_s.py` with the measured values; if they exclude 3,
   D1 registers 1 (docs/05 1.2).

## Open for the PI

- The design distributions (every row [design]); whether robot yaw enters the flow distribution.
- The optima: LPLC2 and giant-fibre l/|v| have no verified optimum (40 ms is the reference loom); T4/T5
  as a bar speed (28 deg/s) or as a temporal frequency at a declared scene wavelength.
- Median as the design value; equal weight of the four classes.
- The braking limit and mass (t_stop), and the declared bounds for L_cap, L_link, L_ros, L_steer, L_fe and
  L_core. As written, the ceiling compares the whole reaction latency with the stopping time, so it binds
  hard at 0.4 m/s: whether that is the intended criterion.
- Delta t_fe: the pinned 20 ms (flyvis's training step) costs s x 20 ms of robot time in L_hold; 10 ms
  admits s = 3 under the tethered bounds (also an open item in wp1-flyvis-pin.md).
