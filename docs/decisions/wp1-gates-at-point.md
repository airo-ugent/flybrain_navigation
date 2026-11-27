# WP1 record: the regime check and gates (a) to (d) at the decided operating point (sprint 26, task 2)

Status: 2026-10-12. **Implements PI decision 13 of 2026-10-12 (docs/decisions/pi-decisions-2026-10-12.md:
the sweep's point is accepted) with decision 7's loom controls and scorer. These are decisions, not yet the
OSF registration: every number below is a smoke until the registration note is filed, and no row is a gate
decision.** The point: g_fe 0.0125, Poisson gain 0.06875 mV, rate 1 Hz into every core neuron, the
deterministic uncompiled GPU step, Poisson seed 0, ties_fixed, no synapse threshold, histamine excitatory,
units off, s = 1. Configs and their hashes: docs/decisions/wp1-registered-point-configs.md.

**Two caveats, unanswered by the PI, stand beside every row** (from wp1-operating-point-sweep.md):

1. **Weak visual drive.** The VPNs fire about 5 Hz at the point. The figures are 4.6 Hz on the connectome
   in the regime check and 5.5 Hz for the VPNs alone in this run's g_fe calibration. The old g_fe stand-in
   targeted 30 Hz.
2. **Drive-alone pass.** The Poisson drive plus the front end, with no recurrence, pass the regime
   criterion by themselves (24 of 25 superclasses in band, 0.04% above 100 Hz). Of every network's neurons,
   94.3 to 96.5% fire exactly at the drive-alone rate.

## Decision in five lines

1. **Regime check at the point: not rerun.** `regime_registered_19.yaml` is `regime_fe_sweep_19.yaml` in
   every field but `run_id`, so the sprint 24 confirmation `E1_regime_check/d3e12b6885b2f85b` is the regime
   check at the point. It saved about 2.5 GPU-hours. **The connectome passes, and N5, N1 and N3c pass 19 of
   19 each. Echo state passes at 0 of 1,392 points.** The pass is a drive-alone pass.
2. **Gate (a) passes (provisional): ratio 1.084**, eye R through the sampler against lattice-direct
   flyvis (0.999 against the same directions without the sampler). It is bit-identical to the
   2026-10-07 run, as expected: the operating point does not enter gate (a).
3. **Gate (b) fails on every network.** LPLC2 R beats all three controls in 0% of trials, against 10 to
   27% at the old point. LPLC2 R's spikes are identical in every trial, for every stimulus and on all three
   networks, so the loom set does not reach it at this g_fe. LC4 R scores 0%.
4. **Gate (c) fails on every network.**
   - GF: the loom is raised in 0 to 3% of trials. GF is tonic at 120 to 129 Hz (10 Hz on N1) and falls
     after every disc.
   - MDN: silent through the lead-in, then 3 spikes at fixed times after onset whatever the stimulus. The
     spikes clear the one-spike floor margin, so 100% of loom and of control trials count as "raised".
5. **Gate (d) fails on every network, including the connectome**, which met it at the old point.
   - Connectome: 48 / 53 / 67% at 15 / 30 / 60 deg/s, with both rotation directions giving a positive
     L-R asymmetry.
   - N3c-8a1dad: 65 / 83 / 93%, meeting 60 deg/s only.
   - N1-8b236d: 25 to 37%.

## What ran

| Item | Config (hash) | Output | Wall, cost |
|---|---|---|---|
| Regime check, connectome + 19 each of N5, N1, N3c, 24-point grid | `experiments/E1_engine_gate/regime_registered_19.yaml` (`b07e453f…`): **not run** | cited: `E1_regime_check/d3e12b6885b2f85b` (MLflow E1-regime `9766449429bb45a1bae6eafb22f2561d`), config `regime_fe_sweep_19.yaml` (`2b30cf50…`), git f874664 dirty | none here (sprint 24: 151.5 min on GPU 0) |
| Gate (a), front end only, through the sampler | `experiments/D1_gates/through_sampler_registered.yaml` (results' `config_sha256` `32dcadab…`, the card's hash of the sampler and stimuli configs together) | `data/derived/D1_gates/d1-sampler-registered-smoke-20261012-2031/` (results.yaml, stimuli.json, run_card.yaml; 132 KB). MLflow D1-stimuli `93f16b6bc21049d1a438bfefcfe1db8e`. Figures `data/figures/D1_gates/d1-sampler-registered-smoke-20261012-2031/` (24 files, 4.3 MB). Movies `data/animations/D1_gates/…/` (5, 4.7 MB). Log `~/data/flybrain/logs/d1-sampler-registered.log` | **CPU** (the script hides CUDA; the config says `-g none`), `polite_run -c 6 -m 32G -g none -t d1-sampler-registered`, 20:31:02 to 20:34:45, 220.9 s. Git 5153fa6, dirty (parallel sprint 26 tasks' edits to ladder and closed-loop files; none on the gate (a) path) |
| Gates (b) to (d), 30 trials, connectome / N1-8b236d / N3c-8a1dad | `experiments/D1_gates/gates_abcd_30_registered.yaml` (`fc45ca2e…`, as listed) | `data/derived/D1_gates_bcd/cda76540b76cf8cf/` (results.yaml, rates.npz, manifest.yaml, run_card.yaml; 688 KB). MLflow D1-gates `2ea438dd866e4754b3e82a077f7dad86`. Figures `data/figures/D1_gates/d1-gates-bcd-30-registered-smoke-cda76540b76cf8cf/` (13 MB). Movies `data/animations/D1_gates/…/` (7, 2.9 MB). Log `~/data/flybrain/logs/d1-gates-registered.log` | GPU 0 only, under the GPU 0 lock (taken 20:30:58, removed after exit), `polite_run -c 6 -m 48G -g 0 -t d1-gates-registered`. 20:30:58 to 20:48:20, **17.4 min**. **Own peak 3.57 GB allocated.** 20.3 GB free at start; the card's other user held about 76 GB at 82% use. Git 5153fa6, clean at the key |

How the regime configs were compared: both YAMLs were loaded with `load_config("frontend", …)`
(`FrontendGridConfig`) and their `model_dump()` compared. The only differing key is `run_id`. The config
stored in the run card of d3e12b6885b2f85b equals the registered config in every field but `run_id`. Its
recorded hash `2b30cf50…` equals the current hash of `regime_fe_sweep_19.yaml`.

Gate (a) ran on the CPU, not under the GPU lock. `scripts/run_d1_stimuli.py` sets `CUDA_VISIBLE_DEVICES=""`
and the config prescribes `-g none`. Its `results` section equals the 2026-10-07 run's
(`D1_gates/d1-sampler-20261007-1553`, git ff75ca2 clean) key for key, the gate, path summaries, coverage,
quadrature check and golden included. Only `frontend_timing` differs.

New disk: 0.03 GB in all (computed from `du`). No GPU run other than the gates run was made.

## The regime check at the point (cited, sprint 24 confirmation)

Registered criterion: at least 80% of the 25 superclasses in the 0.5 to 5 Hz band and under 1% of core
neurons above 100 Hz. The connectome must pass, and each rung needs 18 of 19 instances. Every network is
scored alike, from results.yaml only.

| Network | At 0.06875 mV, 1 Hz | In band | Above 100 Hz | VPN mean | At drive-alone rate (best point) | Echo state |
|---|---|---|---|---|---|---|
| Connectome | pass | 23 / 25 | 0.51% | 4.6 Hz | 95.0% | fail (0 of 24 points) |
| N5 (19) | 19 of 19 | 23 / 25 | 0.04 to 0.05% | 5.2 to 5.3 Hz | 94.5 to 94.7% | fail everywhere |
| N1 (19) | 19 of 19 | 23 / 25 | 0.06 to 0.07% | 5.0 to 5.2 Hz | 94.8 to 96.5% | fail everywhere |
| N3c (19) | 19 of 19 | 23 or 24 / 25 | 0.49 to 0.54% | 4.6 to 4.8 Hz | 94.3 to 94.7% | fail everywhere |
| Drive + front end alone | passes | 24 / 25 | 0.04% | 4.6 Hz | 100% by construction | n/a |

**Verdict under the registered criterion: pass**, and it is a drive-alone pass (caveat 2). Echo state passes
at 0 of 1,392 points; its rule stays open. Full tables: wp1-operating-point-sweep.md.

## Gate (a): T4/T5 direction selectivity through the eye sampler

Criterion (docs/04 E1): median DSI at least 0.8 of the flyvis reference. Which reference counts is open for
the PI: lattice-direct flyvis, or the same column directions without the sampler.

| Path | Median DSI | Ratio vs lattice direct (0.289) | Ratio vs the same directions without the sampler | Per-type ratio vs lattice |
|---|---|---|---|---|
| eye-map directions, eye R (the gate reading) | 0.313 | **1.084** | **0.999** | T4a 0.99 to T5b 2.02 |
| eye-map directions, eye L | 0.313 | 1.085 | 0.999 | as R |
| analytic directions, eye R / L | 0.289 | 1.002 / 1.002 | n/a | 0.97 to 1.02 |

**Passes (provisional) against either reference, and unchanged from 2026-10-07.** The wrapper golden is
reproduced (max |dDSI| 0). The T5b to T5d inflation comes from the column directions, not the sampler
(eye-map-direct against lattice 1.086).

## Gates (b) to (d) at 30 trials: the point against the sprint 23 smoke at the old point

Old point: run `D1_gates_bcd/0ab525d54ba5f3d9` (wp1-loom-gates-controls.md) at Poisson 2 Hz, 0.06875 mV,
g_fe 0.05 (VPNs alone 24.7 Hz), on the compiled step. Same instances, trials, stimuli, controls and scorer.
Hygiene through the sampler is identical in both runs:
- recede matched (energy ratio 1.000, start 41.25 deg);
- translate 1.004;
- dim exact;
- static 0.14 and counterphase 0.66 to 0.70 of the drifting energy.

Cells read "point; old point". Network order is connectome / N1-8b236d / N3c-8a1dad.

| Gate | Readout (criterion) | Connectome | N1-8b236d | N3c-8a1dad |
|---|---|---|---|---|
| (b) | LPLC2 R above recede, translate and dim (>= 80%) | **0%**; 27% | **0%**; 10% | **0%**; 20% |
| (b) | LPLC2 R above recede / translate / dim | 0 / 0 / 0%; 27 / 100 / 63% | 0 / 0 / 0%; 10 / 100 / 93% | 0 / 0 / 0%; 20 / 100 / 97% |
| (b) | LPLC2 R mean response, every stimulus | +0.40 Hz (the same in every trial); loom +3.4, recede +3.6 | +0.40; loom +4.4, recede +4.8 | +0.40; loom +4.4, recede +4.6 |
| (b) | LC4 R above all three (>= 80%) | **0%**; 0% | **0%**; 0% | **0%**; 0% |
| (b) | LC4 R mean response, loom / recede / dim | -2.0 / -1.2 / -2.1 Hz; -4.2 / -3.1 / -4.5 | -1.7 / -1.0 / -1.9; -4.3 / -3.0 / -4.5 | -2.0 / -1.2 / -2.1; -4.3 / -3.1 / -4.6 |
| (c) | GF DNp01 R over baseline: loom (>= 80%); controls at most (<= 10%) | **0%; 3%**; 0%; 0% | **0%; 0%**; 3%; 7% | **3%; 0%**; 3%; 3% |
| (c) | GF lead-in mean, SD; margin | 119.9 Hz, 2.2; 4.5 Hz; 198.3, 2.4; 4.9 | 10.0, 2.5; 5.0; 43.8, 3.8; 7.5 | 128.9, 3.0; 5.9; 199.6, 1.7; 3.4 |
| (c) | GF mean response, loom; controls | -2.3; -0.2 to -2.6 Hz; -3.2; -2.4 to -3.2 | -4.6; -4.3 to -4.8; -2.7; -1.3 to -3.4 | -1.8; -0.1 to -1.7; -1.2; -0.6 to -1.2 |
| (c) | GF raw spikes, loom; controls (reported) | 100%; 100% (both points) | 100%; 100% | 100%; 100% |
| (c) | MDN over baseline: loom (>= 80%); controls at most (<= 10%) | **100%; 100%**; 47%; 53% | **100%; 100%**; 27%; 27% | **100%; 100%**; 40%; 57% |
| (c) | MDN lead-in mean; margin | 0.0 Hz; 0.24 Hz (the one-spike floor); 1.3; 1.04 | 0.0; 0.24; 4.3; 0.99 | 0.0; 0.24; 13.1; 1.46 |
| (c) | MDN mean response, every stimulus | +0.71 Hz (3 spikes at fixed times, every trial); about +1.0 | +0.71 (same); about +0.5 | +0.94 to +1.05; about +1.4 |
| (c) | MDN paired above every control (reported) | 0%; 10% | 0%; 17% | 7%; 20% |
| (d) | DNa01+02 L-R at 15 / 30 / 60 deg/s (>= 90% each) | **48 / 53 / 67%**; 95 / 100 / 100% | **37 / 32 / 25%**; 15 / 18 / 15% | **65 / 83 / 93%**; 57 / 68 / 75% |
| (d) | correct sign at 15 / 30 / 60 | 50 / 53 / 67%; 95 / 100 / 100% | 57 / 62 / 57%; 45 / 45 / 50% | 77 / 85 / 93%; 62 / 70 / 75% |
| (d) | mean asymmetry d0 / d180 at 15, 30, 60 | +14.0 / +7.5, +17.9 / +4.0, +22.6 / +1.6 Hz; +8.5 / -22.9, +15.0 / -30.3, +24.2 / -39.6 | -3.4 / -5.3, -2.7 / -5.0, -1.4 / -3.6; about 0 | +1.4 / -3.8, +3.2 / -6.4, +4.3 / -9.0; -4.4 / -18.5, -1.8 / -22.3, +0.9 / -27.0 |
| | Core mean / VPN mean / above 100 Hz (means over the 14 stimuli) | 3.2 / 4.6 Hz / 0.52%; 7.2 / 19.7 / 1.68% | 2.0 / 5.1 / 0.08%; 6.4 / 21.3 / 1.20% | 3.2 / 4.7 / 0.51%; 7.2 / 19.6 / 1.68% |

**Verdicts under the registered criteria, applied to every network alike:**

| Gate | Connectome | N1-8b236d | N3c-8a1dad |
|---|---|---|---|
| (a) | pass (provisional; front end only, the same for every network) | | |
| (b) LPLC2 R; LC4 R | fail; fail | fail; fail | fail; fail |
| (c) GF; MDN | fail; fail | fail; fail | fail; fail |
| (d) all three speeds | fail (was met at the old point) | fail | fail (60 deg/s only) |

With one instance per rung, the N1 and N3c columns are descriptive only. They are not a rank and not a
wiring-specificity test.

### What the readouts show (smoke)

From rates.npz, computed here.
- **LPLC2 R and L do not see the loom set at this point.** Their per-frame rates are identical in all 30
  trials of all four loom-set stimuli on the connectome, N1 and N3c. The LPLC2 R arrays are equal across
  the three networks. The +0.40 Hz "response" is the same spike train in every row. The paired criterion
  ("above", strict) therefore gives 0%. The front-end current reaching LPLC2 at g_fe 0.0125 does not move
  a single spike between stimuli, and the 1 Hz kicks at 0.06875 mV do not move one between trials. This
  is caveat 1 seen in a gate. LC4 R does vary by stimulus and trial: it is suppressed by every disc, about
  half as strongly as at the old point.
- **MDN.** On the connectome and N1, MDN is silent through the lead-in and fires 3 spikes in every trial
  at the same frames after onset, for every stimulus. The arrays are equal on the two networks. With a
  zero lead-in SD the margin falls to the one-spike floor (0.24 Hz). Those 3 spikes then count as
  "raised" in 100% of loom and of control trials, so the control half fails. N3c's MDN varies a little
  (+0.94 to +1.05 Hz) and fails the same way. The scorer behaves as specified. The floor rule makes a
  stimulus-independent late spike count as raised; this is for the PI with the margin factor.
- **GF** stays tonic on the connectome and N3c (120 and 129 Hz, down from about 199). It falls 0.05 to
  2.6 Hz after every disc onset, the loom included. On N1 it drops from 10 to about 5 Hz with every
  stimulus alike.
- **(d) connectome.** Both rotation directions give a positive L-R asymmetry at every speed (d0 +14 to
  +23 Hz, d180 +1.6 to +7.5 Hz), so the sign is right in about half the trials. The direction difference
  is still there (d0 minus d180 is +6.5, +13.9 and +21.0 Hz at 15, 30 and 60 deg/s), but a rightward
  offset now swamps the sign. At the old point the d0/d180 split was +8.5 / -22.9 Hz and up. N3c moves
  the other way: its leftward bias shrank and it meets 60 deg/s (93%).

Nothing here was used to set or move any parameter (docs/06 principle 6). The point, controls, margin
factor, floor and windows are those of decisions 7 and 13, fixed before this run.

## Cost

| Run | Wall | GPU |
|---|---|---|
| Regime check | none (cited) | none |
| Gate (a) | 220.9 s, CPU | none |
| Gates (b) to (d) | 17.4 min (20:30:58 to 20:48:20): render and sample 14 stimuli 78 s (CPU, concurrent with gate (a)); flyvis and currents 5 s; g_fe calibration 7 s; core per instance loom set 57 to 58 s and panoramas 220 to 225 s; 7 movies 58 s | GPU 0 only, own peak 3.57 GB allocated (0.83 GB after the g_fe grid) |

The core took 277 to 283 s per instance against 31 to 33 s at the old point on the compiled step, a factor
of about 8.5 (computed here). The registered-configs record estimated 1.0 to 1.9 more for the deterministic
step and about 10 min in all, so this run took 1.7 times the estimate. Three things add up here and cannot
be separated from one run: the deterministic step, the busy card (the other user at about 82%) and the
gate (a) CPU job alongside for the first 4 min. The peak, 3.57 GB against 2.02 GB, stays under the 10 GB
share.

## Blemishes in the stored outputs (the stored run is left as it is)

- `operating_point.note` in this run's results.yaml reads "stand-in: the E1 regime check failed and the
  drive is not registered", and the gates figure footer calls the operating point a placeholder, because
  the run predates the sprint 26 review fix. The `status` field is right ("smoke, not a gate decision; PI
  decisions of 2026-10-12, not yet the OSF registration"), and the config hashed in the manifest holds the
  true point. Since that fix, `scripts/run_d1_gates.py` derives the note from the config's comment header
  (`point_note`) and the figure footer takes it, so a rerun from `gates_abcd_30_registered.yaml` would carry
  "decided point (PI decision 1 of 2026-10-12), not yet the OSF registration". `relay_gate_table` still
  takes the note from the stored results, so a relay of this run would reprint the stale footer.
- The note cites decision 1 because the config header says "operating point of PI decision 1 of
  2026-10-12 ... as the sprint 24 sweep chose it": decision 1 registered the procedure (sweep, take the
  first passing point), and this record implements decision 13, which accepted the point's values. The
  header and `tests/unit/test_d1_gates.py` are left at decision 1 (changing the header would change the
  config hash for future runs); whether the note should cite decision 13 instead is open for the PI.
- The sprint 24 regime results.yaml files carry the old fixed `stand_ins` list
  (wp1-operating-point-sweep.md, known blemish).

## Stale outputs

None. Both runs wrote new directories that did not exist before (`D1_gates_bcd/cda76540b76cf8cf`,
`D1_gates/d1-sampler-registered-smoke-20261012-2031`, with their figure and movie directories). Nothing was
deleted, nothing under data/ was overwritten, and no earlier attempt of either run exists.

## Open for the PI (raised by this run, not decided here)

- **Gates (b) to (d) at the point.** At g_fe 0.0125 the visual drive does not move LPLC2's spikes, and the
  connectome's (d) sign is lost to an offset. Together with caveat 1 (VPNs about 5 Hz), this bears on
  whether the decided point can carry the D1 gates. Any change of point is a PI decision on a priori
  grounds. These gate readouts may not choose it (principle 6).
- **Gate (c) margin floor.** With a silent lead-in, the one-spike floor counts any late spike as a raise
  (MDN here). This goes with the margin factor for the registration note.
- The gate (a) reference (lattice direct, or the directions without the sampler) is still open; the gate
  passes against both.

## Reproduce

From the repository root, `export PATH=$HOME/.local/bin:$PATH`. Take the GPU 0 lock first for the gates run.

```bash
scripts/polite_run.sh -c 6 -m 48G -g 0 -t d1-gates-registered -- uv run --frozen --extra frontend python -I \
    scripts/run_d1_gates.py --config experiments/D1_gates/gates_abcd_30_registered.yaml
scripts/polite_run.sh -c 6 -m 32G -g none -t d1-sampler-registered -- uv run --frozen --extra frontend python -I \
    scripts/run_d1_stimuli.py --through-sampler --sampler-config experiments/D1_gates/through_sampler_registered.yaml
```

The gates run refuses an existing output directory, so a rerun on the same tree needs a new root or a
changed input. The tables above were read from the two results.yaml files and rates.npz with a scratchpad
script (`python -I`, read only).
