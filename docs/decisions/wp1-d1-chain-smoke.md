# D1 gates (b) to (d) through the whole chain: CPU smoke (2026-10-07)

Status: smoke run, **not a gate decision**. Protocol: docs/04 E1 gate rows (b) to (d) and section 1.9 item
5; front end docs/05 sections 2.3 to 2.5; core docs/05 section 4.1. Code: `scripts/run_d1_gates.py`,
config `experiments/D1_gates/gates_bcd.yaml`, tests `tests/unit/test_d1_gates.py`.

## Chain

1. **Stimuli.** The registered loom set (loom, recede, translate, dim; l/|v| = 40 ms) and the gate (d)
   panoramas with their static and counterphase controls, built by `flybrain.frontend.stimuli.build_set`
   from `experiments/D1_gates/stimuli.yaml` and laid in the world:
   - discs in eye R's azimuthal equidistant frame around its central column (eye-map direction; lattice +x
     anterior, +y dorsal), inside the registered 69.6 deg grey-surround aperture; the loom and receding
     disc take the registered sizes per frame; in run 2340c69b the translating disc took the registered
     lattice path (energy matched on the lattice only; see the amendment below for the re-match);
   - the dimming disc is matched to the loom's luminance on the sampled columns, frame by frame (exact by
     linearity of render and W);
   - panoramas are full-field gratings in azimuth (lattice x -> azimuth, 30 deg period dividing 360 deg).
     Direction 0 moves anterior on eye R: a counter-clockwise (leftward) yaw of the panorama.
2. **Eye sampler.** Each frame is rendered through the four fisheye models (supersample 3, scene at
   infinity) and sampled with the frozen map's W (input map 68d9cf1e77830221; the base cameras are
   checked against its calibration record).
3. **flyvis.** The pinned member, both eyes, from the grey steady state.
4. **VPN currents.** `VpnCurrentOperator` (column_to_vpn, every row POOLED: each VPN reads its input
   types' mean per eye, no retinotopy), then the same plus the LPi and Li units
   (data/derived/ol_units/bc1d85f8e6f52494) at multiple 1.
5. **g_fe** (docs/05 2.5): the VPNs alone (every central-to-VPN edge cut; VPN-to-VPN edges kept) at the
   core operating point, a log grid of g_fe, the mean VPN rate over every stimulus timeline; the grid
   point nearest the target (log distance) is taken. Calibrated on the no-units currents and used for
   both variants.
6. **Core.** male-cns core (70,722 neurons, weights `all`, no threshold), torch CSR on CPU, dt 1 ms,
   the E1 regime grid's best point (gain 0.06875 mV, drive 7.14 mV; the regime check failed there, so it
   is a stand-in). I_k enters through the 5 ms synaptic filter: each step adds dt/tau g_fe I_k to g of
   the VPN, whose time average is g_fe I_k. Currents are held for a 20 ms frame and applied one frame
   late (those computed after frame k drive frame k + 1). 300 ms warm-up under the grey-steady-state
   currents.
7. **Readouts** in 20 ms bins: LPLC2 and LC4 (right side, the stimulated eye; left reported), DNp01
   (right), MDN (all four), DNa01 and DNa02 per side.

**Time scaling s is not applied** (s = 1, model time throughout); s is not fixed yet.

## Scoring (our reading of the docs/04 rows)

Response = mean rate from onset to the end minus the mean over the last 300 ms of the grey lead-in.
Trials differ only in the core's initial state (front end deterministic); trial i starts from the same
state for every stimulus, so tests and controls are paired by trial.

- (b) LPLC2 and LC4: the loom's response exceeds each of recede, translate and dim in the same trial;
  share of trials >= 0.8.
- (c) GF: at least one DNp01 spike after onset in >= 80% of loom trials and <= 10% of each control's;
  MDN: as (b) (the row says "above controls"; the 80% is our reading).
- (d) per speed, both directions pooled: sign-corrected asymmetry (DNa01 + DNa02, left minus right;
  positive expected for counter-clockwise, docs/05 6.2 sign [verify]) positive and above the static and
  the same-speed counterphase control; share >= 0.9. The plain correct-sign share is reported beside it.
- Not run: the (d) LPTC sub-check (the LPTC set's male-cns types are [verify] in docs/04 E5).

## Results

Run d1-gates-bcd-2340c69b2347765e (3 trials; data/derived/D1_gates_bcd/2340c69b2347765e; MLflow
experiment D1-gates, run a7130f1fff6745fda31dd2b71210ebf8; git_dirty true on ff75ca2). About 12 min under
polite_run (16 cores): render and sample 14 stimuli 49 s, flyvis 9 s, g_fe grid 135 s, core qRTF 5.4 to
6.6 at batch 3.

- **g_fe.** The VPNs alone fire 21.5 Hz as g_fe -> 0 (drive plus VPN-to-VPN input). A first run with a
  20 Hz target fell to the bottom of the grid (g_fe 1e-5, the front end effectively off) and was stopped
  (MLflow 4ae1ae0f, tagged superseded; outputs deleted). With 30 Hz: g_fe = 0.005 (28.8 Hz). The 30 Hz
  target was chosen after seeing that run, so it is not a priori (amendment below).
- **Currents.** Mean |I_k / g_fe| 173 without units (max 15,536); 2,124 with the units at multiple 1
  (max 1,284,550).
- **Hygiene through the sampler** (both eyes, against the loom): dim luminance exact (by construction),
  energy ratio 1.00; translate energy ratio **0.82** (1.0 on the lattice; unmatched, so "above
  translate" in gate (b) does not count in this run); recede is the time reversal (energy ratio 1.99
  through the sampler, not an energy-matched control).
  Panorama controls: static 14%, counterphase 66 to 70% of the drifting grating's motion energy.
- **Core.** Without units: mean 17.7 Hz, VPNs 15.3 to 15.6 Hz, 1.0% of neurons above 100 Hz; with
  units: 15.4 Hz, VPNs 4.8 Hz (the units' net current is inhibitory).

| Gate | Readout | No units | Units x1 |
|---|---|---|---|
| (b) | LPLC2 R above all three controls | 33% (LPLC2 R is silent: every response 0; the 33% is float ties) | 0% |
| (b) | LC4 R | 0% (loom -1.2 to -1.8 Hz, translate -0.3 to -0.5) | 0% |
| (c) | GF DNp01 R spikes | 100% of loom and of every control (GF fires tonically at about 100 Hz) | 0% of all |
| (c) | MDN | 33% (MDN nearly silent) | 0% |
| (d) | DNa01+02 L-R, 15/30/60 deg/s | 100% / 100% / 100% (sign 100%); 6 to 30 Hz asymmetry | 17% / 17% / 0% (sign 50 to 67%) |

Reading: without the units the chain carries the panorama rotation to a DNa01/DNa02 asymmetry of the
expected (optomotor, [verify]) sign in every trial at every speed, above both full-field controls. The
loom readouts do not respond: LPLC2 R is silent, LC4 R goes down with every disc, GF is tonic. With the
units at multiple 1 the VPN currents are unusable (see wp1-ol-units.md). Three trials that differ only in
the core's initial state cannot decide a gate; none of this is a gate decision.

## Amendments (2026-10-07, after review)

1. **g_fe target, a deviation from docs/04 1.3 and docs/06 principle 6.** The target was raised from
   20 Hz to 30 Hz after the first run showed the VPNs alone fire 21.5 Hz on the drive (g_fe -> 0). A
   target chosen after looking at the connectome's own response is not preset; 30 Hz stays in
   `gates_bcd.yaml` only so the smoke can be reproduced, marked not registered. Beyond the choice of
   number: at this supra-threshold constant drive (7.14 mV against the 7 mV gap) every VPN fires
   without front-end input, so "the VPN mean rate reaches a target" cannot calibrate g_fe here (the
   calibration curve is flat at 21 to 24 Hz up to g_fe 1e-3). **No further gate run** until the PI
   registers the target and the E1 regime fallback drive (Poisson or afferent-only) is chosen; the
   calibration is rerun only then.
2. **Translating disc re-matched through the sampler.** `scripts/run_d1_gates.py` now re-derives the
   translating disc's path on the sampled columns (both eyes), frame by frame, with the lattice rule
   (smallest step, bisection to 1e-3 of a diameter, whose motion energy reaches the loom's; capped frames
   counted), as the dimming disc is re-matched for luminance. Checked on the real sampler and input map
   68d9cf1e77830221 without flyvis or the core: energy ratio **1.004**, 0 frames capped, 44 s to render;
   dim unchanged (1.000, luminance exact). The gate table now prints the through-sampler ratio and marks
   "above translate" UNMATCHED when the ratio is outside 5% (the stimuli module's tolerance). The
   figures of run 2340c69b were regenerated from its results.yaml: its gate table says 0.82, UNMATCHED.
   Run 2340c69b itself is not rerun (amendment 1).

## Open for the PI

- The g_fe target ("a preset target", docs/05 2.5) is not registered: 30 Hz (raised from 20 Hz after a
  first run) is a placeholder; see amendment 1.
- The operating point: the regime check failed; the core fires tonically, so baselines are high.
- The added-unit scale rule makes the units oscillate (docs/decisions/wp1-ol-units.md); their currents
  are orders of magnitude above flyvis', so the units variant is not interpretable yet.
- POOLED column_to_vpn: a loom in part of the field reaches every VPN of a type through the type mean.
- Panoramas full field without a grey surround (open since 2026-10-07).
- Expected DNa01/DNa02 sign for optomotor rotation ([verify] in docs/05 6.2).
- Our readings of "above controls" for MDN and of the hygiene rule for (d).
