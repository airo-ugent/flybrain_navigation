# Loom readout proposal for gates (b) and (c) (sprint 29b, PI decision 31)

Status: 2026-10-14. **A proposal for the PI to judge separately; it does not block the T1 flow.** Decision 31
carries gates (b) and (c) as failing. **Nothing here is registered; every number is a smoke until the
registration note is filed.** The scores in section 4 were computed after the gate readouts were seen.
They are a **post-hoc exploration and cannot themselves be the registered gate** (docs/06 principle 6).

## 1. Why (b) and (c) fail at every point the regime admits

**At decision 20's point** (g_fe 0.05, Poisson 1 Hz at 0.06875 mV, deterministic step;
`D1_gates_bcd/76fdfe33ce4ae89c`, wp1-relaxed-point.md; 30 trials; connectome / N1-8b236d / N3c-8a1dad):
- **LPLC2 R** rises +3.8 Hz to the loom and +4.0 Hz to the matched recede on the connectome. It beats
  recede in only 7 to 23% of trials, so it is above all three controls in 20 / 13 / 7% (80% needed).
- **LC4 R** falls by about 4 Hz under every disc (loom -4.2, recede -3.1, dim -4.4 Hz): 0%.
- **The giant fibre** is tonic near 197 Hz in the grey lead-in (connectome) and falls after every disc;
  the loom raises it in 0 to 3% of trials.
- **MDN** rises by +0.2 to +0.6 Hz with every stimulus alike: loom 10 to 30%, controls up to 27%.

**At the other points:**
- **Decision 13's point** (g_fe 0.0125): no LPLC2 spike moved between stimuli (wp1-gates-at-point.md).
- **The old point** (g_fe 0.05, Poisson 2 Hz): the same failures (wp1-loom-gates-controls.md).

**Under the fitted scale factors** (decision 27; `D1_scale_factors/feacfbdb4cdbf1d4`,
`D1_gates_bcd/6aa9e69e1c0dfb5a`, wp1-d1-scale-factors.md):
- None of the 75 fitting-half evaluations met a criterion.
- Held out (trials 15 to 29): LPLC2 R 7 / 13 / 20%; LC4 R 0%; giant fibre raised by the loom 7%, by the
  controls 7%; MDN 87% and 87% under the connectome's GF x8.
- A gain moves the loom and its controls together; it creates no selectivity.

**A likely common cause (a hypothesis, not tested):** the input map `68d9cf1e77830221` still holds the
`column_assignment` placeholder (wp3-input-map-freeze.md; d1-note-draft.md 3.6: "the gate would test the
placeholder").
- Each VPN gets the mean of its flyvis input type over the whole eye, with no retinotopy.
- So LPLC2 cannot see the outward motion it is built for, and LC4 cannot see a local expanding edge; both
  can only follow whole-eye motion energy and luminance.
- Section 4 fits this: LPLC2's late rise follows the dim control, which has the loom's luminance course.
- Neither readout below changes this.

## 2. What the plan registers, and what follows a failure

- **docs/04 E1, row (b):** LPLC2 and LC4 above the recede, translate and dim controls in >= 80% of 30
  trials. The added units are tried at 1, 0.5 and 2 times the scale rule, in that order, then without;
  the first passing version is registered. If it fails: "Scale factors; else H3 dropped before Paper C's
  registration".
- **docs/04 E1, row (c):** GF spikes in >= 80% of loom trials and <= 10% of control trials; MDN above the
  controls. If it fails: "As (b)". The scorer was restated by decisions 7 and 22 (population mean over a
  2 SD lead-in margin, no floor).
- **docs/01 5.9:** scale factors are fitted on D1 stimuli if (b) to (d) fail.
- **docs/01 section 10:** D1 goes ahead if (b) to (d) pass, after scale factors if needed. If gate (b)
  fails in both front-end versions at every grid scale, H3 is dropped. Decision 31 records that the loom
  gates do not meet the D1 point as written.

## 3. Two candidate readouts (registered-style criteria; neither needs new stimuli to score)

**(i) LC4 R suppression.**
- *Criterion:* the loom lowers LC4 R (window mean minus the trial's lead-in mean, as in gate (b)) more
  than each control does, paired by trial, in >= 80% of 30 trials.
- *Beside it:* gate (c)'s margin rule mirrored. The loom lowers the rate below the lead-in by more than
  2 SD in >= 80% of loom trials and <= 10% of each control's trials.
- *Rationale:* LC4's response at the point is a clear, stimulus-locked decrease.
- *Risks:*
  - In flies LC4 is excited by looms (Ache et al. 2019, the plan's source), so this inverts the biology the
    gate checks.
  - LC4 R is tonic at 197 to 199 Hz in the lead-in and can only fall. Its 4 Hz drop is about a 2% change.
  - The sign would be chosen after we saw it.
- *A pass would show* that the loom lowers a tonic LC4 more than matched controls do. *It would not show*
  loom detection, or a working path to the giant fibre.

**(ii) LPLC2 R against the recede by a time-course statistic.**
- *Statistics:* the peak time (the frame of the maximum after onset), or the onset slope (least squares
  from onset to the end of the expansion, frames 25 to 67, 0.86 s).
- *Criterion:* the loom's peak is later, or its slope steeper, than the recede's, paired by trial, in
  >= 80% of 30 trials. Translate and dim stay on the window mean. The row passes only where all three
  hold in the same trial (the "hybrid" in section 4).
- *Rationale:* the matched recede front-loads its energy: it appears at 41.25 deg and then shrinks. The
  loom back-loads its energy into the frames before collision. A window mean cannot tell these apart.
- *Risks:*
  - For the same reason, the comparison is close to true by construction. Any unit that follows
    frame-to-frame change peaks early on the recede and late on the loom, the null rungs included.
  - Dim draws the same late peak.
  - Changing the statistic for one control only is a degree of freedom chosen after the data.
- *A pass would show* that LPLC2 R follows the loom's time course. *It would not show* expansion
  selectivity (it is level with dim) or wiring specificity.

**Cost.**
- Scoring on the stored rates: under 1 s of CPU, no GPU.
- Registering either needs three things. First, a dated deviation from docs/04 E1 row (b), stated before
  any run. Second, a fresh 30-trial run at the point (17 min on GPU 0), because the stored runs have been
  seen. Third, a new look at the factors, whose fit used the old criterion.

## 4. Both readouts on the stored rates (post-hoc exploration, not a gate; smoke)

Computed here from the two runs' `rates.npz` (read only; the session scratchpad's `sprint29b/score_readouts.py`,
sha256 `40ccd5fc…`; nothing written under `data/`). The window-mean column reproduces the stored gate (b)
shares (connectome unscaled: recede 23%, translate 100%, dim 57%). Cells: connectome / N1-8b236d /
N3c-8a1dad, all 30 trials; held-out trials 15 to 29 in brackets.

| Readout | Unscaled `76fdfe33ce4ae89c` | Scaled `6aa9e69e1c0dfb5a` |
|---|---|---|
| (i) LC4 R mean response, loom / recede / translate / dim (connectome) | -4.2 / -3.1 / -1.1 / -4.4 Hz | -4.3 / -3.2 / -1.2 / -4.6 Hz |
| (i) loom lowers LC4 R more than all three (>= 80%) | 3 / 0 / 0% (0 / 0 / 0%) | 0 / 0 / 7% (0 / 0 / 7%) |
| (i) ... than recede; translate; dim | 100%; 100%; 3 / 0 / 0% | 100%; 100%; 0 / 0 / 7% |
| (i) mirrored margin (2 SD 0.46 to 0.82 Hz): loom; controls lowered | 100%; 90 to 100% (80 to 100%) | 100%; 87 to 100% (93 to 100%) |
| (ii) LPLC2 R median peak after onset, loom / recede / dim | 940 / 100 / 920 to 940 ms | 920 to 960 / 100 / 920 to 960 ms |
| (ii) peak later than recede; than dim | 100% each; 50 / 60 / 37% | 100% each; 67 / 40 / 43% |
| (ii) slope loom / recede, Hz/s | +1.7 / -13.0, +5.0 / -15.9, +3.9 / -15.5 | +2.0 / -12.9, +2.5 / -9.7, +0.6 / -0.5 |
| (ii) slope above recede; above all three | 100% each; 57 / 57 / 57% | 100 / 100 / 67%; 77 / 57 / 17% |
| (ii) hybrid, peak time (>= 80%) | **57 / 90 / 100%** (73 / 100 / 100%) | 60 / 37 / 23% (73 / 20 / 20%) |
| (ii) hybrid, slope | 57 / 90 / 100% (73 / 100 / 100%) | 60 / 37 / 17% (73 / 20 / 20%) |
| Registered (b): LPLC2 R window mean above all three | 20 / 13 / 7% | 7 / 33 / 23% (7 / 13 / 20%) |

- **(i) fails everywhere.** Dim lowers LC4 more than the loom does, and under the margin rule every disc
  lowers it.
- **(ii) passes trivially against the recede** (100% everywhere) and then turns on dim. The connectome
  fails (57%) while both null-rung instances pass (90%, 100%). That is the reverse of a loom-pathway check,
  and with one instance per rung it is only descriptive.
- **Under the factors, LPLC2 R is saturated on N1 and N3c** (LPLC2 x8: tonic at about 233 and 248 Hz in
  the lead-in; computed here, not stated in the fit's record). So their scaled column says nothing about
  LPLC2.

## 5. The honest alternative: carry (b) and (c) as failing (decision 31 as taken)

- **Paper A (H1, H2)** does not read the loom gates. H1 is reported with and without the factors only if
  they are kept.
- **Paper C, H3:** it is dropped only if (b) fails in both front-end versions at every grid scale.
  - *Run:* the version without the LPi and Li units only, at 30 trials. It ran at decision 20's point,
    unscaled and scaled, at decision 13's point and at the old point.
  - *Not run:* the units at 1, 0.5 and 2 at 30 trials, or at any decided point. The only unit run is the
    superseded 3-trial constant-drive smoke `D1_gates_bcd/2340c69b2347765e` (g_fe 0.005, units x1). The
    units are registered off (decision 11), and the map's units output 0.
  - **So the drop condition is not met.** H3 stays open with a failing (b).
- **Elsewhere in Paper C:** E10's giant-fibre alarm (system 3) would read a tonic GF, and E5's loom set
  holds LPLC2 and LC4. RE1 injects at their dendrites past the front end, so it is not affected.

## 6. Recommendation (for the PI)

1. **Do not register (i).** It fails on the stored rates and inverts LC4's known sign.
2. **Do not register (ii) as stated.** Against the recede alone it passes by construction. With the same
   statistic on all three controls it fails (17 to 77%), and the instance pattern is backwards.
3. **Keep decision 31.** Before Paper C's registration, decide whether to fill the `column_assignment`
   placeholder: male-cns hex columns mapped to eye-map directions, the plan's own design. That is a map
   version (D2 9), not a readout change. Then run the unit versions at 30 trials, which is the test
   docs/01 names for dropping H3. Its cost is not estimated here.

Open for the PI:
- Should any of this become a reported row (never a registered one)?
- The column assignment, and when to fill it.
- Should the unit versions run while the units are registered off?

Sources: docs/01 5.9 and section 10; docs/04 E1 rows (b) and (c); pi-decisions-2026-10-12.md (decisions
7, 11, 20, 22, 27, 31); wp1-relaxed-point.md, wp1-d1-scale-factors.md, wp1-loom-gates-controls.md,
wp1-gates-at-point.md, wp3-input-map-freeze.md; d1-note-draft.md 3.6.
