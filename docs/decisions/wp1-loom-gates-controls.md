# Loom-gate controls and baseline scoring of gate (c) (sprint 23, task 3; PI decision 7)

Status: **PI decision of 2026-10-12, implemented; not yet the OSF registration.** Every number below is
a smoke at the stand-in operating point. It is not a gate result. The run tests the scorer and the new
stimulus set. The gate run at the registered point is sprint 26
(docs/decisions/pi-decisions-2026-10-12.md, item 7). Protocol: docs/04 E1 rows (b) and (c), section 1.9
item 5; docs/01 section 5.9.

## Decision

Gates (b) and (c) stay. The receding disc is now energy matched to the loom, the same way the
translating disc is matched. The giant fibre (DNp01 R) and MDN are scored as a rate change over each
trial's own background baseline. The raw spike-count reading and the paired reading are reported beside
that score. Gate (b) and gate (d) scoring are unchanged.

## What changed

| Path | Change |
|---|---|
| `flybrain/frontend/stimuli.py` (822 lines) | Adds `recede_frames`, `match_recede` and `receding_disc`. `build_set` now uses the matched receding disc for `bc_recede_*` (kind `looming_disc_recede`, with `matched_to`, `start_size_deg`, `energy_total_ratio` and `energy_capped`) |
| `scripts/run_d1_gates.py` (1,167 lines; 1,193 with the `--gate-table` entry point of the review) | Adds `recede_columns`, which re-matches the receding disc through the sampler (`world_columns`). Adds `baseline_raised` and `BASELINE_MARGIN_SD = 2.0`. `gate_b_c` now returns `baseline` (criterion), `spikes` and `paired` for DNp01_R and MDN, and takes `n_neurons`. The gate table has 4 (c) rows and is re-laid so every column fits. A `recede_note` line is added. The SMOKE label now says "PI decisions of 2026-10-12, not yet the OSF registration". MLflow metrics are `<net>.c.<group>.baseline_loom` and `.spikes_loom` |
| `tests/unit/test_d1_stimuli.py`, `tests/unit/test_d1_gates.py` | New tests: the lattice recede matches the loom's summed energy (1%), keeps the receding course, contrast and lead-in, and the old form is above 1.9x. The sampled recede is re-matched (2%), recedes only and ends at the loom's first frame. The baseline scorer is checked for margin = 2 SD of the lead-in, the floor for a silent group, a tonic group that fails the raw spike criterion, and controls raised as much as the loom |

Checks: ruff check and ruff format clean on the whole repo. `tests` 648 passed, 7 skipped (CUDA).
`sim/tests` 104 passed.

## The matching rule and the ratio

Rule: **the receding disc carries the same motion energy summed over the trial as the loom, measured on
the sampled columns of both eyes. It keeps the receding motion.** The disc keeps the loom's l/|v| course
played backwards, its contrast (level 0) and its centre. Only its starting size D is lowered:
- it appears at D (the onset step from grey);
- it holds D while the reversed course is above D;
- it then shrinks with the loom's own frames, reversed, to the loom's first size (5 deg).

D is found by bisection between the loom's first and largest size, to 1e-3 of the largest. Of the two
final bracket ends, the one nearer the loom's energy is kept. The summed energy rises monotonically with
D (the onset step and the shrink both grow with D), so the bisection is well posed. Motion energy is the
declared proxy of `flybrain.frontend.stimuli` (sum of absolute frame-to-frame change). As with the
translating disc, the lattice version (`receding_disc`) is re-matched through the sampler in the run.
The translating disc is matched frame by frame. The receding disc cannot be: its onset step from grey
alone is larger than any loom frame. So it is matched in the sum over the trial, as the decision states.

| Control | Energy ratio to the loom, through the sampler | Start size | Sprint 14 |
|---|---|---|---|
| recede | **1.000** (matched) | 41.25 deg (lattice: 42.33 deg, ratio 1.000) | 1.99, not matched (an abrupt 60 deg disc) |
| translate | 1.004 (matched, 0 frames capped) | n/a | 1.004 |
| dim | 1.000; luminance exact | n/a | 1.000 |

The matched receding disc is not luminance matched to the loom. Its largest luminance difference is 0.99
of the loom's peak deficit. It was not luminance matched before either; the dimming disc is the luminance
control.

## The baseline criterion for gate (c)

Each trial's response is its mean rate from onset to the end of the trial minus its own lead-in mean.
The lead-in is the last 300 ms of the 0.5 s grey lead-in (`baseline_ms`, the same window gate (b) uses).

**Margin:** 2 x the SD (ddof 1) across the 30 trials of the lead-in mean. Each trial's lead-in mean is
averaged over the four loom-set stimuli. Within a trial these lead-ins are the same grey from the same
state, so pooling the rows would count each trial four times. The margin is never below one spike of
the group over the window: 1 / (n neurons x 1.06 s), which is 0.94 Hz for DNp01 R and 0.24 Hz for the
four MDNs. The factor 2 is our proposal for the registration note. It is not registered.

**Order.** The factor (`BASELINE_MARGIN_SD = 2.0` in `scripts/run_d1_gates.py`), the one-spike floor and
the 300 ms window were set before the smoke run started (log start 11:06:36) and were not revisited after
its readouts were seen. The window is `baseline_ms` of the run's config, committed and unchanged since the
sprint 14 gate (b) readout. The run is the scorer's only one. The registration note then fixes all three.
The artifacts alone cannot show this order (manifests hash inputs, not module bytes). What they do show:
each network's margin comes from one code path out of its own lead-in SD, a per-instance fit that
principle 6 allows, and the readouts sit far from any verdict the factor could tip: GF's loom is raised in
0 to 3% of trials against the 80% needed, and MDN's controls are raised as often as its loom (loom 27 to
47%, controls up to 57%).

**Criterion (restated gate (c)):** a loom raises the rate above baseline by more than the margin in
>= 80% of loom trials and in <= 10% of the trials of each control (recede, translate, dim). This applies
to GF and to MDN alike.

**Reported beside it:**
- the docs/04 raw spike-count reading (GF spikes in >= 80% of loom and <= 10% of control trials; also
  given for MDN);
- the earlier paired reading (loom response above every control's, by trial).

## The smoke run (not a gate result)

Run `d1-gates-bcd-30-0ab525d54ba5f3d9`, config `experiments/D1_gates/gates_bcd_30.yaml`, unchanged:
- the sprint 14 stand-in point: Poisson 2 Hz at 0.06875 mV, g_fe 0.05 (VPNs alone 24.7 Hz against the
  30 Hz stand-in target), units off, the connectome and pilot instances N1-8b236d and N3c-8a1dad, GPU
  step, flyvis on cuda, 30 trials;
- outputs in `data/derived/D1_gates_bcd/0ab525d54ba5f3d9/` (results.yaml, rates.npz, manifest, run card;
  git 9e1c027, dirty: this task's edits plus other sprint 23 work in the tree; manifests hash inputs,
  not module bytes);
- MLflow D1-gates run `afc372e62ebf4917b32d0476efb84ada`;
- figures in `data/figures/D1_gates/d1-gates-bcd-30-0ab525d54ba5f3d9/`. The logged `gate_table` is
  cropped by the longer criterion text. `gate_table_relaid` (light and dark, added afterwards from
  results.yaml with the fixed layout) is the one to read. It is redrawn, with no run and no MLflow, by
  `scripts/run_d1_gates.py --gate-table data/derived/D1_gates_bcd/0ab525d54ba5f3d9` (an entry point added
  in the sprint 23 review: it reads the run's results.yaml, takes the trials from its run_card.yaml and
  refuses existing files; `--fig-root DIR` writes elsewhere). Redrawn under a scratch root, both PNGs equal
  the stored ones pixel for pixel;
- 7 movies in `data/animations/D1_gates/d1-gates-bcd-30-0ab525d54ba5f3d9/`;
- log `~/data/flybrain/logs/d1-loom-controls.log`.

The `status` field in that results.yaml still carries the old label "smoke, not a gate decision". The
label gained the registration note after the run.

Cost: `polite_run -c 6 -m 48G -g 0`, with 19.9 GB free on GPU 0. Wall time was 5.3 min (11:06:36 to
11:11:52). Render and sample of 14 stimuli took 78 s, including the recede bisection. **GPU peak
allocated: 2.02 GB.**

| Readout | connectome | N1-8b236d | N3c-8a1dad | Sprint 14 (97d1c90d…), same order |
|---|---|---|---|---|
| (b) LPLC2 R above recede, translate, dim | 27% | 10% | 20% | 0% / 0% / 0% |
| (b) LPLC2 R mean response: loom; recede | +3.4; +3.6 Hz | +4.4; +4.8 | +4.4; +4.6 | loom +3.4 to +4.4, recede +6.3 to +7.7 |
| (b) LPLC2 R above recede / translate / dim | 27 / 100 / 63% | 10 / 100 / 93% | 20 / 100 / 97% | 0 / 100 / 70 to 97% |
| (b) LC4 R above all three | 0% | 0% | 0% | 0% / 0% / 0% |
| (c) GF DNp01 R over baseline: loom; controls at most | **0%; 0%** | 3%; 7% | 3%; 3% | not scored |
| (c) GF lead-in mean, SD; margin | 198.3 Hz, 2.4; 4.9 Hz | 43.8, 3.8; 7.5 | 199.6, 1.7; 3.4 | tonic about 195 Hz |
| (c) GF mean response, loom; controls | -3.2; -2.4 to -3.2 Hz | -2.7; -1.3 to -3.4 | -1.2; -0.6 to -1.2 | n/a |
| (c) GF raw spikes, loom; controls (reported) | 100%; 100% | 100%; 100% | 100%; 100% | 100%; 100% |
| (c) MDN over baseline: loom; controls at most | **47%; 53%** | 27%; 27% | 40%; 57% | not scored |
| (c) MDN lead-in mean, SD; margin | 1.3 Hz, 0.52; 1.04 Hz | 4.3, 0.49; 0.99 | 13.1, 0.73; 1.46 | n/a |
| (c) MDN paired above every control (reported) | 10% | 17% | 20% | 7% / 23% / 23% |
| (d) DNa01+02 L-R at 15 / 30 / 60 deg/s | 95 / 100 / 100% | 15 / 18 / 15% | 57 / 68 / 75% | 95/100/100; 23/17/17; 53/67/77 |

Every (b) and (c) row fails at this point. The (d) row is met by the connectome only, as before. The (d)
stimuli did not change. The differences in the N1 and N3c (d) readouts and in MDN's paired share are
within trial noise of the GPU step.

Reading (smoke, stand-ins):
- **Recede.** The matched receding disc no longer out-drives the loom by about 2x. LPLC2 R's mean response
  to it falls from +6.3 to +7.7 Hz to +3.6 to +4.8 Hz, but it is still level with or slightly above the
  loom's, so LPLC2 R beats it in only 10 to 27% of trials.
- **Dim.** Loom and dim stay within 0.5 Hz of each other on LPLC2 R. LC4 R is still suppressed by every
  disc.
- **GF.** The baseline scorer removes the tonic-firing artefact: the control half now passes (0 to 7% of
  control trials raised). The loom half fails. At about 198 Hz tonic, GF's rate falls by about 1 to 3 Hz
  after onset of every disc, the loom included.
- **MDN.** MDN rises by about +0.5 to +1.5 Hz with every stimulus alike. That puts 27 to 57% of the trials
  of each stimulus over a 2 SD margin, so neither half is met.
- **What decides (c).** Neither GF nor MDN separates the loom from its controls here. Whether that holds at
  the registered operating point (decision 1, sprint 24) is what sprint 26's run decides.

With one instance per rung, the N1 and N3c columns are descriptive only.

## Effects elsewhere

`build_set` now gives the matched receding disc wherever the registered set is built:
- `scripts/run_d1_stimuli.py` (lattice readouts);
- `scripts/run_e5_lesions.py`, which calls `world_columns`, so its recede is re-matched through the
  sampler too.

Neither was rerun. `looming_disc("recede")` in the flyvis wrapper (its golden test and report) is
unchanged.

## Stale outputs

None. The run wrote a new directory. Nothing was deleted, and no directory under data/ was overwritten.
The four `gate_table_relaid` files were added to this run's own figure directory.

## Open for the PI

- The margin factor (2 SD of the lead-in mean, with a one-spike floor) and the lead-in window (the last
  300 ms) for the registration note.
- Whether MDN counts as "raised" on its population mean (used here) or per neuron.

## Decision 22: gate (c) scoring

Status: **PI decision 22 of 2026-10-13, implemented in the scorer; not yet the OSF registration.** Every
number here is a smoke until the registration note is filed. The note states the rule before the gate
rerun at the point of decision 20.

Rule: the 2 SD margin over the grey lead-in and the 300 ms lead-in window (`baseline_ms`) stay. **The
one-spike floor is dropped.** The giant fibre (DNp01 R) and MDN are scored by one rule: the group's
population mean rate (MDN: the mean over its four neurons) minus the trial's own lead-in mean, against 2 SD
of the lead-in mean across trials. The criterion (>= 80% of loom trials, <= 10% of each control's) is
unchanged. Gates (b) and (d) are unchanged.

Code: `baseline_raised` in `scripts/run_d1_gates.py` drops the floor and its `n_neurons` and `frame_s`
arguments, so results.yaml no longer carries `margin_floor_hz`. `gate_b_c` drops `n_neurons`. In
`tests/unit/test_d1_gates.py`, the silent-group assertion now expects a 0 Hz margin. A new test covers a
silent lead-in followed by 3 fixed late spikes for every stimulus. The margin is 0 Hz, not the old 2.08 Hz
floor. Every stimulus counts as raised, so the control half fails the gate. The same spikes after the loom
alone meet it. The margin test is unchanged.

What dropping the floor does: with a silent lead-in the 2 SD margin is 0 Hz. Any late spike then counts
as raised, just as it did above the floor. A stimulus-independent rise is now caught by the control half
of the gate, not by the margin. The floor only mattered where 2 SD of the lead-in was below one spike of
the group over the window. Without it, more trials count as raised, never fewer.

Stored run `D1_gates_bcd/cda76540b76cf8cf` (sprint 26, the decision 13 point; smoke). This is not a rerun:
it applies `response_hz > 2 x lead_in_sd_hz` to its results.yaml, read only. The script has no rescore
entry point.

| (c) readout | connectome | N1-8b236d | N3c-8a1dad |
|---|---|---|---|
| MDN margin, before; after | 0.24; 0 Hz (lead-in SD 0) | 0.24; 0 | 0.24; 0 |
| MDN raised, loom; controls, before and after | 100%; 100% | 100%; 100% | 100%; 100% |
| GF margin (2 SD; the floor never bound) | 4.46 Hz | 4.95 | 5.89 |
| GF raised, loom; controls at most, before and after | 0%; 3% | 0%; 0% | 3%; 0% |
| Gate (c) | fails, unchanged | fails, unchanged | fails, unchanged |

At the decided point, MDN's lead-in is silent on all three networks. Its fixed late spikes still count as
raised in every trial, so its control half fails. The giant fibre is not raised by the loom. Gate (c)
reads the same before and after the change.
