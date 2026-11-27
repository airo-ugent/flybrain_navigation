# D1 gates (b) to (d) at 30 trials through the whole chain on the GPU step (sprint 14, task 3)

Status: run done 2026-10-10, exit 0 at 15:00. **Not a gate decision.** This is the registered form of the
run (30 trials, the loom set and the panoramas with their hygiene controls, the connectome and one pilot
instance each of N1 and N3c). It was run for its cost and its figures, at the stand-in operating point.
Per docs/decisions/wp1-d1-chain-smoke.md, no gate is decided until the PI registers the drive and the g_fe
target. This run does not pre-empt either. Protocol: docs/04 E1 gate rows (b) to (d), section 1.9 item 5.
The chain is as in wp1-d1-chain-smoke.md. The GPU step is the one in wp3-openloop-gpu.md.

## What changed

| Path | Change |
|---|---|
| `scripts/run_d1_gates.py` | New optional config fields: `instances` (ladder directories; empty means the male-cns connectome as before), `device` (cpu or cuda: flyvis and the core), `max_rows`, `drive` (constant or poisson) and `drive_hz`. The engine comes from `driven_engine`. On cuda it uses `states.gpu_step` (compiled, graph-captured sync-free step, frame current in `g_drive`, capacities doubled on overflow). The stimuli of a set run as one batch (rows are stimulus x trial; trial t starts in the same state for every stimulus). The g_fe grid is batched in the same way. Results also record wall time per instance and gate set (total, per trial, per stimulus-trial) and `gpu_peak_allocated_gb`. Engines are collected explicitly (`release`). Readout binning is one pass over the events. The existing `gates_bcd.yaml` still validates with unchanged meaning (constant drive, CPU, connectome) |
| `experiments/D1_gates/gates_bcd_30.yaml` | New, from `gates_bcd.yaml`: 30 trials, cuda, Poisson 2 Hz, units off, the three instances, `max_rows` 90 |

Checks: ruff clean; `tests/unit/test_d1_gates.py` and `test_lesions.py` pass (17). A CPU dry run with
2 trials and the three instances ran the whole new path end to end (exit 0; see stale outputs).

## Stand-ins in force (open PI decisions, not pre-empted)

Poisson background 2 Hz into every core neuron at gain 0.06875 mV. g_fe target 30 Hz, which gives
g_fe 0.05. ties_fixed, no synapse threshold, histamine excitatory, s = 1 (model time), units off, N3c as
the type-level rung. The engine is the GPU step with rate-level parity and flyvis runs on cuda. POOLED
column_to_vpn. Full-field panoramas without a grey surround. Our readings of "MDN above controls" and of
the (d) hygiene rule. The DNa01/DNa02 sign is [verify] (docs/05 6.2). Everything is a smoke under
stand-ins.

## Run

Run `d1-gates-bcd-30-97d1c90d7d0a5bce`:
- Outputs in `data/derived/D1_gates_bcd/97d1c90d7d0a5bce/` (results.yaml, rates.npz, manifest.yaml, run_card.yaml; git 101cb0f, dirty).
- MLflow experiment D1-gates, run `7ae0b884ebc744a7a6487361e4c7f963`.
- Figures in `data/figures/D1_gates/d1-gates-bcd-30-97d1c90d7d0a5bce/`, light and dark: gate_table, g_fe_calibration, bc_timecourses per instance, d_timecourses per speed and instance.
- Movies in `data/animations/D1_gates/d1-gates-bcd-30-97d1c90d7d0a5bce/` (7: the loom set, d0 at 30 deg/s, static, counterphase at 30; connectome rates).
- Log in `$FLYBRAIN_DATA/logs/d1-gates-30.log`.

The run used `polite_run -c 6 -m 48G -g 0`, started after the regime-fe-19 run had ended, with 20.9 GB
free on GPU 0, which another user's load kept 85 to 95% busy.

### Cost

| Stage | Wall |
|---|---|
| Render and sample 14 stimuli (CPU, supersample 3, translate re-matched) | 73 s |
| flyvis and currents, 14 stimuli (cuda) | 1.7 s (10 s on CPU in the dry run) |
| g_fe grid, 16 points x 14 stimuli, VPNs alone (GPU) | 10.9 s (114 s on CPU in the dry run) |
| Core, per instance: loom set (4 stimuli x 30 trials, 1.86 model s each, 2 engines) | 6.1 to 10.6 s; 0.20 to 0.35 s per trial; 0.05 to 0.09 s per stimulus-trial |
| Core, per instance: panoramas and controls (10 x 30, 2.8 model s each, 4 engines) | 21.3 to 21.8 s; 0.71 to 0.73 s per trial; 0.07 s per stimulus-trial |
| Movies (7) | 56 s |
| Whole run, from start to exit | 4.6 min (14:55:38 to 15:00:13) |

The core takes about 28 to 32 s per instance and version for 30 trials of all 14 stimuli. That is about
1,060 model s across rows, or 0.03 wall s per model s, compile and capture included. The D1 note estimated
81 to 315 s of GPU core for 4 versions x 1 instance, which is 20 to 79 s per version. This run lands at the
low end of that range on a busy card. The front end and calibrations took about 1.5 min in all, against
the note's bound of "under 0.5 GPU-hour".

**GPU peak allocated: 2.02 GB** (torch `max_memory_allocated`), 1.11 GB after the g_fe grid. Each engine
holds 0.6 to 1.2 GB.

### Earlier attempts (left on disk)

- `e7f636a9991e039b`, `max_rows` 120, MLflow `70bd1028…`: peak 10.36 GB.
- `a4da1f2f5711d8d6`, 60 rows, MLflow `3f5498ee…`: peak 10.80 GB.

Both peaks are over the 10 GB cap. The cause was engines whose compiled step and CUDA graph kept device
memory through reference cycles: the peak grew with the number of engines, not with their size. The fix
is `del` plus `gc.collect()` plus `empty_cache()` per engine. Both runs finished and their gate readouts
match the final run within trial noise (for example connectome MDN 13% and 7%, N1 (d) 17 to 18%). Both are
superseded. A later attempt with comment-only config changes hit the existing hash `a4da1f2f…` and stopped
at `mkdir` (exit 1, nothing written). That is why the final run uses 90 rows.

## Readouts against docs/04 E1 (not a gate decision)

Each trial is paired across stimuli. The response is the mean rate from onset to the end minus the last
300 ms of the grey lead-in. Hygiene through the sampler is unchanged from the dry run and from
wp1-d1-chain-smoke.md:
- dim: luminance exact, energy ratio 1.000;
- translate: energy ratio 1.004, matched, 0 frames capped;
- recede: ratio 1.99, not energy matched;
- static: 0.14 of the drifting grating's energy;
- counterphase: 0.66 to 0.70.

| Gate | Readout (criterion) | connectome | N1-8b236d | N3c-8a1dad |
|---|---|---|---|---|
| (b) | LPLC2 R above recede, translate, dim (>= 80%) | 0% | 0% | 0% |
| (b) | LC4 R, same | 0% | 0% | 0% |
| (c) | GF DNp01 R spikes: loom >= 80%, controls <= 10% | loom 100%, every control 100% | same | same |
| (c) | MDN above controls (our reading: >= 80%) | 7% | 23% | 23% |
| (d) | DNa01+02 L-R, 15 deg/s (sign, above static and counterphase, >= 90%) | **95%** (sign 95%) | 23% (50%) | 53% (62%) |
| (d) | same, 30 deg/s | **100%** (100%) | 17% (48%) | 67% (68%) |
| (d) | same, 60 deg/s | **100%** (100%) | 17% (43%) | 77% (77%) |

Notes on the readouts:

- **(b) LPLC2 R.** It now responds to the loom: +3.4 Hz on the connectome, +4.3 Hz on N1 and N3c, where the
  constant-drive smoke left it silent. It exceeds the translating disc in 100% of trials. It does not
  exceed the receding disc in any trial: recede gives +6.3 to +7.7 Hz. The recede control is not energy
  matched (ratio 1.99) and starts as an abrupt 60 deg disc. LPLC2 R exceeds the dimming disc in 70% (connectome)
  to 97% (N3c) of trials, with mean loom and dim responses within 0.3 Hz of each other.
- **(b) LC4 R.** It goes down with every disc (loom -4.2 Hz, dim -4.5, recede -4.1, translate -1.1).
- **(c) GF.** DNp01 R fires tonically at about 195 Hz before and after onset (connectome). It spikes in
  every trial of every stimulus, so the "<= 10% of control trials" half of the criterion cannot be met at
  this operating point whatever the loom does.
- **(c) MDN.** Responses are about +0.5 to +1.5 Hz to every stimulus alike.
- **(d) connectome.** It meets the row at every speed. The asymmetry grows with speed: about +8/-22,
  +15/-30 and +24/-39 Hz for d0/d180 at 15/30/60 deg/s. Note the offset: the clockwise responses are
  larger.
- **(d) N1.** It carries no rotation signal: sign share 43 to 50%, mean asymmetry under 2 Hz.
- **(d) N3c.** It carries a partial signal (62 to 77% sign), with a strong leftward bias in both
  directions: d0 means -5 to +1 Hz, d180 means -18 to -27 Hz.

With one instance per rung, the N1 and N3c columns are descriptive only. They are not a rank and not a
wiring-specificity test.

Core activity, means over the 14 stimuli:

| | connectome | N1 | N3c |
|---|---|---|---|
| Core | 7.2 Hz | 6.4 Hz | 7.2 Hz |
| VPN | 19.7 Hz | 21.3 Hz | 19.6 Hz |
| Neurons above 100 Hz | 1.7% | 1.2% | 1.7% |

g_fe 0.05 (VPN mean 24.7 Hz against the 30 Hz stand-in target; 2.0 Hz as g_fe -> 0, so under Poisson the
calibration curve is not flat, unlike the constant drive). Mean |I_k / g_fe| 169 to 180 per stimulus (max
13,841 to 15,536; the highest in the d180 panoramas), as in the smoke.

## Reading

At the stand-in operating point the whole chain runs at 30 trials in under 5 min, with a GPU peak of
2 GB. The connectome passes the (d) row as scored here. Gates (b) and (c) do not respond in a way the
criteria can credit:
- the receding disc drives LPLC2 R harder than the loom;
- LC4 R is suppressed by every disc;
- GF is tonic at about 195 Hz.

None of this is a gate decision. The drive, the g_fe target, the units and the recede control's form
are all open, and the docs/04 1.3 matched-point rule cannot be applied while the regime check fails.

## Stale outputs (nothing deleted)

| Output | MLflow (D1-gates) | What it is |
|---|---|---|
| `data/derived/D1_gates_bcd/bf57b5ea9e25dfb6/`, its figures and 1 movie | `ee1d97db…` | CPU dry run, 2 trials |
| `data/derived/D1_gates_bcd/e7f636a9991e039b/`, figures, movies | `70bd1028…` | Over the GPU cap |
| `data/derived/D1_gates_bcd/a4da1f2f5711d8d6/`, figures, movies | `3f5498ee…` | Over the GPU cap |

The log `d1-gates-30.log` holds all three GPU attempts in sequence. `d1-gates-30-dry.log` holds the dry
run.

## Open for the PI

- Everything that was already open for gates (b) to (d): the drive (Poisson or afferent-only), the g_fe
  target, the unit variant and the gate order 1, 0.5, 2, the column assignment, s, and the engine row
  (rate-level parity).
- **GF under a Poisson background into every neuron.** DNp01 fires tonically, so the gate (c) control
  criterion cannot be met at this point. Should the background reach the DNs at all?
- **The receding-disc control.** It is not energy matched (1.99) and it drives LPLC2 harder than the
  loom. Should it stay a (b) control in this form?
- Whether the CPU dry-run directory and the two over-cap GPU runs may be deleted.
