# WP1 record: a sub-threshold Poisson background as a drive mode (sprint 31, PI decision 58)

Status: 2026-10-19. **Implements the CPU part of PI decision 58 of 2026-10-19
(docs/decisions/pi-decisions-2026-10-12.md): the drive option and the candidate points for the regime
check. A decision, not the OSF registration and not yet a plan amendment: nothing here is registered, and
every number here, and every number the runs below will give, is a smoke until the registration note is
filed.** No GPU was used; the regime check and gates (b) to (d) at the new point are the GPU day that
follows.

## The decision and why it needs a new mode

Decision 58: *a sub-threshold background, a plan change: kicks scaled below threshold or a constant
sub-threshold current, so the background depolarises without firing; then the regime check (decision 20's
criterion, 19 per rung) and gates (b) to (d) at the new point, then the K = 19 pilot.*

Today every Poisson kick is Shiu's `w_syn x f_poi` added to v (`LIFParams.w_poisson_mv`, f_poi = 250), so
its size scales with the gain and is always far above the 7 mV from rest (−52 mV) to threshold (−45 mV):

| Gain (mV per synapse) | Shiu kick (mV) | in units of rest to threshold |
|---|---|---|
| 0.06875 (the decided gain) | 17.19 | 2.46 |
| 0.1375 | 34.38 | 4.91 |
| 0.275 (Shiu) | 68.75 | 9.82 |
| 0.55 | 137.5 | 19.6 |

So each kick fires its neuron unless it is refractory: at 1 Hz the drive alone fires every core neuron at
0.99 Hz, and the kicks, shared by the streams of a room, are what most DNs carry (the K = 5 pilot,
wp3-t1-pilot-k5.md, and the scratch analysis of 2026-10-17: 76% of the connectome's DN features identical
with and without the scene).

## What changed

The engine's input path already scales every kick by one scalar, `params.w_poisson_mv = w_syn x f_poi`,
read by both the per-step CPU engine (`TorchCSREngine._deliver`, Poisson and scheduled kicks) and the
sync-free GPU step (`SyncFreeCSREngine._step_into`, compiled or deterministic). **No engine change was
needed**: the new field sets `f_poi` so that the kick is the declared fraction of rest to threshold; the
compiled and the deterministic step are untouched.

| Path | Change | Lines before, after |
|---|---|---|
| `flybrain/core/operating_point.py` | `kick_params(gain_mv, kick_frac=None)`: Shiu's params at the gain; with `kick_frac`, `f_poi = kick_frac x 7 mV / gain` (positive only). `core_engine`, `driven_engine` and `run_point` take `kick_frac` and pass it on | 206, 228 |
| `flybrain/config.py` | `RunConfig`'s dump also leaves out a subclass's unset `kick_frac` or `kick_fracs` (as the default `step`), so configs without the field keep their hash and keys | 237, 240 |
| `scripts/run_regime_check.py` | `frontend` mode: `kick_fracs` (list, optional) as an axis beside gain and rate; `fe_columns` gives the (fraction, rate) columns kick-major with rate 0 once (it has no kicks); each point records `kick_frac`; one in-band map per fraction; the npz carries `kick_frac` per column; stand-ins name the fractions; `point_label` keys the drive-alone verdict and `connectome_best_drive` by rate and fraction | 1525, 1568 |
| `scripts/run_d1_gates.py` | `GatesConfig.kick_frac` (optional, > 0) into `engine`; in `POINT_FIELDS` (a scale-factor fit and the gate run applying it must share it); in the results' `operating_point` when set | 1297, 1300 |
| `scripts/fit_d1_scale_factors.py` | `FitConfig.kick_frac` (it shares `POINT_FIELDS` and `run_d1_gates.engine`) | 257, 258 |
| `scripts/run_openloop_pilot.py` | `PilotConfig.kick_frac` (optional, > 0) into `engine`; in the run card's config and hash (so in the output key and the manifest's `config_hash`) when set; the drive stand-in names it | 761, 766 |
| `experiments/E1_engine_gate/subthreshold/regime_subthreshold_g005.yaml` | new: the candidate points (below) | 0, 56 |
| `scripts/gpu_step_shape_spread.py` | `OP_POINT` (the operating-point match between the material and the pilots) includes `kick_frac`; a run card without the key reads as None (Shiu's kick), so stored pilots keep matching | 657, 659 |
| `tests/unit/test_subthreshold_drive.py` | new: 17 tests (below) | 0, 235 |
| `tests/unit/test_gpu_step_spread.py` | `test_operating_point_match_includes_the_kick`: a run card without `kick_frac` matches an unkicked material and refuses a kicked one | 217, 231 |
| `tests/unit/test_openloop.py` | the CPU parity of the sync-free step against the per-step engine, parametrised over Shiu's kick and 0.5 | 203, 205 |
| `tests/unit/test_regime_frontend.py`, `tests/unit/test_d1_scale_factors.py` | call sites follow the new `kick` argument; a stand-in config namespace gains `kick_frac=None` | 95, 97; 163, 163 |

The table is the sprint-31 snapshot. The quality pass (2026-10-19) made `RunConfig`'s dump the one dump for
these fields (`GatesConfig`'s `scale_factors` and `PilotConfig`'s `replay_s` included, their own dumps
removed; no dump, hash or key changes) and gave each per-fraction in-band map its own pass verdict in the
title. Lines after it: `flybrain/config.py` 247, `scripts/run_regime_check.py` 1565, `scripts/run_d1_gates.py`
1290, `scripts/run_openloop_pilot.py` 755 (the four from 3874 to 3857).

**Meaning when absent.** The field absent (None) is today's drive exactly: `kick_params(g)` is
`replace(LIFParams(), w_syn_mv=g)`, the same params object as before, so the outputs are bit for bit those
of HEAD (a test builds today's engine directly and compares spike counts). `kick_frac: 1.0` does **not**
mean today's kick: it means a 7 mV kick, which at the decided gain is 0.41 of Shiu's 17.19 mV. The field is
the fraction of rest to threshold, as the decision asks, and Shiu's kick has no value on that scale that
is the same at every gain (2.46 at 0.06875 mV, 9.82 at 0.275 mV).

**Kicks.** They are still drawn by `poisson_events` from `(seed, 1)` per step and target, once per engine
and shared by every trial and stream (common random numbers), with the same events at every fraction (a
test checks it): only their size changes. The targets keep their refractory period, as before.

**Stored configs.** All 31 configs under experiments/ that validate as `PilotConfig`, `GatesConfig`,
`FitConfig` or `FrontendGridConfig` give the same config hash with this code as with HEAD 9437897 (checked
in the scratchpad against a `git archive` of HEAD); six of them are pinned in the tests.

## The arithmetic of the sub-threshold kick

Kick A = f x 7 mV, independent of the gain: f = 0.25 gives 1.75 mV, 0.5 gives 3.5 mV (f_poi 25.45 and 50.9
at 0.06875 mV).

**One kick from rest.** The step adds kicks after its threshold test; the next step leaks v by
exp(−dt / 20 ms) before testing. So one kick from rest fires only if f > exp(dt / 20 ms): 1.005 at dt 0.1 ms,
1.051 at 1 ms. f = 0.5 never fires, f = 1.0 lands exactly on the threshold, which is strict (v > v_th), and
does not fire either; f = 1.1 fires; Shiu's kick always does (tested on both engines at both dt). The
brief expected f = 1.0 to fire; it does not, and the record says so rather than redefine the field.

**Mean and spread of the background (shot noise, no firing).** Mean depolarisation r x A x τ_m (exactly
r dt A / (1 − e^(−dt/τ_m)) = r A x 20.5 ms at dt 1 ms), SD sqrt(r A² τ_m / 2), τ_m = 20 ms:

| f \ r | 5 Hz | 10 Hz | 20 Hz | 50 Hz |
|---|---|---|---|---|
| 0.25 (1.75 mV) | 0.18 ± 0.39 mV | 0.35 ± 0.55 | 0.70 ± 0.78 | 1.75 ± 1.24 |
| 0.5 (3.5 mV) | 0.35 ± 0.78 | 0.70 ± 1.11 | 1.40 ± 1.57 | 3.50 ± 2.47 |

The 1 Hz Shiu kick delivers r A = 17.19 mV/s; it would give 0.34 mV mean if it did not fire. A
sub-threshold background with the same mean input is 0.25 at 9.82 Hz or 0.5 at 4.91 Hz, so the grid's
(0.25, 10 Hz) and (0.5, 5 Hz) match today's point in mean input. The brief's (0.25, 20 Hz) gives twice it,
0.70 mV (measured 0.717 mV on 2,000 unconnected neurons against 0.718 predicted; the test holds it to 3%).

**Drive-alone rates** (CPU engine, 2,000 unconnected neurons, gain 0.06875 mV, dt 1 ms, 5 s after 200 ms;
mean rate and the share of neurons that fire at all; the unit tests hold the same pairs on 400 neurons):

| f \ r | 1 Hz | 5 Hz | 10 Hz | 20 Hz | 50 Hz |
|---|---|---|---|---|---|
| 0.25 | 0 | 0 | 0 | 0.0007 Hz (0.4%) | 0.16 Hz (55%) |
| 0.5 | 0.0001 Hz (0.1%) | 0.019 Hz (9%) | 0.15 Hz (54%) | 1.02 Hz (99.7%) | 8.1 Hz (100%) |
| 0.75 | 0.017 Hz (8%) | 0.41 Hz | 1.46 Hz | 4.8 Hz | 18.5 Hz |
| Shiu (absent) | 0.99 Hz | 4.95 Hz | 9.76 Hz | 19.2 Hz | 45.4 Hz |

A background "that depolarises without firing" in the strict sense is f = 0.25 up to 20 Hz and f = 0.5 up
to about 5 Hz; at 0.5 x 20 Hz and above two or three kicks within a few ms cross threshold, so the drive
alone fires by summation (1 Hz at 20 Hz, 8 Hz at 50 Hz), which is fluctuation-driven firing rather than a
clock, but firing. The 50 Hz columns are in the grid as the upper end, not as candidates in that sense.

## The candidate points (experiments/E1_engine_gate/subthreshold/)

`regime_subthreshold_g005.yaml`: the form of `experiments/E3_openloop/oppoint/regime_oppoint_g005.yaml`
(decision 20's stimuli: nominal currents of e00 and e01, frames 500 to 599, 200 ms warm-up, 2 s recorded,
echo window 1 s; deterministic step; seed 0) with

- g_fe 0.05, gain 0.06875 mV;
- `kick_fracs: [0.25, 0.5]` x `rates_hz: [5, 10, 20, 50]`, and rate 0 (the front end alone, no
  background: the reference without kicks; it runs once, not once per fraction): 9 points per network;
- networks: the drive alone with the front end and no recurrence (run first by the script), the identity,
  and seeds 2 and 4 of N5 and N3c (N5-1c555d and N3c-3dc1cb are seeds 2 and 4), 6 sweeps, 54 points;
- `drive_only_results`: the full-kick drive-only grid of the same instances (2a19c51dce393345), as in the
  oppoint configs; no sub-threshold drive-only grid exists, so the "best_shift" figure compares against
  Shiu's kick.

Run on the card (about 20 to 30 min, by the oppoint runs' rate of about 20 s per point), GPU 0 lock first:

    scripts/polite_run.sh -c 6 -m 48G -g 0 -t regime-subthreshold -- uv run --frozen --extra frontend \
        python -I scripts/run_regime_check.py frontend \
        --config experiments/E1_engine_gate/subthreshold/regime_subthreshold_g005.yaml

**The criterion to read the pass set with.** docs/04 E1 item 4 (frozen): the check passes if, for the
connectome and at least 90% of each rung's pilot instances, some grid point puts at least 80% of
superclasses in band with under 1% of neurons above 100 Hz; the band is the per-superclass 0.5 to 5 Hz of
docs/04 section 1.3 (design). PI decision 20 relaxes this to **a band of 0.5 to 10 Hz for every
superclass, at least 80% of superclasses in band (20 of the 25), under 2% of core neurons above 100 Hz**
(the bar in `flybrain/core/criteria.py`, the band in the configs). At 19 per rung, 90% means **18 of 19**
(the script's `k >= 0.9 x 19 = 17.1`); in this 2-per-rung candidate run it means 2 of 2, and the identity
must pass. For a shared operating point read each point's `passes` per network in results.yaml
(`grid.<network>.grid[0][j]`, with `drive` and `kick_frac`), not only each network's best point: the
candidate points are those passing on all five networks, with the echo-state check (`echo_state.passes`)
and the drive alone beside them (`drive_alone`; the point should not be a drive-alone pass, the caveat of
wp1-relaxed-point.md). Ties in `best_point` go to the lower gain, then the lower rate, then the first
fraction listed (0.25).

## Tests (tests/unit/test_subthreshold_drive.py, 17, all synthetic, CPU)

- `kick_params`: absent is Shiu's params unchanged (17.1875 mV at 0.06875 mV); a fraction gives f x 7 mV at
  any gain; zero and negative refused.
- one kick from rest at dt 0.1 and 1 ms on the per-step engine and the sync-free step: 0.5 and 1.0 never
  fire, 1.1 and Shiu's kick fire once.
- the mean depolarisation at (0.25, 10 Hz) and (0.25, 20 Hz) against the shot-noise formula (3%), and the
  arithmetic of equal mean input with the 1 Hz Shiu kick.
- drive-alone rates at (0.25, 10), (0.25, 20), (0.5, 5), (0.5, 20), (0.5, 50) and Shiu's kick at 20 Hz.
- the same kick events at every fraction; the same rates on a repeat (determinism).
- the absent field gives today's engine bit for bit.
- six stored configs (pilot x 2, gates, fit, regime frontend x 2) keep their hash with the field absent; a
  set field enters the dump and the hash; a non-positive one is refused.
- the candidate config loads (fractions, gain, g_fe, band, step, 9 columns with rate 0 once); an old
  frontend config keeps its columns.
- `fe_point` hands the fraction to the engine; `alone_at_best`, the labels and the verdict's
  `connectome_best_drive` with a kick axis.
- the pilot's and the gates' `engine` build with the config's `kick_frac`; the pilot's stand-in names it;
  `kick_frac` is in `POINT_FIELDS`.
- extended: `test_openloop.py::test_chunked_step_equals_per_step_drive[None, 0.5]`, the sync-free step
  against the per-step engine spike for spike in float64 on the CPU, with Shiu's kicks and with 0.5.

## Left alone, and why

- **A constant sub-threshold current.** It exists already where the plan had it: `drive: constant` in
  `driven_engine`, the regime `grid` mode and `GatesConfig` (`drive_mv` below 7 mV depolarises without
  firing). It is not added to the `frontend` regime mode or the pilot. The Poisson form was chosen because
  the constant current is the drive the plan already tried and dropped: on the connectome it failed the
  regime check (best 3 of 25 in band; wp1-core-cpu-benchmark.md), since a deterministic current cannot put a
  neuron at 0.5 to 10 Hz unless it sits within a fraction of a millivolt of threshold, so low graded rates
  have to come from fluctuations; a sub-threshold Poisson background gives those fluctuations (table above)
  and keeps decision 3's kick seed as the nuisance factor and decision 1's Poisson drive. If the PI wants
  the constant form at the new point, the frontend mode and the pilot need a `drive` field: a small change.
- **Other paths that drive the engine** are not given the field; each must take it before it runs at the
  new point: the closed-loop controller (`sim/tasks/controller.py`, which builds its own Poisson events and
  engine), `scripts/run_e5_lesions.py`, `scripts/run_time_scaling_steps.py`, `flybrain/descriptors/drive.py`,
  the regime `grid` mode and `flybrain/core/regime_check.echo_state` (CPU). The shape spread
  (`scripts/gpu_step_shape_spread.py`) reads the pilot's config through `run_openloop_pilot.engine`, so it
  already builds with it, and its `OP_POINT` match between pilots now includes `kick_frac`.
- **`scripts/pi_figures.py`** (frozen this sprint): `fig_regime` picks a grid point by gain and drive only
  (`at_point`, and `rates_hz.index(drive)` on `rates_frontend_<net>.npz`). It is pinned to run
  b3a82b2897e05a5b, so nothing changes today; a sub-threshold frontend run has duplicate rates in `rates_hz`
  (kick-major columns, a `kick_frac` array beside them), and that reader would take the first fraction's
  column. Open question 6.
- The engine (`flybrain/core/torch_csr.py`), `LIFParams`, the teacher, the people rule, labels.PARAMS,
  the plan documents, docs/status, the decisions file and other records: unchanged.
- No gates or pilot configs at the new point: they wait for the pass set.

## Proposed definition for the PI

**Sub-threshold Poisson background**: every core neuron receives independent Poisson kicks at rate r; each
kick raises v by f x (v_th − v_0) = f x 7 mV with f < 1 [design], so no kick alone fires a resting neuron;
the size does not depend on the synaptic gain, which sets the recurrent weights only. The kicks are drawn
from the run's kick seed by (seed, step) and shared by every stream of a room, as before. The point (f, r)
is chosen at g_fe 0.05 and gain 0.06875 mV under decision 20's criterion among f in {0.25, 0.5} and r in
{5, 10, 20, 50} Hz, preferring a point whose drive alone stays below 0.1 Hz (0.25 to 20 Hz, 0.5 to 5 Hz).

## Open questions

1. **f and r are [design].** Which pass-set point to take, and whether the rule is "lowest r passing on
   every network at f = 0.25, else f = 0.5", or a mean-input match with today's point (0.25 x 10 Hz or
   0.5 x 5 Hz), is the PI's choice after the run.
2. **The plan text to amend** (dated amendment; the plan stays frozen here): docs/04 E1 item 4 lists the
   constant current, then Poisson background or afferent-only drive; the sub-threshold kick is a fourth
   form. docs/04 section 1.3 puts gain and background drive on one 4 x 4 grid; f is a third quantity, best
   fixed a priori so the grid stays gain x rate. docs/05's background-drive wording follows.
3. **Gates (b) to (d) rerun** at the chosen point (decision 58), then the K = 5 read on the twelve rooms
   and the K = 19 pilot: `GatesConfig`, `FitConfig` and `PilotConfig` take `kick_frac` now; the configs are
   written once the point is chosen. A scale-factor fit made at Shiu's kick will not apply at the new
   point (`POINT_FIELDS`).
4. **Shared kicks.** The kicks stay common to the streams of a room. Below threshold they no longer fire DNs
   one for one, but they still enter every stream alike; whether the DN features still carry mostly drive
   is the K = 5 read's question.
5. **Afferent-only.** The configs' rate 0 is the front end alone (VPN input only, no background), the
   reference the brief calls afferent-only; it is not docs/04's "afferent-only drive as in the Shiu model"
   (Poisson onto the sensory afferents), which decision 58 offered and did not take.
6. **The PI figure's regime reader.** When a sub-threshold frontend run becomes `fig_regime`'s source,
   `at_point` and the npz lookup in `scripts/pi_figures.py` must key on (gain, drive, kick_frac); the file is
   frozen this sprint, so it is left as it is.
