# WP1 record: the operating point from the front-end-on g_fe sweep on the deterministic step (sprint 24, task 1)

Status: 2026-10-12. **Implements PI decision 1 of 2026-10-12 (docs/decisions/pi-decisions-2026-10-12.md);
a decision, not yet the OSF registration. Every number here is a smoke until the registration note is
filed; so are the figures under `data/figures/E1_regime/e1-fe-sweep-*` (their titles still say "band
placeholder" and do not carry this status).** Runs from a dirty tree (this sprint's uncommitted work): the
g_fe 0.0125, 0.025 and 0.035 coarse runs and the confirmation on f874664, the g_fe 0.05 coarse run on 29e04d6
(HEAD moved during the sweep with two status-page commits; the manifests record each sha).

## Decision in five lines

1. **Chosen point (by the rule below, stated before the coarse pass): g_fe 0.0125, Poisson gain 0.06875 mV,
   rate 1 Hz**, on the deterministic GPU step. It is the first passing point in the sense of decision 1:
   the smallest g_fe of the grid at which the connectome passes.
2. **Confirmation at 19 per rung passes everywhere**: the connectome passes and N5, N1 and N3c pass 19 of
   19 each at the chosen point (rule 18 of 19). 2 Hz at the same gain passes equally (57 instances); the
   tie went to the lower rate.
3. **Drive-alone caveat**: the Poisson drive plus the front end, with no recurrence, pass the criterion at
   that point by themselves (24 of 25 in band, 0.04% above 100 Hz), and 94.3 to 96.5% of every network's
   neurons fire exactly at the drive-alone rate at its best point. The pass does not separate network from
   input, as in sprints 5 and 14.
4. **The visual drive at the chosen point is weak**: VPN mean 4.6 Hz (connectome) against the 30 Hz target
   of the g_fe stand-in; the VPN superclass is now in band. The connectome passes only at g_fe 0.0125 and
   0.025 (VPNs 4.6 to 10.3 Hz) and fails at 0.035 and 0.05 (13 and 18 Hz) on the share above 100 Hz.
5. **Echo state passes at no point of any network** (0 of 960 coarse and 0 of 1,392 confirmation points).

## Sources and outputs

| Item | Value |
|---|---|
| Code | `scripts/run_regime_check.py` mode `frontend`, unchanged; it already took `step` from the config (`gpu_point` hands `cfg.step` to `states.gpu_step`, sprint 23). New test `tests/unit/test_regime_frontend.py::test_frontend_grid_runs_the_configured_gpu_step` (below) |
| Configs (new) | `experiments/E1_engine_gate/regime_fe_sweep_g0125.yaml`, `_g025`, `_g035`, `_g05` (coarse: connectome and seeds 0 to 2 of N5, N1, N3c, ties_fixed) and `regime_fe_sweep_19.yaml` (confirmation: seeds 0 to 18, g_fe 0.0125). All `regime_frontend_19.yaml` otherwise (24-point grid, caches e00/e01 frames 500 to 599, 200 ms warm-up, 2 s recorded, echo window 1 s) plus `step: deterministic` |
| Coarse runs | g_fe 0.0125: `E1_regime_check/1aaf6de82e48ba9c` (MLflow "E1-regime" `aae7f3a87b8746b2a08e96ec81fb63aa`); 0.025: `48bd02f6a6d97301` (`1bb35a1260dd474fba9c45b3d7a8b139`); 0.035: `6e79d67039119f98` (`f6c93a49406443febc49c1cd9306daf9`); 0.05: `c7c86c9c1e3da5d4` (`db0f7546a1e04680b4bcd2d114327ba3`). Figures `data/figures/E1_regime/e1-fe-sweep-coarse-g*-frontend-<key>/`. Log `$FLYBRAIN_DATA/logs/fe-sweep-coarse.log` |
| Confirmation | `E1_regime_check/d3e12b6885b2f85b` (`9766449429bb45a1bae6eafb22f2561d`), figures `data/figures/E1_regime/e1-fe-sweep-19-g0125-frontend-d3e12b6885b2f85b/`, log `$FLYBRAIN_DATA/logs/fe-sweep-19.log` |
| Disk | 74 MB (coarse results) + 103 MB (confirmation) + 67 MB figures = about 0.25 GB (du -sm) |
| Known blemish | each results.yaml carries the module's fixed `stand_ins` list, which still names "g_fe 0.05 (30 Hz target)" and "the GPU engine step with rate-level parity"; the config (hashed in the manifest) holds the true g_fe and `step: deterministic`. The list was not changed mid-sweep, so that the five runs share one code state. Since the quality pass after sprint 24, `fe_stand_ins(cfg)` names the config's g_fe and step (not part of the run key; config hashes unchanged); the five stored results.yaml keep the old list |

## The selection rule (written before the coarse pass was launched)

Applied to every network alike, from results.yaml only (docs/06 principle 6; no task readout is read):

1. Pass rule per (g_fe, gain, rate) point and network: at least 80% of the 25 superclasses in the 0.5 to
   5 Hz band and under 1% of core neurons above 100 Hz (`flybrain/core/criteria.py`). A rung passes at 90%
   of its instances (18 of 19; 3 of 3 in the coarse pass).
2. The chosen g_fe is the **smallest g_fe at which the connectome passes at some drive point**.
3. At that g_fe, among the drive points (gain, rate) where the connectome passes, the chosen point is the
   one with the **most passing instances** (all rungs pooled); a remaining tie goes to the lower gain, then
   the lower rate (the grid's tie rule).
4. The drive-alone caveat is reported beside it, as in sprint 14: at each passing point, whether the
   Poisson drive plus the front end with no recurrence pass by themselves.
5. If the connectome passes at no point of any g_fe, the sweep stops before the confirmation and the grid
   goes to the PI. The criterion is not relaxed.

**Order of events (disclosed).** The rule was written at 12:26:58 and the coarse job launched at 12:27:03.
The connectome's grid at g_fe 0.0125 (the first and smallest value) was logged by 12:30:47 with passes at
0.06875 mV, 1 and 2 Hz. Since the smallest grid value then satisfied rule 2 whatever the other three values
gave, the confirmation at g_fe 0.0125 was launched at 12:31:52, beside the rest of the coarse pass, to fit
the session's three hours. The drive point (rule 3) was applied after both runs ended and gives the same
point on the coarse and on the confirmation counts.

## Coarse pass (connectome and seeds 0 to 2 per rung; 24 points each)

Per g_fe: the rung verdicts (rule 3 of 3 here), and the drive plus front end alone (no recurrence) at the
lowest gain. "Passing points" are gain mV / rate Hz.

| g_fe | Connectome | N5 | N1 | N3c | Connectome passing points (instances passing there, of 9) | Drive alone: passes at | Drive alone at 0.06875 mV, 1 Hz: in band, above 100 Hz, VPN rate |
|---|---|---|---|---|---|---|---|
| 0.0125 | pass | 3 of 3 | 3 of 3 | 3 of 3 | 0.06875/1 (9), 0.06875/2 (9) | 1, 2, 3, 5 Hz at every gain | 24 / 25, 0.04%, 4.6 Hz |
| 0.025 | pass | 3 of 3 | 3 of 3 | 3 of 3 | 0.06875/2 (9) | 1, 2, 3, 5 Hz at every gain | 23 / 25, 0.30%, 9.3 Hz |
| 0.035 | fail | 3 of 3 | 3 of 3 | 0 of 3 | none | 1, 2, 3, 5 Hz at every gain | 23 / 25, 0.60%, 13.3 Hz |
| 0.05 | fail | 1 of 3 | 0 of 3 | 0 of 3 | none | 1, 2, 3, 5 Hz at every gain | 23 / 25, 0.83%, 19.5 Hz |

Rule applied: smallest g_fe with a connectome pass = **0.0125**; its passing drive points tie at 9 of 9
instances; the lower rate wins: **0.06875 mV, 1 Hz**.

Per network (best point by the grid's rule: most superclasses in band among points under 1% above 100 Hz,
ties to the lower gain, then rate; "at drive-alone rate" is the share of neurons firing exactly at the
drive-alone rate at that best point; echo state passes at 0 of 24 points on every row):

| g_fe | Network | Verdict | Passing points | Best point: in band, above 100 Hz | VPN Hz (best) | At drive-alone rate |
|---|---|---|---|---|---|---|
| 0.0125 | identity abdbef | pass | 0.06875/1, 0.06875/2 | 0.06875 mV, 1 Hz: 23/25, 0.51% | 4.6 | 95.0% |
| 0.0125 | N5 a9f549 | pass | 0.06875/1, 0.06875/2, 0.06875/3, 0.1375/1, 0.1375/2 | 0.06875 mV, 2 Hz: 24/25, 0.05% | 6.2 | 94.6% |
| 0.0125 | N5 695045 | pass | 0.06875/1, 0.06875/2, 0.06875/3, 0.1375/1 | 0.06875 mV, 2 Hz: 24/25, 0.05% | 6.2 | 94.5% |
| 0.0125 | N5 1c555d | pass | 0.06875/1, 0.06875/2, 0.06875/3, 0.1375/1, 0.1375/2 | 0.06875 mV, 2 Hz: 24/25, 0.05% | 6.1 | 94.7% |
| 0.0125 | N1 8b236d | pass | 0.06875/1, 0.06875/2 | 0.06875 mV, 1 Hz: 23/25, 0.07% | 5.1 | 96.1% |
| 0.0125 | N1 af82dc | pass | 0.06875/1, 0.06875/2, 0.06875/3 | 0.06875 mV, 1 Hz: 23/25, 0.06% | 5.1 | 96.5% |
| 0.0125 | N1 c11471 | pass | 0.06875/1, 0.06875/2 | 0.06875 mV, 1 Hz: 23/25, 0.06% | 5.1 | 96.3% |
| 0.0125 | N3c 8a1dad | pass | 0.06875/1, 0.06875/2, 0.06875/3 | 0.06875 mV, 1 Hz: 24/25, 0.50% | 4.7 | 94.7% |
| 0.0125 | N3c 6b2b2c | pass | 0.06875/1, 0.06875/2, 0.06875/3 | 0.06875 mV, 1 Hz: 24/25, 0.52% | 4.7 | 94.6% |
| 0.0125 | N3c f8fe9c | pass | 0.06875/1, 0.06875/2, 0.06875/3 | 0.06875 mV, 1 Hz: 24/25, 0.52% | 4.7 | 94.6% |
| 0.025 | identity abdbef | pass | 0.06875/2 | 0.06875 mV, 2 Hz: 20/25, 0.96% | 10.3 | 92.6% |
| 0.025 | N5 a9f549 | pass | 0.06875/1, 0.06875/2, 0.06875/3 | 0.06875 mV, 1 Hz: 23/25, 0.43% | 10.1 | 94.6% |
| 0.025 | N5 695045 | pass | 0.06875/1, 0.06875/2, 0.06875/3 | 0.06875 mV, 1 Hz: 23/25, 0.43% | 10.4 | 94.2% |
| 0.025 | N5 1c555d | pass | 0.06875/1, 0.06875/2, 0.06875/3 | 0.06875 mV, 1 Hz: 23/25, 0.42% | 10.5 | 94.4% |
| 0.025 | N1 8b236d | pass | 0.06875/1, 0.06875/2 | 0.06875 mV, 1 Hz: 21/25, 0.48% | 9.9 | 94.0% |
| 0.025 | N1 af82dc | pass | 0.06875/1, 0.06875/2 | 0.06875 mV, 1 Hz: 22/25, 0.47% | 10.0 | 94.5% |
| 0.025 | N1 c11471 | pass | 0.06875/1, 0.06875/2 | 0.06875 mV, 1 Hz: 22/25, 0.45% | 10.0 | 94.3% |
| 0.025 | N3c 8a1dad | pass | 0.06875/1, 0.06875/2 | 0.06875 mV, 2 Hz: 21/25, 0.94% | 10.3 | 92.1% |
| 0.025 | N3c 6b2b2c | pass | 0.06875/1, 0.06875/2 | 0.06875 mV, 1 Hz: 20/25, 0.94% | 9.4 | 93.0% |
| 0.025 | N3c f8fe9c | pass | 0.06875/1, 0.06875/2 | 0.06875 mV, 2 Hz: 21/25, 0.96% | 10.3 | 92.0% |
| 0.035 | identity abdbef | fail | none | 0.06875 mV, 1 Hz: 19/25, 1.30% | 13.0 | 92.2% |
| 0.035 | N5 a9f549 | pass | 0.06875/1, 0.06875/2, 0.06875/3 | 0.06875 mV, 1 Hz: 23/25, 0.73% | 14.1 | 93.1% |
| 0.035 | N5 695045 | pass | 0.06875/1, 0.06875/2 | 0.06875 mV, 1 Hz: 22/25, 0.73% | 15.0 | 92.8% |
| 0.035 | N5 1c555d | pass | 0.06875/1, 0.06875/2 | 0.06875 mV, 1 Hz: 22/25, 0.73% | 15.0 | 93.1% |
| 0.035 | N1 8b236d | pass | 0.06875/1 | 0.06875 mV, 1 Hz: 20/25, 0.80% | 13.7 | 92.3% |
| 0.035 | N1 af82dc | pass | 0.06875/1, 0.06875/2 | 0.06875 mV, 1 Hz: 21/25, 0.80% | 13.8 | 92.9% |
| 0.035 | N1 c11471 | pass | 0.06875/1 | 0.06875 mV, 1 Hz: 21/25, 0.79% | 13.7 | 92.7% |
| 0.035 | N3c 8a1dad | fail | none | 0.06875 mV, 1 Hz: 20/25, 1.29% | 12.8 | 91.6% |
| 0.035 | N3c 6b2b2c | fail | none | 0.06875 mV, 1 Hz: 20/25, 1.32% | 12.9 | 91.7% |
| 0.035 | N3c f8fe9c | fail | none | 0.06875 mV, 2 Hz: 20/25, 1.32% | 13.8 | 90.9% |
| 0.05 | identity abdbef | fail | none | 0.06875 mV, 1 Hz: 19/25, 1.65% | 18.3 | 90.7% |
| 0.05 | N5 a9f549 | fail | none | 0.06875 mV, 0.5 Hz: 15/25, 0.99% | 20.6 | 92.1% |
| 0.05 | N5 695045 | fail | none | 0.06875 mV, 1 Hz: 19/25, 0.99% | 21.9 | 91.1% |
| 0.05 | N5 1c555d | pass | 0.06875/1 | 0.06875 mV, 1 Hz: 20/25, 0.98% | 21.4 | 91.3% |
| 0.05 | N1 8b236d | fail | none | 0.06875 mV, 2 Hz: 19/25, 1.19% | 20.9 | 88.7% |
| 0.05 | N1 af82dc | fail | none | 0.06875 mV, 1 Hz: 18/25, 1.10% | 20.2 | 90.5% |
| 0.05 | N1 c11471 | fail | none | 0.06875 mV, 1 Hz: 18/25, 1.10% | 20.1 | 90.4% |
| 0.05 | N3c 8a1dad | fail | none | 0.06875 mV, 1 Hz: 20/25, 1.64% | 18.2 | 90.2% |
| 0.05 | N3c 6b2b2c | fail | none | 0.06875 mV, 1 Hz: 20/25, 1.67% | 18.2 | 90.2% |
| 0.05 | N3c f8fe9c | fail | none | 0.06875 mV, 1 Hz: 19/25, 1.64% | 18.2 | 90.1% |

At g_fe 0.05 the deterministic step reproduces sprint 14's compiled-step picture (connectome 19 of 25 and
1.65% against 19 and 1.64%; N5 passes only at 0.06875 mV, 1 Hz; N1 and N3c fail on the share above
100 Hz). The failures at 0.035 and 0.05 are all on the share above 100 Hz (connectome 1.30% and 1.65%; N3c
1.29 to 1.67%), which the VPNs' own tail feeds (drive alone 0.60% and 0.83%).

## Confirmation at 19 per rung (g_fe 0.0125; 58 networks x 24 points)

From `E1_regime_check/d3e12b6885b2f85b/results.yaml`. Verdict: **connectome passes; N5 19 of 19, N1 19 of
19, N3c 19 of 19** (rule 18 of 19); echo state 0 of 1,392 points.

Passing instances per drive point (all other points: none):

| Gain mV, rate Hz | Connectome | N5 | N1 | N3c | Instances (of 57) | Drive alone passes (in band, above 100 Hz) |
|---|---|---|---|---|---|---|
| **0.06875, 1 (chosen)** | pass | 19 | 19 | 19 | **57** | yes (24 / 25, 0.04%) |
| 0.06875, 2 | pass | 19 | 19 | 19 | 57 | yes (24 / 25, 0.04%) |
| 0.06875, 3 | fail | 19 | 17 | 19 | 55 | yes |
| 0.1375, 1 | fail | 19 | 0 | 0 | 19 | yes |
| 0.1375, 2 | fail | 15 | 0 | 0 | 15 | yes |

At the chosen point:

| Network | Passing | In band | Above 100 Hz | VPN mean | DN-pool mean | Best point (count) | At drive-alone rate (best point) |
|---|---|---|---|---|---|---|---|
| Connectome | pass | 23 / 25 | 0.51% | 4.6 Hz | 3.88 Hz | 0.06875 mV, 1 Hz | 95.0% |
| N5 (19) | 19 | 23 / 25 | 0.04 to 0.05% | 5.2 to 5.3 Hz | 1.78 to 2.24 Hz | 0.06875 mV, 2 Hz (19) | 94.5 to 94.7% |
| N1 (19) | 19 | 23 / 25 | 0.06 to 0.07% | 5.0 to 5.2 Hz | 2.13 to 2.97 Hz | 0.06875 mV, 2 Hz (13), 1 Hz (6) | 94.8 to 96.5% |
| N3c (19) | 19 | 23 or 24 / 25 | 0.49 to 0.54% | 4.6 to 4.8 Hz | 4.38 to 5.10 Hz | 0.06875 mV, 1 Hz (19) | 94.3 to 94.7% |
| Drive + front end alone | passes | 24 / 25 | 0.04% | 4.6 Hz | 1.02 Hz | n/a | 100% by construction |

The confirmation's first 10 networks are the coarse pass's 10 at g_fe 0.0125: **all 10 rate arrays
(24 points x 70,722 neurons) and all 24 drive-alone rows are bit-identical between the two runs**, which
ran concurrently on the shared card. This is PI decision 3's reproducibility, now on the regime path.

## What the result says (smoke)

- The registered criterion is met by every network at the chosen point, but the drive alone meets it too,
  and about 95% of neurons fire exactly at their drive-alone rate. As in sprints 5 and 14, the pass is
  set by the input, not by the network. Decision 1 registers the first passing point; it does not ask the
  point to separate network from input, so this is a caveat for the note, not a failure.
- Choosing the smallest passing g_fe chooses the weakest visual drive on the grid: the VPNs fire at about
  4.6 Hz, a sixth of the 30 Hz target that set the stand-in g_fe 0.05. At 0.025 (VPNs about 10 Hz) the
  connectome also passes, at 2 Hz only. No task readout was looked at (principle 6), and none may move
  the point; whether so weak a visual drive is acceptable is a PI question on a priori grounds (for
  example a VPN-rate target set in advance), to be answered before the registration note.
- Echo state fails everywhere under input, as before; its rule stays an open item.

## Costs

| Run | Wall | Notes |
|---|---|---|
| Coarse pass, 4 g_fe x (24 drive-alone points + 10 networks x 24 points) | 12:27:03 to 14:31:30 (124.5 min; per g_fe 27.6, 30.4, 32.4, 34.1 min) | tmux `fe-sweep-coarse`, exit 0. Ran beside the confirmation for its whole length |
| Confirmation, 24 drive-alone points + 58 networks x 24 points | 12:31:52 to 15:03:22 (151.5 min) | tmux `fe-sweep-19`, exit 0; about 2.4 min per N5 network and 3 to 4 min per N1 and N3c network while the coarse job ran, against 62 s per network in sprint 14 on the compiled step |
| GPU | GPU 0 only, 20.9 GB free at the start and another user's load at about 94% utilisation; own peak 0.98 GB allocated per process (two processes) | both tmux sessions killed after exit; the GPU 0 lock was held from 12:27 to 15:03 and removed by the job |

About 4.6 process-hours on GPU 0 in 2.6 h of card time (computed here). Decision 1's "about 2 GPU-hours"
was for the confirmation alone; it took 2.5 h on the shared card with the coarse pass beside it. The
deterministic step's cost against the compiled one cannot be read from these walls (two concurrent jobs
on a busy card).

## Verification

- `tests/unit/test_regime_frontend.py::test_frontend_grid_runs_the_configured_gpu_step` (new):
  `regime_frontend.yaml` loads with the default step left out of its dump (its hash unchanged);
  `step: deterministic` validates on `FrontendGridConfig` and enters the dump of the sweep configs; and
  `gpu_point` hands the config's step to `states.gpu_step` (CPU stand-in).
- Full CPU suite (`tests/unit tests/invariance tests/golden tests/benchmark sim/tests`, polite_run -g
  none), on the tree with both tasks of the sprint: 767 passed, 7 skipped. ruff check and format clean.

## Task (a): what was plumbed

The front-end grid (`FrontendGridConfig`, mode `frontend`), which is the path this sweep runs, already
honoured `step` since sprint 23: `gpu_point` builds its engine through `driven_engine` with the keywords of
`states.gpu_step(..., cfg.step)`. No code change was needed; the new test pins it. The drive-only grid
(`GridConfig` and its subclasses) runs on the CPU, where the step is one for both values, so its
validator's refusal of `step: deterministic` stays (it would write a field its engine ignores). Every
existing config keeps its hash: no existing YAML was changed and the serializer leaves the default out.

## Stale outputs

None. No earlier attempt of these runs exists; every output directory above is the only one for its key.

## Reproduce

From the repository root, `export PATH=$HOME/.local/bin:$PATH`, GPU 0 lock taken first:

```bash
for g in 0125 025 035 05; do
  scripts/polite_run.sh -c 6 -m 48G -g 0 -- uv run --frozen --extra frontend python -I \
      scripts/run_regime_check.py frontend --config experiments/E1_engine_gate/regime_fe_sweep_g$g.yaml
done
scripts/polite_run.sh -c 6 -m 48G -g 0 -t fe-sweep-19 -- uv run --frozen --extra frontend python -I \
    scripts/run_regime_check.py frontend --config experiments/E1_engine_gate/regime_fe_sweep_19.yaml
```

The runs were launched through two small wrappers in the session scratchpad (the coarse loop above as one
detached job, `-t fe-sweep-coarse`; the confirmation as `-t fe-sweep-19`), which also passed the GPU 0
lock between them. Each run refuses an existing output directory, so a rerun on the same tree needs a new
root or a changed input.
