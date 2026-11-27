# WP1 record: the operating point with the front end on (sprint 10, task 3)

Status: recorded 2026-10-10 (docs/04 E1 item 4 and section 1.3; docs/05 2.5 and 4.1; follows
docs/decisions/wp1-regime-19.md, read that first, and wp3-openloop-gpu.md for the GPU step). Runs from a
dirty tree on 3ad661a. **Every number here is under stand-ins for open PI decisions**: Poisson background
(rate on the grid), band 0.5 to 5 Hz, g_fe target 30 Hz (g_fe 0.05), ties_fixed, no synapse threshold,
histamine excitatory, s = 1, units off, N3c as the type-level rung (change share 0.82), the GPU engine step
with rate-level parity, batch 20261009T083448Z as pilot material. **Drive-alone caveat**: the Poisson drive
plus the front end, with no recurrence, meets the rate criterion by itself at 1 to 5 Hz (below); no
verdict here separates the network from its input.

## Sources and outputs

| Item | Value |
|---|---|
| Code | `scripts/run_regime_check.py` mode `frontend` (additive: `FrontendGridConfig`, `fe_currents`, `fe_point`, `gpu_point`, `fe_echo`, `fe_summary`, `fe_drive_alone`, `fe_network`, `drive_only_best`, `best_shift`, `frontend`); `select_instances` now skips FlyWire instances (their manifests name a `dataset`; sprint 8 put FlyWire v783 instances of the same rungs and seeds beside the male-cns ones, so every grid config with `instances` stopped with "not exactly one instance") |
| Tests | `tests/unit/test_regime_frontend.py` (3: config loads; echo rule on equal, drifting and settling rows; point rows share initial states and the currents reach the VPNs, CPU per-step engine) |
| Config | `experiments/E1_engine_gate/regime_frontend.yaml` (hash `30a65e8b…`) |
| Rerun (current) | `e1-regime-frontend-r2-frontend-60a911ad6cece36f`, `data/derived/E1_regime_check/60a911ad6cece36f/`; MLflow "E1-regime" run `6e3c58d5d1a648d091bf57b9a450c55d`; figures `data/figures/E1_regime/e1-regime-frontend-r2-frontend-60a911ad6cece36f/`; log `$FLYBRAIN_DATA/logs/regime-fe-3.log`. The review's rerun: run_id changed to `e1-regime-frontend-r2` (the run hash covers git SHA and dirty flag, not module bytes), the `gc.collect()` fix in place, the drive alone at every gain (below) |
| First run | `e1-regime-frontend-frontend-2cbb4846a89d8d9f`, `data/derived/E1_regime_check/2cbb4846a89d8d9f/` (results.yaml, manifest.yaml, run_card.yaml, per-network rates, 31 MB); MLflow "E1-regime" run `dcc1c31362574782ae83daf04a468f55`; figures `data/figures/E1_regime/e1-regime-frontend-frontend-2cbb4846a89d8d9f/` (light and dark: per network `grid_in_band_*` and `rates_by_superclass_*`, `rungs_frontend`, `best_shift`); log `$FLYBRAIN_DATA/logs/regime-fe-1.log` |
| Inputs | nominal front-end caches `data/derived/frontend_cache/68d9cf1e77830221/20261009T083448Z-e00/nominal` and `-e01/nominal` (file hashes checked on reading, VPN order checked against the input map); drive-only grid `data/derived/E1_regime_check/2a19c51dce393345/results.yaml` (sha256 in the manifest) |

## Design

- Grid: the registered gains (0.06875, 0.1375, 0.275, 0.55 mV) by the Poisson rates of wp1-regime-19.md
  (0.25, 0.5, 1, 2 and the declared extension 3, 5 Hz): 24 points per network (the registered 16 plus the
  extension), so the best point compares one to one with the drive-only grid.
- Networks: the connectome and seeds 0 to 4 of N5, N1 and N3c, ties_fixed, ladder/0.3 (16 networks; the
  same instance ids as in wp1-regime-19.md).
- Input: the held nominal currents I_k / g_fe of frames 500 to 599 (10 to 12 s, mid-route) of e00 and e01
  into the 8,726 VPNs through the 5 ms synaptic filter at **g_fe 0.05, fixed over the grid** (the sprint 8
  GPU pilot's value, set with the VPNs alone on e00's nominal currents at 2 Hz, 0.06875 mV: 24.3 Hz against
  the 30 Hz target). 200 ms warm-up under frame 499, then 2 s recorded (100 frames), dt 1 ms.
- GPU step: `driven_engine` with `flybrain.openloop.states.gpu_step` (compiled, graph-captured sync-free
  step, one 20-step chunk per frame) and `states.run_frames`, as in the pilot; capacities doubled on
  overflow (x1 to x8 used; x8 at the higher gains).
- Rows per point: 4 = 2 episodes x 2 initial states, the same Poisson events in every row, the same pair of
  initial states for both episodes. Rates: the state-a rows, pooled over the two episodes (4 s of input).
  Echo state at every point from the a/b pair of each episode: frame-sampled DN features (tau_r 50 ms,
  filter started after the warm-up), z-scored per DN over both rows with the SD floored at 1 Hz, pass if the
  RMS difference is below 0.05 SD by 1,000 ms from the start (warm-up included) and stays there to the
  end; a point passes only if both episodes pass. This is docs/04 1.9 item 4 at 20 ms resolution, not
  the per-step form of `flybrain.core.regime_check.echo_state`.
- Drive alone: each (gain, rate) with the currents and no recurrence (one edge of 1e-30 synapses: the
  compiled step needs a non-empty matrix); "neurons at the drive-alone rate" is exact equality of the
  pooled per-neuron rate against the drive alone at the best point's own gain and rate (the first run had
  the lowest gain only; every best point is at the lowest gain, so no number changed). The verdict's
  `drive_alone_passes` stays at the lowest gain; the open markers of `rungs_frontend` sit at each
  network's best (gain, rate) (every best gain in both stored runs is the lowest, so no marker moved).
- Pass rule, best-point rule and per-rung rule unchanged (at least 80% of 25 superclasses in band, under 1%
  above 100 Hz; ties to the lower gain, then the lower rate; the connectome and 90% of each rung).

## Results (dt 1 ms, GPU)

| Network | Passing | Best point | Superclasses in band | Above 100 Hz | DN-pool rate | VPN rate | At drive-alone rate | Echo state (best; points passing) |
|---|---|---|---|---|---|---|---|---|
| connectome | FAIL | 0.06875 mV, 1 Hz | 19 / 25 (folded 75%) | 1.64% | 8.36 Hz | 18.3 Hz | 90.8% | FAIL (RMS 0.40, 0.46 SD); 0 / 24 |
| N5 (5) | 2 / 5 | 0.06875 mV, 1 Hz (3), 0.5 Hz (2) | 14 to 21 / 25 | 0.98 to 0.99% | 5.40 to 6.24 Hz | 20.6 to 21.9 Hz | 91.1 to 92.1% | FAIL 0 / 5 (RMS 0.32 to 0.54); 0 / 24 each |
| N1 (5) | 0 / 5 | 0.06875 mV, 1 Hz (4), 2 Hz (1) | 18 to 19 / 25 | 1.10 to 1.19% | 6.67 to 8.72 Hz | 19.9 to 20.9 Hz | 88.7 to 90.5% | FAIL 0 / 5 (RMS 0.46 to 0.56); 0 / 24 each |
| N3c (5) | 0 / 5 | 0.06875 mV, 1 Hz (all) | 19 to 20 / 25 | 1.64 to 1.66% | 9.81 to 10.37 Hz | 18.2 to 18.3 Hz | 90.1 to 90.2% | FAIL 0 / 5 (RMS 0.43 to 0.54); 0 / 24 each |
| drive alone + front end | (would pass at 1 to 5 Hz) | | 1, 11, 23, 24, 24, 20 / 25 at 0.25 to 5 Hz | 0.82 to 0.89% | 0.27 to 4.92 Hz | 18.9 to 22.8 Hz | 100% by construction | not run |

Passing points: N5 seeds 2 and 4 at 0.06875 mV, 1 Hz only (20 and 21 / 25, 0.983% and 0.981% above
100 Hz). No other point of any network passes. Connectome grid at gain 0.06875 (in band / above 100 Hz):
0.25 Hz 7 / 1.5%, 0.5 Hz 13 / 1.6%, 1 Hz 19 / 1.6%, 2 Hz 18 / 1.7%, 3 Hz 18 / 1.7%, 5 Hz 13 / 1.8%; from
0.1375 mV up 2.8 to 16% above 100 Hz.

**Verdict under the stand-ins: docs/04 E1 item 4 fails with the front end on** (the connectome fails;
N5 2 of 5, N1 0 of 5, N3c 0 of 5). Drive-alone caveat: the drive and the front end alone (no recurrence)
pass at 1 to 5 Hz, so the failure is the recurrence adding to an input that already uses most of the
100 Hz budget, and a pass would not separate network from input either.

What the numbers say:

1. **The front end alone spends most of the 1% budget.** At g_fe 0.05 about 7% of the VPNs fire above
   100 Hz (612 to 653 neurons, 0.87 to 0.92% of the core) in every network and in the drive alone
   (0.82 to 0.89%). The recurrent tail of the connectome and N3c (0.78% of the core outside the VPNs above
   100 Hz, against 0.40 to 0.44% in the drive-only grid) then crosses 1%; N1 (0.27% outside the VPNs)
   crosses it narrowly; N5 (0.09%) stays just under at 0.98 to 0.99%.
2. **The VPN superclass is out of band by construction.** The g_fe target (30 Hz VPN mean) is above the
   band's top (5 Hz); `visual_projection` sits at 18 to 21 Hz at every best point, so at most 24 of 25
   superclasses can be in band. At the best point (connectome; seed 0 of each rung) the others out of band are
   `efferent_ascending` 23 Hz, `visual_centrifugal` 9.1 Hz, `descending_neuron` 8.4 Hz, `cb_intrinsic`
   6.5 Hz (and `descending_neuron_tbc` 0.25 Hz); N3c has the same set but `efferent_ascending`; N1 adds
   `cb_motor`, `vnc_motor` and `ascending_neuron`; N5 loses band at the bottom (sensory groups at 0.4 to
   0.5 Hz at 0.5 Hz drive).
3. **The best point moves down the rate axis.** Drive only: connectome and N3c 0.06875 mV, 2 Hz; N5 and
   most N1 3 Hz. Front end on: every network at the lowest gain and 1 Hz (two N5 at 0.5 Hz, one N1 at
   2 Hz). The gain stays at the bottom of the axis; the front end replaces part of the background drive.
4. **The DN pool fires 2 to 3.5 times its drive-only rate** at the best point: connectome 8.4 Hz (3.0 Hz
   drive only), N3c 9.8 to 10.4 (2.8 to 3.0), N1 6.7 to 8.7 (2.5 to 4.0), N5 5.4 to 6.2 (4.1 to 4.2). The
   drive-only DN rate is the mean over the two 2 s echo runs at its best point.
5. **Echo state fails everywhere under input**, at every grid point of every network (0 of 384 points),
   N5 included (it passed 19 of 19 drive-only). RMS at 2 s 0.32 to 0.56 SD at the best points, against
   0.13 to 0.26 drive-only for the connectome, N1 and N3c. With the same events and currents in both rows,
   the DN trajectories keep a memory of the initial state under visual input.
6. **Neurons at the drive-alone rate** fall from 96.7 to 98.6% (drive only) to 88.7 to 92.1%: the
   recurrence, fed by the VPNs, changes the rate of 8 to 11% of neurons.

Windows differ: the drive-only grid recorded 500 ms on the CPU; here 2 s on the GPU (rate-level parity,
not bit-reproducible). Rates are 0.25 Hz-quantised per neuron here.

## Resource use

`polite_run -c 4 -m 16G -g 0 -t regime-fe`, 02:34 to 02:44 (9.6 min, exit 0), GPU 0 with 21.0 GB free
at start; 1 to 2 s per point (compile and capture included), 30 to 37 s per network. **GPU peak allocated
11.55 GB, above the 8 GB bound of this task**: the compiled step holds its engine in a reference cycle,
so each point's engine stayed on the GPU until Python's collector ran. Fixed after the run (`gc.collect()`
before each new engine in `gpu_point`): 8 consecutive connectome points then hold 0.21 GB allocated and
peak 0.21 GB (scratch check, not logged). A rerun with the fix (tmux `regime-fe-2`, log
`regime-fe-2.log`) stopped at once with `FileExistsError` on the same output directory: the run hash
covers config, sources and git SHA and dirty flag, not module bytes, so the fixed code maps to the run
above; that directory was left in place and the numbers above are from the first run. `best_shift` was
redrawn from results.yaml after a marker fix (drive-only markers had no edge width) and relogged to the
same MLflow run.

## Choices made here (design, for review)

1. g_fe held at the pilot's 0.05 over the whole grid (docs/05 2.5: set once with the VPNs alone); not
   recalibrated per gain or rate.
2. Frames 500 to 599 of two episodes (mid-route), not the episode start.
3. Echo state at every point at frame resolution, inside the grid's own rows (4 rows per point), instead
   of a separate per-step run at the best point.
4. The 3 and 5 Hz extension kept, so the comparison with wp1-regime-19.md is like for like.
5. 5 instances per rung (pilot), not 19.

## Open decisions for the PI

1. **g_fe target against the band and the 100 Hz rule**: at a 30 Hz VPN target about 7% of VPNs exceed
   100 Hz and the VPN superclass is outside 0.5 to 5 Hz. Either count the VPNs (input-driven) out of the
   regime criterion, lower the g_fe target, or widen the band for input superclasses.
2. **Operating point with or without the front end**: the drive-only grid passes, this one fails on the
   connectome; which grid sets the matched operating point (docs/04 1.3: "all gates run at the matched
   operating point").
3. **Echo state under input** fails at every point on every rung, N5 included; the echo-state rule
   (exclusion, secondary analysis, another drive) is still open and is now binding for every network.
4. Unchanged: the fallback drive and its rate axis, the band, the tie rule, the synapse threshold,
   histamine, s, the type-level rung.

## Stale items left in place

`data/derived/E1_regime_check/2cbb4846a89d8d9f/` (the first run, over the GPU cap) is superseded by
`60a911ad6cece36f/` (the rerun) and left in place. tmux sessions `regime-fe`, `regime-fe-2` and
`regime-fe-3` remain open after their exit; logs `regime-fe-1.log` (the run; renamed from
`regime-fe.log` before the rerun attempt) and `regime-fe-2.log` (the stopped rerun).

**Rerun (review, 03:47 to 03:59, `polite_run -c 6 -m 48G -g 0 -t regime-fe-3`, exit 0; 11.6 min; GPU 0
with 21.0 GB free at start): GPU peak allocated 0.30 GB** (torch `max_memory_allocated`, the whole run), so
the `gc.collect()` fix holds over the full grid. Against the first run: the same best point for all 16
networks, the same passing networks (N5 seeds 2 and 4), the same verdict and drive-alone passes; per point
mean rate within 0.7% (median 0.02%), DN rate within 1.0%, share above 100 Hz within 0.8%; superclasses in
band equal at 377 of 384 points, off by one at 6 and by two at 1 (GPU nondeterminism, rate-level parity).
The tables above are from the first run and stand; the rerun's results.yaml is the current output.

## Reproduce

```bash
export PATH=$HOME/.local/bin:$PATH
scripts/polite_run.sh -c 6 -m 48G -g 0 -t regime-fe-3 -- uv run --frozen --extra frontend python -I \
    scripts/run_regime_check.py frontend --config experiments/E1_engine_gate/regime_frontend.yaml
```
