# WP1 record: the regime check at the registered instance counts (19 pilot instances per rung)

Status: recorded 2026-10-09, sprint 7 task 4 (docs/04 E1 item 4, section 1.3; follows
docs/decisions/wp1-regime-fallback.md, read that first). Runs from a dirty tree on 45ad487 (sprint 7 work
uncommitted). **Every number here is under stand-ins for open PI decisions**: Poisson background drive,
band 0.5 to 5 Hz, ties_fixed, no synapse threshold, histamine excitatory, s = 1, N3c as the type-level
rung (its change check fails: 68% of edges differ, against 90%).

## Sources and outputs

| Item | Value |
|---|---|
| Code | `flybrain/ladder/run.py` (pilot `regime-19`: identity, N5, N1, N3c, ties_fixed, seeds 0 to 18); `scripts/run_regime_check.py` (config `instances` selection, the drive-alone baseline, echo-state count per rung, per-rung summary figure; run manifests no longer hash script or module bytes, orchestrator ruling 2026-10-09) |
| Config | `experiments/E1_engine_gate/regime_check_19.yaml` (hash `b649b8c7…`); the earlier configs keep their hashes (`ec9346bc…` fallback, `c5df0a31…` constant, `c7506bd0…` qRTF) |
| Ladder run | `wp1-ladder-regime-19-20261009-1006`, MLflow "WP1-ladder" run `ab822453963b483cb9c65561c8196bd0`; floor table `data/derived/ladder_floor/bdb15ae76df1d48e/`; figures `data/figures/WP1_ladder/wp1-ladder-regime-19-20261009-1006/`; log `$FLYBRAIN_DATA/logs/ladder-19.log` |
| Instances | ladder/0.3, ties_fixed: identity `abdbef8fd7035e0b` and 19 each of N5, N1, N3c (57); 44 new (N5 and N1 seeds 5 to 18, N3c seeds 3 to 18), 13 existing (N5 and N1 seeds 0 to 4, N3c 0 to 2) and the identity regenerated into their own ids and matched their frozen edge tables (none rewritten; `built_utc` unchanged) |
| Grid run | `data/derived/E1_regime_check/2a19c51dce393345/`; MLflow "E1-regime" run `b6b31acce68a4a54a1555066236694c3`; figures `data/figures/E1_regime/e1-regime-19-grid-2a19c51dce393345/` (light and dark: 3 per network and `rungs_poisson`); log `$FLYBRAIN_DATA/logs/regime-19.log` |

## Cost

One tmux session (`ladder-19`), the two runs chained with `&&`, each under `polite_run -c 8 -m 48G` on
a loaded machine (load average 20 to 26). Ladder 8,633 s (2 h 24 min): per instance N5 32 to 38 s, N1 166
to 193 s (not under a minute as planned), N3c 223 to 280 s. Grid 58 min for 58 networks at dt 1 ms on
CPU (about 35 s per N5 network, 65 s per N1, N3c and connectome network). Chain 3 h 22 min, inside the 4 h
cap. Storage: 44 new instances, 5.4 GB; grid outputs 71 MB.

## The grid

As wp1-regime-fallback.md: the registered gain axis (0.06875, 0.1375, 0.275, 0.55 mV), Shiu's
suprathreshold kick, events shared by the trials (seed 0), targets keep their refractory period, 200 ms
warm-up, 500 ms recorded, the same pass, best-point and echo-state rules. The rate axis is extended past 2
Hz **as a declared extension** asked by the sprint 5 review: 0.25, 0.5, 1, 2 (registered) and 3, 5 Hz
(new). Only the Poisson drive is rerun (the afferent-only drive failed everywhere in sprint 5).

**Drive alone** (new): each rate once with no recurrent input (an empty weight matrix, so every neuron
fires at its kicks less the refractory loss). Each network's best point then reports the share of neurons
whose rate equals their drive-alone rate exactly (same events, so a neuron with no recurrent effect
matches to the spike).

## Results (dt 1 ms, CPU)

| Network | Passing | Best point | Superclasses in band | Above 100 Hz | Mean rate | Neurons at the drive-alone rate | Echo state |
|---|---|---|---|---|---|---|---|
| connectome | pass | 0.06875 mV, 2 Hz | 24 / 25 (folded 100%) | 0.40% | 3.40 Hz | 97.1% | FAIL (RMS 0.21 SD) |
| N5 | 19 / 19 | 0.06875 mV, 3 Hz (all 19) | 25 / 25 | 0.000 to 0.003% | 3.23 to 3.24 Hz | 96.7 to 96.9% | **PASS, 19 / 19** (settle 122 to 232 ms) |
| N1 | 19 / 19 | 0.06875 mV, 3 Hz (17), 2 Hz (2) | 24 to 25 / 25 | 0.004 to 0.023% | 2.16 to 3.37 Hz | 97.4 to 98.6% | FAIL, 0 / 19 (RMS 0.13 to 0.26 SD) |
| N3c | 19 / 19 | 0.06875 mV, 2 Hz (all 19) | 24 / 25 | 0.41 to 0.44% | 3.38 to 3.43 Hz | 96.9 to 97.1% | FAIL, 0 / 19 (RMS 0.14 to 0.24 SD) |
| drive alone | (would pass) | 3 Hz | 25 / 25 (1 Hz: 23, 2 Hz: 24, 5 Hz: 17) | 0% | 2.98 Hz | 100% by construction | not run |

**Verdict under the stand-ins: docs/04 E1 item 4 passes** (the connectome and 19 of 19 pilot instances of
each of N5, N1 and N3c; the rule needs 18 of 19). The connectome's grid at the registered points is the
sprint 5 grid to the digit; at the new points, gain 0.06875: 3 Hz 24 / 25 (0.39% above 100 Hz, passes),
5 Hz 10 / 25 (fails). From gain 0.1375 up the connectome has more than 1% above 100 Hz at every rate, as
before. Passing points: connectome and N3c at gain 0.06875 and 1, 2, 3 Hz only; N1 also at 0.1375 mV and
1 Hz on 10 of 19; N5 at 1 to 3 Hz on the two lowest gains (17 to 19 of 19) and at 0.275 mV, 1 Hz on 10.

What the numbers say:

1. **The drive accounts for the pass.** The drive alone, with no network at all, puts 23, 24 and 25 of
   25 superclasses in band at 1, 2 and 3 Hz with no neuron above 100 Hz, so it meets the criterion by
   itself at the same points where the networks pass. At every network's best point 96.7 to 98.6% of
   neurons fire exactly at their drive-alone rate; the recurrence changes the rate of 1.4 to 3.3% of
   neurons (almost all upward: 1.3 to 3.3% above it). The rate criterion at this drive does not test the
   network, and it does not separate the connectome from its nulls (all pass).
2. **The corner moved with the axis.** With 3 Hz available N5 and most N1 instances pick it (25 / 25); the
   connectome and N3c keep 2 Hz because at 3 Hz one superclass rises above 5 Hz (`cb_intrinsic`, 5.9 and
   5.97 Hz; `cb_motor` 5.53 Hz on one N1) and the tie at 24 / 25 goes to the lower drive. At 5 Hz the
   drive itself leaves the band (17 / 25 alone), so the optimum now lies inside the extended axis, at its
   lowest gain. At 2 Hz the one failing superclass is still `descending_neuron_tbc` (2 neurons, no kick in
   the window); folded, every network has every superclass in band at its best point.
3. **What separates the networks** is the recurrent tail: the connectome and N3c have 0.40 to 0.44% of
   neurons above 100 Hz at the best point, N1 under 0.03%, N5 at most 0.003%; and the spectral radius of
   count x sign (connectome 4,089; N3c 3,531 to 3,773; N1 1,011 to 1,185; N5 403 to 579). N3c keeps the
   connectome's tail, N1 and N5 remove it.
4. **Echo state per rung**: N5 19 of 19 pass (RMS 0 after 122 to 232 ms); N1 0 of 19, N3c 0 of 19 and the
   connectome fail (RMS 0.13 to 0.26 SD at 2 s, no settling). Same pattern as sprint 5 at 5 instances.
   docs/04 1.9 item 4 checks echo state per instance; under the present drive it would exclude every
   instance of N1 and N3c and the connectome.
5. Rates are 2 Hz-quantised per neuron (500 ms window); the median neuron fires 2 Hz at 2 and 3 Hz.

## Choices made here (design, for review)

1. **Rate extension 3 and 5 Hz**: 3 Hz between the registered top and the band's top, 5 Hz at the band's
   top (where a neuron at the kick rate is still in band). Declared in the config; registered points kept.
2. **Instance set by config** (`instances`: tie rule, rungs, seeds; exactly one instance of the current
   generator version per rung and seed, else the run stops) rather than 58 paths on the command line, so
   the selection is in the config hash.
3. **Drive-alone baseline** at the lowest grid gain with an empty weight matrix (every grid gain gives a
   suprathreshold kick, so the gain does not matter without recurrence); "neurons at the drive-alone
   rate" counts exact equality of the per-neuron rate.
4. **ties_fixed only** (one identity instance); sprint 5 found both tie rules identical in this check.
5. **N3c, not N3s**: docs/04 names N3s; N3s is below the floor in male-cns and N3c is the stand-in
   type-level rung. N3s has 5 pilot instances per tie rule (ladder/0.3) and was not extended to 19 here.
6. Regenerating the 13 existing instances (to put them in the floor table) cost about 20 min; each matched
   its frozen edge table.

## Open decisions for the PI

1. **Fallback drive**: the Poisson background passes at the registered counts, but the pass is set by
   the drive (point 1). Register it as is, use a subthreshold kick (which would make the rates a property
   of the network), or add a criterion the drive alone cannot meet.
2. **Rate axis**: register the extension (3, 5 Hz) or not; it moves N5 and N1 to 3 Hz and leaves the
   connectome at 2 Hz, so the matched operating point differs between rungs.
3. **Echo state**: fails on the connectome, N1 and N3c at every instance, passes on N5. How the check
   enters (exclusion, secondary analysis, another operating point) decides whether N1 and the type-level
   rung can be tested at all at this drive.
4. **Type-level rung** (N3c stand-in, failed change check) and whether N3s still needs 19 instances.
5. Unchanged: the band, the tie rule, the synapse threshold, histamine, s.

## Reproduce

```bash
export PATH=$HOME/.local/bin:$PATH
tmux new-session -d -s ladder-19 "scripts/polite_run.sh -c 8 -m 48G -- uv run --frozen python -I \
    -m flybrain.ladder.run regime-19 > \$HOME/data/flybrain/logs/ladder-19.log 2>&1 && \
  scripts/polite_run.sh -c 8 -m 48G -- uv run --frozen python -I scripts/run_regime_check.py grid \
    --config experiments/E1_engine_gate/regime_check_19.yaml > \$HOME/data/flybrain/logs/regime-19.log 2>&1"
```
