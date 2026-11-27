# WP1 record: the male-CNS replication gate under the PI's mapping rule (sprint 24, task 2)

Status: 2026-10-12. **PI decision 8 of 2026-10-12 (docs/decisions/pi-decisions-2026-10-12.md), implemented
here. It is a decision, not yet the OSF registration: every number below is a smoke until the
registration note is filed.** Follows wp1-shiu-malecns-map.md (sprint 15, the `flywireType`-only map) and
wp1-shiu-predictions.md (the FlyWire v783 run and its scoring rule).

**The decision.** Shiu's 164 tested predictions map to male-cns through `flywireType` and, where no
male-cns neuron's `flywireType` names a FlyWire type, through the identical male-cns type name. The 0.8
bar is scored on the mapped set; the directional subset (expect up or down) is reported beside it, as on
FlyWire. Then the gate run.

**Drive-form ruling (orchestrator, sprint 24; for the PI).** The replication gate uses Shiu's drive form:
the activated sets are Poisson-driven at the listed rates with no refractory period, nothing else is
driven (no background), every trial starts from rest. The task runs keep the registered Poisson
background (PI decision 1). docs/04 E1 says "all gates run at the matched operating point"; this ruling
departs from that for this one gate, as the FlyWire replication did. **The PI should confirm or reverse
it** (see the result: at Shiu's gain the male-cns core does not stay quiet under this drive).

**Principle 6.** The map uses type names and sides only. No response of any network enters the map, the
side rule, the drive or the scoring. Shiu's constants are used as published (w_syn 0.275 mV, f_poi 250);
nothing was tuned after seeing a male-cns response.

## (a) The mapping rule

| Item | Value |
|---|---|
| Script | `scripts/map_shiu_predictions_malecns.py --rule name-fallback` (sprint 15 default rule `flywireType` unchanged) |
| Output | `data/derived/shiu_malecns_map/24842ecd25572ec1/`: `predictions.csv` (164), `sets.csv` (147), `types.csv` (200), `malecns_sets.csv` (the male-cns members of each set, new), `results.yaml`, `manifest.yaml` (rule, the four input SHA-256s, git state, output hashes; no module bytes); figure `data/figures/E1_shiu_malecns/24842ecd25572ec1/coverage{,.dark}.{png,svg}` |
| Key | first 16 hex of the SHA-256 of the rule text and the input hashes; the sprint 15 key `83bce279641cf3bb` reproduces (rerun into the scratchpad: predictions, sets and types CSVs bit-identical, results.yaml differs only in the figure paths) |
| Cost | CPU, about 12 s, `polite_run -c 6 -m 32G -g none`; output about 1 MB |

**Result: 158 of 164 predictions fully mapped** (the PI's count), 100 of them with no ambiguous type.
Stimulated sets map in 158, silenced and readout sets in 164. The 6 left are the Fig. 2 screen rows P027
(aDT6), P082 (mime), P099 (pSG1), P117 (tinctoria, an untyped FlyWire id), P128 (vice), P130 (weaver):
their FlyWire types (11 CB types) have neither a `flywireType` match nor a male-cns type of that name.
Matched by name: JO-unclear, LB2a, LB2b, LB3a, LB3b, LB3c, LB3d, LB4b (male-cns gives their neurons the
family labels `LB3`, `LB2a-b` in `flywireType`, and no `flywireType` for JO-unclear).

**Directional subset of the 158: 57** (up 40, down 17); 101 expect "none". This is the whole directional
list of FlyWire (40 up, 17 down): every directional prediction maps. A silent engine would score 101 of
158 = 0.64 on the mapped set, below the bar (the sprint 15 map's 86 of 101 = 0.85 was above it).

**Side rule [design, not part of the PI decision; flagged].** The gate needs male-cns sets, not types: a
FlyWire type whose v783 neurons are all in the set takes all its matched male-cns neurons; otherwise only
those on the sides of the set's ids of that type (FlyWire `side`; male-cns `somaSide`, else `rootSide`,
which the labellar and JO sensory neurons carry). 57 sets are side-restricted (left-only sugar GRNs, one
MN9, single silenced neurons, which become every neuron of their type on that side). The rule removes no
prediction beyond the 6; in `sez_pSG1` (already unmapped) it also leaves the matched type CB0075 (FLA018,
2 male-cns neurons) with no neuron on the set's side (male-cns side labels can be absent). Examples: `sugar_grn_L` 21 FlyWire ids, 32 male-cns neurons; `water_grn` 18 and
21; `jon_all` 146 and 271; `MN9_contra_L` 1 and 1. Every member lies in the male-cns core.

## (b) The gate run

| Item | Value |
|---|---|
| Script | `scripts/run_e1_shiu_malecns.py` (new); config `experiments/E1_engine_gate/shiu_malecns_gate.yaml` (new; `ShiuMaleCNSGateConfig` in the script) |
| Network | male-cns v1.0 core (docs/05 section 4.1): 70,722 neurons, 13,762,528 edges, weights variant "all", male-cns signs by the loader (docs/05 section 1.4; male-cns has no Shiu sign table), Shiu's LIF constants |
| Engine | `SyncFreeCSREngine` on GPU 0, CUDA graph, **the deterministic uncompiled step** (PI decision 3), dt 0.1 ms, float32; the kicks are scheduled input drawn per trial from the trial seed (`seed * 1000 + k` as on FlyWire), so a trial does not depend on its batch; the activated neurons get refractory period 0 (Shiu model.py line 92) |
| Protocol | as `run_e1_shiu.py --predictions`: 1,000 ms per trial from rest, 30 trials per condition, silencing zeroes the set's outgoing synapses; 158 predictions use 138 conditions, 4,140 trials |
| Scoring | `flybrain.core.shiu_predictions` (the FlyWire rule, shared, unchanged): paired two-sided sign test (alpha 0.05) with Shiu's per-row bounds; reproduced when the call equals `expect`; the bar 0.8 on the mapped set, the split by expected class and the directional subset beside it, and over all 164 with the unmapped counted as not reproduced (information) |
| Persistence | one file per trial (`trials/<condition>__trial<NNN>.npz`, the FlyWire format), results.yaml rewritten after every condition with the predictions whose conditions are done; `--resume` reruns only the missing trials (bit-identical by the deterministic step) |

### Dry runs and cost

GPU 0 was held by the sprint's other task (`gpu0.lock` = `fe-sweep-19`, the front-end-on sweep of PI
decision 1) from 12:31 to 15:03. The dry run of 1 trial on 3 predictions (P001 to P003; conditions
`sugarL_200`, `sugarR_200`, `rest`) ran first on the CPU (same engine class and step, `--device cpu`, a
dry-run-only option, `polite_run -c 6 -m 32G -g none`), then on GPU 0 when the lock freed; both outputs
are in the session scratchpad, not under data/.

| Run | sugarL_200 | sugarR_200 | rest | Peak |
|---|---|---|---|---|
| CPU, 6 threads, batch 1 (s per trial) | 16.0 | 15.6 | 14.1 | |
| GPU 0, deterministic step, batch 1 (s per trial) | 4.9 | 3.6 | 3.6 | 0.19 GB |
| GPU 0, deterministic step, **batch 30** (full run, first 28 conditions) | 29.1 s per 30 trials | | | 0.91 GB |

**Measured: 0.91 s of engine time per trial at batch 30** (840 trials, 767 s; card shared with another
user's job at 82% utilisation), against 3.6 to 4.9 s at batch 1. The 4,140 trials therefore take about
63 GPU-minutes (computed here), well under the 6 GPU-hour cap. The starting capacities first chosen
(64 spikes, 16,384 edge slots per step and trial) overflowed three times in the CPU dry run and settled
at x8; the config starts there (512 and 131,072) and the full run has not overflowed. Output: about
1.15 GB of trial files at the end (230 MB after 840 trials).

### What the dry run shows (one trial: a smoke, no call)

Under Shiu's drive and constants the male-cns core responds far beyond the driven circuit. Driving the
32 left sugar GRNs at 200 Hz activates 16,817 of 70,722 core neurons in one second (CPU trial), 5,361 of
them above 100 Hz; the central-brain intrinsic neurons average 31.6 Hz, with 41% active, and the
descending neurons 11.1 Hz. At rest the core is silent (0 spikes), as on FlyWire. On FlyWire v783 the
same protocol gave the published MN9 rates within a few Hz (wp1-shiu-predictions.md); its active-set
size was not compared here. Whether the spread comes from the male-cns signs (the docs/05 1.4 rule, not
Shiu's table), from the larger graph with the VNC, or from the gain is not tested. Shiu's gain is the
published one, and changing it after seeing this response would break principle 6.

### The full run

The run was detached as tmux session `e1-shiu-malecns`, log `~/data/flybrain/logs/e1-shiu-malecns.log`. A
wrapper waited for the lock, took it at 15:03:44, ran the GPU dry run and then the gate; the gate exited 0
at 16:06:45 and the wrapper released the lock (the session was then killed). Output:
`data/derived/E1_engine_gate/e1-shiu-malecns-gate_d3e285ce48db36df/` (manifest hashing the inputs, the run
card, 4,140 trial files, results.yaml), MLflow run 0a92d7fb4f574e618ab1e632b4fcc384 (E1), figure
`data/figures/E1_engine_gate/e1-shiu-malecns-gate_d3e285ce48db36df/predictions_reproduced{,.dark}.{png,svg}`.

**Result (smoke, PI decision 8 not yet registered): 132 of 158 reproduced on the mapped set, 0.835, at
the 0.8 bar: pass.** All 138 conditions and 158 predictions scored; every mapped prediction was runnable
and every set member lies in the core.

| Class | Reproduced |
|---|---|
| up | 33 of 40 (0.825) |
| down | 7 of 17 (0.41) |
| none | 92 of 101 (0.91) |
| **directional** | **40 of 57 (0.70)** |
| over all 164, the 6 unmapped counted as not reproduced (information) | 132 of 164 (0.805) |

Agreement with Shiu's v630 model calls is 0.90. The pass rests on the "none" rows (a silent engine would
score 101 of 158 = 0.64); the directional subset is below 0.8. "Down" reproduces in 7 of 17: P133 to P135
(sugar plus bitter or Ir94e) and 4 of the 14 silencing rows (P151, P152, P157, P161).

- **The 26 misses.** Expected down, called none: P018, P020, P021, P023, P025, P026, P147, P148, P156,
  P162 (silencing one type moves the readout too little); expected up, called none: P043, P048, P080,
  P095, P115, P127; expected none, called up: P015, P016, P033, P061, P070, P100, P145, P146; P001 up
  called down (contralateral MN9 41.2 Hz against ipsilateral 145.3 Hz); P136 none called down.

**Cost (measured, `cost` in results.yaml).** 4,140 trials, 3,726 s of engine time (0.90 s per trial at
batch 30), 3,746 s wall, peak 0.93 GB on GPU 0, capacity factor x1 (no overflow).

**Reproduced from the stored trials.** The scoring of results.yaml (summary and all 158 rows, set sizes,
members outside the core, not-runnable list) was recomputed from the 4,140 trial files into the scratchpad
in the quality pass after sprint 24 and matches exactly.

## What remains

1. **Resume, if ever needed.** `scripts/polite_run.sh -c 6 -m 48G -g 0 -t e1-shiu-malecns-resume -- uv run
   --frozen --extra frontend python -I scripts/run_e1_shiu_malecns.py --config
   experiments/E1_engine_gate/shiu_malecns_gate.yaml --resume` under the lock reruns only missing trials.
2. **For the PI: the drive form.** The dry run says the male-cns core under Shiu's drive and gain is in a
   different regime from FlyWire v783 (a quarter of the core active from 32 driven GRNs). The gate passes
   under this ruling (0.835) on the strength of the "none" rows, with the directional subset at 0.70 and
   "down" at 7 of 17; it may measure that regime rather than the predictions. The alternative in docs/04 is the
   registered operating point (Poisson background, PI decision 1, sprint 24 task 1), with the activated
   sets added on top.
3. **For the PI: the side rule** (above; a design choice) and the male-cns signs (no Shiu table exists for
   male-cns; the loader's docs/05 1.4 rule is used).
4. The 6 unmapped Fig. 2 rows count as not reproduced in the over-164 fraction (information only); the
   bar is on the 158.

## Reproduce

```bash
export PATH=$HOME/.local/bin:$PATH
scripts/polite_run.sh -c 6 -m 32G -g none -- uv run --frozen python -I \
    scripts/map_shiu_predictions_malecns.py --rule name-fallback
# GPU 0 only, under the gpu0.lock convention
scripts/polite_run.sh -c 6 -m 48G -g 0 -t e1-shiu-malecns -- uv run --frozen --extra frontend python -I \
    scripts/run_e1_shiu_malecns.py --config experiments/E1_engine_gate/shiu_malecns_gate.yaml [--resume]
uv run --frozen --extra frontend pytest -q tests/unit/test_map_shiu_malecns.py tests/unit/test_shiu_malecns_gate.py
```
