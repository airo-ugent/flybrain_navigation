# WP1 record: the added optic-lobe units (LPi and Li)

Status: recorded 2026-10-07, sprint 4 (docs/04 E1 item 2; docs/05 section 2.5 "Added optic-lobe units";
docs/06 section 2.1 `ol_units/` and section 5 goldens). Built to the rule as written; the run shows that
the rule as written does not give usable units at the native step (section "What the run shows"). Two
decisions for the PI follow from that, before D1 gate (b) can run.

## Sources and outputs

| Item | Value |
|---|---|
| Code | `flybrain/frontend/ol_units/units.py` (build, hash, freeze, load, `OlUnits`), `run.py` (CLI) |
| Tests | `tests/unit/test_ol_units.py` (5 tests) |
| Frozen units | `data/derived/ol_units/bc1d85f8e6f52494/` (`units`, `inputs`, `outputs` tables and `manifest.yaml`) |
| Unit hash | `bc1d85f8e6f52494afc5f2b789c307d619576b0c9195d47d904edf767fa4a99f` |
| Sources (in the manifest) | input map 68d9cf1e77830221 (anatomy `33fd758b…41f6d0`), VPN interface 530f2d2f9c466055 (content `70f168c9…7e492e017`), male-cns v1.0 annotation and transmitter files, flyvis 1.2.0 flow/0000/000 (checkpoint `d8a57a02…583e46a`) |
| Moving-edge response | `data/derived/ol_units_edges/a92b6a1d6593b59a/` (`edges.npz`, `manifest.yaml`); golden SHA-256 `a92b6a1d6593b59aee9559831a4ca9337680b3a84214db8cb0ed64621327c7d6` |
| Figures | `data/figures/WP1_ol_units/ol-units-20261007T160628/ol_units{,.dark}.{png,svg}` |
| MLflow | experiment paperA-WP1-ol-units, run `0c42d2b33fd8460aaff8526a902ffc85` (run card, unit and input-map hashes as tags, report JSON, figures; `git_dirty` true, uncommitted tree) |

Nothing here is derived from the GPL eye map: the units read flyvis activity pooled per eye and type, not
columns. The frozen tables are male-cns-derived (CC-BY) and stay under `data/derived/`.

## What the units are

- **Which neurons.** One unit per male-cns neuron of the listed families with at least one synapse onto a
  VPN: 755 LPi and 1,561 Li neurons, 48 types, sides R 1,166 and L 1,150. This equals the input map's
  `added_unit_neurons` (checked at build). Every male-cns LPi and Li neuron synapses onto a VPN, so the
  rule drops none. The family list is a parameter (`build(..., families=("LPi", "Li"))`); adding Tm, TmY,
  MeLo, Y or Tlp is a call with a longer tuple and gives a new hash.
- **Signs.** The male-cns rule of docs/01, as `column_to_vpn`: 1,985 units inhibitory (all 755 LPi; Li
  mostly glutamate or GABA), 331 excitatory. No photoreceptor synapses onto a unit, so the histamine
  decision does not touch the units.
- **Dynamics.** flyvis' `PPNeuronIGRSynapses`: tau dV/dt = -V + rest + sum w f(V_pre), f = ReLU,
  explicit Euler at the native 20 ms step with flyvis' `max(tau, dt)` and sources at the previous step.
  tau and rest are the medians over the member's 65 per-type values: **tau = 0.019839 s, rest = 0.54171**.
- **Inputs (edges into a unit).** From the frozen interface: every edge whose presynaptic neuron has a
  flyvis type (426,581 edges, 2,228,626 synapses, 47 flyvis types; R1-R6 and CT1 rows split over their
  flyvis types with weight 1/n as in `column_to_vpn`) and every edge between units (66,645 edges, 315,061
  synapses). Weight = male-cns sign x mean count x scale x gate (b) multiple.
- **Per-offset mean count.** The mean count over the male-cns edges of one (presynaptic male-cns type,
  unit type, column offset) class. Column offsets are pooled, as in the input map's `column_assignment`
  placeholder, so the class is (presynaptic type, unit type) and a flyvis source is its type's mean f(V)
  over the columns of one eye (the presynaptic neuron's side, else the unit's).
- **Scale.** The median of `edges_syn_strength` over the flyvis edge types leaving the presynaptic
  flyvis type (63 types have outgoing edges; median of those medians 0.0249). From a unit, of all flyvis
  edge types of the unit's sign: **0.019715 (inhibitory, -1) and 0.017484 (excitatory, +1)**. Tm30 has no
  outgoing edge in the member, so its 1,906 edges (3,838 synapses) onto units take the same-sign median;
  `scale_rule` marks these rows ("sign").
- **Outputs.** Every interface edge from a unit onto a VPN: 209,160 edges, 928,713 synapses, onto 7,626
  of 8,726 VPNs, I_k / g_fe += sgn_u c_uk f(V_u) (raw counts, docs/05 2.5), as `OlUnits` beside
  `VpnCurrentOperator`, ordered by the same `vpn_ids`.
- **Left out** (docs/05 2.5 and "no central feedback reaches the front end"): synapses onto units from
  other missing optic-lobe types 778,826, from core neurons 175,068 and from VPNs 194,233; unit outputs
  onto flyvis types and other optic-lobe neurons 1,353,680 synapses (flyvis is frozen, so LPi and Li do
  not feed back into T4, T5 and the rest) and onto core neurons 55,087.

### flyvis tensors used

From the member checkpoint loaded with `torch.load(weights_only=True)` into `flyvis.network.Network`
(strict), read back with `network.state_dict()`:

| Tensor | Shape | Indexed by | Used as |
|---|---|---|---|
| `nodes_time_const` | (65,) | `network.node_params["time_const"].keys` (cell types) | tau, median |
| `nodes_bias` | (65,) | `network.node_params["bias"].keys` | resting potential, median |
| `edges_sign` | (604,) | `network.edge_params["sign"].keys` ((source type, target type)) | sign of each edge type |
| `edges_syn_strength` | (604,) | `network.edge_params["syn_strength"].keys` (same order, checked) | the fitted scale |

`edges_syn_count` (2,355 per-offset log mean counts, not trained in this member) is not used: unit counts
come from male-cns. The medians are over types and edge types, unweighted by node or edge numbers.

## Hash

`unit_hash` is SHA-256 over the canonical JSON of the record (families, tensors, tau, rest, the rules,
the per-sign medians) and the content hash of each table (`vpn_interface.build.content_hash`, all
columns). The directory is the first 16 hex digits. Files are read-only; a rebuild into an existing id
is loaded and checked, never rewritten; `load` recomputes every file hash and the unit hash. **The gate
(b) multiple is not in the unit hash**: it is a constructor argument of `OlUnits` and belongs in the input
map record once gate (b) has run.

## The chain on CPU (synthetic panorama, as sprint 3)

Input map 68d9cf1e77830221 loaded with its expected hashes; rotating synthetic panorama (seed 7, 1 deg per
frame), 50 frames, `FrontEndChain` stepping one frame at a time, the units stepping after it on the
flyvis activity, 8 CPU threads.

- The units run at the native step: 20 ms, Euler rate dt / max(tau, dt) = **1.0** (tau < dt).
- Unit step **0.36 ms** median per frame (flyvis step about 6 ms in sprint 3).
- Per-frame and whole-sequence paths give identical unit currents (maximum relative difference 0.0).
- Build from the loaded inputs 2.2 s; whole run about 30 s.

## What the run shows (multiple 1)

1. **Period-2 oscillation at the native step.** With tau below the step, flyvis' Euler sets V(t) = rest +
   drive(t - dt); the unit-to-unit block (inhibitory almost throughout) has spectral radius **18.5** (9.3 at
   0.5, 37 at 2). At constant grey input every multiple of the grid alternates between two states, step to
   step: maximum |dV| between steps 3,595 (multiple 1), 995 (0.5), 10,764 (2); it falls below 0.1 only near
   multiple 0.05. The VPN current term of the units alternates with it (figure, right panel).
2. **Voltages far outside flyvis' range.** flyvis' own nodes at grey: V from -2.55 to 3.53 (median 0.37),
   total |input weight| per node median 1.97, maximum 8.74. Units: total |weight| from flyvis sources
   median 10.6, 95th percentile 89, maximum 2,526 (an LPi or Li neuron pools hundreds of presynaptic
   neurons, each an edge at its class's mean count). Grey states range from -3,395 to 43 (median -8.3).
   With unit-to-unit edges and 10 to 50 Euler substeps per frame (scratch diagnostic, not in the code)
   the grey state settles at multiples 0.5 and 2 but still spans -1,301 to 13 (0.5) and -41,640 to 39 (2).
3. **Unit currents dwarf the flyvis currents onto the H3 targets.** Mean over frames and neurons, I / g_fe:
   LPLC2 units -1,975 against flyvis |I| 176; LC4 -4,906 against 1,347; LPLC1 -10,985 against 909; LC16
   -1,240 against 79; LC10a -1,787 against 57. g_fe is one gain for both, so the units would set the VPN
   operating point.
4. **Moving edges** (right-eye lattice, ON and OFF edges in 8 directions at 60 deg/s, 69.6 deg aperture,
   left eye grey): the peak family-mean change of V is -91 to -104 (LPi) and -43 (Li ON), -60 (Li OFF),
   nearly the same in every direction. This is the oscillation's amplitude, not an edge response. Without
   the unit-to-unit edges (diagnostic in the report, `peak_by_family_without_unit_unit_edges`): LPi +0.53
   to +0.92 (ON, largest at 0 and 315 deg) and +1.09 to +1.25 (OFF); Li +2.81 to +2.84 (ON), -3.29 to -3.31
   (OFF). Pooled sources carry direction only through the T4 and T5 subtype means, so direction tuning is
   weak by construction until the column assignment exists.
5. **The golden.** `a92b6a1d…27c7d6` hashes the per-type mean change of V of the 46 right-side unit types
   (16 conditions x 170 frames, rounded to 1e-4, `input_map.arrays_sha256`), for the rule as built at
   multiple 1. Given item 1 it pins an oscillating state; it should be regenerated once the PI rules.

## What changes in the anatomy hash when the units are frozen in

The input map holds the units only as the placeholder component `added_unit_parameters` (anatomy part).
Freezing them in replaces that placeholder with a record of the same name (the registry fixes its part)
carrying the unit id and hash and the gate (b) outcome; no other component changes (`column_to_vpn`,
`added_unit_neurons`, `vpn_interface`, the DN pool and every calibration component stay as they are). So
the **anatomy hash and the map id change, the calibration hash does not**, and each gate (b) outcome gives
its own anatomy hash. Computed in memory from 68d9cf1e77830221 (not frozen), record `{status, ol_units_id,
ol_units_sha256, gate_b_multiple}`:

| Gate (b) outcome | Anatomy SHA-256 | Map id |
|---|---|---|
| multiple 1 | `2968a544439948ad7052d9c4f99228746b9172917084ae748d89f0d699f6c34d` | 5fb3a84ea46d76d0 |
| multiple 0.5 | `aeb789ad84c2a3ef785a67507a381554eaf5a7d056b256dba6ec913ff6b3d2cf` | 450a1351f7bc269d |
| multiple 2 | `3d793f6d8eaee12b2d206114ce14cb62c684b58666033f309fbdb78708f5d990` | 63b70eacf4f6177c |
| no units | `b195247ff1f21266a8174395e5d881234fe4841552a13cca08855d39b60d0a8b` | 740efdf1074c1b63 |

These are illustrations of the mechanism with this unit hash; any change to the rules below gives a new
unit hash and new anatomy hashes. `InputMap.hashes()` (the run-card list) does not yet include
`added_unit_parameters`; docs/06 section 6 asks for an "optic-lobe-unit parameter and scale hash" on the
run card, so it should be added when the map is rebuilt with the units (in `input_map.py`, outside this
area).

## Interpretations made here

1. Medians of tau and rest over the 65 per-type values (not per node).
2. The fitted scale is `edges_syn_strength` per edge type; "edges from the same presynaptic type" means
   the edge types with that source type, unweighted.
3. A flyvis type without outgoing edges (Tm30) falls back to the same-sign median, the added-unit rule.
4. Per-offset mean counts with offsets pooled (the column placeholder); the per-edge count is replaced by
   its class mean, the edge set itself is male-cns'.
5. Inputs from other missing optic-lobe types, core neurons and VPNs are dropped (docs/05: other missing
   types are not simulated; no central feedback reaches the front end); unit outputs onto flyvis neurons
   are dropped (flyvis is frozen).
6. Unit-to-unit edges are included (docs/05: "between added units, of same-sign flyvis edges").
7. Signs are male-cns (docs/01 rule) for both flyvis-type and unit presynaptic neurons.

## Open for the PI

1. **Stability at the native step** (blocks gate (b)): tau = 0.0198 s is below the 20 ms step, so the
   units have no low-pass and their recurrent inhibition oscillates with period 2 at every grid multiple.
   Options: integrate the units with substeps (state still exchanged at 20 ms); set tau for the units to
   at least the step; drop unit-to-unit edges (stable by construction: V = rest + drive).
2. **Magnitude** (blocks gate (b)): the scale rule times per-neuron edges gives inputs 5 to 300 times
   those of a flyvis node and unit currents 4 to 31 times the flyvis currents onto the H3 targets. Options:
   normalise each unit's input by its number of presynaptic neurons per type (a flyvis-like per-offset
   sum), extend the gate (b) grid downwards, or accept and let g_fe and gate (b) decide.
3. **Added families** beyond LPi and Li (sprint 3 item): the build takes the family list; nothing else
   changes.
4. **Tm30** scale fallback (item 3 above).
5. Open from earlier sprints and not pre-empted here: the interface tie rule (the units' edges come from
   the frozen interface with the strict majority; under ">=" the unit input set could change only through
   edges with exactly half their synapses in optic-lobe neuropils, not counted here), the histamine sign (no photoreceptor input to units), the
   synapse threshold of 5 (not applied: edges of any count are in), the DN-projecting rule and the regime
   band (not used here).

## Handoff

- Build and run: `scripts/polite_run.sh -c 8 -m 64G -- uv run --frozen --extra frontend python -I -m
  flybrain.frontend.ol_units.run` (about 30 s; `--no-mlflow` to skip logging).
- Use: `tables, doc = ol_units.load(path)`; `units = OlUnits(tables, doc["record"], fe.cell_types,
  chain.op.vpn_ids, multiple=m)`; `units.reset(activity0)` with the flyvis grey steady state as (2, types,
  721); then `units.step(activity)` after each `FrontEndChain.step`, or `units.run(seq, activity0)`.
  Total current: `chain` currents + `units.step(...)`, both I_k / g_fe.
- Golden test: docs/06 section 5 wants a golden under `tests/golden/` (outside this area); the hash and
  data above are ready for it but should wait for the PI's ruling on items 1 and 2.
- The `FrontEndChain` exposes flyvis activity only through its private `_activity`; the run script uses
  it. Folding the units into the chain belongs to `input_map.py`.

## Variants (2026-10-07, sprint 5)

Status: run and reported, **no variant chosen**; the PI rules (open items 1 and 2 above). The frozen
component `bc1d85f8e6f52494` is unchanged: the variants act at run time in `OlUnits`, and every default
is the rule as written (the default path is the sprint 4 expression; the grey numbers above are
reproduced, max |dV| 3,595 / 995 / 10,764 at multiples 1 / 0.5 / 2; the golden `a92b6a1d…` was not
rerun).

| Item | Value |
|---|---|
| Switch | `OlUnits(..., substeps=1, tau_min_s=0.0, unit_edges=True, normalise=False)` (`units.py`) |
| Run | `flybrain/frontend/ol_units/variants.py` (`python -I -m flybrain.frontend.ol_units.variants`), 54 s on 8 CPU threads, deterministic (two runs identical) |
| Tests | `tests/unit/test_ol_units.py::test_variants` (6 tests in the file) |
| Figures | `data/figures/WP1_ol_units/ol-variants-20261007/ol_unit_variants{,.dark}.{png,svg}` (rows: variants at multiple 1; columns: loom unit V, loom LPLC2 and LC4 currents against flyvis', edge ON 0 deg unit V) |
| MLflow | experiment paperA-WP1-ol-units, run `92648bcb55884a93be1c398da2552adb` (run card, unit and map hashes, `ol_unit_variants.json`, figures; `git_dirty` true) |

**Variants.** (a) `substeps=10`: 10 Euler steps of 2 ms per 20 ms frame, the flyvis input held over the
frame, unit-to-unit input re-evaluated each substep (Euler rate 0.1008). (b) `tau_min_s=0.02`: tau
floored at the step. (c) `unit_edges=False`: no unit-to-unit edges (V = rest + B x). Each with or
without `normalise`: every edge weight divided by the number of presynaptic neurons of its male-cns
type onto that unit, so each (presynaptic type, unit) pair contributes one term, mean count x scale x
mean f(V). Multiples 1, 0.5, 2.

**The two settings bracket docs/05's form** (added 2026-10-08 after review). flyvis sums one term per
(presynaptic type, column offset). Among a unit's n_pre presynaptic neurons of one type the number of
distinct offsets lies between 1 and n_pre, so `normalise=True` is the **one-offset lower bound** of that
sum and `normalise=False` (the rule as written, one term per neuron) its **n_pre upper bound**. The
column placeholder (no column per unit) is what forces one of the two bounds; the column-resolved form
lies between them. The level ratios therefore bracket the flyvis form: 0.11 to 0.82 normalised, 3 to 33
un-normalised. The ruling should name which is registered: the lower bound, the upper bound, or the
column-resolved form once units have columns.

**Stimuli.** The sprint 4 moving edges (16 conditions) and the registered loom `bc_loom_lv40ms` (stimulus
SHA-256 `8bc943b3…5ac7b`, 78 frames) on the right eye's lattice with the left eye grey, entering at
flyvis (the chain's sampler is bypassed, as for the sprint 4 edges); the rotating synthetic panorama
(50 frames, 1 deg per frame) through the whole sprint 3 chain (render, sampler W of 68d9cf1e77830221,
flyvis). flyvis' VPN currents are `VpnCurrentOperator` (POOLED column_to_vpn) on the same activity.

**Measures.** At grey after the 1 s reset, 20 more frames: the largest step-to-step |dV| over the last
10 and a period-2 index max(|V_t - V_t-1| / (|V_t - V_t-1| + |V_t - V_t-2|)) (1 alternates, 0 settled;
above 0.5 mostly alternation); the spectral radius of one frame's Jacobian at the end state (meaningful
only at a fixed point; at a period-2 state it is linearised at one phase). Voltage range over every
stimulus frame. For LPLC2 and LC4 (all neurons of the type) and each stimulus: level ratio = mean |I|
units / flyvis, evoked ratio = largest |change of the type-mean current from its grey value|, units /
flyvis. "Within 10x" = every ratio of the 3 stimuli x 2 targets in [0.1, 10]. Reference: flyvis mean
|I| LPLC2 154 to 176, LC4 1,347 to 1,367; flyvis node voltages at grey -2.55 to 3.53.

| Variant | P2 index | max dV/frame (grey) | Jacobian radius | V range | Level ratio | Evoked ratio | Within 10x level / evoked |
|---|---|---|---|---|---|---|---|
| a_substep x1 | 0.67 | 130 | 0.97 | -9,100 to 410 | 6.7 to 13 | 3.1 to 13 | no / no |
| a_substep x0.5 | 0.30 | 7e-7 | 0.73 | -1,800 to 170 | 3 to 5.8 | 0.39 to 4.6 | yes / yes |
| a_substep x2 | 0.29 | 8e-8 | 0.71 | -49,500 to 1,100 | 18 to 33 | 4.2 to 33 | no / no |
| a_substep_norm x1 | 0.00 | 0 | 0.57 | -41 to 1.9 | 0.13 to 0.40 | 0.019 to 0.086 | yes / no |
| a_substep_norm x0.5 | 0.00 | 0 | 0.44 | -11 to 1.0 | 0.11 to 0.36 | 0.011 to 0.046 | yes / no |
| a_substep_norm x2 | 0.47 | 1.6e-4 | 0.83 | -190 to 4.3 | 0.16 to 0.46 | 0.021 to 0.13 | yes / no |
| b_tau_floor x1 (= as written) | 1.00 | 3,600 | (0.22) | -5,200 to 320 | 3.6 to 11 | 26 to 220 | no / no |
| b_tau_floor x0.5 | 1.00 | 990 | (0.23) | -2,000 to 190 | 2.2 to 6.2 | 14 to 110 | yes / no |
| b_tau_floor x2 | 1.00 | 10,800 | (0.38) | -21,500 to 630 | 6.3 to 21 | 59 to 470 | no / no |
| b_tau_floor_norm x1 | 0.78 | 81 | 10.1 | -140 to 6.2 | 0.14 to 0.42 | 0.21 to 3.1 | yes / yes |
| b_tau_floor_norm x0.5 | 0.79 | 42 | 8.6 | -49 to 4.4 | 0.12 to 0.38 | 0.13 to 1.1 | yes / yes |
| b_tau_floor_norm x2 | 1.00 | 86 | 20.2 | -190 to 4.3 | 0.16 to 0.51 | 0.030 to 3.5 | yes / no |
| c_no_unit_edges x1 | 0 | 0 | 0 | -190 to 330 | 7.3 to 22 | 3.2 to 33 | no / no |
| c_no_unit_edges x0.5 | 0 | 0 | 0 | -97 to 160 | 3.7 to 11 | 1.6 to 16 | no / no |
| c_no_unit_edges x2 | 0 | 0 | 0 | -390 to 650 | 15 to 44 | 6.4 to 65 | no / no |
| c_no_unit_edges_norm x1 | 0 | 0 | 0 | 0.27 to 1.7 | 0.18 to 0.65 | 0.032 to 0.13 | yes / no |
| c_no_unit_edges_norm x0.5 | 0 | 0 | 0 | 0.40 to 1.1 | 0.14 to 0.56 | 0.016 to 0.063 | yes / no |
| c_no_unit_edges_norm x2 | 0 | 0 | 0 | -0.01 to 2.9 | 0.26 to 0.82 | 0.065 to 0.25 | yes / no |

What the table shows:

1. **(b) as specified is the rule as written.** flyvis' Euler already uses max(tau, dt); tau = 0.0198 s
   floored at 0.02 s gives Euler rate 1 either way, so (b) rows equal the sprint 4 numbers. A floor only
   helps once single-step Euler is stable, rate below about 2 / (1 + rho) with rho the loop gain, i.e.
   tau of the order of 10 dt at multiple 1: a change of tau, not a floor, and what (a) does numerically.
   With normalisation (b) still alternates (index 0.78 to 1.0, Jacobian radius 8.6 to 20).
2. **Sub-stepping alone** settles at grey at 0.5 and 2 but not at 1 (a slow oscillation of about 7 Hz in
   Li, visible in the figure, index 0.67), and leaves the voltages and currents of the rule as written
   (V to -49,500; currents 3 to 33 times flyvis').
3. **Normalisation is what brings the magnitude down**: every normalised variant is within 10x of flyvis
   on the level (0.11 to 0.82), un-normalised ones only at multiple 0.5. With sub-stepping or without
   unit-to-unit edges, the normalised units are settled at every multiple (a_substep_norm x2: residual
   1.6e-4 per frame).
4. **No stable variant is within 10x on the evoked change.** The stable normalised variants change the
   LPLC2 and LC4 type means by 1 to 25% of flyvis' change (loom: LPLC2 0.019 a_norm, 0.045 c_norm at x1).
   The unit voltages move by 0.003 to 0.03 under loom and edges (figure, rows 2 and 6): every input
   is a type mean over the 721 columns of one eye, so a local stimulus is diluted; this follows from the
   column placeholder, not from the variant. The only rows within 10x on both measures are a_substep x0.5
   (voltages down to -1,800) and b_tau_floor_norm x1 and x0.5 (alternating).
5. **Direction.** Under the moving edges the normalised units' family means differ by direction only
   through the T4 and T5 subtype means (as sprint 4); not analysed further.

**Recommendation (the PI rules): `a_substep_norm`** (10 substeps of 2 ms, inputs normalised per
presynaptic type, i.e. the one-offset lower bound of the flyvis per-offset sum), multiple left to gate
(b). Reason: the only variant that keeps docs/05's edge set
(unit-to-unit edges included) and is settled at all three multiples, with currents within 10x of
flyvis' level onto LPLC2 and LC4 (0.11 to 0.46) and grey voltages median 0.58; its departures from the
rule are numerical (substeps, state still exchanged at 20 ms) and the choice of the lower bound of the
per-offset form (above), not the per-offset form itself. Cost: 10
sparse unit-to-unit products per frame (2.9 s for all three stimuli, against 0.8 s for c_norm).
Fallback: `c_no_unit_edges_norm`, stable by construction and with voltages inside flyvis' own range
(0.27 to 1.7), but it drops the unit-to-unit edges docs/05 names (a deviation to register). Both leave
the evoked change at 2 to 25% of flyvis'; whether that matters waits for the column assignment, and
gate (b) decides whether the units help at all.

Open for the PI (adds to items 1 and 2 above): the variant and which bound of the per-offset form it
registers (lower, upper, or column-resolved later); whether normalisation should also apply on
the output side (unit onto VPN, raw counts now, as `column_to_vpn`); the substep count (10 was given;
not scanned); the "within 10x" reading (level and evoked, my measures). The ruling gives a new unit
hash only if it is written into the record (the variant belongs in `added_unit_parameters` with the
gate (b) multiple); the golden is then regenerated.

Handoff: `OlUnits(tables, doc["record"], fe.cell_types, vpn_ids, multiple=m, substeps=10,
normalise=True)` for the recommended variant; `scripts/run_d1_gates.py` (outside this area) builds
`OlUnits` with the defaults and needs the keywords once the PI rules.
