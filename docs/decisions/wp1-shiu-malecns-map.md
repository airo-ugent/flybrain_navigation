# WP1 record: Shiu's 164 predictions mapped to male-cns through `flywireType`

Status: recorded 2026-10-10, sprint 15 task 4 (docs/04 E1 gate table row "Male-CNS Shiu predictions via
`flywireType`, >= 0.8 reproduced"; D1 note section 4 row "Male CNS via `flywireType` (>= 0.8)"). Uncommitted
tree on abe994e. **No simulation**: this record maps neuron sets, it reproduces nothing. **Not a gate
decision and not a registration.**

**Stand-ins** (open PI decisions this rests on): Shiu's signs for the replication list (PI decision
2026-10-07, wp1-e1-replication-signs.md), the list's 28 [verify] items and the v630 to v783 id map at cosine
>= 0.95 (wp1-shiu-predictions.md, Open for the PI items 4 and 5). The D1 chain stand-ins (Poisson 2 Hz at
gain 0.06875 mV, band 0.5 to 5 Hz, g_fe 0.05 from the 30 Hz target, ties_fixed, no synapse threshold,
histamine excitatory, s = 1, units off, N3c as the type-level rung, the GPU step with rate-level parity,
flyvis on cuda) do not enter a type-name map, but every male-cns run built on it will carry them.

**Principle 6.** The mapping uses type names only: the FlyWire `cell_type` of each id and male-cns's
`flywireType` and `type` columns. No response of any network, on either connectome, enters it.

## Code and outputs

| Item | Value |
|---|---|
| Script | `scripts/map_shiu_predictions_malecns.py` (436 lines); tests `tests/unit/test_map_shiu_malecns.py` (9, synthetic tables plus the 164-row list) |
| Run | `uv run --frozen python -I scripts/map_shiu_predictions_malecns.py` under `polite_run -c 6 -m 32G -g none`, CPU, about 11 s |
| Output | `data/derived/shiu_malecns_map/83bce279641cf3bb/`: `predictions.csv` (164 rows), `sets.csv` (147), `types.csv` (200), `results.yaml`, `manifest.yaml` (the rule, the four input SHA-256s, git state, output hashes; no module bytes) |
| Figure | `data/figures/E1_shiu_malecns/83bce279641cf3bb/coverage{,.dark}.{png,svg}` |
| Inputs (SHA-256, checked against data/manifests) | `experiments/E1_engine_gate/shiu_predictions.yaml` `709502f9…4058`; FlyWire annotation table (Schlegel et al. 2024 supplement, a83b2776) `b214970b…83cd`; `proofread_root_ids_783.npy` `7c7b7e81…01be`; male-cns `body-annotations-male-cns-v1.0-minconf-0.5.feather` `2177e246…a3b2` |

The directory name is the first 16 hex digits of the SHA-256 of the rule text and the input hashes; the
script writes nothing when that directory exists.

## Method (declared in the script before the run)

1. Neuron sets: the list's 147 sets with Shiu's v630 ids replaced by their v783 ids
   (`ShiuPredictions.v783_neuron_sets`, as the v783 replication).
2. FlyWire type per id: `cell_type` of the pinned annotation table (the same column the FlyWire loader and
   N7 map use). `hemibrain_type` is not used as a fallback (it fills none of the 4 untyped ids anyway).
3. male-cns neurons: bodies with a superclass (the loader's 166,700). A FlyWire type matches the male-cns
   neurons whose `flywireType` names it. **`flywireType` holds comma-separated lists** (e.g.
   `LB1a,LB1d`, `TuBu09,TuBu10`; 2,751 of the 143,154 male-cns neurons with a `flywireType`), so the
   list is split and each name matches. The matched male-cns types are those neurons' `type`
   (`<untyped>` where a body has a `flywireType` but no type).
4. A set is **mapped** when every id is in v783, every id is typed, and every FlyWire type matches at least
   one male-cns neuron. A prediction is **fully mapped** when every set it stimulates, silences or reads,
   in its condition and in its baseline, is mapped.
5. Ambiguity flags per FlyWire type: **one to many** (it matches more than one typed male-cns type) and
   **many to one** (a matched male-cns type's neurons name more than one FlyWire type in all).
6. For information only, not part of the rule: the number of male-cns neurons whose own `type` is the
   identical name (`same_name_malecns_neurons`), and a second flag `fully_mapped_with_name_fallback`.

Counts: FlyWire per set (ids in v783) and per role (each id once). male-cns at type level: all neurons
matched through `flywireType`, both sides, each once per set or role. A set that is a part of its types
(a single neuron, one side) is flagged `subset_of_types`; the type-level count is then larger than the set.

## Result

**101 of 164 predictions (61.6%) are fully mapped through `flywireType`; 94 of them with no ambiguous
type.** Readout sets map in 164 of 164, silenced sets in 164 of 164; every failure is on the stimulated
side. 135 of 147 neuron sets and 181 of the 200 FlyWire types in the list are mapped.

| Rows | Group | Predictions | Fully mapped | Why not |
|---|---|---|---|---|
| P001-P002 | Fig. 1c sugar, contra MN9 | 2 | 0 | sugar GRNs (LB3b, LB3c, LB3d, LB4b) |
| P003-P016 | Fig. 1d sugar responders | 14 | 0 | sugar GRNs |
| P017-P026 | Fig. 1f sugar, one silenced | 10 | 0 | sugar GRNs |
| P027-P132 | Fig. 2 SEZ screen | 106 | 100 | 6 stimulated SEZ types (below) |
| P133-P136 | Fig. 3 sugar + bitter / Ir94e | 4 | 0 | sugar GRNs; Ir94e GRNs (LB2a, LB2b) |
| P137-P146 | Fig. 4a water responders | 10 | 0 | water GRNs (LB3a, LB3c) |
| P147-P157 | Fig. 4c,d water, one silenced | 11 | 0 | water GRNs |
| P158-P160 | Fig. 5b all JONs | 3 | 0 | JO-unclear (35 FlyWire neurons) |
| P161-P162 | Fig. 5d-f JONs, one silenced | 2 | 0 | JO-unclear |
| P163-P164 | Fig. 5g,h JO-CE / JO-F | 2 | 1 | JO-F holds JO-unclear (P164) |

**Unmapped FlyWire types (19)**, FlyWire neurons of the type in v783, and male-cns neurons with the
identical type name (information only):

| FlyWire type | FlyWire neurons | Same name on male-cns | Sets |
|---|---|---|---|
| LB3a | 30 | 17 | water_grn |
| LB3b | 25 | 11 | sugar_grn_L |
| LB3c | 32 | 23 | sugar_grn_L, sugar_grn_R, water_grn |
| LB3d | 29 | 26 | sugar_grn_L |
| LB4b | 10 | 8 | sugar_grn_L, sugar_grn_R |
| LB2a | 4 | 4 | ir94e_grn |
| LB2b | 4 | 3 | ir94e_grn |
| JO-unclear | 35 | 102 | jon_all, jon_f |
| CB0959 | 16 | 0 | sez_pSG1 |
| CB1097 | 5 | 0 | sez_mime |
| CB1825, CB2821, CB3792 | 3, 4, 6 | 0 | sez_weaver |
| CB1951, CB2367, CB3312, CB3413, CB3627 | 6, 8, 5, 5, 2 | 0 | sez_aDT6 |
| CB2551 | 6 | 0 | sez_vice |

The labellar gustatory types match no FlyWire name because male-cns labels them by family: its LB3a to
LB3d and LB4b neurons (85; plus 1 neuron typed `LB3`) carry `flywireType` `LB3`, and its LB2a and LB2b
neurons (7) carry `LB2a-b`, family labels that match no FlyWire `cell_type` in the list (checked after
the run with a join on the same feather; the bitter set's LB1a to LB1d carry their own names). Only
JO-unclear's 102 same-name neurons carry no `flywireType`. Untyped or missing ids: `sez_pSG1` has 3 of 6 ids
untyped on FlyWire and 1 id not in v783 (the rejected v630 id); `sez_tinctoria` has 1 of 4 untyped (its
types CB0700 and MN10 both match). With the identical-name fallback, 158 of 164 would map; the 6 left are
the Fig. 2 rows P027 (aDT6), P082 (mime), P099 (pSG1), P117 (tinctoria), P128 (vice), P130 (weaver).

**Ambiguous** (in the list's types). One FlyWire type to several male-cns types: CB0722 (GNG627, GNG628),
CB0806 (GNG180, GNG184), CB2054 (GNG319, GNG320), CB2160 (PS353, PS354), CB2195 (GNG309, GNG310), CB3150
(GNG338, GNG339), CB3438 (GNG388, PRW024), CB3923 (GNG602, GNG603), LB1a and LB1d (both to LB1a and LB1d).
The reverse (a matched male-cns type also named for another FlyWire type): CB2054 (with CB1488, CB2054b,
CB2054c), CB2160 and CB2872 (with each other), CB2388 (CB3623), CB2968 and CB3438 (with each other; CB3438
also CB2055, CB2644), LB1a and LB1d. The splits within a FlyWire type (two GNG types for one CB type) keep the
set whole; the merges mean the male-cns set holds neurons FlyWire puts in another type. 8 sets and 9
predictions are touched (7 Fig. 2 rows, P133 and P134); 7 of those 9 are among the 101.

## Caveats for any use of the 101

- **The mapped subset is mostly "none".** Of the 101, 86 expect "none" and 15 "up", 0 "down" (the full list:
  107, 40, 17). A silent engine would score 86 of 101 (0.85) on the mapped subset, above the 0.8 bar, by
  construction (the strictness noted for v783 in wp1-shiu-predictions.md, made worse here). The bar is only
  informative with a denominator or a second bar on the directional rows.
- **Sides and subsets.** 58 of 147 sets are a part of their FlyWire types (single silenced neurons, the
  ipsilateral MN9, left-only sugar GRNs). A type-level map takes both sides on male-cns; on male-cns the
  gustatory and JO sensory neurons have no `somaSide`, so a side rule for them needs another column:
  both exist (checked after the run): `entryNerve` is MxLbN for the labellar GRNs (3 of 92 empty) and AN
  for JO-unclear, and `rootSide` is filled for all 194 (R 143, L 51). Single-neuron silencing then silences both homologues.
- **Set sizes differ.** At type level the male-cns sets are larger or smaller than Shiu's (jon_ce 70 ids, 335
  male-cns neurons; jon_all 146 against 432 for the mapped types; bitter_grn 21 against 38). At a fixed
  per-neuron Poisson rate the total drive changes with the count.

## What remains before the male-cns gate can run

1. **The mapping rule** (PI): `flywireType` only (101 of 164); or a family-label match for the labellar
   GRNs (FlyWire LB3a to LB3d and LB4b to male-cns `flywireType` `LB3`, LB2a and LB2b to `LB2a-b`; this
   takes the whole family on male-cns, e.g. all 87 `LB3` neurons for a set of sugar GRNs, so it merges
   sugar and water GRNs; not computed by the script); or the identical-name fallback for the labellar GRN
   and JO-unclear types (158 of 164); and what to do with the 6 Fig. 2 types with neither
   (drop from the denominator, or count as not reproduced as on v783 for a readout with no neuron).
2. **Side and subset rule**: how a lateral set, a single silenced neuron and Shiu's "contralateral MN9" are
   chosen on male-cns (somaSide for central neurons; `rootSide` or `entryNerve` for sensory neurons, both
   present on male-cns).
3. **The drive form on male-cns.** Shiu's model has no background drive; male-cns runs under the D1 chain
   stand-ins (Poisson 2 Hz at 0.06875 mV) would add one. Whether the replication runs with Shiu's
   parameters and no background (as on v783) or at the matched operating point (docs/05 section 1.2
   rounding, docs/04 E1 "all gates run at the matched operating point") is open [verify]. Signs: male-cns
   has no Shiu sign table, so the docs/05 1.4 rule (per-type majority of the neuron predictions) applies.
4. **The 0.8 bar**: over all 164 (unmapped counted as not reproduced: at most 101 of 164, 0.62, below 0.8
   whatever the engine does), over the mapped set only (a silent engine reaches 0.85), or with a directional
   bar. docs/01 section 5.9 says "two Shiu predictions ported through `flywireType`", docs/04 the 0.8 fraction;
   the two texts differ [verify, PI].
5. **Cost** (computed here from the v783 run b3c49e1d: 4,320 trials in 11,003 s wall at 5 workers, about
   12.7 s per trial slot, Brian2 at dt 0.1 ms): the 101 mapped predictions need 102 conditions, 3,060
   trials, about 2.2 h at 5 workers; with the name fallback 138 conditions, 4,140 trials, about 2.9 h; at
   the v783 per-trial cost. The male-cns graph is larger than v783 (166,700 neurons against 139,255; its
   edges and per-trial cost on Brian2 not measured), so these are lower bounds [verify]. The GPU engine
   could batch it (not timed).

## Follow-up for a frozen module (not made: the K = 5 chain imports `flybrain/`)

`flybrain/connectome/flywire_mapping.type_table` groups male-cns neurons by the raw `flywireType` string,
so a neuron whose `flywireType` is a list (`LB1a,LB1d`) matches neither name; the N7 column
`malecns_types_by_flywireType` and the "94.9% of male-cns VPN neurons" and "93.9% of male-cns DNs" figures
(wp3-flywire-mapping.md) count list-valued neurons as unmatched. Split on commas there as in
`explode_flywire_types` here, and rerun the N7 map.

## Open for the PI

1. The mapping rule (item 1 above: `flywireType` only, the family-label match `LB3` / `LB2a-b`, or the
   identical-name fallback) and the side rule (item 2).
2. The drive form (item 3) and the denominator and bar (item 4), given that the mapped subset is 85% "none".
3. Whether docs/01's "two predictions ported" or docs/04's ">= 0.8 reproduced" is the registered form.
