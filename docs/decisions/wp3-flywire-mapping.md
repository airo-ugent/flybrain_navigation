# WP3 record: the FlyWire v783 replication mapping (N7)

Status: recorded 2026-10-09, sprint 8 (docs/05 section 1.4; docs/04 E1 item 6, E2, E4; docs/06
principle 7). Code: `flybrain/connectome/flywire_mapping.py`, `flybrain/frontend/vpn_interface/flywire.py`
(the male-cns build applied to FlyWire), `flybrain/ladder/flywire.py` (the rewire source), pilot
`flywire` in `flybrain/ladder/run.py`; tests `tests/unit/test_flywire_mapping.py` (7). Uncommitted tree
on bea78a9.

**Stand-ins for open PI decisions** (every output here rests on them): ties_fixed, no synapse threshold,
histamine excitatory, N3c as the type-level rung with its change share beside it, the male-cns
DN-projecting rule [design]. Signs follow the docs/05 1.4 rule (per-type majority of per-neuron
predictions), as the PI ruled for everything after the Shiu replication (wp1-e1-replication-signs.md).

## Inputs and how an edge's neuropil is assigned

- Neurons: the 139,255 proofread root ids of v783 (as the loader). Annotations: the pinned Schlegel et al.
  2024 supplement (a83b2776; licence still open, sprint 2), whose optic-lobe types are Matsliah et al.'s.
  14 neurons have no annotation row (superclass missing, counted as core); 1,541 are untyped.
- **Edges.** Each row of `proofread_connections_783` is one (pre, post, neuropil) triple with its synapse
  count, the neuropil being where those synapses sit. `count` sums an edge's rows (15,091,983 edges,
  54,492,922 synapses; equal to the loader's weights edge for edge, checked on every source load);
  `count_ol` sums its rows in LA, ME, AME, LO and LOP of either side. UNASGD (3,193 rows) and OCG are not
  optic lobe. This is the male-cns rule (ROI of the postsynaptic site) at the resolution FlyWire publishes.
- **Per-neuron neuropil tables** (`per_neuron_neuropil_count_pre/post_783`, all partners, fragments
  included) give each neuron's total input for the audit and its primary neuropil for N3c (most pre +
  post synapses, side suffix dropped, UNASGD skipped). No neuron gets more proofread input than its
  per-neuron post total (checked once, 0 of 139,255).

## (1) The mapping table

Frozen in `data/derived/vpn_interface_flywire/33061fdbba8ab921/` (`map_*.parquet`, each with its content
SHA-256 in `manifest.yaml`); counts below are from that manifest.

- **Superclasses** (`map_superclasses`): FlyWire names written in the male-cns vocabulary so the male-cns
  code runs unchanged: optic -> ol_intrinsic (77,537), sensory with cell class visual -> ol_sensory
  (11,391; photoreceptors), visual_projection (8,038), visual_centrifugal (524), central -> cb_intrinsic
  (32,383), other sensory -> cb_sensory (5,513), descending -> descending_neuron (1,303), ascending,
  sensory_ascending, motor, endocrine. Source classes: flyvis 66,655, missing_ol 22,643, core 49,957.
  `visual_centrifugal` maps one to one, so centrifugal neurons (524 here, 563 on male-cns) are neither
  VPN, optic-lobe nor DN: they are core on both datasets, their core-to-core edges outside the optic lobe
  are rewirable like any core neuron's, and their output onto optic-lobe neurons stays fixed.
- **Types** (`map_types`, 15,909 names): 4,688 names in both datasets, 4,158 FlyWire only, 7,063 male-cns
  only (mostly VNC types FlyWire cannot have). 65.3% of FlyWire's typed neurons sit in a name-matched type.
  The column `malecns_types_by_flywireType` gives, for each FlyWire name, the male-cns types whose own
  `flywireType` annotation is that name: the cross-match where names differ.
- **flyvis types** (`map_flyvis_types`): identical names plus seven renames, each the `flywireType` that
  male-cns gives the corresponding type: R1-6 -> R1 to R6, CT1 -> both compartments, TmY9q and
  TmY9q__perp -> TmY9, Tm5f -> Tm5Y, Tm31 -> Tm30, TmY11 -> TmY13, Tm27 -> TmY18. Mi3, Mi11, Mi12 and Tm28
  have no type in either dataset. Am: FlyWire "Am" (2 lamina neurons) maps by name.
- **VPN set** (`vpn_neurons`, `vpn_types`, `map_vpn_families`): every FlyWire `visual_projection` neuron
  not of a flyvis type (TmY14 stays in the front end as on male-cns): **7,668 neurons, 326 types** (male-cns
  8,726 and 346). Names: 139 VPN types in both, 186 FlyWire only, 207 male-cns only; 79.1% of FlyWire VPN
  neurons sit in a name-matched type. The name gap is nomenclature: male-cns LoVP (102 types) and MeVP (62)
  against FlyWire LTe (78) and MTe (57); by male-cns's `flywireType`, **94.9% of male-cns VPN neurons map
  onto a FlyWire VPN type**. The audit targets LPLC1, LC16, LPLC2, LC4 and LC10a exist on FlyWire by name.
  DN-projecting under the male-cns rule: 112 types (male-cns 141); of the 139 name-matched types the flag
  agrees for 114. **LC16 is not DN-projecting on FlyWire** (it just passed on male-cns), nor LC10d, LC6,
  LLPC4 and others; LC10c-2, LPC2, LT82b are DN-projecting on FlyWire only.
- **DN pool** (`dn_pool`, `map_dn_families`): every FlyWire `descending` neuron, **1,303 neurons, 473
  types** (male-cns 1,316). Names: 451 DN types in both, 23 FlyWire only (e.g. DNg01, DNp16, oviDNa_a),
  30 male-cns only (e.g. DNg01_a to _d, DNp16_a/_b, pIP1, pMP2): mostly splits of one type; 93.6% of FlyWire
  DN neurons sit in a name-matched type, and 93.9% of male-cns DNs have a `flywireType` that is a FlyWire
  DN type. Stürner et al. 2025's cross-dataset DN matching (docs/05 1.4) is not used yet.
- **Optic-lobe neuropils** (`map_neuropils`): LA, ME, AME, LO, LOP per side carry 27.8 M of 54.5 M
  proofread synapses. male-cns's `Optic-unspecified` has no FlyWire counterpart.
- **Left optic lobe coverage [verify in docs/05]**: the annotation table types both optic lobes (optic
  superclass 39,063 left, 38,478 right; 99.2% typed). Column assignments are a separate Matsliah et al.
  table that is not fetched, so column coverage per eye is still unverified.

## (2) The frozen interface on FlyWire

`data/derived/vpn_interface_flywire/33061fdbba8ab921/` (interface content SHA-256 `4b2110fe…`; the
directory hash covers the six input files' SHA-256 from data/manifests and the parameters). Same rule as
male-cns: every edge onto a VPN and every edge with `2 * count_ol > count`. **9,004,714 edges, 28,471,141
synapses** (frontend 6,397,403 edges, onto_vpn 1,865,386, core_ol 741,925); male-cns 12,623,674 and
50,305,314. A rebuild reproduced every table (write_outputs checked the stored content hashes). MLflow
experiment "WP1-ladder", run `8f65ec46b2364558a5a9a70a327d20fc` (run card, counts, mapping tables, audit
figures in `data/figures/N7_flywire/wp1-flywire-interface-20261009-1444/`); the two earlier runs of the same
build (`8f538fec…`, `8b0592c4…`) carry an audit figure whose axis still said male-cns.

VPN-input audit (same code): over the 114 audited types flyvis 34.6%, missing optic-lobe 32.0%, core
26.3%, unknown 7.2% (male-cns 39.6, 30.0, 27.3, 3.1); FlyWire's larger unknown share is input from
unproofread fragments. Flyvis share per H3 target, FlyWire (male-cns): LC4 0.59 (0.56), LPLC2 0.48 (0.54),
LPLC1 0.41 (0.47), LC16 0.26 (0.27), LC10a 0.17 (0.17). 212 missing optic-lobe types feed the audited types
(male-cns 218). The `flyvis_share_from_hex_neurons` column is 0: no column fields are read.

## (3) The ladder on FlyWire: source and pilot

Source (`load_flywire_source`, `946176827f54c50e…`): docs/05 signs; core = source class core (VPNs
included; brain only by construction), 49,957 neurons; **6,076,192 rewirable of 15,091,983 edges**.
N3c classes: **`ito_lee_hemilineage`** of the annotation table (putative_primary, primary, no_lineage
missing), else `np:<primary neuropil>|<super_class>` with FlyWire's `super_class` names: 357 classes on the
core, 66.9% of core neurons by hemilineage (male-cns 473 and 67.6%). The class table's SHA-256 is part of
the source hashes. Centrifugal neurons take their class like any core neuron (hemilineage, else
`np:<neuropil>|visual_centrifugal`). There is no FlyWire input map, so the source names the interface and classes instead.

Run `wp1-ladder-flywire-20261009-1442` (detached as ladder-flywire, `-c 8 -m 48G`, 782 s), MLflow
experiment "WP1-ladder", run `d27173525c214c3c885a02a887b738dc`; floor table
`data/derived/ladder_floor/d45aabd1b68e2f72/`; figures (light and dark)
`data/figures/WP1_ladder/wp1-ladder-flywire-20261009-1442/`. Identity, 3 seeds each of N5, N1, N3c under
ties_fixed; **every instance passes its validator**; instances under `data/derived/ladder/<rung>/<id>/`
(identity 8f18e513a6070ee3). Seed 0 was not regenerated against itself in this run.

| Rung | FlyWire, 3 seeds: changed share median (min to max) | male-cns, 19 seeds (bdb15ae76df1d48e) | Edges / synapses / VPN output edges changed, FlyWire (male-cns) | Change check |
|---|---|---|---|---|
| N5 | 2.928 (2.914 to 2.942) | 2.947 | 0.997 / 0.999 / 0.999 (0.997 / 0.999 / 0.999) | degree Pearson out 0.17, in 0.34 |
| N1 | 2.116 (2.116 to 2.121) | 1.893 | 0.987 / 0.994 / 0.992 (0.988 / 0.995 / 0.995) | passes (>= 0.95) |
| N3c | 0.948 (0.942 to 0.954) | 0.825 | 0.656 / 0.715 / 0.509 (0.677 / 0.742 / 0.507) | **fails** (0.656 < 0.90), as on male-cns |

All three rungs clear the 30% floor on FlyWire, as on male-cns; N3c (10.10 accepted swaps per swappable
edge, 97.5% of rewirable edges swappable, 83 passes) is the type-level candidate on both, with its own
change check failing on both. The FlyWire core is not male-cns's brain-only core: that comparator
(docs/05 1.4) is not built.

## (4) What the FlyWire gates still need

- docs/04 E1 item 6 and E4: gates (a) to (d) on the FlyWire model need a **FlyWire input map**: the
  Matsliah et al. column assignments (not fetched; docs/02 must list the source) with eyemap_T4 directions,
  the right eye mirrored only where no left-eye column exists, flyvis cells assigned per column, the
  added units (LPi, Li) on FlyWire, receptive-field bins, g_fe set on FlyWire. The front end on FlyWire's
  columns is not built here.
- DN matching across datasets (Stürner et al. 2025) for gates (c) and (d); DNp01 (2), MDN (4), DNa01 (2)
  and DNa02 (2) exist by name with the male-cns counts. The LPTC set on FlyWire for the (d) sub-check.
- The male-cns brain-only core as comparator, the regime check on FlyWire, and 99 instances each of N5,
  N1 and the type-level rung (docs/04 E2).
- "Fraction reproduced on v783 >= 0.85" is the Shiu-prediction task (sprint 8 task 4), not this one.

## Open decisions for the PI

1. The seven flyvis renames (from male-cns `flywireType`) and FlyWire "Am" as flyvis Am. Related
   finding on the male-cns side, not changed here: male-cns `Am1` maps to flyvis `Am`
   (`MALECNS_TO_FLYVIS_RENAMED`), but its `flywireType` is FlyWire's lobula-plate `Am1`, not the lamina
   amacrine.
2. VPN typing on FlyWire: the annotation table's `visual_projection` superclass (used) or a VPN list from
   Matsliah et al. directly; and whether the VPN set must be name-matched to male-cns (79.1% of neurons) or
   matched via `flywireType` (94.9%).
3. LC16 is not DN-projecting on FlyWire under the male-cns [design] rule: one rule for both datasets, or a
   type-level flag carried over from male-cns.
4. The source of FlyWire columns (Matsliah et al. table, its licence) for the FlyWire input map.
5. The annotation-table licence (open since sprint 2) now also covers the N7 mapping.
