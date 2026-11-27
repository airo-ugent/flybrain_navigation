# WP1 record: VPN interface and the first-week VPN-input audit

Status: recorded 2026-10-07, sprint 3 (docs/04 E1 item 2; docs/05 sections 1.4, 2.5 and 7; docs/06
principle 5 and section 2.1 `frontend/vpn_interface/`). Facts first, then the choices made, the
receptive-field bins that are not built, and the open items for the PI.

## Sources and outputs

| Item | Value |
|---|---|
| Annotations | `body-annotations-male-cns-v1.0-minconf-0.5.feather`, SHA-256 `2177e246…a9a3b2` (manifest `data/manifests/male-cns.yaml`) |
| Synapse table | `syn-partners-male-cns-v1.0-minconf-0.5.feather` (variant "all", 311,833,243 rows), SHA-256 `959d8ef4…87bc07`, hashed at build time |
| Neuropil counts | `data/derived/malecns_neuropil_counts/57b1a6a6983b20b2/` (`flybrain/connectome/neuropils.py`) |
| Interface and audit | `data/derived/vpn_interface/530f2d2f9c466055/` (`flybrain/frontend/vpn_interface/`) |
| Interface content hash | `70f168c918b82374a80d611d8a88ae97c772fb2badd4b81306539d37e492e017` (SHA-256 over the canonical column bytes of `interface_edges.parquet`) |
| Figures | `data/figures/WP1_vpn_audit/wp1-vpn-audit-20261007/` (light and dark, PNG and SVG) |
| MLflow | experiment "WP1-audit", run `4a0a1224d1ba415e85f8acd218c8c5bf` with run card, metrics, figures and tables (built from an uncommitted tree: `git_dirty` true) |

Each output directory carries a `manifest.yaml` with the source hashes, the parameters, row counts and
every file's SHA-256 (and, for the interface, each table's content hash). The directory name is a hash of
sources, parameters and schema, so the same inputs give the same directory. A rebuild into an existing
directory must reproduce every table exactly or it is refused; a second build from the same inputs did
reproduce them. Nothing here is derived from the GPL eye map.

## Per-neuropil counts

Every syn-partners row is one connection from a presynaptic to a postsynaptic body, with the ROI of the
postsynaptic site (`primary_post`, 146 ROIs including `<unspecified>`). Streamed in record batches
(three columns only), in 34 s under `polite_run -c 16 -m 64G`:

- `neuron_roi_counts.parquet`: for each of the 166,700 neurons (bodies with a superclass, the loader's set)
  and each ROI, outgoing (`pre`) and incoming (`post`) connections with partners of any kind
  (665,105 rows). Incoming connections from bodies outside the neuron set are counted: this is what the
  audit's "unknown" class is made of.
- `edge_roi_counts.parquet`: for each ordered neuron pair, `count` and `count_ol` (connections in LA, ME,
  AME, LO, LOP or Optic-unspecified, either side). 25,582,938 pairs, 124,177,617 connections; these equal
  the `connectome-weights-male-cns-v1.0-minconf-0.5.feather` table restricted to the neuron set, pair for
  pair (0 mismatches, checked once).

## VPN set and the DN-projecting subset

- **VPNs** are the neurons with superclass `visual_projection` or `visual_projection_tbc` (9,203), less
  the 477 TmY14 neurons: male-cns files TmY14 as a VPN, but it is a flyvis output type, so it stays in the
  front end and is not a LIF unit. Result: **8,726 VPN neurons in 346 types** (LC 45, LoVP 102, MeVP 62,
  LT 39, LPT 16, MeTu 13, OCG 9, LLPC 5, LPLC 4, HS and VS cells and others), with body id, type and side
  (`somaSide`) in `vpn_neurons.parquet`. `visual_centrifugal` neurons are not VPNs.
- The rule is by superclass only. **20 neurons with VPN-type names sit in superclass `cb_intrinsic`** and
  are therefore core neurons, not VPNs: LoVP81 (4), LoVP37, LoVP91, LoVP94, LoVP97, LoVP105, LPT60,
  LCNOp and LCNOpm (2 each). Open for the PI (item 10).
- **DN-projecting** [design]: a VPN type whose neurons make at least 100 synapses onto descending neurons
  (`descending_neuron`, `_tbc`) over edges of at least 5 synapses (the docs/01 threshold), and these are at
  least 1% of its output synapses (the denominator `out_syn` counts outputs onto annotated neurons only,
  the loader's set of `edge_roi_counts`, not outputs onto unannotated fragments). **141 types** pass (LoVP 30, MeVP 23, LC 18, LT 14, LPT 11, OCG 8 and
  others). Sensitivity: any DN edge of at least 5 synapses gives 236 types; at least 100 such synapses
  without the 1% share gives 154. LC16 passes at 1.02% (1,182 synapses) and LC10a does not (0.41%).
- **Audited types** (docs/04 E1 item 2): the 141 DN-projecting types, the H3 targets LPLC1, LC16, LPLC2,
  LC4 (all DN-projecting) and LC10a: 142 types.

## Interface edge set (frozen)

Every edge onto a VPN plus every edge with a strict majority of its synapses in optic-lobe neuropils
(`2 * count_ol > count`), built once from the original male-cns anatomy, no synapse threshold:
**12,623,674 edges, 50,305,314 synapses**.

Two interpretations of docs/05 made here (review, 2026-10-07), both open for the PI (items 8 and 9):

- **Which site counts.** An edge's optic-lobe share uses the ROI of the postsynaptic site only
  (`primary_post`, as neuPrint assigns connection ROIs); the presynaptic site is not consulted. docs/05
  2.5 says "most synapses in optic-lobe neuropils" without naming the site.
- **Ties.** The interface takes a strict majority, and docs/05 4.1 defines rewirable edges as "most
  synapses outside optic-lobe neuropils", also strict. An edge with exactly half its synapses in
  optic-lobe ROIs is in neither set: **1,394 such edges not onto a VPN (4,584 synapses); 160 of them with
  at least 5 synapses (1,674 synapses)**, measured on `57b1a6a6983b20b2`. The test fixture encodes the
  tie as "not a majority" on purpose. The interface hash is not changed until the PI rules.

| Part | Edges | Synapses |
|---|---|---|
| onto a VPN | 2,571,938 | 9,743,728 |
| inside the front end (both ends optic-lobe neurons) | 9,050,683 | 37,323,848 |
| core edges with most synapses in optic-lobe neuropils | 1,001,053 | 3,237,738 |

Edges onto VPNs by presynaptic class: flyvis types 908,403, missing optic-lobe types 879,886, other VPNs
541,429, central neurons 242,220. Synapses per class are in the audit below.

## Audit (docs/04 E1 item 2)

Input synapses of each VPN type, split into flyvis types (the 65 of the pinned member, with the male-cns
names R1-R6, R7p/y/d, R8p/y/d, Am1, CT1, TmY9a/b mapped onto them; Mi3, Mi11, Mi12 and Tm28 have no
male-cns type of that name), missing optic-lobe types (other `ol_intrinsic` and `ol_sensory` neurons),
core (central neurons and other VPNs) and unknown (bodies outside the neuron set).

**Audited types together (142 types, 5,302,675 input synapses): flyvis 39.6%, missing optic-lobe 30.0%
(LPi 3.4%, Li 6.6%, other 20.0%), core 27.3% (other VPNs 15.6%), unknown 3.1%.**

| Type | Neurons | flyvis | LPi | Li | other missing | core (of which VPN) | unknown |
|---|---|---|---|---|---|---|---|
| LC4 | 126 | 55.6% | 0.05% | 10.4% | 11.4% | 19.5% (10.8%) | 2.9% |
| LPLC2 | 185 | 53.6% | 4.4% | 2.6% | 16.2% | 20.0% (14.7%) | 3.3% |
| LPLC1 | 134 | 46.6% | 2.1% | 10.6% | 23.6% | 14.1% (7.6%) | 3.0% |
| LC16 | 182 | 26.6% | 0.00% | 9.5% | 30.2% | 30.0% (20.1%) | 3.7% |
| LC10a | 275 | 16.6% | 0.05% | 10.6% | 16.0% | 54.2% (34.5%) | 2.6% |

Two docs/05 section 2.5 [verify] items are answered: LPi neurons synapse onto LPLC2 (4.4% of its input)
and LPLC1 (2.1%); Li neurons feed LC4 (10.4%), LC16 (9.5%) and LC10a (10.6%), Li22 among them (rank 21).

**Coverage.** 114 of the 142 audited types (297 of all 346 VPN types) take under 50% of their input
synapses from flyvis types; with LPi and Li added, 103 of 142. Counting only the front-end side
(flyvis plus missing optic-lobe input), flyvis covers under 50% for 95 audited types, and flyvis with LPi
and Li for 62.

**Missing optic-lobe types onto the audited VPNs**: 218 types; full ranking in
`audit_missing_types.parquet` (and `missing_ol_types` figure). By family: Li 6.6% of audited input (32
types), Tm 6.1% (18), LPi 3.4% (16), TmY 3.0% (7), MeLo 2.6% (15), Y 2.6% (6), Cm 1.5% (41), Tlp 1.4%
(4), Dm 1.1% (23), LOLP 0.5%, LC14 0.5%, Pm 0.2%. The top 15 types:

| Rank | Type | Share of audited input | Audited targets reached |
|---|---|---|---|
| 1 | Tm6 | 1.36% | 62 |
| 2 | Y3 | 1.18% | 116 |
| 3 | TmY21 | 1.04% | 100 |
| 4 | Tm37 | 1.02% | 102 |
| 5 | TmY17 | 0.86% | 122 |
| 6 | Dm2 | 0.82% | 30 |
| 7 | MeLo8 | 0.75% | 75 |
| 8 | LPi34 | 0.68% | 32 |
| 9 | Tm24 | 0.56% | 53 |
| 10 | Li21 | 0.55% | 74 |
| 11 | Li14 | 0.54% | 78 |
| 12 | Li39 | 0.53% | 76 |
| 13 | LOLP1 | 0.53% | 96 |
| 14 | LPi21 | 0.52% | 30 |
| 15 | Tm12 | 0.52% | 74 |

The LPi units of docs/06 (`ol_units/`) are the 16 LPi types that reach audited VPNs (LPi34, LPi21, LPi43,
LPi2c, LPi2e, LPi12, LPi4b, LPi3a, LPi2d, LPi2b, LPi3b, LPi3412, LPi14, LPi3c, LPi4a, LPi_unclear); the
Li units are the 32 Li types (Li21, Li14, Li39, Li22, Li26, Li15 lead).

Observations: the OCG types (8 of the DN-projecting set) are ocellar and take no compound-eye input
(flyvis 0%, up to 48% unknown); docs/05 2.4 does not model the ocelli. Columnar types without flyvis
counterparts (Tm6, Tm37, TmY21, TmY17, Y3, MeLo8) together outweigh LPi and Li.

## Receptive-field bins: not built (stub)

docs/05 2.5 asks for each VPN neuron's synapse-weighted mean direction of its interface synapses from
columnar front-end neurons, binned 6 azimuth x 3 elevation per eye. `flybrain/frontend/vpn_interface/rf_bins.py`
holds `receptive_field_bins()`, which raises `ReceptiveFieldBinsNotBuilt`. What is needed:

1. **A column per presynaptic synapse.** male-cns v1.0 annotates a column (`assignedOlHex1`,
   `assignedOlHex2`; this answers the docs/05 [verify: male-cns column fields]) on 23,720 neurons only:
   L1, L2, L5, Mi1, Mi4, Mi9, T1, Tm1, Tm2, Tm9, Tm20 and C3 nearly completely, L3, C2 and Tm4 about
   half, and no T4, T5, T2, T3, Tm3, Tm5, TmY or Mi2 neuron. Only 7.7% of the audited types' flyvis input
   synapses come from hex-annotated neurons (LPLC2 9%, LC4 21%, LC16 65%). The rest needs synapse
   positions mapped to columns: the presynaptic coordinates are in the syn-partners table already on disk
   (`x_pre`, `y_pre`, `z_pre`), or the syn-points table (not fetched, docs/06 4.1); plus a column volume or
   the column positions of the hex-annotated neurons in ME, LO and LOP to assign each synapse to the
   nearest column.
2. **A direction per column.** The male-cns hex coordinates mapped onto the eye map of Zhao et al.
   (`reiserlab/eyemap_T4`, GPL-3.0) at run time, as docs/05 2.2 describes; this belongs with the eye
   sampler's column mapping (sprint 3 task 2) and is never committed.
3. **Steps** once 1 and 2 exist: per interface synapse from a flyvis-type neuron, the column of the
   synapse; per VPN neuron, the eye supplying most such synapses and the synapse-weighted mean unit vector
   of their column directions; bins from that direction's azimuth and elevation per eye (bin edges to fix
   within the covered field of docs/05 2.6) [design].

## Open decisions for the PI

1. **DN-projecting rule.** 100 synapses on edges of at least 5 and at least 1% of output [design] gives 141
   types; LC16 sits at the 1% edge. Confirm, or set another rule (236 types with any strong DN edge).
2. **Added units beyond LPi and Li.** LPi and Li bring 10.0% of the audited input; other missing types
   bring 20.0% (Tm 6.1%, TmY 3.0%, MeLo 2.6%, Y 2.6%, Tlp 1.4%). docs/05 says "at least LPi and Li";
   decide whether Tm6, Tm37, TmY21, TmY17, Y3, MeLo8 and the like (columnar, many neurons) also become
   graded units, and by what cut (for example the types above 0.5% of audited input).
3. **TmY14** is a male-cns VPN and a flyvis type; kept in the front end (not a VPN, its edges onto VPNs are
   flyvis input). Confirm.
4. **OCG types** in the DN-projecting set take no compound-eye input; keep them as VPNs (they are LIF units
   driven by central input only) or drop them from the audited set.
5. **Interface without a synapse threshold.** Edges of any count are in the interface; if docs/01's
   5-synapse threshold is applied to the core, decide whether it applies here too (the interface hash would
   change, so before any null).
6. **Weights variant.** Built from syn-partners "all" (equal to connectome-weights "all"); significant-only
   or traced-only would give another frozen interface.
7. **Receptive-field bins**: approve using the presynaptic coordinates in the syn-partners table (on disk)
   with a nearest-column assignment, rather than fetching syn-points.
8. **Tie rule for optic-lobe-majority edges** (1,394 non-VPN edges, 4,584 synapses, in neither the
   interface nor the rewirable set): either `>=` in the interface (`2 * count_ol >= count`), or define
   rewirable as "core edge not in the interface" so the two sets partition the core edges. To fix before
   the ladder is built; the interface hash changes once if the first is chosen, so before any null.
9. **Site of the optic-lobe share**: postsynaptic site only (now), or a pre-or-post rule.
10. **The 20 `cb_intrinsic` neurons with VPN-type names** (LoVP37, LoVP81, LoVP91, LoVP94, LoVP97,
    LoVP105, LPT60, LCNOp, LCNOpm): keep the superclass rule (they stay core) or add them by type (the VPN
    set, the interface and its hash change).

## Reproduce

```bash
export PATH=$HOME/.local/bin:$PATH
scripts/polite_run.sh -c 16 -m 64G -t neuropil_counts -- \
    uv run --frozen python -I -m flybrain.connectome.neuropils --variant all
scripts/polite_run.sh -c 8 -m 32G -- uv run --frozen python -I -m flybrain.frontend.vpn_interface.run
```
