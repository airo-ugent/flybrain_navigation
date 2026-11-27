# WP3 record: the frozen input map in two hashed parts, and the front-end chain

Status: recorded 2026-10-07 (sprint 3, task 4). docs/05 sections 1.4, 2.5 and 6.1; docs/06 principle 5,
section 2.2 (storage) and section 5 (invariance tests). Code: `flybrain/interfaces/input_map.py`; tests:
`tests/invariance/test_input_map.py`. Run: `input-map-20261007T140130`, MLflow experiment
paperA-WP3-input-map, run 5f8e44957bd6474a97c888f52b4934ae (run card, hashes as tags, report JSON,
figures). Figures (light and dark): data/figures/input_map/input-map-20261007T140130/chain.png.

## What exists

| Function | Does |
|---|---|
| `build(anatomy_inputs, calibration_inputs, params, lost_cameras)` | assembles every component in memory; no file written |
| `split(m)` | partitions the components by the fixed registry `COMPONENT_PARTS` into the anatomy and calibration parts; an unregistered name or a component in the wrong part is refused |
| `freeze(m)` | writes both parts to `data/derived/input_map/<id>/` (`anatomy/`, `calibration/`, `input_map.yaml`), files read-only, written to a partial directory and renamed; an existing id is loaded and checked, never rewritten |
| `load(path, expect_anatomy, expect_calibration, check_sources)` | recomputes every file SHA-256, every component hash and both part hashes; any mismatch, or a hash other than the expected one, raises `InputMapMismatch` (a mismatching run does not start) |
| `build_from_data()` | the real inputs: male-cns v1.0 neurons and signs, the frozen VPN interface 530f2d2f9c466055, the eye-map directions, the flyvis pin, the seed calibration |
| `VpnCurrentOperator`, `FrontEndChain` | front-end activity to I_k / g_fe; four images to sampler to flyvis to currents, per frame (`step`) or per sequence (`run`) |
| `python -I -m flybrain.interfaces.input_map` | build, freeze, reload with checks, run the chain on a synthetic panorama, time it, figures, MLflow |

Hashing: a table hashes by content (column names, dtypes and values in a fixed byte layout, the
`vpn_interface.build.content_hash` used for the interface), arrays by name, dtype, shape and
little-endian bytes, W by `SamplerMatrix.sha256()`. A component hashes as the canonical JSON of (name,
part, kind, record, content hash), a part as the canonical JSON of its schema and component hashes. The
directory id is the first 16 hex digits of SHA-256 over both part hashes. Build times and paths are not
hashed. String columns are normalised to object with None for missing before hashing (pandas' string
dtype would otherwise read missing values back as NaN and hash them differently).

## The frozen map (id 68d9cf1e77830221, 19 MB)

| Hash | SHA-256 |
|---|---|
| **anatomy** | `33fd758b455a82537d70ed532139bed61012f574af1a730ebf965f440641f6d0` |
| **calibration** | `c1d0ea745698e99d0c9709e8953d790bdd397d5b7f289ef375b8995536bb3bc2` |
| VPN interface component | `2bbc6401c9200b0a51204cb5c87084a95980edd7dff3cd113a5f233a9682300c` |
| column-to-VPN map | `3989a9a8c8f38f4fab340b0bf8d0a01b088db0f8a30c4aa80d840d980cf1bd1e` |
| DN pool | `2b32d7849f7700b3db4d0a30c87eeff01d08422233b1c612089051425baf6414` |
| receptive-field bins (placeholder) | `f170a1d6fcb6aa1f918b85198de395ff091fbb7803d072b46eb8c727e7783788` |
| W, intact | `f9cd701dc5219a8e93d6b4db8c193c6800d248ba3ad6f829d9a7018e35d8c2c6` |

A second build from the same inputs reproduced both hashes ("already frozen with the same hashes").
Rewording one calibration source string changed the calibration hash and left the anatomy hash as it
was (the earlier map 0a6c1aff0b020371 was deleted; its MLflow run 5b7fcca1... is tagged superseded).

The anatomy hash depends on the GPL eye map only through the directions; the hash itself is not
eye-map content and may be committed (docs/06 section 2.2: "hash committed"). The directions, the W built
from them and everything under `data/derived/input_map/` stay uncommitted and are regenerated.

### Anatomy part

| Component | Kind | Content |
|---|---|---|
| `anatomy_sources` | record | SHA-256 of the male-cns annotation and transmitter files, neuropil-counts and VPN-interface hashes, eye-map commit and directions hash, flyvis ensemble hash |
| `flyvis_member` | record | flyvis 1.2.0, commit, ensemble, member flow/0000/000, checkpoint and meta SHA-256, native step 20 ms, 721 columns, copies R and L |
| `column_directions` | arrays | (2, 721, 3) directions and validity, eyemap_T4@99d2a43123db (673 valid per eye) |
| `sampling_kernel` | record | FWHM 5 deg, 3 sigma, 88 deg cut, 5 deg feather, half coverage, grey 0.5, eye_sampler/2 |
| `vpn_interface` | record | directory 530f2d2f9c466055, interface content hash 70f168c9..., content hashes of its six tables, parameters, counts |
| `vpn_neurons` | table | 8,726 VPN neurons (id, type, side) |
| `column_to_vpn` | table | 908,454 rows: (VPN k, male-cns neuron n of a flyvis type, c_nk, sgn_n, eye, male-cns type, flyvis type, weight, column) |
| `added_unit_neurons` | table | 2,316 LPi and Li neurons (48 types) presynaptic to VPNs, with synapses onto VPNs |
| `dn_pool` | table | 1,316 DNs (id, type, superclass, side) |
| `release_nonlinearity` | record | f = ReLU (the member's `network.dynamics.activation`) |
| 11 placeholders | placeholder | listed below |

### Calibration part

| Component | Kind | Content |
|---|---|---|
| `calibration_sources` | record | seed intrinsics, base poses, the commit of the robot model they came from, sampler version (kept verbatim in `input_map.REGISTERED_CALIBRATION_SOURCES`) |
| `cameras` | record | per camera: 240 x 150 intrinsics, rotation, front face; `eye_origin` |
| `body_masks` | arrays | all-visible placeholder (0 masked pixels), status says so |
| `sampler_W` | W | intact: 661 of 721 columns covered per eye |
| `sampler_W_lost_C01` .. `C04` | W | one per lost camera (docs/05 2.8): covered (R, L) = (647, 647), (661, 661), (661, 608), (608, 661) |

## The column-to-VPN map and the currents (docs/05 2.5)

I_k / g_fe = sum over rows of sgn_n c_nk w f(V), with f = ReLU of the flyvis voltage. Rows come from
every interface edge onto a VPN whose presynaptic neuron has a flyvis type (908,403 edges, 3,750,670
synapses, 55 flyvis types; 8,676 of 8,726 VPNs get front-end input).

- **Eye.** The presynaptic neuron's side (901,171 edges); without one, the VPN's side (7,232); 0 edges
  dropped.
- **Several flyvis types per male-cns type.** R1-R6 spreads over R1..R6 and CT1 over CT1(Lo1) and
  CT1(M10), each with weight 1 / (number of types); 51 extra rows.
- **Signs.** The male-cns rule of docs/01 (`consensusNt`, else `celltypePredictedNt` where GABA or
  glutamate), as for the core (docs/05 2.5). Shiu's signs, decided by the PI for the E1 replication,
  apply to FlyWire v783 only and do not enter this map.
- **Column.** `column = -1` (pooled) on every row: the placeholder below. The `column_to_vpn` record
  itself does not say so (only the separate `column_assignment` placeholder does), so
  `VpnCurrentOperator.from_map` emits a `PooledColumnWarning` when every row is pooled (review fix,
  2026-10-07; code only, no hash changed). Marking the record (`"column": "placeholder"`) would change the
  anatomy hash once; see Open for the PI.
- **What the chain does not drive yet.** Of 9,743,728 synapses onto VPNs: 3,750,670 from flyvis types
  (driven), 928,713 from LPi and Li (added units, placeholder, contribute 0), 2,362,642 from other
  missing optic-lobe types (not simulated, docs/05 2.5), 1,125,193 from central neurons and 1,576,510
  from other VPNs (both core-side, LIF, outside the front end).

**Sign disagreements between male-cns and flyvis** among neurons that synapse onto VPNs (flyvis sign:
synapse-weighted sign of the type's outgoing flyvis edges):

| flyvis type | male-cns neurons | male-cns sign | flyvis sign |
|---|---|---|---|
| R7 | 1,147 | + (histamine counted excitatory, docs/01) | - |
| R8 | 741 | + (histamine) | - (mixed in flyvis) |
| Mi10 | 444 | + | - |
| TmY14 | 380 | + | - |
| Am | 2 | - | + (mixed in flyvis) |

flyvis also gives Am, C2, C3 and R8 mixed signs across target types. R7 and R8 follow from the open
histamine decision (sprint 1).

## Placeholders (each a hashed component; filling one changes the anatomy hash)

| Name | Stand-in now | Needs |
|---|---|---|
| `receptive_field_bins` | none: `receptive_field_bins()` raises, N3s cannot run | per-synapse columns and the column-direction map (docs/decisions/wp1-vpn-input-audit.md) |
| `added_unit_parameters` | the LPi and Li units output 0 (928,713 synapses onto VPNs, 9.5%, undriven) | ol_units: time constants, rest, input edges, scale; gate (b) |
| `column_assignment` | each n is the mean of f(V) over its flyvis type's columns in its eye: no retinotopy | male-cns hex columns mapped to eye-map directions, nearest flyvis column; per-synapse columns for T4, T5, Tm3, TmY |
| `g_fe` | 1; the chain reports I_k / g_fe | D1 |
| `encoder_targets`, `x3_x4_targets`, `ro_bio_types`, `core_neuron_classes`, `lesion_exclusion_set`, `task_subgraph`, `timing_constants` | none (the chain runs at the 20 ms native step, s unset) | the WPs named in each record |

## End-to-end chain on CPU

Synthetic band-limited panorama (seed 7, mean 0.5, contrast 0.15, 4 deg smoothing), turning about z at
1 deg per frame (50 deg/s at the 20 ms step), rendered through the fisheye model (supersample 2; rendering
is not timed), 50 frames, one flyvis member for both eyes as a batch of 2, 8 CPU threads (polite_run -c 8).

| Stage, median per frame | ms |
|---|---|
| sampler (4 images to 1,442 columns) | 0.26 |
| flyvis step (state carried over) | 5.87 |
| currents (908 k-row map, 8,726 VPNs) | 0.88 |
| whole loop / frames | 7.45 |
| one flyvis call for the 50-frame sequence, per frame | 7.79 |

The per-frame and the whole-sequence paths give identical currents (maximum relative difference 0.0).
At 7.5 ms per 20 ms model step the front end runs about 2.7 times faster than model time on 8 cores,
before the core, the luminance stage and the added units. Median |I_k / g_fe| is 57 synapse-weighted
activity units; with pooled columns the type means barely move under rotation (figure, bottom left).

## Interpretations made here

1. **Where the calibration part lives.** docs/06 section 2.2 puts the calibration part in
   `private/robot/`. Nothing under `private/` may be edited this sprint, so both parts are frozen under
   `data/derived/input_map/<id>/` (gitignored); the split and the separate hash are in place and moving the
   `calibration/` directory is a file move.
2. **Kernel and directions are anatomy, W is calibration.** W is built from the directions and the
   kernel, so a change there moves both hashes; a calibration change (intrinsics, poses, masks,
   the record) moves only the calibration hash (tested).
3. **DN pool.** Superclasses `descending_neuron` (1,314) and `descending_neuron_tbc` (2), as the VPN
   interface's DN-projecting rule; `sensory_descending` (12) and `efferent_descending` (4) excluded.
   Sides: `rootSide` is empty for every DN in male-cns v1.0, so `somaSide` is used: L 656, R 648, M 10,
   none 2.
4. **Added-unit list.** The LPi and Li families of the VPN audit, every neuron with a synapse onto a VPN
   (one unit per neuron, docs/05 2.5); their own inputs are not listed yet.
5. **f.** ReLU of the flyvis voltage, as flyvis applies it to presynaptic voltage; the current enters
   the core's 5 ms synaptic filter on the core side (not part of this module).
6. **The calibration record is part of the calibration hash.** It is kept verbatim in the code, so a
   rebuild on any machine reproduces map 68d9cf1e77830221.

## Open for the PI

- **Calibration part location**: `private/robot/` per docs/06 (needs permission to write under
  `private/`) or `data/derived/input_map/` as now.
- **DN pool membership**: include the 2 `descending_neuron_tbc` neurons (now included) and the 10
  midline DNs; whether `sensory_descending` belongs.
- **Sign disagreements**: R7 and R8 follow the histamine decision; Mi10 and TmY14 (male-cns
  acetylcholine, flyvis inhibitory) need a ruling for docs/05 2.5's "disagreements are listed".
- **Placeholder flag in the `column_to_vpn` record**: add a status entry to the hashed record (anatomy
  hash and directory id change once, so before any null) or keep the run-time warning only (now).
- **CT1 and R1-R6 split**: equal weights over the flyvis types (now) or CT1(Lo1) only for lobula VPNs.

## Handoff

- Load the map: `m = load(Path("data/derived/input_map/68d9cf1e77830221"), expect_anatomy=...,
  expect_calibration=...)`; `m.hashes()` gives the run-card hashes; `m.sampler()` and `m.sampler("C01")`
  the W variants; `m.table("column_to_vpn")`, `m.table("dn_pool")`, `m.placeholders()`.
- Chain: `FrontEndChain(m, FlyvisFrontEnd.load())`, then `reset()` and `step(images)` per frame or
  `run(images)` per sequence; currents are ordered as `chain.op.vpn_ids`.
- Filling a placeholder: replace the `placeholder(...)` component by a real one with the same name (the
  registry fixes its part), rebuild and freeze; the anatomy hash and directory id change.
- Rerun: `scripts/polite_run.sh -c 8 -m 32G -- uv run --frozen python -I -m flybrain.interfaces.input_map`
  (about 25 s; `--freeze-only` about 12 s).
