# WP3 record: the remaining ladder rungs (N4, N4s, N3c, N3t, N9 in both forms, N2), N6 and N8

Status: recorded 2026-10-07, sprint 5 (docs/04 E2; docs/01 sections 5.8 and 5.10; docs/06 section 2.1
`ladder/`, section 5). Builds on docs/decisions/wp1-ladder-pilot.md (read that first). Code:
`flybrain/ladder/` (`rewire`, `validate`, `source`, `floor`, `instance`, new `lesion` and `n6`); tests:
`tests/unit/test_ladder_units.py`, `tests/invariance/test_ladder.py` (86 tests pass with the regime-check
and invariance suites). Run `wp3-ladder-rungs-20261007-1917`, MLflow experiment "WP1-ladder", run
`89b795a9b07d4528aa4acf1d958716f3` (run card, metrics, floor table, figures; uncommitted tree on 2942e60).
Floor table `data/derived/ladder_floor/b4fde512b2193a38/` (also holds the N8 and N6 results). Figures
(light and dark): `data/figures/WP1_ladder/wp3-ladder-rungs-20261007-1917/`; their titles are clipped at
the right edge (redrawn wrapped from the saved table and instances on 2026-10-08 and logged again).

## Generator version: ladder/0.3 kept (N9: ladder/0.4 since 2026-10-08)

No existing rung's output changed. The run regenerated seed 0 of N5, N1 and N3s under ties_fixed against
their frozen ladder/0.3 instances, and each reproduced its edge table bit for bit (log lines "N5/N1/N3s
seed 0 regenerated bit-identically"). The block code was generalised (`pair_blocks`) so that N3t and the
N3s fallback produce the same block numbering as the 0.3 `n3s_blocks`; the instance id therefore stays
(source hash, ladder/0.3, rung, seed) for every rung, old and new. Seed 0 of every new rung was also
regenerated and reproduced bit for bit.

After review (2026-10-08) N9 alone moved to **ladder/0.4** (`rewire.RUNG_VERSIONS`): it is now rescaled
per neuron and sign. Its ids are new; the ladder/0.3 N9 instances and the floor table b4fde512b2193a38
stay on disk unchanged. Every other rung keeps ladder/0.3 and its ids (the identity regenerated into
`abdbef8fd7035e0b` again); a floor table names the per-rung versions under `rung_versions` only when one
differs, so earlier floor ids stay reproducible.

## Rungs

All rungs act on the 12,948,558 rewirable edges of the ties_fixed source (`3d0ea09d…`), as in WP1;
counts travel with edges and in-strength per sign is restored, except where stated.

| Rung | Swap blocks or construction | Kept exactly (validator) |
|---|---|---|
| N4 | N1 swaps within (pre sign; d_in and d_dn of the presynaptic and of the postsynaptic neuron) | degrees per sign, (pre, count) pairs, edges and counts per block, every neuron's d_in and d_dn |
| N4s | N4 with both sides fixed | as N4, per (sign, distance class, side) block |
| N3c | (pre class, pre side, sign, post class, post side) | degrees, (pre, count), edges and counts per block |
| N3t | (pre type, pre side, sign, post type, post side): the WP1 block rule, named | as N3c |
| N3s | N3t plus the VPN's receptive-field bin on VPN output edges; **falls back to N3t** while the bins are a placeholder (`generation.receptive_field_bins: false` and a `placeholder` note in every N3s report) | as N3t |
| N9 | per (type, side, sign, type, side) block the source's edge count as distinct uniform pairs, each carrying the block-mean count; column offset **pooled** (column windows are placeholders); rescaled per neuron and sign since ladder/0.4 | edges per block, block totals of counts, every count = its block mean; in-strength per sign wherever defined (below) |
| N9c | compressed N9: one unit per group, the block total over |pre group| x |post group| per neuron pair (stored factored: `groups.parquet` + block table) | groups, blocks, block totals |
| N2 | counts permuted over the source's edge set within the presynaptic sign | the edge set, counts per sign, in-strength per sign |

- **Distances (N4, N4s).** d_in: shortest path from the VPN set; d_dn: to the DN pool; unweighted, over
  every edge with both ends in the core (fixed and rewirable), -1 when unreachable. A swap within the
  class keeps every neuron's multiset of predecessor d_in and successor d_dn, so the shortest-path
  equations, and with them every distance, are unchanged: no shortcut can appear, and the validator
  recomputes both distances on each instance and requires equality for all 166,700 neurons. Core
  distribution: d_in 0/1/2/3/4/unreachable = 8,726 / 18,722 / 38,014 / 4,939 / 35 / 286; d_dn 0/1/2/3/4/
  unreachable = 1,316 / 43,818 / 25,246 / 37 / 2 / 303. Hence only 250 N4 classes (1,490 for N4s) and
  99.996% (N4s 99.987%) of edges are swappable: N4 is close to N1 on this graph.
- **Side relation as fixed sides (N3c, N3t, N4s).** As in WP1: a swap that keeps the ipsi or contra
  relation of both new edges needs the two presynaptic and the two postsynaptic neurons each on one
  side, so for L/R neurons fixed sides give exactly the side-relation swaps; a missing or midline side is
  its own label (stricter).
- **N3c class** (annotation columns only, no connectivity-based type): the hemilineage from `itoleeHl`
  (brain), else `trumanHl` (nerve cord) of the male-cns annotation table, with `putative_primary`,
  `primary`, `no_lineage` and `TBD` counted as missing; else `np:<primary neuropil>|<superclass>`, the
  primary neuropil being the named ROI with most of the neuron's synapses (pre + post) in the neuropil
  counts 57b1a6a6983b20b2, side suffix dropped, `*unspecified` ROIs skipped. Core: **473 classes**, 67.6%
  of core neurons by hemilineage; 249,938 blocks, 97.6% of rewirable edges swappable. The class table is
  not part of the source hash (adding it would have changed every instance id); its SHA-256
  (`classes_sha256`, b9df3333…) is in each N3c `validation.yaml` under `generation`, and that file's
  SHA-256 is in the manifest. The pilot's N3c manifests themselves do not carry the key (corrected
  2026-10-08); manifests written since carry the generation record (class-table hash, placeholder notes,
  swap statistics) under `generation`. The frozen N3c directories are not rewritten.
- **N9.** 6,368,780 blocks (the N3t blocks), 49,787 presynaptic and 24,894 postsynaptic groups. Blocks
  with at most 4x as many pairs as edges are enumerated and sampled without replacement, the rest by
  rejection. Pairs that are self-loops or hold a fixed edge are never drawn; 44 blocks (93 edges, mostly
  autapses of single-neuron types) have fewer free pairs than edges and keep their source edges
  (reported). In this pilot (ladder/0.3) N9 was **not rescaled per neuron**: block totals were kept, so
  each group's in-strength per sign was, but not each neuron's, and the validator skipped the check
  silently. That waived the docs/01 5.8 and docs/06 section 5 "all rungs" invariant without need: like
  every other rung, the sampled pairs can carry the block-mean count and restore in-strength through the
  weight factor. **Since 2026-10-08 N9 is rescaled (ladder/0.4, N9 only; see "N9 rescaled" below).**
  N9c stays unrescaled: its units are groups, and its validator report names the skipped check.
- **N9c** is the expectation of N9 over its sampling: 73.8 M dense pairs, self pairs included (a unit's
  recurrent block). Its floor share is computed with the core matrix kept factored (fixed edges +
  pre-groups x block means x post-groups), never expanded; a unit test checks it against the dense
  expansion.
- **N6** (`n6.projection(n_in, n_dn, seed)`): Gaussian entries, variance 1/n_in [design], rows in the
  input map's VPN order (4 x for the four-kernel variant), columns in DN-pool order. For 8,726 VPNs x
  1,316 DNs, seed 0: SHA-256 of the float64 matrix `4e8d9c5a0d107fa0…`. Matrix and definition only.
- **N8** (`lesion.vpn_types`, `lesion.sample`): see below.

## Pilot (ties_fixed, 3 seeds; N9c is deterministic, 1)

Changed share as in WP1 (L1 of the 8,726 x 1,316 effective-weight matrix against the identity's, over
its total), median (min to max); the identity was regenerated in this run (`abdbef8fd7035e0b`, as in
the WP1 pilot) and scored 0.

| Rung | Changed share | Edges changed | Synapses changed | VPN output edges changed | Change check | Floor |
|---|---|---|---|---|---|---|
| N4 | 1.593 (1.588 to 1.598) | 0.965 | 0.985 | 0.961 | passes (>= 0.95) | clears |
| N4s | 1.544 (1.543 to 1.551) | 0.942 | 0.972 | 0.928 | **fails** (0.942 < 0.95) | clears |
| N3c | 0.823 (0.822 to 0.829) | 0.677 | 0.742 | 0.507 | **fails** (0.677 < 0.90) | clears |
| N2 | 0.902 (0.898 to 0.904) | 0 (by design) | 0.662 | 0 | input-strength Pearson 0.75 (before rescaling) | clears |
| N9, ladder/0.3 (block means, not rescaled) | 0.478 (0.478 to 0.479) | 0.442 | 0.371 | 0.435 | floor only | clears |
| N9c | 0.434 | (dense) | (dense) | (dense) | floor only | clears |
| N9, ladder/0.4 (rescaled; run of 2026-10-08) | 0.479 (0.478 to 0.480) | 0.442 | 0.371 | 0.435 | floor only | clears |
| N3t (run of 2026-10-08) | 0.025 (0.025 to 0.025) | 0.101 | 0.074 | 0.078 | **fails** (0.106 of edges between multi-neuron types < 0.90) | too close to the connectome to test |
| N3s = N3t (WP1, ladder/0.3) | 0.025 | 0.101 | 0.074 | 0.079 | fails | too close to the connectome to test |

Every instance passes its validator. Swap budget: N3c 10.11 accepted swaps per swappable edge (81
passes), N4 10.09 (45), N4s 10.15 (48), all settled. Despite 97.6% swappable edges, N3c keeps about 32%
of its edges: many class blocks are small or nearly complete, so their swaps cycle among few pairs.
N4s misses the N1 change threshold by 0.8 points for the same reason at a smaller scale.

**Type-level candidate (docs/04 E2: the finest of N3s, N3t and N3c that clears 30%).** N3s fails
(0.025, WP1); N3t, measured on 2026-10-08 (3 seeds, its own instances), fails equally (0.025, change
check 0.106); **N3c clears (0.823)**. The pilot names **N3c** as H1's type-level rung. Its own change check (>= 90% of edges differ)
fails at 67.7%; docs/04 does not say whether the change check gates the slot.

**N9 reading.** Both forms clear the floor (N9 0.478, N9c 0.434): rebuilding the type-level circuit from
block probabilities and block means moves 43 to 48% of the effective VPN-to-DN weight. N9 is therefore
**not** a lossless compression of the connectome at the effective-weight level, and the docs/04 rule
"below the floor an N9 equivalence reads as lossless compression" does not apply; an N9 or N9c
equivalence would be a result above the floor. What it then licenses (type-level sufficiency or not) is
for the PI.

**Cost.** Whole run 51 min (3,078 s) under polite_run -c 8 -m 48G: per instance (generate, validate,
write, floor) N3c 240 to 248 s, N4 180 to 187 s, N4s 179 to 190 s, N2 29 to 32 s, N9 41 to 53 s, N9c
12 s, identity 32 s; regenerations N1 169 s, N3s 283 s. N4 is not slow (its distance classes are coarse;
the two BFS passes take 0.6 s), so the 2-hour stop did not arise. Storage: N3c, N4, N4s, N2 about
120 MB per instance, N9 57 MB, N9c 28 MB; 1.67 GB for this pilot.

## N9 rescaled and N3t measured (2026-10-08, after review)

Run `wp3-ladder-n9-n3t-20261008-0935`, MLflow experiment "WP1-ladder", run
`f52a1708f6dc417a8b56a9e59936d794`; floor table `data/derived/ladder_floor/833c79017acc7a95/`; figures
`data/figures/WP1_ladder/wp3-ladder-n9-n3t-20261008-0935/`. 23 min under polite_run -c 8 -m 48G
(identity 27 s, N9 37 to 49 s, N3t 306 to 309 s per instance; seed 0 of N9 and N3t regenerated bit for
bit). Instances: N9 (ladder/0.4) `ba761f83435b7293`, `658a11ae76eda325`, `9e7854418c162c1b`; N3t
`98ddcef945140b32`, `7087f9bdcd15ffaa`, `fda89cab820942ce`.

- **N9 rescaled.** Every validator check passes, including in-strength per sign for every (neuron, sign)
  that has both source and sampled input. Where the sampling leaves it undefined (seeds 0 / 1 / 2):
  neurons without sampled input of a sign they had, excitatory 19 / 17 / 17 and inhibitory 12 / 12 / 7
  (3.4e-6 / 1.8e-6 / 2.2e-6 of the source's input); neurons with sampled input of a sign they had none
  of, excitatory 147 / 146 / 147 and inhibitory 217 / 216 / 216, kept at the block mean (7.3e-5 to
  7.5e-5 of the input). Weight factors 0.002 to 44. Reported per instance under `in_strength_undefined`.
- **The floor share hardly moves** (0.479 against 0.478 block-mean): the effective weight normalises each
  edge by the postsynaptic neuron's total input, so per-neuron rescaling changes it only through each
  neuron's excitatory to inhibitory balance.
- **N3t** fails the floor (0.025) and its change check (0.106 of edges between multi-neuron types), as
  N3s did: the identity of the two block rules under the placeholder, now measured.
- The rung pilot's three figures were redrawn from its floor table and seed-0 instances with titles
  built from the rungs plotted and wrapped, and logged again to run `89b795a9…`; the ladder run card
  now fills the hardware field.

## N8 lesion sampler

Docs/01 5.10: whole VPN types outside both targeted sets, matched on neuron count (within 10%),
out-strength and distance class to the DN pool. Matching **type by type is infeasible**: the four loom
types (LPLC1 134, LC16 182, LPLC2 185, LC4 126 neurons; out-strength 107k to 177k synapses) have no
other VPN type within 10% on count and out-strength, and only 233 of 346 typed VPN types have any match
at a 10% out-strength tolerance. The sampler therefore matches **the set**: per distance class, the drawn
types' neuron count within 10% of the target set's, total out-strength within 10% [design]; types are
drawn in random order and kept while they fit, a draw missing a bound is redrawn (`TRIES` 10,000). A
type's distance class is the lower median over its neurons of the distance to the DN pool on the
instance's core graph, so lesions are drawn per instance. Out-strength: synapses on the type's edges to
core neurons.

| Target set | Neurons | Out-strength | Classes | 99 draws | Draws needed (median) | Types per draw (median) | Distinct types drawn |
|---|---|---|---|---|---|---|---|
| Loom (LPLC1, LC16, LPLC2, LC4) | 627 | 530,998 | 1 | 99, none failed | 3 | 38 | 244 |
| LPTC (illustrative: H2, HS*, LPT*, VS*; 25 types) | 135 | 144,406 | 1, 2 | 99, none failed | 3 | 23 | 276 |

The LPTC list is illustrative; the H3 sets are Paper C's to fix. A loom-matched lesion removes about 38
small types against 4 large ones, which is a property of the matching rule worth the PI's attention.

## Interpretations made here

1. N3t is the WP1 block rule (sides fixed = side relation for L/R neurons); N3s is the bin-aware rule
   that falls back to it with a declared placeholder flag; column windows for other columnar types are
   also a placeholder and not implemented.
2. N3c classes: `itoleeHl`, else `trumanHl`, else primary neuropil plus superclass, as above.
3. N4 distances on core edges only (paths through the optic lobe not counted), unweighted, from the VPN
   set and to the DN pool.
4. N9 groups: (type, side, sign) presynaptic, (type, side) postsynaptic, untyped neurons singletons;
   column offset pooled; full blocks keep their source edges. N9 rescaled per neuron and sign since
   ladder/0.4; a neuron that receives sampled input of a sign it had none of keeps factor 1 [design];
   N9c not rescaled (units are groups).
5. N9c self pairs included; stored as a block table between groups, not as neuron edges.
6. N2 change check: Pearson over core neurons with rewirable input of the raw per-sign in-strength,
   before rescaling (0.75).
7. N8 as a set-level matched draw (above); out-strength tolerance 10% [design].
8. N6: Gaussian, variance 1/n_in [design].

## Open for the PI (not pre-empted)

- **Type-level rung:** N3c is the only one of N3s, N3t, N3c above the floor, but fails its own
  change check (67.7% < 90%). Whether the change check gates the slot is open (N3t, now
  measured, is below the floor at 0.025 like N3s). Recommendation: name N3c and report the change share
  beside it.
- **N9 reading:** both forms clear the floor (0.48, 0.43); the "lossless compression" reading does not
  apply. Recommendation: treat an N9 equivalence as above-floor, worded as type-level averaging, not
  sufficiency, until the PI rules.
- **N4s change check** fails by 0.8 points (0.942); N4 passes. Recommendation: keep the rung (floor share
  1.54) and report the change share.
- **In-strength per neuron vs block means for N9** (interpretation 4): ladder/0.4 follows docs/01 5.8
  (rescaled); the block-mean form stays measured (ladder/0.3, 0.478). The floor share does not separate
  them (0.479 vs 0.478). Recommendation: keep the rescaled form, as docs/01 5.8 asks of all rungs.
- **N8 rule:** set-level matching, out-strength tolerance, the LPTC set, and whether many small types may
  stand in for few large ones.
- Unchanged from WP1: the interface tie rule (only ties_fixed run here), the synapse threshold, histamine,
  the DN-projecting rule, the regime band and drive, g_fe, s.
- Effective weight details (WP1 item 6) apply to every row above.

## Reproduce

```bash
export PATH=$HOME/.local/bin:$PATH
scripts/polite_run.sh -c 8 -m 48G -t ladder-rungs -- uv run --frozen python -I -m flybrain.ladder.run rungs   # 51 min
```

Outputs: instances `data/derived/ladder/{identity,N3c,N4,N4s,N2,N9,N9c}/<id>/` (17 ids in the floor
manifest), floor table `data/derived/ladder_floor/b4fde512b2193a38/`. The WP1 pilot stays reproducible
as `python -I -m flybrain.ladder.run wp1` (the default). A rerun of `rungs` now gives N9 at ladder/0.4
and a new floor id. N9 rescaled and N3t: `python -I -m flybrain.ladder.run n9-n3t` (23 min).
