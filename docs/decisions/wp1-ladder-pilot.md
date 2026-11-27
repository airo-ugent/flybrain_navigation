# WP1 record: ladder generators (N5, N1, N3s) and the interpretability floor on pilot instances

Status: recorded 2026-10-07, sprint 4 (docs/04 E2; docs/01 section 5.8; docs/05 4.1; docs/06 principle 6,
section 2.1 `ladder/` and section 5). Code: `flybrain/ladder/`; tests: `tests/unit/test_ladder_units.py`,
`tests/invariance/test_ladder.py`. Current record: generator **ladder/0.3**, run `wp1-ladder-20261007-1718`,
MLflow experiment "WP1-ladder", run `0eeac8ff672245419fc6e1f098cc9c93` (run card, metrics, floor table,
figures; built from an uncommitted tree on 7f3f284, `git_dirty` true). Floor table
`data/derived/ladder_floor/752201c32eb98934/`. Figures (light and dark):
`data/figures/WP1_ladder/wp1-ladder-20261007-1718/`.

Superseded by 0.3 (swap budget corrected): ladder/0.2, run `wp1-ladder-20261007-1624`, MLflow run
`682e10d1382340e0a91c2eb26e5bde15`, floor table `3341ad2a07c8f00a`, figures `wp1-ladder-20261007-1624`; its
instances and table stay on disk and are not used.

## Amendment 2026-10-07 (after review): generator ladder/0.3

Review found the ladder/0.2 swap budget below docs/04 E2: 4.81 accepted swaps per eligible edge for every
N1 instance and 0.54 for every N3s instance. The earlier text called that budget "attempted swaps", which
is not what docs/04 says. ladder/0.3 counts accepted swaps per swappable edge and runs until there are 10
(see Generators), drops the postsynaptic sign from the N3s block key, and regenerates the pilot (run
`ladder-v03`, log `$FLYBRAIN_DATA/logs/ladder-v03.log`, exit 0). The ids change with the generator version.
Result: every N1 and N3s instance reaches 10.0 to 10.1 accepted swaps per swappable edge. The floor verdicts
did not change (N5 and N1 clear, N3s is too close to the connectome to test) and the changed shares moved
by under 0.01 (N1 1.894 to 1.888; N3s 0.0216 to 0.0251; N5 unchanged to the third decimal); the Results
below are the ladder/0.3 numbers.

## What exists

| Module | Does |
|---|---|
| `source` | `load_source(tie_rule)`: male-cns v1.0 (166,700 neurons, 25,582,938 edges, docs/01 signs), the input map 68d9cf1e77830221 loaded with both expected hashes, the VPN interface 530f2d2f9c466055 verified and checked against the graph edge for edge, the core and the rewirable edges; `rewirable_mask` |
| `rewire` | `generate(src, rung, seed)` for `identity` (the connectome), `N5`, `N1`, `N3s`; `swap` (double-edge swaps within blocks), `random_reservoir`, `rescale` (in-strength per sign) |
| `validate` | `validate(src, inst)`: the docs/06 section 5 invariants (raise `LadderInvariantError`) and the change checks (reported) |
| `instance` | `write`, `read`: `data/derived/ladder/<rung>/<id>/` with `edges.parquet`, `validation.yaml`, `manifest.yaml` |
| `floor` | `effective_weight`, `changed_share`, `FLOOR = 0.30` |
| `figure`, `run` | figures; the pilot (`python -I -m flybrain.ladder.run`) |

One code path for every instance: the connectome is the rung `identity`, generated, rescaled, validated,
written and scored like any null; no function takes an argument that says which instance is the
connectome. The floor compares any instance with a reference matrix, here the identity's.

## The core and the rewirable edges

The core is every neuron that is neither of an optic-lobe superclass nor of a flyvis type (the interface's
`source_class == "core"`): **70,722 neurons**, the 8,726 VPNs and 1,316 DNs among them. Rewirable (docs/05
4.1): both ends in the core, the postsynaptic neuron not a VPN, most synapses outside optic-lobe neuropils.
Every other edge is fixed, and with it every edge of the frozen interface (the loader refuses a graph whose
interface edges differ from the frozen table).

**Tie rule, both readings** (open, wp1-vpn-input-audit.md item 8). Of the 1,394 non-VPN edges with
exactly half their synapses in optic-lobe ROIs, **1,121 are core edges**; the other 273 have an
optic-lobe end and are not core edges under either reading.

| Reading | Rewirable edges | Source hash |
|---|---|---|
| `ties_fixed` (interface takes `>=`) | 12,948,558 | `3d0ea09d…` |
| `ties_rewired` (rewirable = core edge not in the interface) | 12,949,679 | `067eb542…` |

The rewirable set holds 97 autapses (kept or swapped away by N1 and N3s, never created; N5 has none).

## Generators

- **Counts travel with edges.** A swap (a->b, c->d) to (a->d, c->b) keeps each edge's presynaptic neuron
  and count, so out-degree, the (pre, count) pairs and, within the sign, in-degree are exact.
- **In-strength per sign.** After rewiring, each neuron's rewirable input from excitatory and from
  inhibitory neurons is scaled to its original sum; the fixed inputs are untouched, so the total per sign
  is the original. The weight is `sign x count x factor` (float). The identity's factor is exactly 1.
- **N1**: swaps within the presynaptic sign. **N3s**: swaps within (pre type, pre side, sign, post type,
  post side) blocks, the sign the presynaptic one (docs/06 section 5; generator ladder/0.2 also split on
  the postsynaptic neuron's sign, a finer block, dropped in ladder/0.3); untyped neurons (2,148 in the core) are singleton types, a missing side is its own
  label. **N3s reduces to N3t for now** and its validator report says so: the receptive-field bins and
  the column windows are placeholders in input map 68d9cf1e77830221, so VPN output edges swap within (VPN
  type, side, post type, side) only. Fixing both sides gives the N3t swaps: a swap that keeps the side
  relation of both new edges needs the two presynaptic and the two postsynaptic neurons each on one side
  (a missing or midline side is treated more strictly here than a side relation would be).
- **N5** [design]: per sign, the source's number of edges; presynaptic neurons drawn uniformly from those
  that send rewirable edges of that sign; every neuron that received such input gets at least one edge and
  the rest go to uniformly drawn receivers; no self-loops or multi-edges (redraws); the sign's counts
  permuted over the new edges. This keeps size, density, sign ratio and the count multiset before
  rescaling, and makes in-strength per sign restorable (a neuron left without input of a sign could not
  get it back).
- **Swaps** are proposed in passes: random pairs within each block, each edge once per pass, rejected if
  they make a self-loop or a multi-edge (against the fixed edges too), a valid proposal taken with
  probability 1/2. An edge is **swappable** (docs/04 E2 "eligible") when its block has at least two
  distinct presynaptic and two distinct postsynaptic neurons; in any other block no swap is possible.
  Passes run until the **accepted** swaps reach **10 per swappable edge** (docs/04 E2: at least ten swaps
  per eligible edge, counted over all swappable edges), then until the share of source edges still
  present changes by under 0.01 over the last 10% of passes; 2,000 passes is a safety stop, and an N1 or
  N3s instance short of the swap target fails its validator.
- **Lazy acceptance, found in this run.** Without it, a block of exactly two edges swaps back and forth
  every pass and its state follows the pass parity; the first N3s attempt (generator ladder/0.1) showed it
  as a retained share alternating 0.895 / 0.903, which the 10%-window rule did not catch. Those instances
  were deleted; a unit test guards it (kept in ladder/0.2 and 0.3).
- **Regeneration.** The instance id is SHA-256 over (source hash, generator version, rung, seed); seed 0 of
  every rung was regenerated at the end of the run and reproduced its frozen edge table bit for bit (a
  differing rewrite is refused; log line "seed 0 of every rung regenerated bit-identically").

## Validators (docs/06 section 5), all instances pass

All rungs: edge count; only core edges from the VPN axons onward (pre and post in the core, post not a
VPN); no multi-edges, also against fixed edges; no new self-loops; counts per sign as a multiset; weight
sign = presynaptic sign; in-strength per sign per neuron (rtol 1e-9). Identity: equals the source,
weights = sign x count. N1 and N3s: out-degree, in-degree per sign, (pre, count) pairs. N3s: edges and
counts per block. N5: the receivers per sign. The neuron set, both input-map hashes, the interface, DN pool
and receptive-field-bin placeholder come from the source, which checks them on load; their hashes are in
every manifest.

## Results (ladder/0.3; 5 seeds per rung and tie rule, plus the identity)

Superseded by 0.3 (swap budget corrected): the ladder/0.2 table (run `wp1-ladder-20261007-1624`).

Floor table `data/derived/ladder_floor/752201c32eb98934/` (manifest and `floor.parquet` agree with the log's
printed summary, all 32 instance ids listed). Changed share: L1 distance between an instance's (8,726 VPN x
1,316 DN) effective-weight matrix and the connectome's, over the connectome's total (185.94), median over
instances. Edges changed: rewirable edges absent from the source; synapses changed: half the L1 distance of
the count matrices over the total.

| Rung | Tie rule | Changed share (median; min to max) | Edges changed | Synapses changed | VPN output edges changed | Floor |
|---|---|---|---|---|---|---|
| N5 | ties_fixed | 2.946 (2.933 to 2.973) | 0.997 | 0.999 | 0.999 | clears |
| N5 | ties_rewired | 2.955 (2.945 to 2.972) | 0.997 | 0.999 | 0.999 | clears |
| N1 | ties_fixed | 1.888 (1.877 to 1.902) | 0.988 | 0.995 | 0.995 | clears |
| N1 | ties_rewired | 1.888 (1.885 to 1.897) | 0.988 | 0.995 | 0.995 | clears |
| N3s (= N3t) | ties_fixed | **0.0251** (0.0242 to 0.0257) | 0.101 | 0.074 | 0.079 | **too close to the connectome to test** |
| N3s (= N3t) | ties_rewired | **0.0252** (0.0243 to 0.0258) | 0.101 | 0.074 | 0.078 | **too close to the connectome to test** |

The tie rule changes no conclusion (differences in the third decimal for N5 and N1, in the fourth for N3s).

Change checks and swap budget (all 20 N1 and N3s instances reach the 10-swap target, which the validator
enforces): **N1** passes (98.75% of edges differ against 95%; 42 passes; 10.10 accepted swaps per swappable
edge, all 12.95 M rewirable edges swappable; retained share 1.24% to 1.25%, settled). **N3s fails** its
check: 10.6% (10.60% to 10.62%) of the 12.33 M edges between multi-neuron types differ, against 90%; 200
passes; 10.00 to 10.01 accepted swaps per swappable edge; 4,606,168 swappable edges under ties_fixed
(4,606,611 under ties_rewired), 35.6% of the rewirable edges; retained share 0.899, settled. **N5**: degree
correlation with the connectome, Pearson over core neurons, 0.08 to 0.09 (out) and 0.34 (in; receivers
kept); density 0.0026; inhibitory share 33.9% of edges and 36.5% of synapses, as in the source.

Why N3s barely moves (from the ties_fixed source, computed for ladder/0.2 and not recomputed for 0.3; it
answers docs/01 5.8 "[verify: share in male-cns v1.0]"): of the 6.37 M (type, side, type, side, sign) blocks,
those with a single presynaptic or a single postsynaptic neuron hold **64.4% of the rewirable edges (66.8%
of synapses)**, which no swap can move; complete bipartite blocks hold 4.0%; only 31.6% sit in blocks that
can swap at all, and those are 54% filled on average. For VPN output edges the single-neuron share is
56.1%. The 0.3 block key (no postsynaptic sign) gives 35.6% swappable edges, so the 0.2 shares are
approximate for 0.3.

Reading: under the docs/04 E2 rule, N3s (now N3t with sides fixed) is "too close to the connectome to
test", never sufficiency, and H1's type-level slot passes to the next coarser rung (N3t with side relation
behaves the same here; N3c is the candidate). Adding the receptive-field bins can only shrink N3s blocks.

Changed shares above 100% are allowed by the definition: rewiring moves weight onto VPN-DN pairs that had
little, and the in-strength factors (N1: 0.004 to 79; N5: 0.0006 to 216; N3s: 0.014 to 15; identity
exactly 1) change the total effective weight (N1 245 to 250, N5 445 to 453, N3s 186.0 to 186.2 against
185.94).

**Wall time** (polite_run -c 16 -m 64G, detached; the pilot shared the machine with other work): 96 min
(5,777 s) for the whole pilot (2 source loads, 32 instances, 3 regenerations, figures, MLflow); the 0.2
pilot took 37 min. Per instance (generation, validation, write, floor, from the log): identity 27 to 29 s,
N5 31 to 38 s, N1 165 to 196 s, N3s 307 to 332 s. Storage: the 32 ladder/0.3 instances take 3.6 GB (about
110 MB each; at K = 99 the 1,151 E2 graphs would take about 130 GB); `data/derived/ladder` holds 6.7 GB
while the superseded 0.2 instances remain.

## Interpretations made here

1. Rewirable edges as docs/05 4.1; the core as the interface's source classes (TmY14 stays front end).
2. Counts travel with the presynaptic end of a swapped edge; the in-strength factor acts only on rewirable
   inputs, so fixed edges keep their weight exactly.
3. The N5 construction above [design].
4. N3s blocks fix both sides (= N3t swaps for lateralised neurons); "multi-neuron types" for the N3 change
   check are types with at least two neurons in the whole set (both sides), untyped neurons excluded.
5. "Ten swaps per eligible edge": accepted swaps, at least 10 x the number of swappable edges (blocks
   with >= 2 distinct pre and >= 2 distinct post neurons), counted over the rung as a whole.
6. Effective weight: walks of length 1 to 3 (not only simple paths) with every intermediate neuron in the
   core; each edge's |w| over the postsynaptic neuron's total |w| from all inputs (front-end inputs onto
   VPNs included, the same in every instance).
7. Instances store only the rewired core edges (pre, post as body ids, count, weight); the fixed edges are
   the source's, named by its hash.

## Open for the PI (not pre-empted)

- **Tie rule** (both readings built and reported; no conclusion depends on it).
- **Synapse threshold of 5**: not applied; the ladder runs on the unthresholded graph, like the frozen
  interface. Applying it changes the source hash, every instance and the floor.
- **Histamine sign**: excitatory, as in the loader. 7,891 histamine neurons in the whole graph (mostly
  photoreceptors), but only **8 in the core** (wp1-core-cpu-benchmark.md), so the ruling can change at most
  8 presynaptic sign classes among 70,722 core neurons: negligible for N1 and N5.
- **N5 design** (item 3) and the **N3 change-check denominator** (item 4).
- **Type-level rung**: N3s fails the floor by a wide margin; N3c needs hemilineage classes (WP3 block-swap
  code), and N3t with the side relation is expected to behave like N3s here.
- **Effective-weight details** (item 6): restrict paths to the core (now) or allow the front end; walks or
  simple paths.
- The DN-projecting rule and the regime band do not enter this step.

## Reproduce

```bash
export PATH=$HOME/.local/bin:$PATH
scripts/polite_run.sh -c 16 -m 64G -t ladder -- uv run --frozen python -I -m flybrain.ladder.run   # 96 min measured
```

Outputs: instances `data/derived/ladder/{identity,N5,N1,N3s}/<id>/`, floor table and manifest
`data/derived/ladder_floor/752201c32eb98934/` (ladder/0.3).

## Known difference (re-check 2026-10-08)

Recomputing the floor on the regenerated N1 ties_fixed seed-0 instance `8b236d4a81471fd0` gives
effective_total 246.32731418353126 with today's `floor.py` and with HEAD a8cc0b3's (bit-identical to each
other); table `752201c32eb98934` stores 246.3273141835313, one ulp apart, written by the pilot before the
sprint-4 floor simplification. Changed share (1.8847956094018414) and every other instance checked (identity,
N5, N9, N9c) match the stored tables exactly; no verdict changes. The frozen table is left as written; a
rewrite needs a registered rerun and a PI decision.


## Note (2026-10-08, quality pass after sprint 5)

The stored floor table 752201c32eb98934 records N1 seed 0's effective total as 246.3273141835313; the
current floor code and the sprint 5 code both give 246.32731418353126 on the regenerated instance, a known
1-ulp difference from an older summation order; the changed share is identical. The stored validation.yaml
of the ladder/0.3 instances were written by an older validator (same checks, different order, no
generation block in the manifest). Both are left as frozen records; the next registered pilot rerun
(after the PI's tie-rule and threshold decisions) regenerates them.
