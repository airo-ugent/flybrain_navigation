# WP3 record: the block-relative change check for the type-level rung (N3c)

Status: 2026-10-12, sprint 23; **done as a smoke.** Implements PI decision 2 of 2026-10-12
(docs/decisions/pi-decisions-2026-10-12.md: "N3c stays. Its 90% edges-changed check is made relative to the
maximum its block structure permits (computed per instance from the block sizes); the check and the floor
are both reported. No regeneration."). **A decision, not yet the OSF registration: every number here is a
smoke until the registration note is filed.** docs/04 E2 (the rungs, the 30% floor, "N3c: >= 90% of edges
differ"); docs/decisions/wp3-ladder-99.md (N3c changes 0.676 of edges on 99 of 99 seeds and fails the
absolute check); wp3-flywire-ladder-19.md (FlyWire, 0.656, 19 of 19 fail).

## The rule

N3c swaps edges within (pre class, pre side, sign, post class, post side) blocks. Every double-edge swap
keeps, inside its block, each presynaptic neuron's out-degree and each postsynaptic neuron's in-degree;
no swap makes a self-loop, a multi-edge or a pair that holds a fixed edge (`flybrain/ladder/rewire.py`).
So in a block with presynaptic set P and postsynaptic set Q, a neuron x with d_x block edges can hold only
the A_x pairs on the other side that are not fixed edges and not a new self-loop. Edges that every such
rewiring keeps can never change, whatever the seed or the number of swaps. The rule
(`flybrain/ladder/blockcheck.py`, `min_kept`) counts them from the block sizes and degrees alone:

1. **Full neurons.** A neuron with d_x = A_x holds every pair it can, so all its edges stay. Its edges are
   pinned and it leaves the block; the other side's neurons whose edges are all pinned leave too, which
   shrinks the A of the rest. Repeat until no neuron is full. This covers blocks with one presynaptic or
   one postsynaptic neuron (the generator's "not swappable" blocks) and blocks with a single realisation.
2. **Dense remainder.** A remaining neuron has A_x − d_x pairs free of its own edges, so at least
   d_x − (A_x − d_x) = 2 d_x − A_x of its edges stay. Per block, the kept count is the larger of the
   presynaptic and the postsynaptic sums (each alone is a valid lower bound; the two can overlap, so they
   are not added).
3. **Cap.** max changed share = 1 − (pinned + dense-remainder kept) / rewirable edges. The relative share
   is edges changed / cap; N3c passes when it is at least 0.90. The absolute share stays beside it.

**Why this rule for small blocks.** The registered check asks how much the rung rewires; a small or dense
block cannot rewire much, whatever the generator does, and penalising the rung for it measures the class
table, not the generator. Every edge the rule counts as kept is kept in every degree-preserving rewiring,
so the cap is an upper bound on the true maximum: the relative check can only be harder than an exact
one, never flattered. An exact maximum is a min-cost flow per block over all |P| x |Q| pairs (1.5 x 10^8
pairs for male-cns N3c); the bound needs only block degrees. The rule is exact on the worked examples
below and checked against brute force on 150 random 4 x 4 blocks (`tests/unit/test_ladder_blockcheck.py`).

**Worked examples** (one block each, neurons a, c, e presynaptic, b, d, f postsynaptic):

| Block edges | Rule | Kept | Cap | Exact |
|---|---|---|---|---|
| a→b, c→d | nobody full (d = 1, A = 2); 2·1 − 2 = 0 | 0 | 1 | the swap gives a→d, c→b: both change |
| a→b, a→d, c→b | a full (d = 2 = A) and b full (d = 2 = A): all three edges pinned in one pass | 3 | 0 | the only graph with these degrees |
| a→b, a→d, c→d, c→f, e→b, e→f | nobody full (d = 2, A = 3); each keeps 2·2 − 3 = 1; rows 3, columns 3 | 3 | 0.5 | every graph with these degrees is the complement of a perfect matching; two disjoint ones share 3 edges |
| a→b, b→a (a, b on both sides) | the swap would make a→a, b→b: A = 1 = d for each | 2 | 0 | no move |

The same applies to N1 (two blocks, one per sign): its cap is 1 on both datasets (no neuron is full and
no block dense), so N1's check (absolute >= 0.95) is unchanged; N5 has no change check.

**Tightness, measured** (scratch, not part of the report): exact minimum overlap by linear programming
(the transportation polytope is integral) on random male-cns N3c blocks, against the bound. Blocks of at
most 400 pairs (3,000 blocks, 32,468 edges): exact kept 0.387, bound 0.355; 400 to 5,000 pairs (1,500
blocks): 0.077 against 0.056; 5,000 to 100,000 pairs (150 blocks): 0.012 against 0.007. Weighted by the
edge share of each size class (0.179, 0.357, 0.370; 0.094 of edges in larger blocks, not checked), the
exact cap is about 0.015 lower than the bound: about 0.886 for male-cns instead of 0.900. The bound never
exceeded the exact count on any block.

## What changed in the code

| Item | Value |
|---|---|
| `flybrain/ladder/blockcheck.py` (new, 104 lines) | `min_kept` (the rule), `max_changed_share(src, rung)` (the cap on a source, with the pinned share and the generator's swappable share beside it), `relative_table(floor, caps)` |
| `flybrain/ladder/validate.py` | N3c's `change_check` now carries `edges_changed`, `max_changed_share`, `relative`, `relative_min` 0.90 and `passed` on the relative share; N1, N4, N4s, N3t, N3s unchanged |
| `flybrain/ladder/run.py` | the floor table gets `max_changed_share` and `change_check_relative` on its next write (NaN for rungs without the relative check); existing tables are not rewritten |
| `scripts/ladder_block_check.py` (new) | the report below for the existing tables, without regenerating or rewriting anything |
| Tests | `tests/unit/test_ladder_blockcheck.py` (new, 6 tests: worked examples, separate blocks, fixed pairs and self-loops, brute force, the cap bounds every synthetic N1 and N3c instance and the validator's N3c check is relative, the report table) |

The cap is the same for every instance of a rung on one source (swaps keep every block degree), so "per
instance" is the source's cap divided into each instance's own share. Computing it adds about 12 s per N3c
validation on male-cns (source load excluded).

## Run

`scripts/polite_run.sh -c 6 -m 32G -g none -- uv run --frozen --extra frontend python -I
scripts/ladder_block_check.py` (2026-10-12 11:11 local, 47.5 s wall, peak RSS about 8.1 GB by /usr/bin/time, exit 0; git
9e1c027, dirty). Each source is loaded and must hash to its floor table's source (male-cns
`3d0ea09d4995da0d…`, FlyWire `946176827f54c50e…`); each floor.parquet is checked against its manifest.
Output `data/derived/ladder_block_check/5888fe746ae32308/` (report.parquet, 356 rows: 298 male-cns, 58
FlyWire; manifest.yaml with the inputs' hashes, the caps, the rule and the status). The floor tables
`ladder_floor/31e074741df015b7` and `68e559f67aa9b166` are read only and unchanged. No MLflow run, no
figure.

## Results (smoke)

| Dataset, table | Rung | Edges changed, median (min to max) | Cap | Pinned share | Relative, median (min to max) | Change check | Floor (>= 0.30), unchanged |
|---|---|---|---|---|---|---|---|
| male-cns, K = 99, `31e074741df015b7` | N3c | 0.6766 (0.6764 to 0.6768) | 0.9005 | 0.0388 | **0.7514 (0.7512 to 0.7516)** | **fails** relative >= 0.90, 0 of 99 | clears, 99 of 99 (0.826) |
| | N1 | 0.9875 | 1.0 | 0 | 0.9875 | absolute >= 0.95, unchanged: passes 99 of 99 | clears (1.894) |
| | N5 | 0.9970 | | | | none, unchanged | clears (2.952) |
| FlyWire, 19 seeds, `68e559f67aa9b166` | N3c | 0.6558 (0.6556 to 0.6559) | 0.8894 | 0.0429 | **0.7374 (0.7371 to 0.7375)** | **fails**, 0 of 19 | clears, 19 of 19 (0.9495) |
| | N1 | 0.9866 | 1.0 | 0 | 0.9866 | passes 19 of 19, unchanged | clears (2.126) |
| | N5 | 0.9970 | | | | none, unchanged | clears (2.934) |

The generator's swappable share for N3c (blocks with at least two distinct pre- and postsynaptic neurons)
is 0.976 (male-cns) and 0.975 (FlyWire); the rule pins more than those 2.4% and the dense remainder keeps
another 6%.

**Reading.** Made relative to its block structure, N3c's change check still fails on every instance of
both datasets: 0.751 of what its blocks permit on male-cns, 0.737 on FlyWire, against 0.90. The exact cap
(about 0.886 on male-cns, from the tightness check) would give about 0.764; to pass, the cap would have to
be at most 0.752. The shortfall is not a mixing failure: a well-mixed degree-preserving graph keeps about
0.311 of its block edges by chance (male-cns; 0.331 FlyWire; the sum over edges of
min(1, d_pre d_post / block edges) over the rewirable edges, a configuration-model approximation computed
in scratch), against 0.323 and 0.344 kept by the instances, so the instances are within about 0.013 of a
random block-preserving graph. Most N3c edges sit in blocks of density 0.1 to 0.3 (0.40 of edges) or
below 0.1 (0.49), and chance overlap in those blocks is what keeps the share near two thirds. N3c clears
the 30% floor on every instance, as before.

## For the PI

Decision 2 is implemented as worded and N3c stays the type-level rung; its change check, relative or
absolute, fails on both datasets, and both numbers are now reported beside the floor. If the check is
meant to ask "is the instance as mixed as its blocks allow", a chance-corrected form (changed share over
the share a random block-preserving graph changes, about 0.689 on male-cns by the approximation above)
would put N3c near 0.98; that is a different rule and not implemented.
