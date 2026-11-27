# WP3 record: the ladder report under the decided rule (PI decision 14)

Status: 2026-10-12, sprint 26; **done as a smoke.** Implements PI decision 14 of 2026-10-12
(docs/decisions/pi-decisions-2026-10-12.md: "N3c stays. Its validity is the 30% floor; the absolute changed
share, the block cap and the chance level are reported together; the 90% edges-changed rule is no gate for
type-level nulls (N1 keeps it). No new run."). **A decision, not yet the OSF registration: every number here
is a smoke until the registration note is filed.** Builds on wp3-ladder-block-check.md (the cap, decision
2), wp3-ladder-99.md (male-cns, K = 99 per rung) and wp3-flywire-ladder-19.md (FlyWire, 19 seeds). No
instance was regenerated and no floor table was rewritten.

## The rule as decided

| Rung | Validity (a gate) | Edges-changed check | Reported beside it |
|---|---|---|---|
| N1 (and N4, N4s) | the 30% floor | **gate**: absolute share >= 0.95 (N4, N4s likewise) | the cap (1) and the chance level |
| N3c (type level) | the 30% floor | **reported, not a gate**: relative share (changed over the block cap) >= 0.90 | the absolute share, the block cap, the chance level |
| N3s, N3t (type level) | the 30% floor | **reported, not a gate**: >= 0.90 of edges between multi-neuron types | |
| N5 | the 30% floor | none (degree correlation reported) | the absolute share |

- **Absolute share**: the share of rewirable edges an instance does not share with the connectome.
- **Block cap**: the most edges any degree-preserving rewiring within N3c's (class, side, sign, class,
  side) blocks can change, an upper bound (`blockcheck.max_changed_share`; rule and tightness in
  wp3-ladder-block-check.md; the exact cap is about 0.015 lower on male-cns).
- **Chance level**: the share of edges a random graph with the same block degrees keeps, the level a
  well-mixed instance sits at (`blockcheck.chance_kept`): the sum over the rewirable edges of
  min(1, d_pre d_post / m_b), with d_pre, d_post the edge's neurons' degrees inside its block and m_b the
  block's edges, over the rewirable edges. It is a configuration-model approximation: it ignores the
  simple-graph constraints (no multi-edge, no new self-loop, no fixed pair), is exact on two of the
  record's worked examples (two disjoint edges; the 3 x 3 complement of a perfect matching, 4 of 6 kept on
  average) and low where neurons are full (a→b, a→d, c→b: 2.33 against 3). The report gives it as kept and
  as changed share (1 − kept), the latter beside the cap.

## What changed in the code

| Item | Value |
|---|---|
| `flybrain/ladder/validate.py` | `TYPE_LEVEL` (N3c, N3s, N3t), `check_role(rung)`: "gate" for N1, N4, N4s, "reported, not a gate" for the type-level rungs, None otherwise; every `change_check` carries its `role`; N3c's carries `chance_changed_share` beside `max_changed_share`. `passed` is still computed for every check |
| `flybrain/ladder/blockcheck.py` | `chance_kept` (the chance level, approximation in its docstring); `max_changed_share` returns `chance_kept_share` and `chance_changed_share` beside the cap; `decided_table` (the report rows: absolute, kept, cap, relative, chance, role, floor) |
| `flybrain/ladder/run.py` | the floor table gets `chance_changed_share` and `change_check_role` on its next write, and the floor summary an `edges_changed_check` entry ("gate: passes k of n" or "reported, not a gate: passes k of n"); existing tables are not rewritten |
| `scripts/ladder_report_decided.py` (new) | the report below for the two existing tables, and the figure |
| Tests | `tests/unit/test_ladder_blockcheck.py`, 3 new: the chance level on the toy graphs against a brute-force uniform average (exact on two, the approximation's gap on the pinned one), the chance level and the roles on the synthetic source and in the validator, the report table's columns and roles |

The sprint-23 `relative_table` and `scripts/ladder_block_check.py` are unchanged, so the block-check report
`ladder_block_check/5888fe746ae32308` still reproduces.

## Run

`scripts/polite_run.sh -c 6 -m 32G -g none -- uv run --frozen --extra frontend python -I
scripts/ladder_report_decided.py` (2026-10-12 20:34 local, 66.8 s wall, peak RSS 8.1 GB by /usr/bin/time,
exit 0; git 5153fa6, dirty). Each floor.parquet is checked against its manifest and each source must hash
to its table's source (male-cns `3d0ea09d4995da0d…`, FlyWire `946176827f54c50e…`); both floor tables
re-hash to their manifests after the run. Outputs (one directory per table; report.parquet, manifest.yaml
with the inputs' hashes, the caps, the rule, the summary and the status, run_card.yaml; 72 KB in all):

| Table | Report | Figure (light; `.dark` beside it, png and svg) |
|---|---|---|
| male-cns, K = 99, `ladder_floor/31e074741df015b7` | `data/derived/ladder_report/4d66e2d3e5b003be/` | `data/figures/WP3_ladder_report/4d66e2d3e5b003be/change_shares.png` |
| FlyWire, 19 seeds, `ladder_floor/68e559f67aa9b166` | `data/derived/ladder_report/62f96d7626f5719c/` | `data/figures/WP3_ladder_report/62f96d7626f5719c/change_shares.png` |

No MLflow run. The figure shows per rung each instance's absolute share (points), the block cap (solid
bar) and the chance level as a changed share (dashed bar), with the floor and the check's role under each
rung; its title says smoke and not yet the registration.

## The table (smoke)

Medians over the instances (min to max where they differ); shares of rewirable edges except the floor
column (changed share of effective VPN-to-DN weight).

| Dataset | Rung | Floor (>= 0.30), the validity | Edges changed (absolute) | Kept | Block cap | Chance level, kept (changed) | Relative (changed / cap) | Edges-changed check |
|---|---|---|---|---|---|---|---|---|
| male-cns, K = 99 | N3c | **clears 99 of 99**, 0.826 (0.815 to 0.834) | 0.6766 (0.6764 to 0.6768) | 0.3234 | 0.9005 | 0.3113 (0.6887) | 0.7514 (0.7512 to 0.7516) | >= 0.90 relative, **reported, not a gate**: 0 of 99 |
| | N1 | clears 99 of 99, 1.894 | 0.9875 | 0.0125 | 1.0 | 0.0126 (0.9874) | 0.9875 | >= 0.95 absolute, **gate**: passes 99 of 99 |
| | N5 | clears 99 of 99, 2.952 | 0.9970 | 0.0030 | | | | none |
| FlyWire, 19 seeds | N3c | **clears 19 of 19**, 0.9495 (0.936 to 0.963) | 0.6558 (0.6556 to 0.6559) | 0.3442 | 0.8894 | 0.3313 (0.6687) | 0.7374 (0.7371 to 0.7375) | >= 0.90 relative, **reported, not a gate**: 0 of 19 |
| | N1 | clears 19 of 19, 2.126 | 0.9866 | 0.0134 | 1.0 | 0.0134 (0.9866) | 0.9866 | >= 0.95 absolute, **gate**: passes 19 of 19 |
| | N5 | clears 19 of 19, 2.934 | 0.9970 | 0.0030 | | | | none |

**Reading.** Under the decided rule every rung of both tables is valid: each clears the floor on every
instance, and N1 passes its gate on every instance. N3c's change check fails as before (0.751 and 0.737
of its cap), and is now reported, not a gate. The chance level puts that failure in context: N3c's
instances keep 0.323 (male-cns) and 0.344 (FlyWire) of their edges against 0.311 and 0.331 a random
block-preserving graph would keep, within 0.013 of chance on both datasets; N1's instances sit on their
chance level (0.0125 against 0.0126; 0.0134 against 0.0134). The chance values reproduce the sprint 23
scratch estimate (0.311, 0.331) now that they are computed in the code.

## What the registration note will say about N3c

N3c is H1's type-level rung. Its validity, like every rung's, is the 30% floor on the changed share of
effective VPN-to-DN weight; it clears it on every instance (male-cns K = 99, median 0.826; FlyWire 19 seeds,
0.9495). Its edges-changed share is reported, not used as a gate, together with the most its (class, side,
sign, class, side) blocks permit and the share a random graph with the same block degrees changes: on
male-cns 0.677 changed, cap 0.900 (an upper bound), chance 0.689; on FlyWire 0.656, 0.889 and 0.669. The
docs/04 E2 "N3c: >= 90% of edges differ" is not a gate for type-level nulls; the instances are as mixed as
random graphs with their block degrees are (within about 0.013 of the chance level), and such a graph
changes about 0.69 of the edges, below the 0.81 (0.90 of the cap) the relative bar asks. N1 keeps its >= 95%
gate; N3s and N3t keep their check as a report (in the pilot both were too close to the connectome to test,
floor share 0.025). The chance level is a
configuration-model approximation, stated as such.

## Left alone

The floor tables (`ladder_floor/31e074741df015b7`, `68e559f67aa9b166`) and the block-check report
(`ladder_block_check/5888fe746ae32308`) are read only and unchanged; no instance regenerated; docs/04 is
frozen (the "N3c: >= 90% of edges differ" row stays there; this record and the registration note carry
the decision).
