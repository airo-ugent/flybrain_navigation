# WP3 record: the FlyWire ladder at 19 seeds (N5, N1, N3c)

Status: 2026-10-10, sprint 14; **run complete, 13:43:42 to 14:47:54, exit 0 (wall 3850 s, 64 min); all
three rungs clear the 30% floor; N3c fails its own change check on 19 of 19; a smoke, not a gate decision**. Follows docs/decisions/wp3-flywire-mapping.md (read that first: the
FlyWire source, interface `33061fdbba8ab921`, the 3-seed pilot). Runs from a dirty tree on 101cb0f (this
sprint's work uncommitted). docs/04 E1 item 6, E2; docs/05 1.4.

**Everything here is a smoke under stand-ins for open PI decisions**: ties_fixed, no synapse threshold,
histamine excitatory, N3c as the type-level rung with its change share beside it, signs by the docs/05
1.4 rule (PI ruling), the male-cns DN-projecting rule [design]. The rest of the sprint's stand-ins (drive,
band, g_fe, front end) do not enter a graph-only ladder run.

## Sources and outputs

| Item | Value |
|---|---|
| Code | `flybrain/ladder/run.py`: pilot `flywire-19` (identity, N5, N1, N3c, ties_fixed, seeds 0 to 18, source `load_flywire_source`); no other change |
| Source | FlyWire v783, `load_flywire_source`, source hash `946176827f54c50e…`; 6,076,192 rewirable of 15,091,983 edges (as the pilot) |
| Session | `ladder-flywire-19`, `scripts/polite_run.sh -c 8 -m 48G -t ladder-flywire-19 -- uv run --frozen python -I -m flybrain.ladder.run flywire-19`, started 13:43:42; log `$FLYBRAIN_DATA/logs/ladder-flywire-19.log` |
| Instances | ladder/0.3, ties_fixed: identity `8f18e513a6070ee3` and 19 each of N5, N1, N3c under `data/derived/ladder/<rung>/<id>/`; seeds 0 to 2 of each rung and the identity regenerate into their own ids and must match their frozen edge tables (`instance.write` raises otherwise, never rewrites); seeds 3 to 18 are new (48). Seeds 0 to 2 and the identity were confirmed, not rewritten: their manifests keep built_utc 2026-10-09 (seeds 3 to 18 carry 2026-10-10) and `instance.write` returns without writing when the content hash matches |
| Floor table | `data/derived/ladder_floor/68e559f67aa9b166/` (floor.parquet, manifest.yaml) |
| MLflow | experiment "WP1-ladder", run `391bf61b48e44e4fab45f2f23fbad65a`; run card and 12 figure files (light and dark) under `data/figures/WP1_ladder/wp1-ladder-flywire-19-20261010-1343/` (run card: regenerated []) |

## Cost (from the log, machine load average about 5.5)

Identity 15 s. N5 15 to 16 s per instance (19 done by 13:49). N1 74 to 87 s per instance (19 done by 14:14; pilot: 104 to
106 s on a busier machine). N3c 105 to 117 s per instance (seeds 0 to 3 by 14:21; pilot 117 to 122 s).
Actual wall 3850 s (64 min), end 14:47:54 on 2026-10-10 (the male-cns 19-seed ladder: N5 32 to 38 s,
N1 166 to 193 s, N3c 223 to 280 s on a load of 20 to 26).

## Results (from floor.parquet and manifest.yaml of `68e559f67aa9b166`)

Seeds 0 to 2 reproduced the pilot's changed shares exactly (N5 2.942, 2.914, 2.928; N1 2.121, 2.116,
2.116), i.e. matched their frozen instances.

| Rung | FlyWire, 19 seeds: changed share median (min to max) | male-cns, 19 seeds (`bdb15ae76df1d48e`) | FlyWire pilot, 3 seeds | Edges changed | Change check |
|---|---|---|---|---|---|
| N5 | 2.934 (2.914 to 2.954) | 2.947 | 2.928 | 0.997 every seed | no pass/fail (degree correlation reported, docs/04 E2); seed 0: degree Pearson out 0.17, in 0.34 |
| N1 | 2.126 (2.113 to 2.160) | 1.893 | 2.116 | 0.987 every seed | passes (>= 0.95), 19 of 19 |
| N3c | 0.9495 (0.936 to 0.963) | 0.825 | 0.948 | 0.656 (0.6556 to 0.6559) | fails (< 0.90), 19 of 19 |

All three rungs clear the 30% floor on all 19 seeds. Type-level reading on FlyWire, as on male-cns: N3c
clears the floor (changed share 0.9495, 0.936 to 0.963; male-cns 0.825) and fails its own change check on
19 of 19 seeds at an edges-changed share of 0.656 (male-cns 0.677), so the type-level rung fails its own
check on both datasets; its change share stands beside it.

## Open decisions for the PI

As wp3-flywire-mapping.md: the type-level rung (N3c fails its own change check on both datasets), tie rule,
synapse threshold, the flyvis renames, VPN typing, LC16's DN-projecting flag, the annotation licence.
