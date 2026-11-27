# WP1 decision: signs for the E1 Shiu replication

Decided by the PI on 2026-10-07.

**Rule.** The E1 replication gates on FlyWire v783 ("fraction reproduced", "Brian2 agreement",
"male-CNS Shiu predictions via flywireType") run with Shiu's own per-neuron signs, the `Excitatory`
column of the pinned `Connectivity_783.parquet` (commit 91bdd1e7), so the published model is reproduced
exactly (0 sign mismatches). Everything after the replication (the male-cns core, N7 on FlyWire, the
ladder) uses the docs/05 section 1.4 rule: per-neuron transmitter prediction from the pinned FlyWire
annotation table, per-type majority where the type is known.

**In the registered config** (`experiments/E1_engine_gate/shiu_v783_brian2.yaml`) the Shiu-sign condition
is now listed first as the primary; the docs/05-sign condition stays as a registered secondary, so the
effect of the sign rule on the replication is always reported (on 2026-10-07: left MN9 at 89.5 Hz against
89.3 Hz, reference 93.3 Hz from Shiu's v630 example output).
