# Storage cleanup of 2026-10-12

Approved by the PI in the Monday Q&A (docs/decisions/pi-decisions-2026-10-12.md, item 9) and run by the
orchestrator at 10:05. ~/data/flybrain went from 388 GiB to 335 GiB (du). Groups 1 to 3 are the
inventory groups of scripts/storage_cleanup.sh (docs/decisions/storage-inventory-2026-10-10.md): 8.9, 7.1 and
3.4 GB. Group 4 (34.4 GiB) is the superseded or stale directories named in the sprint 14 to 22 records, each
with its replacement in place: the 22 pre-fix K = 5 batches (the one-rule rerun replaces them,
wp3-closed-loop-k5.md), the verification batch 20261010T194326Z, the stale batch 20261010T130645Z and the
empty 20261010T145054Z, the 21-run and pre-fix scores and their drops analyses with figures and movies,
the three stale gate attempts (wp1-d1-gates-30.md) and the superseded time-scaling runs
(wp1-time-scaling-measured.md). Kept: every current run, the K = 5 pilots 820e04cfee7f207d and
96de8aa9cbfbd787 and the bundle 050635f1c8d62d3b the chain still reads, every ladder/0.3 instance.

## Group 4 paths (relative to ~/data/flybrain)

- animations/D1_gates/d1-gates-bcd-30-a4da1f2f5711d8d6
- animations/D1_gates/d1-gates-bcd-30-e7f636a9991e039b
- animations/E3-closedloop/20261010T134325Z
- animations/E3-closedloop/20261010T185159Z
- derived/D1_gates_bcd/a4da1f2f5711d8d6
- derived/D1_gates_bcd/bf57b5ea9e25dfb6
- derived/D1_gates_bcd/e7f636a9991e039b
- derived/E1_time_scaling/192149481a0ab6bb
- derived/E1_time_scaling/65908204c8bfaf82
- derived/closed_loop_batch/20261010T130645Z
- derived/closed_loop_batch/20261010T134325Z
- derived/closed_loop_batch/20261010T135741Z
- derived/closed_loop_batch/20261010T142045Z
- derived/closed_loop_batch/20261010T143705Z
- derived/closed_loop_batch/20261010T145054Z
- derived/closed_loop_batch/20261010T145901Z
- derived/closed_loop_batch/20261010T151618Z
- derived/closed_loop_batch/20261010T153005Z
- derived/closed_loop_batch/20261010T154134Z
- derived/closed_loop_batch/20261010T155258Z
- derived/closed_loop_batch/20261010T160425Z
- derived/closed_loop_batch/20261010T161845Z
- derived/closed_loop_batch/20261010T163535Z
- derived/closed_loop_batch/20261010T164715Z
- derived/closed_loop_batch/20261010T170008Z
- derived/closed_loop_batch/20261010T171211Z
- derived/closed_loop_batch/20261010T172422Z
- derived/closed_loop_batch/20261010T173619Z
- derived/closed_loop_batch/20261010T174812Z
- derived/closed_loop_batch/20261010T175956Z
- derived/closed_loop_batch/20261010T181215Z
- derived/closed_loop_batch/20261010T182402Z
- derived/closed_loop_batch/20261010T185159Z
- derived/closed_loop_batch/20261010T194326Z
- derived/closed_loop_drops/0aa6271d08a2d4f1
- derived/closed_loop_drops/42be05fe1c6f6ea0
- derived/closed_loop_drops/915cc2e468717660
- derived/closed_loop_scores/8a93eeb4136554b2
- derived/closed_loop_scores/bc7bbfe186ca1ee7
- derived/time_scaling/456a2b52cd1c858b
- derived/time_scaling/518197fcb09d67f4
- figures/D1_gates/d1-gates-bcd-30-a4da1f2f5711d8d6
- figures/D1_gates/d1-gates-bcd-30-cpu-dryrun-bf57b5ea9e25dfb6
- figures/D1_gates/d1-gates-bcd-30-e7f636a9991e039b
- figures/E1_time_scaling/e1-time-scaling-steps-65908204c8bfaf82
- figures/E1_time_scaling/e1-time-scaling-steps-65908204c8bfaf82-r2
- figures/E1_time_scaling/time-scaling-measured-20261010T173505
- figures/E1_time_scaling/time-scaling-measured-20261010T173607
- figures/E3_closedloop/20261010T134325Z
- figures/E3_closedloop/20261010T185159Z
- figures/E3_closedloop/drops-0aa6271d08a2d4f1
- figures/E3_closedloop/drops-42be05fe1c6f6ea0
- figures/E3_closedloop/drops-915cc2e468717660
- figures/E3_closedloop/scores-8a93eeb4136554b2
- figures/E3_closedloop/scores-bc7bbfe186ca1ee7
