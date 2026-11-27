# WP1 record: the operating point with the front end on at the registered counts (19 per rung)

Status: **run complete, 2026-10-10 13:43:58 to 14:43:58, exit 0; the connectome and every rung fail the
rate rule, echo state fails everywhere; a smoke, not a gate decision** (sprint 14 task 1; docs/04 E1 item 4 and section
1.3; docs/05 2.5 and 4.1). Follows docs/decisions/wp1-operating-point-frontend.md (the 5-per-rung run;
read that first) and wp1-regime-19.md (the drive-only run at 19 per rung). Runs from a dirty tree on
101cb0f. **Every number here is under stand-ins for open PI decisions, a smoke**: Poisson background
(rate on the grid), band 0.5 to 5 Hz, g_fe 0.05 (30 Hz target), ties_fixed, no synapse threshold,
histamine excitatory, s = 1, units off, N3c as the type-level rung, the GPU engine step with rate-level
parity, batch 20261009T083448Z as pilot material. **Drive-alone caveat** (from the 5-per-rung run): the
Poisson drive plus the front end, with no recurrence, meet the rate criterion by themselves at 1 to 5 Hz,
so no verdict of this grid separates the network from its input.

## Sources and outputs

| Item | Value |
|---|---|
| Code | `scripts/run_regime_check.py` mode `frontend`, unchanged |
| Config | `experiments/E1_engine_gate/regime_frontend_19.yaml` (new): `regime_frontend.yaml` with run_id `e1-regime-frontend-19` and seeds 0 to 18; grid, caches, frames, g_fe, windows and rules unchanged |
| Networks | 58: identity `abdbef8fd7035e0b` and 19 each of N5, N1, N3c (ladder/0.3, ties_fixed, male-cns); the same 58 names as the drive-only grid `data/derived/E1_regime_check/2a19c51dce393345/results.yaml` (checked before launch) |
| Run | tmux `regime-fe-19`, launched as `polite_run -c 4 -m 16G -g 0 -n 10` (the log's first line; below the workstation rule's `-c 6 -m 48G`, peak RSS stayed under the 16G cap), 13:43:58 to 14:43:58, exit 0; log `$FLYBRAIN_DATA/logs/regime-fe-19.log` |
| Output | `data/derived/E1_regime_check/1c713a7a260d5662/` (results.yaml, manifest.yaml, run_card.yaml, 58 rate files); run `e1-regime-frontend-19-frontend-1c713a7a260d5662`; MLflow "E1-regime" run `7851588c32de440faf4f9cc23570680b`; figures `data/figures/E1_regime/e1-regime-frontend-19-frontend-1c713a7a260d5662/` |

## Cost

Actual 13:43:58 to 14:43:58, 60 min wall, GPU peak 0.30 GB allocated (GPU 0 had 21.0 GB free at start,
at 95% utilisation shared with another user's load). About twice the D1 note's 29 to 36 min row: 37 to 50 s
per N5 network and about 60 s per N1 network against 30 to 37 s in sprint 10, the shared card being the
likely cause.

## Results (a smoke under the stand-ins; not a gate decision)

Rule (flybrain/core/criteria.py): at least 80% of the 25 superclasses in the 0.5 to 5 Hz band and under 1%
of neurons above 100 Hz; a rung passes with 18 of 19 instances (90%). All numbers from
`data/derived/E1_regime_check/1c713a7a260d5662/results.yaml`.

| Network | Passing | Best point (gain mV, rate Hz): in band, % above 100 Hz | Echo state | Neurons at the drive-alone rate (best point) |
|---|---|---|---|---|
| Drive alone (no recurrence) | passes at 1, 2, 3, 5 Hz (gain 0.06875) | 1 Hz: 23 of 25, 0.83% | passes (trivially) | n/a |
| Connectome (identity `abdbef8fd7035e0b`) | fails | 0.06875, 1: 19 of 25, 1.64% | False | 90.8% |
| N5 | 15 of 19 (rule 18): fails | 0.06875, 1 for the 15 passes: 20 or 21 of 25, 0.97 to 0.99%; the 4 failures best at 0.5 or 1 Hz with 13 to 19 in band | 0 of 19 | 91.1 to 92.1% |
| N1 | 0 of 19 | 0.06875, 1 (one at 2): 18 to 21 of 25, 1.07 to 1.19% | 0 of 19 | 88.7 to 90.9% |
| N3c | 0 of 19 | 0.06875, 1 (one at 2): 18 to 20 of 25, 1.62 to 1.70% | 0 of 19 | 89.4 to 90.2% |

Echo state passes at none of the grid points of any of the 58 networks (echo_points_passing 0 everywhere).
N1 and N3c reach the in-band share at many best points (20 of 25 is the 80% line) and fail on the share
above 100 Hz; the connectome fails on both.

**Drive-alone caveat, beside the N5 count**: every one of the 15 passing N5 instances passes only at gain
0.06875 mV and 1 Hz, a point where the drive plus front end alone pass (23 of 25 in band), and 91 to 92% of
their neurons sit at the drive-alone rate there. The N5 pass count therefore does not separate the network
from its input.

Against the earlier runs: the drive-only grid at 19 per rung (`2a19c51dce393345`, wp1-regime-19.md) passed
19 of 19 in every rung with echo state N5 19 of 19; the front-end run at 5 per rung
(wp1-operating-point-frontend.md) had N5 2 of 5, N1 0 of 5, N3c 0 of 5. With the front end on, the 19-seed
run keeps the 5-per-rung picture: the connectome, N1 and N3c fail, N5 passes more often (15 of 19) but
below the rule and only where the drive alone passes. The 58 network names equal the drive-only grid's
(set equality checked).

## Reproduce

```bash
export PATH=$HOME/.local/bin:$PATH
scripts/polite_run.sh -c 6 -m 48G -g 0 -t regime-fe-19 -- uv run --frozen --extra frontend python -I \
    scripts/run_regime_check.py frontend --config experiments/E1_engine_gate/regime_frontend_19.yaml
```

The run itself was launched with `-c 4 -m 16G -n 10` (see Sources); the command above follows the
workstation rule.
