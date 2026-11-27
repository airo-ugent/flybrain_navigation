# E1: engine, Shiu replication and D1 circuit-validation gate

Protocol: [docs/04 section 2, E1](../../docs/04-experiment-protocols.md#e1-engine-shiu-replication-and-d1-circuit-validation-gate).
Pass criteria, sample sizes and the D1 gate are defined there and nowhere else. Code layout follows
[docs/06](../../docs/06-repo-blueprint.md), and versions are in [docs/02](../../docs/02-materials.md).

## Configs

| File | What | Schema |
|---|---|---|
| `shiu_v783_brian2.yaml` | E1 item 1: Shiu et al. 2024 on FlyWire v783 with the Brian2 reference at dt 0.1 ms on CPU. Sugar-sensing GRNs (right) driven at 200 Hz, read out at MN9. 5 trials of 1 s (smoke); `full_trials: true` or `--full` gives the 30 trials of docs/04 | `flybrain.config.E1ShiuConfig` |

## Running

```bash
export PATH=$HOME/.local/bin:$PATH
# dry run: first condition, 1 trial of 50 ms, 1 worker, logs to MLflow experiment "E1-dryrun"
scripts/polite_run.sh -c 16 -m 96G -- uv run --frozen python -I scripts/run_e1_shiu.py \
    --config experiments/E1_engine_gate/shiu_v783_brian2.yaml --dry-run
# the run, detached (log in ~/data/flybrain/logs/e1-shiu.log)
scripts/polite_run.sh -c 16 -m 96G -t e1-shiu -- uv run --frozen python -I scripts/run_e1_shiu.py \
    --config experiments/E1_engine_gate/shiu_v783_brian2.yaml [--full] [--conditions NAME ...]
```

`scripts/run_e1_shiu.py` loads FlyWire v783 through `flybrain.connectome.flywire`, once per sign rule:
`load_flywire(signs="docs05")` for `sign_source: loader` and `load_flywire(signs="shiu")` for
`sign_source: shiu_table`; the two graphs are checked to share neurons and edges. Each trial starts
from rest and runs in its own process, as Shiu's `run_exp` does. Trial k of every condition uses seed
`seed * 1000 + k`, so conditions share random numbers. Outputs:

- `data/derived/E1_engine_gate/<run_id>_<timestamp>/` holds `results.yaml`, `run_card.yaml` and
  `<condition>_counts.npz` (spike counts per trial and neuron, with the root ids and seeds). Nothing
  here goes into git.
- In MLflow (`data/mlruns/mlflow.db`, experiment `E1`): run-card tags, params, readout rates per
  condition, and the config, run card and results as artifacts.
- `data/figures/E1_engine_gate/<run_id>_<timestamp>/` (light and dark PNG and SVG; also MLflow
  `figures/`): `outcome_MN9_L` (trial rates per condition against the Shiu repository's example output
  `results/example/sugarR.parquet`, v630, 30 trials, 93.27 Hz mean, drawn with its own per-trial 95%
  interval; not a value printed in the paper), `rate_histogram_<condition>` (the docs/04 E1 100 Hz line,
  reference only; the 20 Poisson-driven GRNs are stacked apart and left out of the share above 100 Hz),
  `rates_by_superclass_<condition>` (FlyWire annotation superclasses, "unknown" where none and not
  counted in the in-band share; the 0.5 to 5 Hz band is shown for reference only). Neither prints a
  verdict: the docs/04 E1 item 4 regime check runs over the gain-drive grid under the D1 stimuli at the
  matched operating point, not on this sugar drive. Redrawn every `--figure-every` (5) trials of a
  condition; `--redraw <run dir>` redraws them from the saved counts without simulating (movies are not
  redrawn: the spike events are not saved).
- `data/animations/E1_engine_gate/<run_id>_<timestamp>/activity_<condition>.mp4` (also MLflow
  `animations/`): trial 0, first `--movie-ms` (500) ms at 1/`--slowdown` (20) speed, so 10 s; neurons
  that spike, grouped by superclass, the driven sugar GRNs as their own group; the legend gives
  spiking neurons against group size, the rate panel is per spiking neuron. Published in parts while it renders.
- `run_id` is `e1-shiu-v783-brian2`; a `--full` run is named `<run_id>-full` (a dry run `-dryrun`) in
  MLflow and in the directory names. `--out <dir>` replaces the `data/derived/E1_engine_gate/<run>` output
  directory (used for scratch dry runs); figures still go under `data/figures/E1_engine_gate/`, in a
  directory named after the `--out` basename. Runs before 2026-10-07 12:30 carry the old id
  `e1-shiu-v783-brian2-smoke` and were made on a dirty tree; rerun from a clean commit to register.

## Conditions and what they compare

- `sugarR_200Hz_loader`: signs from our loader (per-neuron transmitter calls, docs/05 rule).
- `sugarR_200Hz_shiu`: the same graph with Shiu's presynaptic signs (`Connectivity_783.parquet`, column
  `Excitatory`). These differ for 5,978 neurons (`neurons_with_sign_differing_from_docs05` in the
  registered full run's `results.yaml`).
- Reference: the Shiu repository's example output `results/example/sugarR.parquet` (v630, 30 trials, sugar
  GRNs at 200 Hz) at the pinned commit. Neurons are matched by root id, so ids that changed between v630
  and v783 drop out. The comparison is descriptive, not a docs/04 criterion.

## Known gaps (v630 ids on v783)

- 1 of the 21 sugar GRN ids (720575940620900446) is not in v783, so 20 are driven.
- The right MN9 id (720575940645521262) is not in v783, so only the left MN9 (720575940660219265, the
  Figure 1 readout) is reported.
- Mapping v630 to v783 ids needs the FlyWire root-id lineage, which we do not have offline.
- The registered full run `e1-shiu-v783-brian2-full_20261007T124140` has config hash `08c337e4...`, which
  its own run card's config block reproduces but the current `shiu_v783_brian2.yaml` does not (it gives
  `0e29b94a...` with `full_trials: true`): commit 8b5bb62 moved `sugarR_200Hz_shiu` to the first condition
  after the run. The condition set is the same; only the order differs. A rerun from a clean tree would
  bring card and YAML back into agreement.

## Not yet covered (docs/04 E1)

- "Fraction reproduced on v783 >= 0.85" needs the full list of Shiu predictions, which we do not have
  yet.
- GeNN and `torch_csr` on v783, dt parity at 1 ms on FlyWire, items 2 to 6, and gates (a) to (f).
