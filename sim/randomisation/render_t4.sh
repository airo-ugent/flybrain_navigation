#!/usr/bin/env bash
# T4 renders of the 16-room batch (docs/decisions/wp3-degradations.md): seed 100, 16 environments, 64 spp,
# environment i in slot i as in 20261009T083448Z, so renders pair by seeds and stay texture-matched.
# T4.7-bright-cool and T4.8-heldout-textures, then the ego-motion-only re-render of every lit condition
# (T4.7-dim-warm from 20261009T125456Z and the two new ones); each batch is logged to MLflow (WP2-twin).
# Run under the GPU rules: scripts/polite_run.sh -c 6 -m 48G -g 0 -t twin-t4 -- sim/randomisation/render_t4.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMNI_KIT_ACCEPT_EULA=YES PATH=$HOME/.local/bin:$PATH
py=$HOME/data/flybrain/sim/isaaclab-3.0/.venv/bin/python
b=data/derived/twin_batches

render() {  # t1_batch arguments; prints the new run id
  timeout 1800 "$py" sim/tasks/t1_batch.py "$@" >&2
  local run; run=$(basename "$(ls -1d $b/2*/ | sort | tail -1)")
  uv run --frozen python -m sim.tasks.log_batch "$b/$run" >&2
  echo "$run"
}
episodes() { ls -1d "$b/$1/$1"-e[0-9][0-9] | sort; }

bright=$(render --num_envs 16 --seconds 30 --seed 100 --condition T4.7-bright-cool)
held=$(render --num_envs 16 --seconds 30 --seed 100 --condition T4.8-heldout-textures)
echo "T4.7-bright-cool $bright; T4.8-heldout-textures $held" >&2
for run in 20261009T125456Z "$bright" "$held"; do
  # shellcheck disable=SC2046
  ego=$(render --ego $(episodes "$run"))
  echo "ego of $run: $ego" >&2
done
