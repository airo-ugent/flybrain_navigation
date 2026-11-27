#!/usr/bin/env bash
# Run the WP0 simulator spike (sim/spike/s1 to s5) in the Isaac Lab environment on the one GPU that
# polite_run made visible, log each result to MLflow, and exit 1 if any check failed.
# Launch behind the GPU gate:  scripts/polite_run.sh -t spike -- scripts/when_gpu_free.sh -f 24000 -- scripts/run_spike.sh
# The PI accepted the Omniverse licence on 2026-10-07 (docs/decisions/wp0-simulator-pair.md).
set -uo pipefail
export OMNI_KIT_ACCEPT_EULA=YES
export PATH="$HOME/.local/bin:$PATH"
PY=${ISAAC_PY:-$HOME/data/flybrain/sim/isaaclab-3.0/.venv/bin/python}
cd "$(dirname "$0")/.."
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "run_spike: no GPU visible; launch through polite_run -g or when_gpu_free" >&2; exit 2; }
results=$HOME/data/flybrain/sim/spike_results
touch "$0.start"; trap 'rm -f "$0.start"' EXIT
failed=0
run() {
  local name=$1; shift
  echo "== $(date -Is) $name: $*" >&2
  timeout 1800 "$PY" "$@"; local rc=$?
  echo "== $(date -Is) $name exit $rc" >&2
  [ $rc -eq 0 ] || failed=1
  local latest; latest=$(ls -t "$results"/*/*/result.json 2>/dev/null | head -1)
  if [ -n "$latest" ] && [ "$latest" -nt "$0.start" ]; then
    CUDA_VISIBLE_DEVICES="" uv run --frozen python -m sim.spike.log_result "$latest" || echo "== $name: logging failed" >&2
  else echo "== $name: no new result.json to log" >&2; fi
}
run s1 sim/spike/s1_headless_render.py
run s2-single sim/spike/s2_fisheye_field.py --mode single
run s2-tiled sim/spike/s2_fisheye_field.py --mode tiled
run s3-raw sim/spike/s3_urdf_import_mimic.py --no_fix
run s3-fixed sim/spike/s3_urdf_import_mimic.py
run s4-room sim/spike/s4_rtx_lidar.py --stage room
run s4-second sim/spike/s4_rtx_lidar.py --stage room --second
run s4-building sim/spike/s4_rtx_lidar.py --stage building --second
run s5 sim/spike/s5_raycast_64env.py
echo "== spike done, failed=$failed" >&2
exit $failed
