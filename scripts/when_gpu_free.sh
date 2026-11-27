#!/usr/bin/env bash
# Wait until one GPU has at least FREE_MIB free for STABLE consecutive checks, then run the command on it
# through scripts/polite_run.sh (which sets CUDA_VISIBLE_DEVICES to that card). Meant for tmux:
#   scripts/polite_run.sh -t spike -- scripts/when_gpu_free.sh -f 24000 -- scripts/run_spike.sh
# Options: -f FREE_MIB (default 24000), -s STABLE checks (default 3), -i INTERVAL seconds (default 120),
#          -c CORES, -m MEM passed on to polite_run.
set -euo pipefail
free_mib=24000; stable=3; interval=120; cores=16; mem=64G
while getopts "f:s:i:c:m:h" opt; do
  case $opt in
    f) free_mib=$OPTARG ;; s) stable=$OPTARG ;; i) interval=$OPTARG ;; c) cores=$OPTARG ;; m) mem=$OPTARG ;;
    h|*) sed -n 2,6p "$0"; exit 0 ;;
  esac
done
shift $((OPTIND - 1)); [ "${1:-}" = "--" ] && shift
[ $# -gt 0 ] || { echo "no command given" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
count=0; card=""
while :; do
  best=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1)
  idx=${best%%,*}; mib=$(echo "${best#*,}" | tr -d ' ')
  if [ "$mib" -ge "$free_mib" ] && { [ -z "$card" ] || [ "$card" = "$idx" ]; }; then
    card=$idx; count=$((count + 1))
  else
    card=""; count=0
  fi
  echo "$(date -Is) GPU $idx has ${mib} MiB free (need ${free_mib}, stable ${count}/${stable})" >&2
  [ "$count" -ge "$stable" ] && break
  sleep "$interval"
done
echo "$(date -Is) starting on GPU $card" >&2
exec "$here/polite_run.sh" -c "$cores" -m "$mem" -g "$card" -- "$@"
