#!/usr/bin/env bash
# Run a command under per-user resource caps so it cannot crowd out other users of the workstation.
# Usage: scripts/polite_run.sh [-c CORES] [-m MEM] [-g GPU|none] [-n NICE] [-t NAME] -- command args...
# Defaults: 16 cores, 64G memory, no GPU, nice 10. Caps are a systemd user scope (cgroup v2), no sudo.
# -t NAME runs the command detached in tmux session NAME (survives an SSH drop), with stdout and stderr
# in $FLYBRAIN_DATA/logs/NAME.log; follow with `tmux attach -t NAME` or `tail -f` on the log.
set -euo pipefail
cores=16; mem=64G; gpu=none; nice_level=10; session=""
while getopts "c:m:g:n:t:h" opt; do
  case $opt in
    c) cores=$OPTARG ;; m) mem=$OPTARG ;; g) gpu=$OPTARG ;; n) nice_level=$OPTARG ;; t) session=$OPTARG ;;
    h|*) sed -n 2,6p "$0"; exit 0 ;;
  esac
done
shift $((OPTIND - 1))
[ "${1:-}" = "--" ] && shift
[ $# -gt 0 ] || { echo "no command given" >&2; exit 2; }

if [ -n "$session" ]; then
  logdir=${FLYBRAIN_DATA:-$HOME/data/flybrain}/logs; mkdir -p "$logdir"
  log=$logdir/$session.log
  if tmux has-session -t "$session" 2>/dev/null; then echo "tmux session $session already exists" >&2; exit 1; fi
  printf -v cmd '%q ' "$0" -c "$cores" -m "$mem" -g "$gpu" -n "$nice_level" -- "$@"
  tmux new-session -d -s "$session" -c "$PWD" \
    "echo \"[$(date -Is)] start: $cmd\" >> $log; $cmd 2>&1 | tee -a $log; echo \"[\$(date -Is)] exit \${PIPESTATUS[0]}\" >> $log; sleep 3600"
  echo "started tmux session $session; log: $log" >&2
  exit 0
fi

if [ "$gpu" = none ]; then
  export CUDA_VISIBLE_DEVICES=""
else
  export CUDA_VISIBLE_DEVICES="$gpu"
  free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$gpu")
  echo "polite_run: GPU $gpu has ${free_mib} MiB free" >&2
fi
export OMP_NUM_THREADS=$cores MKL_NUM_THREADS=$cores OPENBLAS_NUM_THREADS=$cores NUMEXPR_MAX_THREADS=$cores
quota=$((cores * 100))%
echo "polite_run: CPUQuota=$quota MemoryMax=$mem nice=$nice_level GPU=${gpu}" >&2
exec systemd-run --user --scope --quiet \
  -p CPUQuota="$quota" -p MemoryMax="$mem" -p MemorySwapMax=0 \
  -- nice -n "$nice_level" "$@"
