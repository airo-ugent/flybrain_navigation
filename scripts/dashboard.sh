#!/usr/bin/env bash
# Start (or attach to) the dashboards, each in a tmux session:
#   dash    MLflow UI on 127.0.0.1:5000 (experiment runs)
#   status  self-updating status page on 127.0.0.1:5001 (workflow agents, jobs, logs, MLflow, git, load)
# From the laptop:  ssh -N -L 5000:localhost:5000 -L 5001:localhost:5001 mammoet
#                   then open http://localhost:5001 and http://localhost:5000
# Machine load from the laptop: ssh -t mammoet btop   (or nvtop for the GPUs)
set -euo pipefail
port=${MLFLOW_PORT:-5000}
sport=${STATUS_PORT:-5001}
data=${FLYBRAIN_DATA:-$HOME/data/flybrain}
store=$data/mlruns
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$store" "$data/status"
case "${1:-start}" in
  start)
    if tmux has-session -t dash 2>/dev/null; then echo "MLflow already running (tmux session dash)"; else
      tmux new-session -d -s dash -n mlflow \
        "cd $HOME && exec uvx --from mlflow==3.17.0 mlflow ui --host 127.0.0.1 --port $port --backend-store-uri sqlite:///$store/mlflow.db --default-artifact-root $store/artifacts"
      echo "MLflow UI starting on 127.0.0.1:$port (tmux session dash)"; fi
    if tmux has-session -t status 2>/dev/null; then echo "status page already running (tmux session status)"; else
      tmux new-session -d -s status -n gen "cd $data/status && exec python3 $here/status_page.py"
      tmux new-window -t status -n http "cd $data/status && exec python3 -m http.server $sport --bind 127.0.0.1"
      echo "status page on 127.0.0.1:$sport (tmux session status)"; fi
    echo "tunnel: ssh -N -L $port:localhost:$port -L $sport:localhost:$sport mammoet"
    ;;
  stop)  tmux kill-session -t dash 2>/dev/null; tmux kill-session -t status 2>/dev/null; echo "stopped" ;;
  status) for s in dash status; do tmux has-session -t $s 2>/dev/null && echo "$s running" || echo "$s stopped"; done; ss -tln | grep -E ":$port |:$sport " || true ;;
  attach) tmux attach -t "${2:-dash}" ;;
  *) echo "usage: $0 [start|stop|status|attach]"; exit 2 ;;
esac
