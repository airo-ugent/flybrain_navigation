# How the status page is kept current

- The page (127.0.0.1:5001) is `scripts/status_page.py`, run every 60 s in the tmux window `status:gen` (started by `scripts/dashboard.sh`); it writes `~/data/flybrain/status/index.html` and serves `data/figures` as `figures/`, `data/animations` as `animations/`, `docs/status/diagrams` as `diagrams/`.
- The PI view at the top comes from `docs/status/dashboard.yaml` (JSON written as YAML, full-line `#` comments only, no trailing commas); its header comment lists every key.
- The orchestrator rewrites `dashboard.yaml` at every sprint close and each evening: `updated`, `headline`, `changed` (newest first, 4 at most), the `results` rows, `publish`, `decisions_pending`, `next`; `how_to_read` only when the plan's test or the publish conditions change.
- Every number in it is copied from a record under `docs/decisions/` (named in the row's `record`), never typed from memory; every number is a smoke until the registration note is filed.
- Key figures: `scripts/pi_figures.py` draws the eight message figures into `data/figures/pi/<name>.png`; rerun it (`uv run --frozen python -I scripts/pi_figures.py`) after any run that changes a number one of them shows.
- When a figure changes, update its card in `figures` (caption, status and the three readings: see, judge, means) in the same edit, so the picture and its reading agree; the caption is the figure's title verbatim (the finding is stated once), and colour words and numbers in `see` and `judge` match the plot; results rows whose `reading` names that figure's path follow automatically.
- Check before leaving it: `python3 -c "import sys; sys.path.insert(0, 'scripts'); import status_page as s; s.load_dashboard()"` must parse, and `python3 scripts/status_page.py --once` must render.
- After a change to `status_page.py` itself, restart the generator: `tmux respawn-window -k -t status:gen` (or `scripts/dashboard.sh stop` then `start`); a change to `dashboard.yaml` or a figure needs no restart.
- The page reloads every 60 s in the browser, but not while a figure or record overlay is open.
