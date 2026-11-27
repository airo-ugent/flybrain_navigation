#!/usr/bin/env python3
"""Regenerate a self-updating status page for the flybrain work on this workstation.

Writes $FLYBRAIN_DATA/status/index.html every INTERVAL seconds (default 60) from: the latest Claude Code
workflow journal (agent labels, phases, results), tmux sessions, the tails of ~/data/flybrain/logs/*.log,
MLflow runs in the sqlite store, git state, the progress board and machine load. Served by
scripts/dashboard.sh on 127.0.0.1:5001; standard library only.
"""

import glob
import html
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

DATA = Path(os.environ.get("FLYBRAIN_DATA", Path.home() / "data" / "flybrain"))
REPO = Path(os.environ.get("FLYBRAIN_REPO", Path.home() / "code" / "flybrain_navigation"))
OUT = DATA / "status" / "index.html"
PROJECTS = Path.home() / ".claude" / "projects"


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as exc:
        return f"(failed: {exc})"


def esc(s):
    return html.escape(str(s))


def section(title, body):
    return f"<section><h2>{esc(title)}</h2>{body}</section>"


def table(headers, rows):
    h = "".join(f"<th>{esc(x)}</th>" for x in headers)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return (
        f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>" if rows else "<p class=muted>none</p>"
    )


def workflow_section():
    journals = sorted(PROJECTS.glob("*/*/subagents/workflows/*/journal.jsonl"), key=os.path.getmtime)
    if not journals:
        return "<p class=muted>no workflow has run yet</p>"
    out = []
    for j in journals[-2:][::-1]:
        agents = {}
        order = []
        finished = False
        for line in j.read_text(errors="replace").splitlines():
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = ev.get("type")
            if t == "started":
                key = ev.get("agentId") or ev.get("key")
                agents[key] = {
                    "label": ev.get("label", "?"),
                    "phase": ev.get("phase", ""),
                    "state": "running",
                    "note": "",
                }
                order.append(key)
            elif t == "result":
                key = ev.get("agentId") or ev.get("key")
                r = ev.get("result")
                a = agents.setdefault(
                    key,
                    {"label": ev.get("label", "?"), "phase": ev.get("phase", ""), "state": "", "note": ""},
                )
                if r is None:
                    a["state"], a["note"] = "no result", ""
                elif isinstance(r, dict):
                    a["state"] = r.get("status") or r.get("verdict") or "done"
                    a["note"] = r.get("summary") or r.get("notes") or ""
                    if r.get("blockers"):
                        a["note"] += " | blockers: " + "; ".join(r["blockers"])
                else:
                    a["state"], a["note"] = "done", str(r)[:300]
            elif t in ("completed", "finished", "done"):
                finished = True
        age = time.time() - os.path.getmtime(j)
        state = "finished" if finished else ("active" if age < 900 else f"quiet for {int(age // 60)} min")
        rows = [
            [
                esc(agents[k]["phase"]),
                esc(agents[k]["label"]),
                f"<span class='st st-{re.sub('[^a-z]', '', agents[k]['state'].lower())}'>{esc(agents[k]['state'])}</span>",
                esc(agents[k]["note"][:400]),
            ]
            for k in order
        ]
        out.append(
            f"<h3>{esc(j.parent.name)} <span class=muted>({state}, last event {datetime.fromtimestamp(os.path.getmtime(j)):%H:%M:%S})</span></h3>"
            + table(["phase", "agent", "state", "summary"], rows)
        )
    return "".join(out)


def tmux_section():
    rows = [[esc(l)] for l in sh("tmux ls 2>/dev/null").splitlines()]
    return table(["tmux session"], rows)


def logs_section():
    out = []
    for f in sorted(glob.glob(str(DATA / "logs" / "*.log")), key=os.path.getmtime, reverse=True)[:8]:
        tail = sh(f"tail -n 12 {f}")
        age = int(time.time() - os.path.getmtime(f))
        out.append(
            f"<details open><summary>{esc(Path(f).name)} <span class=muted>updated {age} s ago</span></summary><pre>{esc(tail)}</pre></details>"
        )
    return "".join(out) or "<p class=muted>no logs</p>"


def media_section(sub, exts, limit, media, empty):
    """Newest files of the given extensions under $FLYBRAIN_DATA/<sub> (served through status/<sub>)."""
    files = [f for e in exts for f in glob.glob(str(DATA / sub / "**" / f"*.{e}"), recursive=True)]
    files = sorted(files, key=os.path.getmtime, reverse=True)[:limit]
    if not files:
        return f"<p class=muted>{empty}</p>"
    cards = []
    for f in files:
        rel = esc(os.path.relpath(f, DATA / sub))
        age = int((time.time() - os.path.getmtime(f)) / 60)
        src = f"{sub}/{rel}?t={int(os.path.getmtime(f))}"
        cards.append(
            f"<figure>{media.format(rel=rel, src=src)}<figcaption>{rel} <span class=muted>{age} min ago</span></figcaption></figure>"
        )
    return "<div class=grid>" + "".join(cards) + "</div>"


def figures_section():
    return media_section(
        "figures",
        ("png", "svg"),
        12,
        "<a href='figures/{rel}'><img src='{src}' alt='{rel}' loading=lazy></a>",
        "no figures yet: experiments write PNG or SVG files under data/figures/&lt;experiment&gt;/&lt;run&gt;/",
    )


def animations_section():
    return media_section(
        "animations",
        ("mp4", "webm"),
        6,
        "<video controls muted loop preload=metadata src='{src}'></video>",
        "no animations yet: experiments write MP4 (H.264) or WebM files under data/animations/&lt;experiment&gt;/&lt;run&gt;/",
    )


def mlflow_section():
    """Latest runs, and the review queue: runs without a pi_review tag (set it in the MLflow UI)."""
    db = DATA / "mlruns" / "mlflow.db"
    if not db.exists():
        return "<p class=muted>no MLflow store yet</p>"
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        runs = con.execute(
            "select r.run_uuid, e.name, r.name, r.status, r.start_time from runs r join experiments e on r.experiment_id=e.experiment_id where r.lifecycle_stage='active' order by r.start_time desc limit 20"
        ).fetchall()
        rows, queue = [], []
        for uuid, exp, name, status, start in runs:
            tags = dict(con.execute("select key, value from tags where run_uuid=?", (uuid,)).fetchall())
            metrics = con.execute(
                "select key, value from latest_metrics where run_uuid=? order by key limit 6", (uuid,)
            ).fetchall()
            m = ", ".join(f"{k}={v:.4g}" for k, v in metrics)
            st = datetime.fromtimestamp(start / 1000).strftime("%m-%d %H:%M") if start else ""
            review = tags.get("pi_review", "")
            note = tags.get("pi_note", "")
            link = f"<a href='http://localhost:5000/#/experiments/?runUuid={uuid}'>{esc(name)}</a>"
            rows.append(
                [
                    esc(exp),
                    link,
                    esc(status),
                    st,
                    esc(m),
                    f"<b>{esc(review)}</b> {esc(note)}"
                    if review
                    else "<span class=muted>not reviewed</span>",
                ]
            )
            if not review and status == "FINISHED":
                queue.append(f"{esc(exp)} / {esc(name)} ({st})")
        con.close()
        q = (
            "<p><b>Review queue</b> (finished runs without a <code>pi_review</code> tag): "
            + ("; ".join(queue) if queue else "empty")
            + "</p>"
        )
        q += "<p class=muted>To judge a run: open it in MLflow, add tag <code>pi_review</code> = ok, redo or discuss, and optionally <code>pi_note</code>. The orchestrator reads these before the next sprint.</p>"
        return q + table(["experiment", "run", "status", "start", "latest metrics", "PI review"], rows)
    except Exception as exc:
        return f"<p class=muted>MLflow store unreadable: {esc(exc)}</p>"


def git_section():
    branch = sh(f"git -C {REPO} rev-parse --abbrev-ref HEAD")
    dirty = sh(f"git -C {REPO} status --porcelain | wc -l")
    log = sh(f"git -C {REPO} log --oneline -8")
    return f"<p>branch <code>{esc(branch)}</code>, {esc(dirty)} uncommitted paths</p><pre>{esc(log)}</pre>"


def machine_section():
    load = sh("cut -d' ' -f1-3 /proc/loadavg")
    mem = sh('free -g | awk \'/Mem:/ {print $7" GB available of "$2" GB"}\'')
    disk = sh(f'df -h {DATA} | awk \'NR==2 {{print $4" free of "$2" on "$1}}\'')
    gpu = sh("nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader")
    mine = sh(
        'nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | while IFS=, read p m; do u=$(ps -o user= -p $p 2>/dev/null); [ "$u" = "$USER" ] && echo "pid $p:$m"; done'
    )
    me = sh("ps -u $USER -o pcpu= | awk '{s+=$1} END {printf \"%.0f%% CPU (of 6400%%)\", s}'")
    return table(
        ["item", "value"],
        [
            ["load (1, 5, 15 min)", esc(load)],
            ["memory", esc(mem)],
            ["disk", esc(disk)],
            ["GPUs (all users)", f"<pre>{esc(gpu)}</pre>"],
            ["our GPU processes", esc(mine or "none")],
            ["our CPU use", esc(me)],
        ],
    )


def media_html(caption, path):
    """A figure or movie line of the markdown: ![caption](figures/... | animations/...)."""
    src = f"{path}?t={int(time.time() // 3600)}"
    body = (
        f"<video controls muted loop preload=metadata src='{src}'></video>"
        if path.endswith((".mp4", ".webm"))
        else f"<a href='{path}'><img src='{src}' alt='{esc(caption)}' loading=lazy></a>"
    )
    return f"<figure>{body}<figcaption>{inline(caption)}</figcaption></figure>"


def join_paragraphs(md):
    """Join wrapped lines into one line per paragraph or list item, so bold spanning a line break renders."""
    out, open_ = [], False  # open_: the last line is prose or a list item that a wrapped line may continue
    for line in md.splitlines():
        text = line.strip()
        structural = not text or re.match(r"^(#|\||- |\* |!\[|```|\d+\. )", text)
        if open_ and not structural:
            out[-1] += " " + text
            continue
        out.append(line)
        open_ = bool(text) and not re.match(r"^(#|\||!\[|```)", text)
    return out


def md_to_html(md):
    out, in_table, in_list, in_grid = [], False, False, False
    for line in join_paragraphs(md):
        m = re.match(r"^!\[(.*?)\]\((figures/\S+|animations/\S+|diagrams/\S+)\)$", line)
        if m:
            if not in_grid:
                out.append("<div class=grid>")
                in_grid = True
            out.append(media_html(m.group(1), m.group(2)))
            continue
        if in_grid:
            out.append("</div>")
            in_grid = False
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(re.fullmatch(r"-+", c) for c in cells):
                continue
            tag = "th" if not in_table else "td"
            if not in_table:
                out.append("<table>")
                in_table = True
            out.append("<tr>" + "".join(f"<{tag}>{inline(c)}</{tag}>" for c in cells) + "</tr>")
            continue
        if in_table:
            out.append("</table>")
            in_table = False
        if line.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{inline(line[2:])}</li>")
            continue
        if in_list:
            out.append("</ul>")
            in_list = False
        m = re.match(r"^(#+) (.*)", line)
        if m:
            n = min(len(m.group(1)) + 1, 4)
            out.append(f"<h{n}>{inline(m.group(2))}</h{n}>")
        elif line.strip():
            out.append(f"<p>{inline(line)}</p>")
    if in_table:
        out.append("</table>")
    if in_list:
        out.append("</ul>")
    if in_grid:
        out.append("</div>")
    return "\n".join(out)


def inline(s):
    s = esc(s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    return s


def infographic_section():
    p = REPO / "docs" / "status" / "diagrams" / "infographic.svg"
    if not p.exists():
        return "<p class=muted>no infographic yet</p>"
    src = f"diagrams/infographic.svg?t={int(os.path.getmtime(p))}"
    return f"<details id=d-infographic><summary>The experiment on one page <span class=muted>(infographic; click to expand)</span></summary><figure><a href='diagrams/infographic.svg'><img src='{src}' alt='Infographic: the experiment on one page' style='width:100%'></a></figure></details>"


def pi_report_section():
    p = REPO / "docs" / "status" / "pi-report.md"
    if not p.exists():
        return "<p class=muted>no report yet</p>"
    age = int((time.time() - os.path.getmtime(p)) / 3600)
    md = p.read_text()
    return f"<details id=d-pireport><summary><span class=muted>docs/status/pi-report.md, updated {age} h ago; click for the full report.</span> {first_paragraph(md)}</summary>{md_to_html(md)}</details>"


def qualitative_section():
    p = REPO / "docs" / "status" / "qualitative-overview.md"
    if not p.exists():
        return "<p class=muted>no qualitative overview yet</p>"
    age = int((time.time() - os.path.getmtime(p)) / 3600)
    return f"<details id=d-overview><summary>docs/status/qualitative-overview.md <span class=muted>updated {age} h ago; click to expand</span></summary>{md_to_html(p.read_text())}</details>"


def weekend_summary_section():
    p = REPO / "docs" / "status" / "weekend-summary.md"
    if not p.exists():
        return "<p class=muted>no weekend summary yet</p>"
    age = int((time.time() - os.path.getmtime(p)) / 3600)
    return f"<details><summary>docs/status/weekend-summary.md <span class=muted>updated {age} h ago</span></summary>{md_to_html(p.read_text())}</details>"


def d1_note_section():
    p = REPO / "docs" / "decisions" / "d1-note-draft.md"
    if not p.exists():
        return "<p class=muted>no D1 note draft yet</p>"
    age = int((time.time() - os.path.getmtime(p)) / 3600)
    return f"<details><summary>docs/decisions/d1-note-draft.md <span class=muted>updated {age} h ago; click to expand</span></summary>{md_to_html(p.read_text())}</details>"


def progress_section():
    p = REPO / "docs" / "status" / "progress.md"
    return md_to_html(p.read_text()) if p.exists() else "<p class=muted>no progress board</p>"


# ---------------------------------------------------------------- the PI view (docs/status/dashboard.yaml)

DASHBOARD = REPO / "docs" / "status" / "dashboard.yaml"
STATUS = {  # status word -> (badge text, css class); the text carries the meaning, the colour repeats it
    "pass": ("PASS", "b-pass"),
    "provisional": ("PROVISIONAL", "b-prov"),
    "fail": ("FAIL", "b-fail"),
    "open": ("OPEN", "b-open"),
    "not_run": ("NOT RUN", "b-grey"),
    "set_aside": ("SET ASIDE", "b-grey"),
}
SMOKE_LINE = "Every number on this page is a smoke until the registration note is filed."


def load_dashboard():
    """dashboard.yaml is JSON written as YAML: full-line # comments dropped, then json (standard library only)."""
    text = DASHBOARD.read_text()
    return json.loads("\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#")))


def badge(status):
    text, cls = STATUS.get(str(status), (str(status).upper() or "?", "b-grey"))
    return f"<span class='badge {cls}'>{esc(text)}</span>"


def served(path):
    """True when a figures/, animations/ or diagrams/ path exists behind the page's symlinks."""
    head, _, rest = str(path).partition("/")
    base = {
        "figures": DATA / "figures",
        "animations": DATA / "animations",
        "diagrams": REPO / "docs" / "status" / "diagrams",
    }
    return head in base and ".." not in rest and (base[head] / rest).is_file()


READING = (("see", "What you see"), ("judge", "How to judge it"), ("means", "What it means"))


def reading_html(r):
    """The three readings of a figure ({see, judge, means}) as labelled lines; empty when there are none."""
    if not isinstance(r, dict) or not any(r.get(k) for k, _ in READING):
        return ""
    return (
        "<dl class=reading>"
        + "".join(f"<dt>{lab}</dt><dd>{esc(r[k])}</dd>" for k, lab in READING if r.get(k))
        + "</dl>"
    )


def overlay(oid, title, body):
    """A CSS-only viewer: shown while the URL fragment is #oid; the page does not reload while it is open."""
    return (
        f"<div class=ov id='{oid}'><div class=ov-box><div class=ov-bar><b>{esc(title)}</b>"
        f"<a class=ov-x href='#_'>close &times;</a></div>{body}</div></div>"
    )


def ago(iso):
    try:
        t = datetime.fromisoformat(iso)
        h = (
            (datetime.now(t.tzinfo) - t).total_seconds() / 3600
            if t.tzinfo
            else (datetime.now() - t).total_seconds() / 3600
        )
    except (TypeError, ValueError):
        return "", False
    return (f"{int(h * 60)} min ago" if h < 1 else f"{h:.0f} h ago"), h > 14


def pi_dashboard_section():
    if not DASHBOARD.exists():
        return section("PI dashboard", f"<p class=muted>no {esc(DASHBOARD.relative_to(REPO))} yet</p>")
    try:
        d = load_dashboard()
    except Exception as exc:
        return section(
            "PI dashboard", f"<p class=bad>docs/status/dashboard.yaml does not parse: {esc(exc)}</p>"
        )
    overlays, records = [], {}

    keyfigs = [f for f in d.get("figures", [])[:8] if isinstance(f, dict)]
    by_path = {f.get("path"): f for f in keyfigs}

    def fig_overlay(path, reading=None, title=None):
        """The overlay id for a served figure (the image, then its reading), or None when the file is missing."""
        if not path or not served(path):
            return None
        oid = f"v-f{len(overlays)}"
        src = f"{esc(path)}?t={int(time.time() // 3600)}"
        media = (
            f"<video controls muted loop preload=metadata src='{src}'></video>"
            if path.endswith((".mp4", ".webm"))
            else f"<img src='{src}' alt='{esc(title or path)}' loading=lazy>"
        )
        overlays.append(
            overlay(
                oid,
                title or path,
                f"{media}{reading_html(reading)}<p class=muted><a href='{esc(path)}'>open the file alone</a> <code>{esc(path)}</code></p>",
            )
        )
        return oid

    def row_reading(r):
        """A row's reading: its own {see, judge, means}, or a key figure's when it names that figure's path."""
        x = r.get("reading")
        if isinstance(x, str):
            return {k: by_path.get(x, {}).get(k) for k, _ in READING}
        return x

    def fig_link(path, label="figure", reading=None, title=None):
        if not path:
            return "<span class=muted>none</span>"
        oid = fig_overlay(path, reading, title)
        if not oid:
            return f"<span class=muted title='{esc(path)}'>{esc(label)} missing</span>"
        return f"<a href='#{oid}'>{esc(label)}</a>"

    def rec_link(path):
        if not path:
            return "<span class=muted>none</span>"
        p = REPO / path
        name = Path(path).stem
        if not (path.startswith("docs/") and ".." not in path and p.is_file()):
            return f"<span class=muted title='{esc(path)}'>{esc(name)} (missing)</span>"
        if path not in records:
            records[path] = f"v-r{len(records)}"
            overlays.append(overlay(records[path], path, md_to_html(p.read_text())))
        return f"<a href='#{records[path]}' title='{esc(path)}'>{esc(name)}</a>"

    counts = {}
    for r in d.get("results", []):
        counts[r.get("status")] = counts.get(r.get("status"), 0) + 1
    pending = d.get("decisions_pending") or []
    digest = (
        "<div class=digest><p><b>Rows:</b> "
        + ", ".join(
            f"{badge(s)} {n}"
            for s, n in sorted(
                counts.items(), key=lambda kv: list(STATUS).index(kv[0]) if kv[0] in STATUS else 99
            )
        )
        + "</p><p><b>For you:</b> "
        + (
            f"<a href='#s-decisions'>{len(pending)} decision{'s' if len(pending) != 1 else ''} pending</a>; first: {esc(pending[0].get('short') or pending[0].get('question', ''))}"
            if pending
            else "nothing pending"
        )
        + "</p><p><b>Papers:</b> "
        + "; ".join(
            f"<a href='#s-publish'>{esc(k)}</a> {esc(p.get('brief') or p.get('verdict', '').split(':')[0])}"
            for k, p in (d.get("publish") or {}).items()
        )
        + "</p></div>"
    )
    when, stale = ago(d.get("updated", ""))
    head = (
        "<div class=strip>"
        f"<div class=meta><span>Updated <b>{esc(d.get('updated', '?'))}</b> <span class={'bad' if stale else 'muted'}>({esc(when)}{', stale: over 14 h' if stale else ''})</span></span>"
        f"<span>Sprint <b>{esc(d.get('sprint', '?'))}</b></span></div>"
        f"<p class=headline>{esc(d.get('headline', ''))}</p>"
        f"<p class=smoke>{esc(SMOKE_LINE)} Nothing here is registered yet, so nothing is a result.</p>{digest}</div>"
    )
    changed = "".join(f"<li>{esc(x)}</li>" for x in d.get("changed", [])[:4])
    legend = (
        "<p class=legend>Badges: "
        + " ".join(badge(s) for s in STATUS)
        + " (grey: not run, or set aside by a decision)</p>"
    )
    rows = []
    for r in d.get("results", []):
        rows.append(
            f"<tr><td class=c-st>{badge(r.get('status'))}</td><td class=c-what>{esc(r.get('what', ''))}"
            f"<span class=date>{esc(r.get('date', ''))}</span></td><td class=c-num><code>{esc(r.get('number', ''))}</code></td>"
            f"<td class=c-mean>{esc(r.get('meaning', ''))}</td>"
            f"<td class=c-links>{fig_link(r.get('figure'), 'figure', row_reading(r), r.get('what'))}"
            + (f"<br>{fig_link(r['detail'], 'run figure')}" if r.get("detail") else "")
            + f"<br>{rec_link(r.get('record'))}"
            + "".join(f"<br><span class=muted>also</span> {rec_link(x)}" for x in r.get("also") or [])
            + "</td></tr>"
        )
    results = (
        legend
        + "<table class=results><thead><tr><th>Status</th><th>What</th><th>Number</th><th>What it means</th><th>Figure, record</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )
    cards = []
    for name, p in (d.get("publish") or {}).items():
        items = "".join(
            f"<li>{badge(i.get('status'))} <span>{esc(i.get('item', ''))}"
            + (f" <span class=muted>({esc(i.get('note'))})</span>" if i.get("note") else "")
            + "</span></li>"
            for i in p.get("items", [])
        )
        cards.append(
            f"<div class=card><h3>{esc(p.get('title') or 'Paper ' + name)}</h3><p class=verdict>{esc(p.get('verdict', ''))}</p>"
            f"<p class=earliest>Earliest: <b>{esc(p.get('earliest', '?'))}</b></p><ul class=items>{items}</ul></div>"
        )
    decisions = (
        "<ol class=decisions>"
        + "".join(
            f"<li><p class=q>{esc(x.get('question', ''))}</p><p><b>Recommendation:</b> {esc(x.get('recommendation', ''))}</p>"
            f"<p><b>Cost:</b> {esc(x.get('cost', ''))}</p></li>"
            for x in pending
        )
        + "</ol>"
        if pending
        else "<p><b>None pending.</b></p>"
    )
    figs = []
    for f in keyfigs:
        path, cap = f.get("path", ""), f.get("caption", "")
        oid = fig_overlay(path, f, cap)
        img = (
            f"<a class=fc-img href='#{oid}' title='Open larger, with the reading'><img src='{esc(path)}?t={int(time.time() // 3600)}' alt='{esc(cap)}' loading=lazy></a>"
            if oid
            else f"<div class='fc-img fc-missing'><span>figure not drawn yet</span><code>{esc(path)}</code></div>"
        )
        rec = (
            f"<p class=fc-rec><span class=muted>Record</span> {rec_link(f.get('record'))}"
            + "".join(f" <span class=muted>also</span> {rec_link(x)}" for x in f.get("also") or [])
            + "</p>"
        )
        figs.append(
            f"<article class=fcard>{img}<div class=fc-body><p class=fc-head>{badge(f.get('status'))}</p>"
            f"<h3>{esc(cap)}</h3>{reading_html(f)}{rec}</div></article>"
        )
    howto = d.get("how_to_read") or []
    howto_html = (
        "<ol class=howto>"
        + "".join(
            "<li>"
            + (f"<b>{esc(x.split(': ', 1)[0])}:</b> {esc(x.split(': ', 1)[1])}" if ": " in x else esc(x))
            + "</li>"
            for x in howto[:6]
        )
        + "</ol>"
    )
    nxt = "".join(f"<li>{esc(x)}</li>" for x in d.get("next", [])[:4])
    return "".join(
        [
            f"<section class=dash id=dash><h2>Where we stand</h2>{head}<h3>What changed</h3><ul class=changed>{changed}</ul></section>",
            f"<div id=s-decisions>{section('Decisions pending for the PI', decisions)}</div>",
            section("How to read this page", howto_html) if howto else "",
            section("Results at a glance", results),
            f"<div id=s-publish>{section('Can we publish?', '<div class=cards>' + ''.join(cards) + '</div>')}</div>",
            f"<div id=s-figures>{section('Key figures today', '<p class=legend>Each card: the figure (click for a larger view), then what you see, how to judge it against its criterion, and what it means for the decision.</p><div class=fcards>' + ''.join(figs) + '</div>')}</div>",
            section("Next 48 hours", f"<ul class=changed>{nxt}</ul>"),
            "".join(overlays),
        ]
    )


def first_paragraph(md):
    """The first prose paragraph of a markdown file (after its title), for a collapsed summary line."""
    para = []
    for line in md.splitlines():
        if line.startswith("#") or not line.strip():
            if para:
                break
            continue
        para.append(line.strip())
    return inline(" ".join(para))


CSS = """
/* Layout: one 1180 px column; the PI view first (a strip, then the decisions, the results ledger, the paper cards,
   the figures); every older section below it as a collapsed drawer. Three faces: a serif for the headline and the
   section titles (a lab report), a sans for running text, a monospace for every number. The palette takes the
   connectome green and the front-end blue of the project's own diagrams; status colours stay apart from the accent. */
:root{--bg:#f5f6f3;--fg:#1b211d;--mut:#5f6a63;--line:#d7ddd7;--line-2:#e8ece7;--card:#fcfdfb;--ink-2:#2f3b34;
--accent:#2b5f8a;--accent-2:#2f7a4a;--ok:#2a7a4b;--run:#9a6a00;--bad:#a83232;
--pass-bg:#237a47;--pass-fg:#fff;--prov-bg:#e3f1e5;--prov-fg:#1d5a34;--fail-bg:#b0321f;--fail-fg:#fff;--open-bg:#f3d27a;--open-fg:#3f2d00;--grey-bg:#e4e8e3;--grey-fg:#4b544e;
--smoke-bg:#f8f1dc;--smoke-line:#c9a53a;--num-bg:#eef2ee;
--serif:"Source Serif 4","Source Serif Pro",Georgia,"Times New Roman",serif;--sans:"Source Sans 3","Source Sans Pro","Segoe UI",Roboto,Helvetica,Arial,sans-serif;--mono:"JetBrains Mono","SFMono-Regular",Menlo,Consolas,monospace}
@media(prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#141816;--fg:#e6ebe6;--mut:#99a39c;--line:#2b332e;--line-2:#222925;--card:#1b201d;--ink-2:#c9d2cb;--accent:#8ab8e4;--accent-2:#7fc39a;--prov-bg:#1e3a29;--prov-fg:#bfe5ca;--open-bg:#6b5416;--open-fg:#ffe9a8;--grey-bg:#2d3430;--grey-fg:#cfd6d0;--smoke-bg:#2a2414;--smoke-line:#8a6d1d;--num-bg:#222925;color-scheme:dark}}
:root[data-theme=dark]{--bg:#141816;--fg:#e6ebe6;--mut:#99a39c;--line:#2b332e;--line-2:#222925;--card:#1b201d;--ink-2:#c9d2cb;--accent:#8ab8e4;--accent-2:#7fc39a;--prov-bg:#1e3a29;--prov-fg:#bfe5ca;--open-bg:#6b5416;--open-fg:#ffe9a8;--grey-bg:#2d3430;--grey-fg:#cfd6d0;--smoke-bg:#2a2414;--smoke-line:#8a6d1d;--num-bg:#222925;color-scheme:dark}
html{font-size:16px}body{margin:0 auto;padding:0 20px 48px;background:var(--bg);color:var(--fg);font:16px/1.55 var(--sans);max-width:1180px;min-width:0}
a{color:var(--accent);text-decoration-thickness:1px;text-underline-offset:2px}a:focus-visible,summary:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
h1,h2,h3,h4{text-wrap:balance}
.mast{display:flex;flex-wrap:wrap;align-items:baseline;justify-content:space-between;gap:4px 24px;padding:22px 0 12px;border-bottom:2px solid var(--fg)}
.mast h1{font:600 1.75rem/1.15 var(--serif);margin:0;letter-spacing:-.01em}.mast h1 small{display:block;font:400 .95rem/1.4 var(--sans);color:var(--mut);margin-top:2px}
.mast .gen{font:.82rem/1.5 var(--mono);color:var(--mut);text-align:right}.mast .gen a{color:var(--mut)}
h2{font:600 1.25rem/1.25 var(--serif);margin:0 0 10px}h3{font:600 1rem/1.3 var(--sans);margin:12px 0 4px}h4{font-size:.95rem}
section{padding:18px 0 10px;margin:0;border-top:1px solid var(--line)}section:first-of-type{border-top:0}
.eyebrow,.legend,.strip .meta,table.results th,.earliest{font-family:var(--sans)}
table{border-collapse:collapse;width:100%;font-size:.93em}th,td{text-align:left;padding:4px 8px;border-bottom:1px solid var(--line-2);vertical-align:top}th{color:var(--mut);font-weight:600;font-size:.78rem;text-transform:uppercase;letter-spacing:.06em}
pre{font:12.5px/1.45 var(--mono);white-space:pre-wrap;word-break:break-word;background:var(--num-bg);padding:8px 10px;border-radius:3px;margin:4px 0;overflow-x:auto}
code{font:.9em var(--mono);font-variant-numeric:tabular-nums}.muted{color:var(--mut)}details summary{cursor:pointer}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:14px}.grid figure:has(img[src^="diagrams/"]){grid-column:1/-1}figure{margin:0;min-width:0}figure video{width:100%;border:1px solid var(--line);background:#000}figure img{width:100%;height:auto;border:1px solid var(--line);background:#fff}figcaption{font-size:.85em;color:var(--mut);word-break:break-all;margin-top:4px}
.badge{display:inline-block;min-width:6.4em;text-align:center;padding:2px 7px;border-radius:3px;font:700 .7rem/1.6 var(--sans);letter-spacing:.07em;white-space:nowrap;-webkit-print-color-adjust:exact;print-color-adjust:exact}
.b-pass{background:var(--pass-bg);color:var(--pass-fg)}.b-prov{background:var(--prov-bg);color:var(--prov-fg);box-shadow:inset 0 0 0 1px var(--pass-bg)}.b-fail{background:var(--fail-bg);color:var(--fail-fg)}.b-open{background:var(--open-bg);color:var(--open-fg)}.b-grey{background:var(--grey-bg);color:var(--grey-fg)}
/* the strip: where we stand */
.dash{border-top:0;padding-top:16px}.dash h2{font-size:.78rem;font-family:var(--sans);text-transform:uppercase;letter-spacing:.1em;color:var(--mut);margin-bottom:6px}
.strip .meta{display:flex;flex-wrap:wrap;gap:4px 28px;color:var(--mut);font:.85rem/1.5 var(--mono)}.strip .meta b{color:var(--fg);font-weight:600}
.headline{font:500 1.6rem/1.3 var(--serif);margin:8px 0 12px;max-width:34em;text-wrap:balance}
.smoke{background:var(--smoke-bg);border-left:3px solid var(--smoke-line);padding:6px 12px;margin:8px 0 12px;font-size:.92rem;color:var(--ink-2)}
.digest{border-top:1px solid var(--line);border-bottom:1px solid var(--line);padding:8px 0;margin:10px 0}
.digest p{margin:3px 0;display:flex;flex-wrap:wrap;gap:2px 6px;align-items:baseline}.digest p b{flex:0 0 7.5em;font:600 .74rem/1.9 var(--sans);text-transform:uppercase;letter-spacing:.08em;color:var(--mut)}.digest .badge{min-width:0}
.changed{margin:4px 0 0;padding-left:1.2em}.changed li{margin:3px 0}.changed li::marker{color:var(--accent-2)}
.legend{color:var(--mut);font-size:.85rem;margin:0 0 10px}.legend .badge{min-width:0;margin:2px 2px}.bad{color:var(--bad)}
/* the results ledger */
table.results{font-size:.95rem}table.results th{padding:6px 8px}table.results td{padding:9px 8px}table.results tbody tr:hover td{background:var(--line-2)}
.c-st{width:7.6em}.c-what{font-weight:600;width:22%}.c-what .date{display:block;font:400 .78rem/1.6 var(--mono);color:var(--mut)}
.c-num{width:24%}.c-num code{font-size:.82rem;line-height:1.5;background:var(--num-bg);padding:2px 6px;border-radius:3px;display:inline-block;font-variant-numeric:tabular-nums}.c-mean{color:var(--fg)}.c-links{white-space:nowrap;font-size:.88rem;width:9.5em;line-height:1.7}
/* the paper cards: the one place with card styling */
.cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.card{border:1px solid var(--line);border-top:3px solid var(--accent-2);padding:12px 16px 10px;background:var(--card);min-width:0}.card h3{margin:0 0 6px;font:600 1.1rem/1.25 var(--serif)}
.verdict{margin:4px 0;font-weight:600}.earliest{margin:4px 0 8px;color:var(--mut);font-size:.88rem}.earliest b{color:var(--fg);font-family:var(--mono);font-weight:500}.items{list-style:none;padding:0;margin:0}.items li{display:flex;gap:10px;align-items:baseline;padding:5px 0;border-top:1px solid var(--line-2);font-size:.92rem}.items .badge{flex:none}
.decisions{padding-left:1.4em}.decisions li{margin:0 0 14px}.decisions li::marker{font:600 1rem var(--serif);color:var(--accent-2)}.decisions p{margin:2px 0}.decisions .q{font-weight:600;font-size:1.02rem}
/* the key figure cards: the figure, then its three readings (what you see, how to judge it, what it means) */
.fcards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:22px 20px}.fcard{display:flex;flex-direction:column;min-width:0;border-top:1px solid var(--line);padding-top:10px}
.fc-img{display:block}.fc-img img{width:100%;height:auto;border:1px solid var(--line);background:#fff;display:block}.fc-img:hover img{border-color:var(--accent)}
.fc-missing{aspect-ratio:3/2;border:1px dashed var(--line);display:flex;flex-direction:column;align-items:center;justify-content:center;gap:4px;color:var(--mut);font-size:.88rem;padding:8px;text-align:center;word-break:break-all}
.fc-body{padding-top:8px}.fc-head{margin:0}.fcard h3{font:600 1.08rem/1.3 var(--serif);margin:4px 0 8px}
.reading{display:grid;grid-template-columns:8.6em minmax(0,1fr);gap:5px 12px;margin:0;font-size:.93rem}.reading dt{font:600 .72rem/1.9 var(--sans);text-transform:uppercase;letter-spacing:.07em;color:var(--mut)}.reading dd{margin:0}
.reading dd:last-of-type{font-weight:600}.fc-rec{margin:8px 0 0;font-size:.88rem}.ov .reading{margin:12px 0 10px;font-size:.98rem}
.howto{margin:0;padding:0;list-style:none;counter-reset:h;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px 24px}.howto li{counter-increment:h;position:relative;padding-left:1.7em;font-size:.95rem}
.howto li::before{content:counter(h);position:absolute;left:0;top:.05em;font:600 1rem/1.4 var(--serif);color:var(--accent-2)}.howto b{font-weight:600}
details>summary{padding:4px 0;color:var(--ink-2)}details>summary:hover{color:var(--accent)}details#d-pireport>summary{line-height:1.5}
.ov{display:none;position:fixed;inset:0;z-index:10;background:rgba(10,14,12,.6);padding:3vh 2vw}.ov:target{display:block}.ov-box{background:var(--card);color:var(--fg);max-width:1150px;margin:auto;max-height:94vh;overflow:auto;border-radius:4px;padding:0 18px 18px}
.ov-bar{position:sticky;top:0;background:var(--card);display:flex;justify-content:space-between;gap:12px;padding:10px 0;border-bottom:1px solid var(--line);margin-bottom:8px;overflow-wrap:anywhere;font-family:var(--mono);font-size:.85rem}.ov-x{white-space:nowrap;font-weight:600;font-family:var(--sans)}.ov img{width:100%;height:auto;background:#fff}.ov-box p{margin:0}.ov-box h2,.ov-box h3,.ov-box h4{margin-top:14px}
@media(max-width:900px){.mast .gen{text-align:left}.headline{font-size:1.3rem}.digest p b{flex-basis:100%}
table.results thead{display:none}table.results tr{display:grid;grid-template-columns:7.6em minmax(0,1fr);gap:4px 10px;padding:8px 0;border-bottom:1px solid var(--line)}table.results td{border:0;padding:0 4px;width:auto;min-width:0}
table.results .c-num,table.results .c-mean,table.results .c-links{grid-column:2}.c-links{white-space:normal}.c-links br{display:none}.c-links>a,.c-links>span{margin-right:14px}.cards,.fcards,.howto{grid-template-columns:1fr}}
@media(max-width:480px){body{padding:0 16px 32px}.reading{grid-template-columns:1fr;gap:0 0}.reading dd{margin-bottom:6px}table.results tr{grid-template-columns:1fr}table.results .c-num,table.results .c-mean,table.results .c-links{grid-column:1}}
@media(prefers-reduced-motion:no-preference){details>summary{transition:color .15s}}
@media print{body{max-width:none;font-size:11pt}.noprint,.ov,script{display:none!important}.card,.decisions li,figure,.fcard{break-inside:avoid}.fcards{grid-template-columns:repeat(2,1fr)}table.results tr{break-inside:avoid}.grid{grid-template-columns:repeat(2,1fr)}a{color:inherit;text-decoration:none}}
.st{padding:1px 6px;border-radius:3px;font-size:.85em;border:1px solid var(--line)}.st-done,.st-pass{color:var(--ok)}.st-running,.st-partial,.st-fixthenpass{color:var(--run)}.st-blocked,.st-fail,.st-noresult{color:var(--bad)}
"""

FONTS = (
    '<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Serif+4:wght@400;500;600&family=Source+Sans+3:wght@400;600;700&family=JetBrains+Mono:wght@400;500&display=swap">'
)

JS = """
(function () {
  var key = "flybrain-open-details";
  function get() { try { return JSON.parse(sessionStorage.getItem(key) || "[]"); } catch (e) { return []; } }
  get().forEach(function (id) { var el = document.getElementById(id); if (el) el.open = true; });
  document.querySelectorAll("details[id]").forEach(function (el) {
    el.addEventListener("toggle", function () {
      var ids = Array.prototype.map.call(document.querySelectorAll("details[id][open]"), function (x) { return x.id; });
      try { sessionStorage.setItem(key, JSON.stringify(ids)); } catch (e) {}
    });
  });
  setInterval(function () {
    if (location.hash.indexOf("#v-") === 0 || String(window.getSelection())) return;
    location.reload();
  }, 60000);
})();
"""


def render():
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    body = "".join(
        [
            pi_dashboard_section(),
            section("The experiment on one page", infographic_section()),
            section(
                "Report to the PI (refreshed at every sprint close and each evening)", pi_report_section()
            ),
            section(
                "Qualitative overview: the experiment, what it shows, what to decide", qualitative_section()
            ),
            section("Workflow agents", workflow_section()),
            section("Weekend summary (for Monday)", weekend_summary_section()),
            section("Progress board", progress_section()),
            section("D1 note draft (every gate so far, with the decision each needs)", d1_note_section()),
            section("Running jobs", tmux_section() + logs_section()),
            section("Latest figures", figures_section()),
            section("Latest animations", animations_section()),
            section("MLflow runs", mlflow_section()),
            section("Repository", git_section()),
            section("Machine", machine_section()),
        ]
    )
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<noscript><meta http-equiv=refresh content=60></noscript><title>Flybrain navigation</title>{FONTS}<style>{CSS}</style></head>
<body><header class=mast><h1>Flybrain navigation<small>A frozen fly connectome as a navigation reservoir, against a ladder of null wirings. Status for the PI.</small></h1>
<p class=gen>mammoet, generated {now}<br>reloads every 60 s, not while a figure or record is open<br><span class=noprint>MLflow: <a href="http://localhost:5000">localhost:5000</a> through the same tunnel</span></p></header>
{body}<script>{JS}</script></body></html>"""


def main():
    interval = int(os.environ.get("INTERVAL", "60"))
    once = "--once" in sys.argv
    OUT.parent.mkdir(parents=True, exist_ok=True)
    while True:
        tmp = OUT.with_suffix(".tmp")
        tmp.write_text(render())
        os.replace(tmp, OUT)
        if once:
            break
        time.sleep(interval)


if __name__ == "__main__":
    main()
