"""The teacher's quality bar on a teacher-driven T1 batch (docs/04 section 1.5): reported, not enforced.
A smoke, not a result: the bar's values are [design] and nothing is registered until the registration note
is filed.

    uv run --frozen python -I scripts/teacher_quality_bar.py data/derived/twin_batches/<run>

Reads the batch's batch.yaml, each episode's manifest.yaml (the teacher block of sim/tasks/t1_batch.py:
seed, noise, ended_by, end_t) and streams.npz (its SHA-256 checked against the manifest). The bar is
measured on the clean episodes (no DART noise), the noised ones reported beside it:

- success: the episode ended at the goal region (navigation.GOAL_M of the goal, ended_by ARRIVAL) without a
  contact; the protective-field events are counted, not failed, as the field set is a placeholder
  (sim/tasks/safety.py);
- collisions: episodes that ended in a contact;
- people clearance: the 5th percentile of the bumper-to-person clearance over the steps with a person
  within the teacher's 5 m view (grid.SCAN_RANGE), pooled over the episodes [design: the step set].

Bar [design, docs/04 1.5]: success at least 95%, no collision, 5th-percentile clearance at least 0.5 m.
Prints YAML; exit status 0 whatever the bar says (2 when a file does not match its manifest).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

from flybrain.connectome.sources import sha256_file
from flybrain.metrics.navigation import ARRIVAL, onsets
from flybrain.teacher.grid import SCAN_RANGE

BAR = {"success_min": 0.95, "collisions_max": 0, "people_clearance_p5_min_m": 0.5}  # docs/04 1.5 [design]


def episodes(batch: Path) -> list[tuple[dict, dict]]:
    """(manifest, streams) of every episode of the batch, the streams checked against their manifest."""
    out = []
    for name in yaml.safe_load((batch / "batch.yaml").read_text())["episodes"]:
        d = batch / name
        m = yaml.safe_load((d / "manifest.yaml").read_text())
        if "teacher" not in m:
            raise SystemExit(f"{name}: no teacher block (not a teacher-driven episode)")
        if sha256_file(d / "streams.npz") != m["files"]["streams.npz"]:
            print(f"{name}/streams.npz does not match its manifest", file=sys.stderr)
            sys.exit(2)
        with np.load(d / "streams.npz") as z:
            out.append((m, {k: z[k] for k in ("contact", "clearance_people", "l0_protective")}))
    return out


def summary(eps: list[tuple[dict, dict]]) -> dict:
    """Success, collisions, people clearance and protective events of a set of episodes."""
    if not eps:
        return {"episodes": 0}
    ended = [m["teacher"]["ended_by"] for m, _ in eps]
    goal = [w == ARRIVAL and not z["contact"].any() for w, (_, z) in zip(ended, eps, strict=True)]
    near = np.concatenate([z["clearance_people"][z["clearance_people"] < SCAN_RANGE] for _, z in eps])
    return {
        "episodes": len(eps),
        "success": float(np.mean(goal)),
        "collisions": int(sum(w == "contact" for w in ended)),
        "timeouts": int(sum(w == "time" for w in ended)),
        "people_clearance_p5_m": float(np.percentile(near, 5)) if len(near) else None,
        "people_clearance_min_m": float(near.min()) if len(near) else None,
        "steps_with_a_person_within_5m": len(near),
        "protective_events": sum(onsets(z["l0_protective"]) for _, z in eps),
        "end_t_s": [round(float(m["teacher"]["end_t"]), 2) for m, _ in eps],
    }


def verdict(s: dict) -> dict:
    """Each line of the bar: passed or not (None without data)."""
    if not s["episodes"]:
        return dict.fromkeys(BAR)
    p5 = s["people_clearance_p5_m"]
    return {
        "success_min": s["success"] >= BAR["success_min"],
        "collisions_max": s["collisions"] <= BAR["collisions_max"],
        "people_clearance_p5_min_m": None if p5 is None else p5 >= BAR["people_clearance_p5_min_m"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("batch", type=Path)
    batch = ap.parse_args().batch
    eps = episodes(batch)
    clean = summary([e for e in eps if not e[0]["teacher"]["noise"]])
    doc = {
        "batch": batch.name,
        "status": "smoke: reported, not enforced; nothing registered until the registration note is filed",
        "bar_design": BAR,
        "clean": clean,
        "clean_passes": verdict(clean),
        "dart_noised": summary([e for e in eps if e[0]["teacher"]["noise"]]),
    }
    print(yaml.safe_dump(doc, sort_keys=False), end="")


if __name__ == "__main__":
    main()
