"""Plan view of T1 rooms (sim/scenes/t1.py): walls, clutter, people paths, start, goal, the planner path.

CPU only; one PNG per room into --out. A smoke: the scene distribution is the [design] proposal of
experiments/E3_closedloop/t1_scenes.yaml, not registered.

    uv run --frozen --extra frontend python -I scripts/t1_scenes_figure.py --out DIR --seeds 8 [--split eval]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

from flybrain.viz.style import series_color, theme_context
from sim.scenes import t1


def figure(room: t1.Room, path: Path) -> None:
    with theme_context("light") as p:
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        for cx, cy, sx, sy in room.floor_rects():
            ax.add_patch(Rectangle((cx - sx / 2, cy - sy / 2), sx, sy, color=p.ink, lw=0))
        for kind, x, y, size, _, _ in room.clutter:
            shape = (Rectangle((x - size[0] / 2, y - size[1] / 2), *size) if kind == "box"
                     else Circle((x, y), size[0]))  # fmt: skip
            shape.set(color=p.muted, lw=0)
            ax.add_patch(shape)
        for k, person in enumerate(room.people):
            xs, ys = zip(*person.path, strict=True)
            ax.plot(xs, ys, color=series_color(1), lw=1.2, ls="--", label="person paths" if k == 0 else None)
            ax.plot(xs[0], ys[0], "o", color=series_color(1), ms=4)
        ax.plot(*room.path.T, color=series_color(0), lw=2, label=f"planner path {room.path_m:.1f} m")
        ax.plot(*room.start[:2], "s", color=series_color(0), ms=9, label="start")
        ax.plot(*room.goal[:2], "*", color=series_color(2), ms=14, label="goal")
        ax.add_patch(Circle(room.goal[:2], 0.5, fill=False, color=series_color(2), lw=1))
        for x, y in room.lights:
            ax.plot(x, y, "+", color=p.ink_secondary, ms=8)
        lx, ly = room.size
        ax.set(xlim=(-lx / 2 - 0.3, lx / 2 + 0.3), ylim=(-ly / 2 - 0.3, ly / 2 + 0.3), aspect="equal",
               xlabel="x (m)", ylabel="y (m)")  # fmt: skip
        ax.set_title(
            f"seed {room.seed}: {room.family}, {room.shape}, {lx:.1f} x {ly:.1f} m, "
            f"{len(room.clutter)} clutter, {len(room.people)} people (smoke, design values)",
            fontsize=9,
        )
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(path, dpi=110)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--split", default="train", choices=("train", "eval"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for i in range(args.seeds):
        room = t1.draw(i, t1.seed(args.split, i), "nominal")
        out = args.out / f"t1_{args.split}_{room.seed}.png"
        figure(room, out)
        print(out)


if __name__ == "__main__":
    main()
