"""sim/tasks/log_batch.rooms_figure reads both batch kinds: the old loop rooms and T1 rooms."""

import numpy as np

from sim.tasks.log_batch import rooms_figure

WALLS = [[[5.0, 0.0, 1.3], [0.1, 8.0, 2.6]], [[0.0, 0.0, 1.3], [2.0, 1.0, 2.6]]]  # a wall, a partition
GREY = [0.5, 0.5, 0.5]
CLUTTER = [["box", 1.0, 2.0, [0.4, 0.5], 1.0, GREY], ["cyl", -2.0, 1.0, [0.2], 0.8, GREY]]


def streams(n: int = 20, people: int = 2) -> dict:
    t = np.linspace(0.0, 1.0, n)
    pose = np.stack([-3 + 6 * t, -2 + 0 * t, 0 * t], axis=1)
    return {
        "odom_pose": pose,
        "people_pose": np.stack([pose + np.array([0.0, 1.0 + j, 0.0]) for j in range(people)], axis=1),
        "route": np.array([[-3.0, -2.0], [0.0, -2.5], [3.0, -2.0]]),
        "goal": np.array([3.0, -2.0]),
    }


def t1_episode(env_id: int, **extra) -> tuple[dict, dict]:
    variant = {"env_id": env_id, "seed": 1_000_000 + env_id, "family": "laboratory", "shape": "island",
               "walls": WALLS, "clutter": CLUTTER, "start": [-3, -2, 0.0], "goal": [3, -2, 0.0]}  # fmt: skip
    env = {"env_id": env_id, "condition": "nominal", "episode_seed": variant["seed"], "variant": variant}
    return {"environment": env, **extra}, streams()


def test_t1_rooms_figure_draws_route_start_goal_and_names_family_and_shape():
    episodes = [t1_episode(0), t1_episode(1, ego_motion={"source_episode": "x"})]
    for theme in ("light", "dark"):
        fig = rooms_figure(episodes, theme=theme)
        axes = fig.axes
        titles = [a.get_title("left") for a in axes]
        assert titles == ["env 0: laboratory, island, nominal", "env 1: laboratory, island, nominal"]
        for ax, n_clutter in zip(axes, (2, 0), strict=True):  # the ego re-render draws no clutter
            assert len(ax.patches) == len(WALLS) + n_clutter
            lines = ax.get_lines()  # people (2), route, start, goal, base path, end footprint
            assert len(lines) == 7
            assert any(ln.get_linestyle() == "--" and len(ln.get_xdata()) == 3 for ln in lines)
            assert any(ln.get_marker() == "*" and ln.get_xdata()[0] == 3.0 for ln in lines)
        assert "goal (star)" in fig.get_suptitle()


def test_old_rooms_figure_unchanged():
    variant = {"layout": "stub-10x8", "jitter": 0.12, "walls": WALLS, "clutter": CLUTTER}
    m = {"environment": {"env_id": 3, "condition": "nominal", "variant": variant}}
    fig = rooms_figure([(m, streams())])
    (ax,) = fig.axes
    assert ax.get_title("left") == "env 3: stub-10x8, nominal, jitter 0.12"
    assert len(ax.get_lines()) == 4  # people (2), base path, end footprint: no route, start or goal
    assert "goal" not in fig.get_suptitle()
