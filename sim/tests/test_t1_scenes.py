"""The T1 scene set (sim/scenes/t1.py, PI decision 25): path lengths, clearances and seed lists over 50 rooms.

Every value tested is the [design] proposal of experiments/E3_closedloop/t1_scenes.yaml; a smoke until the
registration note is filed.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from flybrain.metrics import free_space
from flybrain.teacher import grid as G
from sim.scenes import route, t1
from sim.scenes.people import PED_R, pose

CFG = t1.CFG
N = 50


@pytest.fixture(scope="module")
def rooms():
    return [t1.draw(i, t1.seed("train", i), "nominal") for i in range(N)]


def centres(grid: G.Grid) -> np.ndarray:
    """(ny * nx, 2) cell centres of ``grid``, row by row."""
    ny, nx = grid.occ.shape
    ij = np.stack(np.meshgrid(np.arange(nx), np.arange(ny)), -1).reshape(-1, 2)
    return grid.origin + (ij + 0.5) * grid.res


def room_grid(r: t1.Room) -> G.Grid:
    """The empty grid over the room and its outer walls, as t1.draw lays it."""
    lx, ly = r.size
    hx, hy = lx / 2 + t1.WALL_T, ly / 2 + t1.WALL_T
    return G.floor_plan([], (-hx, -hy, hx, hy))


def test_rooms_are_drawn_from_their_seeds(rooms):
    assert t1.draw(3, t1.seed("train", 3), "nominal").record() == rooms[3].record()
    assert {r.family for r in rooms} == set(t1.FAMILIES)


def test_training_and_evaluation_seeds_are_disjoint():
    per = CFG["seeds"]["per_split"]
    train = {t1.seed("train", i) for i in (0, 1, per - 1)}
    test = {t1.seed("eval", i) for i in (0, 1, per - 1)}
    assert max(train) < min(test) and not train & test
    with pytest.raises(ValueError):
        t1.seed("train", per)
    a, b = t1.draw(0, t1.seed("train", 0), "nominal"), t1.draw(0, t1.seed("eval", 0), "nominal")
    assert a.record()["walls"] != b.record()["walls"]


def test_planner_path_is_in_range_and_free(rooms):
    lo, hi = CFG["path_m"]
    for r in rooms:
        assert lo <= r.path_m <= hi
        assert r.path_m == pytest.approx(float(np.hypot(*np.diff(r.path, axis=0).T).sum()))
        np.testing.assert_allclose(r.path[[0, -1]], [r.start[:2], r.goal[:2]], atol=1e-9)
        floor = t1.shapes(r.floor_rects())
        assert (
            floor.clearance(r.path).min() >= t1.R_ROBOT - free_space.CELL_M
        )  # the route's inflation, on its grid


def test_floor_plan_keeps_the_minimum_passage(rooms):
    w = CFG["min_passage_m"]
    for r in rooms:
        assert len(r.walls) <= t1.WALL_SLOTS
        rects = r.floor_rects()
        for a, b in itertools.combinations(rects, 2):
            gap = t1.rect_gap(a, b)
            assert gap < 1e-9 or gap >= w - 1e-9  # pieces touch or leave a passage


def test_start_and_goal_keep_clear_and_joined(rooms):
    keep = t1.R_ROBOT + CFG["end_clear_m"]
    for r in rooms:
        plan = r.static()
        assert plan.clearance([r.start[:2], r.goal[:2]]).min() >= keep - 1e-9
        grid = room_grid(r)
        free = plan.clearance(centres(grid)).reshape(grid.occ.shape) >= CFG["min_passage_m"] / 2
        ends = [G.cells(grid, np.array(p[:2]))[:2] for p in (r.start, r.goal)]
        assert t1.joined(free, *[tuple(int(i) for i in e) for e in ends])


def test_every_clutter_item_keeps_its_clearance(rooms):
    c = CFG["clutter"]
    keep = t1.R_ROBOT + CFG["end_clear_m"]
    for r in rooms:
        assert c["n"][0] <= len(r.clutter) <= c["n"][1] == t1.CLUTTER_SLOTS
        floor = t1.shapes(r.floor_rects())
        circles = []
        for kind, x, y, size, h, _ in r.clutter:
            assert h > 0.197  # crosses the scan plane
            rad = float(np.hypot(*size)) / 2 if kind == "box" else size[0]
            assert floor.clearance([(x, y)])[0] >= rad + c["gap_m"] - 1e-9
            assert min(math.hypot(x - p[0], y - p[1]) for p in (r.start, r.goal)) >= rad + keep - 1e-9
            circles.append((x, y, rad))
        for (x, y, a), (u, v, b) in itertools.combinations(circles, 2):
            assert math.hypot(x - u, y - v) >= a + b + c["gap_m"] - 1e-9


def test_clutter_keeps_the_path_corridor_and_the_band_beside_it(rooms):
    c = CFG["clutter"]
    corridor = t1.R_ROBOT + c["path_clear_m"]
    in_band, near = [], 0
    for r in rooms:
        line = route.path(r.path, 0.01)
        gap = np.array([np.hypot(*(line - (x, y)).T).min() - (float(np.hypot(*s)) / 2 if k == "box" else s[0])
                        for k, x, y, s, _, _ in r.clutter])  # fmt: skip
        assert gap.min() >= corridor - 1e-3  # no circumscribed circle within the corridor
        in_band.append(int((gap <= corridor + c["near_path_m"]).sum()))
        near += round(c["near_path_share"] * len(r.clutter))
    assert min(in_band) >= 1 and sum(in_band) >= 0.9 * near  # the near-path items still sit beside it


def test_every_person_path_keeps_its_clearance(rooms):
    p = CFG["people"]
    away = t1.R_ROBOT + PED_R + p["robot_clear_m"]
    t = np.arange(0.0, CFG["seconds"], 0.1)
    for r in rooms:
        assert p["n"][0] <= len(r.people) <= p["n"][1] == t1.PEOPLE_SLOTS or not r.people  # zero: below
        plan = r.static()
        tracks = []
        for person in r.people:
            line = route.path(person.path, 0.01)
            assert p["waypoints"][0] <= len(person.path) <= p["waypoints"][1]
            assert p["speed"][0] <= person.speed <= p["speed"][1]
            assert plan.clearance(line).min() >= p["wall_clear_m"] - 1e-9
            for e in (r.start, r.goal):
                assert np.hypot(*(line - e[:2]).T).min() >= away - 1e-9
            tracks.append(np.array([pose(person, s)[:2] for s in t]))
        for a, b in itertools.combinations(tracks, 2):
            assert np.hypot(*(a - b).T).min() >= p["axis_gap_m"]


def test_walkers_stay_out_of_narrow_sections(rooms):
    """Decision 28: every walker point lies in a free disc of diameter min_width_m (walls, block and
    partitions; clutter excluded), up to one grid cell; rooms with walkers still draw in every family."""
    from scipy.spatial import cKDTree

    w = CFG["people"]["min_width_m"]
    for r in rooms:
        grid = room_grid(r)
        xy = centres(grid)
        wide = cKDTree(xy[t1.shapes(r.floor_rects()).clearance(xy) >= w / 2])
        for person in r.people:
            d, _ = wide.query(route.path(person.path, 0.01))
            assert d.max() <= w / 2 + grid.res
    assert {r.family for r in rooms if r.people} == set(t1.FAMILIES)


def test_walkable_excludes_sections_narrower_than_the_width():
    for gap, open_ in ((2.4, False), (2.8, True)):  # a corridor of that width between two long walls
        rects = [(0.0, gap / 2 + 0.05, 10.0, 0.1), (0.0, -gap / 2 - 0.05, 10.0, 0.1)]
        grid = G.floor_plan(rects, (-4.0, -gap / 2, 4.0, gap / 2))
        clear = t1.shapes(rects).clearance(centres(grid)).reshape(grid.occ.shape)
        assert t1.walkable(clear, grid.res, 2.6).any() == open_


def test_a_plan_with_no_walkable_section_keeps_zero_walkers(rooms):
    """Decision 32: a room is left with nobody exactly when its floor plan has no walkable cell, so the
    corridor family keeps corridors narrower than min_width_m (here, under 2.2 m)."""
    w = CFG["people"]["min_width_m"]
    for r in rooms:
        grid = room_grid(r)
        clear = t1.shapes(r.floor_rects()).clearance(centres(grid)).reshape(grid.occ.shape)
        assert t1.walkable(clear, grid.res, w).any() == bool(r.people)
    narrow = [r for r in rooms if r.family == "corridor" and not r.people]
    assert narrow and min(r.size[1] - r.walls[4][1][1] for r in narrow) < 2.2  # L and U: corridor width
