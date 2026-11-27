"""The teacher's cost-to-go progress, stall recovery and near-person stopping cost (flybrain/teacher/mppi.py,
planner.field; docs/04 1.5). Synthetic grids, smoke settings."""

import math

import numpy as np

from flybrain.teacher import grid as G
from flybrain.teacher import mppi, planner

BOUNDS = (-6.0, -6.0, 6.0, 6.0)
WALL = (0.0, -1.0, 0.2, 10.0)  # x = 0 from y = -6 to 4: the gap is y in (4, 6)
POST = (5.9, 5.9, 0.1, 0.1)  # far off: a grid needs one occupied cell for its clearance field


def field(rects, goal, centre):
    g = G.floor_plan(rects, BOUNDS)
    return g, planner.field(g, mppi.weight(G.clearance(g), g.res), goal, centre, mppi.W_BLOCK)


def test_cost_to_go_falls_along_the_free_path_and_goes_round_clutter():
    _, f = field([WALL], (2.0, 0.0), (-2.0, 0.0))
    path = np.array([[-2.0, 0.0], [-1.5, 2.0], [-1.0, 4.9], [1.0, 4.9], [1.5, 2.0], [2.0, 0.0]])
    v = planner.at(f, path)
    assert np.all(np.diff(v) < 0), v  # falls along the way round the wall
    assert v[-1] < 0.1
    assert v[0] > 2 * math.hypot(2.0, 4.0)  # the wall is no shortcut: up to its end and down again
    _, free = field([POST], (2.0, 0.0), (-2.0, 0.0))
    np.testing.assert_allclose(planner.at(free, path[:1]), 4.0, rtol=0.1)  # nearly the straight line


def test_the_field_is_finite_everywhere_and_grows_past_its_window():
    _, f = field([WALL], (2.0, 0.0), (-2.0, 0.0))
    assert np.isfinite(f.ctg).all()  # blocked and unreached cells take the nearest reached value
    inside, outside = planner.at(f, np.array([[-5.9, 0.0], [-9.0, 0.0]]))  # the window starts at x = -6
    np.testing.assert_allclose(outside - inside, 3.1, atol=0.1)  # the straight-line remainder


def test_a_goal_inside_clutter_takes_the_nearest_joined_free_cell():
    box = (2.0, 0.0, 1.0, 1.0)
    g, f = field([box], (2.0, 0.0), (-2.0, 0.0))
    iy, ix = np.unravel_index(np.argmin(f.ctg), f.ctg.shape)
    xy = np.array(f.origin) + (np.array([ix, iy]) + 0.5) * f.res
    assert f.ctg[iy, ix] == 0.0 and np.isfinite(mppi.weight(G.clearance(g), g.res)[G.cells(g, xy)[:2]])
    assert np.hypot(*(xy - (2.0, 0.0))) < 0.5 + mppi.R_DISC + 2 * g.res  # just off the box


def test_stall_detection():
    n = round(mppi.STALL_S / mppi.DT)
    still = np.zeros((n, 3))
    assert mppi.stalled(still)
    t = np.arange(n) * mppi.DT
    moving = np.column_stack([0.3 * t, 0 * t, np.full(n, 0.3)])
    assert not mppi.stalled(moving)
    creeping = np.column_stack([0.04 * t, 0 * t, np.full(n, 0.04)])
    assert mppi.stalled(creeping)  # 0.4 m in 10 s
    m = round(mppi.SLOW_S / mppi.DT)
    spinning = np.column_stack([0.01 * np.sin(t[:m]), 0 * t[:m], np.zeros(m)])
    assert mppi.stalled(spinning)  # mean |v_x| under SLOW_V over SLOW_S, before STALL_S has passed
    assert not mppi.stalled(still[: m - 1])  # too short a trail to tell


def test_a_stalled_chain_samples_wider_and_may_reverse():
    """Facing a wall 0.15 m off, the carrot straight behind the wall: unstalled the teacher never reverses;
    with a stalled trail it backs off."""
    g = G.floor_plan([(1.0, 0.0, 0.2, 4.0)], BOUNDS)
    clear = G.clearance(g)
    pose, carrot = np.array([0.35, 0.0, 0.0]), np.array([3.0, 0.0])
    none = np.empty((0, 4))
    stalled = mppi.start()._replace(trail=np.tile([0.35, 0.0, 0.0], (round(mppi.STALL_S / mppi.DT), 1)))
    for chain, reverses in ((mppi.start(), False), (stalled, True)):
        v = []
        for k in range(25):
            y, chain = mppi.step(chain, pose, np.zeros(2), carrot, g, clear, none, 7, k)
            v.append(y[0])
        assert (min(v) < 0) == reverses, min(v)
    moved = stalled.trail.copy()
    moved[-1, :2] = (0.35 - mppi.STALL_M, 0.0)
    moved[-round(mppi.SLOW_S / mppi.DT) :, 2] = 0.2
    assert not mppi.stalled(moved)  # progress resumed: back to the usual sampling


def test_near_a_person_ahead_turning_costs_more_than_stopping(monkeypatch):
    g, f = field([POST], (3.0, 0.0), (0.0, 0.0))
    clear, pose = G.clearance(g), np.zeros(3)
    u = np.zeros((2, mppi.H, 2))
    u[1, :, 1] = 1.0  # turning in place; HM-c moves the body sideways at kappa_c omega
    traj = mppi.rollout(pose, np.zeros(2), u)
    d = mppi.R_BODY + mppi.R_PERSON + 0.5  # within SOCIAL of the body

    def cost(person, w_spin):
        monkeypatch.setattr(mppi, "W_SPIN", w_spin)
        return mppi.cost(traj, u, np.zeros(2), pose, f, g, clear, np.array([person], float))

    w = mppi.W_SPIN
    ahead = (d, 0.0, 0.0, 0.0)
    np.testing.assert_allclose(cost(ahead, w) - cost(ahead, 0.0), [0.0, w])  # turning in place: |omega| 1
    assert cost(ahead, w)[0] < cost(ahead, w)[1]  # stopping is cheaper
    for person in ((-d, 0.0, 0.0, 0.0), (d + mppi.SOCIAL, 0.0, 0.0, 0.0)):  # behind; ahead but farther
        np.testing.assert_array_equal(cost(person, w), cost(person, 0.0))


def test_a_standing_person_is_passed_at_pass_m_a_walking_one_kept_at_social():
    """A rollout driving straight past a person 0.65 m beyond the body and the person's disc (between PASS_M
    and SOCIAL): no social cost when the person stands, the full cost when they walk alongside; the disc
    itself stays hard."""
    g, f = field([POST], (3.0, 0.0), (0.0, 0.0))
    clear, pose = G.clearance(g), np.zeros(3)
    u = np.zeros((2, mppi.H, 2))
    u[0, :, 0] = 0.3  # straight on; the other stops
    traj = mppi.rollout(pose, np.array([0.3, 0.0]), u)

    def cost(*person):
        people = np.array(person, float).reshape(-1, 4)
        return mppi.cost(traj, u, np.zeros(2), pose, f, g, clear, people)

    side = mppi.R_BODY + mppi.R_PERSON + 0.65
    alone = cost()
    np.testing.assert_array_equal(cost(0.3, side, 0.0, 0.0), alone)  # standing: passed abeam at 0.65 m
    np.testing.assert_array_equal(cost(0.3, side, 0.0, 0.09), alone)  # slower than V_STILL: standing
    walking = cost(0.0, side, 0.3, 0.0) - alone  # abeam at the robot's speed: 0.65 m all the way
    np.testing.assert_allclose(walking[0], mppi.W_SOCIAL * (mppi.SOCIAL - 0.65) ** 2, rtol=1e-6)
    assert cost(1.0, 0.0, 0.0, 0.0)[0] - alone[0] >= mppi.W_HIT  # a standing person on the line: a hit


def test_the_warm_start_candidate_takes_this_steps_v_x_bound(monkeypatch):
    """A reversing plan left by a stall step: once the stall clears, the warm start the sampler scores is
    bounded at v_x >= 0 like every other sample, so the scored command is the one executed."""
    g = G.floor_plan([POST], BOUNDS)
    seen, rollout = [], mppi.rollout
    monkeypatch.setattr(mppi, "rollout", lambda p, t, u: seen.append(u.copy()) or rollout(p, t, u))
    chain = mppi.start()._replace(plan=np.tile([-mppi.V_REV, 0.0], (mppi.H, 1)))
    mppi.step(chain, np.zeros(3), np.zeros(2), (3.0, 0.0), g, G.clearance(g), np.empty((0, 4)), 7, 0)
    assert seen[0][..., 0].min() >= 0.0


def test_the_field_goes_round_a_standing_person_not_round_a_walking_one():
    """Decision 32: a person slower than V_STILL midway between the robot and the carrot is a disc of
    R_PERSON + STAND_M in the cost-to-go field, so the field falls round the person and the straight line
    through them is dear; a walking person leaves the field as it is (the social term meets them)."""
    g = G.floor_plan([POST], BOUNDS)
    clear = G.clearance(g)
    pts = np.array([[-2.0, 0.0], [-1.0, 0.0], [0.0, 1.6], [0.0, -1.6]])  # robot, toward the person, round

    def ctg(*person):
        people = np.array(person, float).reshape(-1, 4)
        return planner.at(mppi.field(g, clear, people, (2.0, 0.0), pts[0]), pts)

    alone = ctg()
    np.testing.assert_allclose(alone[0], 4.0, rtol=0.02)  # the straight line
    np.testing.assert_array_equal(ctg(0.0, 0.0, 0.5, 0.0), alone)  # walking: no change
    v = ctg(0.0, 0.0, 0.0, 0.05)  # standing (0.05 m/s)
    assert v[0] > alone[0] + 0.5  # the way round is longer than the straight line
    assert v[1] > v[0]  # straight toward the person: uphill
    assert max(v[2:]) < v[0] - 1.0  # abeam the person, 1.6 m aside: on the way down
    np.testing.assert_allclose(v[2:], alone[2:], atol=0.05)  # and as without the person


def test_the_grid_keeps_a_scan_hit_for_memory_s_and_drops_it_after():
    floor = G.floor_plan([POST], BOUNDS)
    mem = G.Memory(floor, G.clearance(floor), mppi.DT)
    hit, none = np.array([[1.0, 1.0]]), np.empty((0, 2))
    iy, ix, _ = G.cells(floor, hit[0])
    keep = round(G.MEMORY_S / mppi.DT)
    assert mem.grid(hit, 0).occ[iy, ix]
    assert all(mem.grid(none, k).occ[iy, ix] for k in range(1, keep + 1))  # unseen for MEMORY_S: kept
    assert not mem.grid(none, keep + 1).occ[iy, ix]  # then dropped
    assert mem.grid(hit, keep + 2).occ[iy, ix] and mem.grid(none, 2 * keep + 2).occ[iy, ix]  # seen again
    np.testing.assert_array_equal(mem.grid(none, 3 * keep).occ, floor.occ)  # the floor plan stays


CORRIDOR = [(2.0, 0.85, 12.0, 0.1), (2.0, -0.85, 12.0, 0.1)]  # faces at y = +-0.8
STANDING = np.array([[2.5, 0.0, 0.0, 0.0]])


def test_the_field_is_sealed_when_a_standing_person_closes_the_way():
    """Decision 34: a standing person's blocked band closes a 1.6 m corridor; the base, in front of the band
    or inside it (its own cell blocked, so its nearest free cell counts), finds no way to the carrot."""
    walking = STANDING + np.array([0.0, 0.0, 0.5, 0.0])
    for rects, person, xy, sealed in (
        (CORRIDOR, STANDING, (1.1, 0.0), True),
        (CORRIDOR, STANDING, (1.6, 0.0), True),  # inside the band
        (CORRIDOR, walking, (1.1, 0.0), False),
        ([POST], STANDING, (1.1, 0.0), False),
        ([POST], STANDING, (1.6, 0.0), False),
    ):
        g = G.floor_plan(rects, BOUNDS)
        assert mppi.field(g, G.clearance(g), person, (5.0, 0.0), xy).sealed == sealed, (rects, person, xy)


def test_a_gap_the_footprint_does_not_fit_through_is_sealed():
    """A wall across the window with a gap: 0.7 m is narrower than the footprint's discs (the way through is
    finite but dear, W_BLOCK), so it is sealed with nobody there; 1.2 m is open."""
    none = np.empty((0, 4))
    for gap, sealed in ((0.7, True), (1.2, False)):
        h = (12.0 - gap) / 2
        g = G.floor_plan([(0.0, -6.0 + h / 2, 0.2, h), (0.0, 6.0 - h / 2, 0.2, h)], BOUNDS)
        f = mppi.field(g, G.clearance(g), none, (2.0, 0.0), (-2.0, 0.0))
        assert f.sealed == sealed and np.isfinite(f.ctg).all(), gap


def test_the_track_keeps_the_last_back_m_of_path_res_apart():
    track = np.zeros((0, 2))
    for x in np.arange(0.0, 3.0, 0.01):
        track = mppi.follow(track, np.array([x, 0.0]))
    assert (np.diff(track[:, 0]) >= G.RES - 1e-9).all() and 2.99 - G.RES < track[-1, 0] <= 2.99
    assert mppi.BACK_M - G.RES < track[-1, 0] - track[0, 0] <= mppi.BACK_M


def test_reverse_steers_the_rear_along_the_track_until_it_is_used_up():
    behind = np.column_stack([np.linspace(-0.1, -2.0, 39), np.zeros(39)])  # newest first
    u, left = mppi.reverse(behind, np.zeros(3))
    np.testing.assert_allclose(u, [-mppi.V_REV, 0.0], atol=1e-12)
    assert len(left) == len(behind)
    u, _ = mppi.reverse(behind + np.array([0.0, 0.3]), np.zeros(3))
    assert u[1] < 0  # the track to the rear's left (the base's +y): the rear swings to +y, yaw falls
    _, left = mppi.reverse(behind, np.array([-1.0, 0.0, 0.0]))
    assert len(left) == 20 and (left[:, 0] < -1.0).all()  # the points passed are dropped
    assert not len(mppi.reverse(behind, np.array([-2.1, 0.0, 0.0]))[1])  # used up


def test_a_stalled_chain_backs_off_along_its_track_when_sealed_and_not_when_a_way_exists():
    """It backs off when due and sealed; not with a way round, nor within BACK_EVERY_S of the last back-off;
    and it stops at once when the reverse command held over the horizon would reach occupancy (a wall
    across its track 0.5 m behind the base)."""
    pose = np.array([1.1, 0.0, 0.0])
    track = np.column_stack([np.linspace(-0.9, 1.1, 41), np.zeros(41)])
    n = round(mppi.STALL_S / mppi.DT)
    due = mppi.start()._replace(trail=np.tile([*pose[:2], 0.0], (n, 1)), track=track,
                                stuck=round(mppi.BACK_AFTER_S / mppi.DT))  # fmt: skip
    k0, behind = 1000, (0.55, 0.0, 0.1, 1.6)
    for rects, last, started, backing in (
        (CORRIDOR, -np.inf, True, True),
        ([POST], -np.inf, False, False),
        (CORRIDOR, k0 - 1, False, False),
        ([*CORRIDOR, behind], -np.inf, True, False),
    ):
        g = G.floor_plan(rects, BOUNDS)
        chain = due._replace(last=last)
        for k in range(k0, k0 + 25):
            y, chain = mppi.step(chain, pose, np.zeros(2), (5.0, 0.0), g, G.clearance(g), STANDING, 7, k)
        assert (chain.last == k0) == started and (len(chain.back) > 0) == backing, rects
        if backing:  # straight back along the track, v_x smoothed towards -V_REV
            assert -mppi.V_REV < y[0] < -0.9 * mppi.V_REV and abs(y[1]) < 1e-9
