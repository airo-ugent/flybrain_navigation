"""The yield rule of sim/scenes/people.Crowd on a synthetic corridor (values as t1_scenes.yaml proposes)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from flybrain.teacher import drive as td
from flybrain.teacher import labels
from sim.scenes import people as pp
from sim.scenes import t1

DT = 0.02
RULE = pp.Yield(
    d_m=1.5,
    half_angle_deg=60.0,
    stop_s=0.5,
    wait_s=3.0,
    side_m=0.4,
    pass_m=0.5,
    wall_clear_m=0.35,
    axis_gap_m=0.7,
    hyst_m=0.3,
    hyst_deg=15.0,
    turn_s=6.0,
    back_m=2.0,
)
WALKER = pp.Person("w", ((0.0, 0.0), (10.0, 0.0)), 1.0, 0.0, 1.0, (1.0, 0.0, 1.0))  # along +x
ROBOT = (4.0, 0.0, math.pi)  # standing on the person's path, facing them
AWAY = (4.0, 30.0, 0.0)  # out of every cone


def corridor(half_width: float, right: float | None = None) -> t1.FloorPlan:
    """Two walls along x whose faces lie half_width from the path (the right one ``right``, if given)."""
    right = half_width if right is None else right
    return t1.shapes([(5.0, half_width + 0.05, 20.0, 0.1), (5.0, -right - 0.05, 20.0, 0.1)])


def run(crowd: pp.Crowd, robot, seconds: float) -> np.ndarray:
    """The person's poses (T, 3), the robot at ``robot`` (a pose, or a function of the step's time)."""
    out = []
    for k in range(round(seconds / DT)):
        out.append(crowd.step(robot(k * DT) if callable(robot) else robot)[0].copy())
    return np.array(out)


def test_person_stops_for_the_robot_and_resumes_when_clear():
    c = pp.Crowd((WALKER,), pp.Yield(**{**RULE.__dict__, "wait_s": 100.0}), corridor(2.0), DT)
    xy = run(c, ROBOT, 5.0)
    front = ROBOT[0] - pp.safety.HX  # the bumper's face towards the person
    assert front - 1.5 < xy[-1, 0] < front - 1.0  # stopped within d_m, short of it by the slowing
    assert np.hypot(*c.velocity()[0]) == 0.0
    stopped = xy[-1, 0]
    xy = run(c, AWAY, 2.0)
    assert xy[-1, 1] == 0.0 and xy[-1, 0] > stopped + 0.5  # back on the path and walking on
    assert np.hypot(*c.velocity()[0]) == pytest.approx(1.0)


def test_person_steps_aside_when_free_and_not_when_blocked():
    free = pp.Crowd((WALKER,), RULE, corridor(2.0), DT)
    xy = run(free, ROBOT, 4.0)
    assert xy[-1, 1] == pytest.approx(-0.4)  # robot dead ahead: the right
    side = pp.Crowd((WALKER,), RULE, corridor(2.0), DT)
    xy = run(side, (4.0, 0.3, math.pi), 4.0)
    assert xy[-1, 1] == pytest.approx(-0.4)  # robot on their left: the right
    left = pp.Crowd((WALKER,), RULE, corridor(2.0), DT)
    xy = run(left, (4.0, -0.3, math.pi), 4.0)
    assert xy[-1, 1] == pytest.approx(0.4)  # robot on their right: the left
    blocked = pp.Crowd((WALKER,), RULE, corridor(0.6), DT)  # 0.6 - 0.4 < wall_clear_m
    xy = run(blocked, ROBOT, 4.0)
    assert (xy[:, 1] == 0.0).all() and np.hypot(*blocked.velocity()[0]) == 0.0


def passed(walls, seconds: float = 12.0):
    """The person's poses round ROBOT in ``walls``, their least clearance to its outline (capsule surface)
    and to the walls (axis)."""
    c = pp.Crowd((WALKER,), RULE, walls, DT)
    xy = run(c, ROBOT, seconds)
    outline = pp.safety.to_world(pp.safety.OUTLINE, ROBOT)
    return xy, pp.safety.point_distance(xy[:, :2], outline).min() - pp.PED_R, walls.clearance(xy[:, :2]).min()


def test_a_stopped_person_walks_round_the_robot_after_wait_s():
    xy, robot, wall = passed(corridor(2.0))  # robot dead ahead: the right first
    still = np.flatnonzero(np.hypot(*np.diff(xy[:, :2], axis=0).T) == 0.0)
    stood = len(still) * DT + RULE.side_m / WALKER.speed  # standing, and stepping aside
    assert stood == pytest.approx(RULE.wait_s, abs=2 * DT)  # wait_s, then round the robot
    assert xy[:, 1].min() == pytest.approx(-(pp.safety.HY + RULE.pass_m + pp.PED_R))  # beside the outline
    assert robot == pytest.approx(RULE.pass_m) and wall >= RULE.wall_clear_m
    assert xy[-1, 1] == 0.0 and xy[-1, 0] > ROBOT[0] + 3.0  # back on their path beyond the robot, walking on
    np.testing.assert_array_equal(passed(corridor(2.0))[0], xy)  # deterministic


def test_the_detour_takes_the_free_side_and_none_when_both_are_blocked():
    xy, robot, wall = passed(corridor(2.0, right=0.9))  # the right leaves 0.9 - 1.07 m: too near the wall
    assert xy[:, 1].min() == pytest.approx(-RULE.side_m)  # stepped aside to the right, then
    assert xy[:, 1].max() == pytest.approx(pp.safety.HY + RULE.pass_m + pp.PED_R)  # passed on the left
    assert robot == pytest.approx(RULE.pass_m) and wall >= RULE.wall_clear_m and xy[-1, 0] > ROBOT[0] + 3.0
    xy, robot, _ = passed(corridor(0.6), 8.0)  # neither side: they stand (until wait_s + turn_s)
    assert (xy[-100:, :2] == xy[-1, :2]).all() and xy[-1, 0] < ROBOT[0] - 1.0 and robot > RULE.pass_m


def test_the_detour_keeps_axis_gap_m_from_another_person():
    standing = pp.Person("s", ((3.6, -1.07), (3.6, -1.0)), 0.5, 0.0, 100.0, (0.0, 1.0, 0.0))  # right of it
    c = pp.Crowd((WALKER, standing), RULE, corridor(2.0), DT)
    xy = run(c, ROBOT, 12.0)
    assert xy[:, 1].max() > 1.0 and xy[-1, 0] > ROBOT[0] + 3.0  # round the robot on the left instead


def flips(rule) -> int:
    """How often the person's yield switches while the robot's face swings 0.1 m about d_m ahead of them,
    in and out of the cone at alternate steps."""
    c = pp.Crowd((WALKER,), rule, corridor(2.0), DT)
    out, was = 0, False
    for k in range(round(3.0 / DT)):
        d = rule.d_m + (0.05 if k % 2 else -0.05)
        c.step((c.pose[0, 0] + d + pp.safety.HX, 0.0, math.pi))
        out, was = out + (c.yielding[0] != was), c.yielding[0]
    return out


def test_a_person_at_the_cone_edge_does_not_flip():
    assert flips(RULE) == 1  # yields once and keeps yielding inside d_m + hyst_m
    assert flips(pp.Yield(**{**RULE.__dict__, "hyst_m": 0.0, "hyst_deg": 0.0})) > 100  # every step


def test_the_time_stood_survives_a_one_step_exit_and_the_detour_comes_after_wait_s():
    def first_detour(exit_at=-2):
        c = pp.Crowd((WALKER,), RULE, corridor(2.0), DT)
        for k in range(round(8.0 / DT)):
            if k == exit_at:  # one step out of the cone: towards the path, the yield's state kept
                stood, target = c.stood[0], c.target[0].copy()
                c.step(AWAY)
                assert c.stood[0] == stood and (c.target[0] == target).all() and c.aside[0, 1] > -RULE.side_m
                continue
            c.step(ROBOT)
            if k == exit_at + 1:  # back in: the same yield goes on
                assert c.stood[0] == stood + DT and (c.target[0] == target).all()
            if len(c.via[0]):
                return k, c.stood[0]
        raise AssertionError("no detour")

    k0, stood0 = first_detour()
    k1, stood1 = first_detour(exit_at=k0 - 50)  # aside and standing for a while by then
    assert stood0 == pytest.approx(RULE.wait_s, abs=DT) and stood1 == pytest.approx(stood0)
    assert k1 == k0 + 1  # one step later: the exit step does not count as standing


def test_the_time_stood_survives_a_one_step_exit_for_a_person_standing_on_their_path():
    c = pp.Crowd((WALKER,), pp.Yield(**{**RULE.__dict__, "wait_s": 100.0}), corridor(0.6), DT)  # no side step
    run(c, ROBOT, 5.0)
    stood = c.stood[0]
    assert stood > 1.0 and not c.aside[0].any()  # standing on their path
    c.step(AWAY)  # one step out of the cone: the rate rises, the yield's state is kept
    assert c.stood[0] == stood and 0.0 < c.rate[0] < 1.0
    c.step(ROBOT)
    assert c.stood[0] == stood + DT
    run(c, AWAY, 1.0)  # walking on at full speed: this yield is over
    assert c.stood[0] == 0.0 and c.rate[0] == 1.0 and np.isnan(c.anchor[0]).all()


def test_the_cone_stays_where_the_person_first_yielded_while_they_stand_aside():
    """The robot moves, once they stand aside, to a pose inside the widened cone read from where they
    first yielded but outside the one read from where they stand: they keep yielding."""
    c = pp.Crowd((WALKER,), pp.Yield(**{**RULE.__dict__, "wait_s": 100.0}), corridor(2.0), DT)
    xy = run(c, ROBOT, 4.0)
    first = c.anchor[0].copy()
    assert xy[-1, 1] == pytest.approx(-RULE.side_m) and first[1] == 0.0 and first[0] < xy[-1, 0]
    side = (first[0] + 0.55, 1.85, math.pi / 2)  # ahead and to their left
    own = pp.Crowd((WALKER,), RULE, corridor(2.0), DT)
    own.pose = c.pose.copy()  # the same pose, no anchor
    assert c.ahead(side)[1][0] and not own.ahead(side)[1][0]
    xy = run(c, side, 2.0)
    assert c.yielding[0] and (xy == xy[-1]).all() and (c.anchor[0] == first).all()  # stands aside
    xy = run(c, AWAY, 2.0)
    assert xy[-1, 1] == 0.0 and xy[-1, 0] > xy[0, 0] + 0.5 and np.isnan(c.anchor[0]).all()  # walks on


def test_a_person_with_no_free_side_turns_back_after_turn_s_and_resumes_when_clear():
    c = pp.Crowd((WALKER,), RULE, corridor(0.6), DT)  # no side step, no detour side
    xy = run(c, ROBOT, 16.0)
    dx = np.diff(xy[:, 0])
    stop, turn = np.argmax(dx == 0.0), np.argmax(dx < 0.0)
    assert (turn - stop) * DT == pytest.approx(RULE.wait_s + RULE.turn_s, abs=2 * DT)
    assert abs(xy[turn + 1, 2]) == pytest.approx(math.pi)  # walking back, facing the way they walk
    outline = pp.safety.to_world(pp.safety.OUTLINE, ROBOT)
    gap = pp.safety.point_distance(xy[-1:, :2], outline)[0] - pp.PED_R
    assert gap == pytest.approx(RULE.back_m, abs=0.05) and (xy[-50:] == xy[-1]).all()  # waits there
    assert xy[-1, 0] < xy[stop, 0] - 0.5 and (xy[:, 1] == 0.0).all() and np.hypot(*c.velocity()[0]) == 0.0
    xy = run(c, AWAY, 6.0)  # the robot gone: they walk on along their path
    assert xy[-1, 0] > ROBOT[0] and np.hypot(*c.velocity()[0]) == pytest.approx(1.0)
    assert np.isnan(c.back[0]) and np.isnan(c.anchor[0]).all()


def test_a_person_turning_back_does_not_walk_into_the_robot_behind_them():
    c = pp.Crowd((WALKER,), RULE, corridor(0.6), DT)
    while not c.back[0] < c.clock[0]:  # until they turn back
        c.step(ROBOT)
    at = c.pose[0].copy()
    behind = (at[0] - 0.5 - pp.safety.HX, 0.0, 0.0)  # the robot's face 0.5 m behind them on their path
    xy = run(c, behind, 1.0)
    assert (xy[:, :2] == at[:2]).all()  # the step back towards it is not clear: they stand
    xy = run(c, AWAY, 3.0)  # the robot gone: they walk on along their path
    assert np.isnan(c.back[0]) and xy[-1, 0] > at[0] + 0.5


def test_a_person_turning_back_from_aside_retraces_the_step_aside_at_walking_speed():
    """A box whose near corner lies 0.36 m behind where they stand aside: a diagonal walk back would cut past
    it under wall_clear_m. They retrace the step aside, then walk back along the path."""
    xs = run(pp.Crowd((WALKER,), RULE, corridor(0.8), DT), ROBOT, 5.0)[-1, 0]  # where they stand aside
    box = (xs - 0.36 - 0.25, -RULE.side_m - 0.25, 0.5, 0.5)
    plan = t1.shapes([(5.0, 0.85, 20.0, 0.1), (5.0, -0.85, 20.0, 0.1), box])
    c = pp.Crowd((WALKER,), RULE, plan, DT)
    xy = run(c, ROBOT, 20.0)
    assert np.isfinite(c.back[0]) and xy[-1, 0] < xs - 0.5 and xy[-1, 1] == 0.0  # turned back, on the path
    assert plan.clearance(xy[:, :2]).min() >= RULE.wall_clear_m
    assert (np.hypot(*np.diff(xy[:, :2], axis=0).T) / DT).max() == pytest.approx(WALKER.speed)


def test_the_step_back_waits_while_the_robot_is_in_the_way():
    c = pp.Crowd((WALKER,), pp.Yield(**{**RULE.__dict__, "wait_s": 100.0}), corridor(2.0), DT)
    xy = run(c, ROBOT, 4.0)
    assert xy[-1, 1] == pytest.approx(-RULE.side_m)  # aside, to the right
    behind = (xy[-1, 0] - 0.5 - pp.safety.HX, 0.1, 0.0)  # face 0.5 m behind them, beside their path
    assert not c.ahead(behind)[1][0]
    xy = run(c, behind, 1.0)
    assert (xy[:, :2] == xy[-1, :2]).all() and xy[-1, 1] == pytest.approx(-RULE.side_m)  # waits aside
    xy = run(c, AWAY, 2.0)
    assert xy[-1, 1] == 0.0 and xy[-1, 0] > xy[0, 0] + 0.5  # the way clear: back on the path, walking on


def test_a_detour_waits_before_its_last_leg_while_the_robot_is_in_the_way():
    c = pp.Crowd((WALKER,), RULE, corridor(2.0), DT)
    while len(c.via[0]) != 1:
        c.step(ROBOT)
    rejoin = c.via[0][0].copy()
    xy = run(c, (*rejoin, math.pi), 1.0)  # the robot moves onto the rejoin point
    assert (xy == xy[-1]).all() and len(c.via[0]) == 1
    xy = run(c, ROBOT, 3.0)  # and back: the person rejoins and walks on
    assert not len(c.via[0]) and xy[-1, 1] == 0.0 and xy[-1, 0] > rejoin[0]


def test_a_detouring_person_does_not_yield():
    c = pp.Crowd((WALKER,), RULE, corridor(2.0), DT)
    while not len(c.via[0]):
        c.step(ROBOT)
    run(c, ROBOT, 0.52)  # on the first leg, out of the narrow cone: passing released
    for _ in range(100):  # then the robot 1 m ahead of the detouring person, facing them
        at = c.pose[0]
        c.step((at[0] + math.cos(at[2]), at[1] + math.sin(at[2]), at[2] + math.pi))
        assert not (len(c.via[0]) and c.yielding[0])


def test_a_room_with_nobody_steps():
    c = pp.Crowd((), RULE, corridor(2.0), DT)  # a plan with no walkable section keeps zero walkers
    assert c.step(ROBOT).shape == (0, 3) and c.velocity().shape == (0, 2)


def test_people_are_deterministic_given_the_robot():
    def robot(t):  # drives at the person, then turns off the path
        return (6.0 - 0.3 * t, 0.2 * max(t - 4.0, 0.0), math.pi)

    people = (WALKER, pp.Person("v", ((2.0, -1.5), (2.0, 1.5)), 0.7, 1.0, 2.0, (0.0, 1.0, 0.0)))
    a, b = (run(pp.Crowd(people, RULE, corridor(2.0), DT), robot, 12.0) for _ in range(2))
    np.testing.assert_array_equal(a, b)
    assert (np.diff(a[:, 0]) == 0.0).any() and (a[:, 1] != 0.0).any()  # it stood and stepped aside


def test_without_the_robot_people_walk_as_scripted():
    c = pp.Crowd((WALKER,), RULE, corridor(2.0), DT)
    xy = run(c, AWAY, 15.0)
    want = np.array([pp.pose(WALKER, (k + 1) * DT) for k in range(len(xy))])
    np.testing.assert_allclose(xy[:, :2], want[:, :2], atol=1e-9)


def test_labels_see_the_velocities_the_teacher_read():
    """Without a people_vel stream labels take backward differences of the positions (float64), which equal
    the teacher's velocities to round-off from step 1 on; float32 positions do not. Step 0 copies step 1's
    (test below for the recorded stream)."""
    c = pp.Crowd((WALKER,), RULE, corridor(2.0), DT)
    xy, read = [], []
    for _ in range(round(8.0 / DT)):  # walks, yields, steps aside, walks on
        xy.append(c.pose[:, :2].copy())
        read.append(td.people_states(c.pose[:, :2], c.prev)[:, 2:])
        c.step(ROBOT)
    xy, read, t = np.array(xy), np.array(read), np.arange(len(xy)) * DT
    np.testing.assert_allclose(labels.people_states(xy, t)[1:, :, 2:], read[1:], rtol=0, atol=1e-12)
    assert np.abs(labels.people_states(xy.astype(np.float32), t)[1:, :, 2:] - read[1:]).max() > 1e-6


def test_labels_reproduce_the_driven_command_from_step_0_with_a_person_in_the_cone():
    """As t1_batch records an episode: people_pose and people_vel (float64) as the teacher read them. The
    person starts with the robot in their cone, so the velocity read at step 0 (from pose(-dt), full speed)
    is not step 1's (slowing). With people_vel labels reproduce every driven command; without, step 0
    differs."""
    walls = [(5.0, 2.05, 20.0, 0.1), (5.0, -2.05, 20.0, 0.1)]
    bounds = (-6.0, -3.0, 16.0, 3.0)
    origins = np.array([[0.265, 0.2175], [-0.265, -0.2175]])
    az, scan = np.full((2, 4), 0.3), np.full((2, 4), np.inf)  # no scan hits: the floor plan and the person
    robot = np.array([1.6, 0.0, math.pi])  # outline 1.24 m ahead of the person at the start: in the cone
    c = pp.Crowd((WALKER,), RULE, corridor(2.0), DT)
    assert c.ahead(robot)[0][0]
    drv = td.Driver(walls, bounds, origins, 4, False)
    z = {k: [] for k in ("odom_pose", "people_pose", "people_vel", "y")}
    for k in range(6):
        read = td.people_states(c.pose[:, :2], c.prev)
        _, y = drv.step(k, robot, np.zeros(2), (-4.0, 0.0), scan, az, read)
        for key, val in zip(z, (robot, c.pose.copy(), c.velocity(), y), strict=True):
            z[key].append(np.array(val))
        c.step(robot)  # the robot stands: the twist stays zero
    z = {k: np.array(v) for k, v in z.items()}
    n = len(z["y"])
    z.update(t=np.arange(n) * DT, scan=np.repeat(scan[None], n, 0), lidar_azimuth=az, lidar_origin=origins,
             twist_fk=np.zeros((n, 3)), floor_rects=np.array(walls), floor_bounds=np.array(bounds),
             route=np.array([[1.6, 0.0], [-4.0, 0.0]]), carrot=np.tile([-4.0, 0.0], (n, 1)))  # fmt: skip
    assert not np.allclose(z["people_vel"][0], z["people_vel"][1])  # slowing from step 1
    np.testing.assert_array_equal(labels.label(z, seed=4)["y"], z["y"])
    y = labels.label({k: v for k, v in z.items() if k != "people_vel"}, seed=4)["y"]
    assert not np.array_equal(y[0], z["y"][0])
