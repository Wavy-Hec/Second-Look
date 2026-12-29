"""The robot: walking, turning, seeing, measuring and bumping, in one of the real rooms."""

import mujoco
import numpy as np
import pytest

from second_look import go2, rooms

if not rooms.FOLDER.exists():
    pytest.skip("needs the rooms, see jobs/get_rooms.sh", allow_module_level=True)


@pytest.fixture(scope="module")
def room():
    return rooms.load_room("chair_05")


def lowest(dog, speed, heading, seconds):
    """Walk, and return the lowest the body got."""
    heights = []
    for _ in range(round(seconds / 0.1)):
        dog.walk(speed, heading, seconds=0.1)
        heights.append(dog.data.qpos[2])
    return min(heights)


def test_walks_as_fast_as_it_is_told(room):
    for speed in (0.3, 0.6, 1.0):
        dog = go2.Go2(room, x=-4)
        dog.walk(speed, heading=0, seconds=1)
        start = dog.position
        dog.walk(speed, heading=0, seconds=3)
        assert (dog.position - start)[0] / 3 == pytest.approx(speed, abs=0.12)
        assert abs((dog.position - start)[1]) < 0.15


@pytest.mark.parametrize("degrees", [45, -90, 135, 180])
def test_turns_any_way_without_sinking(room, degrees):
    dog = go2.Go2(room, x=-4)
    assert lowest(dog, 0.3, np.radians(degrees), seconds=5) > 0.27
    off = go2.wrap(dog.heading - np.radians(degrees))
    assert abs(np.degrees(off)) < 6


def test_starts_where_it_is_put(room):
    dog = go2.Go2(room, x=-3, y=1, heading=np.radians(100))
    assert dog.position == pytest.approx([-3, 1])
    assert np.degrees(dog.heading) == pytest.approx(100)


def test_knows_how_far_its_nose_tips_down(room):
    dog = go2.Go2(room, heading=np.radians(100))
    half = np.radians(10) / 2
    level = dog.data.qpos[3:7].copy()
    mujoco.mju_mulQuat(dog.data.qpos[3:7], level, np.array([np.cos(half), 0, np.sin(half), 0]))
    assert np.degrees(dog.nose_down) == pytest.approx(10)


def test_stands_still(room):
    dog = go2.Go2(room)
    dog.walk(speed=0, heading=0, seconds=3)
    assert np.hypot(*dog.position) < 0.1


def test_distance_is_to_the_edge_of_the_target_and_not_its_middle(room):
    chair = room.body("chair_target").pos  # its seat is 0.48 by 0.44 m
    middle = np.hypot(*chair[:2])
    assert middle - 0.33 < go2.Go2(room).distance_to("chair_target") < middle - 0.22
    assert go2.Go2(room, x=chair[0], y=chair[1]).distance_to("chair_target") == 0


def test_distance_to_a_couch_from_its_side_and_from_its_front():
    couch = rooms.load_room("couch_01")
    body = couch.body("couch_target")
    turned = 2 * np.arctan2(body.quat[3], body.quat[0])
    side = np.array([np.cos(turned), np.sin(turned)])
    front = np.array([side[1], -side[0]])
    # Half the couch's width and depth, measured by shooting rays at it from every side.
    for way, half in ((side, 0.545), (front, 0.29)):
        x, y = body.pos[:2] + 3 * way
        assert go2.Go2(couch, x=x, y=y).distance_to("couch_target") == pytest.approx(
            3 - half, abs=0.01
        )


def test_notices_what_it_bumps_into(room):
    chair = room.body("chair_target").pos
    dog = go2.Go2(room, x=chair[0] - 1.2, y=chair[1])
    dog.walk(speed=0.6, heading=0, seconds=0.4)
    assert dog.touched == set()
    dog.walk(speed=0.6, heading=0, seconds=2)
    assert dog.touched == {"chair_target"}


def ground_with(shape, size, position, turned=0):
    """Empty ground with one thing on it, whose shape is turned by some degrees."""
    spec = rooms.empty_ground()
    half = np.radians(turned) / 2
    thing = spec.worldbody.add_body(name="thing", pos=position)
    turn = [np.cos(half), 0, 0, np.sin(half)]
    thing.add_geom(type=shape, size=size, quat=turn, rgba=[1, 0, 0, 1])
    return spec.compile()


@pytest.mark.parametrize("shape", [mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_BOX])
def test_feels_things_of_any_shape(shape):
    # MuJoCo lists a ball before the robot's own shapes and a box after them.
    dog = go2.Go2(ground_with(shape, size=[0.1, 0.1, 0.1], position=[0.4, 0, 0.35]))
    dog.move(np.zeros(2))
    assert dog.touched == {"thing"}


def test_distance_to_a_plank_that_lies_across():
    along = ground_with(mujoco.mjtGeom.mjGEOM_BOX, [1, 0.1, 0.1], [3, 0, 0.1])
    across = ground_with(mujoco.mjtGeom.mjGEOM_BOX, [1, 0.1, 0.1], [3, 0, 0.1], turned=90)
    assert go2.Go2(along).distance_to("thing") == pytest.approx(2.0)
    assert go2.Go2(across).distance_to("thing") == pytest.approx(2.9)


def test_remembers_a_bump_after_walking_away(room):
    chair = room.body("chair_target").pos
    dog = go2.Go2(room, x=chair[0] - 1, y=chair[1])
    dog.walk(speed=0.6, heading=0, seconds=2)
    dog.walk(speed=-0.3, heading=0, seconds=2)
    assert dog.touched == {"chair_target"}


def test_sees_what_is_in_front_of_it():
    ground = ground_with(mujoco.mjtGeom.mjGEOM_BOX, [0.1, 0.1, 0.3], [2, 0, 0.3])  # a red box
    picture = go2.Go2(ground).look().astype(int)
    assert picture.shape == (640, 640, 3)
    red = picture[:, :, 0] - picture[:, :, 1] > 60
    assert red[:, 280:360].any()
    assert not red[:, :200].any() and not red[:, 440:].any()
    looking_away = go2.Go2(ground, heading=np.pi).look().astype(int)
    assert not (looking_away[:, :, 0] - looking_away[:, :, 1] > 60).any()


def test_knows_when_it_fell(room):
    dog = go2.Go2(room)
    assert not dog.fell
    dog.data.qpos[2] = 0.15
    assert dog.fell


def test_feels_after_every_step_of_the_physics(monkeypatch):
    dog = go2.Go2(rooms.empty_ground().compile())
    felt = []
    monkeypatch.setattr(dog, "feel", lambda: felt.append(dog.data.time))
    dog.move(np.zeros(2))
    assert len(felt) == 10  # once for every 0.002 seconds of physics
