"""The robot: walking, turning, seeing, measuring and bumping, in one of the real scenes."""

import numpy as np
import pytest

from vlmrl import go2, scenes

if not scenes.FOLDER.exists():
    pytest.skip("needs the rooms, see jobs/get_rooms.sh", allow_module_level=True)


@pytest.fixture(scope="module")
def room():
    return scenes.load_scene("chair_05")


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


def test_stands_still(room):
    dog = go2.Go2(room)
    dog.walk(speed=0, heading=0, seconds=3)
    assert np.hypot(*dog.position) < 0.1


def test_distance_is_to_the_edge_of_the_target_and_not_its_middle(room):
    chair = room.body("chair_target").pos  # its seat is 0.48 by 0.44 m
    middle = np.hypot(*chair[:2])
    assert middle - 0.33 < go2.Go2(room).distance_to("chair_target") < middle - 0.22
    assert go2.Go2(room, x=chair[0], y=chair[1]).distance_to("chair_target") == 0


def test_distance_to_a_couch_from_the_side_and_from_the_front():
    couch = scenes.load_scene("couch_01")
    body = couch.body("couch_target")
    turned = 2 * np.arctan2(body.quat[3], body.quat[0])
    ahead = np.array([np.cos(turned), np.sin(turned)])
    beside = np.array([-ahead[1], ahead[0]])
    distances = []
    for way in (ahead, beside):
        x, y = body.pos[:2] + 3 * way
        distances.append(3 - go2.Go2(couch, x=x, y=y).distance_to("couch_target"))
    # A couch is wider than it is deep, so its edge is farther out on one side.
    assert 0.2 < min(distances) < max(distances) < 1.2
    assert max(distances) - min(distances) > 0.1


def test_notices_what_it_bumps_into(room):
    chair = room.body("chair_target").pos
    dog = go2.Go2(room, x=chair[0] - 1.2, y=chair[1])
    dog.walk(speed=0.6, heading=0, seconds=0.4)
    assert dog.touched == set()
    dog.walk(speed=0.6, heading=0, seconds=2)
    assert dog.touched == {"chair_target"}


def test_remembers_a_bump_after_walking_away(room):
    chair = room.body("chair_target").pos
    dog = go2.Go2(room, x=chair[0] - 1, y=chair[1])
    dog.walk(speed=0.6, heading=0, seconds=2)
    dog.walk(speed=-0.3, heading=0, seconds=2)
    assert dog.touched == {"chair_target"}


def test_sees_the_room_from_its_head(room):
    picture = go2.Go2(room).look()
    assert picture.shape == (336, 336, 3)
    assert picture.std() > 10  # not one flat color
