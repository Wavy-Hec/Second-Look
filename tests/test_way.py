"""From boxes in the picture to the way the robot goes. Boxes are left, top, right and bottom."""

import numpy as np
import pytest

from second_look.vlm import way

TARGET = [450, 300, 550, 600]  # straight ahead, 1.8 m away
AHEAD = [400, 400, 600, 800]  # right in front of it, 0.6 m away


def meters_to_the_side(turn, ahead):
    """How far to the right the robot is after walking this far ahead."""
    return ahead * np.tan(turn * way.FULL_TURN)


def test_the_turn_is_the_angle_to_the_middle_of_the_box():
    # The picture ends at 45 degrees, which is a turn of 1.
    assert way.turn_to([[1000, 0, 1000, 9], [900, 0, 1100, 9]]) == pytest.approx(1)
    assert way.turn_to([[400, 0, 600, 9]]) == 0
    # Halfway to the edge is more than half of 45 degrees, because the picture is flat.
    assert 45 * way.turn_to([[200, 0, 300, 9]]) == pytest.approx(-26.57, abs=0.01)


def test_the_middle_one_of_three_boxes_counts():
    boxes = [[600, 0, 800, 9], [0, 0, 10, 9], [500, 0, 700, 9]]
    assert way.turn_to(boxes) == way.turn_to([[500, 0, 700, 9]]) > 0


def test_an_empty_box_says_nothing_about_the_turn():
    assert way.turn_to([[0, 0, 0, 0], [500, 0, 700, 9]]) == way.turn_to([[500, 0, 700, 9]])
    assert way.turn_to([[0, 0, 0, 0]]) is None
    assert way.turn_to([]) is None


def test_the_lower_a_box_ends_the_nearer_the_thing_is():
    # The lower end of the picture is 45 degrees down, so the floor there is as far ahead as the
    # camera is high. Halfway down to it is twice as far.
    assert way.place([400, 0, 600, 1000]).ahead == pytest.approx(way.EYE)
    assert way.place([400, 0, 600, 750]).ahead == pytest.approx(2 * way.EYE)


def test_a_thing_stays_where_it_is_when_the_camera_tips_down():
    # The same spot on the floor, seen by a level camera and by one that looks 5 degrees down.
    tip, below = np.radians(5), np.radians(12)
    level = way.place([400, 0, 600, 500 + 500 * np.tan(below)])
    tipped = way.place([400, 0, 600, 500 + 500 * np.tan(below - tip)], nose_down=tip)
    assert tipped.ahead == pytest.approx(level.ahead)


def test_a_box_tells_where_the_sides_of_the_thing_are():
    thing = way.place([250, 0, 1000, 750])
    assert thing.left == pytest.approx(-0.5 * thing.ahead)
    assert thing.right == pytest.approx(thing.ahead)


@pytest.mark.parametrize("bottom", [100, 500, 510])
def test_what_hangs_on_a_wall_or_is_very_far_away_has_no_place_on_the_floor(bottom):
    assert way.place([400, 0, 600, bottom]) is None


def test_goes_straight_to_the_target_when_nothing_is_in_the_way():
    beside, behind = [900, 400, 1000, 700], [400, 300, 600, 560]
    assert way.turn_around([TARGET], []) == way.turn_to([TARGET])
    assert way.turn_around([TARGET], [beside, behind]) == way.turn_to([TARGET])


@pytest.mark.parametrize("shift, side", [(-60, 1), (60, -1)])
def test_goes_past_a_thing_on_the_nearer_side_with_room_to_spare(shift, side):
    left, top, right, bottom = AHEAD
    thing = way.place([left + shift, top, right + shift, bottom])
    turn = way.turn_around([TARGET], [[left + shift, top, right + shift, bottom]])
    edge = thing.right if side == 1 else thing.left
    assert meters_to_the_side(turn, thing.ahead) == pytest.approx(edge + side * way.ROOM)


def test_the_target_is_not_in_its_own_way():
    # Qwen's list has the target in it too, and here its box ends lower, so it looks nearer.
    again = [445, 305, 560, 620]
    assert way.turn_around([TARGET], [again]) == way.turn_to([TARGET])


def test_an_empty_box_does_not_make_the_target_stand_in_its_own_way():
    empty = [0, 0, 0, 0]
    assert way.turn_around([empty, TARGET, empty], [TARGET]) == way.turn_to([TARGET])


def test_something_in_front_of_the_target_is_not_taken_for_the_target():
    in_front = [440, 480, 560, 700]  # covers the lower part of the target
    assert way.turn_around([TARGET], [in_front]) != way.turn_to([TARGET])


@pytest.mark.parametrize("box", [[0, 0, 1000, 676], [4, 2, 997, 1000]])
def test_a_box_over_the_whole_view_does_not_count(box):
    # Nothing could be seen past a thing like that, but Qwen sees the target. The first one is from
    # a real run, where the robot turned away from it with a clear path ahead.
    assert way.turn_around([TARGET], [box]) == way.turn_to([TARGET])


@pytest.mark.parametrize("box", [[0, 380, 1000, 760], [0, 0, 700, 760], [300, 0, 1000, 760]])
def test_a_box_over_most_of_the_view_does_count(box):
    # A couch right in front, or a bookshelf. The robot could see the target over or past those.
    assert way.turn_around([TARGET], [box]) != way.turn_to([TARGET])


def test_does_not_squeeze_between_two_things():
    left, right = [250, 400, 450, 800], [560, 400, 760, 800]
    turn = way.turn_around([TARGET], [left, right])
    aside = meters_to_the_side(turn, way.place(left).ahead)
    assert aside == pytest.approx(way.place(left).left - way.ROOM) or aside == pytest.approx(
        way.place(right).right + way.ROOM
    )


def test_takes_the_way_closest_to_the_target_not_to_straight_ahead():
    target, thing = [650, 300, 750, 600], [480, 400, 700, 800]  # the target is off to the right
    assert way.turn_around([target], [thing]) > way.turn_to([target])


@pytest.mark.parametrize("going", [0.7, -0.7, 2.5, -2.5])  # a turn of 2.5 is more than 90 degrees
def test_stays_on_the_side_where_it_was_already_going(going):
    for shift in (-20, 0, 20):  # the nearer side changes, as it does when the boxes wobble
        thing = [AHEAD[0] + shift, AHEAD[1], AHEAD[2] + shift, AHEAD[3]]
        assert way.turn_around([TARGET], [thing], going=going) * going > 0


def test_goes_to_the_target_as_soon_as_that_way_is_clear():
    beside = [900, 400, 980, 700]
    assert way.turn_around([TARGET], [beside], going=0.7) == way.turn_to([TARGET])


def test_turns_away_again_when_it_turned_back_too_early():
    # It was passing something on its left, turned back to the target, and now the corner is right
    # there again. In degrees, the far side of the thing would be closer to where it's going.
    corner = [0, 400, 62, 950]
    assert way.turn_around([TARGET], [corner], going=-0.55) > 0


def test_there_is_always_a_way():
    random = np.random.default_rng(0)
    for _ in range(2000):
        corners = np.sort(random.integers(0, 1001, (6, 2, 2)), axis=1)
        target, *things = [[*low, *high] for low, high in corners.tolist()]
        way.turn_around([target], things)  # it would crash if every way were blocked


def test_does_not_turn_without_a_box_around_the_target():
    assert way.turn_around([], [AHEAD]) is None
