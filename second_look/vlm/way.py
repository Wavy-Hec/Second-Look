"""From the boxes that Qwen draws to the way the robot should go.

A box is the left, top, right and bottom edge of something in the picture, from 0 to 1000. The
picture is flat and ends at 45 degrees to every side. So something at its right end is as far to
the right as it is ahead, and something halfway there is half as far to the right.
"""

from typing import NamedTuple

import numpy as np

FULL_TURN = np.radians(45)  # what a turn of 1 means, which is the edge of the picture
EYE = 0.36  # meters from the floor to the camera while the robot walks
FARTHEST = 7.0  # meters. Beyond this a small mistake in a box moves the thing by meters
ROOM = 0.5  # meters to keep free on each side. The robot itself reaches 0.22 to each side
SAME = 0.5  # two boxes that share more than this are around the same thing


class Thing(NamedTuple):
    """Where something stands on the floor, in meters from the camera."""

    ahead: float
    left: float  # its left edge, counted to the right, so it's negative on the left
    right: float


def turn_to(boxes):
    """The turn toward the middle of the box, the median if there are several, None without any."""
    box = middle_box(boxes)
    return None if box is None else float(np.arctan(side_of(box)) / FULL_TURN)


def turn_around(boxes, things, nose_down=0.0, going=None):
    """The turn toward the target, or past the things that stand in the way.

    `boxes` are around the target, and `things` around everything on the floor, which can include
    the target. `nose_down` is how far the camera is tipped forward, in radians. `going` is the turn
    to where the last order pointed, None if there wasn't one.
    """
    box = middle_box(boxes)
    if box is None:
        return None
    goal, target = side_of(box), place(box, nose_down)
    others = [
        place(thing, nose_down)
        for thing in things
        if overlap(thing, box) < SAME and not fills_view(thing)
    ]
    in_front = [thing for thing in others if thing and (not target or thing.ahead < target.ahead)]

    # A way is a spot in the picture, from -1 at the left end to 1 at the right. That's also how far
    # to the right it goes for each meter ahead. Each thing blocks the ways from just left of it to
    # just right of it.
    blocked = [
        ((thing.left - ROOM) / thing.ahead, (thing.right + ROOM) / thing.ahead)
        for thing in in_front
    ]
    ways = [goal, *np.ravel(blocked)]
    clear = [way for way in ways if not any(left < way < right for left, right in blocked)]
    aim = goal
    if goal not in clear and going is not None:
        # Go on past the same side as before, or the robot would turn back and forth whenever the
        # boxes wobble. The limit is 80 degrees, because tan ends at 90.
        aim = np.tan(np.clip(going * FULL_TURN, -1.4, 1.4))
    best = min(clear, key=lambda way: abs(way - aim))
    return float(np.arctan(best) / FULL_TURN)


def middle_box(boxes):
    """The median of the boxes, None without any.

    The one-question prompt asks for 0, 0, 0, 0 when the target is hidden, so a box without any
    width doesn't count.
    """
    boxes = [box for box in boxes if box[0] < box[2]]
    return np.median(boxes, axis=0) if boxes else None


def side_of(box):
    """How far to the side a box is, from -1 at the left end of the picture to 1 at the right."""
    left, _, right, _ = box
    return (left + right) / 1000 - 1


def fills_view(box):
    """Whether a box goes from the left end of the picture to the right, and up to the top.

    Nothing could be seen past a thing like that. So if Qwen sees the target, the box is wrong.
    """
    left, top, right, _ = box
    return left < 10 and top < 10 and right > 990


def overlap(box, other):
    """How much of the area that two boxes cover belongs to both, from 0 to 1."""
    left, top = np.maximum(box[:2], other[:2])
    right, bottom = np.minimum(box[2:], other[2:])
    shared = max(right - left, 0) * max(bottom - top, 0)
    return shared / max(area(box) + area(other) - shared, 1)


def area(box):
    left, top, right, bottom = box
    return (right - left) * (bottom - top)


def place(box, nose_down=0.0):
    """Where something stands on the floor, or None if its box ends too high up for that.

    The box ends where the thing meets the floor. The lower that is in the picture, the nearer the
    thing is. At the lower end a level camera looks 45 degrees down, so the floor there is as far
    ahead as the camera is high.
    """
    left, _, right, bottom = box
    down = np.tan(np.arctan(bottom / 500 - 1) + nose_down)  # meters down for each meter ahead
    if down < EYE / FARTHEST:
        return None
    ahead = EYE / down
    return Thing(ahead, ahead * (left / 500 - 1), ahead * (right / 500 - 1))
