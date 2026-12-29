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
    side = side_of(boxes)
    return None if side is None else float(np.arctan(side) / FULL_TURN)


def turn_around(boxes, things):
    """The turn toward the target, or past the things that stand in the way.

    `boxes` are around the target, and `things` around everything on the floor, which can include
    the target. Of all the clear ways it takes the one closest to the target.
    """
    goal = side_of(boxes)
    if goal is None:
        return None
    target_box = np.median(boxes, axis=0)
    target = place(target_box)
    others = [place(box) for box in things if overlap(box, target_box) < SAME]
    in_front = [thing for thing in others if thing and (not target or thing.ahead < target.ahead)]

    # A way is how far to the right it goes for each meter ahead. The closest clear one leads
    # either straight to the target or just past the edge of something.
    ways = [goal]
    for thing in in_front:
        ways += [(thing.left - ROOM) / thing.ahead, (thing.right + ROOM) / thing.ahead]
    clear = [way for way in ways if not any(blocks(thing, way) for thing in in_front)]
    best = min(clear, key=lambda way: abs(way - goal))
    return float(np.arctan(best) / FULL_TURN)


def side_of(boxes):
    """How far to the side the target is, from -1 at the left end of the picture to 1 at the right.

    The median if there are several boxes, None without any. The one-question prompt asks for
    0, 0, 0, 0 when the target is hidden, so a box without any width doesn't count.
    """
    sides = [(left + right) / 1000 - 1 for left, _, right, _ in boxes if left < right]
    return np.median(sides) if sides else None


def overlap(box, other):
    """How much of the area that two boxes cover belongs to both, from 0 to 1."""
    left, top = np.maximum(box[:2], other[:2])
    right, bottom = np.minimum(box[2:], other[2:])
    shared = max(right - left, 0) * max(bottom - top, 0)
    return shared / max(area(box) + area(other) - shared, 1)


def area(box):
    left, top, right, bottom = box
    return (right - left) * (bottom - top)


def place(box):
    """Where something stands on the floor, or None if its box ends too high up for that.

    The box ends where the thing meets the floor. The lower that is in the picture, the nearer the
    thing is. At the lower end the camera looks 45 degrees down, so the floor there is as far ahead
    as the camera is high.
    """
    left, _, right, bottom = box
    down = bottom / 500 - 1  # 0 in the middle of the picture and 1 at the lower end
    if down < EYE / FARTHEST:
        return None
    ahead = EYE / down
    return Thing(ahead, ahead * (left / 500 - 1), ahead * (right / 500 - 1))


def blocks(thing, way):
    """Whether the robot would come too close to this thing on its way."""
    side = way * thing.ahead  # where the robot is when it's next to the thing
    # The tiny number keeps rounding from blocking the way that leads just past the thing itself.
    return thing.left - ROOM + 1e-9 < side < thing.right + ROOM - 1e-9
