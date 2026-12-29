"""Read the answers out of Qwen's replies, and combine them when a question was asked several times.

Qwen is asked for JSON, but sometimes it adds a sentence, uses a code block or gets cut off. So the
readers take the reply as JSON if they can and search the text if they can't. None means no answer.
"""

import json
import re

import numpy as np

CLOSE = 800  # a close target's box reaches this far down the picture, from 0 at the top to 1000
DEAD_ZONE = 0.1  # smaller turns count as straight ahead
WALK_TURNS = {"left": -0.5, "slight_left": -0.15, "straight": 0, "slight_right": 0.15, "right": 0.5}
SEARCH_TURNS = {"left": -0.3, "slight_left": -0.1, "straight": 0, "slight_right": 0.1, "right": 0.3}
NOT_AS_ASKED = (KeyError, TypeError, ValueError)  # what json.loads(reply)[key] can raise


def read_view(reply):
    """Whether the target is visible, and whether something blocks the way to it."""
    try:
        answer = json.loads(reply)
        visible, blocked = answer.get("target_visible"), answer.get("object_blocking")
    except (AttributeError, ValueError):
        visible, blocked = find_flag(reply, "target_visible"), find_flag(reply, "object_blocking")
        if visible is None or blocked is None:
            return None
    return {"visible": is_true(visible), "blocked": is_true(blocked)}  # left out means no


def read_turn(reply):
    """How far to turn, from -1 (left) to 1 (right)."""
    try:
        turn = float(json.loads(reply)["heading_change"])
    except NOT_AS_ASKED:
        match = re.search(r'"heading_change"\s*:\s*(-?[0-9]*\.?[0-9]+)', reply)
        if match is None:
            return None
        turn = float(match[1])
    return min(max(turn, -1.0), 1.0) if np.isfinite(turn) else None


def read_walk_word(reply):
    """How far to turn toward the target, when Qwen answers with a word."""
    return read_word(reply, "heading_change", WALK_TURNS)


def read_search_word(reply):
    """How far to turn to look for the target, when Qwen answers with a word."""
    return read_word(reply, "action", SEARCH_TURNS)


def read_word(reply, key, turns):
    try:
        return turns[str(json.loads(reply)[key]).strip().lower()]
    except NOT_AS_ASKED:
        match = re.search(rf'"{key}"\s*:\s*"({"|".join(turns)})"', reply, re.IGNORECASE)
        return turns[match[1].lower()] if match else None


def read_box(reply):
    """The left, top, right and bottom edge of the box around the target, from 0 to 1000."""
    try:
        left, top, right, bottom = map(int, json.loads(reply)["bbox_2d"])
    except NOT_AS_ASKED:
        number = r"\s*(\d+)\s*"
        match = re.search(rf'"bbox_2d"\s*:\s*\[{",".join([number] * 4)}\]', reply)
        if match is None:
            return None
        left, top, right, bottom = map(int, match.groups())
    return [left, top, right, bottom]


def read_stop(reply):
    """Whether Qwen says to stop."""
    try:
        return is_true(json.loads(reply)["stop"])
    except NOT_AS_ASKED:
        return find_flag(reply, "stop")


def read_everything(reply):
    """All the answers to the one question that covers everything, or None if any is missing."""
    view, turn, box = read_view(reply), read_turn(reply), read_box(reply)
    if view is None or turn is None or box is None:
        return None
    return {**view, "turn": turn, "box": box}


def is_true(value):
    """Whether it says true, also when Qwen put it in quotes."""
    return str(value).lower() == "true"


def find_flag(reply, key):
    """The true or false after this key in the text, or None."""
    match = re.search(rf'"{key}"\s*:\s*(true|false)', reply, re.IGNORECASE)
    return match[1].lower() == "true" if match else None


def majority(answers, field):
    """Whether more than half of the answers say yes. No answers means no."""
    return sum(answer[field] for answer in answers) > len(answers) / 2


def turn_to(boxes):
    """The turn toward the middle of the box, the median if there are several, 0 without any."""
    # How far to the side each middle is, from -1 at the left end of the picture to 1 at the right.
    # Qwen answers 0, 0, 0, 0 when there's nothing to draw a box around, so empty ones don't count.
    sides = [(left + right) / 1000 - 1 for left, _, right, _ in boxes if left < right]
    # The picture is flat and ends at 45 degrees, where the side is as far as the distance ahead.
    return float(np.degrees(np.arctan(np.median(sides))) / 45) if sides else 0.0


def middle_turn(turns):
    """The median of the turns Qwen gave, or straight ahead if it's small or there are none."""
    turn = float(np.median(turns)) if turns else 0.0
    return 0.0 if abs(turn) < DEAD_ZONE else turn
