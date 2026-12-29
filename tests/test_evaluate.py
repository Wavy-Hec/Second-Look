"""How a walk ends and what it scores, in real rooms with made-up navigators."""

import numpy as np
import pytest

from vlmrl import scenes
from vlmrl.vlm import evaluate
from vlmrl.vlm.navigators import Goal

if not scenes.FOLDER.exists():
    pytest.skip("needs the rooms, see jobs/get_rooms.sh", allow_module_level=True)


class Always:
    """Wants the same thing at every look."""

    def __init__(self, goal):
        self.goal = goal

    def start_episode(self, target):
        self.target = target

    def next_goal(self, frame, heading):
        return self.goal


def walk(name, navigator, seconds=20):
    result, pictures = evaluate.walk(name, navigator, time_limit=seconds)
    assert pictures[0].shape == (336, 336, 3)
    return result


@pytest.mark.parametrize("name", ["chair_05", "couch_01", "table_01"])
def test_someone_who_knows_the_way_reaches_the_target(name):
    result = walk(name, navigator=None)
    assert result["outcome"] == "reached"
    assert result["distance"] <= evaluate.REACHED
    assert result["touched"] == []
    assert result["start_distance"] in ("near", "medium", "far")


def test_walking_into_the_target_is_not_reaching_it():
    x, y, _ = scenes.load_scene("couch_01").body("couch_target").pos
    result = walk("couch_01", Always(Goal(1.0, np.arctan2(y, x))))
    assert result["outcome"] == "bumped"
    assert result["touched"] == ["couch_target"]


def test_standing_still_far_away_ends_the_walk_without_reaching():
    result = walk("chair_05", Always(Goal(0.0, 0.0, stop=True)))
    assert result["outcome"] == "stopped too far away"
    assert result["seconds"] == evaluate.STILL


def test_runs_out_of_time():
    result = walk("chair_05", Always(Goal(0.0, 0.0)), seconds=2)
    assert result["outcome"] == "out of time"
    assert result["seconds"] == 2


def test_navigators_hear_the_target_in_plain_words():
    navigator = Always(Goal(0.0, 0.0, stop=True))
    walk("trash_can_01", navigator)
    assert navigator.target == "trash can"
