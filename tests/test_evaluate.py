"""How a run ends and what it scores, in real rooms with made-up navigators."""

import numpy as np
import pytest

from vlmrl import rooms
from vlmrl.go2 import Go2
from vlmrl.vlm import evaluate
from vlmrl.vlm.navigators import Order

if not rooms.FOLDER.exists():
    pytest.skip("needs the rooms, see jobs/get_rooms.sh", allow_module_level=True)


class Always:
    """Wants the same thing at every look."""

    def __init__(self, order):
        self.order = order

    def start(self, target):
        self.target = target

    def next_order(self, picture, heading):
        return self.order


def run(room, navigator, seconds=20):
    result, pictures = evaluate.run(room, navigator, time_limit=seconds)
    assert pictures[0].shape == (336, 336, 3)
    return result


@pytest.mark.parametrize("name", ["chair_05", "couch_01", "table_01"])
def test_someone_who_knows_the_way_reaches_the_target(name):
    result = run(name, navigator=None)
    assert result["outcome"] == "reached"
    assert result["distance"] <= evaluate.REACHED
    assert result["touched"] == []
    assert result["start_distance"] in ("near", "medium", "far")


def test_walking_into_the_target_is_not_reaching_it():
    x, y, _ = rooms.load_room("couch_01").body("couch_target").pos
    result = run("couch_01", Always(Order(1.0, np.arctan2(y, x))))
    assert result["outcome"] == "bumped"
    assert result["touched"] == ["couch_target"]


def test_standing_still_far_away_ends_the_walk_without_reaching():
    result = run("chair_05", Always(Order(0.0, 0.0, stop=True)))
    assert result["outcome"] == "stopped too far away"
    assert result["seconds"] == evaluate.STOP_TIME


def test_runs_out_of_time():
    result = run("chair_05", Always(Order(0.0, 0.0)), seconds=2)
    assert result["outcome"] == "out of time"
    assert result["seconds"] == 2


def test_navigators_hear_the_target_in_plain_words():
    navigator = Always(Order(0.0, 0.0, stop=True))
    run("trash_can_01", navigator)
    assert navigator.target == "trash can"


@pytest.mark.parametrize("look_every", [0.1, 0.2, 0.3])
def test_the_clock_is_right_however_often_it_looks(look_every, monkeypatch):
    dogs = []
    monkeypatch.setattr(evaluate, "Go2", lambda model: dogs.append(Go2(model)) or dogs[0])
    result, pictures = evaluate.run("chair_05", Always(Order(0.0, 0.0)), 1.2, look_every)
    assert result["seconds"] == pytest.approx(1.2)
    assert result["seconds"] == pytest.approx(dogs[0].data.time)
    assert len(pictures) == round(1.2 / look_every)


def test_refuses_a_look_time_that_the_robot_cannot_keep(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["evaluate", "--look_every", "0.25"])
    with pytest.raises(SystemExit):
        evaluate.parse_args()
    assert "multiple of 0.02" in capsys.readouterr().err
