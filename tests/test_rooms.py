"""Finding and reading rooms, with a made-up folder of them."""

import pytest

from second_look import rooms

NOTES = """# chair_02

- Target type: `chair`
- Target body name: `chair_target`
- Distance bucket: `near`
- Difficulty: `hard`
- Obstructor: `trash_can` at `x=3.56, y=-1.06`
"""


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    for name in ["kitchen_01", "chair_10", "chair_02", "couch_01"]:
        room = tmp_path / "scenarios" / name
        room.mkdir(parents=True)
        (room / "scenario.md").write_text(NOTES)
    (tmp_path / "scenarios" / "README.md").write_text("Not a room.")
    monkeypatch.setattr(rooms, "FOLDER", tmp_path)


def test_rooms_come_in_a_fixed_order():
    assert rooms.room_names() == ["chair_02", "chair_10", "couch_01", "kitchen_01"]


def test_picks_the_rooms_it_is_asked_for():
    assert rooms.choose_rooms("couch_01, chair_10") == ["chair_10", "couch_01"]
    assert rooms.choose_rooms(None) == rooms.room_names()
    with pytest.raises(ValueError, match="sofa_01"):
        rooms.choose_rooms("sofa_01")


def test_reads_the_target_from_the_notes():
    assert rooms.read_room("chair_02") == {
        "target_type": "chair",
        "target_body_name": "chair_target",
        "difficulty": "hard",
        "start_distance": "near",
        "in_the_way": "trash_can",
    }


def test_knows_when_nothing_is_in_the_way():
    notes = NOTES.replace("`trash_can` at `x=3.56, y=-1.06`", "none")
    (rooms.FOLDER / "scenarios/chair_02/scenario.md").write_text(notes)
    assert rooms.read_room("chair_02")["in_the_way"] == "nothing"
