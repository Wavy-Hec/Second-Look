"""Finding and reading rooms, with a made-up folder of them."""

import pytest

from vlmrl import scenes

NOTES = """# chair_02

- Target type: `chair`
- Target body name: `chair_target`
- Distance bucket: `near`
- Difficulty: `easy`
"""


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    for name in ["kitchen_01", "chair_10", "chair_02", "couch_01"]:
        room = tmp_path / "scenarios" / name
        room.mkdir(parents=True)
        (room / "scenario.md").write_text(NOTES)
    (tmp_path / "scenarios" / "README.md").write_text("Not a room.")
    monkeypatch.setattr(scenes, "FOLDER", tmp_path)


def test_rooms_come_in_a_fixed_order():
    assert scenes.scene_names() == ["chair_02", "chair_10", "couch_01", "kitchen_01"]


def test_picks_the_rooms_it_is_asked_for():
    assert scenes.choose_scenes("couch_01, chair_10") == ["chair_10", "couch_01"]
    assert scenes.choose_scenes(None) == scenes.scene_names()
    with pytest.raises(ValueError, match="sofa_01"):
        scenes.choose_scenes("sofa_01")


def test_reads_the_target_from_the_notes():
    assert scenes.read_scene("chair_02") == {
        "target_type": "chair",
        "target_body_name": "chair_target",
        "difficulty": "easy",
        "start_distance": "near",
    }
