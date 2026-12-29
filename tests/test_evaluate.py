"""How a run ends and what it scores, in real rooms with made-up navigators."""

import json

import mujoco
import numpy as np
import pytest

from second_look import rooms
from second_look.go2 import Go2
from second_look.vlm import evaluate, prompts, way
from second_look.vlm.navigators import Order, make_navigator

if not rooms.FOLDER.exists():
    pytest.skip("needs the rooms, see jobs/get_rooms.sh", allow_module_level=True)


class Always:
    """Wants the same thing at every look."""

    def __init__(self, order):
        self.order = order

    def start(self, target):
        self.target = target

    def next_order(self, picture, heading, nose_down):
        return self.order


def run(room, navigator, seconds=20):
    result, pictures = evaluate.run(room, navigator, time_limit=seconds)
    assert pictures[0].shape == (640, 640, 3)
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
    result = run("chair_05", Always(Order(0.0, 0.0, stop="told to")))
    assert result["outcome"] == "stopped too far away"
    assert result["seconds"] == evaluate.STOP_TIME


def test_says_why_it_stopped():
    assert run("chair_05", Always(Order(0.0, 0.0, stop="told to")))["why_stopped"] == "told to"
    assert run("chair_05", Always(Order(0.0, 0.0)), seconds=0.4)["why_stopped"] == ""


def test_stopping_for_a_moment_does_not_end_the_run():
    class Hesitates(Always):
        def next_order(self, picture, heading, nose_down):
            self.order = Order(0.0, 0.0, stop="" if self.order.stop else "told to")
            return self.order

    result = run("chair_05", Hesitates(Order(0.0, 0.0)), seconds=3)
    assert result["outcome"] == "out of time"


def test_the_navigator_gets_the_newest_picture_heading_and_tilt():
    class Turns(Always):
        pictures, headings, tilts = [], [], []

        def next_order(self, picture, heading, nose_down):
            self.pictures.append(picture)
            self.headings.append(heading)
            self.tilts.append(nose_down)
            return Order(0.3, heading + 1)

    run("chair_05", Turns(None), seconds=1)
    assert np.all(np.diff(Turns.headings) > np.radians(3))
    assert np.all(np.diff(Turns.tilts) != 0)
    assert all((a != b).any() for a, b in zip(Turns.pictures, Turns.pictures[1:], strict=False))


class PerfectEyes:
    """Stands in for Qwen and gets every box right, because it asks the simulator."""

    def __init__(self, target, pixels=160):
        self.target, self.pixels = target, pixels

    def make_dog(self, model):
        self.dog = Go2(model)
        self.eyes = mujoco.Renderer(model, self.pixels, self.pixels)
        self.eyes.enable_segmentation_rendering()  # each pixel says which shape it shows
        return self.dog

    def sample(self, images, prompt, times):
        boxes = self.boxes()
        if prompt == prompts.THINGS.format():
            answer = [{"bbox_2d": box, "label": thing} for thing, box in boxes.items()]
        else:
            answer = {"target_visible": self.target in boxes, "bbox_2d": boxes.get(self.target)}
        return [json.dumps(answer)] * times

    def boxes(self):
        self.eyes.update_scene(self.dog.data, camera="egocentric_cam")
        shapes = self.eyes.render()[:, :, 0]
        things = np.where(shapes < 0, 0, self.dog.owner[shapes])  # 0 is the room itself
        boxes = {}
        for thing in set(things.flat) - {0, self.dog.me}:
            rows, columns = np.nonzero(things == thing)
            edges = columns.min(), rows.min(), columns.max() + 1, rows.max() + 1
            name = self.dog.model.body(thing).name
            boxes[name] = [int(edge * 1000 / self.pixels) for edge in edges]
        return boxes


def test_the_map_is_right_while_the_robot_walks():
    """It tips by a few degrees when it starts, which moves everything in the picture."""
    ground = rooms.empty_ground()
    thing = ground.worldbody.add_body(name="thing", pos=[3, 0, 0.2])
    thing.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.3, 0.2])
    eyes = PerfectEyes("thing", pixels=480)
    dog = eyes.make_dog(ground.compile())
    for _ in range(9):
        dog.walk(speed=1, heading=0, seconds=0.2)
        ahead, left, right = way.place(eyes.boxes()["thing"], dog.nose_down)
        eye = dog.data.camera("egocentric_cam").xpos
        assert ahead == pytest.approx(2.9 - eye[0], rel=0.1)
        assert (left, right) == pytest.approx((eye[1] - 0.3, eye[1] + 0.3), abs=0.1)


@pytest.mark.parametrize("steer_by, outcome", [("map", "reached"), ("box", "bumped")])
def test_goes_around_what_is_in_the_way(steer_by, outcome, monkeypatch):
    qwen = PerfectEyes("table_target")
    monkeypatch.setattr(evaluate, "Go2", qwen.make_dog)
    result = run("table_07", make_navigator("search_notes", qwen, steer_by=steer_by))
    assert result["outcome"] == outcome


def test_runs_out_of_time():
    result = run("chair_05", Always(Order(0.0, 0.0)), seconds=2)
    assert result["outcome"] == "out of time"
    assert result["seconds"] == 2


def test_navigators_hear_the_target_in_plain_words():
    navigator = Always(Order(0.0, 0.0, stop="told to"))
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


class FakeQwen:
    """Sees the target straight ahead, except in rooms with a couch, where it breaks."""

    seeds = []

    def __init__(self, *options):
        pass

    def restart_randomness(self, seed):
        self.seeds.append(seed)

    def sample(self, pictures, prompt, times):
        if "couch" in prompt:
            raise RuntimeError("no couches please")
        reply = '{"target_visible": true, "object_blocking": true, "bbox_2d": [400, 300, 600, 500]}'
        return [reply] * times


def test_saves_every_run_and_goes_on_after_a_crash(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluate, "Qwen", FakeQwen)
    options = "--rooms couch_01,chair_05 --time_limit 0.4 --seed 7 --keep_notes --output_dir"
    monkeypatch.setattr("sys.argv", ["evaluate", *options.split(), str(tmp_path)])
    evaluate.main()
    saved = json.loads((tmp_path / "results.json").read_text())
    assert saved["outcomes"] == {"out of time": 1, "error": 1}
    assert saved["results"]["couch_01"] == {"outcome": "error", "reason": "no couches please"}
    assert saved["results"]["chair_05"]["seconds"] == 0.4
    assert saved["settings"]["navigator"] == "search_notes"
    assert saved["settings"]["keep_notes"] is True
    assert len(saved["settings"]["rooms_commit"]) >= 40
    assert FakeQwen.seeds == [7, 7]
    assert (tmp_path / "chair_05.mp4").stat().st_size > 1000
    assert not (tmp_path / "couch_01.mp4").exists()


@pytest.mark.parametrize(
    "options, complaint",
    [
        ("--navigator one_question --steer_by word", "step by step"),
        ("--navigator one_question --stop_by question", "does nothing"),
        ("--navigator straight --steer_by number", "does nothing"),
        ("--history_size 2", "does nothing"),  # search_notes, the default, keeps no pictures
    ],
)
def test_refuses_an_option_that_does_nothing(options, complaint, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["evaluate", *options.split()])
    with pytest.raises(SystemExit):
        evaluate.parse_args()
    assert complaint in capsys.readouterr().err


@pytest.mark.parametrize("name", evaluate.OPTIONS)
def test_every_navigator_can_be_built_from_the_command_line(name, monkeypatch):
    monkeypatch.setattr(evaluate, "Qwen", FakeQwen)
    monkeypatch.setattr("sys.argv", ["evaluate", "--navigator", name])
    navigator = evaluate.build_navigator(evaluate.parse_args())
    assert (navigator is None) == (name == "straight")
