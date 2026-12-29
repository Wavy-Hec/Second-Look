"""What each navigator does in one look, with a stand-in for Qwen."""

import json

import numpy as np
import pytest

from vlmrl.vlm.navigators import make_navigator

STOP_WHEN_HIDDEN = [
    "one_question",
    "one_question_history",
    "step_by_step",
    "step_by_step_history",
]
SEARCH_WHEN_HIDDEN = ["search_pictures", "search_notes"]
EVERY_KIND = STOP_WHEN_HIDDEN + SEARCH_WHEN_HIDDEN
STEP_BY_STEP = ["step_by_step", "step_by_step_history", *SEARCH_WHEN_HIDDEN]

PICTURE = np.zeros((8, 8, 3), np.uint8)


class FakeQwen:
    """Gives one answer with every field in it, and remembers what it was asked.

    Its box and its turn say different things, so the tests can tell which one was used.
    """

    def __init__(self, visible=True, blocked=False, turn=0.0, box=(400, 300, 600, 500)):
        self.visible = visible
        self.blocked = blocked
        self.turn = turn
        self.box = box
        self.asked = []

    def sample(self, images, prompt, times):
        self.asked.append((len(images), prompt))
        reply = {
            "target_visible": self.visible,
            "object_blocking": self.blocked,
            "heading_change": self.turn,
            "bbox_2d": list(self.box),
            "action": "left" if self.turn < 0 else "straight",
        }
        return [json.dumps(reply)] * times


CLOSE_BOX = (400, 300, 600, 900)  # down to the lowest fifth of the picture
FAR_RIGHT = (900, 400, 1000, 500)


def start(kind, qwen, **options):
    navigator = make_navigator(kind, qwen, **options)
    navigator.start("chair")
    return navigator


def look(navigator, heading_deg=0):
    return navigator.next_order(PICTURE, heading=np.radians(heading_deg))


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_turns_to_where_the_box_is_in_the_picture(kind):
    # The picture ends 45 degrees to the right, so a box in its middle there is almost that far.
    order = look(start(kind, FakeQwen(turn=-1, box=FAR_RIGHT)), heading_deg=90)
    assert order.speed == 1.0
    assert np.degrees(order.heading) == pytest.approx(90 - 42, abs=0.1)
    assert not order.stop


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_can_still_steer_by_the_number_qwen_gives(kind):
    order = look(start(kind, FakeQwen(turn=0.5, box=FAR_RIGHT), steer_by="number"), heading_deg=90)
    assert np.degrees(order.heading) == pytest.approx(90 - 22.5)


@pytest.mark.parametrize("kind", STEP_BY_STEP)
def test_can_steer_by_a_word(kind):
    class Words(FakeQwen):
        def sample(self, images, prompt, times):
            replies = super().sample(images, prompt, times)
            return [
                reply.replace('"heading_change": 0.0', '"heading_change": "left"')
                for reply in replies
            ]

    order = look(start(kind, Words(box=FAR_RIGHT), steer_by="word"))
    assert np.degrees(order.heading) == pytest.approx(22.5)


@pytest.mark.parametrize("kind", STEP_BY_STEP)
def test_keeps_going_the_same_way_without_a_box_it_can_read(kind):
    qwen = FakeQwen(box=FAR_RIGHT)
    navigator = start(kind, qwen)
    first = look(navigator)
    qwen.box = ()
    assert look(navigator, heading_deg=-10).heading == first.heading


@pytest.mark.parametrize(
    "options, questions",
    [
        ({}, 2),  # what it sees, and the box
        ({"steer_by": "number"}, 3),
        ({"stop_by": "question"}, 3),
        ({"steer_by": "number", "stop_by": "question"}, 3),  # no box
    ],
)
def test_asks_no_question_it_does_not_use(options, questions):
    qwen = FakeQwen()
    look(start("step_by_step", qwen, **options))
    assert len(qwen.asked) == questions


def test_stops_by_the_question_when_told_to():
    class SaysStop(FakeQwen):
        def sample(self, images, prompt, times):
            super().sample(images, prompt, times)
            return (
                ['{"stop": true}'] * times
                if '"stop"' in prompt
                else super().sample(images, prompt, times)
            )

    assert not look(start("step_by_step", SaysStop())).stop
    assert look(start("step_by_step", SaysStop(), stop_by="question")).stop == "target close"


def test_tells_qwen_whether_the_path_is_clear_when_it_asks_for_the_box():
    clear, blocked = FakeQwen(), FakeQwen(blocked=True)
    look(start("step_by_step", clear))
    look(start("step_by_step", blocked))
    assert "The chair is visible and the path is clear." in clear.asked[1][1]
    assert "The chair is visible and the path is blocked." in blocked.asked[1][1]


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_stops_next_to_the_target(kind):
    order = look(start(kind, FakeQwen(box=CLOSE_BOX)))
    assert order.stop == "target close"
    assert look(start(kind, FakeQwen(box=CLOSE_BOX, blocked=True))).stop
    assert order.speed == 0


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_slows_down_on_a_turn_when_something_is_in_the_way(kind):
    order = look(start(kind, FakeQwen(blocked=True, turn=1.0), steer_by="number"))
    assert order.speed == pytest.approx(0.35)
    assert 0.35 < look(start(kind, FakeQwen(blocked=True, box=FAR_RIGHT))).speed < 0.45


@pytest.mark.parametrize("kind", STOP_WHEN_HIDDEN)
def test_stops_when_the_target_is_hidden(kind):
    assert look(start(kind, FakeQwen(visible=False))).stop


@pytest.mark.parametrize("kind", SEARCH_WHEN_HIDDEN)
def test_searches_until_it_runs_out_of_looks(kind):
    navigator = start(kind, FakeQwen(visible=False, turn=-0.5), max_search_looks=2)
    first, second, third = look(navigator), look(navigator), look(navigator)
    assert first.speed == second.speed == 0.3
    assert first.heading > 0
    assert third.stop


def test_empty_boxes_still_count_as_not_seeing_it():
    class MostlyBlind(FakeQwen):
        def sample(self, images, prompt, times):
            [sees_it] = super().sample(images, prompt, 1)
            self.visible, self.box = False, (0, 0, 0, 0)  # what the question asks for then
            return [sees_it, *super().sample(images, prompt, times - 1)]

    assert look(start("one_question", MostlyBlind())).stop == "target out of view"


def test_one_answer_of_three_does_not_stop_the_robot():
    class Undecided(FakeQwen):
        def sample(self, images, prompt, times):
            self.box = CLOSE_BOX
            [first] = super().sample(images, prompt, 1)
            self.box = (400, 300, 600, 500)
            return [first, *super().sample(images, prompt, times - 1)]

    assert not look(start("one_question", Undecided())).stop
    assert not look(start("step_by_step", Undecided())).stop


def test_history_shows_qwen_the_earlier_pictures():
    qwen = FakeQwen()
    navigator = start("one_question_history", qwen, history_size=2)
    for _ in range(4):
        look(navigator)
    assert [images for images, _ in qwen.asked] == [1, 2, 3, 3]


def last_seen_note(qwen):
    prompt = qwen.asked[-1][1]
    return next(line for line in prompt.splitlines() if "last seen toward" in line)


def lose_the_chair(**options):
    """See the chair straight ahead, then lose it after turning 90 degrees left."""
    qwen = FakeQwen()
    navigator = start("search_notes", qwen, **options)
    look(navigator, heading_deg=0)
    qwen.visible = False
    look(navigator, heading_deg=90)
    return navigator, qwen


def test_notes_say_where_the_target_was_last_seen():
    _, qwen = lose_the_chair()
    assert last_seen_note(qwen) == "- The chair was last seen toward: 90 deg right"


def test_note_is_crossed_out_when_the_target_is_gone():
    navigator, qwen = lose_the_chair()
    look(navigator, heading_deg=10)
    assert navigator.heading_when_seen is None
    assert last_seen_note(qwen) == "- The chair was last seen toward: never seen yet"


def test_note_stays_when_notes_are_kept():
    navigator, qwen = lose_the_chair(keep_notes=True)
    look(navigator, heading_deg=0)
    assert last_seen_note(qwen) == "- The chair was last seen toward: straight ahead"


def test_empty_notes_are_blank():
    _, qwen = lose_the_chair(empty_notes=True)
    prompt = qwen.asked[-1][1]
    assert "already explored: none yet" in prompt
    assert last_seen_note(qwen) == "- The chair was last seen toward: never seen yet"


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_a_new_run_forgets_the_last_one(kind):
    qwen = FakeQwen(visible=False)
    navigator = start(kind, qwen)
    fresh = look(navigator, heading_deg=0)
    asked_when_fresh = list(qwen.asked)
    qwen.visible, qwen.turn = True, 0.7
    look(navigator, heading_deg=40)
    look(navigator, heading_deg=80)

    navigator.start("chair")
    qwen.visible, qwen.turn, qwen.asked = False, 0.0, []
    assert look(navigator, heading_deg=0) == fresh
    assert qwen.asked == asked_when_fresh
