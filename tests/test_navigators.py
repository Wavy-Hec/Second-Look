"""What each navigator does in one look, with a stand-in for Qwen."""

import json

import numpy as np
import pytest

from second_look.vlm import prompts
from second_look.vlm.navigators import make_navigator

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
THINGS = prompts.THINGS.format()  # as Qwen gets it


class FakeQwen:
    """Gives one answer with every field in it, and remembers what it was asked.

    A test can give it a box and a turn that say different things, to tell which one was used.
    """

    def __init__(self, visible=True, blocked=False, turn=0.0, box=(400, 300, 600, 500), things=()):
        self.visible = visible
        self.blocked = blocked
        self.turn = turn
        self.box = box
        self.things = things  # boxes around what else is on the floor
        self.asked = []

    def sample(self, images, prompt, times):
        self.asked.append((len(images), prompt))
        if prompt == THINGS:
            things = [{"bbox_2d": box, "label": "trash can"} for box in self.things]
            return [json.dumps(things)] * times
        reply = {
            "target_visible": self.visible,
            "object_blocking": self.blocked,
            "heading_change": self.turn,
            "bbox_2d": list(self.box),
            "action": "left" if self.turn < 0 else "straight",
        }
        return [json.dumps(reply)] * times


class ThreeLists(FakeQwen):
    """Gives these three lists of boxes when it's asked for everything on the floor."""

    def __init__(self, *lists):
        super().__init__()
        self.lists = lists

    def sample(self, images, prompt, times):
        if prompt != THINGS:
            return super().sample(images, prompt, times)
        return [json.dumps([{"bbox_2d": box} for box in boxes]) for boxes in self.lists]


CLOSE_BOX = (400, 300, 600, 900)  # down to the lowest fifth of the picture
FAR_RIGHT = (900, 400, 1000, 500)
IN_THE_WAY = (400, 400, 600, 600)  # straight ahead, 1.8 m away and 0.72 m wide
WALLS = (0, 0, 1000, 676)  # around the walls of the room. In a real run, one of three lists had it
ON_THE_LEFT, ON_THE_RIGHT = (0, 400, 700, 676), (300, 400, 1000, 676)


def start(kind, qwen, **options):
    navigator = make_navigator(kind, qwen, **options)
    navigator.start("chair")
    return navigator


def look(navigator, heading_deg=0):
    return navigator.next_order(PICTURE, heading=np.radians(heading_deg))


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_turns_to_where_the_box_is_in_the_picture(kind):
    # The middle of this box is at 950. The picture's right edge is at 1000, which is 45 degrees.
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
        ({}, 3),  # what it sees, the target's box, and the boxes of everything else
        ({"steer_by": "box"}, 2),
        ({"steer_by": "number"}, 3),
        ({"stop_by": "question"}, 4),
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
            if '"stop"' in prompt:
                return ['{"stop": true}'] * times
            return super().sample(images, prompt, times)

    assert not look(start("step_by_step", SaysStop())).stop
    assert look(start("step_by_step", SaysStop(), stop_by="question")).stop == "target close"


def test_one_yes_of_three_does_not_stop_the_robot():
    class OneYes(FakeQwen):
        def sample(self, images, prompt, times):
            no = super().sample(images, prompt, times)
            return ['{"stop": true}', *no[1:]] if '"stop"' in prompt else no

    assert not look(start("step_by_step", OneYes(), stop_by="question")).stop


@pytest.mark.parametrize("options", [{"steer_by": "number"}, {"stop_by": "question"}])
@pytest.mark.parametrize("path", ["clear", "blocked"])
def test_every_later_question_about_the_target_says_whether_the_path_is_clear(options, path):
    qwen = FakeQwen(blocked=path == "blocked")
    look(start("step_by_step", qwen, **options))
    later = [prompt for _, prompt in qwen.asked[1:] if prompt != THINGS]
    assert len(later) == 2
    assert all(f"is {path}." in prompt for prompt in later)


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_goes_around_what_is_in_the_way(kind):
    order = look(start(kind, FakeQwen(things=[IN_THE_WAY])))
    # Its edge is 0.36 m to the side, and the robot keeps another 0.5 m free.
    assert abs(np.degrees(order.heading)) == pytest.approx(np.degrees(np.arctan(0.86 / 1.8)))
    assert 0.6 < order.speed < 0.7  # slower than the usual 1 m/s


@pytest.mark.parametrize("kind", EVERY_KIND)
@pytest.mark.parametrize("shift, side", [(-20, "right"), (20, "left")])
def test_does_not_change_sides_when_the_boxes_wobble(kind, shift, side):
    left, top, right, bottom = IN_THE_WAY
    qwen = FakeQwen(things=[(left + shift, top, right + shift, bottom)])
    navigator = start(kind, qwen)
    first = look(navigator, heading_deg=90)
    qwen.things = [(left - shift, top, right - shift, bottom)]  # now the other side is nearer
    second = look(navigator, heading_deg=90)
    for order in (first, second):
        assert (np.degrees(order.heading) < 90) == (side == "right")


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_goes_by_the_map_whatever_qwen_says_about_the_path(kind):
    clear, blocked = (look(start(kind, FakeQwen(box=FAR_RIGHT, blocked=b))) for b in (False, True))
    assert clear == blocked


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_the_same_box_is_nearer_when_the_camera_looks_down(kind):
    qwen = FakeQwen(things=[IN_THE_WAY])
    level, tipped = (
        start(kind, qwen).next_order(PICTURE, heading=0, nose_down=np.radians(tip))
        for tip in (0, 5)
    )
    assert abs(tipped.heading) > abs(level.heading) > 0  # the nearer it is, the sharper the turn


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_looks_for_things_in_the_newest_picture(kind):
    class Watches(FakeQwen):
        def sample(self, images, prompt, times):
            if prompt == THINGS:
                self.shown = [image[0, 0, 0] for image in images]
            return super().sample(images, prompt, times)

    qwen = Watches()
    navigator = start(kind, qwen)
    for number in range(3):
        navigator.next_order(np.full_like(PICTURE, number), heading=0)
        assert qwen.shown == [number]


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_walks_straight_at_it_when_only_the_box_of_the_target_counts(kind):
    order = look(start(kind, FakeQwen(things=[IN_THE_WAY]), steer_by="box"))
    assert (order.speed, order.heading) == (1.0, 0.0)


@pytest.mark.parametrize("kind", EVERY_KIND)
@pytest.mark.parametrize("odd_one", [0, 1, 2])
@pytest.mark.parametrize("usual", [[], [IN_THE_WAY]])
@pytest.mark.parametrize("other", [[], [WALLS], [ON_THE_LEFT], [ON_THE_RIGHT]])
def test_one_list_of_three_can_not_decide(kind, odd_one, usual, other):
    lists = [usual, usual, usual]
    without_it = look(start(kind, ThreeLists(*lists)))
    lists[odd_one] = other
    assert look(start(kind, ThreeLists(*lists))) == without_it


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_a_list_that_can_not_be_read_counts_as_an_empty_floor(kind):
    unreadable, thing = ["not a box"], [IN_THE_WAY]
    assert look(start(kind, ThreeLists(unreadable, thing, thing))).heading != 0
    assert look(start(kind, ThreeLists(unreadable, unreadable, thing))).heading == 0


def test_never_walks_backwards_however_sharp_the_turn():
    right_at_its_nose = (300, 400, 900, 1000)
    order = look(start("step_by_step", FakeQwen(things=[right_at_its_nose])))
    assert abs(np.degrees(order.heading)) > 45
    assert order.speed == pytest.approx(0.35)


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_stops_next_to_the_target(kind):
    order = look(start(kind, FakeQwen(box=CLOSE_BOX)))
    assert order.stop == "target close"
    assert order.speed == 0


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_stops_next_to_the_target_even_with_something_in_the_way(kind):
    assert look(start(kind, FakeQwen(box=CLOSE_BOX, blocked=True))).stop == "target close"


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_close_starts_at_the_lowest_fifth_of_the_picture(kind):
    assert look(start(kind, FakeQwen(box=(400, 300, 600, 800)))).stop == "target close"
    assert not look(start(kind, FakeQwen(box=(400, 300, 600, 799)))).stop


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_one_close_box_is_not_enough_when_the_others_cannot_be_read(kind):
    class Mumbles(FakeQwen):
        def sample(self, images, prompt, times):
            return [*super().sample(images, prompt, 1), *["..."] * (times - 1)]

    assert not look(start(kind, Mumbles(box=CLOSE_BOX))).stop


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_goes_straight_to_a_box_in_the_middle_of_the_picture(kind):
    qwen = FakeQwen(box=FAR_RIGHT)
    navigator = start(kind, qwen)
    look(navigator)
    qwen.box = (400, 300, 600, 500)
    assert np.degrees(look(navigator, heading_deg=-17).heading) == pytest.approx(-17)


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_slows_down_on_a_turn_when_something_is_in_the_way(kind):
    order = look(start(kind, FakeQwen(blocked=True, turn=1.0), steer_by="number"))
    assert order.speed == pytest.approx(0.35)
    order = look(start(kind, FakeQwen(blocked=True, box=FAR_RIGHT), steer_by="box"))
    assert 0.35 < order.speed < 0.45


@pytest.mark.parametrize("kind", STOP_WHEN_HIDDEN)
def test_stops_when_the_target_is_hidden(kind):
    assert look(start(kind, FakeQwen(visible=False))).stop


@pytest.mark.parametrize("kind", SEARCH_WHEN_HIDDEN)
def test_searches_until_it_runs_out_of_looks(kind):
    navigator = start(kind, FakeQwen(visible=False, turn=-0.5), max_search_looks=2)
    first, second, third, fourth = [look(navigator) for _ in range(4)]
    assert first.speed == second.speed == 0.3
    assert first.heading > 0
    assert third.stop == fourth.stop == "searched too long"


@pytest.mark.parametrize("kind", SEARCH_WHEN_HIDDEN)
def test_stays_at_the_target_when_it_is_too_close_to_make_it_out(kind):
    # Right in front of a chair the camera is under the seat, and Qwen doesn't see a chair anymore.
    qwen = FakeQwen(box=CLOSE_BOX)
    navigator = start(kind, qwen)
    look(navigator)
    qwen.visible = False
    assert [look(navigator) for _ in range(4)] == [(0, 0, "target close")] * 4


@pytest.mark.parametrize("kind", SEARCH_WHEN_HIDDEN)
def test_searches_again_when_the_target_was_not_close_after_all(kind):
    qwen = FakeQwen(box=CLOSE_BOX)
    navigator = start(kind, qwen)
    look(navigator)
    qwen.box = FAR_RIGHT
    assert not look(navigator).stop
    qwen.visible = False
    assert not look(navigator).stop


@pytest.mark.parametrize("kind", SEARCH_WHEN_HIDDEN)
def test_a_new_run_searches_even_if_the_last_one_stopped_at_the_target(kind):
    qwen = FakeQwen(box=CLOSE_BOX)
    navigator = start(kind, qwen)
    look(navigator)
    navigator.start("chair")
    qwen.visible = False
    assert not look(navigator).stop


def test_an_answer_with_an_empty_box_is_not_thrown_out():
    class MostlyBlind(FakeQwen):
        def sample(self, images, prompt, times):
            [sees_it] = super().sample(images, prompt, 1)
            self.visible, self.box = False, (0, 0, 0, 0)  # as the prompt asks when it's hidden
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
    navigator = start("one_question_history", qwen, history_size=2, steer_by="box")
    for _ in range(4):
        look(navigator)
    assert [images for images, _ in qwen.asked] == [1, 2, 3, 3]


def test_the_box_question_gets_the_past_pictures_but_the_turn_question_does_not():
    qwen = FakeQwen()
    navigator = start("step_by_step_history", qwen, steer_by="number")
    look(navigator)
    look(navigator)
    assert [pictures for pictures, _ in qwen.asked] == [1, 1, 1, 2, 2, 1]  # view, box, turn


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


def test_notes_say_where_the_target_was_not_which_way_the_robot_faced():
    qwen = FakeQwen(box=FAR_RIGHT)  # 42 degrees to the right
    navigator = start("search_notes", qwen)
    look(navigator, heading_deg=0)
    qwen.visible = False
    look(navigator, heading_deg=17)  # as far as it can turn in the 0.2 seconds between two looks
    assert last_seen_note(qwen) == "- The chair was last seen toward: 59 deg right"


def test_note_is_crossed_out_when_the_target_is_gone():
    navigator, qwen = lose_the_chair()
    look(navigator, heading_deg=10)
    assert navigator.last_seen is None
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
    qwen.visible, qwen.box = True, FAR_RIGHT
    look(navigator, heading_deg=40)
    look(navigator, heading_deg=80)

    navigator.start("chair")
    qwen.visible, qwen.asked = False, []
    assert look(navigator, heading_deg=0) == fresh
    assert qwen.asked == asked_when_fresh


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_a_new_run_forgets_which_way_the_last_one_was_going(kind):
    qwen = FakeQwen(box=FAR_RIGHT)
    navigator = start(kind, qwen)
    look(navigator)
    navigator.start("chair")
    qwen.box = (0, 0, 0, 0)  # nothing to turn to
    assert np.degrees(look(navigator, heading_deg=20).heading) == pytest.approx(20)
