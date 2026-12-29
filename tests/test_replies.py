"""Reading Qwen's replies, including the ones that aren't clean JSON."""

import pytest

from second_look.vlm import replies

VIEW = '{"target_visible": true, "object_blocking": false}'


@pytest.mark.parametrize(
    "reply",
    [
        VIEW,
        f"```json\n{VIEW}\n```",
        f"Sure. {VIEW} Let me know if you need more.",
        VIEW[:-1],  # cut off before the last brace
    ],
)
def test_reads_the_view_however_it_is_wrapped(reply):
    assert replies.read_view(reply) == {"visible": True, "blocked": False}


def test_false_in_quotes_still_means_no():
    reply = '{"target_visible": "false", "object_blocking": "True", "stop": "false"}'
    assert replies.read_view(reply) == {"visible": False, "blocked": True}
    assert replies.read_stop(reply) is False


@pytest.mark.parametrize("wrapped", ["{}", "```json\n{}\n```"])
def test_what_the_reply_leaves_out_counts_as_no(wrapped):
    reply = wrapped.replace("{}", '{"target_visible": true}')
    assert replies.read_view(reply) == {"visible": True, "blocked": False}


@pytest.mark.parametrize("reply", ["", "I can't tell.", '{"other": 1}', "[]"])
def test_no_answer_when_there_is_none_to_read(reply):
    readers = [
        replies.read_turn,
        replies.read_walk_word,
        replies.read_search_word,
        replies.read_box,
        replies.read_stop,
        replies.read_everything,
    ]
    assert [read(reply) for read in readers] == [None] * len(readers)


def test_a_turn_that_is_not_a_number_is_no_answer():
    assert replies.read_turn('{"heading_change": NaN}') is None


def test_turns_stay_between_full_left_and_full_right():
    assert replies.read_turn('{"heading_change": -3}') == -1
    assert replies.read_turn('{"heading_change": 0.25}') == 0.25


def test_the_same_word_means_a_smaller_turn_in_a_search():
    assert replies.read_walk_word('{"heading_change": "right"}') == 0.5
    assert replies.read_search_word('{"action": "right"}') == 0.3


@pytest.mark.parametrize(
    "reply",
    [
        '{"bbox_2d": [400, 300, 600, 800]}',
        '```json\n{\n    "bbox_2d": [400, 300, 600, 800]\n}\n```',
        'The chair is here: {"bbox_2d": [400, 300, 600, 800]',
        '```json\n{"bbox_2d": [400.2, 300.9, 600.5, 800.0]}\n```',
    ],
)
def test_reads_a_box_however_it_is_wrapped(reply):
    assert replies.read_box(reply) == [400, 300, 600, 800]


@pytest.mark.parametrize("box", ["[1, 2, 3]", "[]", "null"])
def test_half_a_box_is_no_answer(box):
    assert replies.read_box(f'{{"bbox_2d": {box}}}') is None


def test_reads_every_box_in_a_list():
    reply = """```json
[
	{"bbox_2d": [0, 400, 300, 600], "label": "table"},
	{"bbox_2d": [471, 525, 693, 681], "label": "cardboard box"}
]
```"""
    assert replies.read_boxes(reply) == [[0, 400, 300, 600], [471, 525, 693, 681]]
    assert replies.read_boxes(reply[:-40]) == [[0, 400, 300, 600]]  # cut off in the second one
    assert replies.read_boxes("[]") == []


def test_a_tie_is_not_a_majority():
    yes, no = {"visible": True}, {"visible": False}
    assert replies.majority([yes, yes, no], "visible")
    assert not replies.majority([yes, no], "visible")
    assert not replies.majority([], "visible")


def test_there_is_no_turn_when_the_middle_one_is_small():
    assert replies.middle_turn([0.3, -1, 0.2]) == 0.2
    assert replies.middle_turn([0.09, 0.05, 0.2]) is None
    assert replies.middle_turn([]) is None
