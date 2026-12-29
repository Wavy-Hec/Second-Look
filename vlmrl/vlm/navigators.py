"""The navigators: six ways for Qwen to steer the robot, picked with --navigator.

A few times a second, evaluate.py calls next_order with a camera picture and the robot's heading,
and gets back an order: a speed, a heading, and whether to stop. Each navigator's `decide` method is
one look, from what is in view to an order that stops, steers or searches. prompts.py has the
questions, and replies.py reads the answers.
"""

from collections import deque
from typing import NamedTuple

import numpy as np

from vlmrl.go2 import wrap
from vlmrl.vlm import prompts, replies

SAMPLES = 3  # times most questions are asked, because Qwen's answers vary
WALK_SPEED = 1.0  # m/s
SEARCH_SPEED = 0.3  # m/s. Not 0, because Qwen can also choose to go straight and see more
SLOWDOWN = 0.65  # m/s lost on a full turn when something is in the way
FULL_TURN = np.radians(45)  # what a turn of 1 means, which is the edge of the picture
NOTE_STEP = np.radians(30)  # the notes round directions to this
SAME_WAY = np.radians(25)  # headings closer than this count as facing the same way


def make_navigator(name, qwen, **options):
    if name == "one_question":
        return OneQuestion(qwen, history_size=0, **options)
    if name == "one_question_history":
        return OneQuestion(qwen, **options)
    if name == "three_questions":
        return ThreeQuestions(qwen, history_size=0, **options)
    if name == "three_questions_history":
        return ThreeQuestions(qwen, **options)
    if name == "search_pictures":
        return PictureSearch(qwen, **options)
    if name == "search_notes":
        return NoteSearch(qwen, **options)
    raise ValueError(f"unknown navigator: {name}")


def angle_for(turn):
    """A turn in radians. Qwen counts right as positive, the robot counts left."""
    return -turn * FULL_TURN


class Order(NamedTuple):
    """What the robot should do until the next look."""

    speed: float  # m/s
    heading: float  # radians
    stop: bool = False


def stand_still(heading, reason):
    """Stop until the next look, and tell the log why."""
    print("Stopping:", reason)
    return Order(0.0, heading, stop=True)


class Navigator:
    """What all navigators share. Each one adds a `decide` method that returns an order."""

    def __init__(self, qwen, history_size=4):
        self.qwen = qwen
        self.past_pictures = deque(maxlen=history_size)

    def start(self, target):
        """Forget everything and set what to look for, such as "cardboard box"."""
        self.target = target
        self.past_pictures.clear()
        self.last_heading = None  # where the last order pointed

    def next_order(self, picture, heading) -> Order:
        """One look: decide what to do, then remember the picture and the heading."""
        order = self.decide([*self.past_pictures, picture], heading)
        self.past_pictures.append(picture)
        self.last_heading = order.heading
        return order

    def ask(self, pictures, prompt, read, times=SAMPLES, **blanks):
        """Ask the same question a few times and return the answers that could be read."""
        question = prompt.format(target=self.target, n_past=len(pictures) - 1, **blanks)
        texts = self.qwen.sample(pictures, question, times)
        print("Qwen:", texts)
        return [answer for answer in map(read, texts) if answer is not None]

    def steer(self, turn, blocked, heading):
        """Walk toward the target, slower on a turn when something is in the way."""
        speed = WALK_SPEED - SLOWDOWN * abs(turn) if blocked else WALK_SPEED
        if turn == 0 and self.last_heading is not None:
            # Straight on means where the last order pointed, not where the robot has drifted to.
            return Order(speed, self.last_heading)
        return Order(speed, heading + angle_for(turn))


class OneQuestion(Navigator):
    """`one_question` covers everything at once. `one_question_history` adds the last few pictures.

    Both stop when the target is out of view.
    """

    def decide(self, pictures, heading):
        prompt = prompts.EVERYTHING if len(pictures) == 1 else prompts.EVERYTHING_HISTORY
        answers = self.ask(pictures, prompt, replies.read_everything)
        if not replies.majority(answers, "visible"):
            return stand_still(heading, "target out of view")
        if replies.majority(answers, "close"):
            return stand_still(heading, "target close")
        turn = replies.middle_turn([answer["turn"] for answer in answers])
        return self.steer(turn, replies.majority(answers, "blocked"), heading)


class ThreeQuestions(Navigator):
    """`three_questions`: ask what is in view, then which way to turn, then whether to stop.

    `three_questions_history` adds the last few pictures to the first and last question. Both stop
    when the target is out of view.
    """

    def __init__(self, qwen, turn_words=False, ask_stop=False, **options):
        super().__init__(qwen, **options)
        self.turn_words = turn_words  # ask for the turn as a word, not a number
        self.ask_stop = ask_stop  # ask whether to stop, not where the target is

    def decide(self, pictures, heading):
        visible, blocked = self.ask_view(pictures)
        if not visible:
            return stand_still(heading, "target out of view")
        return self.approach(pictures, blocked, heading)

    def approach(self, pictures, blocked, heading):
        """The target is in view: turn toward it, or stop if it's close and the way is clear."""
        turn = self.ask_turn(pictures[-1], blocked)
        if not blocked and self.is_close(pictures):
            return stand_still(heading, "target close")
        return self.steer(turn, blocked, heading)

    def ask_view(self, pictures):
        """Is the target visible, and is something in the way?"""
        prompt = prompts.VIEW if len(pictures) == 1 else prompts.VIEW_HISTORY
        answers = self.ask(pictures, prompt, replies.read_view)
        return replies.majority(answers, "visible"), replies.majority(answers, "blocked")

    def ask_turn(self, picture, blocked):
        prompt, read = prompts.TURN, replies.read_turn
        if self.turn_words:
            prompt, read = prompts.TURN_WORD, replies.read_walk_word
        turns = self.ask([picture], prompt, read, path="blocked" if blocked else "clear")
        return replies.middle_turn(turns)

    def is_close(self, pictures):
        alone = len(pictures) == 1
        if self.ask_stop:
            prompt = prompts.STOP if alone else prompts.STOP_HISTORY
            votes = self.ask(pictures, prompt, replies.read_stop)
        else:
            prompt = prompts.BOX if alone else prompts.BOX_HISTORY
            votes = self.ask(pictures, prompt, replies.read_close)
        return sum(votes) > SAMPLES / 2  # a reply that can't be read is a vote to keep walking


class PictureSearch(ThreeQuestions):
    """`search_pictures`: when the target is out of view, search from the last few pictures.

    Otherwise it's like `three_questions`. The turns add up from where the search began, to at most
    half a circle either way. Here history_size counts the current picture too.
    """

    def __init__(self, qwen, history_size=4, max_search_looks=30, **options):
        super().__init__(qwen, history_size=0, **options)
        self.max_search_looks = max_search_looks
        self.search_pictures = deque(maxlen=history_size)

    def start(self, target):
        super().start(target)
        self.search_looks = 0

    def decide(self, pictures, heading):
        visible, blocked = self.ask_view(pictures)
        if visible:
            self.search_looks = 0
            return self.approach(pictures, blocked, heading)

        self.search_looks += 1
        if self.search_looks > self.max_search_looks:
            return stand_still(heading, "searched too long")
        if self.search_looks == 1:
            self.search_pictures.clear()
            self.search_start, self.turned = heading, 0.0
        self.search_pictures.append(pictures[-1])
        shown = list(self.search_pictures)
        turns = self.ask(shown, prompts.SEARCH_PICTURES, replies.read_search_word, times=1)
        turn = turns[0] if turns else 0  # straight on if the reply can't be read
        self.turned = np.clip(self.turned + angle_for(turn), -np.pi, np.pi)
        return Order(SEARCH_SPEED, self.search_start + self.turned)


class NoteSearch(ThreeQuestions):
    """`search_notes`: when the target is out of view, search from written notes.

    Otherwise it's like `three_questions`. The notes say which ways the robot has faced, and which
    way it faced when it last saw the target. If it faces that way again and the target isn't there,
    that note is crossed out. keep_notes=True keeps it, and empty_notes=True tells Qwen that there
    are no notes.
    """

    def __init__(self, qwen, max_search_looks=30, empty_notes=False, keep_notes=False, **options):
        super().__init__(qwen, history_size=0, **options)
        self.max_search_looks = max_search_looks
        self.empty_notes = empty_notes
        self.keep_notes = keep_notes

    def start(self, target):
        super().start(target)
        self.search_looks = 0
        self.explored = set()  # the ways the robot has faced, counted in NOTE_STEPs
        self.heading_when_seen = None  # the way it faced when it last saw the target

    def decide(self, pictures, heading):
        self.explored.add(round(wrap(heading) / NOTE_STEP))
        visible, blocked = self.ask_view(pictures)
        if visible:
            self.search_looks = 0
            self.heading_when_seen = heading
            return self.approach(pictures, blocked, heading)

        if self.heading_when_seen is not None and not self.keep_notes:
            if abs(wrap(heading - self.heading_when_seen)) <= SAME_WAY:
                print("The target is gone from where it was last seen, crossing that note out")
                self.heading_when_seen = None

        self.search_looks += 1
        if self.search_looks > self.max_search_looks:
            return stand_still(heading, "searched too long")
        notes = self.notes(heading)
        print("Notes:", notes)
        turns = self.ask(pictures, prompts.SEARCH_NOTES, replies.read_turn, **notes)
        return Order(SEARCH_SPEED, heading + angle_for(replies.middle_turn(turns)))

    def notes(self, heading):
        """The notes in words, as directions from the way the robot faces now, nearest first."""
        if self.empty_notes:
            return {"explored": "none yet", "last_seen": "never seen yet"}
        angles = [wrap(steps * NOTE_STEP - heading) for steps in self.explored]
        explored = []
        for _, words in sorted((abs(angle), in_words(angle)) for angle in angles):
            if words not in explored:  # half a circle to the left and to the right are the same way
                explored.append(words)
        last_seen = "never seen yet"
        if self.heading_when_seen is not None:
            last_seen = in_words(wrap(self.heading_when_seen - heading))
        return {"explored": ", ".join(explored), "last_seen": last_seen}


def in_words(angle):
    """An angle from straight ahead, in words."""
    if abs(angle) < NOTE_STEP / 2:
        return "straight ahead"
    if abs(angle) > np.pi - NOTE_STEP / 2:
        return "directly behind"
    return f"{abs(np.degrees(angle)):.0f} deg {'left' if angle > 0 else 'right'}"
