"""The navigators: six ways for Qwen to look and remember, picked with --navigator.

A few times a second, evaluate.py calls next_order with a camera picture, the robot's heading and
how far its nose tips down. It gets back an order: a speed, a heading, or a reason to stop. Each
navigator's `decide` method is one look, from what is in view to an order that stops, steers or
searches. prompts.py has the questions, and replies.py reads the answers.
"""

from collections import deque
from typing import NamedTuple

import numpy as np

from second_look.go2 import wrap
from second_look.vlm import prompts, replies, way

SAMPLES = 3  # times most questions are asked, because Qwen's answers vary
WALK_SPEED = 1.0  # m/s
SEARCH_SPEED = 0.3  # m/s. Not 0, because Qwen can also choose to go straight and see more
SLOWDOWN = 0.65  # m/s lost on a full turn when something is in the way
CLOSE = 800  # a close target's box reaches this far down the picture, from 0 at the top to 1000
NOTE_STEP = np.radians(30)  # the notes round directions to this
SAME_WAY = np.radians(25)  # headings closer than this count as facing the same way


def make_navigator(name, qwen, **options):
    if name == "one_question":
        return OneQuestion(qwen, history_size=0, **options)
    if name == "one_question_history":
        return OneQuestion(qwen, **options)
    if name == "step_by_step":
        return StepByStep(qwen, history_size=0, **options)
    if name == "step_by_step_history":
        return StepByStep(qwen, **options)
    if name == "search_pictures":
        return PictureSearch(qwen, **options)
    if name == "search_notes":
        return NoteSearch(qwen, **options)
    raise ValueError(f"unknown navigator: {name}")


def angle_for(turn):
    """A turn in radians. Qwen counts right as positive, the robot counts left."""
    return -turn * way.FULL_TURN


def turn_for(angle):
    """The way back: an angle in radians as a turn."""
    return -angle / way.FULL_TURN


class Order(NamedTuple):
    """What the robot should do until the next look."""

    speed: float  # m/s
    heading: float  # radians
    stop: str = ""  # why it should stand still, or empty to keep going


def stand_still(heading, reason):
    print("Stopping:", reason)
    return Order(0.0, heading, stop=reason)


class Navigator:
    """What all navigators share. Each one adds a `decide` method that returns an order."""

    def __init__(self, qwen, history_size=4, steer_by="map"):
        self.qwen = qwen
        self.past_pictures = deque(maxlen=history_size)
        # A map of what stands where, only the box around the target, or a turn that Qwen says.
        self.steer_by = steer_by

    def start(self, target):
        """Forget everything and set what to look for, such as "cardboard box"."""
        self.target = target
        self.past_pictures.clear()
        self.last_heading = None  # where the last order pointed
        self.last_stop = ""  # why the last order was to stop, empty if it wasn't

    def next_order(self, picture, heading, nose_down=0.0) -> Order:
        """One look: decide what to do, then remember the picture and the heading."""
        self.nose_down = nose_down
        order = self.decide([*self.past_pictures, picture], heading)
        self.past_pictures.append(picture)
        self.last_heading = order.heading
        self.last_stop = order.stop
        return order

    def ask(self, pictures, prompt, read, times=SAMPLES, **blanks):
        """Ask the same question a few times and return the answers that could be read."""
        question = prompt.format(target=self.target, n_past=len(pictures) - 1, **blanks)
        texts = self.qwen.sample(pictures, question, times)
        print("Qwen:", texts)
        return [answer for answer in map(read, texts) if answer is not None]

    def is_close(self, boxes):
        """Whether two of the three boxes reach into the lowest fifth of the picture."""
        return sum(bottom >= CLOSE for _, _, _, bottom in boxes) > SAMPLES / 2

    def follow(self, boxes, picture, blocked, heading):
        """Walk toward the box around the target, and with a map around what's in the way."""
        turn = way.turn_to(boxes)
        if self.steer_by == "map" and turn is not None:
            straight, going = turn, None
            if self.last_heading is not None:
                going = turn_for(wrap(self.last_heading - heading))
            # Each of the three lists makes its own map and gives its own turn. The middle one
            # counts, so one bad list can't decide.
            lists = self.ask([picture], prompts.THINGS, replies.read_boxes)
            turns = [way.turn_around(boxes, things, self.nose_down, going) for things in lists]
            turn = float(np.median(turns))
            blocked = turn != straight  # going by the map, whatever Qwen said about the path
        return self.steer(turn, blocked, heading)

    def steer(self, turn, blocked, heading):
        """Walk toward the target, slower on a turn when something is in the way."""
        if turn is None:
            # There's no box, or Qwen says straight on. Then it goes where the last order pointed,
            # not where it has drifted to.
            turn = 0
            if self.last_heading is not None:
                heading = self.last_heading
        speed = WALK_SPEED - SLOWDOWN * min(abs(turn), 1) if blocked else WALK_SPEED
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
        boxes = [answer["box"] for answer in answers]
        if self.is_close(boxes):
            return stand_still(heading, "target close")
        blocked = replies.majority(answers, "blocked")
        if self.steer_by == "number":
            turn = replies.middle_turn([answer["turn"] for answer in answers])
            return self.steer(turn, blocked, heading)
        return self.follow(boxes, pictures[-1], blocked, heading)


class StepByStep(Navigator):
    """`step_by_step`: ask what is in view first, then where the target is in the picture.

    `step_by_step_history` adds the last few pictures to both questions. Both navigators stop when
    the target is out of view.
    """

    def __init__(self, qwen, stop_by="box", **options):
        super().__init__(qwen, **options)
        self.stop_by = stop_by  # how low the box reaches, or a question of its own

    def decide(self, pictures, heading):
        visible, blocked = self.ask_view(pictures)
        if not visible:
            return stand_still(heading, "target out of view")
        return self.approach(pictures, blocked, heading)

    def approach(self, pictures, blocked, heading):
        """The target is in view: turn toward it, or stop if it's close."""
        path = "blocked" if blocked else "clear"
        if self.steer_by in ("map", "box") or self.stop_by == "box":
            boxes = self.ask_box(pictures, path)

        if self.stop_by == "box":
            close = self.is_close(boxes)
        else:
            close = self.ask_close(pictures, path)
        if close:
            return stand_still(heading, "target close")

        if self.steer_by in ("map", "box"):
            return self.follow(boxes, pictures[-1], blocked, heading)
        return self.steer(self.ask_turn(pictures, path), blocked, heading)

    def ask_view(self, pictures):
        """Is the target visible, and is something in the way?"""
        prompt = prompts.VIEW if len(pictures) == 1 else prompts.VIEW_HISTORY
        answers = self.ask(pictures, prompt, replies.read_view)
        return replies.majority(answers, "visible"), replies.majority(answers, "blocked")

    def ask_box(self, pictures, path):
        prompt = prompts.BOX if len(pictures) == 1 else prompts.BOX_HISTORY
        return self.ask(pictures, prompt, replies.read_box, path=path)

    def ask_close(self, pictures, path):
        prompt = prompts.STOP if len(pictures) == 1 else prompts.STOP_HISTORY
        votes = self.ask(pictures, prompt, replies.read_stop, path=path)
        return sum(votes) > SAMPLES / 2  # a reply that can't be read is a vote to keep walking

    def ask_turn(self, pictures, path):
        """Which way Qwen says to turn. It only gets the current picture, also with a history."""
        prompt, read = prompts.TURN, replies.read_turn
        if self.steer_by == "word":
            prompt, read = prompts.TURN_WORD, replies.read_walk_word
        return replies.middle_turn(self.ask(pictures[-1:], prompt, read, path=path))


class PictureSearch(StepByStep):
    """`search_pictures`: when the target is out of view, search from the last few pictures.

    Otherwise it's like `step_by_step`. It doesn't search when it has just stopped at the target.
    The turns add up from where the search began, to at most half a circle either way. Here
    history_size counts the current picture too.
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
        if self.last_stop == "target close":
            return stand_still(heading, "target close")  # so close that Qwen can't make it out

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


class NoteSearch(StepByStep):
    """`search_notes`: when the target is out of view, search from written notes.

    Otherwise it's like `step_by_step`. It doesn't search when it has just stopped at the target.
    The notes say which ways the robot has faced, and which way the target was when it was last in
    view. If the robot faces that way and the target isn't there, that note is crossed out.
    keep_notes=True keeps it, and empty_notes=True tells Qwen that there are no notes.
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
        self.last_seen = None  # which way the target was, as a heading

    def decide(self, pictures, heading):
        self.explored.add(round(wrap(heading) / NOTE_STEP))
        visible, blocked = self.ask_view(pictures)
        if visible:
            self.search_looks = 0
            self.last_seen = heading  # follow() makes this exact when there's a box
            return self.approach(pictures, blocked, heading)
        if self.last_stop == "target close":
            return stand_still(heading, "target close")  # so close that Qwen can't make it out

        if self.last_seen is not None and not self.keep_notes:
            if abs(wrap(heading - self.last_seen)) <= SAME_WAY:
                print("The target is gone from where it was last seen, crossing that note out")
                self.last_seen = None

        self.search_looks += 1
        if self.search_looks > self.max_search_looks:
            return stand_still(heading, "searched too long")
        notes = self.notes(heading)
        print("Notes:", notes)
        turns = self.ask(pictures, prompts.SEARCH_NOTES, replies.read_turn, **notes)
        turn = replies.middle_turn(turns) or 0  # here straight on means the way it faces now
        return Order(SEARCH_SPEED, heading + angle_for(turn))

    def follow(self, boxes, picture, blocked, heading):
        """Note down which way the target is, then walk there."""
        turn = way.turn_to(boxes)
        if turn is not None:
            self.last_seen = heading + angle_for(turn)
        return super().follow(boxes, picture, blocked, heading)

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
        if self.last_seen is not None:
            last_seen = in_words(wrap(self.last_seen - heading))
        return {"explored": ", ".join(explored), "last_seen": last_seen}


def in_words(angle):
    """An angle from straight ahead, in words."""
    if abs(angle) < NOTE_STEP / 2:
        return "straight ahead"
    if abs(angle) > np.pi - NOTE_STEP / 2:
        return "directly behind"
    return f"{abs(np.degrees(angle)):.0f} deg {'left' if angle > 0 else 'right'}"
