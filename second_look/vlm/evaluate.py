"""Send the robot to the target in every room while a navigator steers, and score each run.

    bash jobs/evaluate.sh --vlm_bits 8 --rooms chair_01
    bash jobs/evaluate.sh --navigator straight    # without Qwen, so it needs no GPU

Saves one results.json in --output_dir, and what the robot saw on each run as a video.
"""

import argparse
import json
import shutil
import subprocess
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from second_look.go2 import DECISION, PICTURE, Go2
from second_look.rooms import FOLDER, choose_rooms, load_room, read_room
from second_look.vlm.navigators import WALK_SPEED, Order, make_navigator
from second_look.vlm.qwen import MODEL, Qwen

REACHED = 1.0  # meters from the middle of the robot to the nearest edge of the target
STOP_TIME = 1.0  # seconds of saying stop that end a run
OPTIONS = {  # the ones each navigator takes
    "straight": [],
    "one_question": ["steer_by"],
    "one_question_history": ["steer_by", "history_size"],
    "step_by_step": ["steer_by", "stop_by"],
    "step_by_step_history": ["steer_by", "stop_by", "history_size"],
    "search_pictures": ["steer_by", "stop_by", "history_size", "max_search_looks"],
    "search_notes": ["steer_by", "stop_by", "max_search_looks", "empty_notes", "keep_notes"],
}


def straight_to(target, dog):
    """The order of someone who knows where the target is and walks straight at it."""
    ahead, left = dog.data.body(target).xpos[:2] - dog.position
    close = dog.distance_to(target) <= REACHED
    if close:
        return Order(0.0, dog.heading, stop="target close")
    return Order(WALK_SPEED, np.arctan2(left, ahead))


def run(room, navigator, time_limit=20, look_every=0.2):
    """One run in one room. Returns how it went and the pictures the robot saw.

    Without a navigator the robot walks straight to the target, whatever is in the way.
    """
    about = read_room(room)
    target = about["target_body_name"]
    dog = Go2(load_room(room))
    if navigator:
        navigator.start(about["target_type"].replace("_", " "))

    pictures, stops = [], 0  # stops counts the looks in a row that said stop
    for _ in range(round(time_limit / look_every)):
        pictures.append(dog.look())
        if navigator:
            order = navigator.next_order(pictures[-1], dog.heading, dog.nose_down)
        else:
            order = straight_to(target, dog)
        dog.walk(order.speed, order.heading, look_every)
        stops = stops + 1 if order.stop else 0
        if dog.fell or dog.touched or stops * look_every >= STOP_TIME:
            break

    distance = dog.distance_to(target)
    if dog.fell:
        outcome = "fell"
    elif dog.touched:
        outcome = "bumped"
    elif stops * look_every < STOP_TIME:
        outcome = "out of time"
    elif distance <= REACHED:
        outcome = "reached"
    else:
        outcome = "stopped too far away"
    result = {
        **about,
        "outcome": outcome,
        "distance": round(distance, 3),  # meters to the edge of the target
        "seconds": round(len(pictures) * look_every, 2),
        "touched": sorted(dog.touched),
        "why_stopped": order.stop,  # empty if it was still going
    }
    return result, pictures


def save_video(pictures, look_every, path):
    """Hand the pictures to ffmpeg, which makes an mp4 that browsers can play."""
    settings = f"-f rawvideo -pix_fmt rgb24 -s {PICTURE}x{PICTURE} -r {1 / look_every} -i -"
    command = ["ffmpeg", "-y", "-loglevel", "error", *settings.split(), "-pix_fmt", "yuv420p"]
    subprocess.run([*command, str(path)], input=np.stack(pictures).tobytes())


def parse_args():
    parser = argparse.ArgumentParser(
        description="Send the robot to the target in every room and score each run.",
        epilog="docs/rules.md explains the navigators and their options.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add = parser.add_argument
    folder = f"outputs/evaluate_{datetime.now():%Y%m%d_%H%M%S}"
    add("--rooms", help="names such as chair_01,couch_03, or every room if left out")
    add("--output_dir", type=Path, default=folder, help="for the videos and results.json")
    add("--time_limit", type=float, default=20, help="seconds for each run")
    add("--look_every", type=float, default=0.2, help="seconds between two looks")
    add("--seed", type=int, default=0, help="for the randomness in Qwen's answers")
    add("--vlm_model", default=MODEL, help="Qwen model from Hugging Face")
    add("--vlm_bits", type=int, default=16, choices=[16, 8, 4], help="fewer bits use less memory")
    add("--vlm_device", help="device that runs Qwen, the last GPU if left out")
    add("--navigator", default="search_notes", choices=OPTIONS, help="what steers the robot")
    steering = ["map", "box", "number", "word"]
    add("--steer_by", default="map", choices=steering, help="what gives the turn")
    add("--stop_by", default="box", choices=["box", "question"], help="what says that it's close")
    add("--history_size", type=int, default=4, help="history: how many past pictures to show")
    add("--max_search_looks", type=int, default=30, help="search: looks before it gives up")
    add("--empty_notes", action="store_true", help="search_notes: tell Qwen there are no notes")
    add("--keep_notes", action="store_true", help="search_notes: never cross a note out")
    args = parser.parse_args()
    decisions = args.look_every / DECISION
    if abs(decisions - round(decisions)) > 1e-6:
        parser.error(f"--look_every has to be a multiple of {DECISION}")
    if args.steer_by == "word" and args.navigator.startswith("one_question"):
        parser.error("--steer_by word needs a navigator that asks step by step")
    # An option that does nothing would still be written into results.json.
    taken = OPTIONS[args.navigator]
    for option in {option for options in OPTIONS.values() for option in options}:
        if option not in taken and getattr(args, option) != parser.get_default(option):
            parser.error(f"--{option} does nothing with --navigator {args.navigator}")
    return args


def build_navigator(args):
    """The navigator that --navigator names, with only the options from the table that it takes."""
    if args.navigator == "straight":
        return None
    options = {name: getattr(args, name) for name in OPTIONS[args.navigator]}
    return make_navigator(
        args.navigator, Qwen(args.vlm_device, args.vlm_model, args.vlm_bits), **options
    )


def commit_of(folder):
    """The version of the code in a folder, ending in -dirty if it has uncommitted changes."""
    command = ["git", "-C", str(folder), "describe", "--always", "--dirty", "--abbrev=40"]
    return subprocess.run(command, stdout=subprocess.PIPE, text=True).stdout.strip()


def main():
    args = parse_args()
    if shutil.which("ffmpeg") is None:
        raise SystemExit("Install ffmpeg first, it makes the videos")
    rooms = choose_rooms(args.rooms)
    navigator = build_navigator(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings = {
        **vars(args),
        "output_dir": str(args.output_dir),
        "code_commit": commit_of("."),
        "rooms_commit": commit_of(FOLDER),
    }

    results = {}
    for number, room in enumerate(rooms, 1):
        try:
            if navigator:  # a room should go the same whichever rooms came before it
                navigator.qwen.restart_randomness(args.seed)
            results[room], pictures = run(room, navigator, args.time_limit, args.look_every)
            save_video(pictures, args.look_every, args.output_dir / f"{room}.mp4")
        except Exception as error:  # write it down and go on with the next room
            traceback.print_exc()
            results[room] = {"outcome": "error", "reason": str(error)}
        print(f"[{number}/{len(rooms)}] {room}: {results[room]['outcome']}")
        outcomes = Counter(result["outcome"] for result in results.values())
        saved = {"settings": settings, "outcomes": outcomes, "results": results}
        # After every room, so a run that's cut off keeps the ones it finished.
        (args.output_dir / "results.json").write_text(json.dumps(saved, indent=2))
    print(", ".join(f"{count} {outcome}" for outcome, count in outcomes.most_common()))
    print(f"The videos and results.json are in {args.output_dir}")


if __name__ == "__main__":
    main()
