"""Walk the robot to the target in every room while a navigator steers, and score each walk.

    bash jobs/evaluate.sh --vlm_bits 8 --scenarios chair_01
    bash jobs/evaluate.sh --predictor straight    # without Qwen, so it needs no GPU

Saves one results.json in --output_dir, and what the robot saw on each walk as a video.
"""

import argparse
import json
import subprocess
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from vlmrl.go2 import PICTURE, Go2
from vlmrl.scenes import choose_scenes, load_scene, read_scene
from vlmrl.vlm.navigators import WALK_SPEED, Goal, make_navigator
from vlmrl.vlm.qwen import MODEL, Qwen

REACHED = 1.0  # meters from the middle of the robot to the nearest edge of the target
STILL = 1.0  # seconds of standing still that end a walk
THREE_PROMPTS = ["discrete_heading", "direct_stop"]  # options of every ThreePrompts navigator
NAVIGATOR_OPTIONS = {  # the options each --predictor takes
    "straight": [],
    "huggingface": [],
    "history_single": ["history_size"],
    "twopass": THREE_PROMPTS,
    "history": [*THREE_PROMPTS, "history_size"],
    "search": [*THREE_PROMPTS, "history_size", "max_search_steps"],
    "search_structured": [*THREE_PROMPTS, "max_search_steps", "memoryless", "invalidation"],
}


def straight_to(target, dog):
    """The goal of someone who knows where the target is and walks straight at it."""
    ahead, left = dog.data.body(target).xpos[:2] - dog.position
    close = dog.distance_to(target) < 0.8 * REACHED
    return Goal(0.0 if close else WALK_SPEED, np.arctan2(left, ahead), stop=close)


def walk(name, navigator, time_limit=20, look_every=0.25):
    """One walk through one room. Returns how it went and the pictures the robot saw.

    Without a navigator it walks straight to the target, whatever is in the way.
    """
    scene = read_scene(name)
    target = scene["target_body_name"]
    dog = Go2(load_scene(name))
    if navigator:
        navigator.start_episode(scene["target_type"].replace("_", " "))

    pictures, seconds, still = [], 0.0, 0.0
    while seconds < time_limit and still < STILL and not dog.touched and not dog.fell:
        pictures.append(dog.look())
        if navigator:
            goal = navigator.next_goal(pictures[-1], dog.heading)
        else:
            goal = straight_to(target, dog)
        dog.walk(goal.speed, goal.heading, look_every)
        seconds += look_every
        still = still + look_every if goal.stop else 0.0

    distance = dog.distance_to(target)
    if dog.fell:
        outcome = "fell"
    elif dog.touched:
        outcome = "bumped"
    elif still < STILL:
        outcome = "out of time"
    else:
        outcome = "reached" if distance <= REACHED else "stopped too far away"
    result = {
        **scene,
        "outcome": outcome,
        "distance": round(distance, 3),  # meters to the edge of the target
        "seconds": round(seconds, 2),
        "touched": sorted(dog.touched),
    }
    return result, pictures


def save_video(pictures, look_every, path):
    """Hand the pictures to ffmpeg, which makes an mp4 that browsers can play."""
    settings = f"-f rawvideo -pix_fmt rgb24 -s {PICTURE}x{PICTURE} -r {1 / look_every} -i -"
    command = ["ffmpeg", "-y", "-loglevel", "error", *settings.split(), "-pix_fmt", "yuv420p"]
    subprocess.run([*command, str(path)], input=np.stack(pictures).tobytes(), check=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Walk the robot to the target in every room and score each walk.",
        epilog="* does nothing with huggingface and history_single, which ask one question",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add = parser.add_argument
    folder = f"outputs/evaluate_{datetime.now():%Y%m%d_%H%M%S}"
    add("--scenarios", help="names such as chair_01,couch_03, or every room if left out")
    add("--output_dir", type=Path, default=folder, help="for the videos and results.json")
    add("--time_limit", type=float, default=20, help="seconds for each walk")
    add("--look_every", type=float, default=0.25, help="seconds between two looks")
    add("--seed", type=int, default=0, help="for the randomness in Qwen's answers")
    add("--vlm_model", default=MODEL, help="Qwen model from Hugging Face")
    add("--vlm_bits", type=int, default=16, choices=[16, 8, 4], help="fewer bits use less memory")
    add("--vlm_device", help="device that runs Qwen, the last GPU if left out")
    add("--predictor", default="huggingface", choices=NAVIGATOR_OPTIONS, help="kind of navigator")
    add("--discrete_heading", action="store_true", help="ask for one of five turns, not a number*")
    add("--direct_stop", action="store_true", help="ask whether to stop, not for a box*")
    add("--history_size", type=int, default=4, help="past frames to show, one fewer for search")
    add("--max_search_steps", type=int, default=30, help="looks before a search gives up")
    add("--memoryless", action="store_true", help="search_structured: keep the notes empty")
    add("--no_invalidation", action="store_true", help="search_structured: never take a note back")
    return parser.parse_args()


def build_navigator(args):
    if args.predictor == "straight":
        return None
    settings = {**vars(args), "invalidation": not args.no_invalidation}
    options = {name: settings[name] for name in NAVIGATOR_OPTIONS[args.predictor]}
    qwen = Qwen(args.vlm_device, args.vlm_model, args.vlm_bits)
    return make_navigator(args.predictor, qwen, **options)


def git_commit():
    """The version of the code, ending in -dirty if it has uncommitted changes."""
    describe = "git describe --always --dirty --abbrev=40"
    # Through a shell, a machine without git only gives an empty answer.
    return subprocess.run(describe, shell=True, stdout=subprocess.PIPE, text=True).stdout.strip()


def main():
    args = parse_args()
    names = choose_scenes(args.scenarios)
    navigator = build_navigator(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings = {**vars(args), "output_dir": str(args.output_dir), "git_commit": git_commit()}

    results = {}
    for number, name in enumerate(names, 1):
        try:
            if navigator:  # a room should go the same whichever rooms came before it
                navigator.qwen.restart_randomness(args.seed)
            results[name], pictures = walk(name, navigator, args.time_limit, args.look_every)
            save_video(pictures, args.look_every, args.output_dir / f"{name}.mp4")
        except Exception as error:  # write it down and go on with the next room
            traceback.print_exc()
            results[name] = {"outcome": "error", "reason": str(error)}
        print(f"[{number}/{len(names)}] {name}: {results[name]['outcome']}")
        outcomes = Counter(result["outcome"] for result in results.values())
        saved = {"settings": settings, "outcomes": outcomes, "results": results}
        # After every room, so a run that's cut off keeps the ones it finished.
        (args.output_dir / "results.json").write_text(json.dumps(saved, indent=2))
    print(", ".join(f"{count} {outcome}" for outcome, count in outcomes.most_common()))
    print(f"The videos and results.json are in {args.output_dir}")


if __name__ == "__main__":
    main()
