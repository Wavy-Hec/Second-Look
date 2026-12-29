"""The rooms the robot walks in: find them, read what each one asks for, and load one.

The rooms and the robot are files from our loco-mujoco fork. jobs/get_rooms.sh downloads them.
"""

import os
import re
from pathlib import Path

import mujoco

FOLDER = Path(__file__).parents[1] / "loco-mujoco/loco_mujoco/models/unitree_go2"
TARGET_TYPES = ["chair", "couch", "bookshelf", "table", "cardboard_box", "trash_can"]
SCENE_LINE = re.compile(r'<include\s+file="\./scenarios/[^"]+/scene_room\.xml"\s*/>')


def scene_names() -> list[str]:
    """Every room: one target type after another, then the ones with other names."""
    names = sorted(folder.name for folder in (FOLDER / "scenarios").iterdir() if folder.is_dir())
    by_type = [name for kind in TARGET_TYPES for name in names if name.startswith(kind + "_")]
    return by_type + [name for name in names if name not in by_type]


def choose_scenes(wanted) -> list[str]:
    """The rooms named in a comma-separated list, or all of them, always in the same order."""
    names = scene_names()
    if wanted is None:
        return names
    wanted = {name.strip() for name in wanted.split(",")}
    unknown = wanted - set(names)
    if unknown:
        raise ValueError(f"Unknown scenes {sorted(unknown)}. Choose from {names}")
    return [name for name in names if name in wanted]


def read_scene(name) -> dict:
    """A room's target, how hard it is to reach and how far away it starts, from its notes."""
    notes = FOLDER / "scenarios" / name / "scenario.md"
    fields = dict(re.findall(r"- ([^:\n]+):\s*`([^`]+)`", notes.read_text()))
    if not {"Target type", "Target body name"} <= fields.keys():
        raise ValueError(f"{notes} does not name a target")
    return {
        "target_type": fields["Target type"],
        "target_body_name": fields["Target body name"],
        "difficulty": fields.get("Difficulty", "unknown"),
        "start_distance": fields.get("Distance bucket", "unknown"),
    }


def robot_in(place) -> mujoco.MjSpec:
    """The Go2 in a room, or on empty ground. `place` is the XML file to put around the robot."""
    text, swapped = SCENE_LINE.subn(f'<include file="{place}" />', (FOLDER / "go2.xml").read_text())
    if not swapped:
        raise ValueError("go2.xml does not include a scene")
    # The paths inside the XML are relative, so the copy has to sit next to the original.
    copy = FOLDER / f"go2_{os.getpid()}.xml"
    copy.write_text(text)
    try:
        spec = mujoco.MjSpec.from_file(str(copy))
    finally:
        copy.unlink()
    # The ball in front of the chest was a stand-in for parts the old simulator couldn't collide.
    for geom in spec.geoms:
        if geom.name == "front_sphere":
            geom.contype = geom.conaffinity = 0
    return spec


def load_scene(name) -> mujoco.MjModel:
    return robot_in(f"./scenarios/{name}/scene_room.xml").compile()


def empty_ground() -> mujoco.MjSpec:
    return robot_in("../common/scene.xml")
