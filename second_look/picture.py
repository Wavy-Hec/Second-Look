"""Save a picture of the robot in a room, seen from anywhere.

    python -m second_look.picture chair_08 --camera -2 -3 2 --look_at 2 0 0.3

Everything is in meters. The robot starts at 0 0 and faces along x.
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from second_look import rooms
from second_look.go2 import Go2

OVERSIZE = 2  # drawn this many times larger, then shrunk to smooth the edges


def light_up(spec):
    """Take off the ceiling and let a sun in, with a weaker light from the other side."""
    for geom in spec.geoms:
        if geom.name == "ceiling":
            geom.rgba = [0, 0, 0, 0]
    for lamp in spec.lights:
        lamp.active = False
    for direction, strength, shadows in (
        ([0.2, 0.3, -1], 0.6, True),
        ([-0.5, -0.3, -1], 0.2, False),
    ):
        light = spec.worldbody.add_light(pos=[2, 0, 6], dir=direction, castshadow=shadows)
        light.directional = True
        light.diffuse, light.specular = [strength] * 3, [0.05] * 3


def camera_at(position, look_at):
    camera = mujoco.MjvCamera()
    x, y, z = np.subtract(look_at, position)
    camera.lookat = look_at
    camera.distance = np.linalg.norm([x, y, z])
    camera.azimuth = np.degrees(np.arctan2(y, x))
    camera.elevation = np.degrees(np.arctan2(z, np.hypot(x, y)))
    return camera


def main():
    parser = argparse.ArgumentParser(
        description="Save a picture of the robot in a room.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add = parser.add_argument
    add("room", help="such as chair_08")
    add("--camera", nargs=3, type=float, default=[-2.5, -3, 2], metavar=("X", "Y", "Z"))
    add("--look_at", nargs=3, type=float, default=[2, 0, 0.3], metavar=("X", "Y", "Z"))
    add("--size", nargs=2, type=int, default=[1920, 1080], metavar=("WIDTH", "HEIGHT"))
    add("--output", type=Path, help="outputs/<room>.png if left out")
    args = parser.parse_args()

    spec = rooms.robot_in(f"./scenarios/{args.room}/scene_room.xml")
    light_up(spec)
    model = spec.compile()
    width, height = (OVERSIZE * side for side in args.size)
    model.vis.global_.offwidth, model.vis.global_.offheight = width, height
    model.vis.quality.shadowsize = 8192
    model.vis.headlight.ambient[:], model.vis.headlight.diffuse[:] = 0.4, 0.1

    with mujoco.Renderer(model, height, width) as renderer:
        renderer.update_scene(Go2(model).data, camera_at(args.camera, args.look_at))
        picture = Image.fromarray(renderer.render())
    output = args.output or Path(f"outputs/{args.room}.png")
    output.parent.mkdir(exist_ok=True)
    picture.resize(args.size, Image.Resampling.LANCZOS).save(output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
