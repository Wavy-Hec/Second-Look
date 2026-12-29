"""The robot dog in MuJoCo: its body, its camera and the trained policy that moves its legs.

    dog = Go2(load_room("chair_01"))
    dog.walk(speed=0.6, heading=0.5, seconds=1)
    picture = dog.look()

Speeds are in meters a second. Headings are in radians, 0 is along x and left is positive.
"""

from pathlib import Path

import mujoco
import numpy as np

POLICY = Path(__file__).parents[1] / "models/go2_walk.npz"
PICTURE = 640  # pixels, the width and height of a look. At half the size Qwen misses more things

# How the policy moves the legs. It was trained with these, so changing one means training again.
LEGS = ("FL", "FR", "RL", "RR")  # front left, front right, rear left, rear right
JOINTS = [f"{leg}_{part}" for leg in LEGS for part in ("hip", "thigh", "calf")]
STAND = np.array([0, 0.8, -1.5, 0, 0.8, -1.5, 0, 0.9, -1.5, 0, 0.9, -1.5])  # radians
REACH = np.array([0.15, 0.3, 0.3] * 4)  # how far an action of 1 moves each joint, in radians
LIMIT = 4  # actions stay between -4 and 4
SPRING = 50.0  # Nm for each radian a joint is away from the angle it should have
DECISION = 0.02  # seconds between two decisions
TROT = 2.2  # steps a second for each leg
FASTEST_TURN = 1.5  # radians a second


def wrap(angle):
    """The same angle, between -pi and pi."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def heading_of(rotation):
    """Which way a body faces, from its quaternion. For one robot, or for many with a row each."""
    w, x, y, z = np.moveaxis(rotation, -1, 0)
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def down_from(rotation):
    """Which way is down, seen from the robot: (0, 0, -1) when it's level."""
    w, x, y, z = np.moveaxis(rotation, -1, 0)
    # The last row of its rotation matrix, with the signs flipped.
    return np.stack([2 * (w * y - x * z), -2 * (y * z + w * x), 2 * (x * x + y * y) - 1], -1)


def told_to_move(order):
    """False when it's told to stand still: less than 0.05 m/s and less than 0.05 rad/s."""
    return np.abs(order).max(-1, keepdims=True) > 0.05


def use_springs(model):
    """Turn each motor into a spring that pulls its joint to the angle it should have.

    The pull is SPRING * (wanted angle - angle), up to what the real motor can do.
    """
    model.actuator_forcerange[:] = model.actuator_ctrlrange
    model.actuator_forcelimited[:] = True
    model.actuator_ctrllimited[:] = False
    # MuJoCo's force is gain * wanted + bias. A bias of -SPRING * angle makes that the pull above.
    model.actuator_gainprm[:, 0] = SPRING
    model.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_AFFINE
    model.actuator_biasprm[:, 1] = -SPRING


def observe(rotation, spin, order, angles, speeds, action, clock):
    """What the policy sees, for one robot or for many at once with a row each.

    That's which way is down, how it spins, its order (a speed and a turning rate), its joints, what
    it did last and where it is in its trot. The numbers bring everything to about the same size.
    """
    down = down_from(rotation)
    beat = np.stack([np.sin(2 * np.pi * clock), np.cos(2 * np.pi * clock)], -1)
    beat = beat * told_to_move(order)
    parts = [down, spin * 0.25, order, angles - STAND, speeds * 0.05, action, beat]
    return np.concatenate(parts, -1)


def elu(x):
    """The network's bend: x above 0, e^x - 1 below. The minimum keeps e^x from overflowing."""
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))


def act(net, seen):
    """The policy: from what it sees to an action for each joint."""
    hidden = elu(seen @ net["w0"] + net["b0"])
    hidden = elu(hidden @ net["w1"] + net["b1"])
    return np.clip(hidden @ net["w2"] + net["b2"], -LIMIT, LIMIT)


class Go2:
    def __init__(self, model, x=0.0, y=0.0, heading=0.0, policy=POLICY):
        use_springs(model)
        self.model, self.data = model, mujoco.MjData(model)
        self.net = dict(np.load(policy))
        # Where each joint and motor sits in MuJoCo's lists.
        self.angle_spots = [model.joint(f"{name}_joint").qposadr[0] for name in JOINTS]
        self.speed_spots = [model.joint(f"{name}_joint").dofadr[0] for name in JOINTS]
        self.motor_spots = [model.actuator(name).id for name in JOINTS]
        self.data.qpos[:7] = [x, y, 0.32, np.cos(heading / 2), 0, 0, np.sin(heading / 2)]
        self.data.qpos[self.angle_spots] = STAND
        mujoco.mj_forward(model, self.data)
        self.action, self.clock, self.eyes = np.zeros(12), 0.0, None

        self.touched = set()  # names of the things it has bumped into so far
        # Which thing in the room each shape belongs to, by the body it hangs on.
        self.owner = model.body_rootid[model.geom_bodyid]
        self.me = model.body("base").id

    @property
    def position(self):
        return self.data.qpos[:2].copy()

    @property
    def heading(self):
        return heading_of(self.data.qpos[3:7])

    @property
    def nose_down(self):
        """How far it's tipped forward, in radians. A real robot has a sensor for that."""
        return np.arcsin(down_from(self.data.qpos[3:7])[0])

    @property
    def fell(self):
        return self.data.qpos[2] < 0.2

    def walk(self, speed, heading, seconds):
        """Walk at this speed and turn toward this heading."""
        for _ in range(round(seconds / DECISION)):
            rate = np.clip(3 * wrap(heading - self.heading), -FASTEST_TURN, FASTEST_TURN)
            self.move(np.array([speed, rate]))

    def move(self, order):
        """One decision of the policy, and the 0.02 seconds that follow."""
        data = self.data
        angles, speeds = data.qpos[self.angle_spots], data.qvel[self.speed_spots]
        seen = observe(
            data.qpos[3:7], data.qvel[3:6], order, angles, speeds, self.action, self.clock
        )
        self.action = act(self.net, seen)
        data.ctrl[self.motor_spots] = STAND + REACH * self.action
        for _ in range(round(DECISION / self.model.opt.timestep)):
            mujoco.mj_step(self.model, data)
            self.feel()
        self.clock = (self.clock + TROT * DECISION) % 1

    def feel(self):
        """Add what it's touching right now to `touched`, except the floor."""
        for contact in self.data.contact:
            # Either of the two shapes can be the robot's, so try both ways around.
            for mine, other in (contact.geom, contact.geom[::-1]):
                if self.owner[mine] == self.me and self.owner[other] != self.me:
                    # Walls and the floor hang on the world itself, so they go by their own name.
                    thing = self.model.body(self.owner[other]).name
                    self.touched.add(self.model.geom(other).name if thing == "world" else thing)
        self.touched.discard("floor")

    def look(self):
        """A picture from the camera on its head."""
        if self.eyes is None:
            # MuJoCo doesn't draw anything bigger than this.
            self.model.vis.global_.offwidth = self.model.vis.global_.offheight = PICTURE
            self.eyes = mujoco.Renderer(self.model, PICTURE, PICTURE)
        self.eyes.update_scene(self.data, camera="egocentric_cam")
        return self.eyes.render().copy()

    def distance_to(self, name):
        """Meters along the floor from the middle of the robot to the nearest edge of a thing.

        The edge is that of the smallest rectangle around the thing, turned the way the thing is.
        """
        thing = self.data.body(name)
        to_thing = thing.xmat.reshape(3, 3).T  # turns a direction in the room into the thing's own
        corners = []
        for shape in np.flatnonzero(self.owner == thing.id):
            if self.model.geom_type[shape] == mujoco.mjtGeom.mjGEOM_MESH:
                raise ValueError(f"{name} has a mesh, and this can't measure those")
            middle = to_thing @ (self.data.geom_xpos[shape] - thing.xpos)
            tilt = to_thing @ self.data.geom_xmat[shape].reshape(3, 3)
            # Half the size of the straight box that the tilted shape just fits in.
            half = np.abs(tilt) @ self.model.geom_aabb[shape, 3:]
            corners += [middle - half, middle + half]
        robot = to_thing @ (self.data.qpos[:3] - thing.xpos)
        nearest = np.clip(robot, np.min(corners, 0), np.max(corners, 0))
        return np.hypot(*(robot - nearest)[:2])
