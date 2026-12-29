"""The robot dog in MuJoCo: its body, its camera and the trained policy that moves its legs.

    dog = Go2(load_scene("chair_01"))
    dog.walk(speed=0.6, heading=0.5, seconds=1)
    picture = dog.look()

Speeds are in meters a second. Headings are in radians, 0 is along x and left is positive.
"""

from pathlib import Path

import mujoco
import numpy as np

POLICY = Path(__file__).parents[1] / "models/go2_walk.npz"
PICTURE = 336  # pixels, the width and height of a look

# How the policy moves the legs. It was trained with these, so changing one means training again.
LEGS = ("FL", "FR", "RL", "RR")  # front left, front right, rear left, rear right
JOINTS = [f"{leg}_{part}" for leg in LEGS for part in ("hip", "thigh", "calf")]
STAND = np.array([0, 0.8, -1.5, 0, 0.8, -1.5, 0, 0.9, -1.5, 0, 0.9, -1.5])  # radians
REACH = np.array([0.15, 0.3, 0.3] * 4)  # how far an action of 1 moves each joint, in radians
SPRING = 50.0  # Nm for each radian a joint is away from its target
DECISION = 0.02  # seconds between two decisions
TROT = 2.2  # steps a second for each leg
FASTEST_TURN = 1.5  # radians a second


def wrap(angle):
    """The same angle, between -pi and pi."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def use_springs(model):
    """Turn each motor into a spring that pulls its joint to a target angle.

    The pull is SPRING * (target - angle), up to what the real motor can do.
    """
    model.actuator_forcerange[:] = model.actuator_ctrlrange
    model.actuator_forcelimited[:] = True
    model.actuator_ctrllimited[:] = False
    model.actuator_gainprm[:, 0] = SPRING
    model.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_AFFINE
    model.actuator_biasprm[:, 1] = -SPRING


def observe(rotation, spin, command, angles, speeds, action, clock):
    """What the policy sees, for one robot or for many at once with a row each.

    That's which way is down, how it spins, the command, its joints, what it did last and where it
    is in its trot. The numbers bring everything to about the same size.
    """
    w, x, y, z = np.moveaxis(rotation, -1, 0)
    down = np.stack([2 * (w * y - x * z), -2 * (y * z + w * x), 2 * (x * x + y * y) - 1], -1)
    walking = np.abs(command).max(-1, keepdims=True) > 0.05
    beat = np.stack([np.sin(2 * np.pi * clock), np.cos(2 * np.pi * clock)], -1) * walking
    parts = [down, spin * 0.25, command, angles - STAND, speeds * 0.05, action, beat]
    return np.concatenate(parts, -1)


def elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))


class Go2:
    def __init__(self, model, x=0.0, y=0.0, heading=0.0, policy=POLICY):
        use_springs(model)
        self.model, self.data = model, mujoco.MjData(model)
        self.net = dict(np.load(policy))
        self.angles = [model.joint(f"{name}_joint").qposadr[0] for name in JOINTS]
        self.speeds = [model.joint(f"{name}_joint").dofadr[0] for name in JOINTS]
        self.motors = [model.actuator(name).id for name in JOINTS]
        self.data.qpos[:7] = [x, y, 0.32, np.cos(heading / 2), 0, 0, np.sin(heading / 2)]
        self.data.qpos[self.angles] = STAND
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
        w, x, y, z = self.data.qpos[3:7]
        return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    @property
    def fell(self):
        return self.data.qpos[2] < 0.2

    def walk(self, speed, heading, seconds):
        for _ in range(round(seconds / DECISION)):
            turn = 3 * wrap(heading - self.heading)
            self.decide(np.array([speed, np.clip(turn, -FASTEST_TURN, FASTEST_TURN)]))

    def decide(self, command):
        """One decision of the policy, and the 0.02 seconds that follow."""
        data, net = self.data, self.net
        angles, speeds = data.qpos[self.angles], data.qvel[self.speeds]
        seen = observe(
            data.qpos[3:7], data.qvel[3:6], command, angles, speeds, self.action, self.clock
        )
        hidden = elu(seen @ net["w0"] + net["b0"])
        hidden = elu(hidden @ net["w1"] + net["b1"])
        self.action = np.clip(hidden @ net["w2"] + net["b2"], -4, 4)
        data.ctrl[self.motors] = STAND + REACH * self.action
        mujoco.mj_step(self.model, data, round(DECISION / self.model.opt.timestep))
        self.clock = (self.clock + TROT * DECISION) % 1
        self.feel()

    def look(self):
        """A picture from the camera on its head."""
        if self.eyes is None:
            self.eyes = mujoco.Renderer(self.model, PICTURE, PICTURE)
        self.eyes.update_scene(self.data, camera="egocentric_cam")
        return self.eyes.render().copy()

    def distance_to(self, name):
        """Meters along the floor from the middle of the robot to the nearest edge of a thing."""
        thing = self.data.body(name)
        turn = thing.xmat.reshape(3, 3)
        corners = []  # of the box around each of its shapes, seen from the thing itself
        for shape in np.flatnonzero(self.owner == thing.id):
            middle = turn.T @ (self.data.geom_xpos[shape] - thing.xpos)
            tilt = np.abs(turn.T @ self.data.geom_xmat[shape].reshape(3, 3))
            half = tilt @ self.model.geom_aabb[shape, 3:]
            corners += [middle - half, middle + half]
        me = turn.T @ (self.data.qpos[:3] - thing.xpos)
        # The point of the rectangle it covers on the floor that is closest to the robot.
        nearest = np.clip(me, np.min(corners, 0), np.max(corners, 0))
        return np.hypot(*(me - nearest)[:2])

    def feel(self):
        """Add what it's touching right now to `touched`, except the floor."""
        for contact in self.data.contact:
            for mine, other in (contact.geom, contact.geom[::-1]):
                if self.owner[mine] == self.me and self.owner[other] != self.me:
                    # Walls and the floor hang on the world itself, so they go by their own name.
                    thing = self.model.body(self.owner[other]).name
                    self.touched.add(self.model.geom(other).name if thing == "world" else thing)
        self.touched.discard("floor")
