"""Teach the Go2 to walk, with PPO.

    bash jobs/train_walk.sh

Thousands of robots practice at once on empty ground. MuJoCo moves them on all CPU cores, and the
policy learns on the GPU if there is one. Each robot is told a speed and a turning rate, and gets a
new order every few seconds. The policy is saved in outputs/walk.npz. Copy it to models/go2_walk.npz
to use it. docs/walk.md explains the points it learns from.
"""

import argparse
import os
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
from mujoco import rollout
from torch import nn
from torch.distributions import Normal

from second_look import go2, rooms

OUTPUT = Path("outputs/walk.npz")
DECISIONS = 24  # that each robot makes between two rounds of learning
FUTURE = 0.99  # how much the next decision's points count compared to this one's (gamma)
CREDIT = 0.95  # how much of the next decision's surprise this one gets credit for (lambda)

HEIGHT = 0.30  # how high the body should be, in meters
LIFT = 0.07  # how high a foot should come up in the middle of a step, in meters
FOOT = 0.022  # radius of a foot in meters
HEAD_START = np.array([0, 0.5, 0.5, 0])  # of each leg, in steps, so diagonal legs move together
EFFORT = 24  # Nm. A harder pull costs no more. Hips and thighs stop at 23.7 anyway, calves at 45


class Robots:
    """Many robots on empty ground. Each array has one row for each robot."""

    def __init__(self, count):
        spec = rooms.empty_ground()
        spec.compiler.discardvisual = True  # leave out the shapes that are only for show
        for leg in go2.LEGS:
            for kind in (mujoco.mjtSensor.mjSENS_FRAMEPOS, mujoco.mjtSensor.mjSENS_FRAMELINVEL):
                sensor = spec.add_sensor()
                sensor.type, sensor.objtype = kind, mujoco.mjtObj.mjOBJ_GEOM
                sensor.objname = f"{leg}_foot"
        for geom in spec.geoms:
            if geom.name != "floor" and not geom.name.endswith("_foot"):
                geom.contype = geom.conaffinity = 0  # only the feet touch, which is much faster
        spec.option.timestep = 0.004  # twice as long as in the rooms, to save time
        self.model = model = spec.compile()
        go2.use_springs(model)

        self.count, self.random = count, np.random.default_rng(seed=0)
        self.workers = [mujoco.MjData(model) for _ in os.sched_getaffinity(0)]  # one for each core
        self.substeps = round(go2.DECISION / model.opt.timestep)
        self.angle_spots = [model.joint(f"{name}_joint").qposadr[0] for name in go2.JOINTS]
        self.speed_spots = [model.joint(f"{name}_joint").dofadr[0] for name in go2.JOINTS]
        self.motor_spots = [model.actuator(name).id for name in go2.JOINTS]
        self.state = np.zeros((count, 1 + model.nq + model.nv))  # time, positions, velocities
        # These two are windows into state, not copies: a change in one is a change in the other.
        self.position = self.state[:, 1 : 1 + model.nq]
        self.velocity = self.state[:, 1 + model.nq :]
        self.order = np.zeros((count, 2))  # a speed in m/s and a turning rate in rad/s
        self.action = np.zeros((count, 12))
        self.clock = np.zeros(count)
        self.restart(np.full(count, True))
        self.new_orders(np.full(count, True))

    def restart(self, who):
        """Put these robots back on their feet, each facing somewhere else and a bit off balance."""
        many, random = who.sum(), self.random
        heading = random.uniform(-np.pi, np.pi, many)
        position = np.zeros((many, self.model.nq))
        position[:, 2] = HEIGHT + 0.03
        position[:, 3], position[:, 6] = np.cos(heading / 2), np.sin(heading / 2)
        position[:, self.angle_spots] = go2.STAND + random.normal(0, 0.08, (many, 12))
        self.position[who] = position
        self.velocity[who] = random.normal(0, 0.1, (many, self.model.nv))
        self.action[who], self.clock[who] = 0, random.uniform(0, 1, many)

    def new_orders(self, who):
        """Tell these robots something new. Some have to go straight, and some have to stand."""
        many, random = who.sum(), self.random
        order = random.uniform([-0.3, -1.5], [1.2, 1.5], (many, 2))
        order[random.random(many) < 0.25, 1] = 0
        order[random.random(many) < 0.12] = 0
        self.order[who] = order

    def observe(self):
        """What the policy sees, and the same plus the true speed and height for the critic."""
        q, v = self.position, self.velocity
        seen = go2.observe(
            q[:, 3:7],
            v[:, 3:6],
            self.order,
            q[:, self.angle_spots],
            v[:, self.speed_spots],
            self.action,
            self.clock,
        )
        forward, sideways = self.true_speed()
        truth = np.stack([forward, sideways, v[:, 2], q[:, 2] - HEIGHT], 1)
        return seen, np.concatenate([seen, truth], 1)

    def true_speed(self):
        """How fast each robot really goes forward and to its left, in m/s."""
        heading = go2.heading_of(self.position[:, 3:7])
        x, y = self.velocity[:, 0], self.velocity[:, 1]
        forward = np.cos(heading) * x + np.sin(heading) * y
        return forward, np.cos(heading) * y - np.sin(heading) * x

    def lean(self):
        """How far each robot leans: 0 when it's level, 1 when it's on its side."""
        down = go2.down_from(self.position[:, 3:7])
        return down[:, 0] ** 2 + down[:, 1] ** 2

    def move(self, action, strict):
        """Carry out one decision of every robot. Returns the points and who fell over."""
        wanted = np.zeros((self.count, self.model.nu))
        wanted[:, self.motor_spots] = go2.STAND + go2.REACH * action
        wanted = np.repeat(wanted[:, None], self.substeps, 1)
        states, sensed = rollout.rollout(self.model, self.workers, self.state, wanted)
        self.state[:] = states[:, -1]  # [:] fills the same array, so its two windows still work
        change = action - self.action
        self.action = action
        self.clock = (self.clock + go2.TROT * go2.DECISION) % 1
        feet = sensed[:, -1].reshape(-1, 4, 6)  # where each of the 4 is (x, y, z), then its speed
        points = self.points(feet, change, strict)
        fell = (self.position[:, 2] < 0.17) | (self.lean() > 0.6)  # 0.6 is 51 degrees
        points[fell] = -5  # instead of everything else

        self.restart(fell)
        shoved = self.random.random(self.count) < 0.005
        self.velocity[shoved, :2] += self.random.uniform(-0.6, 0.6, (shoved.sum(), 2))
        self.new_orders(fell | (self.random.random(self.count) < 0.004))
        return points, fell

    def points(self, feet, change, strict):
        """The points for each robot. `strict` asks for more precision and less effort."""
        q, v = self.position, self.velocity
        forward, sideways = self.true_speed()
        off_speed = (forward - self.order[:, 0]) ** 2 + sideways**2
        off_turn = (v[:, 5] - self.order[:, 1]) ** 2

        # Each foot should be in the air for half of its step, highest in the middle.
        step = (self.clock[:, None] + HEAD_START) % 1
        lift = np.where(step < 0.5, LIFT * np.sin(2 * np.pi * step) ** 2, 0)
        lift = lift * go2.told_to_move(self.order)
        height, sliding = feet[:, :, 2] - FOOT, (feet[:, :, 3:5] ** 2).sum(2)
        off_lift = ((height - lift) ** 2).sum(1)

        off_stand = q[:, self.angle_spots] - go2.STAND
        # SPRING * (wanted angle - angle), as in use_springs, both from the standing pose.
        pull = go2.SPRING * (go2.REACH * self.action - off_stand)
        return (
            1.5 * np.exp(-off_speed / (0.25 - 0.17 * strict))
            + 1.0 * np.exp(-off_turn / (0.25 - 0.13 * strict))
            + 1.2 * np.exp(-off_lift / 0.004)
            + 0.3  # for not falling
            - 4.0 * self.lean()
            - 25.0 * (q[:, 2] - HEIGHT) ** 2
            - 1.0 * v[:, 2] ** 2  # bouncing
            - 0.05 * (v[:, 3:5] ** 2).sum(1)  # rolling and pitching
            - 0.6 * (off_stand[:, ::3] ** 2).sum(1)  # legs out to the side
            - 0.06 * (off_stand**2).sum(1)
            - 0.12 * (sliding * (height < 0.006)).sum(1)  # feet that slide on the floor
            - (1.5e-4 + 1.5e-4 * strict) * (pull.clip(-EFFORT, EFFORT) ** 2).sum(1)
            - (0.012 + 0.008 * strict) * (change**2).sum(1)  # jerky moves
        )


def network(inputs, outputs):
    return nn.Sequential(
        nn.Linear(inputs, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, outputs)
    )


def practice(robots, actor, critic, spread, strict):
    """Let every robot make some decisions, and work out how good each move was."""

    def tensor(array):
        return torch.as_tensor(np.float32(array), device=spread.device)

    moves = []
    for _ in range(DECISIONS):
        seen, truth = robots.observe()
        move = {"seen": tensor(seen), "truth": tensor(truth)}
        choice = Normal(actor(move["seen"]), spread.exp())
        move["action"] = choice.sample()
        move["log_chance"] = choice.log_prob(move["action"]).sum(1)
        move["guess"] = critic(move["truth"])[:, 0]  # the points it expects from here on
        action = move["action"].clamp(-go2.LIMIT, go2.LIMIT).double().cpu().numpy()
        points, fell = robots.move(action, strict)
        move["points"], move["fell"] = tensor(points * go2.DECISION), tensor(fell)
        moves.append(move)

    # From the last move back to the first: did it go better than the critic guessed?
    _, truth = robots.observe()
    next_guess, next_better = critic(tensor(truth))[:, 0], 0
    for move in reversed(moves):
        up = 1 - move["fell"]  # 0 after a fall, so that what comes next doesn't count
        surprise = move["points"] + FUTURE * next_guess * up - move["guess"]
        move["better"] = surprise + FUTURE * CREDIT * up * next_better  # the advantage
        move["result"] = move["guess"] + move["better"]  # what the critic should have guessed
        next_guess, next_better = move["guess"], move["better"]

    # One long column for each name, with a row for every move of every robot.
    return {name: torch.cat([move[name] for move in moves]) for name in moves[0]}


def learn(played, actor, critic, spread, optimizer):
    """PPO: make the moves that went better than expected more likely, in small steps."""
    better = played["better"]
    played["better"] = (better - better.mean()) / better.std()
    for _ in range(5):
        for some in torch.randperm(len(better), device=better.device).chunk(4):
            part = {name: column[some] for name, column in played.items()}
            choice = Normal(actor(part["seen"]), spread.exp())
            # How much more likely the move is now than when it was made. Chances are kept as logs.
            ratio = (choice.log_prob(part["action"]).sum(1) - part["log_chance"]).exp()
            # Nothing extra for changing that by more than 20% in a round, so the steps stay small.
            gain = torch.min(ratio * part["better"], ratio.clamp(0.8, 1.2) * part["better"]).mean()
            miss = (critic(part["truth"])[:, 0] - part["result"]).pow(2).mean()
            # The last part is a small bonus for staying random, so it keeps trying new things.
            loss = miss - gain - 0.004 * choice.entropy().sum(1).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1.0)
            optimizer.step()


def save(actor):
    """The weights as plain numbers, which is all that go2.py needs."""
    names = ["w0", "b0", "w1", "b1", "w2", "b2"]
    # .T flips them, because go2.py multiplies the other way around from PyTorch.
    weights = [value.cpu().numpy().T for value in actor.state_dict().values()]
    OUTPUT.parent.mkdir(exist_ok=True)
    np.savez(OUTPUT, **dict(zip(names, weights, strict=True)))


def main():
    parser = argparse.ArgumentParser(description="Teach the Go2 to walk.")
    parser.add_argument("--robots", type=int, default=2048, help="how many practice at once")
    parser.add_argument("--rounds", type=int, default=500, help="how often they practice and learn")
    args = parser.parse_args()

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    robots = Robots(args.robots)
    seen, truth = robots.observe()
    actor = network(seen.shape[1], 12).to(device)
    critic = network(truth.shape[1], 1).to(device)
    actor[-1].weight.data *= 0.01  # start by standing almost still
    spread = nn.Parameter(torch.full((12,), -0.4, device=device))  # how much it tries out, as a log
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters(), spread])
    print(f"{args.robots} robots on {len(robots.workers)} CPU cores, learning on {device}")

    start = time.time()
    for number in range(1, args.rounds + 1):
        progress = number / args.rounds
        optimizer.param_groups[0]["lr"] = 1e-3 - 8e-4 * progress
        with torch.no_grad():
            # First learn to walk at all, then to be precise.
            played = practice(robots, actor, critic, spread, strict=progress > 0.6)
        learn(played, actor, critic, spread, optimizer)
        if number % 20 == 0 or number == args.rounds:
            save(actor)
            forward, _ = robots.true_speed()
            off_speed = np.abs(forward - robots.order[:, 0]).mean()
            off_turn = np.degrees(np.abs(robots.velocity[:, 5] - robots.order[:, 1]).mean())
            print(
                f"round {number}, {(time.time() - start) / 60:.1f} minutes: "
                f"off by {off_speed:.2f} m/s and {off_turn:.0f} degrees a second"
            )
    print(f"The policy is in {OUTPUT}")


if __name__ == "__main__":
    main()
