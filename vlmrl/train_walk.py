"""Teach the Go2 to walk, with PPO.

    bash jobs/train_walk.sh

Thousands of robots practice at once on empty ground. MuJoCo moves them on all CPU cores, and the
policy learns on the GPU if there is one. Each robot is told a speed and a turning rate, and gets a
new order every few seconds. The policy is saved in outputs/walk.npz. Copy it to models/go2_walk.npz
to use it.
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

from vlmrl import go2, scenes

STEPS = 24  # decisions each robot makes between two rounds of learning
FOOT = 0.022  # radius of a foot in meters
HEIGHT = 0.30  # of the body in meters
LIFT = 0.07  # how high a foot should come up in the middle of a step, in meters
TURN_IN_TROT = np.array(
    [0, 0.5, 0.5, 0]
)  # diagonal legs move together, half a step after the others
FUTURE = 0.99  # how much the next decision's reward counts compared to this one's


class Robots:
    """Many robots on empty ground. Each array has one row for each robot."""

    def __init__(self, count):
        spec = scenes.empty_ground()
        spec.compiler.discardvisual = True  # nobody is watching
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
        self.angles = [model.joint(f"{name}_joint").qposadr[0] for name in go2.JOINTS]
        self.speeds = [model.joint(f"{name}_joint").dofadr[0] for name in go2.JOINTS]
        self.motors = [model.actuator(name).id for name in go2.JOINTS]
        self.state = np.zeros((count, 1 + model.nq + model.nv))  # time, positions, velocities
        self.position = self.state[:, 1 : 1 + model.nq]
        self.velocity = self.state[:, 1 + model.nq :]
        self.command = np.zeros((count, 2))
        self.action = np.zeros((count, 12))
        self.clock = np.zeros(count)
        self.restart(np.full(count, True))
        self.new_orders(np.full(count, True))

    def restart(self, who):
        """Put these robots back on their feet, each facing somewhere else and a bit off balance."""
        many, random = who.sum(), self.random
        facing = random.uniform(-np.pi, np.pi, many)
        position = np.zeros((many, self.model.nq))
        position[:, 2] = HEIGHT + 0.03
        position[:, 3], position[:, 6] = np.cos(facing / 2), np.sin(facing / 2)
        position[:, self.angles] = go2.STAND + random.normal(0, 0.08, (many, 12))
        self.position[who] = position
        self.velocity[who] = random.normal(0, 0.1, (many, self.model.nv))
        self.action[who], self.clock[who] = 0, random.uniform(0, 1, many)

    def new_orders(self, who):
        """A speed in m/s and a turning rate in rad/s. Some robots have to go straight, or stand."""
        many, random = who.sum(), self.random
        orders = random.uniform([-0.3, -1.5], [1.2, 1.5], (many, 2))
        orders[random.random(many) < 0.25, 1] = 0
        orders[random.random(many) < 0.12] = 0
        self.command[who] = orders

    def look(self):
        """What the policy sees, and what only its coach sees: the true speed and height."""
        q, v = self.position, self.velocity
        seen = go2.observe(
            q[:, 3:7],
            v[:, 3:6],
            self.command,
            q[:, self.angles],
            v[:, self.speeds],
            self.action,
            self.clock,
        )
        w, x, y, z = q[:, 3:7].T
        facing = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        self.forward = np.cos(facing) * v[:, 0] + np.sin(facing) * v[:, 1]
        self.sideways = np.cos(facing) * v[:, 1] - np.sin(facing) * v[:, 0]
        self.tilt = seen[:, 0] ** 2 + seen[:, 1] ** 2  # 0 when level, 1 when on its side
        truth = np.stack([self.forward, self.sideways, v[:, 2], q[:, 2] - HEIGHT], 1)
        return seen, np.concatenate([seen, truth], 1)

    def step(self, action, strict):
        """Carry out one decision of every robot. Returns the rewards and who fell over."""
        target = np.zeros((self.count, self.model.nu))
        target[:, self.motors] = go2.STAND + go2.REACH * action
        targets = np.repeat(target[:, None], self.substeps, 1)
        states, sensed = rollout.rollout(self.model, self.workers, self.state, targets)
        self.state[:] = states[:, -1]
        change, self.action = action - self.action, action
        self.clock = (self.clock + go2.TROT * go2.DECISION) % 1
        self.look()
        reward = self.reward(sensed[:, -1].reshape(-1, 4, 6), change, strict)
        fell = (self.position[:, 2] < 0.17) | (self.tilt > 0.6)
        reward[fell] = -5

        self.restart(fell)
        shoved = self.random.random(self.count) < 0.005
        self.velocity[shoved, :2] += self.random.uniform(-0.6, 0.6, (shoved.sum(), 2))
        self.new_orders(fell | (self.random.random(self.count) < 0.004))
        return reward, fell

    def reward(self, feet, change, strict):
        """Points for each robot. `strict` asks for more precision and less effort."""
        q, v = self.position, self.velocity
        off_speed = (self.forward - self.command[:, 0]) ** 2 + self.sideways**2
        off_turn = (v[:, 5] - self.command[:, 1]) ** 2

        # Each foot should be in the air for half of its step, highest in the middle.
        step = (self.clock[:, None] + TURN_IN_TROT) % 1
        lift = np.where(step < 0.5, LIFT * np.sin(2 * np.pi * step) ** 2, 0)
        lift = lift * (np.abs(self.command).max(1, keepdims=True) > 0.05)
        height, sliding = feet[:, :, 2] - FOOT, (feet[:, :, 3:5] ** 2).sum(2)
        off_lift = ((height - lift) ** 2).sum(1)

        off_stand = q[:, self.angles] - go2.STAND
        pull = go2.SPRING * (go2.REACH * self.action - off_stand)
        return (
            1.5 * np.exp(-off_speed / (0.25 - 0.17 * strict))
            + 1.0 * np.exp(-off_turn / (0.25 - 0.13 * strict))
            + 1.2 * np.exp(-off_lift / 0.004)
            + 0.3  # for not falling
            - 4.0 * self.tilt
            - 25.0 * (q[:, 2] - HEIGHT) ** 2
            - 1.0 * v[:, 2] ** 2  # bouncing
            - 0.05 * (v[:, 3:5] ** 2).sum(1)  # rolling and pitching
            - 0.6 * (off_stand[:, ::3] ** 2).sum(1)  # legs out to the side
            - 0.06 * (off_stand**2).sum(1)
            - 0.12 * (sliding * (height < 0.006)).sum(1)  # feet that slide on the floor
            - (1.5e-4 + 1.5e-4 * strict) * (pull.clip(-24, 24) ** 2).sum(1)  # effort
            - (0.012 + 0.008 * strict) * (change**2).sum(1)  # jerky moves
        )


def network(inputs, outputs):
    return nn.Sequential(
        nn.Linear(inputs, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, outputs)
    )


def practice(robots, actor, critic, spread, strict):
    """Let every robot make STEPS decisions. Returns what happened and how good each move was."""
    tensor = lambda array: torch.as_tensor(np.float32(array), device=spread.device)  # noqa: E731
    played = []
    for _ in range(STEPS):
        seen, truth = map(tensor, robots.look())
        choice = Normal(actor(seen), spread.exp())
        action = choice.sample()
        reward, fell = robots.step(action.clamp(-4, 4).double().cpu().numpy(), strict)
        worth = critic(truth)[:, 0]
        chance = choice.log_prob(action).sum(1)
        played.append([seen, truth, action, chance, worth, tensor(reward * 0.02), tensor(fell)])

    # Was a move better than the critic expected? Look back from the last one.
    next_worth, better, betters = critic(tensor(robots.look()[1]))[:, 0], 0, []
    for *_, worth, reward, fell in reversed(played):
        surprise = reward + FUTURE * next_worth * (1 - fell) - worth
        better = surprise + FUTURE * 0.95 * (1 - fell) * better
        betters.insert(0, better)
        next_worth = worth
    seen, truth, action, chance, worth, *_ = (
        torch.cat(column) for column in zip(*played, strict=True)
    )
    better = torch.cat(betters)
    return seen, truth, action, chance, better + worth, (better - better.mean()) / better.std()


def learn(played, actor, critic, spread, optimizer):
    """PPO: make the moves that went better than expected more likely, in small steps."""
    seen, truth, action, chance, worth, better = played
    for _ in range(5):
        for some in torch.randperm(len(seen), device=seen.device).chunk(4):
            choice = Normal(actor(seen[some]), spread.exp())
            ratio = (choice.log_prob(action[some]).sum(1) - chance[some]).exp()
            gain = torch.min(ratio * better[some], ratio.clamp(0.8, 1.2) * better[some]).mean()
            miss = (critic(truth[some])[:, 0] - worth[some]).pow(2).mean()
            loss = miss - gain - 0.004 * choice.entropy().sum(1).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1.0)
            optimizer.step()


def save(actor, path):
    """The weights as plain numbers, which is all that go2.py needs."""
    names = ["w0", "b0", "w1", "b1", "w2", "b2"]
    weights = [value.cpu().numpy().T for value in actor.state_dict().values()]
    path.parent.mkdir(exist_ok=True)
    np.savez(path, **dict(zip(names, weights, strict=True)))


def main():
    parser = argparse.ArgumentParser(description="Teach the Go2 to walk.")
    parser.add_argument("--robots", type=int, default=2048, help="that practice at once")
    parser.add_argument("--rounds", type=int, default=500, help="of practice and learning")
    parser.add_argument("--output", type=Path, default=Path("outputs/walk.npz"))
    args = parser.parse_args()

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    robots = Robots(args.robots)
    seen, truth = robots.look()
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
            save(actor, args.output)
            off_speed = np.abs(robots.forward - robots.command[:, 0]).mean()
            off_turn = np.degrees(np.abs(robots.velocity[:, 5] - robots.command[:, 1]).mean())
            print(
                f"round {number}, {(time.time() - start) / 60:.1f} minutes: "
                f"off by {off_speed:.2f} m/s and {off_turn:.0f} degrees a second"
            )
    print(f"The policy is in {args.output}")


if __name__ == "__main__":
    main()
