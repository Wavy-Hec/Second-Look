"""Does the robot walk the way it's told? Measures a policy on empty ground and draws a chart.

python -m vlmrl.check_walk                                         # the one in models/
python -m vlmrl.check_walk models/go2_walk.npz outputs/walk.npz    # that one in gray, yours in blue
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vlmrl import go2, scenes

SPEEDS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]  # m/s, straight ahead
TURNS = [-60, -40, -20, 0, 20, 40, 60]  # degrees a second, while walking at 0.5 m/s


def measure(model, policy, speed, turn, seconds=4):
    """Give one order for a while and return what the robot did.

    That's its speed, its turning rate, the lowest its body got and how far a front foot came up.
    """
    dog = go2.Go2(model, policy=policy)
    foot = model.geom("FL_foot").id
    order = np.array([speed, np.radians(turn)])
    for _ in range(50):  # one second to get going
        dog.decide(order)
    ahead, turned, heights, feet = 0, 0, [], []
    for _ in range(round(seconds / go2.DECISION)):
        position, heading = dog.position, dog.heading
        dog.decide(order)
        ahead += (dog.position - position) @ [np.cos(heading), np.sin(heading)]
        turned += go2.wrap(dog.heading - heading)
        heights.append(dog.data.qpos[2])
        feet.append(dog.data.geom_xpos[foot][2])
    return ahead / seconds, np.degrees(turned) / seconds, min(heights), max(feet) - min(feet)


def main():
    parser = argparse.ArgumentParser(description="Check that the robot walks the way it's told.")
    parser.add_argument("policies", nargs="*", type=Path, default=[go2.POLICY], help=".npz files")
    parser.add_argument("--output", type=Path, default=Path("outputs/check_walk.png"))
    args = parser.parse_args()

    model = scenes.empty_ground().compile()
    plt.style.use(Path(__file__).with_name("charts.mplstyle"))
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8))
    left.set(title="Speed", xlabel="asked for, m/s", ylabel="did, m/s")
    right.set(title="Turning", xlabel="asked for, degrees a second", ylabel="did, degrees a second")
    for axes, orders in ((left, SPEEDS), (right, TURNS)):
        axes.plot(orders, orders, color="#cfcfcf", lw=1.5, ls="--")  # exactly as asked

    # Skip the gray when there's nothing to compare with.
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"][-len(args.policies) :]
    for policy, color in zip(args.policies, colors, strict=True):
        print(f"\n{policy}\nasked for              did                    lowest body  feet lift")
        did = {}
        for speed, turn in [(speed, 0) for speed in SPEEDS] + [(0.5, turn) for turn in TURNS]:
            did[speed, turn] = measure(model, policy, speed, turn)
            fast, spin, low, lift = did[speed, turn]
            print(
                f"{speed:.1f} m/s, {turn:3d} deg/s    {fast:.1f} m/s, {spin:3.0f} deg/s"
                f"    {100 * low:.0f} cm        {100 * lift:.0f} cm"
            )
        name = f"{policy.parent.name}/{policy.name}"
        left.plot(SPEEDS, [did[speed, 0][0] for speed in SPEEDS], "o-", color=color, label=name)
        right.plot(TURNS, [did[0.5, turn][1] for turn in TURNS], "o-", color=color, label=name)

    if len(args.policies) > 1:
        left.legend()
    args.output.parent.mkdir(exist_ok=True)
    figure.savefig(args.output)
    print(f"\nThe chart is in {args.output}")


if __name__ == "__main__":
    main()
