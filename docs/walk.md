# How it walks

A small neural network moves the legs. It's told a speed and a turning rate, and it doesn't see the room or the notes.

![Told to turn around, the old walk falls over and the new one faces backwards. The new one also lifts its feet higher.](walk.png)

## What it does

Fifty times a second it reads 46 numbers: which way is down, how fast the body is spinning, its order (the speed and the turning rate), the angle and speed of its 12 joints, what it did last, and where it is in its trot. It answers with 12 numbers between -4 and 4, one for each joint. A 1 means 0.15 radians away from the standing pose at a hip, and 0.3 at a thigh or calf.

Each motor then acts like a spring that pulls its joint to that angle: 50 Nm for each radian it's off, up to what the real motor can do (23.7 Nm at the hips and thighs, 45.4 at the calves). The joints resist moving a little, which is part of the robot's file.

The trot has a fixed beat of 2.2 steps a second, and diagonal legs move together. When it's told less than 0.05 m/s and 0.05 rad/s, the beat stops and it stands.

A heading becomes a turning rate: three times how far off it is, up to 86 degrees a second.

## How it learned

2,048 robots practice at once on empty ground, each with its own order: a speed from -0.3 to 1.2 m/s and a turning rate up to 86 degrees a second. 22% of them go straight and 12% stand still. They get a new order every 5 seconds or so, and every 4 seconds a shove that changes their speed by up to 0.6 m/s in each of two directions.

A robot has fallen when its body is below 17 cm or leans more than 51 degrees. Then it starts over, facing another way and a bit off balance.

After every 24 decisions, [PPO](https://arxiv.org/abs/1707.06347) makes the moves that went better than expected a bit more likely. That happens 500 times. What to expect comes from a second network, the critic, which guesses the points still to come. It also gets to see the true speed and height, and it isn't needed after training.

Each decision earns points:

| For | Points |
|---|---|
| Going the speed it was told, and not sideways | up to 1.5 |
| Turning at the rate it was told | up to 1 |
| Feet at the right height for the beat, 7 cm at the top of a step | up to 1.2 |
| Not falling | 0.3 |
| Falling | -5, in place of everything else |

And it loses points for each of these, squared:

| For | Points |
|---|---|
| Leaning | -4 |
| Body away from 30 cm, in meters | -25 |
| Moving up or down, in m/s | -1 |
| Rolling and pitching, in rad/s | -0.05 |
| Joints away from the standing pose, in radians | -0.06, and -0.6 more at the hips |
| Feet that slide while they're on the floor, in m/s | -0.12 |
| How hard the motors pull, in Nm, counted up to 24 | -0.00015, then -0.0003 |
| Sudden changes from one decision to the next | -0.012, then -0.02 |

All of it is multiplied by 0.02, the seconds a decision lasts.

The last 200 rounds are stricter. Before that, a robot that's off by 0.5 m/s still earns a third of the points for speed, so it always pays to get closer. After that it earns almost nothing.

To save time, only the feet can touch the floor in training, and MuJoCo takes steps twice as long as in the rooms.

The rest of the numbers, for the curious:

- The points for speed are 1.5 × e^(-error²/0.25), and the 0.25 becomes 0.08 for the last 200 rounds. For turning it goes from 0.25 to 0.12. For the feet it stays at 0.004.
- Both networks have two hidden layers, 256 and 128 wide. The policy sees its spin times 0.25 and its joint speeds times 0.05.
- PPO goes over each round's moves 5 times in 4 parts, with gamma 0.99, lambda 0.95, clip 0.2, entropy 0.004 and a gradient limit of 1. The learning rate falls from 0.001 to 0.0002.
- The standing pose is 0 radians at the hips, 0.8 at the front thighs, 0.9 at the rear ones and -1.5 at the calves.

## Train it again

```bash
bash jobs/train_walk.sh
```

This saves `outputs/walk.npz`, then measures it next to the one in `models/` and draws a chart. The dashed line is what was asked for. If yours stays closer to it, copy it to `models/go2_walk.npz`.

The policy in `models/` took 49 minutes on 4 CPU cores without a GPU. That was with MuJoCo 4.2.0, which is about twice as fast at this as the 3.2.7 that `setup.sh` installs. I haven't timed it on an RTX 5080 yet.

## The old walk

The policy before this one set the motors' force directly and earned next to nothing for lifting its feet, so they came up 2 cm. It turned as fast as it was told, but it fell over in 5 of 6 tries when it was told to face backwards. That's why it couldn't look behind itself. The new one didn't fall in any of the 6. The old one is still in commit [`79842c0`](https://github.com/Wavy-Hec/Second-Look/tree/79842c0).
