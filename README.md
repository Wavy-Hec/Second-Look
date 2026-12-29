# Second Look

**Can old notes stop a robot from seeing what's in front of it?**

<img src="docs/dog-test.webp" width="100%" alt="A robot dog walks around a wall through a gap on the left, twice. Then the gap moves to the right, and its notes still say left.">

*A script picked the sides in this clip. Which side the robot picks is what I'm testing.*

In 2010, researchers taught real dogs to get around a wall through a gap at one end. After only two runs they moved the gap to the other end, in plain sight, and [29 of 30 dogs](https://doi.org/10.1007/s10071-010-0331-z) still took the old way, as if they never took a second look.

I'm building a version of that test for a simulated robot dog. Its memory is written notes, so I can change the notes and keep everything else the same.

[The plan is one page](docs/gap-test.md). The pictures and the questions are built, and the scoring is next.

## How it gets around

<img src="docs/find-the-chair.webp" width="100%" alt="The robot dog sees a chair across the room, walks over to it and stops. Next to it are Qwen's answers and the robot's view, where a yellow box follows the chair.">

*Qwen3-VL-8B is really steering here, and the yellow box is its own. The clip leaves out its thinking, which took a minute a look on a computer without a GPU. I made this room for the clip.*

**Qwen3-VL steers.** It's a model that reads pictures and text. It looks through the robot's camera and answers two questions. Can you see the chair, and is something in the way? And where is it in the picture? The code turns the robot toward that spot. All the rules between the camera and the score are in [docs/rules.md](docs/rules.md).

When it can't see the chair, it can search, with notes on where it has already looked. That doesn't work well yet. Neither does walking around something in the way, because no question asks for it.

**A small network moves the legs.** It learned in simulation, from points for walking the way it was told, with 2,048 robots practicing at once. You can train it again on one PC with an NVIDIA GPU. [docs/walk.md](docs/walk.md) explains how.

## Run it

[![tests](https://github.com/Wavy-Hec/Second-Look/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Wavy-Hec/Second-Look/actions/workflows/tests.yml)

You need Ubuntu, on its own or inside Windows, and an NVIDIA GPU with 16 GB. The first run with Qwen downloads 17.5 GB, and `--vlm_bits 8` makes it fit on the GPU.

```bash
git clone https://github.com/Wavy-Hec/Second-Look.git
cd Second-Look
bash setup.sh

# walk straight to a chair, then let Qwen steer
bash jobs/evaluate.sh --navigator straight --rooms chair_01
bash jobs/evaluate.sh --vlm_bits 8 --rooms chair_01

# the dogs' test: can Qwen see the gap, and what do notes do to its answers?
bash jobs/see_gap.sh --vlm_bits 8
bash jobs/ask_gap.sh --vlm_bits 8

# teach it to walk again
bash jobs/train_walk.sh
```

Videos, pictures and answers go to `outputs/`. [docs/setup.md](docs/setup.md) covers the rooms, our cluster and the problems I ran into.

## The code

- `second_look/gap_test/`: the dogs' test. The pictures, the notes and the questions.
- `second_look/vlm/`: how Qwen steers. What it's asked, what the robot does with the answers, and the score.
- `second_look/go2.py`: the robot. `second_look/rooms.py`: the rooms it's tested in.
- `second_look/train_walk.py`: how it learned to walk.

## Where it came from

This grew out of our ICMLA 2026 paper, [Vision-Language Guided Quadruped Navigation with Reinforcement Learning Control](https://wavy-hec.github.io/PortfolioWebsite/papers/lugo-icmla-2026.pdf). The model, the walk and the scoring have all changed since, so the numbers can't be compared. The robot and the rooms are from [our fork](https://github.com/jerwng/loco-mujoco) of [loco-mujoco](https://github.com/robfiras/loco-mujoco).
