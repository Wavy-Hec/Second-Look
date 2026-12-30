# Second Look

**Can old notes stop a robot from seeing what's in front of it?**

<img src="docs/dog-test.webp" width="100%" alt="A robot dog walks around a wall through a gap on the left, twice. Then the gap moves to the right, and its notes still say left.">

*I staged this clip. Which side the robot picks on its own is what I'm testing.*

In 2010, researchers taught real dogs to get around a wall through a gap at one end. After only two runs they moved the gap to the other end, in plain sight, and [29 of 30 dogs](https://doi.org/10.1007/s10071-010-0331-z) still took the old way.

A robot that keeps notes might do the same when somebody moves something, unless it takes a second look. So I'm building a version of that test for [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct), the AI model that steers my simulated robot dog. It gets one picture of the wall and notes about two earlier runs, and answers left or right. I write the notes, so I can change them and keep everything else the same.

[This is the plan for the gap test](docs/gap-test.md). Nothing walks in it yet, and there are no results yet. The pictures and the questions are ready, and the scoring is next.

## How the robot works

<img src="docs/find-the-chair.webp" width="100%" alt="The robot dog sees a chair across the room, with a cardboard box in the way. It walks around the box to the chair and stops. Next to it are the robot's view with Qwen's boxes and a small map made from them.">

*Here Qwen steers on its own. It drew the yellow box around the chair and the white ones around everything else, and the blue arrow is the way the robot takes. I cut out the waiting, about 3 minutes a look on a computer without a GPU. I made this room for the clip and improved the rules in it, so other rooms may go worse.*

**Qwen3-VL steers.** It looks through the robot's camera, says if it can see the chair, and draws a box around it and around everything else on the floor. From the boxes the code works out what stands where, so the robot can go around what's in the way. All the rules between the camera and the score are in [docs/rules.md](docs/rules.md). I haven't measured yet how often the robot reaches the chair.

When it can't see the chair, it can search, with notes on where it has already looked. That doesn't work well yet.

**A small network moves the legs.** It learned in simulation, from points for walking the way it was told, with 2,048 robots practicing at once. You can train it again, even without a GPU. [docs/walk.md](docs/walk.md) explains how.

## Run it

[![tests](https://github.com/Wavy-Hec/Second-Look/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Wavy-Hec/Second-Look/actions/workflows/tests.yml)

You need Ubuntu, on its own or inside Windows (WSL 2), and about 30 GB of free space. For Qwen you also need an NVIDIA GPU with 16 GB, and `--vlm_bits 8` is there to make it fit. The rest runs without one.

```bash
git clone https://github.com/Wavy-Hec/Second-Look.git
cd Second-Look

# downloads 4 to 5 GB, and asks for your password to install four Ubuntu packages
bash setup.sh
```

Then, one at a time:

```bash
# walk straight to a chair, which works without a GPU
bash jobs/evaluate.sh --navigator straight --rooms chair_01

# let Qwen steer. The first time, this downloads 17.5 GB
bash jobs/evaluate.sh --vlm_bits 8 --rooms chair_01

# the gap test: check that Qwen sees the gap, then ask it with notes and without
bash jobs/see_gap.sh --vlm_bits 8
bash jobs/ask_gap.sh --vlm_bits 8

# teach it to walk again, which can take over an hour
bash jobs/train_walk.sh
```

Videos, pictures and answers go to `outputs/`. [docs/setup.md](docs/setup.md) covers the rooms and what can go wrong.

## The code

- `second_look/gap_test/`: the gap test. The pictures, the notes and the questions.
- `second_look/vlm/`: how Qwen steers. What it's asked, what the robot does with the answers, and the score.
- `second_look/go2.py`: the robot. `second_look/rooms.py`: the rooms it's tested in.
- `second_look/train_walk.py`: how it learned to walk.

## Where it came from

This grew out of our ICMLA 2026 paper, [Vision-Language Guided Quadruped Navigation with Reinforcement Learning Control](https://wavy-hec.github.io/PortfolioWebsite/papers/lugo-icmla-2026.pdf). The model, the walk and the scoring have all changed since, so the paper's numbers don't count here. The robot and the rooms are from [our fork](https://github.com/jerwng/loco-mujoco) of [loco-mujoco](https://github.com/robfiras/loco-mujoco).
