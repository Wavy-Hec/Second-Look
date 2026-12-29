# Setup notes

## The robot and the rooms

They're files from [our fork](https://github.com/jerwng/loco-mujoco) of [loco-mujoco](https://github.com/robfiras/loco-mujoco), and `jobs/get_rooms.sh` downloads just those. There are 60 rooms, ten each for a chair, couch, bookshelf, table, cardboard box and trash can. The target is in view at the start of all of them.

The kitchen rooms, where the target starts out of view, aren't public. With a copy of the fork that has them in `loco-mujoco/`, they show up by themselves.

## On our cluster

There's no `sudo` there, so `setup.sh` won't run. With conda:

```bash
conda create -n vlm -c conda-forge python=3.10 ffmpeg
conda activate vlm
pip install -r requirements.txt
bash jobs/get_rooms.sh
```

Then start the same scripts with `sbatch` instead of `bash`. They ask for one GPU on the `kimq` partition, and logs go to `logs/`.

## Problems I ran into

- **Drawing without a screen** needs `MUJOCO_GL`. `jobs/env.sh` sets it to `egl` on the cluster and to `osmesa` elsewhere, which is slower but doesn't depend on the graphics driver. Inside conda, OSMesa fails because conda's C++ library is too old for it.
- **Changing MuJoCo's version** can change the pictures and the physics a little. Keep it at the one in `requirements.txt` within one set of results.

## The older version

Until December 2026 this repo also had the G1 humanoid and a walking policy trained with JAX on the cluster. The last version with them is commit [`79842c0`](https://github.com/Wavy-Hec/VLM/tree/79842c0). Its scores don't compare with the new ones: it measured to the middle of the target, not its edge, and its robot could walk through furniture with everything but the front of its body.
