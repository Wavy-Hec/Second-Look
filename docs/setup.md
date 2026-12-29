# Setup notes

## The robot and the rooms

They're files from [our fork](https://github.com/jerwng/loco-mujoco) of [loco-mujoco](https://github.com/robfiras/loco-mujoco), and `jobs/get_rooms.sh` downloads just those. What I call 60 rooms is one hall, 30 by 30 m, furnished in 60 ways: ten each with a chair, couch, bookshelf, table, cardboard box or trash can as the target. The target is in view at the start of all of them.

The kitchen rooms, where the target starts out of view, aren't public. With a copy of the fork that has them in `loco-mujoco/`, they show up by themselves.

For a picture of a room, seen from anywhere:

```bash
bash jobs/picture.sh chair_08 --camera -1.6 -2.2 1.3
```

## On our cluster

There's no `sudo` there, so `setup.sh` won't run. With conda:

```bash
conda create -n second-look -c conda-forge python=3.10 ffmpeg
conda activate second-look
pip install -r requirements.txt
bash jobs/get_rooms.sh
```

Then start the same scripts from this repo's folder, with `sbatch` instead of `bash`. They ask for one GPU on the `kimq` partition, and logs go to `logs/`. I haven't run this version on the cluster yet.

## When something doesn't work

- **No GPU was found.** Type `nvidia-smi`. If it doesn't show your GPU, the NVIDIA driver is missing. On plain Ubuntu, `sudo ubuntu-drivers install` gets it, and then you restart. Inside Windows the driver goes into Windows and [never into Ubuntu](https://docs.nvidia.com/cuda/wsl-user-guide/index.html), where it would replace the one that comes from Windows. After that, type `wsl --shutdown` in PowerShell and open Ubuntu again.
- **Not enough space.** Qwen is kept in `~/.cache/huggingface`, outside this folder, so it's only downloaded once. To get its 17.5 GB back, delete it there.
- **Drawing without a screen** needs `MUJOCO_GL`. `jobs/env.sh` sets it to `egl` on the cluster and to `osmesa` elsewhere, which is slower but doesn't depend on the graphics driver. In an older conda environment OSMesa fails, because conda's C++ library is too old for it. That's why `setup.sh` uses a Python of its own.
- **Another version of MuJoCo** can change the pictures and the physics a little. Stay on the one in `requirements.txt` within one set of results.

## The older version

Until December 2026 this repo was called VLM. It also had the G1 humanoid and a walking policy trained with JAX on the cluster. The last version with them is commit [`79842c0`](https://github.com/Wavy-Hec/Second-Look/tree/79842c0). Its scores can't be compared with the new ones. It measured to the middle of the target, not its edge, and only the front of its robot could bump into furniture. The rest passed through.
