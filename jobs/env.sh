#!/bin/bash
# Start of every job, on your own computer (bash, from anywhere) or on the cluster (sbatch, from
# this repo's folder).

if [ -n "$SLURM_JOB_ID" ]; then
    source ~/anaconda3/etc/profile.d/conda.sh
    conda activate second-look
    export MUJOCO_GL=egl  # draw without a screen, on the GPU
else
    source .venv/bin/activate  # made by setup.sh
    export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa  # draw without a screen, on the CPU
fi

# Load Qwen one piece at a time, so the GPU never has to hold all of it at full size.
export HF_DEACTIVATE_ASYNC_LOAD=1
export PYTHONUNBUFFERED=1  # write to the log right away
set -x  # print the full command
