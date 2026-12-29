#!/bin/bash
# Start of every job, on your own computer (bash) or on the cluster (sbatch), from the repo root.

if [ -n "$SLURM_JOB_ID" ]; then
    cd "$SLURM_SUBMIT_DIR" || exit 1
    # shellcheck source=/dev/null
    source ~/anaconda3/etc/profile.d/conda.sh
    conda activate vlm
    export MUJOCO_GL=egl  # draw without a screen, on the GPU
else
    # shellcheck source=/dev/null
    source .venv/bin/activate  # made by setup.sh
    export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa  # draw without a screen, on the CPU
fi

export PYTHONUNBUFFERED=1  # write to the log right away
set -x  # print the full command
