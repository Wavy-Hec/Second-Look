#!/bin/bash
# Teach the robot to walk, then check the new policy next to the one in models/:
#   bash jobs/train_walk.sh
#SBATCH --job-name=train_walk
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=kimq
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source jobs/env.sh

python -m second_look.train_walk "$@"
if [ -f outputs/walk.npz ]; then  # there is none after --help
    python -m second_look.check_walk models/go2_walk.npz outputs/walk.npz
fi
