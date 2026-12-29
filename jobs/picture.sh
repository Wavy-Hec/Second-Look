#!/bin/bash
# Save a picture of the robot in a room, seen from anywhere:
#   bash jobs/picture.sh chair_08 --camera -1.6 -2.2 1.3
#SBATCH --job-name=picture
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=kimq
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source jobs/env.sh

python -m second_look.picture "$@"
