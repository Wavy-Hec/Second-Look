#!/bin/bash
# Let Qwen steer the robot to the target in each room, all rooms by default:
#   bash jobs/evaluate.sh --vlm_bits 8 --rooms chair_01,couch_03
#   sbatch jobs/evaluate.sh --navigator step_by_step_history --history_size 3
#SBATCH --job-name=evaluate
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=kimq
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=48:00:00

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source jobs/env.sh

python -m second_look.vlm.evaluate "$@"
