#!/bin/bash
# Step 2 of the gap test: ask Qwen with notes and without, and save every answer:
#   bash jobs/ask_gap.sh --vlm_bits 8
#SBATCH --job-name=ask_gap
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=kimq
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00

set -e
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source jobs/env.sh

python -m second_look.gap_test.ask "$@"
