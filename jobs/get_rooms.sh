#!/bin/bash
# Download the robot and the rooms it walks in, which are part of our loco-mujoco fork:
#   bash jobs/get_rooms.sh
set -e
cd "$(dirname "$0")/.."

if [ -d loco-mujoco/loco_mujoco/models/unitree_go2 ]; then
    echo "The rooms are already in loco-mujoco"
    exit
fi
git clone --filter=blob:none --no-checkout https://github.com/jerwng/loco-mujoco
cd loco-mujoco
git sparse-checkout set loco_mujoco/models/unitree_go2 loco_mujoco/models/common
git checkout --quiet d688b72ea4c5f9b37d64251e563f502d1764f5f0  # so the rooms never change
