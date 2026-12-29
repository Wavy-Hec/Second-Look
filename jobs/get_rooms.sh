#!/bin/bash
# Download the robot and the rooms it's tested in, which are part of our loco-mujoco fork:
#   bash jobs/get_rooms.sh
set -e
cd "$(dirname "$0")/.."
version=d688b72ea4c5f9b37d64251e563f502d1764f5f0  # so the rooms never change

if [ ! -d loco-mujoco/loco_mujoco/models/unitree_go2/scenarios ]; then
    [ -d loco-mujoco ] || git clone --filter=blob:none --no-checkout https://github.com/jerwng/loco-mujoco
    git -C loco-mujoco sparse-checkout set loco_mujoco/models/unitree_go2 loco_mujoco/models/common
    git -C loco-mujoco checkout --quiet "$version"
fi
found=$(git -C loco-mujoco rev-parse HEAD)
if [ "$found" != "$version" ]; then
    echo "Careful: loco-mujoco is at $found and not at $version."
    echo "Its rooms may differ. For the usual ones, move it away and run this again."
fi
