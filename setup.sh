#!/bin/bash
# One-time setup on your own computer. It needs Ubuntu, on its own or inside Windows, and only Qwen
# needs an NVIDIA GPU:
#   bash setup.sh
set -e
cd "$(dirname "$0")"

sudo apt-get update
sudo apt-get install -y curl ffmpeg git libosmesa6  # ffmpeg saves videos, OSMesa draws pictures
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

uv venv --allow-existing --managed-python --python 3.10  # its own Python, even inside conda
source .venv/bin/activate
uv pip install -r requirements.txt
bash jobs/get_rooms.sh

MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa pytest
python - <<'PY'
import torch

if torch.cuda.is_available():
    print("Ready to run on", torch.cuda.get_device_name())
else:
    print("Installed, but no GPU was found. docs/setup.md says what to check.")
PY
