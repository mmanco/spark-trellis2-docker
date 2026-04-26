#!/usr/bin/env bash
#
# Usage:
#   ./launch.sh
#       Start a shell inside the `trellis2` container.
#
#   IMAGE=trellis2-spark ./launch.sh
#       Start a shell using a custom image name.
#
#   ./launch.sh python app.py
#       Start the TRELLIS.2 Gradio web interface directly.
#
# After launching a plain shell, run this inside the container to start Gradio:
#   python app.py
#
# Then open:
#   http://localhost:7860
#
set -euo pipefail

IMAGE="${IMAGE:-trellis2}"
CONTAINER=trellis2
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}"

mkdir -p "$HF_CACHE"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "Building $IMAGE image..."
    docker build -t "$IMAGE" "$SCRIPT_DIR"
fi

exec docker run --rm -it \
    --gpus all \
    --name "$CONTAINER" \
    --shm-size=16g \
    -e HF_TOKEN=$HF_TOKEN \
    -e GRADIO_SERVER_NAME=0.0.0.0 \
    -e GRADIO_SERVER_PORT=7860 \
    -v "$SCRIPT_DIR:/workspace/host" \
    -v "$HF_CACHE:/root/.cache/huggingface" \
    -p 7860:7860 \
    "$IMAGE" "$@"
