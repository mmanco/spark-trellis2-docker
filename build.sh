#!/usr/bin/env bash
#
# Usage:
#   ./build.sh
#       Build the local Docker image as `trellis2`.
#
#   IMAGE=trellis2-spark ./build.sh
#       Build with a custom image name.
#
# Extra Docker build flags can be passed through:
#   ./build.sh --no-cache
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${IMAGE:-trellis2}"
DOCKERFILE="${DOCKERFILE:-$SCRIPT_DIR/Dockerfile}"

exec docker build \
    -f "$DOCKERFILE" \
    -t "$IMAGE" \
    "$@" \
    "$SCRIPT_DIR"
